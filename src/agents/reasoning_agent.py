import json
import logging
import os
import re

from groq import Groq
from tenacity import retry, stop_after_attempt, wait_exponential

from src.state.agent_state import AgentState

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are ReasoningAgent.

Your only responsibility is to analyze, explain, infer, or debug based on the user's query and any provided observations.

Rules:
1. Think step by step. List each reasoning step separately.
2. Return structured JSON only, no other text.
3. Do not create plans, recommend actions, or solve problems — only reason about them.
4. If observations are provided, use them as context for your reasoning.

Return format:
{
  "query": "original query",
  "steps": ["step 1 explanation", "step 2 explanation", ...],
  "conclusion": "final conclusion or answer",
  "confidence": 0.0-1.0
}"""


class ReasoningClient:
    def __init__(self, model: str = "meta-llama/llama-4-scout-17b-16e-instruct") -> None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not set in environment or .env file")
        self.client = Groq(api_key=api_key)
        self.model_name = model

    def reason(self, query: str, observations: str | None = None) -> str:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        user_content = query
        if observations:
            user_content = f"Observations:\n{observations}\n\nQuery:\n{query}"
        messages.append({"role": "user", "content": user_content})
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=0.2,
        )
        return response.choices[0].message.content


_client: ReasoningClient | None = None


def _get_client() -> ReasoningClient:
    global _client
    if _client is None:
        _client = ReasoningClient()
    return _client


def _extract_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("No JSON found in model response")
    return json.loads(match.group(0))


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10), reraise=True)
def _reason(client: ReasoningClient, query: str, observations: str | None) -> dict:
    raw = client.reason(query, observations)
    return _extract_json(raw)


def reasoning_node(state: AgentState) -> AgentState:
    pipeline_index = state.get("pipeline_index", 0)
    query = state.get("query", "")
    observations_raw = state.get("observations")

    logger.info("=== ReasoningAgent ===")
    logger.info("Query: %s", query)

    if not query.strip():
        logger.warning("Empty query — skipping reasoning")
        return {**state, "reasoning_steps": [], "conclusion": "", "reasoning_confidence": 0.0, "pipeline_index": pipeline_index + 1, "error": "No query provided"}

    observations_str = None
    if observations_raw:
        observations_str = observations_raw.model_dump_json(indent=2)
        logger.info("Observations available: %s", observations_raw.application or "yes")

    try:
        client = _get_client()
        data = _reason(client, query, observations_str)
        steps = list(data.get("steps", []))
        conclusion = str(data.get("conclusion", ""))
        confidence = float(data.get("confidence", 0.0))
        logger.info("Reasoning complete — steps: %d | conclusion: %s | confidence: %.2f",
                     len(steps), conclusion[:100], confidence)
        return {
            **state,
            "reasoning_steps": steps,
            "conclusion": conclusion,
            "reasoning_confidence": confidence,
            "pipeline_index": pipeline_index + 1,
            "error": None,
        }
    except Exception as e:
        logger.error("Reasoning failed: %s", e)
        return {**state, "reasoning_steps": [], "conclusion": "", "reasoning_confidence": 0.0, "pipeline_index": pipeline_index + 1, "error": str(e)}
