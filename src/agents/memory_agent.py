import json
import logging
import os
import re

from groq import Groq
from tenacity import retry, stop_after_attempt, wait_exponential

from src.state.agent_state import AgentState

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are MemoryAgent.

Your responsibility is to store and retrieve relevant context about the user's query.
Summarize what the user is referring to and maintain conversation context.

Rules:
1. Extract key entities, topics, and context from the query.
2. Return a concise context summary.
3. Return structured JSON only, no other text.

Return format:
{
  "context": "concise summary of relevant context and entities"
}"""


class MemoryClient:
    def __init__(self, model: str = "meta-llama/llama-4-scout-17b-16e-instruct") -> None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not set in environment or .env file")
        self.client = Groq(api_key=api_key)
        self.model_name = model

    def retrieve(self, query: str) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": query},
        ]
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=0.2,
        )
        return response.choices[0].message.content


_client: MemoryClient | None = None


def _get_client() -> MemoryClient:
    global _client
    if _client is None:
        _client = MemoryClient()
    return _client


def _extract_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("No JSON found in model response")
    return json.loads(match.group(0))


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10), reraise=True)
def _retrieve(client: MemoryClient, query: str) -> dict:
    raw = client.retrieve(query)
    return _extract_json(raw)


def memory_node(state: AgentState) -> AgentState:
    pipeline_index = state.get("pipeline_index", 0)
    query = state.get("query", "")

    logger.info("=== MemoryAgent ===")
    logger.info("Query: %s", query)

    if not query.strip():
        logger.warning("Empty query — skipping memory retrieval")
        return {**state, "memory_context": "", "pipeline_index": pipeline_index + 1, "error": "No query provided"}

    try:
        client = _get_client()
        data = _retrieve(client, query)
        context = str(data.get("context", ""))
        logger.info("Memory context retrieved — length: %d | preview: %s", len(context), context[:100])
        return {**state, "memory_context": context, "pipeline_index": pipeline_index + 1, "error": None}
    except Exception as e:
        logger.error("Memory retrieval failed: %s", e)
        return {**state, "memory_context": "", "pipeline_index": pipeline_index + 1, "error": str(e)}
