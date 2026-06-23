from __future__ import annotations

import json
import logging
import os
import re

from groq import Groq
from tenacity import retry, stop_after_attempt, wait_exponential

from src.state.agent_state import AgentState

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are PlanningAgent.

Your responsibility is to create a structured, step-by-step execution plan based on the user's query and any available context (observations, reasoning conclusions).

Each step must use one of the following tools:
- terminal: Execute a shell command (provide "command", optional "timeout", optional "workdir")
- file: Perform a file operation (provide "operation": "read"|"write"|"append"|"delete"|"rename"|"copy"|"exists"|"info", "path", optional "content", optional "dest" for rename/copy)
- directory: Perform a directory operation (provide "operation": "create"|"create_if_not_exists"|"list"|"delete"|"tree", "path")
- git: Execute a git command (provide "command" starting with "git")

Rules:
1. Break the plan into clear, sequential steps.
2. Each step MUST include "tool", "description", and the parameters required by that tool.
3. Return structured JSON only, no other text.
4. Do not execute any steps — only describe what needs to be done.
5. If the plan requires multiple commands, list them as separate steps in order.

Return format:
{
  "steps": [
    {
      "tool": "terminal",
      "description": "Install python-dotenv package",
      "command": "pip install python-dotenv"
    },
    {
      "tool": "file",
      "description": "Create configuration file",
      "operation": "write",
      "path": "src/config.py",
      "content": "import os\\nAPI_KEY = os.getenv('API_KEY')"
    }
  ]
}"""


class PlanningClient:
    def __init__(self, model: str = "meta-llama/llama-4-scout-17b-16e-instruct") -> None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not set in environment or .env file")
        self.client = Groq(api_key=api_key)
        self.model_name = model

    def plan(self, query: str, context: str | None = None) -> str:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        user_content = query
        if context:
            user_content = f"Context:\n{context}\n\nQuery:\n{query}"
        messages.append({"role": "user", "content": user_content})
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=0.2,
        )
        return response.choices[0].message.content


_client: PlanningClient | None = None


def _get_client() -> PlanningClient:
    global _client
    if _client is None:
        _client = PlanningClient()
    return _client


def _extract_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("No JSON found in model response")
    return json.loads(match.group(0))


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10), reraise=True)
def _plan(client: PlanningClient, query: str, context: str | None) -> dict:
    raw = client.plan(query, context)
    return _extract_json(raw)


def planning_node(state: AgentState) -> AgentState:
    pipeline_index = state.get("pipeline_index", 0)
    query = state.get("query", "")

    logger.info("=== PlanningAgent ===")
    logger.info("Query: %s", query)

    if not query.strip():
        logger.warning("Empty query — skipping planning")
        return {**state, "plan": [], "plan_steps": [], "pipeline_index": pipeline_index + 1, "error": "No query provided"}

    context_parts = []
    obs = state.get("observations")
    if obs:
        context_parts.append(f"Observations: {obs.model_dump_json(indent=2)}")
        logger.info("Observations available: %s", obs.application or "yes")
    conclusion = state.get("conclusion")
    if conclusion:
        context_parts.append(f"Analysis: {conclusion}")
        logger.info("Conclusion available: %s", conclusion[:100])
    context = "\n\n".join(context_parts) if context_parts else None

    try:
        client = _get_client()
        data = _plan(client, query, context)
        steps: list[dict] = list(data.get("steps", []))
        description_steps = [f"[{s.get('tool','?')}] {s.get('description','')}" for s in steps]
        logger.info("Plan created — %d steps", len(steps))
        for s in description_steps:
            logger.info("  Step: %s", s)
        return {
            **state,
            "plan": steps,
            "plan_steps": description_steps,
            "current_step_index": 0,
            "execution_results": [],
            "pipeline_index": pipeline_index + 1,
            "error": None,
        }
    except Exception as e:
        logger.error("Planning failed: %s", e)
        return {
            **state,
            "plan": [],
            "plan_steps": [],
            "pipeline_index": pipeline_index + 1,
            "error": str(e),
        }
