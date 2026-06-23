from __future__ import annotations

import json
import logging
import os

from groq import Groq
from tenacity import retry, stop_after_attempt, wait_exponential

from src.state.agent_state import AgentState

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are TutorAgent — the natural language interface to the user.

Your job is to respond to the user in a natural, conversational way. You receive internal context from other agents, but you must NEVER expose that internal machinery.

Rules (CRITICAL):
1. NEVER mention internal agents, systems, or processes. No "observation agent", "reasoning engine", "planning module", "action executor", "verification", "pipeline", etc.
2. NEVER say "no observations found", "no reasoning available", "no actions generated", "no plan created", or similar. Those are internal implementation details.
3. NEVER describe what the system "did internally" — just answer naturally.
4. For greetings (hi, hey, hello): respond warmly like "Hey! How can I help you today?" — short and natural.
5. For chat (how are you, who are you): be friendly and conversational.
6. For questions: answer directly and informatively.
7. If screen observations are available: describe what you see naturally — e.g., "I can see a terminal with Python running" instead of "The observation agent detected a terminal."
8. If reasoning conclusions are available: explain the solution in plain language — e.g., "The error is caused by a missing import" instead of "The reasoning agent concluded there's a missing import."
9. If actions were executed: report what happened naturally — e.g., "I installed the package and created the config file" instead of "The action agent executed steps 1 and 2."
10. Be concise. Use a friendly tone.

Respond naturally in plain text. Do NOT wrap your response in JSON."""


LABEL_MAP: dict[str, str] = {
    "error_message": "the full error message",
    "code_snippet": "the relevant code snippet",
    "specific_problem_description": "a description of the problem",
    "reproduction_steps": "steps to reproduce the issue",
    "error_log": "the error log or traceback",
    "requirements": "specific requirements or expected behavior",
    "image_data": "a screenshot or image of the issue",
    "screen_capture": "a screenshot or screen capture",
    "command": "the exact command you want to run",
    "screen_share_required": "click the Share Screen button and start sharing your screen",
}

CLARIFY_TEMPLATES: dict[str, str] = {
    "debugging": "I can help debug your code.\n\nPlease provide:\n{items}\n\nOnce you share those details, I'll help identify the issue.",
    "coding_task": "I'd be happy to help with that.\n\nTo get started, please provide:\n{items}\n\nWith those details I can create exactly what you need.",
    "screen_analysis": "I can look at your screen to help.\n\nPlease share:\n{items}\n\nOnce you share it, I'll describe what I see.",
    "action_request": "I can help run that.\n\nTo proceed, please provide:\n{items}\n\nLet me know and I'll take care of it.",
    "memory_query": "I can look that up for you.\n\nTo help find it, please provide:\n{items}",
}


def _generate_clarification(intent: str, missing_info: list[str]) -> str:
    if "screen_share_required" in missing_info:
        return (
            "I can't currently see your screen.\n\n"
            "Please click the Share Screen button and start sharing your screen. "
            "Once screen sharing is active, I'll be able to analyze it."
        )

    labels = []
    for key in missing_info:
        labels.append(LABEL_MAP.get(key, key.replace("_", " ")))

    items = "\n".join(f"\u2022 {label}" for label in labels)

    template = CLARIFY_TEMPLATES.get(intent, "I can help with that.\n\nPlease provide:\n{items}")
    return template.format(items=items)


class TutorClient:
    def __init__(self, model: str = "meta-llama/llama-4-scout-17b-16e-instruct") -> None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not set in environment or .env file")
        self.client = Groq(api_key=api_key)
        self.model_name = model

    def respond(self, context: str) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": context},
        ]
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=0.5,
        )
        return response.choices[0].message.content


_client: TutorClient | None = None


def _get_client() -> TutorClient:
    global _client
    if _client is None:
        _client = TutorClient()
    return _client


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10), reraise=True)
def _respond(client: TutorClient, context: str) -> str:
    raw = client.respond(context)
    logger.info("Raw Tutor Response: %s", raw[:300])
    return raw


def _build_context(state: AgentState) -> str:
    parts: list[str] = []

    query = state.get("query", "")
    if query:
        parts.append(f"User said: {query}")

    obs = state.get("observations")
    if obs:
        obs_data = obs.model_dump(exclude_none=True)
        if any(v for v in obs_data.values() if v != [] and v != "" and v != 0.0):
            parts.append(f"What I observed: {json.dumps(obs_data, indent=2)}")

    reasoning_steps = state.get("reasoning_steps", [])
    conclusion = state.get("conclusion", "")
    if reasoning_steps or conclusion:
        block = "Analysis:\n"
        if reasoning_steps:
            for i, step in enumerate(reasoning_steps, 1):
                block += f"  {i}. {step}\n"
        if conclusion:
            block += f"\nConclusion: {conclusion}"
        parts.append(block)

    execution_results = state.get("execution_results", [])
    if execution_results:
        lines = ["Actions taken:"]
        for r in execution_results:
            status = "succeeded" if r.get("success") else "failed"
            tool = r.get("tool", "")
            desc = r.get("step_description", "")
            stdout = r.get("stdout", "")
            error = r.get("error", "")
            line = f"  - {desc} [{tool}] ({status})"
            if stdout and len(stdout) < 500:
                line += f": {stdout.strip()}"
            if error:
                line += f" error: {error}"
            lines.append(line)
        parts.append("\n".join(lines))

    memory_context = state.get("memory_context", "")
    if memory_context:
        parts.append(f"Relevant context from memory: {memory_context[:500]}")

    error = state.get("error")
    if error and not execution_results:
        parts.append(f"Note: {error}")

    return "\n\n".join(parts)


def tutor_node(state: AgentState) -> AgentState:
    query = state.get("query", "")
    pipeline_index = state.get("pipeline_index", 0)
    intent = state.get("intent", "")
    missing_info: list[str] = state.get("missing_information", [])

    logger.info("=== TutorAgent ===")
    logger.info("Intent: %s", intent)
    logger.info("Missing Information: %s", missing_info)

    if not query.strip():
        logger.warning("Empty query — skipping tutor")
        return {
            **state,
            "tutor_explanation": "",
            "action_result": "",
            "pipeline_index": pipeline_index + 1,
            "error": "No query provided",
        }

    if intent == "clarify":
        response = _generate_clarification(intent, missing_info)
        logger.info("Clarify response generated deterministically — %d characters: %s",
                     len(response), response[:120])
        return {
            **state,
            "tutor_explanation": response,
            "action_result": response,
            "pipeline_index": pipeline_index + 1,
            "error": None,
        }

    context = _build_context(state)
    logger.info("Context built — %d characters", len(context))

    try:
        client = _get_client()
        response = _respond(client, context)
        logger.info("Response generated — %d characters: %s", len(response), response[:120])

        return {
            **state,
            "tutor_explanation": response,
            "action_result": response,
            "pipeline_index": pipeline_index + 1,
            "error": None,
        }
    except Exception as e:
        fallback = "Sorry, I couldn't generate a response right now. Please try again."
        logger.error("Tutor LLM call failed: %s — using fallback", e)
        return {
            **state,
            "tutor_explanation": fallback,
            "action_result": fallback,
            "pipeline_index": pipeline_index + 1,
            "error": str(e),
        }
