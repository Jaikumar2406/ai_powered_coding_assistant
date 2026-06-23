from __future__ import annotations

import json
import logging
import os
import re

from groq import Groq
from tenacity import retry, stop_after_attempt, wait_exponential

from src.state.agent_state import AgentState

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are SupervisorAgent. Classify the user's message into exactly one intent.

Intents:
- greeting: Casual greetings like hi, hey, hello, good morning, good evening, what's up, yo
- chat: Normal conversation like how are you, who are you, what can you do, nice to meet you, thanks, ok
- question: Factual questions like what is X, how does Y work, explain Z, tell me about, define
- screen_analysis: Visual inspection like what's on my screen, can you see my terminal, read this image, look at this
- debugging: Problem solving with specific context — user provides error message, code snippet, or reproduction steps
- coding_task: Code/technical tasks with specific requirements — user says what to create and how
- action_request: Direct execution with a clear command — user says what to run or install
- memory_query: Recall like what did I do yesterday, remember, did I already, what was that thing
- clarify: User asks for help but does NOT provide enough information to act (see rules below)

Context sufficiency — CLARIFY rules (CRITICAL):
When the user's request is too vague to route to a specific pipeline, use intent "clarify":
- "my code is not working", "i have an error", "something is broken", "help me fix this" — WITHOUT error message, code snippet, or reproduction steps → clarify
- "i have a problem", "help me" with no specifics → clarify
- "create something", "write code", "build an app" — WITHOUT specific requirements → clarify
- "do something", "run something", "execute" — vague commands → clarify

IMPORTANT — Screen queries like "can you see my screen", "what's on my screen", "is my screen visible" are NOT clarify. They ALWAYS classify as screen_analysis.

When intent is "clarify", list exactly what information is missing in missing_information.
For greeting, chat, question, memory_query: these always have sufficient context.

Rules:
1. Return ONLY valid JSON, no other text.
2. Choose exactly one intent.
3. For very short casual messages (hi, hey, hello, thanks, ok, bye) ALWAYS choose "greeting" or "chat".

Return format:
{
  "intent": "clarify",
  "confidence": 0.95,
  "context": "brief explanation for the choice",
  "missing_information": ["error_message", "code_snippet"]
}"""

VALID_INTENTS = {
    "greeting", "chat", "question", "screen_analysis",
    "debugging", "coding_task", "action_request", "memory_query",
    "clarify",
}

INTENT_PIPELINES = {
    "greeting": ["tutor"],
    "chat": ["tutor"],
    "question": ["tutor"],
    "screen_analysis": ["observe", "tutor"],
    "debugging": ["observe", "reason", "tutor"],
    "coding_task": ["observe", "reason", "plan", "act", "tutor"],
    "action_request": ["observe", "reason", "plan", "act", "tutor"],
    "memory_query": ["memory", "tutor"],
    "clarify": ["tutor"],
}


class SupervisorClient:
    def __init__(self, model: str = "meta-llama/llama-4-scout-17b-16e-instruct") -> None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not set in environment or .env file")
        self.client = Groq(api_key=api_key)
        self.model_name = model

    def classify(self, query: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": query},
            ],
            temperature=0.1,
        )
        return response.choices[0].message.content


_client: SupervisorClient | None = None


def _get_client() -> SupervisorClient:
    global _client
    if _client is None:
        _client = SupervisorClient()
    return _client


def _extract_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("No JSON found in model response")
    return json.loads(match.group(0))


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10), reraise=True)
def _classify(client: SupervisorClient, query: str) -> dict:
    raw = client.classify(query)
    return _extract_json(raw)


def supervisor_node(state: AgentState) -> AgentState:
    query = state.get("query", "")

    if not query.strip():
        return {
            **state,
            "intent": "",
            "pipeline": [],
            "pipeline_index": 0,
            "selected_agent": None,
            "supervisor_confidence": 0.0,
            "supervisor_context": "",
            "missing_information": [],
            "error": "No query provided",
        }

    try:
        client = _get_client()
        data = _classify(client, query)
        intent = data.get("intent", "chat")
        if intent not in VALID_INTENTS:
            intent = "chat"

        missing_info: list[str] = data.get("missing_information", [])

        raw_bytes = state.get("image_bytes")
        has_frame = raw_bytes is not None and isinstance(raw_bytes, bytes) and len(raw_bytes) > 0
        logger.info("Supervisor frame check — type: %s | len: %s | has_frame: %s",
                     type(raw_bytes).__name__ if raw_bytes is not None else "None",
                     len(raw_bytes) if isinstance(raw_bytes, bytes) else 0,
                     has_frame)

        # If LLM returned clarify for screen but we actually have a frame → override to screen_analysis
        if intent == "clarify" and "screen_share_required" in missing_info and has_frame:
            logger.info("Overriding clarify→screen_analysis (frame exists)")
            intent = "screen_analysis"
            missing_info = []

        # If LLM returned screen_analysis but we have no frame → override to clarify
        if intent == "screen_analysis" and not has_frame:
            logger.info("Overriding screen_analysis→clarify (no frame)")
            intent = "clarify"
            missing_info = ["screen_share_required"]

        if intent == "clarify":
            pipeline = ["tutor"]
        else:
            pipeline = INTENT_PIPELINES.get(intent, ["tutor"])

        logger.info("QUERY: %s | INTENT: %s | HAS_CONTEXT: %s | MISSING_INFO: %s | PIPELINE: %s",
                     query, intent, intent != "clarify", missing_info, pipeline)

        return {
            **state,
            "intent": intent,
            "pipeline": pipeline,
            "pipeline_index": 0,
            "selected_agent": pipeline[0] if pipeline else None,
            "supervisor_confidence": float(data.get("confidence", 0.0)),
            "supervisor_context": str(data.get("context", "")),
            "missing_information": missing_info,
            "error": None,
        }
    except Exception as e:
        return {
            **state,
            "intent": "chat",
            "pipeline": ["tutor"],
            "pipeline_index": 0,
            "selected_agent": "tutor",
            "supervisor_confidence": 0.0,
            "supervisor_context": "",
            "missing_information": [],
            "error": str(e),
        }
