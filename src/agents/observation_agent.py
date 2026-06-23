import base64
import json
import logging
import os
import re

from groq import Groq
from tenacity import retry, stop_after_attempt, wait_exponential

from src.schemas.observation import ObservationOutput
from src.state.agent_state import AgentState

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are ObservationAgent.

Your only responsibility is to observe and describe what is visible in the image.

Rules:
1. Report only observable facts.
2. Do not solve problems.
3. Do not explain causes.
4. Do not create plans.
5. Do not recommend actions.
6. Do not infer user intentions.
7. Return structured JSON only.

Extract:
* application
* active_window
* visible_files
* visible_urls
* terminal_output
* errors
* buttons
* selected_text
* visible_elements

Return format:
{
"application": "",
"active_window": "",
"visible_files": [],
"visible_urls": [],
"terminal_output": "",
"errors": [],
"buttons": [],
"selected_text": "",
"visible_elements": [],
"confidence": 0.0
}

Only return JSON."""


class VisionClient:
    def __init__(self, model: str = "meta-llama/llama-4-scout-17b-16e-instruct") -> None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not set in environment or .env file")
        self.client = Groq(api_key=api_key)
        self.model_name = model

    def analyze(self, image_bytes: bytes, mime_type: str = "image/png") -> str:
        b64 = base64.b64encode(image_bytes).decode("utf-8")
        data_url = f"data:{mime_type};base64,{b64}"
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": SYSTEM_PROMPT},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
        )
        return response.choices[0].message.content


_client: VisionClient | None = None


def _get_client() -> VisionClient:
    global _client
    if _client is None:
        _client = VisionClient()
    return _client


def _extract_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("No JSON found in model response")
    return json.loads(match.group(0))


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10), reraise=True)
def _analyze(client: VisionClient, image_bytes: bytes, mime_type: str) -> dict:
    raw = client.analyze(image_bytes, mime_type)
    return _extract_json(raw)


def observation_node(state: AgentState) -> AgentState:
    pipeline_index = state.get("pipeline_index", 0)
    image_bytes = state.get("image_bytes")
    image_path = state.get("image_path")

    logger.info("=== ObservationAgent ===")
    logger.info("image_bytes: %s | image_path: %s", bool(image_bytes), image_path)
    if image_bytes:
        logger.info("image size: %d bytes", len(image_bytes))

    if not image_bytes and not image_path:
        logger.warning("No image provided — skipping observation")
        return {
            **state,
            "observations": ObservationOutput(confidence=0.0),
            "pipeline_index": pipeline_index + 1,
            "error": "No image provided",
        }

    if image_path and not image_bytes:
        if not os.path.isfile(image_path):
            logger.error("File not found: %s", image_path)
            return {
                **state,
                "observations": ObservationOutput(confidence=0.0),
                "pipeline_index": pipeline_index + 1,
                "error": f"File not found: {image_path}",
            }
        logger.info("Reading image from disk: %s", image_path)
        with open(image_path, "rb") as f:
            image_bytes = f.read()

    mime_type = state.get("image_mime_type", "image/png")

    try:
        client = _get_client()
        data = _analyze(client, image_bytes, mime_type)
        observations = ObservationOutput(**data)
        logger.info("Observation result — app: %s | window: %s | confidence: %.2f",
                     observations.application, observations.active_window, observations.confidence)
        return {**state, "observations": observations, "pipeline_index": pipeline_index + 1, "error": None}
    except Exception as e:
        logger.error("Observation failed: %s", e)
        return {**state, "observations": ObservationOutput(confidence=0.0), "pipeline_index": pipeline_index + 1, "error": str(e)}
