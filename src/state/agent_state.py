from typing import Any, Optional, TypedDict

from src.schemas.observation import ObservationOutput


class AgentState(TypedDict):
    query: str

    intent: str
    pipeline: list[str]
    pipeline_index: int

    missing_information: list[str]

    selected_agent: Optional[str]
    supervisor_confidence: float
    supervisor_context: str

    image_path: Optional[str]
    image_bytes: Optional[bytes]
    image_mime_type: str
    observations: Optional[ObservationOutput]

    reasoning_steps: list[str]
    conclusion: str
    reasoning_confidence: float

    plan: list[dict[str, Any]]
    current_step_index: int
    execution_results: list[dict[str, Any]]
    execution_summary: str

    plan_steps: list[str]

    memory_context: str

    action_result: str

    tutor_explanation: str

    verification_result: str
    verification_confidence: float

    error: Optional[str]
