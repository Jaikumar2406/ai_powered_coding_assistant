from typing import Literal

from pydantic import BaseModel, Field

AgentName = Literal["observe", "memory", "reason", "plan", "act", "tutor"]


class SupervisorOutput(BaseModel):
    selected_agent: AgentName = Field(description="Selected agent for the query")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence 0.0–1.0")
    context: str = Field(default="", description="Brief reasoning for the routing decision")
