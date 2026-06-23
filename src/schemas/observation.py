from pydantic import BaseModel, Field


class ObservationOutput(BaseModel):
    application: str = Field(default="", description="Detected application name")
    active_window: str = Field(default="", description="Active window title")
    visible_files: list[str] = Field(default_factory=list, description="Visible file names")
    visible_urls: list[str] = Field(default_factory=list, description="Visible URLs")
    terminal_output: str = Field(default="", description="Terminal text content")
    errors: list[str] = Field(default_factory=list, description="Visible error messages")
    buttons: list[str] = Field(default_factory=list, description="Visible button labels")
    selected_text: str = Field(default="", description="Selected or highlighted text")
    visible_elements: list[str] = Field(default_factory=list, description="Other UI elements")
    confidence: float = Field(default=0.0, ge=0.0, le=1.0, description="Confidence 0.0–1.0")
