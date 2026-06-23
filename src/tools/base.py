from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class ToolResult:
    success: bool
    tool: str
    stdout: str = ""
    stderr: str = ""
    exit_code: int = 0
    error: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "tool": self.tool,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "exit_code": self.exit_code,
            "error": self.error,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ToolResult:
        return cls(
            success=data.get("success", False),
            tool=data.get("tool", ""),
            stdout=data.get("stdout", ""),
            stderr=data.get("stderr", ""),
            exit_code=data.get("exit_code", 0),
            error=data.get("error", ""),
            metadata=data.get("metadata", {}),
        )


class BaseTool(ABC):
    name: str

    @abstractmethod
    def execute(self, **kwargs: Any) -> ToolResult:
        ...

    def validate_params(self, **kwargs: Any) -> list[str]:
        return []

    def log_execution(self, result: ToolResult, **kwargs: Any) -> None:
        params = {k: v for k, v in kwargs.items() if k != "content"}
        logger.info(
            "Tool=%s | success=%s | exit=%d | params=%s",
            self.name,
            result.success,
            result.exit_code,
            params,
        )
        if result.stderr:
            logger.warning("Tool=%s stderr: %s", self.name, result.stderr[:500])
