from __future__ import annotations

import logging
from typing import Any

from src.tools.base import BaseTool, ToolResult
from src.tools.terminal import TerminalTool
from src.tools.file_ops import FileTool
from src.tools.directory import DirectoryTool
from src.tools.git_tool import GitTool

logger = logging.getLogger(__name__)


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}
        self._register_defaults()

    def _register_defaults(self) -> None:
        self.register(TerminalTool())
        self.register(FileTool())
        self.register(DirectoryTool())
        self.register(GitTool())

    def register(self, tool: BaseTool) -> None:
        if not tool.name:
            raise ValueError(f"Tool must have a non-empty 'name': {type(tool).__name__}")
        self._tools[tool.name] = tool
        logger.debug("Registered tool: %s", tool.name)

    def get(self, name: str) -> BaseTool | None:
        return self._tools.get(name)

    def list_tools(self) -> list[str]:
        return sorted(self._tools.keys())

    def dispatch(self, step: dict[str, Any]) -> ToolResult:
        tool_name = step.get("tool", "")
        tool = self.get(tool_name)

        if not tool:
            return ToolResult(
                success=False,
                tool=tool_name,
                error=f"Unknown tool '{tool_name}'. Available: {self.list_tools()}",
                exit_code=-1,
            )

        params = {k: v for k, v in step.items() if k not in ("tool", "description")}

        validation_errors = tool.validate_params(**params)
        if validation_errors:
            return ToolResult(
                success=False,
                tool=tool_name,
                error=f"Parameter validation failed: {'; '.join(validation_errors)}",
                exit_code=-1,
                metadata={"step": step, "validation_errors": validation_errors},
            )

        logger.info(
            "Dispatching tool=%s params=%s",
            tool_name,
            {k: v if k != "content" else f"...({len(str(v))} chars)" for k, v in params.items()},
        )

        return tool.execute(**params)


_registry: ToolRegistry | None = None


def get_registry() -> ToolRegistry:
    global _registry
    if _registry is None:
        _registry = ToolRegistry()
    return _registry


def reset_registry() -> None:
    global _registry
    _registry = None
