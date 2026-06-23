from __future__ import annotations

import logging
import os
from typing import Any

from src.tools.base import BaseTool, ToolResult
from src.tools.terminal import TerminalTool

logger = logging.getLogger(__name__)

FORBIDDEN_GIT_COMMANDS: list[str] = [
    "git push --force",
    "git push -f",
    "git reset --hard HEAD~",
    "git reset --hard HEAD^",
    "git rebase",
    "git merge --no-ff",
    "git filter-branch",
    "git gc",
    "git prune",
]


def _is_git_command_safe(command: str) -> tuple[bool, str]:
    lower = command.lower().strip()
    if not lower.startswith("git"):
        return False, "Command does not start with 'git'"
    for forbidden in FORBIDDEN_GIT_COMMANDS:
        if forbidden in lower:
            return False, f"Forbidden git command: {forbidden}"
    return True, ""


class GitTool(BaseTool):
    name = "git"

    def __init__(self, workdir: str | None = None) -> None:
        self._terminal = TerminalTool()
        self._default_workdir = workdir or os.getcwd()

    def execute(
        self,
        command: str,
        workdir: str | None = None,
        timeout: int = 60,
        **kwargs: Any,
    ) -> ToolResult:
        safe, reason = _is_git_command_safe(command)
        if not safe:
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"Git safety check failed: {reason}",
                exit_code=-1,
                metadata={"command": command, "reason": reason},
            )

        cwd = workdir or self._default_workdir

        result = self._terminal.execute(
            command=command,
            timeout=timeout,
            workdir=cwd,
        )

        return ToolResult(
            success=result.success,
            tool=self.name,
            stdout=result.stdout,
            stderr=result.stderr,
            exit_code=result.exit_code,
            error=result.error,
            metadata={
                "command": command,
                "workdir": cwd,
                "timeout": timeout,
                **result.metadata,
            },
        )

    def validate_params(self, command: str = "", **kwargs: Any) -> list[str]:
        errors: list[str] = []
        if not command or not command.strip():
            errors.append("'command' is required and must be non-empty")
        if command and not command.strip().startswith("git"):
            errors.append("'command' must start with 'git'")
        return errors
