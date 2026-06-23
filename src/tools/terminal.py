from __future__ import annotations

import logging
import os
import shlex
import subprocess
import time
from typing import Any

from src.tools.base import BaseTool, ToolResult

logger = logging.getLogger(__name__)

BLOCKED_PATTERNS: list[str] = [
    "rm -rf /",
    "rm -rf ~",
    "rm -rf .",
    "rm -rf *",
    "mkfs",
    "dd if=",
    "> /dev/sda",
    "> /dev/sdb",
    ":(){",
    "fork bomb",
    "chmod 777 /",
    "wget ",
    "curl ",
    "sudo ",
    "passwd",
]

BLOCKED_SUBSTRINGS: list[str] = [
    ">/dev/sd",
    "| shutdown",
    "| reboot",
    "| poweroff",
    "| halt",
]

MAX_COMMAND_LENGTH = 8192
DEFAULT_TIMEOUT = 120


def is_command_safe(command: str) -> tuple[bool, str]:
    lower = command.lower().strip()

    if len(command) > MAX_COMMAND_LENGTH:
        return False, f"Command exceeds max length ({len(command)} > {MAX_COMMAND_LENGTH})"

    for pattern in BLOCKED_PATTERNS:
        if pattern in lower:
            return False, f"Blocked pattern detected: {pattern}"

    for substr in BLOCKED_SUBSTRINGS:
        if substr in lower:
            return False, f"Blocked substring detected: {substr}"

    return True, ""


class TerminalTool(BaseTool):
    name = "terminal"

    def __init__(self) -> None:
        self._execution_log: list[dict[str, Any]] = []

    def execute(
        self,
        command: str,
        timeout: int = DEFAULT_TIMEOUT,
        workdir: str | None = None,
        env: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> ToolResult:
        safe, reason = is_command_safe(command)
        if not safe:
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"Safety check failed: {reason}",
                exit_code=-1,
                metadata={"command": command, "reason": reason},
            )

        cwd = workdir or os.getcwd()
        resolved_env = {**os.environ, **(env or {})}

        logger.info("Executing: %s (cwd=%s, timeout=%ds)", command, cwd, timeout)

        start = time.monotonic()
        try:
            result = subprocess.run(
                command,
                shell=True,
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=cwd,
                env=resolved_env,
            )
            elapsed = time.monotonic() - start
            stdout = result.stdout or ""
            stderr = result.stderr or ""

            success = result.returncode == 0
            tr = ToolResult(
                success=success,
                tool=self.name,
                stdout=stdout[:100_000],
                stderr=stderr[:50_000],
                exit_code=result.returncode,
                metadata={
                    "command": command,
                    "workdir": cwd,
                    "timeout": timeout,
                    "elapsed_seconds": round(elapsed, 3),
                },
            )

            self._execution_log.append(tr.metadata)
            self.log_execution(tr, command=command, workdir=cwd)
            return tr

        except subprocess.TimeoutExpired:
            elapsed = time.monotonic() - start
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"Command timed out after {timeout}s",
                exit_code=-1,
                metadata={
                    "command": command,
                    "workdir": cwd,
                    "timeout": timeout,
                    "elapsed_seconds": round(elapsed, 3),
                },
            )
        except Exception as e:
            elapsed = time.monotonic() - start
            return ToolResult(
                success=False,
                tool=self.name,
                error=str(e),
                exit_code=-1,
                metadata={
                    "command": command,
                    "workdir": cwd,
                    "elapsed_seconds": round(elapsed, 3),
                },
            )

    def validate_params(self, command: str = "", **kwargs: Any) -> list[str]:
        errors: list[str] = []
        if not command or not command.strip():
            errors.append("'command' is required and must be non-empty")
        if command and len(command) > MAX_COMMAND_LENGTH:
            errors.append(f"'command' exceeds max length {MAX_COMMAND_LENGTH}")
        return errors
