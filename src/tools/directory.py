from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path
from typing import Any

from src.tools.base import BaseTool, ToolResult
from src.tools.file_ops import _safe_path

logger = logging.getLogger(__name__)


class DirectoryTool(BaseTool):
    name = "directory"

    def __init__(self) -> None:
        self._rollback_log: list[dict[str, Any]] = []

    def execute(
        self,
        operation: str,
        path: str,
        **kwargs: Any,
    ) -> ToolResult:
        safe, reason = _safe_path(path)
        if not safe:
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"Path safety check failed: {reason}",
                exit_code=-1,
                metadata={"operation": operation, "path": path},
            )

        op_map = {
            "create": self._create,
            "create_if_not_exists": self._create_if_not_exists,
            "list": self._list,
            "delete": self._delete,
            "tree": self._tree,
        }

        handler = op_map.get(operation)
        if not handler:
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"Unknown directory operation: {operation}. Supported: {list(op_map.keys())}",
                exit_code=-1,
                metadata={"operation": operation},
            )

        try:
            result = handler(path=path, **kwargs)
            self.log_execution(result, operation=operation, path=path)
            return result
        except Exception as e:
            return ToolResult(
                success=False,
                tool=self.name,
                error=str(e),
                exit_code=-1,
                metadata={"operation": operation, "path": path},
            )

    def _create(self, path: str, **kwargs: Any) -> ToolResult:
        p = Path(path)
        if p.exists():
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"Path already exists: {path}",
                exit_code=-1,
                metadata={"path": path, "operation": "create"},
            )
        try:
            p.mkdir(parents=True, exist_ok=False)
            self._rollback_log.append({
                "operation": "create_directory",
                "path": str(p),
            })
            return ToolResult(
                success=True,
                tool=self.name,
                stdout=f"Created directory: {path}",
                exit_code=0,
                metadata={"path": path, "operation": "create"},
            )
        except Exception as e:
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"Create directory error: {e}",
                exit_code=-1,
                metadata={"path": path, "operation": "create"},
            )

    def _create_if_not_exists(self, path: str, **kwargs: Any) -> ToolResult:
        p = Path(path)
        if p.exists():
            return ToolResult(
                success=True,
                tool=self.name,
                stdout=f"Directory already exists: {path}",
                exit_code=0,
                metadata={"path": path, "operation": "create_if_not_exists", "already_existed": True},
            )
        try:
            p.mkdir(parents=True, exist_ok=True)
            return ToolResult(
                success=True,
                tool=self.name,
                stdout=f"Created directory: {path}",
                exit_code=0,
                metadata={"path": path, "operation": "create_if_not_exists", "already_existed": False},
            )
        except Exception as e:
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"Create directory error: {e}",
                exit_code=-1,
                metadata={"path": path, "operation": "create_if_not_exists"},
            )

    def _list(self, path: str, pattern: str = "*", **kwargs: Any) -> ToolResult:
        p = Path(path)
        if not p.exists():
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"Directory not found: {path}",
                exit_code=-1,
                metadata={"path": path, "operation": "list"},
            )
        if not p.is_dir():
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"Not a directory: {path}",
                exit_code=-1,
                metadata={"path": path, "operation": "list"},
            )
        try:
            entries = sorted([str(e.relative_to(p)) for e in p.glob(pattern)])
            listing = "\n".join(entries) if entries else "(empty)"
            return ToolResult(
                success=True,
                tool=self.name,
                stdout=f"Contents of {path} ({len(entries)} items):\n{listing}",
                exit_code=0,
                metadata={
                    "path": path,
                    "operation": "list",
                    "entries": entries,
                    "count": len(entries),
                },
            )
        except Exception as e:
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"List directory error: {e}",
                exit_code=-1,
                metadata={"path": path, "operation": "list"},
            )

    def _delete(self, path: str, recursive: bool = False, **kwargs: Any) -> ToolResult:
        p = Path(path)
        if not p.exists():
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"Directory not found: {path}",
                exit_code=-1,
                metadata={"path": path, "operation": "delete"},
            )
        if not p.is_dir():
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"Not a directory: {path}",
                exit_code=-1,
                metadata={"path": path, "operation": "delete"},
            )
        try:
            if recursive:
                shutil.rmtree(str(p))
            else:
                p.rmdir()
            self._rollback_log.append({
                "operation": "delete_directory",
                "path": str(p),
                "recursive": recursive,
            })
            return ToolResult(
                success=True,
                tool=self.name,
                stdout=f"Deleted directory: {path}" + (" (recursive)" if recursive else ""),
                exit_code=0,
                metadata={"path": path, "operation": "delete", "recursive": recursive},
            )
        except Exception as e:
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"Delete directory error: {e}",
                exit_code=-1,
                metadata={"path": path, "operation": "delete"},
            )

    def _tree(self, path: str, max_depth: int = 3, **kwargs: Any) -> ToolResult:
        p = Path(path)
        if not p.exists():
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"Directory not found: {path}",
                exit_code=-1,
                metadata={"path": path, "operation": "tree"},
            )
        if not p.is_dir():
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"Not a directory: {path}",
                exit_code=-1,
                metadata={"path": path, "operation": "tree"},
            )
        try:
            lines: list[str] = []
            prefix = ""

            def walk(dir_path: Path, depth: int, prefix: str) -> None:
                if depth > max_depth:
                    return
                entries = sorted(dir_path.iterdir(), key=lambda x: (not x.is_dir(), x.name))
                for i, entry in enumerate(entries):
                    is_last = i == len(entries) - 1
                    connector = "└── " if is_last else "├── "
                    lines.append(f"{prefix}{connector}{entry.name}")
                    if entry.is_dir():
                        new_prefix = prefix + ("    " if is_last else "│   ")
                        walk(entry, depth + 1, new_prefix)

            lines.append(f"{p.name}/")
            walk(p, 0, "")
            output = "\n".join(lines)
            return ToolResult(
                success=True,
                tool=self.name,
                stdout=output,
                exit_code=0,
                metadata={"path": path, "operation": "tree", "max_depth": max_depth},
            )
        except Exception as e:
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"Tree error: {e}",
                exit_code=-1,
                metadata={"path": path, "operation": "tree"},
            )

    def validate_params(self, operation: str = "", path: str = "", **kwargs: Any) -> list[str]:
        errors: list[str] = []
        valid_ops = {"create", "create_if_not_exists", "list", "delete", "tree"}
        if not operation:
            errors.append("'operation' is required")
        elif operation not in valid_ops:
            errors.append(f"Invalid operation '{operation}'. Valid: {sorted(valid_ops)}")
        if not path:
            errors.append("'path' is required")
        return errors
