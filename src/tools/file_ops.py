from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path
from typing import Any

from src.tools.base import BaseTool, ToolResult

logger = logging.getLogger(__name__)

MAX_FILE_SIZE = 10 * 1024 * 1024
SYSTEM_DIRS = [
    "/etc", "/sys", "/proc", "/dev", "/boot",
    "C:\\Windows", "C:\\Program Files", "C:\\Program Files (x86)",
    "/usr", "/bin", "/sbin", "/lib",
]


def _is_system_path(path: str) -> bool:
    resolved = os.path.abspath(os.path.normpath(path))
    for sd in SYSTEM_DIRS:
        abs_sd = os.path.abspath(os.path.normpath(sd))
        common = os.path.commonpath([resolved, abs_sd])
        if os.path.normcase(common) == os.path.normcase(abs_sd):
            return True
    return False


def _safe_path(path: str, allow_system: bool = False) -> tuple[bool, str]:
    if not path or not path.strip():
        return False, "Path is empty"
    if not allow_system and _is_system_path(path):
        return False, f"Path resolves to a system directory: {path}"
    if ".." in path.split(os.sep):
        resolved = os.path.abspath(os.path.normpath(path))
        cwd = os.path.abspath(os.getcwd())
        if not resolved.startswith(cwd):
            return False, f"Path traversal detected: {path} -> {resolved}"
    return True, ""


class FileTool(BaseTool):
    name = "file"

    def __init__(self) -> None:
        self._rollback_log: list[dict[str, Any]] = []

    def execute(
        self,
        operation: str,
        path: str,
        content: str | None = None,
        encoding: str = "utf-8",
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
            "read": self._read,
            "write": self._write,
            "append": self._append,
            "delete": self._delete,
            "rename": self._rename,
            "copy": self._copy,
            "exists": self._exists,
            "info": self._info,
        }

        handler = op_map.get(operation)
        if not handler:
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"Unknown file operation: {operation}. Supported: {list(op_map.keys())}",
                exit_code=-1,
                metadata={"operation": operation},
            )

        try:
            result = handler(path=path, content=content, encoding=encoding, **kwargs)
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

    def _read(
        self, path: str, encoding: str = "utf-8", **kwargs: Any
    ) -> ToolResult:
        p = Path(path)
        if not p.exists():
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"File not found: {path}",
                exit_code=-1,
                metadata={"path": path, "operation": "read"},
            )
        if not p.is_file():
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"Not a file: {path}",
                exit_code=-1,
                metadata={"path": path, "operation": "read"},
            )
        size = p.stat().st_size
        if size > MAX_FILE_SIZE:
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"File too large ({size} bytes > {MAX_FILE_SIZE} bytes)",
                exit_code=-1,
                metadata={"path": path, "size": size},
            )
        try:
            text = p.read_text(encoding=encoding)
            return ToolResult(
                success=True,
                tool=self.name,
                stdout=text,
                exit_code=0,
                metadata={"path": path, "operation": "read", "size": size, "encoding": encoding},
            )
        except Exception as e:
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"Read error: {e}",
                exit_code=-1,
                metadata={"path": path, "operation": "read"},
            )

    def _write(
        self, path: str, content: str | None = "", encoding: str = "utf-8", **kwargs: Any
    ) -> ToolResult:
        p = Path(path)
        if p.exists() and not p.is_file():
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"Path exists and is not a file: {path}",
                exit_code=-1,
                metadata={"path": path, "operation": "write"},
            )

        backup = None
        if p.exists():
            try:
                backup = p.read_text(encoding=encoding)
            except Exception:
                backup = None

        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content or "", encoding=encoding)

            if backup is not None:
                self._rollback_log.append({
                    "operation": "write",
                    "path": str(p),
                    "previous_content": backup,
                })

            return ToolResult(
                success=True,
                tool=self.name,
                stdout=f"Written {len(content or '')} bytes to {path}",
                exit_code=0,
                metadata={
                    "path": path,
                    "operation": "write",
                    "bytes": len(content or ""),
                    "had_backup": backup is not None,
                },
            )
        except Exception as e:
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"Write error: {e}",
                exit_code=-1,
                metadata={"path": path, "operation": "write"},
            )

    def _append(
        self, path: str, content: str | None = "", encoding: str = "utf-8", **kwargs: Any
    ) -> ToolResult:
        p = Path(path)
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("a", encoding=encoding) as f:
                f.write(content or "")
            return ToolResult(
                success=True,
                tool=self.name,
                stdout=f"Appended {len(content or '')} bytes to {path}",
                exit_code=0,
                metadata={"path": path, "operation": "append", "bytes": len(content or "")},
            )
        except Exception as e:
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"Append error: {e}",
                exit_code=-1,
                metadata={"path": path, "operation": "append"},
            )

    def _delete(
        self, path: str, **kwargs: Any
    ) -> ToolResult:
        p = Path(path)
        if not p.exists():
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"File not found: {path}",
                exit_code=-1,
                metadata={"path": path, "operation": "delete"},
            )
        if p.is_dir():
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"Path is a directory, not a file: {path}. Use DirectoryTool.",
                exit_code=-1,
                metadata={"path": path, "operation": "delete"},
            )

        try:
            backup = p.read_text()
            p.unlink()
            self._rollback_log.append({
                "operation": "delete",
                "path": str(p),
                "previous_content": backup,
            })
            return ToolResult(
                success=True,
                tool=self.name,
                stdout=f"Deleted file: {path}",
                exit_code=0,
                metadata={"path": path, "operation": "delete"},
            )
        except Exception as e:
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"Delete error: {e}",
                exit_code=-1,
                metadata={"path": path, "operation": "delete"},
            )

    def _rename(
        self, path: str, dest: str = "", **kwargs: Any
    ) -> ToolResult:
        if not dest:
            return ToolResult(
                success=False,
                tool=self.name,
                error="'dest' is required for rename operation",
                exit_code=-1,
                metadata={"path": path, "operation": "rename"},
            )
        safe_dest, reason = _safe_path(dest)
        if not safe_dest:
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"Destination safety check failed: {reason}",
                exit_code=-1,
                metadata={"path": path, "dest": dest, "operation": "rename"},
            )

        src_p = Path(path)
        dst_p = Path(dest)
        if not src_p.exists():
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"Source not found: {path}",
                exit_code=-1,
                metadata={"path": path, "dest": dest, "operation": "rename"},
            )

        try:
            dst_p.parent.mkdir(parents=True, exist_ok=True)
            src_p.rename(dst_p)
            self._rollback_log.append({
                "operation": "rename",
                "source": str(src_p),
                "destination": str(dst_p),
            })
            return ToolResult(
                success=True,
                tool=self.name,
                stdout=f"Renamed {path} -> {dest}",
                exit_code=0,
                metadata={"path": path, "dest": dest, "operation": "rename"},
            )
        except Exception as e:
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"Rename error: {e}",
                exit_code=-1,
                metadata={"path": path, "dest": dest, "operation": "rename"},
            )

    def _copy(
        self, path: str, dest: str = "", **kwargs: Any
    ) -> ToolResult:
        if not dest:
            return ToolResult(
                success=False,
                tool=self.name,
                error="'dest' is required for copy operation",
                exit_code=-1,
                metadata={"path": path, "operation": "copy"},
            )
        safe_dest, reason = _safe_path(dest)
        if not safe_dest:
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"Destination safety check failed: {reason}",
                exit_code=-1,
                metadata={"path": path, "dest": dest, "operation": "copy"},
            )

        src_p = Path(path)
        dst_p = Path(dest)
        if not src_p.exists():
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"Source not found: {path}",
                exit_code=-1,
                metadata={"path": path, "dest": dest, "operation": "copy"},
            )

        try:
            dst_p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(src_p), str(dst_p))
            return ToolResult(
                success=True,
                tool=self.name,
                stdout=f"Copied {path} -> {dest}",
                exit_code=0,
                metadata={"path": path, "dest": dest, "operation": "copy"},
            )
        except Exception as e:
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"Copy error: {e}",
                exit_code=-1,
                metadata={"path": path, "dest": dest, "operation": "copy"},
            )

    def _exists(
        self, path: str, **kwargs: Any
    ) -> ToolResult:
        p = Path(path)
        exists = p.exists()
        return ToolResult(
            success=True,
            tool=self.name,
            stdout=f"File exists: {exists}" if exists else f"File does not exist: {path}",
            exit_code=0 if exists else 1,
            metadata={"path": path, "operation": "exists", "exists": exists},
        )

    def _info(
        self, path: str, **kwargs: Any
    ) -> ToolResult:
        p = Path(path)
        if not p.exists():
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"Path not found: {path}",
                exit_code=-1,
                metadata={"path": path, "operation": "info"},
            )
        stat = p.stat()
        import datetime
        info = {
            "path": str(p.resolve()),
            "size": stat.st_size,
            "is_file": p.is_file(),
            "is_dir": p.is_dir(),
            "modified": datetime.datetime.fromtimestamp(stat.st_mtime).isoformat(),
            "created": datetime.datetime.fromtimestamp(stat.st_ctime).isoformat(),
        }
        return ToolResult(
            success=True,
            tool=self.name,
            stdout=str(info),
            exit_code=0,
            metadata={"path": path, "operation": "info", "file_info": info},
        )

    def validate_params(self, operation: str = "", path: str = "", **kwargs: Any) -> list[str]:
        errors: list[str] = []
        valid_ops = {"read", "write", "append", "delete", "rename", "copy", "exists", "info"}
        if not operation:
            errors.append("'operation' is required")
        elif operation not in valid_ops:
            errors.append(f"Invalid operation '{operation}'. Valid: {sorted(valid_ops)}")
        if not path:
            errors.append("'path' is required")
        return errors
