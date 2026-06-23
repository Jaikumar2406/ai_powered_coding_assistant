from __future__ import annotations

import logging
from typing import Any

from src.state.agent_state import AgentState
from src.tools.registry import ToolRegistry, get_registry

logger = logging.getLogger(__name__)


def action_node(state: AgentState) -> AgentState:
    pipeline_index = state.get("pipeline_index", 0)
    registry: ToolRegistry = get_registry()
    plan: list[dict[str, Any]] = state.get("plan", [])
    execution_results: list[dict[str, Any]] = state.get("execution_results", [])
    start_index: int = len(execution_results)

    if not plan:
        return {
            **state,
            "execution_summary": "No plan steps to execute",
            "pipeline_index": pipeline_index + 1,
            "error": "Plan is empty",
        }

    steps_to_execute = plan[start_index:]

    if not steps_to_execute:
        return {
            **state,
            "execution_summary": _build_summary(execution_results),
            "pipeline_index": pipeline_index + 1,
            "error": None,
        }

    logger.info(
        "ActionAgent executing %d/%d plan steps (starting at index %d)",
        len(steps_to_execute),
        len(plan),
        start_index,
    )

    new_results = list(execution_results)
    all_succeeded = True

    for step_idx, step in enumerate(steps_to_execute):
        absolute_idx = start_index + step_idx
        description = step.get("description", f"Step {absolute_idx + 1}")

        logger.info(
            "Executing step %d/%d: [%s] %s",
            absolute_idx + 1,
            len(plan),
            step.get("tool", "?"),
            description,
        )

        result = registry.dispatch(step)
        result_dict = result.to_dict()
        result_dict["step_index"] = absolute_idx
        result_dict["step_description"] = description

        new_results.append(result_dict)

        if not result.success:
            logger.error(
                "Step %d failed: tool=%s error=%s",
                absolute_idx + 1,
                step.get("tool"),
                result.error,
            )
            all_succeeded = False
            break

    summary = _build_summary(new_results)

    return {
        **state,
        "execution_results": new_results,
        "execution_summary": summary,
        "current_step_index": len(new_results),
        "pipeline_index": pipeline_index + 1,
        "error": None if all_succeeded else new_results[-1].get("error"),
    }


def _build_summary(results: list[dict[str, Any]]) -> str:
    if not results:
        return "No steps executed"

    total = len(results)
    succeeded = sum(1 for r in results if r.get("success"))
    failed = total - succeeded

    lines: list[str] = [
        f"Executed {total} steps: {succeeded} succeeded, {failed} failed",
    ]
    for r in results:
        status = "✓" if r.get("success") else "✗"
        tool = r.get("tool", "?")
        desc = r.get("step_description", f"Step {r.get('step_index', '?')}")
        lines.append(f"  {status} [{tool}] {desc}")
        if r.get("error"):
            lines.append(f"     Error: {r['error']}")

    return "\n".join(lines)
