from __future__ import annotations

import logging
from typing import Any

from src.state.agent_state import AgentState

logger = logging.getLogger(__name__)


def verification_node(state: AgentState) -> AgentState:
    pipeline_index = state.get("pipeline_index", 0)
    execution_results: list[dict[str, Any]] = state.get("execution_results", [])
    plan: list[dict[str, Any]] = state.get("plan", [])

    logger.info("=== VerificationAgent ===")
    logger.info("Plan steps: %d | Execution results: %d", len(plan), len(execution_results))

    if not execution_results:
        logger.warning("No execution results to verify")
        return {
            **state,
            "verification_result": "No execution results to verify",
            "verification_confidence": 0.0,
            "pipeline_index": pipeline_index + 1,
            "error": "Nothing to verify",
        }

    total_steps = len(execution_results)
    succeeded = sum(1 for r in execution_results if r.get("success"))
    failed = total_steps - succeeded

    failure_details: list[str] = []
    for r in execution_results:
        if not r.get("success"):
            desc = r.get("step_description", f"Step {r.get('step_index', '?')}")
            tool = r.get("tool", "?")
            err = r.get("error", "Unknown error")
            stderr = r.get("stderr", "")
            details = stderr[:300] if stderr else err
            failure_details.append(f"  [{tool}] {desc}: {details}")
            if r.get("exit_code", 0) != 0 and not r.get("error"):
                failure_details[-1] += f" (exit code: {r['exit_code']})"

    verification_lines: list[str] = [
        f"Verification complete: {succeeded}/{total_steps} steps succeeded",
    ]

    if succeeded == total_steps:
        verification_lines.append("All steps completed successfully.")
    else:
        verification_lines.append(f"{failed} step(s) failed:")
        verification_lines.extend(failure_details)
        exit_codes = [
            r.get("exit_code", -1)
            for r in execution_results
            if r.get("exit_code", 0) != 0
        ]
        if exit_codes:
            verification_lines.append(f"Non-zero exit codes: {exit_codes}")

    verification_text = "\n".join(verification_lines)
    confidence = succeeded / max(total_steps, 1)

    logger.info(
        "Verification: %s (confidence=%.2f)",
        verification_text.split("\n")[0],
        confidence,
    )

    return {
        **state,
        "verification_result": verification_text,
        "verification_confidence": confidence,
        "pipeline_index": pipeline_index + 1,
        "error": None if succeeded == total_steps else "Some steps failed",
    }
