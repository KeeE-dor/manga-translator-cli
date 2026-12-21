"""Pipeline execution, event polling, cancellation, and model unloading for Koharu MCP."""

from __future__ import annotations

import time
from typing import Any, Callable, Optional, Sequence

from cli_anything.koharu.core.mcp_client import KoharuMcpClient, KoharuMcpError

VALID_STAGES: tuple[str, ...] = ("detect", "recognize", "inpaint", "translate")


def normalize_stages(stages: Sequence[str] | str) -> list[str]:
    """Validate and normalize Koharu pipeline stage names."""
    if isinstance(stages, str):
        raw_items = [part.strip().lower() for part in stages.split(",") if part.strip()]
    else:
        raw_items = []
        for item in stages:
            for part in str(item).split(","):
                cleaned = part.strip().lower()
                if cleaned:
                    raw_items.append(cleaned)

    if not raw_items:
        raise KoharuMcpError(
            f"At least one pipeline stage is required. Valid stages: {', '.join(VALID_STAGES)}.",
            error="invalid_stage",
            exit_code=2,
        )

    normalized: list[str] = []
    seen: set[str] = set()
    for stage in raw_items:
        if stage not in VALID_STAGES:
            raise KoharuMcpError(
                f"Unknown pipeline stage '{stage}'. Valid stages: {', '.join(VALID_STAGES)}.",
                error="invalid_stage",
                exit_code=2,
                details={"stage": stage, "valid_stages": list(VALID_STAGES)},
            )
        if stage not in seen:
            seen.add(stage)
            normalized.append(stage)
    return normalized


def normalize_target(target: str | dict[str, Any] = "project") -> str | dict[str, Any]:
    """Validate Koharu ``run.target`` strictly matching ``#[serde(deny_unknown_fields)]``."""
    if target == "project":
        return "project"
    if isinstance(target, dict):
        keys = set(target.keys())
        if keys == {"pages"} and isinstance(target["pages"], list) and target["pages"]:
            return {"pages": list(target["pages"])}
        if keys == {"blocks"} and isinstance(target["blocks"], list) and target["blocks"]:
            return {"blocks": list(target["blocks"])}
    raise KoharuMcpError(
        "Invalid pipeline target: expected 'project', {'pages': [...]}, or {'blocks': [...]}.",
        error="invalid_target",
        exit_code=2,
        details={"target": target},
    )


def run_stages(
    client: KoharuMcpClient,
    stages: Sequence[str] | str,
    target: str | dict[str, Any] = "project",
) -> dict[str, Any]:
    """Start a Koharu pipeline run via ``run``."""
    payload = {
        "target": normalize_target(target),
        "stages": normalize_stages(stages),
    }
    result = client.call_tool("run", payload)
    if isinstance(result, dict):
        return result
    if isinstance(result, int):
        return {"run": result}
    return {"run": result}


def _extract_wait_events(raw_result: Any) -> list[dict[str, Any]]:
    """Normalize ``wait`` tool response into a list of event dicts."""
    if isinstance(raw_result, list):
        return [ev for ev in raw_result if isinstance(ev, dict)]
    if isinstance(raw_result, dict):
        events = raw_result.get("events")
        if isinstance(events, list):
            return [ev for ev in events if isinstance(ev, dict)]
        if "kind" in raw_result:
            return [raw_result]
    return []


def _extract_failure_reason(outcome: Any, events: list[dict[str, Any]]) -> str:
    """Extract a human-readable failure reason from an ``ended`` outcome or prior events."""
    if isinstance(outcome, dict):
        for key in ("reason", "error", "message", "detail"):
            val = outcome.get(key)
            if val:
                return str(val)
    for ev in reversed(events):
        if ev.get("kind") == "failed":
            for key in ("reason", "error", "message", "detail"):
                val = ev.get(key)
                if val:
                    return str(val)
    return "unknown error"


def wait_run(
    client: KoharuMcpClient,
    run_id: int,
    timeout_sec: float = 1800.0,
    on_event: Optional[Callable[[dict[str, Any]], None]] = None,
    *,
    poll_interval_sec: float = 0.0,
) -> dict[str, Any]:
    """Poll Koharu ``wait`` until an ``ended`` event is received or ``timeout_sec`` elapses."""
    run_num = int(run_id)
    deadline = time.monotonic() + float(timeout_sec)
    all_events: list[dict[str, Any]] = []

    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise KoharuMcpError(
                f"Timed out waiting for Koharu run {run_num} after {timeout_sec}s.",
                error="pipeline_timeout",
                exit_code=1,
                details={"run": run_num, "events": all_events},
            )

        call_timeout = min(client.timeout_sec, max(1.0, remaining))
        raw = client.call_tool("wait", {"run": run_num}, timeout_sec=call_timeout)
        batch = _extract_wait_events(raw)

        for ev in batch:
            all_events.append(ev)
            if on_event is not None:
                on_event(ev)
            if ev.get("kind") == "ended":
                outcome = ev.get("outcome")
                outcome_kind = (
                    outcome.get("kind")
                    if isinstance(outcome, dict)
                    else (str(outcome) if outcome is not None else "done")
                )
                if outcome_kind == "failed":
                    reason = _extract_failure_reason(outcome, all_events)
                    raise KoharuMcpError(
                        f"Koharu pipeline run {run_num} failed: {reason}",
                        error="pipeline_failed",
                        exit_code=1,
                        details={
                            "run": run_num,
                            "outcome": outcome,
                            "reason": reason,
                            "events": all_events,
                        },
                    )
                return {
                    "run": run_num,
                    "outcome": outcome if isinstance(outcome, dict) else {"kind": outcome_kind},
                    "status": outcome_kind or "done",
                    "events": all_events,
                }

        if poll_interval_sec > 0:
            time.sleep(min(poll_interval_sec, max(0.0, deadline - time.monotonic())))


def stop_runs(client: KoharuMcpClient) -> Any:
    """Request cancellation of active Koharu runs via ``stop``."""
    return client.call_tool("stop", {})


def unload_models(client: KoharuMcpClient) -> Any:
    """Unload inference models from Koharu memory via ``unload``."""
    return client.call_tool("unload", {})
