"""Project structured tool results into the conversation without changing audit data."""

from __future__ import annotations

import json
import time
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from pygent.agent.pygent_v1.core.io import plain_data
from pygent.agent.pygent_v1.core.redaction import redact_secrets
from pygent.tool import MediaBlock, ToolResult
from pygent.tool.output import MODEL_LIMIT, MODEL_PREVIEW, OutputPolicy, OutputStore

from .output import SPOOLED_TEXT_TOOL_NAMES, log_notices, project_tool_output


def _duration(seconds: float) -> str:
    seconds = max(0, seconds)
    if 0 < seconds < 1:
        return f"{seconds:.2g}s"
    minutes, seconds = divmod(round(seconds), 60)
    return f"{minutes}m {seconds}s" if minutes else f"{seconds}s"


def _notices(value: dict[str, Any]) -> list[str]:
    lines = []
    for field, warning in (
        (
            "query_limit_reached",
            "Query limit reached. Increase limit or narrow the search.",
        ),
        ("lines_truncated", "Some matching lines were shortened."),
        ("capture_truncated", "Capture limit reached."),
        ("tail_truncated", "Showing latest output only."),
    ):
        if value.get(field):
            lines.append(f"[{warning}]")
    lines.extend(log_notices(value, show_path=True))
    return lines


def _preview(value: dict[str, Any]) -> str:
    shown, total = value.get("preview_line_count"), value.get("line_count")
    title = (
        f"Showing {shown} of {total} lines"
        if shown and total and shown < total
        else "Preview truncated"
    )
    lines = [f"[{title}]", value["preview"], *_notices(value)]
    if path := value.get("full_output_path"):
        lines.append(f"[Saved output: {path}]")
        if offset := value.get("next_offset"):
            lines.append(f"[Continue with read, offset={offset}]")
    if error := value.get("error"):
        lines.append(f"[{error}]")
    return "\n".join(lines)


def _diff(value: dict[str, Any], args: dict[str, Any]) -> str:
    records = value.get("diffs", [])
    if args.get("format") == "json" or value.get("format") == "json":
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    if "patch" in value or "patch_paths" in value:
        lines = [value.get("patch", value.get("preview", ""))]
        if value.get("truncated"):
            lines.append("[Patch truncated. Read individual patches:]")
            lines.extend(value.get("patch_paths", []))
        for warning in value.get("warnings", []):
            lines.append(f"[{warning['path']}: {warning['reason']}]")
        return "\n".join(lines) or "No changes."
    if not records:
        return "No changes."
    codes = {"write": "A", "edit": "M", "delete": "D"}
    lines = [f"Changes ({value['scope']}): {len(records)}"]
    for row in records:
        kind = row["change_type"]
        line = f"{codes.get(kind, kind)}  {row['path']}"
        if row.get("tool_call_id"):
            line += f"  ({row['tool_call_id']})"
        if not row.get("patch_available"):
            line += " [patch unavailable]"
        lines.append(line)
    return "\n".join(lines)


def _terminal(value: dict[str, Any]) -> str:
    lines = [f"status: {value['state']}"]
    text = redact_secrets(value.get("output") or "")
    if text:
        lines.append("output:\n" + MODEL_PREVIEW.preview(text, tail=True))
    else:
        lines.append("Input sent. No new output.")
    if value.get("window_truncated") or not MODEL_PREVIEW.fits(text):
        lines.append("[Terminal output truncated]")
        lines.extend(_notices(value))
    return "\n".join(lines)


@dataclass(frozen=True)
class ModelOutput:
    directory: Path
    policy: OutputPolicy
    bash_full_output_allowlist: list[str]

    def project(self, result: ToolResult, args: dict[str, Any]) -> ToolResult:
        if result.name == "read" and not any(
            isinstance(b, MediaBlock) for b in result.content
        ):
            return replace(result, content=())
        if result.status != "succeeded" or result.output is None:
            return result
        name = result.name
        if name not in SPOOLED_TEXT_TOOL_NAMES and name not in {
            "terminal_input",
            "tool_task_get",
            "tool_task_stop",
        }:
            return result
        output = self._render(name, plain_data(result.output), args)
        return replace(result, output=output)

    def _render(self, name: str, value: Any, args: dict[str, Any]) -> Any:
        if isinstance(value, dict):
            if name in {"tool_task_get", "tool_task_stop"}:
                return self._task(value)
            if name == "terminal_input":
                return _terminal(value)
            if name == "diff":
                value = _diff(value, args)
            elif value.get("truncated") and "preview" in value:
                return _preview(value)
        if not isinstance(value, str):
            return value
        if name in {"bash", "powershell", "zsh", "terminal"}:
            header, separator, body = value.partition("\noutput:\n")
            if separator and not body:
                return header
        # Also cover host executors and persisted tasks without a managed capture.
        if not MODEL_LIMIT.fits(value):
            store = OutputStore(self.directory, redact_secrets, self.policy)
            bounded = project_tool_output(
                tool_name=name,
                args=args,
                result=value,
                store=store,
                bash_full_output_allowlist=self.bash_full_output_allowlist,
            )
            if isinstance(bounded, dict):
                with suppress(OSError):
                    store.prune()
                return _preview(bounded)
            return bounded
        return value

    def _task(self, value: dict[str, Any]) -> str:
        final = value.get("result") or {}
        task = value.get("task") or final.get("task") or {}
        snapshot = value.get("output")
        info = snapshot if isinstance(snapshot, dict) else {}
        state = task.get("state", final.get("status", "unknown"))
        uncertain = final.get("error_kind") == "cancellation_uncertain"
        stopped = final.get("error_code") == "execution_stopped" or (
            uncertain and info.get("cleanup_complete") is True
        )
        lines = [f"status: {'stopped' if stopped else state}"]
        if task.get("task_id") and not final:
            lines.append(f"task_id: {task['task_id']}")
        elapsed = task.get("metadata", {}).get(
            "elapsed_seconds", info.get("elapsed_seconds")
        )
        if elapsed is not None:
            lines.append(f"elapsed: {_duration(elapsed)}")
        if uncertain or (stopped and final.get("side_effect_committed") is None):
            if not stopped:
                lines.append(
                    "Termination unconfirmed. The task may still be running. "
                    "Verify before retrying."
                )
            lines.append("Changes made before cancellation may remain.")
        elif value.get("cancel_requested") is False:
            lines.append("Cancellation was not requested.")
        elif value.get("cancel_requested") and not final:
            lines.append("Cancellation requested. Awaiting confirmation.")
        if (
            not uncertain
            and not stopped
            and (final.get("error") or final.get("error_kind"))
        ):
            lines.append(f"error: {final.get('error') or final['error_kind']}")
            if final.get("missing_capabilities"):
                lines.append(
                    "Missing capabilities: " + ", ".join(final["missing_capabilities"])
                )
            if final.get("side_effect_committed") is True:
                lines.append("Side effects already committed.")
        if final.get("output") is not None:
            output = self._render(final["name"], final["output"], {})
            lines.append(
                output
                if isinstance(output, str)
                else json.dumps(output, ensure_ascii=False)
            )
        elif final.get("content"):
            lines.append(json.dumps(final["content"], ensure_ascii=False))
        elif snapshot is not None:
            lines.extend(self._snapshot(snapshot, state))
        elif not task and not final:
            lines.append("Task not found.")
        return "\n".join(lines)

    def _snapshot(self, snapshot: Any, state: str) -> list[str]:
        if isinstance(snapshot, str):
            return [self._render("bash", snapshot, {})]
        if not isinstance(snapshot, dict) or "tail" not in snapshot:
            return [json.dumps(snapshot, ensure_ascii=False)]
        lines = []
        if state == "running" and snapshot.get("last_output_at"):
            quiet = time.time() - snapshot["last_output_at"]
            if quiet >= 10:
                lines.append(f"last_output: {_duration(quiet)} ago")
        if tail := snapshot.get("tail"):
            lines.append("latest output:\n" + MODEL_PREVIEW.preview(tail, tail=True))
        lines.extend(_notices(snapshot))
        return lines
