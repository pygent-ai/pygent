"""Run-scoped projection of tool output before persistence and model delivery."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from typing import Any

from pygent.agent.pygent_v1.core.io import plain_object
from pygent.agent.pygent_v1.core.redaction import redact_secrets
from pygent.agent.pygent_v1.tracing import EventStore
from pygent.tool.output import (
    MODEL_LIMIT,
    MODEL_PREVIEW,
    OutputStore,
    current_store,
)

from .deployment import WorkspaceToolExecutor

SPOOLED_TEXT_TOOL_NAMES = frozenset(
    {"bash", "powershell", "zsh", "terminal", "grep", "glob"}
)


class OutputExecutor(WorkspaceToolExecutor):
    """Resolve the run's private output store inside the admitted task."""

    def __init__(self, handler, service):
        super().__init__(handler)
        self.service = service

    async def execute(self, spec, call, context):
        if context.execution_id is None:
            return await super().execute(spec, call, context)
        turn = await self.service._turn_context(
            context.origin_execution_id or context.execution_id
        )
        directory = EventStore(turn.case_run_ref).run_dir / "tool_outputs"
        store = OutputStore(
            directory,
            redact_secrets,
            self.service.config.tool_output,
        )
        token = current_store.set(store)
        try:
            value = await super().execute(spec, call, context)
            if not isinstance(value, str):
                return value

            return project_tool_output(
                tool_name=spec.definition.name,
                args=plain_object(call.arguments),
                result=value,
                store=store,
                bash_full_output_allowlist=self.service.config.bash_full_output_allowlist,
            )
        finally:
            current_store.reset(token)
            with suppress(OSError):
                await asyncio.to_thread(store.prune)


def project_tool_output(
    *,
    tool_name: str,
    args: dict[str, Any],
    result: Any,
    store: OutputStore,
    bash_full_output_allowlist: list[str],
) -> Any:
    if tool_name not in SPOOLED_TEXT_TOOL_NAMES or not isinstance(result, str):
        return result
    result = store.redact(result)
    if tool_name == "bash":
        command = args.get("command")
        if isinstance(command, str) and _bash_command_matches_allowlist(
            command, bash_full_output_allowlist
        ):
            return result
    if MODEL_LIMIT.fits(result):
        return result

    metadata = store.metadata
    if metadata.get("output_path"):
        return {
            **metadata,
            "status": "truncated",
            "truncated": True,
            "preview_truncated": True,
            "preview": MODEL_PREVIEW.preview(result, tail=True),
        }

    try:
        output_path = store.save_redacted_text(result)
    except OSError:
        return {
            "truncated": True,
            "preview": MODEL_PREVIEW.preview(result),
            "error": "Could not persist tool output",
        }
    preview = MODEL_PREVIEW.preview(result, tail=tool_name not in {"grep", "glob"})
    return {
        **metadata,
        "preview_truncated": True,
        "status": "truncated",
        "truncated": True,
        "reason": f"{tool_name} output exceeded the model-visible result limit",
        "char_count": len(result),
        "line_count": len(result.splitlines()),
        "preview_line_count": len(preview.splitlines()),
        "preview": preview,
        "full_output_path": str(output_path.resolve()),
        "next_step": (
            f"Captured {tool_name} output is available at full_output_path. "
            "Use the read tool with file_path=full_output_path and offset/limit "
            "to inspect additional chunks only if needed."
        ),
    }


def _bash_command_matches_allowlist(command: str, allowlist: list[str]) -> bool:
    command = command.strip()
    if not command:
        return False
    for raw_entry in allowlist:
        entry = raw_entry.strip()
        if not entry:
            continue
        if command == entry or command.startswith(f"{entry} "):
            return True
    return False
