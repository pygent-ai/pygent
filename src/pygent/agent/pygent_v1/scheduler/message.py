"""Scheduled-task execution message built with the core Prompt API."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime

from pygent.agent.pygent_v1.core.prompt import Prompt
from pygent.agent.pygent_v1.core.timefmt import format_current_time_line

SCHEDULER_GUIDANCE = (
    "You are executing a scheduled pygent_v1 task in an isolated session. "
    "Use the available tools to complete the task, then report the concrete "
    "result. Do not modify scheduler task definitions, signing keys, or the "
    "scheduler database."
)


def _indent(text: str) -> str:
    return "\n".join(f"  {line}" for line in str(text).splitlines())


def build_task_message(
    *,
    task_id: str,
    name: str,
    source: str,
    instructions: str,
    user_message: str,
    user_identity: str = "default",
    event_context: Mapping[str, str] | None = None,
    now: datetime | None = None,
) -> str:
    """Build the ``<task-context>`` message for one scheduler execution.

    ``event_context`` carries the trusted trigger coordinates of an event-run
    (event name and source scope id); the event ``data`` object is never
    rendered here.
    """

    timestamp = (now or datetime.now(UTC)).astimezone(UTC)
    instruction_body = SCHEDULER_GUIDANCE
    if instructions.strip():
        instruction_body = f"{instruction_body}\n\n{instructions}"
    time_block = Prompt(f"  {format_current_time_line(timestamp)}").wrap("time")
    instructions_block = Prompt(instruction_body).wrap("instructions", indent="  ")
    blocks = [
        f"  {Prompt.self_closing('task', id=task_id, name=name, source=source)}",
        f"  <user-identity>{Prompt(user_identity).escape()}</user-identity>",
        _indent(str(time_block)),
        _indent(str(instructions_block)),
    ]
    if event_context is not None:
        trigger = Prompt.self_closing(
            "event-context",
            event=event_context["event"],
            source_scope_id=event_context["source_scope_id"],
        )
        blocks.append(f"  {trigger}")
    blocks.append(f"  <user-message>{Prompt(user_message).escape()}</user-message>")
    body = "\n".join(blocks)
    return str(Prompt(body).wrap("task-context"))


__all__ = ["SCHEDULER_GUIDANCE", "build_task_message"]
