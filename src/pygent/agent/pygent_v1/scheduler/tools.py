"""Pygent tools that submit signed scheduler tasks and events.

Tools never write ``tasks`` or ``runs`` directly. They only insert a signed
``submissions`` row; the independent daemon promotes or rejects it. Agent
authorship is represented by the agent HMAC key, so a compromised CLI writer
cannot forge an agent submission or approve a task.
"""

from __future__ import annotations

import asyncio
from typing import Any

from pygent.agent.pygent_v1.core.io import plain_object
from pygent.agent.pygent_v1.schema import RunConfig
from pygent.tool import (
    IdempotencyPolicy,
    SandboxExecutorSupport,
    ToolDefinition,
    ToolSideEffect,
    ToolSpec,
)
from pygent.tool.executors import ToolExecutionContext

from .keys import load_secret, sign
from .schedule import parse_schedule
from .store import (
    SchedulerStore,
    bind_scheduler_payload,
    scoped_submission_id,
    submission_payload,
)


def _spec(
    name: str,
    description: str,
    parameters: dict[str, object],
) -> ToolSpec:
    return ToolSpec(
        tool_id=f"pygent.v1.scheduler.{name}",
        version="1",
        definition=ToolDefinition(
            name=name,
            description=description,
            parameters=parameters,
        ),
        side_effect=ToolSideEffect.EXTERNAL,
        idempotency=IdempotencyPolicy.REQUIRES_KEY,
        resource_key="pygent.v1-scheduler",
        sandbox_profile="agent",
        timeout=30,
    )


SCHEDULE_TASK_TOOL_SPEC = _spec(
    "schedule_task",
    "Submit a task to the pygent_v1 scheduler for approval or execution.",
    {
        "type": "object",
        "properties": {
            "name": {"type": "string", "minLength": 1},
            "schedule": {
                "type": "string",
                "minLength": 1,
                "description": "every <n>[smhd], at <ISO>, daily HH:MM, or on <event>.",
            },
            "prompt": {"type": "string", "minLength": 1},
            "instructions": {
                "type": "string",
                "description": "Optional task-specific instructions.",
            },
            "session": {
                "type": "string",
                "description": "Optional scheduler session name override.",
            },
            "priority": {
                "type": "string",
                "enum": ["high", "normal", "low"],
                "description": (
                    "Bus priority; agent requests for high are normalized to normal. "
                    "Delivery is always fire-and-forget for agent submissions."
                ),
            },
        },
        "required": ["name", "schedule", "prompt"],
        "additionalProperties": False,
    },
)

EMIT_EVENT_TOOL_SPEC = _spec(
    "emit_event",
    "Emit a signed scheduler event that can trigger `on <event>` tasks.",
    {
        "type": "object",
        "properties": {
            "event": {"type": "string", "minLength": 1},
            "data": {"type": "object"},
        },
        "required": ["event"],
        "additionalProperties": False,
    },
)


SCHEDULER_TOOL_SPECS = (SCHEDULE_TASK_TOOL_SPEC, EMIT_EVENT_TOOL_SPEC)


class SchedulerToolExecutor:
    def __init__(
        self,
        config: RunConfig,
        *,
        store: SchedulerStore | None = None,
    ) -> None:
        self.config = config
        self.store = store or SchedulerStore.from_config(config)
        self.user_pygent_root = config.user_pygent_root
        self.sandbox_support = SandboxExecutorSupport(
            profiles=("agent",),
            durable_reconnect=True,
            deployment_fingerprint="pygent.v1:scheduler:v1",
        )

    async def execute(
        self, spec: ToolSpec, call: Any, context: ToolExecutionContext
    ) -> object:
        del context
        if not self.config.scheduler.agent_create_enabled:
            raise PermissionError(
                "agent scheduler tools are disabled; set scheduler.agent_create_enabled"
            )
        secret = load_secret(self.user_pygent_root, "agent")
        arguments = plain_object(call.arguments)
        name = spec.definition.name
        submission_id = str(
            getattr(call, "idempotency_key", None) or getattr(call, "call_id", "")
        )
        payload: dict[str, Any]
        if name == "schedule_task":
            payload = {
                "name": str(arguments.get("name") or ""),
                "schedule": str(arguments.get("schedule") or ""),
                "prompt": str(arguments.get("prompt") or ""),
                "instructions": str(arguments.get("instructions") or ""),
                "session": arguments.get("session"),
                "priority": str(arguments.get("priority") or "normal"),
            }
            if not payload["name"].strip():
                raise ValueError("schedule_task.name must be non-empty")
            if not payload["prompt"].strip():
                raise ValueError("schedule_task.prompt must be non-empty")
            parse_schedule(payload["schedule"])
            kind = "task"
        elif name == "emit_event":
            kind = "event"
            payload = {
                "event": str(arguments.get("event") or ""),
                "data": arguments.get("data") or {},
            }
            if not payload["event"].strip():
                raise ValueError("emit_event.event must be non-empty")
        else:
            raise ValueError(f"unsupported scheduler tool {name!r}")
        bound = bind_scheduler_payload(self.config, kind, payload)
        signature = sign(submission_payload(kind, "agent", bound), secret)
        submission = await asyncio.to_thread(
            self.store.submit,
            kind=kind,
            source="agent",
            payload=bound,
            signature=signature,
            submission_id=scoped_submission_id(bound["scope_id"], submission_id) or None,
        )
        return submission.to_dict()


__all__ = [
    "EMIT_EVENT_TOOL_SPEC",
    "SCHEDULER_TOOL_SPECS",
    "SCHEDULE_TASK_TOOL_SPEC",
    "SchedulerToolExecutor",
]
