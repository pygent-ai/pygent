"""Direct Python calls can opt into the same managed query lifecycle."""

from __future__ import annotations

from uuid import uuid4

from pygent.core._tool_values import ToolCall
from pygent.tool.executors import InMemoryToolTaskManager, ToolExecutionError
from pygent.tool.functional import ToolKit
from pygent.tool.task_handle import ToolTaskHandle


async def run_query(handler, *, manager=None, **arguments):
    kit = ToolKit(handler)
    spec = kit.specs[0]
    wait = spec.resolve_wait_timeout(arguments)
    registry = kit.build_registry()
    if manager is None:
        manager = InMemoryToolTaskManager(registry)
    task = await manager.submit(
        spec,
        ToolCall(
            call_id=str(uuid4()),
            name=spec.definition.name,
            arguments=arguments,
        ),
        execution=registry.execute,
    )
    handle = ToolTaskHandle(manager, task.task_id)
    if arguments["is_background"]:
        return handle
    result = await handle.wait(wait)
    if result is None:
        return handle
    if result.status != "succeeded":
        raise ToolExecutionError(
            result.error or "query failed",
            kind=result.error_kind or "executor_error",
            code=result.error_code,
        )
    return result.output
