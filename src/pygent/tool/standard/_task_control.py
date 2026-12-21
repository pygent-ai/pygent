"""Task control shared by native shell adapters and standard toolkits."""

from __future__ import annotations

from typing import Annotated, Any, cast

from pydantic import Field

from pygent.core import (
    JsonValue,
    active_infrastructure,
    current_infrastructure,
    thaw_json,
)
from pygent.core._tool_values import (
    ToolResult,
    ToolTask,
    _tool_result_content_to_value,
)
from pygent.tool.executors import ToolTaskManager, current_tool_execution
from pygent.tool.functional import tool
from pygent.tool.task_handle import ToolTaskHandle
from pygent.tool.types import IdempotencyPolicy, ToolSideEffect


class TaskControlTools:
    @property
    def task_manager(self) -> ToolTaskManager:
        raise NotImplementedError

    def _control_manager(self) -> ToolTaskManager:
        if active_infrastructure() is not None:
            manager = current_infrastructure().resolve_tool_task_manager()
            if manager is not None:
                return cast(ToolTaskManager, manager)
        return self.task_manager

    @tool(
        tool_id="standard.shell.task_get",
        version="3.0.0",
        side_effect=ToolSideEffect.READ,
        task_control=True,
    )
    async def tool_task_get(
        self,
        task_id: str,
        wait_seconds: Annotated[float, Field(ge=0, allow_inf_nan=False)] = 0,
    ) -> dict[str, Any]:
        """Get a task snapshot, captured output and any final result optionally waiting for completion."""
        manager = self._control_manager()
        result = await ToolTaskHandle(manager, task_id).wait(wait_seconds)
        task = result.task if result is not None else await manager.get_task(task_id)
        # New results already own the final output. Older records and
        # cancelled tasks can have a snapshot without a terminal payload.
        output = result.output if result is not None else None
        if output is None:
            output = await manager.get_output(task_id)
        elif current_tool_execution() is not None:
            # Keep the direct Python API compatible, without duplicating results in tool history.
            output = None
        return {
            "task": _task_json(task),
            "output": thaw_json(output),
            "result": _result_json(result),
        }

    @tool(
        tool_id="standard.shell.task_stop",
        version="3.0.0",
        side_effect=ToolSideEffect.WRITE,
        idempotency=IdempotencyPolicy.INHERENT,
        task_control=True,
    )
    async def tool_task_stop(self, task_id: str) -> dict[str, Any]:
        """Request task cancellation; the returned snapshot records confirmed state."""
        requested = await self._control_manager().cancel(task_id)
        snapshot = await self.tool_task_get(task_id)
        return {"cancel_requested": requested, **snapshot}


def _task_json(task: ToolTask | None) -> dict[str, Any] | None:
    if task is None:
        return None
    return {
        "task_id": task.task_id,
        "call_id": task.call_id,
        "tool_id": task.tool_id,
        "version": task.version,
        "state": task.state.value,
        "job_id": task.job_id,
        "metadata": thaw_json(cast(JsonValue, task.metadata)),
    }


def _result_json(result: ToolResult | None) -> dict[str, Any] | None:
    if result is None:
        return None
    return {
        "call_id": result.call_id,
        "name": result.name,
        "status": result.status,
        "task": _task_json(result.task),
        "output": thaw_json(result.output),
        "content": [_tool_result_content_to_value(item) for item in result.content],
        "error": result.error,
        "error_kind": result.error_kind,
        "error_code": result.error_code,
        "retryable": result.retryable,
        "side_effect_committed": result.side_effect_committed,
        "tool_id": result.tool_id,
        "tool_version": result.tool_version,
        "missing_capabilities": list(result.missing_capabilities),
    }
