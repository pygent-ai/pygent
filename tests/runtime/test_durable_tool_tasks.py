from __future__ import annotations

import asyncio

import pytest

from pygent.runtime import LocalRuntime, SQLiteHistoryStore
from pygent.runtime.tasks import DurableToolTaskManager
from pygent.tool import (
    ExecutorRegistry,
    IdempotencyPolicy,
    LocalToolExecutor,
    MediaBlock,
    MediaSource,
    ToolCall,
    ToolDefinition,
    ToolOutput,
    ToolResultText,
    ToolSideEffect,
    ToolSpec,
    ToolTaskState,
)


def tool(
    *,
    side_effect: ToolSideEffect = ToolSideEffect.PURE,
    idempotency: IdempotencyPolicy = IdempotencyPolicy.INHERENT,
) -> ToolSpec:
    return ToolSpec(
        tool_id="tool.echo",
        version="1",
        definition=ToolDefinition(
            name="echo",
            description="Echo",
            parameters={"type": "object"},
        ),
        side_effect=side_effect,
        idempotency=idempotency,
    )


def call() -> ToolCall:
    return ToolCall(call_id="call-1", name="echo", arguments={"value": 1})


@pytest.mark.asyncio
async def test_durable_tool_task_persists_admission_and_terminal_result(tmp_path):
    registry = ExecutorRegistry()
    spec = tool()
    registry.register(
        spec.tool_id,
        spec.version,
        LocalToolExecutor(
            lambda arguments: ToolOutput(
                output={"echo": arguments["value"]},
                content=(
                    ToolResultText("image restored"),
                    MediaBlock(
                        media_type="image",
                        mime_type="image/png",
                        source=MediaSource.resource(
                            "media://image-1",
                            sha256="0" * 64,
                            size_bytes=8,
                        ),
                    ),
                ),
            )
        ),
    )
    path = tmp_path / "history.sqlite3"
    async with SQLiteHistoryStore(path) as history:
        manager = DurableToolTaskManager(history, registry)
        runtime = LocalRuntime()
        runtime.attach_tool_task_manager(manager)
        snapshot = await manager.submit(spec, call())
        result = await runtime.get_tool_result(snapshot.task_id, wait=True)
        assert result is not None and result.status == "succeeded"
        assert result.output["echo"] == 1
        assert result.content[0] == ToolResultText("image restored")
        assert await runtime.get_tool_task(snapshot.task_id) is not None
        await runtime.close()

    async with SQLiteHistoryStore(path) as restored:
        manager = DurableToolTaskManager(restored, registry)
        snapshot = await manager.get_task(snapshot.task_id)
        result = await manager.get_result(snapshot.task_id)
        assert snapshot is not None and snapshot.state is ToolTaskState.SUCCEEDED
        assert result is not None and result.output["echo"] == 1
        assert result.content[0] == ToolResultText("image restored")
        assert result.content[1].source.uri == "media://image-1"


@pytest.mark.asyncio
@pytest.mark.parametrize("confirmed", [True, False])
async def test_cancellation_preserves_effect_uncertainty(tmp_path, confirmed):
    from pygent.tool.executors import current_tool_execution

    entered = asyncio.Event()
    registry = ExecutorRegistry()
    spec = tool(
        side_effect=ToolSideEffect.EXTERNAL,
        idempotency=IdempotencyPolicy.NOT_IDEMPOTENT,
    )

    async def execute(arguments):
        entered.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            if confirmed:
                current_tool_execution().confirm_stopped()
            raise

    registry.register(spec.tool_id, spec.version, LocalToolExecutor(execute))
    async with SQLiteHistoryStore(tmp_path / "history.sqlite3") as history:
        manager = DurableToolTaskManager(history, registry)
        task = await manager.submit(spec, call())
        await entered.wait()
        assert await manager.cancel(task.task_id) is True
        result = await manager.get_result(task.task_id)

    expected = ToolTaskState.CANCELLED if confirmed else ToolTaskState.UNKNOWN
    assert result is not None and result.status == expected.value
    assert result.side_effect_committed is None
    assert result.task is not None and result.task.state is expected
    assert result.error_code == ("execution_stopped" if confirmed else None)
