from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from pygent.agent.pygent_v1.runtime.output import OutputExecutor
from pygent.agent.pygent_v1.runtime.service import _DiffExecutor
from pygent.agent.pygent_v1.schema import CaseRunRef
from pygent.agent.pygent_v1.tracing.diffing import DiffTool
from pygent.core._tool_values import ToolCall
from pygent.tool.executors import ToolExecutionContext
from pygent.tool.output import MODEL_LIMIT, OutputPolicy, current_store


def service(tmp_path):
    turn = SimpleNamespace(
        case_run_ref=CaseRunRef("s", "c", "r", str(tmp_path)), turn_id="t"
    )
    return SimpleNamespace(
        _turn_context=AsyncMock(return_value=turn),
        config=SimpleNamespace(
            workspace_root=tmp_path,
            bash_full_output_allowlist=[],
            tool_output=OutputPolicy(),
        ),
    )


@pytest.mark.asyncio
async def test_query_projection_reuses_redacted_artifact(tmp_path):
    runtime = service(tmp_path)

    def search(_):
        current_store.get().metadata.update(query_limit_reached=True)
        return "password=private\n" * 1000

    executor = OutputExecutor(search, runtime)
    context = ToolExecutionContext(
        execution_id="detached:1", origin_execution_id="parent"
    )
    spec = SimpleNamespace(definition=SimpleNamespace(name="grep"))
    call = ToolCall(call_id="call", name="grep", arguments={})
    result = await executor.execute(spec, call, context)
    assert result["query_limit_reached"] and result["preview_truncated"]
    assert "private" not in Path(result["full_output_path"]).read_text()
    assert result == await executor.execute(spec, call, context)
    assert len(list((tmp_path / "tool_outputs").iterdir())) == 1
    assert current_store.get() is None
    runtime._turn_context.assert_called_with("parent")


@pytest.mark.asyncio
async def test_diff_uses_origin_and_stops_after_limit(tmp_path, monkeypatch):
    path = tmp_path / "patch"
    path.write_text("x" * 500000)

    def records(self, scope):
        yield {"patch_path": str(path), "patch_available": True}
        pytest.fail("scanned past requested limit")

    monkeypatch.setattr(DiffTool, "_records", records)
    runtime = service(tmp_path)
    context = ToolExecutionContext(
        execution_id="detached:1", origin_execution_id="parent"
    )
    call = ToolCall(
        call_id="call", name="diff", arguments={"limit": 1, "format": "patch"}
    )
    result = await _DiffExecutor(runtime).execute(None, call, context)
    assert result["truncated"] and MODEL_LIMIT.fits(result["preview"])
    assert result["patch_paths"] == [str(path)]
    runtime._turn_context.assert_called_once_with("parent")


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["bash", "grep", "glob"])
async def test_large_output_survives_runner_validation(tmp_path, name):
    from pygent.tool.executors import ExecutorRegistry, ToolRunner
    from pygent.tool.functional import ToolKit
    from pygent.tool.standard import StandardTools

    runtime = service(tmp_path)
    registry = ExecutorRegistry()
    async with StandardTools(workspace_root=tmp_path) as tools:
        handler = tools.bash.bash if name == "bash" else getattr(tools.files, name)
        kit = ToolKit(handler)
        spec = kit.specs[0]

        async def large_output(_):
            return "begin\n" + "data\n" * 1000 + "end"

        registry.register(
            spec.tool_id, spec.version, OutputExecutor(large_output, runtime)
        )
        context = ToolExecutionContext(
            execution_id="detached:1", origin_execution_id="parent"
        )
        call = ToolCall(call_id="call", name=name, arguments={})
        result = (
            await ToolRunner().execute(spec, call, registry, context=context).result()
        )
        assert result.status == "succeeded", result.error
        assert result.output["truncated"]


@pytest.mark.asyncio
async def test_managed_process_returns_one_readable_log_across_task_queries(tmp_path):
    import sys

    from pygent.tool.executors import ExecutorRegistry, InMemoryToolTaskManager
    from pygent.tool.functional import ToolKit
    from pygent.tool.standard import BashTools, FileTools

    class PythonTools(BashTools):
        def _command_args(self, command):
            return [sys.executable, "-c", command]

    runtime = service(tmp_path)
    registry = ExecutorRegistry()
    manager = InMemoryToolTaskManager(registry)
    tools = PythonTools(workspace_root=tmp_path, task_manager=manager)
    kit = ToolKit(tools.bash)

    def register_tools(registrations, **kwargs):
        for spec, executor in registrations:
            registry.register(spec.tool_id, spec.version, executor)

    kit.register_into_runtime(
        SimpleNamespace(register_tools=register_tools),
        executor_factory=lambda spec, handler: OutputExecutor(handler, runtime),
    )

    async def execute(spec, call, context):
        from dataclasses import replace

        return await registry.execute(
            spec,
            call,
            replace(context, execution_id="detached:1", origin_execution_id="parent"),
        )

    try:
        task = await manager.submit(
            kit.specs[0],
            ToolCall(
                call_id="shell",
                name="bash",
                arguments={
                    "command": "print('first');print('password=private');print('row\\n'*500);print('last')"
                },
            ),
            execution=execute,
        )
        snapshot = await tools.tool_task_get(task.task_id, wait_seconds=5)
        result = snapshot["result"]
        assert result["status"] == "succeeded", result["error"]
        output = result["output"]
        assert "first" in output["preview"] and "last" in output["preview"]
        path = Path(output["output_path"])
        assert "private" not in path.read_text()
        files = FileTools(workspace_root=tmp_path)
        assert "row" in await files.grep("row", path=str(path), limit=1)
        assert "row" in str(await files.read(str(path), offset=250, limit=1))
        assert snapshot == await tools.tool_task_get(task.task_id)
        assert list(path.parent.iterdir()) == [path]
    finally:
        await manager.close(cancel=True)
        await tools.aclose()


@pytest.mark.asyncio
async def test_direct_diff_background(tmp_path):
    diff = DiffTool(
        case_run_ref=CaseRunRef("s", "c", "r", str(tmp_path)), workspace_root=tmp_path
    )
    task = await diff.forward(is_background=True)
    result = await task.wait(5)
    assert result.status == "succeeded", result.error
    assert result.output["count"] == 0


@pytest.mark.asyncio
async def test_query_hard_timeout_is_independent_of_wait(tmp_path):
    import asyncio

    from pygent.agent.pygent_v1.graph.core import PygentAgent
    from pygent.agent.pygent_v1.schema import RunConfig
    from pygent.tool.executors import ExecutorRegistry, ToolRunner
    from pygent.tool.standard import StandardTools

    config = RunConfig(
        workspace_root=str(tmp_path), tool_output={"query_timeout_seconds": 0.02}
    )
    restored = RunConfig.from_dict(config.to_dict())
    assert restored.tool_output == config.tool_output
    async with StandardTools(workspace_root=tmp_path) as tools:
        agent = SimpleNamespace(
            config=restored,
            _toolkit=tools.toolkit,
            _external_tools=(),
            realtime_interaction_enabled=False,
            interactive_approvals=False,
        )
        layer = PygentAgent.new_tool_layer(agent)
        specs = {s.definition.name: s for s in layer.tools}
        for name in ("grep", "glob", "diff"):
            assert specs[name].wait_timeout == 30
            assert specs[name].timeout == 0.02
        assert specs["bash"].timeout is None
        stopped = asyncio.Event()

        async def slow(*args):
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

        result = await asyncio.wait_for(
            ToolRunner()
            .execute(
                specs["grep"],
                ToolCall(call_id="slow", name="grep", arguments={"pattern": "xxx"}),
                ExecutorRegistry(),
                operation=slow,
            )
            .result(),
            1,
        )
        assert result.error_kind == "timeout"
        assert stopped.is_set()


@pytest.mark.parametrize("value", [0, -1, True, float("nan"), float("inf")])
def test_invalid_policy_rejected(value):

    with pytest.raises(ValueError):
        OutputPolicy(query_timeout_seconds=value)
    with pytest.raises(ValueError):
        OutputPolicy(max_bytes=value)
