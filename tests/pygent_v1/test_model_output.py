"""Contract tests for model-visible results and the audit boundary."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from pygent.agent.pygent_v1.graph import pipeline
from pygent.agent.pygent_v1.runtime.context import PygentContext
from pygent.agent.pygent_v1.runtime.model_output import ModelOutput
from pygent.agent.pygent_v1.schema import RunConfig
from pygent.core import AIMessage, ToolMessage
from pygent.tool import ToolCall, ToolResult
from pygent.tool.output import MODEL_LIMIT, OutputPolicy


@pytest.fixture
def view(tmp_path):
    return ModelOutput(tmp_path / "tool_outputs", OutputPolicy(), [])


def success(name, output):
    return ToolResult(call_id="c", name=name, status="succeeded", output=output)


def snapshot():
    return {
        "task": {
            "task_id": "t",
            "call_id": "original",
            "state": "running",
            "metadata": {"elapsed_seconds": 61},
        },
        "output": {
            "tail": "stage-one",
            "output_path": "demo.log",
            "elapsed_seconds": 3,
        },
        "result": None,
    }


@pytest.mark.asyncio
async def test_audit_retains_raw_snapshot_and_history_projects_once(
    tmp_path, monkeypatch
):
    async def execute_effect(*, operation, **kwargs):
        return SimpleNamespace(value=await operation())

    infra = SimpleNamespace(execute_effect=execute_effect)
    monkeypatch.setattr(pipeline, "active_infrastructure", lambda: infra)
    monkeypatch.setattr(pipeline.ToolAuditModule, "emit", AsyncMock())
    module = pipeline.ToolAuditModule(RunConfig(workspace_root=tmp_path))
    call = ToolCall(call_id="c", name="tool_task_get", arguments={"task_id": "t"})
    context = PygentContext(
        session_id="s",
        case_id="a",
        case_run_id="r",
        run_dir=str(tmp_path),
        turn_id="turn",
        messages=(AIMessage(tool_calls=(call,)),),
    )
    original = success(call.name, snapshot())
    message, _ = await module.forward(ToolMessage(results=(original,)), context)
    text = message.results[0].output
    assert "task_id: t" in text and "elapsed: 1m 1s" in text
    assert "metadata" not in text and "original" not in text and "3s" not in text
    assert text.count("stage-one") == text.count("demo.log") == 1
    assert original.output["task"]["call_id"] == "original"
    assert "original" in (tmp_path / "tool_results.jsonl").read_text(encoding="utf8")


@pytest.mark.parametrize("confirmed", [True, False, None])
def test_stop_requires_cleanup_evidence_and_retains_side_effect_warning(
    view, confirmed
):
    value = snapshot()
    value["cancel_requested"] = True
    value["task"]["state"] = "unknown"
    value["result"] = {
        "name": "bash",
        "task": value["task"],
        "error_kind": "cancellation_uncertain",
    }
    if confirmed is not None:
        value["output"]["cleanup_complete"] = confirmed
    for name in ("tool_task_stop", "tool_task_get"):
        text = view.project(success(name, value), {}).output
        assert ("status: stopped" in text) is bool(confirmed)
        assert ("Termination unconfirmed" in text) is not bool(confirmed)
        assert "may remain" in text and text.count("stage-one") == 1


def test_confirmed_cancellation_survives_missing_output_snapshot(view):
    value = {
        "task": {"state": "cancelled"},
        "result": {
            "name": "bash",
            "status": "cancelled",
            "error_kind": "cancelled",
            "error_code": "execution_stopped",
            "side_effect_committed": None,
        },
    }
    text = view.project(success("tool_task_stop", value), {}).output
    assert "status: stopped" in text and "may remain" in text
    assert "unknown" not in text and "error:" not in text


def test_final_result_wins_over_snapshot(view):
    data = snapshot()
    data["task"]["state"] = "succeeded"
    data["result"] = {"name": "bash", "output": "exit_code: 0\noutput:\ncomplete"}
    text = view.project(success("tool_task_get", data), {}).output
    assert text.count("complete") == 1 and "stage-one" not in text
    assert "demo.log" not in text and "exit_code: 0" in text


@pytest.mark.parametrize("name", ["glob", "grep", "web_fetch"])
def test_head_previews_are_readable_and_do_not_recurse(view, name):
    raw = "password=private\n" + "".join(f"row {i}\n" for i in range(249))
    text = view.project(success(name, raw), {}).output
    assert "120 of 250 lines" in text and "offset=121" in text
    assert "private" not in text and "preview_truncated" not in text
    (path,) = view.directory.iterdir()
    assert str(path) in text
    saved = path.read_text(encoding="utf8")
    assert "private" not in saved and "row 248" in saved
    assert view.project(success("read", saved), {}).output == saved


def test_partial_line_is_not_skipped(view):
    raw = "first\n" + "a" * 22000
    assert "offset=2]" in view.project(success("web_fetch", raw), {}).output


def test_query_limit_and_artifact_failure_remain_visible(tmp_path):
    view = ModelOutput(tmp_path, OutputPolicy(max_bytes=10), [])
    text = view.project(success("grep", "x\n" * 250), {}).output
    assert "Could not persist" in text and "offset=" not in text
    data = {
        "truncated": True,
        "query_limit_reached": True,
        "lines_truncated": True,
        "capture_truncated": True,
        "preview": "line",
    }
    text = view.project(success("glob", data), {}).output
    assert "Query limit" in text and "shortened" in text and "Capture limit" in text


def test_diff_modes_and_budget(view):
    row = {
        "change_type": "edit",
        "path": "demo.py",
        "patch_available": True,
        "tool_call_id": "origin",
        "patch_path": "internal.patch",
    }
    data = {"scope": "run", "count": 1, "diffs": [row]}
    text = view.project(success("diff", data), {}).output
    assert "M  demo.py  (origin)" in text and "internal.patch" not in text
    assert (
        json.loads(view.project(success("diff", data), {"format": "json"}).output)
        == data
    )
    assert view.project(success("diff", {"patch": "+abc"}), {}).output == "+abc"
    for fmt in ("summary", "json"):
        large = dict(data, count=500, diffs=[row] * 500)
        text = view.project(success("diff", large), {"format": fmt}).output
        assert MODEL_LIMIT.fits(text) and "Saved output" in text


def test_terminal_and_shell(view):
    result = success(
        "terminal_input", {"state": "running", "output": "", "backend": "pipe"}
    )
    assert (
        view.project(result, {}).output == "status: running\nInput sent. No new output."
    )
    for shell in ("bash", "powershell", "zsh"):
        result = success(shell, "exit_code: 0\noutput:\n")
        assert view.project(result, {}).output == "exit_code: 0"
    failure = ToolResult(
        call_id="c", name="terminal_input", status="failed", error="closed"
    )
    assert view.project(failure, {}) is failure


def test_shell_metadata_is_projected_once(view):
    from pygent.agent.pygent_v1.runtime.output import project_tool_output
    from pygent.tool.output import OutputStore

    store = OutputStore(view.directory)
    store.metadata.update(output_path="shell.log", exit_code=0)

    def project(text):
        return project_tool_output(
            tool_name="bash",
            args={},
            result=text,
            store=store,
            bash_full_output_allowlist=[],
        )

    assert project("ok") == "ok"
    store.metadata["output_truncated"] = True
    assert project("ok").count("shell.log") == 1
    long = project("exit_code: 0\noutput:\n" + "line\n" * 500)
    assert view.project(success("bash", long), {}).output.count("shell.log") == 1
    store.metadata["log_error"] = "disk full"
    assert "disk full" in project("ok") and "shell.log" not in project("ok")


def test_task_query_preserves_diff_json_and_actual_errors(view):
    data = snapshot()
    data["task"]["state"] = "succeeded"
    data["result"] = {
        "name": "diff",
        "output": {"format": "json", "scope": "run", "count": 0, "diffs": []},
    }
    text = view.project(success("tool_task_get", data), {}).output
    assert '"diffs":[]' in text
    data["task"]["state"] = "failed"
    data["result"] = {"name": "grep", "error": "invalid pattern"}
    text = view.project(success("tool_task_get", data), {}).output
    assert "status: failed" in text and "invalid pattern" in text
