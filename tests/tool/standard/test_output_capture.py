from __future__ import annotations

import asyncio
import io
import sys
from pathlib import Path

import pytest

from pygent.tool.output import MODEL_PREVIEW, OutputPolicy, OutputStore, current_store
from pygent.tool.standard import BashTools, StandardTools
from pygent.tool.standard._shell_output import ShellOutput, capture_chunk


@pytest.mark.parametrize("step", [1, 5, 4096, 200000])
@pytest.mark.parametrize(
    ("data", "expected"),
    [
        (b"start\r\n" + b"10%\r" * 10000 + b"100%\n", "start\r\n100%\n"),
        (b"first\nsecond\x1b[1A\r\x1b[2K\x1b[32mnew\x1b[0m", "new\nsecond"),
        ("ab\bZ\n世界🌍".encode(), "aZ\n世界🌍"),
        ("hello\r\n".encode("utf-16") + "世界".encode(), "hello\r\n世界"),
        ("中文".encode("gb18030"), "中文"),
    ],
    ids=["progress", "cursor", "utf8", "mixed", "gb"],
)
def test_capture_is_independent_of_transport_chunks(tmp_path, data, expected, step):
    raw = io.BytesIO()
    output = ShellOutput(raw, tmp_path, 1024, len(data) * 2, "test")
    output.open_log()
    for start in range(0, len(data), step):
        capture_chunk(output, data[start : start + step], len(data) - start)
    output.finish()
    assert output.project(1024) == (expected, False)
    assert raw.getvalue() == data
    assert Path(output.path).read_bytes() == expected.encode()
    output.close()


def test_log_cap_does_not_freeze_live_output(tmp_path):
    token = current_store.set(OutputStore(tmp_path))
    try:
        capture = ShellOutput(io.BytesIO(), tmp_path, 128, 256, "test")
        capture.open_log()
        capture_chunk(capture, b"begin\n" + b"line\n" * 2000, 256)
        first = capture.snapshot()
        capture_chunk(capture, b"latest\n", 0)
        last = capture.snapshot()
        assert first["tail"] != last["tail"]
        assert last["tail"].endswith("latest\n")
        assert last["capture_truncated"] and last["log_truncated"]
        assert Path(last["output_path"]).stat().st_size == 256
        assert capture.raw.tell() == 256
        view, truncated = capture.project(128)
        assert truncated and view.startswith("begin") and view.endswith("latest\n")
        assert len(view.encode()) <= 128
        capture.close()
    finally:
        current_store.reset(token)


def test_head_tail_preview_bounds_long_lines():
    preview = MODEL_PREVIEW.preview("start" + "x" * 500000 + "error", tail=True)
    assert MODEL_PREVIEW.fits(preview)
    assert preview.startswith("start") and preview.endswith("error")


class PythonTools(BashTools):
    def _command_args(self, command):
        return [sys.executable, "-c", command]


@pytest.mark.asyncio
async def test_foreground_timeout_keeps_log_live_and_wait_does_not_cancel(tmp_path):
    token = current_store.set(OutputStore(tmp_path))
    try:
        async with PythonTools(workspace_root=tmp_path) as tools:
            task = await tools.bash(
                "import time;print('ready',flush=True);time.sleep(1);print('done')",
                timeout=0,
            )
            for _ in range(60):
                snapshot = await tools.tool_task_get(task.task_id, wait_seconds=0.02)
                if snapshot["output"] and "ready" in snapshot["output"]["tail"]:
                    break
                await asyncio.sleep(0)
            path = Path(snapshot["output"]["output_path"])
            assert path.read_text().strip() == "ready"
            final = await tools.tool_task_get(task.task_id, wait_seconds=5)
            assert final["result"]["status"] == "succeeded"
            assert path.read_text().splitlines() == ["ready", "done"]
    finally:
        current_store.reset(token)


@pytest.mark.asyncio
@pytest.mark.parametrize("name,pattern", [("glob", "*.py"), ("grep", "needle")])
async def test_query_uses_shared_task_control(tmp_path, name, pattern):
    (tmp_path / "a.py").write_text("needle")
    async with StandardTools(workspace_root=tmp_path) as tools:
        task = await getattr(tools.files, name)(pattern, is_background=True)
        final = await tools.bash.tool_task_get(task.task_id, wait_seconds=5)
        assert final["task"]["metadata"]["elapsed_seconds"] >= 0
        assert final["result"]["name"] == name
        assert "a.py" in final["result"]["output"]


@pytest.mark.asyncio
async def test_cancel_query_stops_original_search_once(tmp_path, monkeypatch):
    started = asyncio.Event()
    finished = asyncio.Event()
    starts = []

    async def search(*args):
        starts.append(args)
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            finished.set()

    async with StandardTools(workspace_root=tmp_path) as tools:
        monkeypatch.setattr(type(tools.files._search_service), "grep", search)
        task = await tools.files.grep("needle", timeout=0)
        await asyncio.wait_for(started.wait(), 2)
        running = await tools.bash.tool_task_get(task.task_id, wait_seconds=0.01)
        assert running["result"] is None
        stopped = await tools.bash.tool_task_stop(task.task_id)
        assert stopped["cancel_requested"]
        await asyncio.wait_for(finished.wait(), 2)
        final = await tools.bash.tool_task_get(task.task_id, wait_seconds=2)
        assert final["task"]["state"] == "cancelled"
        again = await tools.bash.tool_task_stop(task.task_id)
        assert again["task"]["state"] == "cancelled"
        assert len(starts) == 1


def test_log_creation_failure_still_returns_tail(tmp_path):
    path = tmp_path / "file"
    path.write_text("unmodified")
    output = ShellOutput(io.BytesIO(), path, 64, 128, "test")
    output.open_log()
    output.feed(b"hello\n")
    output.finish()
    assert output.error and output.path is None
    assert output.project(64) == ("hello\n", False)
    assert path.read_text() == "unmodified"
    output.close()


@pytest.mark.parametrize("step", [1, 13, 65536, 131072])
def test_decoder_preserves_utf16_surrogates_and_multiple_lines(step):
    from pygent.tool.standard._shell_decode import RecordDecoder

    text = "a" * 32766 + "\U0001f30d\n\u4e2d\u6587\n"
    data = text.encode("utf-16")
    decoder = RecordDecoder()
    records = []
    for i in range(0, len(data), step):
        records.extend(decoder.feed(data[i : i + step]))
    records.extend(decoder.feed(b"", final=True))
    assert "".join(records) == text


def test_cleanup_protects_active_stream_and_unrelated_files(tmp_path):
    import os

    policy = OutputPolicy(max_bytes=10, retention_seconds=60)
    unrelated = tmp_path / "other.log"
    unrelated.write_text("user data")
    active = OutputStore(tmp_path, policy=policy)
    stream = active.open_log("test")
    try:
        stream.write(b"active")
        stream.flush()
        old = OutputStore(tmp_path, policy=policy).save_redacted_text("old")
        os.utime(old, (1, 1))
        overflow = OutputStore(tmp_path, policy=policy).save_redacted_text("excess")
        current = OutputStore(tmp_path, policy=policy)
        latest = current.save_redacted_text("new")
        current.prune()
        assert latest.read_bytes() == b"new"
        assert Path(stream.name).exists()
        assert not old.exists()
        assert not overflow.exists()
        assert unrelated.read_text() == "user data"
    finally:
        stream.close()


def test_retention_expires_old_artifacts_without_pressure(tmp_path):
    import os

    policy = OutputPolicy(retention_seconds=10)
    artifact = OutputStore(tmp_path, policy=policy).save_redacted_text("old")
    os.utime(artifact, (1, 1))
    OutputStore(tmp_path, policy=policy).prune()
    assert not artifact.exists()


def test_store_does_not_trust_tampered_same_size_file(tmp_path):
    store = OutputStore(tmp_path)
    path = store.save_redacted_text("original")
    path.write_bytes(b"modified")
    assert store.save_redacted_text("original").read_bytes() == b"original"


def test_malformed_escape_boundaries(tmp_path):
    capture = ShellOutput(io.BytesIO(), tmp_path, 256, 8192, "test")
    for block in (b"\x1b[" + b"9" * 5000, b"C\r\x1b[2K", b"final\n", b"\x1b["):
        capture.feed(block)
    capture.finish()
    assert capture.project(256)[0] == "final\n"
    capture.close()

def test_terminal_window_tracks_repeated_lines_and_rewrites(tmp_path):
    from pygent.tool.standard import TerminalSession

    capture = ShellOutput(io.BytesIO(), tmp_path, 10, 512, "test")
    session = TerminalSession("id", None, None, capture, str(tmp_path))
    capture.feed(b"same\nsame\n")
    assert session.take_output() == ("same\nsame\n", False)
    assert session.take_output() == ("", False)
    capture.feed(b"same\n")
    assert session.take_output() == ("same\n", False)
    capture.feed(b"10%\r50%")
    assert session.take_output() == ("50%", False)
    capture.feed(b"\r90%")
    text, truncated = session.take_output()
    assert text.endswith("90%") and "50%" not in text and truncated
    capture.close()


def test_terminal_window_handles_multibyte_boundaries(tmp_path):
    from pygent.tool.standard import TerminalSession

    capture = ShellOutput(io.BytesIO(), tmp_path, 8, 512, "test")
    session = TerminalSession("id", None, None, capture, str(tmp_path))
    capture.feed("ab\n\u4e2d\n".encode())
    assert session.take_output() == ("ab\n\u4e2d\n", False)
    capture.feed("\u6587\n".encode())
    assert session.take_output() == ("\u6587\n", False)
    capture.close()
