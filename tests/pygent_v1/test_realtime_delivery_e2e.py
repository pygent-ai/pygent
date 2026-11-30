"""Full-chain realtime delivery tests against a scripted model endpoint.

Real ``PygentRuntimeService``, real agent graph, real fork reply, real
durable execution inbox and real session coordinator — the only stub is the
model wire: an in-process OpenAI-compatible endpoint serving scripted
completions. The chain under test is the one users experience: user input
rides the fork, lands as an exchange envelope, and must reach the main
agent's context — inside the running turn when one accepts it, through a
continuation turn otherwise — instead of stranding.
"""

from __future__ import annotations

import asyncio
import base64
import json
import sqlite3
import sys
import time
from collections.abc import Mapping
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from pygent.agent.pygent_v1.core.io import read_json
from pygent.agent.pygent_v1.orchestration.execution_host import LocalExecutionHost
from pygent.agent.pygent_v1.orchestration.models import TurnCommand
from pygent.agent.pygent_v1.runtime.realtime.envelope import EXCHANGE_MESSAGE_KIND
from pygent.agent.pygent_v1.runtime.realtime.speak import SPEAK_TOOL_NAME
from pygent.agent.pygent_v1.schema import build_run_config
from pygent.agent.pygent_v1.schema.models import RealtimeInteractionConfig
from pygent.agent.pygent_v1.sessions.manager import SessionManager
from pygent.core import ExecutionFailureError

_DRAFT = "重构完成,改动 A/B/C"
_FORK_REPLY = "收到,我看一下"
_ANSWER = "性能影响很小,已经做了缓存"


def _model_mapping(
    base_url: str, *, input_modalities: tuple[str, ...] = ("text",)
) -> dict[str, Any]:
    return {
        "connections": {
            "facade": {
                "provider": "e2e-scripted",
                "credential": {"none": True},
                "protocols": {
                    "openai_chat_completions": {"base_url": base_url}
                },
            }
        },
        "models": {
            "scripted": {
                "connection": "facade",
                "model_id": "scripted",
                "protocol": "openai_chat_completions",
                "capabilities": {
                    "modalities": {
                        "input": list(input_modalities),
                        "output": ["text"],
                    },
                    "streaming": {"output": []},
                    "tools": {
                        "call": True,
                        "choice": ["auto", "named", "none", "required"],
                        "parallel": False,
                    },
                    "structured_output": {
                        "json_object": False,
                        "json_schema": False,
                    },
                    "reasoning": {"supported": False, "controllable": False},
                    "limits": {
                        "context_tokens": 100_000,
                        "max_output_tokens": 4_096,
                    },
                },
            }
        },
        "model_groups": {"default": {"models": ["scripted"]}},
    }


def _speak_call_response(call_id: str, text: str) -> dict[str, Any]:
    return {
        "id": f"chatcmpl-{call_id}",
        "object": "chat.completion",
        "created": 1_700_000_000,
        "model": "scripted",
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": f"call-{call_id}",
                            "type": "function",
                            "function": {
                                "name": SPEAK_TOOL_NAME,
                                "arguments": json.dumps({"text": text}),
                            },
                        }
                    ],
                },
            }
        ],
        "usage": {
            "prompt_tokens": 16,
            "completion_tokens": 16,
            "total_tokens": 32,
        },
    }


def _text_response(text: str) -> dict[str, Any]:
    return {
        "id": "chatcmpl-text",
        "object": "chat.completion",
        "created": 1_700_000_000,
        "model": "scripted",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": text},
            }
        ],
        "usage": {
            "prompt_tokens": 16,
            "completion_tokens": 8,
            "total_tokens": 24,
        },
    }


def _tool_call_response(
    call_id: str, name: str, arguments: str
) -> dict[str, Any]:
    return {
        "id": f"chatcmpl-{call_id}",
        "object": "chat.completion",
        "created": 1_700_000_000,
        "model": "scripted",
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": f"call-{call_id}",
                            "type": "function",
                            "function": {"name": name, "arguments": arguments},
                        }
                    ],
                },
            }
        ],
        "usage": {
            "prompt_tokens": 16,
            "completion_tokens": 16,
            "total_tokens": 32,
        },
    }


async def _read_http_request(
    reader: asyncio.StreamReader,
) -> tuple[str, str, bytes] | None:
    request_line = await reader.readline()
    if not request_line:
        return None
    method, path, _version = request_line.decode("latin-1").split(" ", 2)
    content_length = 0
    while True:
        header = await reader.readline()
        if header in (b"\r\n", b"\n", b""):
            break
        name, _, value = header.decode("latin-1").partition(":")
        if name.strip().lower() == "content-length":
            content_length = int(value.strip())
    body = await reader.readexactly(content_length) if content_length else b""
    return method, path, body


class _ScriptedModelServer:
    """In-process OpenAI-compatible endpoint with a scripted FIFO.

    Entries are consumed in request arrival order; an entry with a gate holds
    its response until the test releases it, which is what makes "the fork
    finishes after the turn chain" reproducible deterministically.
    """

    def __init__(self, script: list[dict[str, Any]]) -> None:
        self.script = script
        self._cursor = 0
        self.received: asyncio.Queue[int] = asyncio.Queue()
        self.completed: asyncio.Queue[int] = asyncio.Queue()
        self.requests: list[dict[str, Any]] = []
        self._server: asyncio.Server | None = None
        self.url = ""

    async def start(self) -> None:
        self._server = await asyncio.start_server(
            self._serve_connection, "127.0.0.1", 0
        )
        port = self._server.sockets[0].getsockname()[1]
        self.url = f"http://127.0.0.1:{port}/v1"

    async def aclose(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()

    async def wait_received(self, count: int, timeout: float = 15.0) -> list[int]:
        return [
            await asyncio.wait_for(self.received.get(), timeout)
            for _ in range(count)
        ]

    async def _serve_connection(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            while True:
                request = await _read_http_request(reader)
                if request is None:
                    return
                method, path, body = request
                status, payload = await self._route(method, path, body)
                encoded = json.dumps(payload).encode("utf-8")
                writer.write(
                    (
                        f"HTTP/1.1 {status} OK\r\n"
                        "Content-Type: application/json\r\n"
                        f"Content-Length: {len(encoded)}\r\n"
                        "Connection: keep-alive\r\n\r\n"
                    ).encode("latin-1")
                    + encoded
                )
                await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionResetError):
            return
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except (ConnectionResetError, BrokenPipeError):
                pass

    async def _route(
        self, method: str, path: str, body: bytes
    ) -> tuple[int, dict[str, Any]]:
        if method == "GET" and path.endswith("/models"):
            return 200, {"object": "list", "data": []}
        if method == "POST" and path.endswith("/chat/completions"):
            index = self._cursor
            self._cursor += 1
            self.requests.append(json.loads(body))
            self.received.put_nowait(index)
            entry = (
                self.script[index]
                if index < len(self.script)
                else {"response": _text_response("done")}
            )
            gate = entry.get("gate")
            if isinstance(gate, asyncio.Event):
                await gate.wait()
            self.completed.put_nowait(index)
            return 200, entry["response"]
        return 404, {"error": {"message": f"unexpected {method} {path}"}}


async def _harness(
    tmp_path: Path,
    script: list[dict[str, Any]],
    *,
    input_modalities: tuple[str, ...] = ("text",),
) -> SimpleNamespace:
    server = _ScriptedModelServer(script)
    await server.start()
    config = build_run_config(
        workspace_root=tmp_path / "workspace",
        model_config_mapping=_model_mapping(
            server.url, input_modalities=input_modalities
        ),
        default_model_group="default",
        user_pygent_root=tmp_path / "home" / ".pygent_v1",
        system_prompt="You are a realtime coding assistant. The user sees only speak calls.",
    )
    config.realtime_interaction = RealtimeInteractionConfig(enabled=True)
    # The desktop preauthorizes speak for realtime sessions; the kernel ships
    # an empty preauthorization list by default.
    config.runtime_approvals.preauthorized_tools = ("speak",)
    manager = SessionManager(config)
    ref = manager.create(
        "chat",
        mode="pygent.v1-says",
        model_group_name="default",
        selected_model_key="scripted",
    )
    host = LocalExecutionHost(credential_environ={})
    return SimpleNamespace(
        server=server,
        config=config,
        manager=manager,
        session_id=ref.session_id,
        session_dir=ref.session_dir,
        host=host,
    )


async def _acquire_service(harness: SimpleNamespace) -> Any:
    lease = await harness.host.acquire_runtime(config=harness.config)
    service = lease.runtime.runtime_service
    await lease.release()
    return service


def _exchange_messages(harness: SimpleNamespace) -> list[dict[str, Any]]:
    """Exchange envelopes the main agent consumed, as persisted in history."""

    return [
        item
        for item in harness.manager.load(harness.session_id).history
        if isinstance(item, dict) and item.get("kind") == EXCHANGE_MESSAGE_KIND
    ]


def _speak_from_event(event: Any) -> str | None:
    def walk(node: Any) -> str | None:
        if isinstance(node, Mapping):
            if node.get("kind") == "pygent.v1.realtime.speak":
                data = node.get("data")
                if isinstance(data, Mapping) and "text" in data:
                    return str(data["text"])
            for value in node.values():
                found = walk(value)
                if found is not None:
                    return found
        elif isinstance(node, (list, tuple)):
            for value in node:
                found = walk(value)
                if found is not None:
                    return found
        return None

    return walk(event)


async def _speak_texts(service: Any, session_dir: str | Path) -> list[str]:
    """User-visible speech from the durable event journal, in emit order."""

    texts: list[str] = []
    for metadata_path in sorted(Path(session_dir).rglob("run_metadata.json")):
        execution_id = read_json(metadata_path, default={}).get(
            "runtime_execution_id"
        )
        if not execution_id:
            continue
        events = await service.history.events_after(
            execution_id=execution_id, after=-1, limit=4096
        )
        for event in events:
            text = _speak_from_event(event)
            if text is not None:
                texts.append(text)
    return texts


async def _answer_spoken(service: Any, session_dir: str | Path) -> bool:
    return _ANSWER in await _speak_texts(service, session_dir)


async def _eventually(predicate: Any, timeout: float = 20.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = predicate()
        if asyncio.iscoroutine(result):
            result = await result
        if result:
            return
        await asyncio.sleep(0.05)
    raise AssertionError("condition not met before timeout")


async def test_plain_turn_runs_to_completion(tmp_path: Path) -> None:
    """Control: the harness itself drives a plain realtime turn to completion."""

    harness = await _harness(
        tmp_path,
        script=[
            {"response": _speak_call_response("ack", "开始重构")},
            {"response": _text_response(_DRAFT)},
        ],
    )
    try:
        lease = await harness.host.acquire_runtime(
            config=harness.config, manager=harness.manager
        )
        turn = await harness.host.coordinator.submit_turn(
            lease=lease,
            command=TurnCommand(
                session_id=harness.session_id,
                message="帮我重构这个模块",
                case_id="chat",
                turn_id="turn-1",
                interactive_approvals=False,
            ),
        )
        output, _ = await asyncio.wait_for(turn.result(), 30)
        assert turn.status == "passed"
        assert output is not None
        texts = await _speak_texts(
            await _acquire_service(harness), harness.session_dir
        )
        assert texts == ["开始重构"]
    finally:
        await harness.host.aclose()
        await harness.server.aclose()


async def test_fork_reply_in_idle_session_drains_immediately(tmp_path: Path) -> None:
    harness = await _harness(
        tmp_path,
        script=[
            {"response": _speak_call_response("fork", _FORK_REPLY)},
            {"response": _speak_call_response("cont", _ANSWER)},
            {"response": _text_response("done")},
        ],
    )
    try:
        service = await _acquire_service(harness)

        outcome = await service.send_interrupt(
            manager=harness.manager,
            session_id=harness.session_id,
            input_id="i1",
            message="顺便问下,影响性能吗?",
        )
        assert outcome.speak_args is not None
        assert outcome.speak_args.text == _FORK_REPLY

        # The delivery hook must have submitted the continuation turn: the
        # model round after the fork sees the envelope in its opening context
        # and answers through speak — nothing strands.
        await _eventually(
            lambda: _answer_spoken(service, harness.session_dir)
        )
        texts = await _speak_texts(service, harness.session_dir)
        assert texts == [_ANSWER]
        history = harness.manager.load(harness.session_id).history
        assert "顺便问下,影响性能吗?" in str(history)
        assert not await harness.host.coordinator._has_pending_exchanges(
            harness.manager, harness.session_id
        )
    finally:
        await harness.host.aclose()
        await harness.server.aclose()


async def test_fork_reply_after_finalizer_chain_gets_delivered(
    tmp_path: Path,
) -> None:
    after_interrupt = asyncio.Event()
    fork_gate = asyncio.Event()
    harness = await _harness(
        tmp_path,
        script=[
            {"response": _speak_call_response("t1-ack", "开始重构")},
            {"response": _tool_call_response("t1-bash", "bash", '{"command": "echo hi"}')},
            # The draft is gated: while it is held, the test injects the
            # interrupt so the fork's model call is in flight when the turn
            # ends.
            {"response": _text_response(_DRAFT), "gate": after_interrupt},
            {"response": _speak_call_response("fork", _FORK_REPLY), "gate": fork_gate},
            {"response": _speak_call_response("final", _DRAFT)},
            {"response": _text_response("done")},
            {"response": _speak_call_response("cont", _ANSWER)},
            {"response": _text_response("done")},
        ],
    )
    try:
        service = await _acquire_service(harness)

        lease = await harness.host.acquire_runtime(
            config=harness.config, manager=harness.manager
        )
        turn1 = await harness.host.coordinator.submit_turn(
            lease=lease,
            command=TurnCommand(
                session_id=harness.session_id,
                message="帮我重构这个模块",
                case_id="chat",
                turn_id="turn-1",
                interactive_approvals=False,
            ),
        )
        assert await harness.server.wait_received(3) == [0, 1, 2]

        interrupt = asyncio.create_task(
            service.send_interrupt(
                manager=harness.manager,
                session_id=harness.session_id,
                input_id="i1",
                message="顺便问下,影响性能吗?",
            )
        )
        assert await harness.server.wait_received(1) == [3]

        # Release the turn's final round: it ends pure-text with an invisible
        # draft, the fork still mid-flight, so the plain finalizer round runs.
        after_interrupt.set()
        assert await harness.server.wait_received(2) == [4, 5]
        await asyncio.sleep(0.2)

        # The fork lands only now — after the whole chain ended. The delivery
        # hook drains the idle session: a continuation turn claims the
        # envelope in its opening context and answers through speak.
        fork_gate.set()
        assert await harness.server.wait_received(2) == [6, 7]
        await _eventually(lambda: _answer_spoken(service, harness.session_dir))
        await asyncio.wait_for(interrupt, 10)
        await turn1.result()

        outcome = await asyncio.wait_for(interrupt, 0.1)
        assert outcome.speak_args is not None
        assert outcome.speak_args.text == _FORK_REPLY

        assert turn1.status == "passed"
        texts = await _speak_texts(service, harness.session_dir)
        assert texts == ["开始重构", _DRAFT, _ANSWER]
        history = harness.manager.load(harness.session_id).history
        assert "顺便问下,影响性能吗?" in str(history)
        assert _DRAFT in str(history)
        assert not await harness.host.coordinator._has_pending_exchanges(
            harness.manager, harness.session_id
        )
    finally:
        await harness.host.aclose()
        await harness.server.aclose()


async def test_delivery_entry_starts_idle_realtime_turn(tmp_path: Path) -> None:
    """The unified entry routes an idle realtime session into a real turn."""

    harness = await _harness(
        tmp_path,
        script=[
            {"response": _speak_call_response("ack", "开始重构")},
            {"response": _text_response("done")},
        ],
    )
    try:
        delivery = await harness.host.deliver_user_message(
            config=harness.config,
            manager=harness.manager,
            message="帮我重构这个模块",
            session_id=harness.session_id,
            input_id="t1",
            interactive_approvals=False,
        )
        assert delivery.mode == "turn"
        assert delivery.turn is not None
        await asyncio.wait_for(delivery.turn.result(), 30)
        assert delivery.turn.status == "passed"
        texts = await _speak_texts(
            await _acquire_service(harness), harness.session_dir
        )
        assert texts == ["开始重构"]
    finally:
        await harness.host.aclose()
        await harness.server.aclose()


async def test_delivery_entry_interrupts_busy_realtime_session(
    tmp_path: Path,
) -> None:
    """Full user-experience chain through the unified entry: the first
    message starts a real turn; a second message while the lane is busy is
    routed to a real fork, whose envelope the running turn applies at its
    next step boundary and answers through speak — no continuation turn.
    """

    after_interrupt = asyncio.Event()
    harness = await _harness(
        tmp_path,
        script=[
            {"response": _speak_call_response("t1-ack", "开始重构")},
            {"response": _tool_call_response("t1-bash", "bash", '{"command": "echo hi"}')},
            # Held: turn1 stays mid-flight while the interrupt arrives and the
            # fork reply lands. The envelope is accepted into turn1's inbox.
            {"response": _text_response(_DRAFT), "gate": after_interrupt},
            {"response": _speak_call_response("fork", _FORK_REPLY)},
            # The wait-mode envelope applies after the draft and before the
            # turn can seal: turn1 gets another round and answers it.
            {"response": _speak_call_response("answer", _ANSWER)},
            {"response": _text_response("done")},
        ],
    )
    try:
        service = await _acquire_service(harness)
        delivery1 = await harness.host.deliver_user_message(
            config=harness.config,
            manager=harness.manager,
            message="帮我重构这个模块",
            session_id=harness.session_id,
            input_id="t1",
            interactive_approvals=False,
        )
        assert delivery1.mode == "turn"
        assert await harness.server.wait_received(3) == [0, 1, 2]

        delivery2 = await harness.host.deliver_user_message(
            config=harness.config,
            manager=harness.manager,
            message="顺便问下,影响性能吗?",
            session_id=harness.session_id,
            input_id="i2",
        )
        assert delivery2.mode == "interrupt"
        assert delivery2.turn is None
        assert delivery2.outcome is not None
        assert delivery2.outcome.speak_args is not None
        assert delivery2.outcome.speak_args.text == _FORK_REPLY
        assert await harness.server.wait_received(1) == [3]

        # Let turn1's held round return: the envelope is already in its inbox,
        # so the turn continues instead of ending on the pure-text draft.
        after_interrupt.set()
        assert await harness.server.wait_received(2) == [4, 5]
        await asyncio.wait_for(delivery1.turn.result(), 30)
        assert delivery1.turn.status == "passed"

        texts = await _speak_texts(service, harness.session_dir)
        assert texts == ["开始重构", _ANSWER]
        exchanges = _exchange_messages(harness)
        assert len(exchanges) == 1
        assert "顺便问下,影响性能吗?" in str(exchanges[0]["content"])
        assert _FORK_REPLY in str(exchanges[0]["content"])
        assert not await harness.host.coordinator._has_pending_exchanges(
            harness.manager, harness.session_id
        )
        # One turn, one fork: no continuation turn was needed.
        runs = sorted(Path(harness.session_dir).rglob("run_metadata.json"))
        assert len(runs) == 2
    finally:
        await harness.host.aclose()
        await harness.server.aclose()


async def test_interrupt_with_attachment_reaches_fork_and_main_agent(
    tmp_path: Path,
) -> None:
    """An image sent mid-turn is seen natively by the fork's single model
    call (inline base64 on the wire) and listed for the main agent in the
    exchange envelope and its checkpointed steering message."""

    after_interrupt = asyncio.Event()
    harness = await _harness(
        tmp_path,
        script=[
            {"response": _speak_call_response("t1-ack", "开始重构")},
            {"response": _text_response(_DRAFT), "gate": after_interrupt},
            {"response": _speak_call_response("fork", _FORK_REPLY)},
            {"response": _speak_call_response("answer", _ANSWER)},
            {"response": _text_response("done")},
        ],
        input_modalities=("text", "image"),
    )
    try:
        workspace = Path(harness.config.workspace_root)
        workspace.mkdir(parents=True, exist_ok=True)
        image = workspace / "shot.png"
        image.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)
        delivery1 = await harness.host.deliver_user_message(
            config=harness.config,
            manager=harness.manager,
            message="帮我重构这个模块",
            session_id=harness.session_id,
            input_id="t1",
            interactive_approvals=False,
        )
        assert delivery1.mode == "turn"
        assert await harness.server.wait_received(2) == [0, 1]

        delivery2 = await harness.host.deliver_user_message(
            config=harness.config,
            manager=harness.manager,
            message="这张图里的报错是什么?",
            session_id=harness.session_id,
            input_id="i2",
            attachments=["shot.png"],
        )
        assert delivery2.mode == "interrupt"
        assert delivery2.outcome is not None
        assert delivery2.outcome.speak_args is not None
        assert delivery2.outcome.speak_args.text == _FORK_REPLY
        assert await harness.server.wait_received(1) == [2]

        fork_request = harness.server.requests[2]
        fork_user = fork_request["messages"][-1]
        assert fork_user["role"] == "user"
        parts = fork_user["content"]
        assert isinstance(parts, list)
        texts = [part["text"] for part in parts if part.get("type") == "text"]
        assert any("这张图里的报错是什么?" in text for text in texts)
        assert any('path="shot.png"' in text for text in texts)
        images = [part for part in parts if part.get("type") == "image_url"]
        assert len(images) == 1
        expected = base64.b64encode(image.read_bytes()).decode("ascii")
        assert images[0]["image_url"]["url"] == f"data:image/png;base64,{expected}"

        after_interrupt.set()
        assert await harness.server.wait_received(2) == [3, 4]
        await asyncio.wait_for(delivery1.turn.result(), 30)
        assert delivery1.turn.status == "passed"

        exchanges = _exchange_messages(harness)
        assert len(exchanges) == 1
        content = str(exchanges[0]["content"])
        assert "这张图里的报错是什么?" in content
        assert '<attachment delivery="media" name="shot.png" path="shot.png"' in content
        assert list(exchanges[0]["data"]["attachments"]) == ["shot.png"]
    finally:
        await harness.host.aclose()
        await harness.server.aclose()


async def test_envelope_lands_at_tool_result_boundary(tmp_path: Path) -> None:
    """The interrupt arrives while turn1 is mid tool round: the envelope is
    applied after the tool result and before the next model call, which sees
    both. This is the boundary the 0.6.0 claim path used to crash on.
    """

    before_bash = asyncio.Event()
    harness = await _harness(
        tmp_path,
        script=[
            {"response": _speak_call_response("t1-ack", "开始重构")},
            # Held: the interrupt lands while turn1 waits for this tool call.
            {
                "response": _tool_call_response(
                    "t1-bash", "bash", '{"command": "echo hi"}'
                ),
                "gate": before_bash,
            },
            {"response": _speak_call_response("fork", _FORK_REPLY)},
            # Model call after the bash result: tool result + envelope.
            {"response": _speak_call_response("answer", _ANSWER)},
            {"response": _text_response("done")},
        ],
    )
    try:
        service = await _acquire_service(harness)
        delivery1 = await harness.host.deliver_user_message(
            config=harness.config,
            manager=harness.manager,
            message="帮我重构这个模块",
            session_id=harness.session_id,
            input_id="t1",
            interactive_approvals=False,
        )
        assert delivery1.mode == "turn"
        assert await harness.server.wait_received(2) == [0, 1]

        delivery2 = await harness.host.deliver_user_message(
            config=harness.config,
            manager=harness.manager,
            message="顺便问下,影响性能吗?",
            session_id=harness.session_id,
            input_id="i2",
        )
        assert delivery2.mode == "interrupt"
        assert delivery2.outcome is not None
        assert delivery2.outcome.speak_args is not None
        assert delivery2.outcome.speak_args.text == _FORK_REPLY
        assert await harness.server.wait_received(1) == [2]

        before_bash.set()
        assert await harness.server.wait_received(2) == [3, 4]
        await asyncio.wait_for(delivery1.turn.result(), 30)
        assert delivery1.turn.status == "passed"

        texts = await _speak_texts(service, harness.session_dir)
        assert texts == ["开始重构", _ANSWER]
        history = harness.manager.load(harness.session_id).history
        roles = [item.get("role") for item in history if isinstance(item, dict)]
        kinds = [item.get("kind") for item in history if isinstance(item, dict)]
        # ... speak round, bash round, then the envelope as a user-role message
        # right after the tool result, then the answering round.
        bash_index = next(
            index
            for index, item in enumerate(history)
            if isinstance(item, dict)
            and item.get("role") == "tool"
            and any(result.get("name") == "bash" for result in item.get("results", []))
        )
        assert roles[bash_index + 1] == "user"
        assert kinds[bash_index + 1] == EXCHANGE_MESSAGE_KIND
        assert len(_exchange_messages(harness)) == 1
        runs = sorted(Path(harness.session_dir).rglob("run_metadata.json"))
        assert len(runs) == 2
    finally:
        await harness.host.aclose()
        await harness.server.aclose()


async def test_restarted_host_reconciles_committed_turn_without_running_it_again(
    tmp_path: Path,
) -> None:
    harness = await _harness(tmp_path, [{"response": _text_response("already done")}])
    original = harness.host
    restarted = LocalExecutionHost(credential_environ={})
    try:
        session = harness.manager.create("chat", mode="chat")
        submit = {
            "config": harness.config,
            "manager": harness.manager,
            "session_id": session.session_id,
            "message": "one delivery",
            "input_id": "same-input",
            "interactive_approvals": False,
        }
        delivered = await original.deliver_user_message(**submit)
        assert delivered.turn is not None
        output, _ = await asyncio.wait_for(delivered.turn.result(), 10)
        assert output.content == "already done"
        execution_id = delivered.turn.execution_id
        store = original.coordinator.delivery_store(harness.manager)
        await original.aclose()

        # Leave the committed execution but remove the receipt to emulate a
        # host that stopped between the runtime commit and its inbox update.
        with store.transaction() as db:
            db.execute(
                "UPDATE deliveries SET receipt=NULL,owner=NULL,expires=0,due=0 "
                "WHERE lane=? AND key=?",
                (f"user:{session.session_id}", "same-input"),
            )

        replay = await asyncio.wait_for(restarted.deliver_user_message(**submit), 10)
        assert replay.turn is not None
        assert replay.turn.execution_id == execution_id
        assert (await replay.turn.result())[0].content == "already done"
        assert len(harness.server.requests) == 1
        history = harness.manager.load(session.session_id).history
        assert sum(item.get("data", {}).get("input_id") == "same-input" for item in history) == 1
    finally:
        await restarted.aclose()
        await original.aclose()
        await harness.server.aclose()


async def test_killed_host_turn_is_finalized_after_its_claim_expires(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = await _harness(
        tmp_path,
        [
            {"gate": asyncio.Event(), "response": _text_response("interrupted")},
            {"response": _text_response("next turn")},
        ],
    )
    session_id = harness.manager.create("chat", mode="chat").session_id
    submit = {
        "config": harness.config,
        "manager": harness.manager,
        "session_id": session_id,
        "interactive_approvals": False,
    }
    child = None
    try:
        child = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            """\
import asyncio
import json
import sys

from pygent.agent.pygent_v1.orchestration.execution_host import LocalExecutionHost
from pygent.agent.pygent_v1.schema import build_run_config
from pygent.agent.pygent_v1.sessions.manager import SessionManager

async def main():
    workspace, home, model_config, session_id, system_prompt = sys.argv[1:]
    config = build_run_config(
        workspace_root=workspace,
        user_pygent_root=home,
        model_config_mapping=json.loads(model_config),
        default_model_group="default",
        system_prompt=system_prompt,
    )
    host = LocalExecutionHost(credential_environ={})
    delivery = await host.deliver_user_message(
        config=config, manager=SessionManager(config), session_id=session_id,
        message="interrupted", input_id="interrupted", interactive_approvals=False,
    )
    await delivery.turn.result()

asyncio.run(main())
""",
            harness.config.workspace_root,
            harness.config.user_pygent_root,
            json.dumps(_model_mapping(harness.server.url)),
            session_id,
            harness.config.system_prompt,
        )
        assert await asyncio.wait_for(harness.server.received.get(), 15) == 0
        child.kill()
        await asyncio.wait_for(child.wait(), 5)

        store = harness.host.coordinator.delivery_store(harness.manager)
        lane = f"user:{session_id}"
        delivery = await store.run(store.get, lane, "interrupted")
        assert delivery["receipt"] is None
        prefix, execution_id = delivery["target"].split(":", 1)
        assert prefix == "turn"
        with store.transaction() as db:
            db.execute(
                "UPDATE deliveries SET expires=0 WHERE lane=? AND key=?",
                (lane, "interrupted"),
            )
        service = await _acquire_service(harness)
        # Keep the SQLite journal enabled while exercising a binding that
        # cannot resume its module graph, as in the reported configuration.
        durability_report = service.runtime._durability_report
        bound_for_recovery = asyncio.Event()

        def without_graph_recovery(*args: Any, **kwargs: Any) -> Any:
            bound_for_recovery.set()
            return replace(durability_report(*args, **kwargs), recovery_level="none")

        monkeypatch.setattr(service.runtime, "_durability_report", without_graph_recovery)
        await harness.host.recover_pending_messages(
            config=harness.config, manager=harness.manager
        )
        await asyncio.wait_for(bound_for_recovery.wait(), 5)
        recovering = await harness.host.coordinator.find_delivery_turn(execution_id)
        assert recovering is not None
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(recovering.wait_ready(), 0.2)
        snapshot = await (
            await service.runtime.get_execution_handle(execution_id)
        ).snapshot()
        assert not snapshot.status.terminal
        assert snapshot.phase.value == "starting"
        assert snapshot.owner_state.value == "active"
        assert (await store.run(store.get, lane, "interrupted"))["receipt"] is None

        # Expire the execution claim separately from the delivery claim.
        with closing(sqlite3.connect(service.history_path)) as db, db:
            db.execute(
                "INSERT OR IGNORE INTO execution_inboxes VALUES (?, 0, 0)",
                (execution_id,),
            )
            db.execute(
                "UPDATE execution_claims SET expires_at=0 WHERE execution_id=?",
                (execution_id,),
            )

        later = await harness.host.deliver_user_message(
            **submit, message="next", input_id="next"
        )
        assert later.turn is not None
        assert (await asyncio.wait_for(later.turn.result(), 10))[
            0
        ].content == "next turn"
        receipt = json.loads(
            (await store.run(store.get, lane, "interrupted"))["receipt"]
        )
        assert receipt["status"] == "error"
        assert receipt["execution_id"] == execution_id
        handle = await service.runtime.get_execution_handle(execution_id)
        with pytest.raises(ExecutionFailureError) as failure:
            await handle.result()
        assert failure.value.failure.kind == "execution_owner_lost"
        async with handle.subscribe() as subscription:
            events = [event async for event in subscription]
        assert events[-1].kind == "execution.failed"
        assert len(harness.server.requests) == 2
        with closing(sqlite3.connect(service.history_path)) as db:
            assert db.execute(
                "SELECT sealed FROM execution_inboxes WHERE execution_id=?",
                (execution_id,),
            ).fetchone() == (1,)
            assert (
                db.execute(
                    "SELECT 1 FROM execution_claims WHERE execution_id=?",
                    (execution_id,),
                ).fetchone()
                is None
            )
    finally:
        if child is not None and child.returncode is None:
            child.kill()
            await child.wait()
        await harness.host.aclose()
        await harness.server.aclose()


async def test_missing_attachment_is_rejected_without_blocking_later_turns(
    tmp_path: Path,
) -> None:
    harness = await _harness(tmp_path, [{"response": _text_response("next turn ran")}])
    restarted = LocalExecutionHost(credential_environ={})
    try:
        session = harness.manager.create("chat", mode="chat")
        scope = {
            "config": harness.config,
            "manager": harness.manager,
            "session_id": session.session_id,
            "interactive_approvals": False,
        }
        bad_input = {
            "input_id": "bad-attachment",
            "message": "read this file",
            "attachments": ("missing.txt",),
        }
        bad = await harness.host.deliver_user_message(**scope, **bad_input)
        assert bad.turn is not None
        with pytest.raises(ValueError, match="attachment file not found"):
            await asyncio.wait_for(bad.turn.result(), 5)
        assert bad.turn.execution_id is None

        following = await harness.host.deliver_user_message(
            **scope, input_id="next", message="continue"
        )
        assert following.turn is not None
        output, _ = await asyncio.wait_for(following.turn.result(), 5)
        assert output.content == "next turn ran"
        await harness.host.aclose()

        with pytest.raises(ValueError, match="attachment file not found"):
            await asyncio.wait_for(restarted.deliver_user_message(**scope, **bad_input), 5)
        assert len(harness.server.requests) == 1
    finally:
        await restarted.aclose()
        await harness.host.aclose()
        await harness.server.aclose()
