"""User-wide scheduler routing with isolated, temporary workspaces."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from pygent.agent.pygent_v1.scheduler import (
    EMIT_EVENT_TOOL_SPEC,
    SCHEDULE_TASK_TOOL_SPEC,
    SchedulerDaemon,
    SchedulerStore,
    SchedulerToolExecutor,
    SubprocessTaskRunner,
    Task,
    TaskResult,
    bind_scheduler_payload,
    init_keys,
    load_secret,
    sign,
    submission_payload,
)
from pygent.agent.pygent_v1.schema import RunConfig, SchedulerConfig


def _config(tmp_path: Path, name: str) -> RunConfig:
    workspace = tmp_path / name
    workspace.mkdir()
    return RunConfig(
        workspace_root=str(workspace),
        user_pygent_root=str(tmp_path / "user"),
        agent_alias=f"agent-{name}",
        scheduler=SchedulerConfig(agent_create_enabled=True),
    )


def _command(task: Task, message: str) -> tuple[str, ...]:
    return (
        "host",
        "--workspace-root",
        task.workspace_root,
        "--agent",
        task.agent_alias,
        "session",
        "run",
        task.session,
        "-m",
        message,
    )


async def test_shared_queue_isolates_calls_sessions_and_events(tmp_path: Path) -> None:
    a, b = _config(tmp_path, "a"), _config(tmp_path, "b")
    init_keys(a.user_pygent_root)
    daemon = SchedulerDaemon(
        a,
        runner=SubprocessTaskRunner(command=_command),
        policy=SchedulerConfig(agent_create_enabled=True),
    )
    store = SchedulerStore.from_config(b)
    assert (
        store.path
        == daemon.store.path
        == tmp_path / "user/scheduler/pygent.v1-scheduler.sqlite3"
    )
    forged = {"scope_id": "fake", "workspace_root": "wrong", "agent_alias": "wrong"}
    for config in (a, b):
        executor = SchedulerToolExecutor(config)
        call = SimpleNamespace(
            call_id="same",
            arguments={
                **forged,
                "name": "job",
                "schedule": "on build",
                "prompt": "go",
                "session": "same",
            },
        )
        for _ in range(2):
            await executor.execute(SCHEDULE_TASK_TOOL_SPEC, call, None)  # type: ignore[arg-type]
    assert len(store.pending_submissions()) == 2
    daemon.run_once()
    tasks = {task.workspace_root: task for task in store.list_tasks()}
    assert tasks[a.workspace_root].scope_id != tasks[b.workspace_root].scope_id
    with patch(
        "subprocess.run",
        return_value=SimpleNamespace(returncode=0, stdout="", stderr=""),
    ) as run:
        for config in (b, a):
            task = tasks[config.workspace_root]
            assert task.agent_alias == config.agent_alias
            event = SimpleNamespace(
                call_id="emit",
                arguments={
                    **forged,
                    "event": "build",
                    "data": {"scope_id": "fake-data"},
                },
            )
            await SchedulerToolExecutor(config).execute(
                EMIT_EVENT_TOOL_SPEC,
                event,
                None,  # type: ignore[arg-type]
            )
            daemon.run_once()
            run.assert_called_once()
            argv = run.call_args.args[0]
            assert run.call_args.kwargs["cwd"] == config.workspace_root
            assert argv[:-1] == (
                "host",
                "--workspace-root",
                config.workspace_root,
                "--agent",
                config.agent_alias,
                "session",
                "run",
                "same",
                "-m",
            )
            assert task.scope_id in argv[-1] and "fake-data" not in argv[-1]
            assert store.list_runs(task_id=task.id)[0].status == "success"
            run.reset_mock()
    assert len(store.list_runs()) == 2


def test_explicit_store_rejects_unbound_task_and_event(tmp_path: Path) -> None:
    config = _config(tmp_path, "project")
    init_keys(config.user_pygent_root)
    store = SchedulerStore(tmp_path / "custom.sqlite3")
    daemon = SchedulerDaemon(
        config, store=store, runner=SubprocessTaskRunner(command=_command)
    )
    for kind, payload in (
        ("event", {"event": "build"}),
        (
            "task",
            {"name": "job", "prompt": "go", "schedule": "on build", "session": "same"},
        ),
    ):
        submission = store.submit(
            kind=kind,
            source="user",
            payload=payload,
            signature=sign(
                submission_payload(kind, "user", payload),
                load_secret(config.user_pygent_root, "user"),
            ),
        )
        daemon.run_once()
        row = store.submission(submission.id)
        assert row and row.status == "rejected"
    assert store.list_tasks() == []


def test_policy_and_dispatch_are_independent_of_startup_project(tmp_path: Path) -> None:
    a, b = _config(tmp_path, "a"), _config(tmp_path, "b")
    init_keys(a.user_pygent_root)
    b.scheduler.session = "project-b"
    daemon = SchedulerDaemon(a)
    store = daemon.store
    for kind, data in (
        ("task", {"name": "watch", "schedule": "on build", "prompt": "go"}),
        ("event", {"event": "build"}),
    ):
        payload = bind_scheduler_payload(b, kind, data)
        store.submit(
            kind=kind,
            source="agent",
            payload=payload,
            signature=sign(
                submission_payload(kind, "agent", payload),
                load_secret(b.user_pygent_root, "agent"),
            ),
        )
    daemon.run_once()
    (task,) = store.list_tasks()
    assert task.status == "needs_review" and task.session == "project-b"
    assert [s.kind for s in store.pending_submissions()] == ["event"]
    store.set_task_status(task.id, "approved")
    with patch(
        "subprocess.run",
        return_value=SimpleNamespace(returncode=0, stdout="", stderr=""),
    ) as run:
        SchedulerDaemon(a, runner=SubprocessTaskRunner(command=_command)).run_once()
        run.assert_called_once()
        assert run.call_args.kwargs["cwd"] == b.workspace_root
    assert not store.pending_submissions()


def test_host_event_requires_signed_source_scope(tmp_path: Path) -> None:
    a, b = _config(tmp_path, "a"), _config(tmp_path, "b")
    init_keys(a.user_pygent_root)
    daemon = SchedulerDaemon(a, runner=SubprocessTaskRunner(command=_command))
    store = SchedulerStore.from_config(b)
    key = load_secret(b.user_pygent_root, "user")
    for config in (a, b):
        task = bind_scheduler_payload(
            config, "task", {"name": "watch", "schedule": "on build", "prompt": "go"}
        )
        store.submit(
            kind="task",
            source="user",
            payload=task,
            signature=sign(submission_payload("task", "user", task), key),
        )
    daemon.run_once()
    tasks = {t.workspace_root: t for t in store.list_tasks()}
    foreign = tasks[a.workspace_root].scope_id
    local = tasks[b.workspace_root]
    raw = {"event": "build", "data": {"scope_id": foreign}}
    bound = bind_scheduler_payload(b, "event", {**raw, "scope_id": foreign})
    assert bound["scope_id"] == local.scope_id
    signature = sign(submission_payload("event", "user", bound), key)
    missing = store.submit(
        kind="event",
        source="user",
        payload=raw,
        signature=sign(submission_payload("event", "user", raw), key),
    )
    changed = store.submit(
        kind="event",
        source="user",
        payload={**bound, "scope_id": foreign},
        signature=signature,
    )
    with patch.object(daemon.runner, "run") as run:
        daemon.run_once()
        run.assert_not_called()
        assert store.list_runs() == []
        for item, status in ((missing, "rejected"), (changed, "quarantined")):
            row = store.submission(item.id)
            assert row and row.status == status
        store.submit(kind="event", source="user", payload=bound, signature=signature)
        run.return_value = TaskResult(exit_code=0)
        daemon.run_once()
        run.assert_called_once()
        (triggered,) = run.call_args.args
        assert triggered.id == local.id
        assert triggered.event_context == {
            "event": "build",
            "source_scope_id": local.scope_id,
        }
        assert [r.task_id for r in store.list_runs()] == [local.id]


def test_timer_uses_task_target_in_child_process(tmp_path: Path) -> None:
    a, b = _config(tmp_path, "a"), _config(tmp_path, "b")
    init_keys(a.user_pygent_root)
    probe = "import json,os,sys; print(json.dumps([os.getcwd(), *sys.argv[1:-1]]))"
    runner = SubprocessTaskRunner(
        command=lambda task, message: (
            sys.executable,
            "-I",
            "-c",
            probe,
            *_command(task, message)[1:],
        )
    )
    daemon = SchedulerDaemon(a, runner=runner)
    for config in (a, b):
        payload = bind_scheduler_payload(
            config,
            "task",
            {
                "name": "timer",
                "schedule": "at 2000-01-01",
                "prompt": "go",
            },
        )
        daemon.store.submit(
            kind="task",
            source="user",
            payload=payload,
            signature=sign(
                submission_payload("task", "user", payload),
                load_secret(config.user_pygent_root, "user"),
            ),
        )
    assert daemon.run_once()["tasks"] == 2
    tasks = {t.workspace_root: t for t in daemon.store.list_tasks()}
    for config in (a, b):
        (run,) = daemon.store.list_runs(task_id=tasks[config.workspace_root].id)
        assert run.status == "success"
        assert json.loads(run.output) == [
            config.workspace_root,
            "--workspace-root",
            config.workspace_root,
            "--agent",
            config.agent_alias,
            "session",
            "run",
            "scheduler",
            "-m",
        ]


def test_signed_host_target_tamper_and_deleted_workspace(tmp_path: Path) -> None:
    a, b = _config(tmp_path, "a"), _config(tmp_path, "b")
    init_keys(a.user_pygent_root)
    daemon = SchedulerDaemon(a, runner=SubprocessTaskRunner(command=_command))
    store = SchedulerStore.from_config(b)
    payload = bind_scheduler_payload(
        b,
        "task",
        {
            "name": "once",
            "schedule": "at 2000-01-01",
            "prompt": "go",
            "workspace_root": a.workspace_root,
            "agent_alias": a.agent_alias,
        },
    )
    signature = sign(
        submission_payload("task", "user", payload),
        load_secret(b.user_pygent_root, "user"),
    )
    store.submit(kind="task", source="user", payload=payload, signature=signature)
    bad = store.submit(
        kind="task",
        source="user",
        payload={**payload, "agent_alias": "other"},
        signature=signature,
    )
    Path(b.workspace_root).rmdir()
    with patch.object(daemon.runner, "run") as run:
        daemon.run_once()
        run.assert_not_called()
    rejected = store.submission(bad.id)
    assert rejected and rejected.status == "quarantined"
    (task,) = store.list_tasks()
    assert (task.workspace_root, task.agent_alias) == (b.workspace_root, b.agent_alias)
    (failed,) = store.list_runs()
    assert failed.status == "failed" and "workspace_root" in (failed.error or "")
