from __future__ import annotations

import json

import pytest

from pygent.agent.pygent_v1.orchestration.runtime_keys import RuntimeGenerationKey
from pygent.agent.pygent_v1.runtime.reminders import bootstrap, service
from pygent.agent.pygent_v1.schema import RunConfig


def test_observation_items_round_trip_and_validate(tmp_path):
    config = RunConfig(
        workspace_root=str(tmp_path),
        environment_observation_items=["skills", "cli", "skills"],
    )
    restored = RunConfig.from_dict(json.loads(json.dumps(config.to_dict())))
    assert restored.environment_observation_items == ("cli", "skills")
    assert RuntimeGenerationKey.from_config(
        restored
    ) == RuntimeGenerationKey.from_config(config)
    assert RuntimeGenerationKey.from_config(
        restored
    ) != RuntimeGenerationKey.from_config(RunConfig(workspace_root=str(tmp_path)))
    with pytest.raises(ValueError, match="Unknown environment observation item"):
        RunConfig.from_dict(
            {**config.to_dict(), "environment_observation_items": ["fs"]}
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("enabled", "items", "expected"),
    [
        (True, ("cli", "skills"), {"cli", "skills"}),
        (True, ("git",), {"git"}),
        (True, (), set()),
        (False, ("git", "cli", "skills"), set()),
    ],
)
async def test_observation_config_filters_startup_and_tool_checks(
    tmp_path, monkeypatch, enabled, items, expected
):
    startup = set()
    after_tools = set()

    def capture_initial(item, result):
        def collect(*args, **kwargs):
            startup.add(item)
            return result

        return collect

    monkeypatch.setattr(bootstrap, "capture_git_snapshot", capture_initial("git", None))
    monkeypatch.setattr(
        bootstrap, "collect_initial_cli", capture_initial("cli", (None, {}))
    )
    monkeypatch.setattr(
        bootstrap, "collect_initial_skills", capture_initial("skills", (None, {}))
    )
    monkeypatch.setattr(
        service, "detect_cli_changes", lambda *a, **kw: after_tools.add("cli")
    )
    monkeypatch.setattr(
        service, "detect_skill_changes", lambda *a, **kw: after_tools.add("skills")
    )
    reminders = service.ReminderService(
        RunConfig(
            workspace_root=str(tmp_path),
            pygent_root=str(tmp_path / "runtime"),
            environment_observation_enabled=enabled,
            environment_observation_items=items,
        )
    )
    monkeypatch.setattr(
        reminders, "_start_git_observation", lambda _: after_tools.add("git")
    )
    try:
        initial = await reminders.claim_initial("session", "turn")
        assert initial and "<workspace-root>" in initial
        await reminders.observe_after_tools(
            "session", bash_commands=("ls",), file_mutation=True, has_results=True
        )
        assert startup == expected
        assert after_tools == expected
    finally:
        await reminders.close()


@pytest.mark.asyncio
async def test_ready_snapshot_is_rebuilt_when_observation_is_disabled(tmp_path):
    config = RunConfig(
        workspace_root=str(tmp_path),
        pygent_root=str(tmp_path / "runtime"),
        environment_observation_items=("cli",),
    )
    enabled = service.ReminderService(config)
    preparation = enabled.prewarm_session("session")
    assert preparation is not None
    await preparation
    scope = enabled.scope("session")
    old = enabled.store.load_snapshot(scope)
    await enabled.close()

    config.environment_observation_enabled = False
    disabled = service.ReminderService(config)
    try:
        content = await disabled.claim_initial("session", "turn")
        assert content and "<workspace-root>" in content
        assert "<cli-context>" not in content
        assert disabled.store.load_snapshot(scope).snapshot_id != old.snapshot_id
    finally:
        await disabled.close()
