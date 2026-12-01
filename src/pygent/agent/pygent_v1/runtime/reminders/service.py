from __future__ import annotations

import asyncio
from functools import partial
from pathlib import Path
from typing import Any

from pygent.agent.pygent_v1.core.io import read_json
from pygent.agent.pygent_v1.schema import RunConfig
from pygent.agent.pygent_v1.schema.models import ENVIRONMENT_OBSERVATION_ITEMS

from .bootstrap import build_initial_snapshot
from .cli_context import detect_cli_changes
from .git_context import detect_git_change
from .models import BootstrapStatus, ReminderScope, ReminderSection
from .rendering import render_context_body
from .skills_context import detect_skill_changes
from .store import ReminderStateStore


class ReminderService:
    """Session bootstrap and runtime observations."""

    def __init__(
        self,
        config: RunConfig,
        *,
        store: ReminderStateStore | None = None,
    ) -> None:
        self.config = config
        self.store = store or ReminderStateStore()
        self._preparations: dict[str, asyncio.Task[None]] = {}
        self._observations: dict[str, asyncio.Task[ReminderSection | None]] = {}
        self._queued_observations: set[str] = set()
        self._locks: dict[str, asyncio.Lock] = {}
        self._closed = False

    def scope(self, session_id: str) -> ReminderScope:
        session_dir = Path(self.config.pygent_root) / "sessions" / session_id
        user_pygent_root = Path(self.config.user_pygent_root or Path.home() / ".pygent_v1")
        project_pygent_root = Path(self.config.pygent_root)
        return ReminderScope(
            session_id=session_id,
            session_dir=session_dir,
            workspace_root=Path(self.config.workspace_root),
            cli_bash_presets=tuple(self.config.cli_bash_presets),
            user_skills_dir=(user_pygent_root / "skills").expanduser().resolve(),
            project_skills_dir=(project_pygent_root / "skills").expanduser().resolve(),
            workspace_runtime_dir=self.config.workspace_runtime_dir,
            observation_items=(
                tuple(self.config.environment_observation_items)
                if self.config.environment_observation_enabled
                else ()
            ),
        )

    def prewarm_session(self, session_id: str) -> asyncio.Task[None] | None:
        if self._closed:
            raise RuntimeError("ReminderService is closed")
        scope = self.scope(session_id)
        state = self.store.load_bootstrap(scope)
        status = state["status"]
        if status in {BootstrapStatus.CLAIMED.value, BootstrapStatus.CONSUMED.value}:
            return None
        if status == BootstrapStatus.READY.value and self._snapshot_matches(
            scope, state
        ):
            return None
        if status == BootstrapStatus.PENDING.value and self._has_existing_user_history(
            scope
        ):
            state["status"] = BootstrapStatus.CONSUMED.value
            self.store.save_bootstrap(scope, state)
            return None
        existing = self._preparations.get(session_id)
        if existing is not None and not existing.done():
            return existing
        task = asyncio.create_task(
            self._prepare(scope), name=f"pygent.v1-reminder-prewarm:{session_id}"
        )
        self._preparations[session_id] = task
        task.add_done_callback(partial(self._discard_preparation, session_id))
        return task

    async def claim_initial(self, session_id: str, turn_id: str) -> str | None:
        task = self.prewarm_session(session_id)
        if task is not None:
            await asyncio.shield(task)
        scope = self.scope(session_id)
        async with self._lock(session_id):
            state = self.store.load_bootstrap(scope)
            status = state["status"]
            if status == BootstrapStatus.CONSUMED.value:
                return None
            if status == BootstrapStatus.FAILED.value:
                raise RuntimeError(
                    f"initial runtime context preparation failed: {state['last_error']}"
                )
            if status == BootstrapStatus.CLAIMED.value:
                if state["claimed_by_turn_id"] != turn_id:
                    raise RuntimeError(
                        "initial runtime context is already claimed by another turn"
                    )
            elif status == BootstrapStatus.READY.value:
                state["status"] = BootstrapStatus.CLAIMED.value
                state["claimed_by_turn_id"] = turn_id
                self.store.save_bootstrap(scope, state)
            else:
                raise RuntimeError(
                    f"initial runtime context reached unexpected state {status!r}"
                )
            if not self._snapshot_matches(scope, state):
                return None
            return self.store.load_snapshot(scope).content or None

    async def acknowledge_initial(
        self, session_id: str, turn_id: str, execution_id: str
    ) -> None:
        scope = self.scope(session_id)
        async with self._lock(session_id):
            state = self.store.load_bootstrap(scope)
            if state["status"] != BootstrapStatus.CLAIMED.value:
                return
            if state["claimed_by_turn_id"] != turn_id:
                raise RuntimeError(
                    "cannot consume an initial reminder claimed by another turn"
                )
            state.update(
                {
                    "status": BootstrapStatus.CONSUMED.value,
                    "consumed_by_execution_id": execution_id,
                }
            )
            self.store.save_bootstrap(scope, state)

    async def release_initial(self, session_id: str, turn_id: str) -> None:
        scope = self.scope(session_id)
        async with self._lock(session_id):
            state = self.store.load_bootstrap(scope)
            if (
                state["status"] == BootstrapStatus.CLAIMED.value
                and state["claimed_by_turn_id"] == turn_id
            ):
                state.update(
                    {"status": BootstrapStatus.READY.value, "claimed_by_turn_id": ""}
                )
                self.store.save_bootstrap(scope, state)

    async def observe_after_tools(
        self,
        session_id: str,
        *,
        bash_commands: tuple[str, ...],
        file_mutation: bool,
        has_results: bool,
    ) -> str | None:
        if not has_results:
            return None
        scope = self.scope(session_id)
        git_enabled = "git" in scope.observation_items
        completed = (
            self._take_completed_observation(session_id) if git_enabled else None
        )
        immediate: list[ReminderSection] = []
        cli_commands = bash_commands if "cli" in scope.observation_items else ()
        check_skills = file_mutation and "skills" in scope.observation_items
        if cli_commands or check_skills:
            async with self._lock(session_id):
                immediate = await asyncio.to_thread(
                    self._observe_fast_sync, scope, cli_commands, check_skills
                )
        if git_enabled:
            active = self._observations.get(session_id)
            if active is None:
                self._start_git_observation(session_id)
            elif not active.done():
                self._queued_observations.add(session_id)
        sections = [*immediate, *([completed] if completed is not None else [])]
        return render_context_body(sections)

    async def collect_pending(self, session_id: str) -> str | None:
        if "git" not in self.scope(session_id).observation_items:
            return None
        result = self._take_completed_observation(session_id)
        return render_context_body([result]) if result is not None else None

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        tasks: tuple[asyncio.Task[object], ...] = tuple(
            task for task in self._preparations.values() if not task.done()
        )
        tasks += tuple(task for task in self._observations.values() if not task.done())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._preparations.clear()
        self._observations.clear()
        self._queued_observations.clear()

    async def _prepare(self, scope: ReminderScope) -> None:
        async with self._lock(scope.session_id):
            state = self.store.load_bootstrap(scope)
            status = state["status"]
            if status in {
                BootstrapStatus.CLAIMED.value,
                BootstrapStatus.CONSUMED.value,
            }:
                return
            if status == BootstrapStatus.READY.value and self._snapshot_matches(
                scope, state
            ):
                return
            state.update({"status": BootstrapStatus.PREPARING.value, "last_error": ""})
            self.store.save_bootstrap(scope, state)
        try:
            snapshot, observations = await asyncio.to_thread(
                build_initial_snapshot, scope
            )
            async with self._lock(scope.session_id):
                self.store.save_snapshot(scope, snapshot)
                self.store.save_observations(scope, observations)
                state = self.store.load_bootstrap(scope)
                state.update(
                    {
                        "status": BootstrapStatus.READY.value,
                        "snapshot_id": snapshot.snapshot_id,
                        "prepared_at": snapshot.prepared_at,
                        "observation_items": list(scope.observation_items),
                        "last_error": "",
                    }
                )
                self.store.save_bootstrap(scope, state)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            async with self._lock(scope.session_id):
                state = self.store.load_bootstrap(scope)
                state.update(
                    {"status": BootstrapStatus.FAILED.value, "last_error": str(exc)}
                )
                self.store.save_bootstrap(scope, state)
            raise

    @staticmethod
    def _snapshot_matches(scope: ReminderScope, state: dict[str, Any]) -> bool:
        return tuple(state.get("observation_items", ENVIRONMENT_OBSERVATION_ITEMS)) == (
            scope.observation_items
        )

    def _observe_fast_sync(
        self,
        scope: ReminderScope,
        bash_commands: tuple[str, ...],
        file_mutation: bool,
    ) -> list[ReminderSection]:
        observations = self.store.load_observations(scope)
        sections = []
        cli_state = dict(observations.get("cli") or {})
        for command in bash_commands:
            section = detect_cli_changes(
                cli_state, scope.cli_bash_presets, command=command
            )
            if section is not None:
                sections.append(section)
        observations["cli"] = cli_state
        if file_mutation:
            skills_state = dict(observations.get("skills") or {})
            section = detect_skill_changes(scope, skills_state)
            observations["skills"] = skills_state
            if section is not None:
                sections.append(section)
        self.store.save_observations(scope, observations)
        return sections

    def _start_git_observation(self, session_id: str) -> None:
        scope = self.scope(session_id)

        async def observe() -> ReminderSection | None:
            async with self._lock(session_id):
                return await asyncio.to_thread(
                    self._observe_git_sync,
                    scope,
                )

        self._observations[session_id] = asyncio.create_task(
            observe(),
            name=f"pygent.v1-reminder-observe:{session_id}",
        )

    def _observe_git_sync(self, scope: ReminderScope) -> ReminderSection | None:
        observations = self.store.load_observations(scope)
        git_state = dict(observations.get("git") or {})
        section = detect_git_change(
            scope.workspace_root,
            git_state,
            exclude_dirs=(scope.workspace_runtime_dir,),
        )
        observations["git"] = git_state
        self.store.save_observations(scope, observations)
        return section

    def _take_completed_observation(self, session_id: str) -> ReminderSection | None:
        task = self._observations.get(session_id)
        if task is None or not task.done():
            return None
        self._observations.pop(session_id, None)
        try:
            result = task.result()
        except (asyncio.CancelledError, Exception):  # noqa: BLE001 - a failed observation degrades to None
            result = None
        if session_id in self._queued_observations and not self._closed:
            self._queued_observations.discard(session_id)
            self._start_git_observation(session_id)
        return result

    def _lock(self, session_id: str) -> asyncio.Lock:
        return self._locks.setdefault(session_id, asyncio.Lock())

    def _discard_preparation(self, session_id: str, task: asyncio.Task[None]) -> None:
        if self._preparations.get(session_id) is task:
            self._preparations.pop(session_id, None)
        if not task.cancelled():
            task.exception()

    @staticmethod
    def _has_existing_user_history(scope: ReminderScope) -> bool:
        session_path = scope.session_dir / "session.json"
        if not session_path.exists():
            return False
        session = read_json(session_path, default={})
        metadata = session.get("metadata") or {}
        # Every fork follows the fork reminder policy regardless of its display
        # mode: the inherited history must not consume the bootstrap shortcut.
        if isinstance(metadata, dict) and (
            metadata.get("mode") == "fork" or metadata.get("forked_from")
        ):
            return False
        return any(
            isinstance(message, dict) and message.get("role") == "user"
            for message in session.get("history") or []
        )
