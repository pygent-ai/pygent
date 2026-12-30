# Scheduler

One daemon polls the user database for all workspaces. Hosts use
`SchedulerStore.from_config(config)` and call
`bound = bind_scheduler_payload(config, kind, payload)` before signing
`submission_payload(kind, source, bound)` and submitting that same `bound`.
For caller-supplied IDs use `scoped_submission_id(bound["scope_id"], call_id)`.
Events match only the signed workspace scope. Session names are local to the
bound workspace; custom runners must route by `task.workspace_root` and
`task.agent_alias`, not the daemon configuration. Provide `runner=` to execute tasks. Without a
runner the daemon promotes submissions but leaves due tasks and events pending.
`SubprocessTaskRunner(command=build_argv)` accepts a host callable taking
`(task, message)` and returning the complete argument tuple. The SDK sets
`cwd` to the bound workspace; the host selects the agent and session.
Pass `policy=SchedulerConfig(...)` for user-wide approval, polling and
concurrency settings. Defaults require review for agent tasks. The submitting
project supplies its session default before signing.

## Layers

- `store.py`: one SQLite file (`<user_pygent_root>/scheduler/pygent.v1-scheduler.sqlite3`)
  with append-only signed `submissions` and daemon-owned `tasks` / `runs`.
  WAL, busy timeout, and lease-checked atomic claims are always enabled.
- `schedule.py`: deterministic `every`, `at`, `daily`, and `on` parsing and
  advancement.
- `keys.py`: per-source HMAC-SHA256 keys under the user pygent_v1 directory. The
  two-key format is intentionally replaceable by Ed25519 later.
- `daemon.py`: verification, promotion, `needs_review`/approval gates, due and
  missed execution, prompt-hash rechecks, audit runs, and failure alerts.
- `message.py`: builds the `<task-context>` execution message with the core
  Prompt API and task-specific instructions.
- `tools.py`: `schedule_task` / `emit_event`; they sign and append submissions,
  never write tasks directly.
- The host supplies the CLI and resolves agent aliases within the target project.

## Trigger bus

The `tasks` table is the unified trigger bus. It carries timer triggers, event
triggers, and agent-registered intents; a user's direct chat message is served
by the unchanged foreground runtime and never enters the bus.

- `origin` is `user` (signed user/agent registration), `timer`, or `event`
  (daemon-generated triggers; task `source` becomes `self`).
- `delivery` is `sync-reply`, `speak`, or `fire-and-forget`. Agent submissions
  are always fire-and-forget; user submissions default to fire-and-forget.
- `priority` is `high`, `normal`, or `low`. Due tasks are claimed in priority
  order, then by `next_run_at`. Agent requests for `high` are normalized to
  `normal` with an `agent-requested-high normalized` audit note.

## Trust boundary

CLI and agent writers can only append `submissions`. The daemon verifies the
signature and claimed source, then alone writes `tasks` and `runs`. User
submissions default to `approved`; agent submissions default to
`needs_review` unless `scheduler.agent_create_enabled` is enabled.
