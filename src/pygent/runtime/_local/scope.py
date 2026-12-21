"""Managed execution scope for child calls, resources, and effects."""

from __future__ import annotations

import asyncio
import hashlib
import json
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from dataclasses import replace
from typing import Any, cast

from pygent.core import (
    CapacityPermit,
    Context,
    EffectDisposition,
    EffectOutcome,
    EffectRecoveryUnknown,
    EffectRetryPolicy,
    EffectSpec,
    ExecutionInput,
    FrozenJsonObject,
    JsonObjectInput,
    JsonValue,
    Message,
    Module,
    ModuleDependency,
    RemoteModule,
    StepInterrupted,
    ToolMessage,
    freeze_json,
    freeze_json_object,
)
from pygent.core._direct_execution import _validate_result
from pygent.core._module_contracts import ExecutionScope, _capacity_permit
from pygent.core.json_values import (
    _freeze_json_object_with_default,
    _patch_frozen_json_object,
)
from pygent.core.values import validate_context
from pygent.tool import (
    SandboxExecutorSupport,
    ToolCall,
    ToolExecutionError,
    ToolSpec,
    ToolTask,
    ToolTaskAdmission,
    ToolTaskState,
)
from pygent.tool.executors import validate_executor_sandbox

from .._deadline import _ExecutionDeadlineExpired
from .._history_types import (
    NonDeterministicReplayError,
    StoredStepInterrupt,
)
from ..api import (
    ExecutionAdmissionError,
    ExecutionOptions,
    ExecutionPhase,
    ResourceCapacityGate,
    RuntimeClosedError,
)
from .capacity import _BindingState
from .handles import _LocalBoundModule
from .policies import _collect_dependency_paths
from .state import (
    _execution_frame,
    _ExecutionFrame,
    _ExecutionRecord,
    _module_stack,
    _replayed_step_interrupt,
)


class _ManagedScope(ExecutionScope):
    def __init__(self, runtime: Any, record: _ExecutionRecord) -> None:
        self.runtime = runtime
        self.record = record
        self._paths = {id(module): path for path, module in record.graph.items()}
        self._parallel_tasks: set[asyncio.Task[Any]] = set()
        self._dependency_paths = _collect_dependency_paths(record.graph["root"])
        self._reusable_interrupt_waiter: asyncio.Task[bool] | None = None
        self._interrupt_listener_count = 0

    @property
    def deadline(self) -> float | None:
        return self.record.deadline

    @property
    def managed_execution_id(self) -> str:
        return self.record.execution_id

    def _path_for(self, module: object) -> str:
        return self._paths.get(
            id(module),
            f"dynamic:{type(module).__module__}.{type(module).__qualname__}",
        )

    def _require_owner_task(self) -> None:
        current = asyncio.current_task()
        if current is not self.record.task and current not in self._parallel_tasks:
            raise ExecutionAdmissionError(
                "Module Child calls from an unregistered asyncio Task are not "
                "structured; use the Runtime parallel Child API"
            )

    def _prepare_module_event_data(
        self, data: JsonObjectInput
    ) -> FrozenJsonObject:
        frame = _execution_frame.get()
        if frame is None or frame.execution_id == self.record.execution_id:
            return freeze_json_object(data)
        return _freeze_json_object_with_default(
            data,
            "origin_execution_id",
            frame.execution_id,
        )

    async def receive_execution_inputs(
        self,
        module: Module[Any, Any],
        *,
        kinds: tuple[str, ...],
        limit: int,
        seal_if_empty: bool,
    ) -> tuple[ExecutionInput, ...]:
        self._require_owner_task()
        frame = _execution_frame.get()
        if frame is None:
            raise RuntimeError("managed execution input receive has no execution frame")
        module_path = frame.module_path
        receive_index = self.record.input_receive_calls.get(module_path, 0)
        self.record.input_receive_calls[module_path] = receive_index + 1
        history = self.record.history if self.record.history_started else None
        if history is not None:
            return await history.receive_execution_inputs(
                execution_id=self.record.execution_id,
                module_path=module_path,
                receive_index=receive_index,
                kinds=kinds,
                limit=limit,
                seal_if_empty=seal_if_empty,
            )
        return await self.record.input_inbox.receive(
            module_path=module_path,
            receive_index=receive_index,
            kinds=kinds,
            limit=limit,
            seal_if_empty=seal_if_empty,
        )

    async def add_execution_input_listener(
        self, kind: str, listener: Callable[[ExecutionInput], None]
    ) -> None:
        self._require_owner_task()
        await self.record.input_inbox.add_input_listener(kind, listener)
        self._interrupt_listener_count += 1

    async def remove_execution_input_listener(
        self, kind: str, listener: Callable[[ExecutionInput], None]
    ) -> None:
        self._require_owner_task()
        await self.record.input_inbox.remove_input_listener(kind, listener)
        self._interrupt_listener_count -= 1
        if self._interrupt_listener_count == 0:
            waiter = self._reusable_interrupt_waiter
            self._reusable_interrupt_waiter = None
            if waiter is not None:
                waiter.cancel()
                with suppress(asyncio.CancelledError):
                    await waiter

    def step_interrupt_event(self) -> asyncio.Event | None:
        """Return this execution's cooperative step-interrupt signal.

        Modules decide what a step is and when to request the interrupt;
        structured child waits observe the signal. The signal is an Owner-held
        wake-up only: for durable executions it is set by committed-input
        notifications, and the resulting interrupt is journaled as a step
        decision so replay reproduces it without the live signal. What stays
        durable-specific is consumption discipline -- no watcher may poll a
        receive while a step is in flight, because receipts must stay
        deterministic.
        """

        event = self.record.step_interrupt_event
        if event is None:
            event = asyncio.Event()
            self.record.step_interrupt_event = event
        return event

    def execution_input_event(self) -> asyncio.Event | None:
        """Return this execution's in-memory input-arrival signal.

        History-backed (durable) executions return ``None``: their inputs are
        durable and every receive writes a deterministic receipt, so a polling
        watcher must never run there. Committed-input notifications dispatch
        to input listeners instead, and boundary drains remain the fallback.
        """

        if self.record.history is not None:
            return None
        return self.record.input_inbox.arrival_signal()

    def note_step_interrupt_trigger(self, input_sequence: int) -> None:
        """Record the committed input a Module identified as its interrupt trigger.

        Called from Module-land input listeners, which own the steering-mode
        semantics; the Owner only carries the identity into the journaled
        decision. The latest report wins -- it is the most recent committed
        input whose signal participated in the in-flight interrupt.
        """

        self.record.step_interrupt_trigger = input_sequence

    def peek_admitted_task_by_call(self, call_id: str) -> ToolTask | None:
        """Admission snapshot for one call of THIS execution, if it started.

        Read by the tool layer's cancellation cleanup, which must complete
        without awaiting. The lookup is scoped to this execution's own
        admissions, so a call_id reused across executions cannot cross-match.
        Started-ness is judged by the task manager at its launch boundary; a
        task that never started reports as missing, and the caller falls back
        to a cancelled result with unknown side-effect state (durable
        recovery rediscovers such jobs through the existing Job rules).
        """
        entry = self.record.tool_task_admissions.get(call_id)
        if entry is None:
            return None
        manager, task = entry
        started = getattr(manager, "task_started", None)
        if not callable(started):
            return None
        try:
            if not started(task.task_id):
                return None
        except Exception:  # noqa: BLE001 - the capability probe runs arbitrary
            # manager code; any failure means "cannot confirm the launch" and
            # the caller's adjudication treats this task as never started.
            return None
        if task.state is ToolTaskState.PENDING:
            # The manager confirms the launch happened; reflect it so the
            # caller's adjudication does not discard a running task whose
            # recorded admission snapshot predates the launch.
            return replace(task, state=ToolTaskState.RUNNING)
        return task

    def record_cancellation_artifact(self, payload: Mapping[str, object]) -> None:
        """Record one module cancellation artifact for the terminal journal.

        Called from a Module's execution-cancel cleanup (currently the tool
        layer rebuilding interrupted batch results). Synchronous by contract:
        the caller runs inside an ``except CancelledError`` unwinding that
        must never await, so this only freezes and stashes the payload.
        ``_ExecutionRecord.finalize`` persists it as a ``tool.batch.cancelled``
        journal event ordered ahead of the terminal event.
        """

        if self.record.phase is ExecutionPhase.FINALIZING or self.record.terminal:
            return
        self.record.cancellation_artifacts.append(freeze_json_object(dict(payload)))

    def record_cancelled_tool_output(self, message: ToolMessage) -> None:
        """Record the transcript output a cancelled tool batch would return.

        Called from a Module's execution-cancel cleanup and from its normal
        completion path (the would-be ``ToolMessage`` of the batch). The
        conversation checkpoint module reads it back while the cancellation
        unwinds and persists it, so the transcript never keeps assistant
        ``tool_calls`` without a paired tool message. Synchronous by
        contract: the cancel-path caller runs inside an ``except
        CancelledError`` unwinding that must never await.
        """

        if self.record.phase is ExecutionPhase.FINALIZING or self.record.terminal:
            return
        self.record.cancelled_tool_output = message

    def peek_cancelled_tool_output(self) -> ToolMessage | None:
        """Synchronous read for a Module's cancellation unwinding."""

        return self.record.cancelled_tool_output

    async def invoke_module_until(
        self,
        module: ModuleDependency[Any, Any],
        message: Message,
        context: Context,
        *,
        abort: asyncio.Event,
    ) -> tuple[Any, bool]:
        """Run one Module Child until it completes or ``abort`` is set.

        Returns ``(result, interrupted)``. The Child runs as a registered
        parallel task so it keeps full access to structured services; abort
        cancels it and waits for its bounded cleanup to unwind. When the
        interrupt is journaled for this step, replay derives the same
        ``interrupted`` outcome from durable history instead of the signal.
        """

        self._require_owner_task()
        frame = _execution_frame.get()
        if frame is None:
            raise RuntimeError("managed abortable Child call has no execution frame")
        parent_had_lease = frame.runnable_held
        if parent_had_lease:
            self._release_runnable(frame)
        self.record.phase = ExecutionPhase.WAITING_CHILD
        step_index = self._next_abortable_step(frame.module_path)
        replayed = await self._replayed_step(frame.module_path, step_index)
        replay_token = None
        if replayed is not None:
            # The single Child of this step is parallel position 0.
            replay_token = _replayed_step_interrupt.set(
                (0, frozenset(replayed.cancelled))
            )
        child = asyncio.create_task(self.invoke_module(module, message, context))
        self._parallel_tasks.add(child)
        try:
            results, completed, _ = await self._abortable_wait(
                (child,),
                abort=abort,
                module_path=frame.module_path,
                step_index=step_index,
                replayed=replayed,
            )
            if completed[0]:
                return results[0], False
            return None, True
        finally:
            if replay_token is not None:
                _replayed_step_interrupt.reset(replay_token)
            self._parallel_tasks.discard(child)
            current = asyncio.current_task()
            if parent_had_lease and (current is None or current.cancelling() == 0):
                self.record.phase = ExecutionPhase.WAITING_RESUME
                await self._resume_runnable(frame)
                self.record.phase = ExecutionPhase.RUNNING

    async def gather_until(
        self,
        operations: tuple[Callable[[], Awaitable[Any]], ...],
        *,
        abort: asyncio.Event,
    ) -> tuple[tuple[object, ...], tuple[bool, ...], bool]:
        """Run a bounded structured parallel group that may end early.

        Returns ``(results, completed, interrupted)``. When ``abort`` fires
        before every operation completes, in-flight operations are cancelled
        (``None`` with ``completed=False``); completed operations keep their
        results. Adjudication rule: a task keeps its real result whenever it
        has completed before cancellation is actually applied --
        ``task.cancel()`` never retires an already-finished task -- so the
        outcome does not depend on scheduler interleaving beyond that
        definition. Failures propagate as usual while the group is not
        interrupted.
        """

        self._require_owner_task()
        frame = _execution_frame.get()
        if frame is None:
            raise RuntimeError("managed parallel group has no execution frame")
        if not operations:
            return (), (), False
        parent_had_lease = frame.runnable_held
        if parent_had_lease:
            self._release_runnable(frame)
        self.record.phase = ExecutionPhase.WAITING_CHILD
        step_index = self._next_abortable_step(frame.module_path)
        replayed = await self._replayed_step(frame.module_path, step_index)
        cancelled = frozenset(replayed.cancelled) if replayed is not None else None

        async def run(
            position: int, operation: Callable[[], Awaitable[Any]]
        ) -> Any:
            replay_token = None
            if cancelled is not None:
                replay_token = _replayed_step_interrupt.set((position, cancelled))
            try:
                return await operation()
            finally:
                if replay_token is not None:
                    _replayed_step_interrupt.reset(replay_token)

        tasks = tuple(
            asyncio.create_task(
                run(position, operation), name="pygent-parallel-child"
            )
            for position, operation in enumerate(operations)
        )
        self._parallel_tasks.update(tasks)
        try:
            return await self._abortable_wait(
                tasks,
                abort=abort,
                module_path=frame.module_path,
                step_index=step_index,
                replayed=replayed,
            )
        finally:
            self._parallel_tasks.difference_update(tasks)
            current = asyncio.current_task()
            if parent_had_lease and (current is None or current.cancelling() == 0):
                self.record.phase = ExecutionPhase.WAITING_RESUME
                await self._resume_runnable(frame)
                self.record.phase = ExecutionPhase.RUNNING

    def _next_abortable_step(self, module_path: str) -> int:
        """Assign the stable per-module identity of one abortable step."""

        step_index = self.record.abortable_calls.get(module_path, 0)
        self.record.abortable_calls[module_path] = step_index + 1
        return step_index

    async def _replayed_step(
        self, module_path: str, step_index: int
    ) -> StoredStepInterrupt | None:
        """Return the journaled interrupt decision for this step, if any."""

        history = self.record.history
        if history is None or not self.record.has_step_interrupts:
            return None
        return await history.get_step_interrupt(
            execution_id=self.record.execution_id,
            module_path=module_path,
            step_index=step_index,
        )

    @staticmethod
    def _settled_child_outcomes(
        tasks: tuple[asyncio.Task[Any], ...],
        interrupted: bool,
    ) -> tuple[tuple[object, ...], tuple[bool, ...], bool]:
        """Collect joined child outcomes for one abortable wait.

        A child that failed with ``StepInterrupted`` was cancelled in the
        original attempt, so replay reproduces the cancelled outcome instead
        of failing the step. Any other child failure still propagates.
        """

        for task in tasks:
            exc = (
                task.exception()
                if task.done() and not task.cancelled()
                else None
            )
            if isinstance(exc, StepInterrupted):
                interrupted = True
                continue
            if exc is not None:
                raise exc
        results: list[object] = []
        completed_flags: list[bool] = []
        for task in tasks:
            ok = (
                task.done()
                and not task.cancelled()
                and task.exception() is None
            )
            completed_flags.append(ok)
            results.append(task.result() if ok else None)
        return tuple(results), tuple(completed_flags), interrupted

    async def _adjudicate_step_interrupt(
        self,
        results: tuple[object, ...],
        completed_flags: tuple[bool, ...],
        interrupted: bool,
        *,
        module_path: str,
        step_index: int,
        replayed: StoredStepInterrupt | None,
    ) -> tuple[tuple[object, ...], tuple[bool, ...], bool]:
        """Make the journaled step decision authoritative over observations.

        The first interrupted determination of this step is journaled with its
        triggering input and the effect calls its cancelled children reported,
        so one transaction carries the decision, the effect terminal states,
        and the input association. A stored decision -- pre-read on replay or
        just journaled -- then overrides the observed per-child outcomes, so
        replay matches the original attempt regardless of signal timing:
        children the original attempt cancelled keep no result here even when
        their last effect committed before cancellation was applied.
        """

        trigger = self.record.step_interrupt_trigger
        self.record.step_interrupt_trigger = None
        reported = tuple(self.record.pending_interrupt_effects)
        self.record.pending_interrupt_effects.clear()
        history = self.record.history
        decision = replayed
        if history is not None and interrupted and decision is None:
            decision = await history.mark_step_interrupted(
                execution_id=self.record.execution_id,
                module_path=module_path,
                step_index=step_index,
                cancelled=tuple(
                    index for index, ok in enumerate(completed_flags) if not ok
                ),
                interrupt_effects=reported,
                trigger_input_sequence=trigger,
            )
            self.record.has_step_interrupts = True
        if decision is None:
            return results, completed_flags, interrupted
        discarded = list(results)
        flags = list(completed_flags)
        for position in decision.cancelled:
            if 0 <= position < len(flags):
                flags[position] = False
                discarded[position] = None
        return tuple(discarded), tuple(flags), True

    async def _abortable_wait(
        self,
        tasks: tuple[asyncio.Task[Any], ...],
        *,
        abort: asyncio.Event,
        module_path: str,
        step_index: int,
        replayed: StoredStepInterrupt | None,
    ) -> tuple[tuple[object, ...], tuple[bool, ...], bool]:
        """Wait for registered tasks until they finish or ``abort`` fires.

        Shared cancellation primitive behind ``invoke_module_until`` and
        ``gather_until``. On durable executions the step outcome is also a
        journal fact; see ``_adjudicate_step_interrupt``.
        """

        reusable = (
            self._interrupt_listener_count > 0
            and abort is self.record.step_interrupt_event
        )
        if reusable:
            waiter = self._reusable_interrupt_waiter
            if waiter is None or waiter.done():
                waiter = asyncio.create_task(abort.wait())
                self._reusable_interrupt_waiter = waiter
        else:
            waiter = asyncio.create_task(abort.wait())
        interrupted = False
        try:
            pending = set(tasks)
            while pending:
                done, _ = await asyncio.wait(
                    pending | {waiter}, return_when=asyncio.FIRST_COMPLETED
                )
                if waiter in done:
                    interrupted = not all(task.done() for task in tasks)
                    break
                pending -= done
            if interrupted:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
            results, completed_flags, interrupted = self._settled_child_outcomes(
                tasks, interrupted
            )
            return await self._adjudicate_step_interrupt(
                results,
                completed_flags,
                interrupted,
                module_path=module_path,
                step_index=step_index,
                replayed=replayed,
            )
        except BaseException:
            # The step failed before adjudication: a reported trigger or effect
            # identity belongs to no journaled decision and must not leak into
            # the next step.
            self.record.step_interrupt_trigger = None
            self.record.pending_interrupt_effects.clear()
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        finally:
            if not reusable:
                waiter.cancel()

    async def gather(
        self, operations: tuple[Callable[[], Awaitable[Any]], ...]
    ) -> tuple[Any, ...]:
        """Run a bounded structured parallel group under the current lineage."""

        self._require_owner_task()
        frame = _execution_frame.get()
        if frame is None:
            raise RuntimeError("managed parallel group has no execution frame")
        if not operations:
            return ()
        parent_had_lease = frame.runnable_held
        if parent_had_lease:
            self._release_runnable(frame)
        self.record.phase = ExecutionPhase.WAITING_CHILD

        async def run(operation: Callable[[], Awaitable[Any]]) -> Any:
            return await operation()

        tasks = tuple(
            asyncio.create_task(run(operation), name="pygent-parallel-child")
            for operation in operations
        )
        self._parallel_tasks.update(tasks)
        try:
            return tuple(await asyncio.gather(*tasks))
        except BaseException:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        finally:
            self._parallel_tasks.difference_update(tasks)
            current = asyncio.current_task()
            if parent_had_lease and (current is None or current.cancelling() == 0):
                self.record.phase = ExecutionPhase.WAITING_RESUME
                await self._resume_runnable(frame)
                self.record.phase = ExecutionPhase.RUNNING

    async def wait_handle(self, task: asyncio.Task[Any]) -> Any:
        """Wait for an independent execution without holding this flow's lease."""

        self._require_owner_task()
        frame = _execution_frame.get()
        if frame is None:  # pragma: no cover - managed scope invariant
            raise RuntimeError("managed Handle wait has no execution frame")
        if task is asyncio.current_task():
            raise RuntimeError("a managed execution cannot wait for its own Handle")
        if task.done():
            return await asyncio.shield(task)
        parent_had_lease = frame.runnable_held
        if parent_had_lease:
            self._release_runnable(frame)
        self.record.phase = ExecutionPhase.WAITING_CHILD
        try:
            return await asyncio.shield(task)
        finally:
            current = asyncio.current_task()
            if parent_had_lease and (current is None or current.cancelling() == 0):
                self.record.phase = ExecutionPhase.WAITING_RESUME
                await self._resume_runnable(frame)
                self.record.phase = ExecutionPhase.RUNNING

    async def invoke_module(
        self,
        module: ModuleDependency[Any, Any],
        message: Message,
        context: Context,
    ) -> tuple[Message, Context]:
        self._require_owner_task()
        stack = _module_stack.get()
        capacity = self.record.binding_state.policy.execution_capacity
        if len(stack) > capacity.max_child_depth:
            raise ExecutionAdmissionError("maximum managed Child depth exceeded")
        if stack:
            if self.record.child_calls >= capacity.max_children_per_execution:
                raise ExecutionAdmissionError("maximum managed Child fan-out exceeded")
            self.record.child_calls += 1
        if isinstance(module, RemoteModule):
            try:
                bound = self.runtime._remote_modules[module.binding_ref]
            except KeyError as exc:
                raise RuntimeError(
                    f"unresolved RemoteModule binding_ref {module.binding_ref!r}"
                ) from exc
            if isinstance(bound, _LocalBoundModule):
                return await self.invoke_bound(bound, message, context)
            invoke = getattr(bound, "invoke", None)
            if invoke is None:
                raise TypeError("registered remote target has no invoke method")
            return await self._invoke_remote_child(
                module, bound, invoke, message, context
            )
        if not isinstance(module, Module):
            raise TypeError("managed execution can only invoke Module dependencies")
        path = self._path_for(module)
        if stack:
            frame = _execution_frame.get()
            if frame is None:  # pragma: no cover - managed scope invariant
                raise RuntimeError("managed Child has no active execution frame")
            return await self._invoke_local_child(
                module,
                message,
                context,
                runtime=frame.runtime,
                binding_state=frame.binding_state,
                path=path,
                occurrence=self._next_module_occurrence(path),
            )
        token = _module_stack.set(stack + (path,))
        try:
            result = _validate_result(await module.forward(message, context))
            validate_context(result[1])
            if type(result[1]) is not type(context):
                raise TypeError("Module.forward() must preserve the concrete Context type")
            return result
        finally:
            _module_stack.reset(token)

    async def invoke_bound(
        self,
        bound: _LocalBoundModule[Any, Any],
        message: Message,
        context: Context,
    ) -> tuple[Message, Context]:
        self._require_owner_task()
        stack = _module_stack.get()
        capacity = self.record.binding_state.policy.execution_capacity
        if len(stack) > capacity.max_child_depth:
            raise ExecutionAdmissionError("maximum managed Child depth exceeded")
        if self.record.child_calls >= capacity.max_children_per_execution:
            raise ExecutionAdmissionError("maximum managed Child fan-out exceeded")
        self.record.child_calls += 1
        if bound.runtime._closed:
            raise RuntimeClosedError("Child Runtime is closed")
        path = self._dependency_paths.get(id(bound), self._path_for(bound.module))
        return await self._invoke_local_child(
            bound.module,
            message,
            context,
            runtime=bound.runtime,
            binding_state=bound.runtime._state_for(bound.binding),
            path=path,
            occurrence=self._next_module_occurrence(path),
            bound=bound,
        )

    def _next_module_occurrence(self, path: str) -> int:
        occurrence = self.record.module_calls.get(path, 0)
        self.record.module_calls[path] = occurrence + 1
        return occurrence

    async def _invoke_local_child(
        self,
        module: Module[Any, Any],
        message: Message,
        context: Context,
        *,
        runtime: Any,
        binding_state: _BindingState,
        path: str,
        occurrence: int,
        bound: _LocalBoundModule[Any, Any] | None = None,
    ) -> tuple[Message, Context]:
        parent = _execution_frame.get()
        if parent is None:  # pragma: no cover - managed scope invariant
            raise RuntimeError("managed Child has no Parent execution frame")
        child_execution_id = str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"pygent:{self.record.execution_id}:{path}:{occurrence}:"
                f"{binding_state.deployment_scope_id}",
            )
        )
        child = _ExecutionFrame(
            execution_id=child_execution_id,
            parent_execution_id=parent.execution_id,
            span_id=str(uuid.uuid4()),
            parent_span_id=parent.span_id,
            module_path=path,
            module_occurrence=occurrence,
            runtime=runtime,
            binding_state=binding_state,
            deadline=parent.deadline,
            model_calls=parent.model_calls,
            model_admission=parent.model_admission,
        )
        separate_live_admission = binding_state is not parent.binding_state
        admitted = False
        child_model_admission = None
        parent_had_lease = parent.runnable_held
        if parent_had_lease:
            self._release_runnable(parent)
        self.record.phase = ExecutionPhase.WAITING_CHILD
        try:
            if separate_live_admission:
                if bound is not None:
                    child.model_calls = ExecutionOptions().model_calls
                    child_model_admission = await runtime._prepare_model_admission(
                        bound,
                        ExecutionOptions(),
                        admission_id=child.execution_id,
                    )
                    child.model_admission = child_model_admission
                    if (
                        child_model_admission is not None
                        and self.record.history is not None
                    ):
                        await self.record.history.add_model_admission_ref(
                            self.record.execution_id,
                            child_model_admission.admission_id,
                        )
                await runtime._await_until(child.deadline, binding_state.admit())
                admitted = True
            await runtime._await_until(
                child.deadline,
                binding_state.runnable.acquire(),
            )
            child.runnable_held = True
            await self.record.emit(
                execution_id=child.execution_id,
                parent_execution_id=child.parent_execution_id,
                span_id=child.span_id,
                parent_span_id=child.parent_span_id,
                module_path=path,
                kind="span.started",
                data={},
            )
            frame_token = _execution_frame.set(child)
            stack = _module_stack.get()
            stack_token = _module_stack.set(stack + (path,))
            try:
                result = await runtime._await_until(
                    child.deadline, module.forward(message, context)
                )
                validated = _validate_result(result)
            except _ExecutionDeadlineExpired:
                await self.record.emit(
                    execution_id=child.execution_id,
                    parent_execution_id=child.parent_execution_id,
                    module_path=path,
                    kind="span.deadline_exceeded",
                    data={},
                )
                raise
            except asyncio.CancelledError:
                deadline_expired = self.record.deadline_fired
                await self.record.emit(
                    execution_id=child.execution_id,
                    parent_execution_id=child.parent_execution_id,
                    module_path=path,
                    kind=(
                        "span.deadline_exceeded"
                        if deadline_expired
                        else "span.cancelled"
                    ),
                    data={},
                )
                raise
            except BaseException as exc:
                await self.record.emit(
                    execution_id=child.execution_id,
                    parent_execution_id=child.parent_execution_id,
                    module_path=path,
                    kind="span.failed",
                    data={"error_type": type(exc).__name__, "message": str(exc)},
                )
                raise
            else:
                await self.record.emit(
                    execution_id=child.execution_id,
                    parent_execution_id=child.parent_execution_id,
                    module_path=path,
                    kind="span.completed",
                    data={},
                )
                return validated
            finally:
                _module_stack.reset(stack_token)
                _execution_frame.reset(frame_token)
        finally:
            task = asyncio.current_task()
            can_resume = task is None or task.cancelling() == 0
            if child.runnable_held:
                child.runnable_held = False
                binding_state.runnable.release()
            if admitted:
                await binding_state.release_live()
            if child_model_admission is not None:
                await runtime.model_deployment_store.release_admission(
                    child_model_admission.admission_id,
                    recoverable=self.record.history is not None,
                )
            if parent_had_lease and can_resume:
                self.record.phase = ExecutionPhase.WAITING_RESUME
                await self._resume_runnable(parent)

    async def _invoke_remote_child(
        self,
        module: RemoteModule[Any, Any],
        bound: object,
        invoke: Callable[..., Awaitable[tuple[Message, Context]]],
        message: Message,
        context: Context,
    ) -> tuple[Message, Context]:
        parent = _execution_frame.get()
        if parent is None:  # pragma: no cover - managed scope invariant
            raise RuntimeError("managed remote Child has no Parent execution frame")
        child_execution_id = str(uuid.uuid4())
        child_span_id = str(uuid.uuid4())
        path = self._dependency_paths.get(
            id(module), f"{self.record.plan.root}.remote[{module.binding_ref}]"
        )
        parent_had_lease = parent.runnable_held
        if parent_had_lease:
            self._release_runnable(parent)
        self.record.phase = ExecutionPhase.WAITING_CHILD
        await self.record.emit(
            execution_id=child_execution_id,
            parent_execution_id=parent.execution_id,
            span_id=child_span_id,
            parent_span_id=parent.span_id,
            module_path=path,
            kind="span.started",
            data={"remote": True, "binding_ref": module.binding_ref},
        )
        try:
            invoke_remote_child = getattr(bound, "invoke_remote_child", None)
            if callable(invoke_remote_child):
                async def relay_remote_event(event: Any) -> None:
                    payload = _patch_frozen_json_object(
                        event.data,
                        {
                            "origin_execution_id": event.execution_id,
                            "origin_sequence": event.sequence,
                        },
                        overwrite=True,
                    )
                    await self.record.emit(
                        execution_id=event.execution_id,
                        parent_execution_id=parent.execution_id,
                        span_id=event.span_id,
                        parent_span_id=event.parent_span_id,
                        event_id=event.event_id,
                        timestamp_unix_ns=event.timestamp_unix_ns,
                        module_path=path,
                        kind=event.kind,
                        data=payload,
                    )

                result = await invoke_remote_child(
                    message,
                    context,
                    plan_id=module.plan_id,
                    graph_hash=module.graph_hash,
                    required_capabilities=module.required_capabilities,
                    placement_mode=module.placement.mode.value,
                    pinned_target_id=module.placement.target_id,
                    deadline=self.record.deadline,
                    trace_id=self.record.trace_id,
                    parent_execution_id=parent.execution_id,
                    parent_span_id=child_span_id,
                    event_sink=relay_remote_event,
                    child_execution_id=child_execution_id,
                    attempt=self.record.attempt,
                    idempotency_key=(
                        f"{self.record.idempotency_key or self.record.execution_id}:"
                        f"remote:{module.binding_ref}:{self.record.child_calls}"
                    ),
                )
            else:
                result = await invoke(message, context, deadline=self.record.deadline)
            validated = _validate_result(result)
        except asyncio.CancelledError:
            await self.record.emit(
                execution_id=child_execution_id,
                parent_execution_id=parent.execution_id,
                span_id=child_span_id,
                parent_span_id=parent.span_id,
                module_path=path,
                kind="span.cancelled",
                data={"remote": True},
            )
            raise
        except BaseException as exc:
            await self.record.emit(
                execution_id=child_execution_id,
                parent_execution_id=parent.execution_id,
                span_id=child_span_id,
                parent_span_id=parent.span_id,
                module_path=path,
                kind="span.failed",
                data={"remote": True, "error_type": type(exc).__name__},
            )
            raise
        else:
            await self.record.emit(
                execution_id=child_execution_id,
                parent_execution_id=parent.execution_id,
                span_id=child_span_id,
                parent_span_id=parent.span_id,
                module_path=path,
                kind="span.completed",
                data={"remote": True},
            )
            return validated
        finally:
            task = asyncio.current_task()
            if parent_had_lease and (task is None or task.cancelling() == 0):
                self.record.phase = ExecutionPhase.WAITING_RESUME
                await self._resume_runnable(parent)
                self.record.phase = ExecutionPhase.RUNNING

    async def emit_event(
        self,
        module: Module[Any, Any],
        kind: str,
        data: Mapping[str, JsonValue],
    ) -> None:
        if not isinstance(kind, str) or not kind:
            raise ValueError("event kind must be a non-empty string")
        frame = _execution_frame.get()
        await self.record.emit(
            execution_id=frame.execution_id if frame is not None else None,
            parent_execution_id=(
                frame.parent_execution_id if frame is not None else self.record.parent_execution_id
            ),
            module_path=(
                frame.module_path if frame is not None else self._path_for(module)
            ),
            kind=kind,
            data=data,
        )

    @asynccontextmanager
    async def model_permit(self) -> AsyncIterator[CapacityPermit]:
        frame = _execution_frame.get()
        if frame is None:  # pragma: no cover - managed scope invariant
            raise RuntimeError("managed model wait has no execution frame")
        async with self._resource_permits([frame.binding_state.model]) as permit:
            yield permit

    @asynccontextmanager
    async def tool_permit(
        self, resource_key: str | None = None
    ) -> AsyncIterator[CapacityPermit]:
        frame = _execution_frame.get()
        if frame is None:  # pragma: no cover - managed scope invariant
            raise RuntimeError("managed tool wait has no execution frame")
        gates = frame.runtime._tool_gates(frame.binding_state, resource_key)
        async with self._resource_permits(gates) as permit:
            yield permit

    def resolve_model_invoker(self, model_group: str) -> object:
        frame = _execution_frame.get()
        runtime = self.runtime if frame is None else frame.runtime
        try:
            return runtime._model_invokers[model_group]
        except KeyError as exc:
            raise RuntimeError(
                f"no managed ModelInvoker registered for group {model_group!r}"
            ) from exc

    def model_call_options(self, model_group: str) -> Mapping[str, JsonValue]:
        frame = _execution_frame.get()
        calls = self.record.model_calls if frame is None else frame.model_calls
        if isinstance(calls, Mapping):
            value = calls.get(model_group)
            if isinstance(value, Mapping):
                return value
        return {}

    def resolve_model_deployment(self, model_group: str) -> object:
        frame = _execution_frame.get()
        admission = (
            self.record.model_admission if frame is None else frame.model_admission
        )
        if admission is None:
            raise ExecutionAdmissionError(
                f"model group {model_group!r} has no active admission"
            )
        return admission.snapshot(model_group)

    def model_deployment_lease(self, deployment: object) -> Any:
        frame = _execution_frame.get()
        runtime = self.runtime if frame is None else frame.runtime
        return runtime._model_deployment_lease(deployment)

    def resolve_tool_registry(self) -> object:
        frame = _execution_frame.get()
        runtime = self.runtime if frame is None else frame.runtime
        registry = runtime._tool_registry
        if registry is None:
            raise RuntimeError("no managed ExecutorRegistry is attached")
        return registry

    def tool_idempotency_key(self, call_id: str) -> str:
        frame = _execution_frame.get()
        module_path = frame.module_path if frame is not None else self.record.plan.root
        occurrence = frame.module_occurrence if frame is not None else 0
        return f"{self.record.execution_id}:{module_path}:{occurrence}:{call_id}"

    def resolve_tool_task_manager(self) -> object | None:
        frame = _execution_frame.get()
        return None if frame is None else frame.runtime._tool_tasks

    async def wait_tool_task(self, task_id: str, timeout: float) -> object | None:
        from pygent.tool.executors import ToolTaskManager
        from pygent.tool.task_handle import ToolTaskHandle

        manager = self.resolve_tool_task_manager()
        if manager is None:
            raise RuntimeError("this Runtime has no ToolTaskManager")
        frame = _execution_frame.get()
        if frame is None:
            raise RuntimeError("managed task wait has no execution frame")
        held = frame.runnable_held
        if held:
            self._release_runnable(frame)
        try:
            return await ToolTaskHandle(cast(ToolTaskManager, manager), task_id).wait(timeout)
        finally:
            current = asyncio.current_task()
            if held and (current is None or current.cancelling() == 0):
                await self._resume_runnable(frame)

    async def submit_tool_task(self, spec: ToolSpec, call: ToolCall) -> ToolTaskAdmission:
        """Submit a detached ToolTask through the active deployment Runtime."""

        frame = _execution_frame.get()
        if frame is None:  # pragma: no cover - managed scope invariant
            raise RuntimeError("managed ToolTask submission has no execution frame")
        manager = frame.runtime._tool_tasks
        registry = frame.runtime._tool_registry
        if manager is None or registry is None:
            return ToolTaskAdmission(
                error="detach requires a managed ToolTaskManager and ExecutorRegistry",
                error_kind="capability_error",
                error_code="detach_unavailable",
            )
        binding_state = frame.binding_state
        try:
            executor = registry.resolve(spec.tool_id, spec.version)
            support = validate_executor_sandbox(
                spec, executor,
                durable=self.record.history is not None and spec.wait_timeout is None,
            )
        except ToolExecutionError as exc:
            return ToolTaskAdmission(
                error=str(exc),
                error_kind=exc.kind,
                error_code=exc.code,
                missing_capabilities=exc.missing_capabilities,
            )
        except LookupError:
            return ToolTaskAdmission(
                error=f"no executor registered for {spec.tool_id}@{spec.version}",
                error_kind="capability_error",
                error_code="executor_unavailable",
            )
        execute = frame.runtime._detached_tool_execution(
            binding_state, registry, origin_execution_id=self.record.execution_id
        )
        if self.record.history is not None:
            prepare_job = getattr(manager, "prepare_job", None)
            if (
                not callable(prepare_job)
                or getattr(manager, "history", None) is not self.record.history
            ):
                return ToolTaskAdmission(
                    error="durable detach requires a matching durable ToolTaskManager",
                    error_kind="capability_error",
                    error_code="durability_unavailable",
                )
            capabilities = ["durability.sqlite"]
            if spec.sandbox_profile is not None:
                capabilities.append(f"tool.sandbox.{spec.sandbox_profile}")
                if isinstance(support, SandboxExecutorSupport):
                    fingerprint = support.capability_for_fingerprint()
                    if fingerprint is not None:
                        capabilities.append(fingerprint)
            required_capabilities = tuple(capabilities)
            if not set(required_capabilities) <= frame.runtime.capabilities:
                missing = tuple(sorted(set(required_capabilities) - frame.runtime.capabilities))
                return ToolTaskAdmission(
                    error="durable detach is missing required capabilities",
                    error_kind="capability_error",
                    error_code="missing_sandbox_capability",
                    missing_capabilities=missing,
                )
            stack = _module_stack.get()
            module_path = stack[-1] if stack else self.record.plan.root
            frame = _execution_frame.get()
            module_occurrence = frame.module_occurrence if frame is not None else 0
            logical_key = (
                "sha256:"
                + hashlib.sha256(
                    json.dumps(
                        {
                            "execution_id": self.record.execution_id,
                            "root": self.record.plan.root,
                            "module_path": module_path,
                            "module_occurrence": module_occurrence,
                            "call_id": call.call_id,
                            "idempotency_key": call.idempotency_key,
                        },
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode("utf-8")
                ).hexdigest()
            )
            task = await prepare_job(
                spec,
                call,
                logical_key=logical_key,
                binding_id=binding_state.policy.name,
                plan_id=self.record.plan.plan_id,
                required_capabilities=required_capabilities,
                execution=execute,
            )
        else:
            task = await manager.prepare(spec, call, execution=execute)
        # Admission-boundary identity record, scoped to this execution and
        # dropped with it: the tool layer's synchronous cancellation cleanup
        # reads it when a cancel lands before this coroutine returns. Both
        # the durable Job and the plain ToolTask admission paths record here.
        self.record.tool_task_admissions[call.call_id] = (manager, task)
        if spec.wait_timeout is not None:
            # Independent work must start before the Parent observes it. Its
            # execution context is cleared by ToolCallLayer's admission scope.
            await manager.start(task.task_id)
        else:
            self.record.deferred_tool_tasks.append((manager, task.task_id))
        return ToolTaskAdmission(task=task)

    @asynccontextmanager
    async def _resource_permits(
        self, gates: list[ResourceCapacityGate]
    ) -> AsyncIterator[CapacityPermit]:
        """Handoff execution capacity while an external resource owns execution."""

        frame = _execution_frame.get()
        if frame is None:  # pragma: no cover - managed scope invariant
            raise RuntimeError("managed resource wait has no execution frame")
        self._release_runnable(frame)
        try:
            unique_gates = tuple(dict.fromkeys(gates))
            async with AsyncExitStack() as stack:
                permits: list[CapacityPermit] = []
                for gate in unique_gates:
                    permits.append(await stack.enter_async_context(gate.permit()))
                permit = next(
                    (
                        item
                        for item in reversed(permits)
                        if item.fencing_token is not None
                    ),
                    permits[-1],
                )
                capacity_token = _capacity_permit.set(permit)
                try:
                    yield permit
                finally:
                    _capacity_permit.reset(capacity_token)
        finally:
            await self._resume_runnable(frame)

    def _release_runnable(self, frame: _ExecutionFrame) -> None:
        if frame.runnable_held:
            frame.runnable_held = False
            frame.binding_state.runnable.release()
            if frame.parent_execution_id is None:
                self.record.runnable_held = False

    async def _resume_runnable(self, frame: _ExecutionFrame) -> None:
        if not frame.runnable_held and not self.record.terminal:
            await frame.runtime._await_until(
                frame.deadline,
                frame.binding_state.runnable.acquire(resume=True),
            )
            frame.runnable_held = True
            if frame.parent_execution_id is None:
                self.record.runnable_held = True

    async def wait_external(
        self,
        *,
        kind: str,
        key: str,
        request: Mapping[str, JsonValue],
        timeout: float | None,
    ) -> Mapping[str, JsonValue]:
        frame = _execution_frame.get()
        if frame is None:  # pragma: no cover - managed scope invariant
            raise RuntimeError("managed external wait has no execution frame")
        self._release_runnable(frame)
        try:
            return await frame.runtime._wait_external(
                self.record,
                frame,
                kind=kind,
                key=key,
                request=request,
                timeout=timeout,
            )
        finally:
            await self._resume_runnable(frame)

    async def execute_effect(
        self,
        *,
        spec: EffectSpec,
        request: Mapping[str, JsonValue],
        operation: Callable[[], Awaitable[JsonValue]],
    ) -> EffectOutcome[JsonValue]:
        """Run or deterministically replay one provider/executor side effect."""

        if not isinstance(spec, EffectSpec):
            raise TypeError("spec must be an EffectSpec")
        stack = _module_stack.get()
        module_path = stack[-1] if stack else self.record.plan.root
        call_index = self.record.effect_calls.get(module_path, 0)
        self.record.effect_calls[module_path] = call_index + 1
        history = self.record.history
        disposition = EffectDisposition.EXECUTED
        if history is None:
            result = freeze_json(await operation())
        else:
            spec_value = {
                "side_effect": spec.side_effect.value,
                "idempotency": spec.idempotency.value,
                "retry_policy": spec.retry_policy.value,
                "idempotency_key": spec.idempotency_key,
            }
            stored, created = await self._open_effect(
                history,
                module_path=module_path,
                call_index=call_index,
                effect_type=spec.effect_type,
                request=request,
                spec=spec_value,
            )
            if stored.status == "completed":
                if stored.result is None:  # pragma: no cover - store invariant
                    raise RuntimeError("completed effect has no result")
                result = stored.result
                disposition = EffectDisposition.REPLAYED
            elif stored.status == "interrupted":
                raise StepInterrupted(
                    f"effect {spec.effect_type!r} was cancelled by a journaled "
                    "step interrupt"
                )
            elif stored.status == "unknown":
                raise EffectRecoveryUnknown(
                    f"effect {spec.effect_type!r} has an unknown committed state"
                )
            elif created or spec.retry_policy is EffectRetryPolicy.REPLAY_SAFE:
                if not created:
                    disposition = EffectDisposition.RETRIED
                try:
                    result = freeze_json(await operation())
                except asyncio.CancelledError:
                    # The child was cancelled while this effect was in flight.
                    # Report the call identity to the Owner: a journaled step
                    # interrupt finalizes reported started effects atomically
                    # with its decision, while any other cancellation (root
                    # cancel, deadline, owner loss) leaves the row to the
                    # original effect recovery rules.
                    self.record.pending_interrupt_effects.append(
                        (module_path, call_index)
                    )
                    raise
                await history.complete_effect(
                    execution_id=self.record.execution_id,
                    module_path=module_path,
                    call_index=call_index,
                    result=result,
                )
            else:
                await history.mark_effect_unknown(
                    execution_id=self.record.execution_id,
                    module_path=module_path,
                    call_index=call_index,
                )
                raise EffectRecoveryUnknown(
                    f"effect {spec.effect_type!r} may already have committed"
                )
        await self.record.emit(
            parent_execution_id=self.record.parent_execution_id,
            module_path=module_path,
            kind=f"effect.{disposition.value}",
            data={
                "effect_type": spec.effect_type,
                "call_index": call_index,
                "effect_id": f"{self.record.execution_id}:{module_path}:{call_index}",
                "attempt": self.record.attempt,
            },
        )
        return EffectOutcome(
            value=result,
            disposition=disposition,
            effect_id=f"{self.record.execution_id}:{module_path}:{call_index}",
            attempt=self.record.attempt,
        )

    async def _open_effect(
        self,
        history: Any,
        *,
        module_path: str,
        call_index: int,
        effect_type: str,
        request: Mapping[str, JsonValue],
        spec: Mapping[str, JsonValue],
    ) -> tuple[Any, bool]:
        """Begin one effect call, or replay it under a journaled step interrupt.

        Children the original attempt cancelled must not execute again: a
        committed row replays through the digest-checked path, a missing row
        means the step ended before this effect began, and a fresh row under a
        still-running child is a replay determinism violation.
        """

        replayed = _replayed_step_interrupt.get()
        if replayed is None:
            return await history.begin_effect(
                execution_id=self.record.execution_id,
                module_path=module_path,
                call_index=call_index,
                effect_type=effect_type,
                request=request,
                spec=spec,
            )
        position, cancelled = replayed
        try:
            stored = await history.replay_effect(
                execution_id=self.record.execution_id,
                module_path=module_path,
                call_index=call_index,
                effect_type=effect_type,
                request=request,
                spec=spec,
            )
        except KeyError:
            if position not in cancelled:
                raise NonDeterministicReplayError(
                    "replayed interrupted step expects committed history for "
                    f"effect {effect_type!r}"
                ) from None
            raise StepInterrupted(
                f"effect {effect_type!r} step was interrupted before commit"
            ) from None
        return stored, False


__all__ = ["_ManagedScope"]
