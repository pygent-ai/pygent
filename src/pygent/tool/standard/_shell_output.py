"""One capture per process, shared by pipe, PTY and ConPTY."""

from __future__ import annotations

import time
from collections import deque
from pathlib import Path
from typing import BinaryIO

from pygent.tool.output import OutputStore, current_store

from ._shell_decode import RecordDecoder
from ._terminal_renderer import TerminalRenderer


def capture_chunk(output, data: bytes, remaining: int) -> int:
    if isinstance(output, ShellOutput):
        output.feed(data)
        output = output.raw
    saved = data[:remaining]
    output.write(saved)
    return len(saved)


class ShellOutput:
    def __init__(
        self, raw: BinaryIO, cwd: str | Path, limit: int, capacity: int, prefix: str
    ):
        self.raw = raw
        self.limit = limit
        self.capacity = capacity
        self.store = current_store.get()
        self.received = 0
        self.started = time.monotonic()
        self.last_output_at = None
        self.decoder = RecordDecoder()
        self.screen = TerminalRenderer(self._commit)
        self.head = bytearray()
        self.tail = deque()
        self.size = 0
        self.committed = 0
        self.log = None
        self.error = None
        self.finished = False
        self.log_capped = False
        self._stable = 0
        self._stable_capped = False
        self._pending_log: list[str] = []
        self._pending_chars = 0
        self._store = self.store or OutputStore(Path(cwd))
        self._prefix = prefix
        self._log_limit = (
            min(capacity, self._store.policy.max_bytes)
            if self._store.policy
            else capacity
        )

    def open_log(self):
        if self.log is None and self.error is None:
            try:
                self.log = self._store.open_log(self._prefix)
            except OSError as exc:
                self.error = str(exc)

    @property
    def path(self):
        return str(self.log.name) if self.log and not self.error else None

    def _write(self, text):
        if not self.log or self.log.closed or self.error:
            return
        try:
            data = self._store.redact(text).encode()
            room = self._log_limit - self.log.tell()
            if len(data) > room:
                self.log_capped = True
                data = data[:room].decode("utf8", "ignore").encode()
            self.log.write(data)
        except OSError as exc:
            self.error = str(exc)

    def _commit(self, text):
        data = text.encode()
        self.head.extend(data[: max(0, self.limit // 4 - len(self.head))])
        if self.tail and len(self.tail[-1]) + len(data) < 4096:
            self.tail[-1].extend(data)
        else:
            self.tail.append(bytearray(data))
        self.size += len(data)
        self.committed += len(data)
        while self.size - len(self.tail[0]) >= self.limit:
            self.size -= len(self.tail.popleft())
        if self.log and not self.error and not self._stable_capped:
            self._pending_log.append(text)
            self._pending_chars += len(text)
            if self._pending_chars >= 65536 or len(self._pending_log) >= 256:
                self._flush_stable()

    def feed(self, data):
        self.received += len(data)
        self.last_output_at = time.time()
        for record in self.decoder.feed(data):
            self.screen.feed(record)

    def _flush_stable(self):
        try:
            self.log.seek(self._stable)
            self.log_capped = self._stable_capped
            self._write("".join(self._pending_log))
            self._stable_capped = self.log_capped
            self._stable = self.log.tell()
        except OSError as exc:
            self.error = str(exc)
        finally:
            self._pending_log.clear()
            self._pending_chars = 0

    def flush_log(self):
        if not self.log or self.log.closed or self.error:
            return
        try:
            self._flush_stable()
            self._write(self.screen.visible())
            self.log.truncate()
            self.log.flush()
        except OSError as exc:
            self.error = str(exc)

    def _recent(self, limit: int) -> tuple[bytes, bytes]:
        visible = self.screen.visible(self.decoder.partial()).encode()
        parts = [visible]
        size = len(visible)
        for part in reversed(self.tail):
            if size >= limit:
                break
            parts.append(part)
            size += len(part)
        return visible, b"".join(reversed(parts))[-limit:]

    def window(self, limit: int) -> tuple[int, str]:
        """Return a UTF-8-aligned window and its rendered byte offset."""
        visible, recent = self._recent(min(limit, self.limit))
        text = recent.decode("utf8", "ignore")
        return self.committed + len(visible) - len(text.encode()), text

    def project(self, limit, *, tail_only=False):
        limit = min(limit, self.limit)
        visible, data = self._recent(limit)
        truncated = self.committed + len(visible) > limit
        if truncated and not tail_only and limit >= 16:
            head = (bytes(self.head[: limit // 4]) + visible)[: limit // 4].decode(
                "utf8", "ignore"
            )
            end = data[-(limit - limit // 4 - 7) :].decode("utf8", "ignore")
            return head + "\n[...]\n" + end, True
        return data.decode("utf8", "ignore"), truncated

    def snapshot(self, *, cleanup_complete: bool | None = None):
        limit = self._store.policy.snapshot_bytes if self._store.policy else 4096
        self.flush_log()
        text, truncated = self.project(min(limit, self.limit), tail_only=True)
        if self.store:
            return {
                "tail": self.store.redact(text),
                "tail_truncated": truncated,
                **(
                    {"cleanup_complete": cleanup_complete}
                    if cleanup_complete is not None
                    else {}
                ),
                "output_path": self.path,
                "total_bytes": self.received,
                "elapsed_seconds": round(time.monotonic() - self.started, 3),
                "last_output_at": self.last_output_at,
                "capture_truncated": self.received > self.capacity,
                "log_truncated": self.log_capped,
                "log_error": self.error,
            }
        return text + (f"\n[output log: {self.path}]" if self.path else "")

    def final_text(
        self, formatted: str, exit_code: int | str, *, truncated: bool
    ) -> str:
        """Retain structured log details for managed runs and inline them otherwise."""
        if self.store:
            self.store.metadata.update(
                output_path=self.path,
                total_bytes=self.received,
                capture_truncated=self.received > self.capacity,
                log_truncated=self.log_capped,
                output_truncated=truncated,
                exit_code=exit_code,
                log_error=self.error,
            )
            return formatted
        if self.path:
            formatted += f"\n[output log: {self.path}]"
        if self.log_capped:
            formatted += "\n[text log truncated]"
        if self.error:
            formatted += f"\n[log unavailable: {self.error}]"
        return formatted

    def finish(self, *, discard_log: bool = False) -> None:
        if not self.finished:
            for record in self.decoder.feed(b"", final=True):
                self.screen.feed(record)
            self.flush_log()
            self.finished = True
            if self.log:
                try:
                    self.log.close()
                    if discard_log:
                        Path(self.log.name).unlink(missing_ok=True)
                        self.log = None
                except OSError as exc:
                    self.error = str(exc)

    @property
    def closed(self):
        return self.raw.closed

    def close(self):
        try:
            self.finish()
        finally:
            self.raw.close()
