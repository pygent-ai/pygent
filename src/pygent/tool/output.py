"""Bounded text projections and per-execution output storage."""

from __future__ import annotations

import hashlib
import math
import os
import re
import time
from collections.abc import Callable
from contextlib import suppress
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import BinaryIO
from uuid import uuid4


@dataclass(frozen=True)
class OutputPolicy:
    """Caps on managed text artifacts in one run, independent of raw capture."""

    max_bytes: int = 128 * 1024 * 1024
    retention_seconds: float | None = 7 * 86400
    snapshot_bytes: int = 4096
    query_timeout_seconds: float | None = 600

    def __post_init__(self):
        for value in (self.max_bytes, self.snapshot_bytes):
            if type(value) is not int or value <= 0:
                raise ValueError("output byte limits must be positive integers")
        for value in (self.retention_seconds, self.query_timeout_seconds):
            if value is not None and (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(
                    "output retention and query timeout must be positive seconds or null"
                )


DEFAULT_OUTPUT_POLICY = OutputPolicy()


_ARTIFACT = re.compile(r"(?:log-[0-9a-f]{32}\.log|result-[0-9a-f]{64}\.txt)")


@dataclass
class OutputStore:
    directory: Path
    redact: Callable[[str], str] = str
    policy: OutputPolicy | None = None
    metadata: dict[str, object] = field(default_factory=dict, init=False)

    _protected: Path | None = field(default=None, init=False)

    def _prepare(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        if (
            self.policy
            and self.directory.resolve()
            != self.directory.parent.resolve() / self.directory.name
        ):
            raise OSError("managed output directory cannot redirect outside the run")

    def open_log(self, prefix: str) -> BinaryIO:
        self._prepare()
        if not self.policy:
            return NamedTemporaryFile(
                mode="wb",
                dir=self.directory,
                prefix=f".{prefix}_",
                suffix=".log",
                delete=False,
            )
        # POSIX allows unlinking open files. Hold an advisory lock for the
        # lifetime of this stream. Windows already denies delete sharing.
        path = self.directory / f"log-{uuid4().hex}.log"
        stream = open(  # noqa: SIM115 - owned by ShellOutput
            path, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)
        )
        try:
            if os.name == "posix":
                import fcntl

                fcntl.flock(stream, fcntl.LOCK_EX)
            self._protected = path
            return stream
        except BaseException:
            stream.close()
            raise

    def prune(self) -> None:
        """Evict only owned, closed artifacts, oldest first. Never evict the current result."""
        if not self.policy or not self.directory.exists():
            return
        self._prepare()
        now = time.time()
        age = self.policy.retention_seconds
        total = 0
        files = []
        for entry in self.directory.iterdir():
            if (
                not _ARTIFACT.fullmatch(entry.name)
                or entry.is_symlink()
                or not entry.is_file()
            ):
                continue
            with suppress(OSError):
                info = entry.stat()
                total += info.st_size
                if entry != self._protected:
                    files.append((info.st_mtime, entry, info.st_size))
        for modified, path, size in sorted(files):
            if total <= self.policy.max_bytes and (
                age is None or now - modified <= age
            ):
                break
            with suppress(OSError):
                if os.name == "posix" and path.suffix == ".log":
                    import fcntl

                    with path.open("rb") as stream:
                        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        path.unlink()
                else:
                    path.unlink()
                total -= size

    def save_redacted_text(self, text: str) -> Path:
        """Atomically publish one immutable UTF-8 artifact per redacted result."""
        self._prepare()
        data = text.encode()
        if self.policy and len(data) > self.policy.max_bytes:
            raise OSError("result exceeds run output budget")
        path = self.directory / f"result-{hashlib.sha256(data).hexdigest()}.txt"
        self._protected = path
        if (
            path.is_file()
            and not path.is_symlink()
            and path.stat().st_size == len(data)
            and path.read_bytes() == data
        ):
            return path
        pending = None
        try:
            with NamedTemporaryFile(
                mode="wb", dir=self.directory, suffix=".tmp", delete=False
            ) as stream:
                pending = Path(stream.name)
                stream.write(data)
            os.replace(pending, path)
        finally:
            if pending is not None:
                pending.unlink(missing_ok=True)
        return path


# Scoped to the executor, including work that outlives the foreground wait.
current_store: ContextVar[OutputStore | None] = ContextVar(
    "tool_output_store", default=None
)


@dataclass(frozen=True)
class TextBudget:
    chars: int
    lines: int

    def fits(self, text: str) -> bool:
        return len(text) <= self.chars and len(text.splitlines()) <= self.lines

    def preview(self, text: str, *, tail: bool = False) -> str:
        if self.fits(text):
            return text
        if not tail or self.lines < 3 or self.chars < 10:
            return "\n".join(text[: self.chars].splitlines()[: self.lines])
        marker = "\n[...]\n"
        room = self.chars - len(marker)
        head = TextBudget(room // 3, self.lines // 3)
        start = head.preview(text)
        end = text[-(room - head.chars) :].splitlines()[
            -(self.lines - head.lines - 1) :
        ]
        return start + marker + "\n".join(end)


MODEL_LIMIT = TextBudget(20_000, 200)
MODEL_PREVIEW = TextBudget(12_000, 120)
