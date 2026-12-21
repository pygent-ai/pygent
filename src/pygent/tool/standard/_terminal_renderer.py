"""Bounded terminal line editor for output previews, without screen wrapping."""

from __future__ import annotations

import re
from collections.abc import Callable

# A control sequence may span reads. CSI parameters and the editable screen
# are bounded independently of command output size.
_TOKEN = re.compile(
    r"[^\r\n\b\x1b]+|[\r\n\b]|\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\a\x1b]*(?:\a|\x1b\\)|[^\[\]])?"
)
_ROWS = 8
_WIDTH = 65536


class TerminalRenderer:
    def __init__(self, commit: Callable[[str], None]):
        self.commit = commit
        self.endings = ["\n"]
        self.rows = [""]
        self.y = self.x = 0
        self.pending = ""

    def _down(self, count: int):
        self.y += min(count, _ROWS)
        while self.y >= len(self.rows):
            self.rows.append("")
            self.endings.append("\n")
        while len(self.rows) > _ROWS:
            self.commit(self.rows.pop(0) + self.endings.pop(0))
            self.y -= 1

    def _control(self, token: str):
        if len(token) > 1024 or not token.startswith("\x1b["):
            return
        op = token[-1]
        fields = token[2:-1].split(";")
        args = [int(v[:6]) if v.isdecimal() else 0 for v in fields[:2]]
        n = args[0] or 1
        if op == "A":
            self.y = max(0, self.y - n)
        elif op == "B":
            self._down(n)
        elif op == "C":
            self.x = min(_WIDTH, self.x + n)
        elif op == "D":
            self.x = max(0, self.x - n)
        elif op == "G":
            self.x = min(_WIDTH, n - 1)
        elif op in ("H", "f"):
            self.y = min(len(self.rows) - 1, n - 1)
            self.x = min(_WIDTH, max(0, args[-1] - 1)) if len(args) > 1 else 0
        elif op == "K":
            row = self.rows[self.y]
            if args[0] == 0:
                self.rows[self.y] = row[: self.x]
            elif args[0] == 1:
                self.rows[self.y] = " " * min(len(row), self.x + 1) + row[self.x + 1 :]
            elif args[0] == 2:
                self.rows[self.y] = ""

    def feed(self, text: str):
        text = self.pending + text
        self.pending = ""
        for match in _TOKEN.finditer(text):
            token = match[0]
            if token == "\r":
                self.x = 0
            elif token == "\n":
                self.endings[self.y] = (
                    "\r\n"
                    if match.start() and text[match.start() - 1] == "\r"
                    else "\n"
                )
                self.x = 0
                self._down(1)
            elif token == "\b":
                self.x = max(0, self.x - 1)
            elif token == "\x1b":
                if (
                    len(text) - match.start() <= 1024
                    and "\n" not in text[match.start() :]
                ):
                    self.pending = text[match.start() :]
                    break
            elif token.startswith("\x1b"):
                self._control(token)
            else:
                row = self.rows[self.y]
                end = self.x + len(token)
                self.rows[self.y] = row[: self.x].ljust(self.x) + token + row[end:]
                self.x = end
                if end >= _WIDTH:
                    for idx in range(self.y):
                        self.commit(self.rows[idx] + self.endings[idx])
                    self.endings = self.endings[self.y :]
                    self.commit(self.rows[self.y])
                    self.rows = ["", *self.rows[self.y + 1 :]]
                    self.x = self.y = 0

    def visible(self, partial: str = "") -> str:
        if not partial:
            return (
                "".join(row + self.endings[i] for i, row in enumerate(self.rows[:-1]))
                + self.rows[-1]
            )
        committed = []
        preview = TerminalRenderer(committed.append)
        preview.rows = self.rows.copy()
        preview.endings = self.endings.copy()
        preview.x, preview.y, preview.pending = self.x, self.y, self.pending
        preview.feed(partial)
        return "".join(committed) + preview.visible()
