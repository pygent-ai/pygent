"""Decode complete records, retaining partial code units across pipe reads."""

from __future__ import annotations

from ._encoding import code_page_candidates, unique_encodings

MAX_OUTPUT_BYTES = 512 * 1024


def _looks_like_utf16(data: bytes) -> bool:
    if not data:
        return False
    sample = data[:256]
    return sample.count(b"\x00") >= max(2, len(sample) // 5)


def _guess_utf16_encoding(data: bytes) -> str | None:
    if data.startswith(b"\xff\xfe"):
        return "utf-16-le"
    if data.startswith(b"\xfe\xff"):
        return "utf-16-be"
    sample = data[:256]
    if len(sample) < 4:
        return None
    even_nulls = sample[0::2].count(0)
    odd_nulls = sample[1::2].count(0)
    threshold = max(2, len(sample) // 20)
    if odd_nulls >= threshold and odd_nulls > even_nulls * 2:
        return "utf-16-le"
    if even_nulls >= threshold and even_nulls > odd_nulls * 2:
        return "utf-16-be"
    return None


def _decode_mixed_utf16_prefix(data: bytes) -> str | None:
    encoding = _guess_utf16_encoding(data)
    if encoding not in {"utf-16-le", "utf-16-be"}:
        return None
    newline = b"\n\x00" if encoding == "utf-16-le" else b"\x00\n"
    search_from = 0
    while True:
        newline_at = data.find(newline, search_from)
        if newline_at < 0:
            return None
        prefix_end = newline_at + len(newline)
        suffix = data[prefix_end:]
        if not suffix:
            return None
        if _guess_utf16_encoding(suffix) or _looks_like_utf16(suffix):
            search_from = prefix_end
            continue
        prefix = data[:prefix_end]
        try:
            decoded_prefix = prefix.decode(encoding, errors="strict")
        except UnicodeDecodeError:
            decoded_prefix = prefix.decode(encoding, errors="replace")
        return decoded_prefix + decode_output(suffix, max_bytes=len(suffix))


def decode_output(data: bytes, max_bytes: int = MAX_OUTPUT_BYTES) -> str:
    """Decode bounded shell output, tolerating UTF-16 and host code pages."""

    if not data:
        return ""
    data = data[:max_bytes]
    if data.isascii() and b"\0" not in data:
        return data.decode("ascii")
    mixed_output = _decode_mixed_utf16_prefix(data)
    if mixed_output is not None:
        return mixed_output
    guessed_utf16 = _guess_utf16_encoding(data)
    utf16_candidates: list[str | None] = []
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        utf16_candidates = ["utf-16", guessed_utf16]
    elif guessed_utf16:
        utf16_candidates = [guessed_utf16]
    elif _looks_like_utf16(data):
        utf16_candidates = ["utf-16", "utf-16-le", "utf-16-be"]
    for encoding in unique_encodings(
        *utf16_candidates,
        *code_page_candidates(),
    ):
        candidate = data
        if (
            encoding.lower().replace("_", "-").startswith("utf-16")
            and len(candidate) % 2
        ):
            candidate = candidate[:-1]
        try:
            return candidate.decode(encoding, errors="strict")
        except UnicodeDecodeError as exc:
            normalized = encoding.lower().replace("_", "-")
            if (
                normalized in {"utf-8", "utf-8-sig"}
                and exc.reason == "unexpected end of data"
                and exc.start >= len(candidate) - 4
            ):
                return candidate.decode(encoding, errors="replace")
        except LookupError:
            continue
    return data.decode("utf-8", errors="replace")


class RecordDecoder:
    """Keep a bounded undecoded suffix so encoding detection can restart per line."""

    def __init__(self):
        self.pending = bytearray()
        self.encoding = None
        self.previous_utf16 = None

    def feed(self, data: bytes, final: bool = False):
        self.pending.extend(data)
        buf = self.pending
        start = 0
        while start < len(buf):
            if self.encoding is None:
                sample = bytes(buf[start : start + 4])
                if not final and len(sample) < 4 and b"\n" not in sample:
                    break
                self.encoding = (
                    _guess_utf16_encoding(sample)
                    if b"\0" in sample or sample.startswith((b"\xff\xfe", b"\xfe\xff"))
                    else None
                ) or ""
            enc = self.encoding
            if not enc and self.previous_utf16:
                # A BOM is generally present only on the first line. A native
                # UTF-8 program may also follow a UTF-16 PowerShell prefix.
                stop = min(start + 65536, len(buf))
                lf = buf.find(b"\n", start, stop)
                if lf < 0:
                    if not final and stop - start < 65536:
                        break
                    lf = stop
                if (
                    not final
                    and lf + 1 == len(buf)
                    and self.previous_utf16 == "utf-16-le"
                ):
                    break
                first = bytes(buf[start:lf])
                try:
                    decoded = first.decode("utf-8")
                except UnicodeDecodeError:
                    decoded = "\0"
                if any(ord(c) < 32 and c not in "\r\t" for c in decoded) or (
                    self.previous_utf16 == "utf-16-le" and buf.startswith(b"\n\0", lf)
                ):
                    enc = self.encoding = self.previous_utf16
                self.previous_utf16 = None
            sep = {"utf-16-le": b"\n\0", "utf-16-be": b"\0\n"}.get(enc, b"\n")
            pos = buf.find(sep, start, start + 65536)
            while enc and pos >= 0 and (pos - start) % 2:
                pos = buf.find(sep, pos + 1, start + 65536)
            # Consume completed progress updates even when no LF is ever written.
            # Leave a final CR pending so a split CRLF remains a single newline.
            if not enc and pos < 0:
                last_cr = buf.rfind(b"\r", start, min(len(buf) - 1, start + 65536))
                if last_cr >= start:
                    pos = last_cr
            if pos < 0 and len(buf) - start < 65536 and not final:
                break
            end = pos + len(sep) if pos >= 0 else min(len(buf), start + 65536)
            if pos < 0 and not enc and end - start == 65536 and buf[end - 1] == 13:
                end -= 1
            block = bytes(buf[start:end])
            if enc:
                if pos < 0 and len(block) == 65536:
                    order = "little" if enc.endswith("le") else "big"
                    if 0xD800 <= int.from_bytes(block[-2:], order) <= 0xDBFF:
                        end -= 2
                        block = block[:-2]
                text = block.decode(enc, "replace").removeprefix("\ufeff")
            else:
                if pos < 0 and (end < len(buf) or not final):
                    try:
                        block.decode("utf8")
                    except UnicodeDecodeError as exc:
                        if exc.reason == "unexpected end of data":
                            end = start + exc.start
                            block = block[: exc.start]
                text = decode_output(block)
            yield text
            start = end
            if pos >= 0:
                self.previous_utf16 = enc or None
                self.encoding = None
        del buf[:start]

    def partial(self) -> str:
        if self.encoding:
            return self.pending.decode(self.encoding, "replace").removeprefix("\ufeff")
        return decode_output(bytes(self.pending))
