from __future__ import annotations

import asyncio
import base64
import json
import locale
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
import zlib
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image
from pypdf import PdfWriter

from pygent import (
    IdempotencyPolicy,
    MediaBlock,
    ToolKit,
    ToolResultText,
    ToolSideEffect,
)
from pygent.tool.standard import _files as file_module
from pygent.tool.standard._encoding import detect_text_encoding
from pygent.tool.standard._files import FileTools
from pygent.tool.standard._paths import normalize_tool_path

from ._helpers import invoke_tool, succeeded


def _to_msys_path(path: Path) -> str:
    resolved = path.resolve()
    drive = resolved.drive.rstrip(":").lower()
    rest = resolved.as_posix()[3:]
    return f"/{drive}/{rest}"


def _parameters(handler) -> dict:
    return ToolKit(handler).definitions[0].parameters.to_dict()


def _encode_test_image(
    image: Image.Image,
    image_format: str,
    **options: object,
) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format=image_format, **options)
    return buffer.getvalue()


def _oversized_png_header(width: int, height: int) -> bytes:
    def chunk(kind: bytes, payload: bytes) -> bytes:
        checksum = zlib.crc32(kind + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", checksum)

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IEND", b"")


def _write_blank_pdf(
    path: Path,
    page_count: int = 1,
    *,
    width: float = 72,
    height: float = 72,
) -> None:
    writer = PdfWriter()
    for _ in range(page_count):
        writer.add_blank_page(width=width, height=height)
    with path.open("wb") as stream:
        writer.write(stream)


def _write_test_video(
    path: Path,
    *,
    size: str = "320x180",
    fps: int = 10,
    duration: float = 1,
    with_audio: bool = False,
) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg is not installed")
    command = [
        ffmpeg,
        "-nostdin",
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size={size}:rate={fps}",
    ]
    if with_audio:
        command.extend(("-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000"))
    command.extend(
        (
            "-t",
            str(duration),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
        )
    )
    if with_audio:
        command.extend(("-c:a", "aac", "-ac", "2"))
    else:
        command.append("-an")
    command.append(str(path))
    result = subprocess.run(
        command,
        check=False,
        capture_output=True,
        timeout=30,
    )
    if result.returncode != 0:
        pytest.skip("ffmpeg does not provide the libx264 test encoder")


def test_pdf_reader_uses_current_pypdf_backend(tmp_path) -> None:
    path = tmp_path / "blank.pdf"
    _write_blank_pdf(path)
    assert list(file_module._pdf_lines(path)) == ["--- page 1 ---"]


def test_resolve_path_handles_relative_paths(tmp_path):
    assert (
        normalize_tool_path("notes.txt", str(tmp_path))
        == (tmp_path / "notes.txt").resolve()
    )
    # Desktop-like paths are not rewritten by a framework alias; they are
    # resolved as ordinary paths from the workspace base when relative.
    assert (
        normalize_tool_path("C:/Users/Desktop/report.txt", str(tmp_path))
        == (tmp_path / "C:/Users/Desktop/report.txt").resolve()
    )


def test_file_toolkit_exposes_only_lowercase_tool_names(tmp_path):
    tools = FileTools(workspace_root=tmp_path)
    definitions = ToolKit(*tools.handlers).definitions

    assert [item.name for item in definitions] == [
        "edit",
        "edit_notebook",
        "glob",
        "grep",
        "read",
        "read_lints",
        "write",
    ]
    assert not {
        "Edit",
        "Glob",
        "Read",
        "Write",
        "delete_file",
        "read_file",
        "search_replace",
    }.intersection(item.name for item in definitions)


@pytest.mark.parametrize(
    "option",
    [
        {"max_read_bytes": 0},
        {"max_media_bytes": 0},
        {"max_image_output_bytes": 0},
        {"max_image_edge": 0},
        {"max_image_pixels": 0},
        {"max_video_output_bytes": 0},
        {"max_video_duration_seconds": 0},
        {"max_video_edge": 0},
        {"max_video_fps": 0},
        {"max_video_bit_rate": 0},
        {"max_pdf_render_pixels": 0},
        {"max_search_files": 0},
        {"max_search_output_bytes": 0},
        {"max_grep_line_length": 0},
    ],
)
def test_file_tools_require_positive_resource_limits(tmp_path, option) -> None:
    with pytest.raises(ValueError, match="limits must be positive"):
        FileTools(workspace_root=tmp_path, **option)


def test_read_schema_covers_text_pdf_and_media_options(tmp_path) -> None:
    tools = FileTools(workspace_root=tmp_path)

    definition = ToolKit(tools.read).definitions[0]
    schema = _parameters(tools.read)

    assert "rendered as images" in definition.description
    assert schema["required"] == ["file_path"]
    assert schema["additionalProperties"] is False
    assert set(schema["properties"]) == {"file_path", "limit", "offset", "page", "pages"}
    assert schema["properties"]["file_path"]["type"] == "string"
    assert "rendered as images" in schema["properties"]["pages"]["description"]


@pytest.mark.asyncio
async def test_read_renders_requested_pdf_pages_as_inline_images(tmp_path) -> None:
    _write_blank_pdf(tmp_path / "document.pdf", page_count=3)
    tools = FileTools(workspace_root=tmp_path)

    result = await invoke_tool(
        tools.read,
        {"file_path": "document.pdf", "pages": "2-3"},
    )

    assert result.status == "succeeded", (result.error_code, result.error)
    assert result.output["file_path"] == "document.pdf"
    assert result.output["mime_type"] == "application/pdf"
    assert [page["page"] for page in result.output["rendered_pages"]] == [2, 3]
    assert result.output["total_size_bytes"] == sum(
        page["size_bytes"] for page in result.output["rendered_pages"]
    )
    assert len(result.content) == 4
    for content_index, page_number in ((0, 2), (2, 3)):
        label = result.content[content_index]
        media = result.content[content_index + 1]
        assert isinstance(label, ToolResultText)
        assert f"page {page_number}" in label.text
        assert isinstance(media, MediaBlock)
        assert media.media_type == "image"
        assert media.mime_type == "image/png"
        assert media.detail == "high"
        assert base64.b64decode(media.source.base64_data or "").startswith(
            b"\x89PNG\r\n\x1a\n"
        )


@pytest.mark.asyncio
async def test_rendered_pdf_pages_use_image_normalization_limits(tmp_path) -> None:
    _write_blank_pdf(tmp_path / "document.pdf", width=300, height=100)
    tools = FileTools(workspace_root=tmp_path, max_image_edge=128)

    result = await invoke_tool(
        tools.read,
        {"file_path": "document.pdf", "pages": "1"},
    )

    assert result.status == "succeeded"
    page = result.output["rendered_pages"][0]
    assert page["original_dimensions"] == (600, 200)
    assert page["delivered_dimensions"] == (128, 42)
    assert page["transformed"] is True
    assert page["transformations"] == ("resize", "reencode")


@pytest.mark.asyncio
async def test_read_pdf_without_pages_still_extracts_text(tmp_path) -> None:
    _write_blank_pdf(tmp_path / "document.pdf")
    tools = FileTools(workspace_root=tmp_path)

    result = await invoke_tool(tools.read, {"file_path": "document.pdf"})

    assert result.status == "succeeded"
    assert result.output == "--- page 1 ---"
    assert result.content == (ToolResultText("--- page 1 ---"),)


@pytest.mark.asyncio
async def test_read_pdf_text_paginates_across_pages(tmp_path):
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = PdfWriter()
    for word in ("first", "second"):
        page = writer.add_blank_page(width=150, height=150)
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
        )
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 20 50 Td ({word}) Tj ET".encode())
        page[NameObject("/Contents")] = stream
    writer.write(tmp_path / "two.pdf")
    tools = FileTools(workspace_root=tmp_path)
    assert await succeeded(tools.read, file_path="two.pdf") == (
        "--- page 1 ---\nfirst\n\n--- page 2 ---\nsecond"
    )
    assert await succeeded(tools.read, file_path="two.pdf", offset=2, limit=3) == (
        "2|first\n3|\n4|--- page 2 ---\n"
    )
    assert await succeeded(tools.read, file_path="two.pdf", offset=5) == "5|second"
    assert await succeeded(tools.read, file_path="two.pdf", offset=6) == ""
    bounded = FileTools(workspace_root=tmp_path, max_read_bytes=15)
    assert "continue with offset=2" in await succeeded(
        bounded.read, file_path="two.pdf"
    )


@pytest.mark.asyncio
async def test_read_pdf_single_page_ignores_line_options(tmp_path):
    _write_blank_pdf(tmp_path / "doc.pdf", page_count=2)
    tools = FileTools(workspace_root=tmp_path)
    output = await succeeded(tools.read, file_path="doc.pdf", page=2, offset=0, limit=0)
    assert [item["page"] for item in output["rendered_pages"]] == [2]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options, code",
    [
        ({"page": 0}, "invalid_page_range"),
        ({"page": 2}, "page_out_of_range"),
        ({"pages": "1-21"}, "page_limit_exceeded"),
        ({"page": 1, "pages": "1-2"}, "invalid_read_options"),
        ({"offset": 0}, "invalid_read_options"),
        ({"limit": -1}, "invalid_read_options"),
    ],
)
async def test_read_pdf_validates_selected_mode(tmp_path, options, code):
    _write_blank_pdf(tmp_path / "doc.pdf")
    tools = FileTools(workspace_root=tmp_path)
    result = await invoke_tool(tools.read, {"file_path": "doc.pdf", **options})
    assert result.status == "failed"
    assert result.error_code == code


@pytest.mark.asyncio
async def test_read_text_ignores_pdf_selection(tmp_path):
    (tmp_path / "lines.txt").write_text("one\ntwo\n")
    tools = FileTools(workspace_root=tmp_path)
    assert (
        await succeeded(
            tools.read, file_path="lines.txt", page=0, pages="invalid", offset=2
        )
        == "2|two\n"
    )
    for args in ({"offset": 0}, {"limit": -1}):
        result = await invoke_tool(tools.read, {"file_path": "lines.txt", **args})
        assert result.error_code == "invalid_read_options"


@pytest.mark.asyncio
async def test_rendered_pdf_pages_share_media_byte_limit(tmp_path) -> None:
    _write_blank_pdf(tmp_path / "document.pdf", page_count=2)
    tools = FileTools(workspace_root=tmp_path, max_media_bytes=8)

    result = await invoke_tool(
        tools.read,
        {"file_path": "document.pdf", "pages": "1-2"},
    )

    assert result.status == "failed"
    assert result.error_code == "media_too_large"


@pytest.mark.asyncio
async def test_rendered_pdf_page_rejects_excessive_pixel_dimensions(tmp_path) -> None:
    _write_blank_pdf(
        tmp_path / "document.pdf",
        width=100_000,
        height=100_000,
    )
    tools = FileTools(workspace_root=tmp_path)

    result = await invoke_tool(
        tools.read,
        {"file_path": "document.pdf", "pages": "1"},
    )

    assert result.status == "failed"
    assert result.error_code == "pdf_page_too_large"


@pytest.mark.asyncio
async def test_pdf_render_pixel_limit_is_configurable(tmp_path) -> None:
    # 2600x2200 points render at scale 2.0 into 22.88M pixels: above the old
    # hardcoded 20M ceiling but below a raised configured limit.
    _write_blank_pdf(tmp_path / "document.pdf", width=2600, height=2200)
    strict = FileTools(workspace_root=tmp_path)
    raised = FileTools(workspace_root=tmp_path, max_pdf_render_pixels=24_000_000)
    tiny = FileTools(workspace_root=tmp_path, max_pdf_render_pixels=1)

    strict_result = await invoke_tool(
        strict.read, {"file_path": "document.pdf", "pages": "1"}
    )
    raised_result = await invoke_tool(
        raised.read, {"file_path": "document.pdf", "pages": "1"}
    )
    tiny_result = await invoke_tool(
        tiny.read, {"file_path": "document.pdf", "pages": "1"}
    )

    assert strict_result.status == "failed"
    assert strict_result.error_code == "pdf_page_too_large"
    assert raised_result.status == "succeeded", (raised_result.error_code, raised_result.error)
    assert raised_result.output["rendered_pages"][0]["page"] == 1
    assert tiny_result.status == "failed"
    assert tiny_result.error_code == "pdf_page_too_large"


@pytest.mark.asyncio
async def test_rendered_pdf_pages_reject_empty_page_selection(tmp_path) -> None:
    _write_blank_pdf(tmp_path / "document.pdf")
    tools = FileTools(workspace_root=tmp_path)

    result = await invoke_tool(
        tools.read,
        {"file_path": "document.pdf", "pages": ""},
    )

    assert result.status == "failed"
    assert result.error_code == "invalid_page_range"


@pytest.mark.asyncio
@pytest.mark.parametrize("option", [{"limit": 1}, {"offset": 1}])
async def test_rendered_pdf_pages_ignore_text_range_options(tmp_path, option) -> None:
    _write_blank_pdf(tmp_path / "document.pdf")
    tools = FileTools(workspace_root=tmp_path)

    result = await invoke_tool(
        tools.read,
        {"file_path": "document.pdf", "pages": "1", **option},
    )

    assert result.status == "succeeded"
    assert result.output["rendered_pages"][0]["page"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "media_type", "mime_type"),
    [
        ("shape.png", "image", "image/png"),
        ("clip.mp4", "video", "video/mp4"),
    ],
)
@pytest.mark.parametrize(
    "options",
    [
        {},
        {"limit": 1, "offset": 1},
        {"offset": 0},
        {"page": 1},
        {"pages": "1-2"},
        {"page": 0, "pages": "", "offset": -1, "limit": 0},
    ],
)
async def test_read_returns_inline_structured_media_content(
    tmp_path, monkeypatch, name, media_type, mime_type, options
) -> None:
    if media_type == "image":
        image = Image.new("RGB", (32, 24), "blue")
        data = _encode_test_image(image, "PNG")
        image.close()
    else:
        monkeypatch.setattr(file_module, "_load_video_backend", lambda: None)
        data = b"\x00\x00\x00\x18ftypmp42fixture"
    (tmp_path / name).write_bytes(data)
    tools = FileTools(workspace_root=tmp_path)

    result = await invoke_tool(tools.read, {"file_path": name, **options})

    assert result.status == "succeeded"
    assert result.output["file_path"] == name
    assert result.output["mime_type"] == mime_type
    assert result.output["size_bytes"] == len(data)
    assert isinstance(result.content[0], ToolResultText)
    media = result.content[1]
    assert isinstance(media, MediaBlock)
    assert media.media_type == media_type
    assert media.mime_type == mime_type
    assert media.source.kind == "inline"
    assert base64.b64decode(media.source.base64_data or "") == data
    if media_type == "image":
        assert result.output["original_dimensions"] == (32, 24)
        assert result.output["delivered_dimensions"] == (32, 24)
        assert result.output["transformed"] is False
        assert result.output["transformations"] == ()
    else:
        assert result.output["processing"] == "passthrough_unverified"
        assert result.output["original_video"] is None
        assert result.output["delivered_video"] is None
        assert "pygent-ai[video]" in result.output["processing_hint"]
        assert "ffprobe" in result.content[0].text


@pytest.mark.asyncio
async def test_read_video_without_ffmpeg_fails_only_when_normalization_is_required(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(file_module, "_load_video_backend", lambda: None)
    data = b"\x00\x00\x00\x18ftypmp42" + b"x" * 128
    (tmp_path / "large.mp4").write_bytes(data)
    tools = FileTools(
        workspace_root=tmp_path,
        max_media_bytes=256,
        max_video_output_bytes=64,
    )

    result = await invoke_tool(tools.read, {"file_path": "large.mp4"})

    assert result.status == "failed"
    assert result.error_code == "video_processing_unavailable"


@pytest.mark.asyncio
async def test_read_inspects_safe_video_without_changing_bytes(tmp_path) -> None:
    path = tmp_path / "safe.mp4"
    _write_test_video(path)
    original = path.read_bytes()
    tools = FileTools(workspace_root=tmp_path)

    result = await invoke_tool(tools.read, {"file_path": "safe.mp4"})

    assert result.status == "succeeded"
    assert result.output["processing"] == "passthrough"
    assert result.output["transformed"] is False
    assert result.output["original_video"]["dimensions"] == (320, 180)
    assert result.output["original_video"]["fps"] == 10
    assert result.output["delivered_video"] == result.output["original_video"]
    assert base64.b64decode(result.content[1].source.base64_data or "") == original
    assert (result.content[1].width, result.content[1].height) == (320, 180)
    assert result.content[1].duration_seconds == pytest.approx(1)
    assert result.content[1].fps == pytest.approx(10)
    assert result.content[1].has_audio is False


@pytest.mark.asyncio
async def test_read_normalizes_video_for_model_delivery(tmp_path) -> None:
    path = tmp_path / "source.mp4"
    _write_test_video(path, size="640x360", fps=30)
    tools = FileTools(
        workspace_root=tmp_path,
        max_video_edge=160,
        max_video_fps=8,
    )

    result = await invoke_tool(tools.read, {"file_path": "source.mp4"})

    assert result.status == "succeeded", (result.error_code, result.error)
    assert result.output["processing"] == "normalized"
    assert result.output["transformed"] is True
    assert result.output["transformations"] == ("resize", "frame_rate", "reencode")
    assert max(result.output["delivered_video"]["dimensions"]) <= 160
    assert result.output["delivered_video"]["fps"] <= 8
    assert result.output["delivered_video"]["video_codec"] == "h264"
    assert result.output["delivered_video"]["pixel_format"] == "yuv420p"
    assert result.output["size_bytes"] <= 12_000_000
    assert result.content[1].duration_seconds is not None
    assert result.content[1].fps is not None
    assert result.content[1].fps <= 8


@pytest.mark.asyncio
async def test_read_rejects_video_over_duration_limit(tmp_path) -> None:
    path = tmp_path / "long.mp4"
    _write_test_video(path, duration=1)
    tools = FileTools(workspace_root=tmp_path, max_video_duration_seconds=0.2)

    result = await invoke_tool(tools.read, {"file_path": "long.mp4"})

    assert result.status == "failed"
    assert result.error_code == "video_too_long"


@pytest.mark.asyncio
async def test_read_fails_fast_when_minimum_bit_rate_cannot_fit_budget(tmp_path) -> None:
    path = tmp_path / "long.mp4"
    _write_test_video(path, duration=4, with_audio=True)
    tools = FileTools(workspace_root=tmp_path, max_video_output_bytes=1)

    result = await invoke_tool(tools.read, {"file_path": "long.mp4"})

    assert result.status == "failed"
    assert result.error_code == "video_output_too_large"
    assert "minimum encode bit rate" in (result.error or "")
    assert "max_video_output_bytes" in (result.error or "")


@pytest.mark.asyncio
async def test_read_normalizes_video_with_configured_bit_rate_cap(tmp_path) -> None:
    path = tmp_path / "source.mp4"
    _write_test_video(path, size="640x360", fps=30)
    tools = FileTools(
        workspace_root=tmp_path,
        max_video_edge=160,
        max_video_fps=8,
        max_video_bit_rate=150_000,
    )

    result = await invoke_tool(tools.read, {"file_path": "source.mp4"})

    assert result.status == "succeeded", (result.error_code, result.error)
    assert result.output["processing"] == "normalized"
    assert result.output["size_bytes"] <= 12_000_000


@pytest.mark.asyncio
async def test_read_normalizes_video_audio_to_aac_mono(tmp_path) -> None:
    path = tmp_path / "stereo.mp4"
    _write_test_video(path, fps=20, with_audio=True)
    tools = FileTools(workspace_root=tmp_path, max_video_fps=10)

    result = await invoke_tool(tools.read, {"file_path": "stereo.mp4"})

    assert result.status == "succeeded", (result.error_code, result.error)
    assert result.output["processing"] == "normalized"
    assert "audio_codec" in result.output["transformations"]
    assert result.output["delivered_video"]["audio_codec"] == "aac"
    assert result.output["delivered_video"]["audio_channels"] == 1


@pytest.mark.asyncio
async def test_read_rejects_invalid_mp4_when_ffprobe_is_available(tmp_path) -> None:
    if file_module._load_video_backend() is None:
        pytest.skip("ffmpeg and ffprobe are not installed")
    (tmp_path / "broken.mp4").write_bytes(
        b"\x00\x00\x00\x18ftypmp42not-a-real-video"
    )
    tools = FileTools(workspace_root=tmp_path)

    result = await invoke_tool(tools.read, {"file_path": "broken.mp4"})

    assert result.status == "failed"
    assert result.error_code == "video_decode_failed"


@pytest.mark.asyncio
async def test_read_normalizes_large_image_for_model_delivery(tmp_path) -> None:
    image = Image.new("RGB", (3000, 1200), "navy")
    data = _encode_test_image(image, "JPEG", quality=95)
    image.close()
    (tmp_path / "large.jpg").write_bytes(data)
    tools = FileTools(workspace_root=tmp_path)

    result = await invoke_tool(tools.read, {"file_path": "large.jpg"})

    assert result.status == "succeeded"
    assert result.output["original_dimensions"] == (3000, 1200)
    assert result.output["delivered_dimensions"] == (2048, 819)
    assert result.output["transformed"] is True
    assert result.output["transformations"] == ("resize", "reencode")
    assert result.output["size_bytes"] <= 3_500_000
    delivered = base64.b64decode(result.content[1].source.base64_data or "")
    with Image.open(BytesIO(delivered)) as normalized:
        assert normalized.size == (2048, 819)


@pytest.mark.asyncio
async def test_read_reencodes_image_until_output_fits_byte_limit(tmp_path) -> None:
    random_bytes = random.Random(0).randbytes(512 * 512 * 3)
    image = Image.frombytes("RGB", (512, 512), random_bytes)
    data = _encode_test_image(image, "PNG")
    image.close()
    (tmp_path / "noise.png").write_bytes(data)
    tools = FileTools(
        workspace_root=tmp_path,
        max_image_output_bytes=20_000,
    )

    result = await invoke_tool(tools.read, {"file_path": "noise.png"})

    assert result.status == "succeeded"
    assert result.output["size_bytes"] <= 20_000
    assert result.output["transformed"] is True
    assert "resize" in result.output["transformations"]
    assert "reencode" in result.output["transformations"]


@pytest.mark.asyncio
async def test_read_fails_when_image_cannot_fit_output_limit(tmp_path) -> None:
    image = Image.new("RGB", (8, 8), "black")
    data = _encode_test_image(image, "PNG")
    image.close()
    (tmp_path / "tiny.png").write_bytes(data)
    tools = FileTools(workspace_root=tmp_path, max_image_output_bytes=1)

    result = await invoke_tool(tools.read, {"file_path": "tiny.png"})

    assert result.status == "failed"
    assert result.error_code == "image_output_too_large"


@pytest.mark.asyncio
async def test_read_applies_exif_orientation(tmp_path) -> None:
    image = Image.new("RGB", (10, 20), "red")
    exif = Image.Exif()
    exif[274] = 6
    data = _encode_test_image(image, "JPEG", exif=exif)
    image.close()
    (tmp_path / "rotated.jpg").write_bytes(data)
    tools = FileTools(workspace_root=tmp_path)

    result = await invoke_tool(tools.read, {"file_path": "rotated.jpg"})

    assert result.status == "succeeded"
    assert result.output["original_dimensions"] == (10, 20)
    assert result.output["delivered_dimensions"] == (20, 10)
    assert result.output["transformations"] == ("exif_orientation", "reencode")
    delivered = base64.b64decode(result.content[1].source.base64_data or "")
    with Image.open(BytesIO(delivered)) as normalized:
        assert normalized.getexif().get(274) is None


@pytest.mark.asyncio
async def test_read_preserves_transparency_when_resizing_png(tmp_path) -> None:
    image = Image.new("RGBA", (600, 300), (0, 128, 255, 64))
    data = _encode_test_image(image, "PNG")
    image.close()
    (tmp_path / "transparent.png").write_bytes(data)
    tools = FileTools(workspace_root=tmp_path, max_image_edge=256)

    result = await invoke_tool(tools.read, {"file_path": "transparent.png"})

    assert result.status == "succeeded"
    assert result.output["delivered_dimensions"] == (256, 128)
    delivered = base64.b64decode(result.content[1].source.base64_data or "")
    with Image.open(BytesIO(delivered)) as normalized:
        assert normalized.mode == "RGBA"
        assert normalized.getpixel((0, 0))[3] == 64


@pytest.mark.asyncio
async def test_read_rejects_image_pixel_bomb_before_decode(tmp_path) -> None:
    (tmp_path / "bomb.png").write_bytes(_oversized_png_header(10_000, 5_000))
    tools = FileTools(workspace_root=tmp_path)

    result = await invoke_tool(tools.read, {"file_path": "bomb.png"})

    assert result.status == "failed"
    assert result.error_code == "image_too_many_pixels"


@pytest.mark.asyncio
async def test_read_rejects_animated_gif(tmp_path) -> None:
    first = Image.new("RGB", (16, 16), "red")
    second = Image.new("RGB", (16, 16), "blue")
    data = _encode_test_image(
        first,
        "GIF",
        save_all=True,
        append_images=[second],
        duration=100,
        loop=0,
    )
    first.close()
    second.close()
    (tmp_path / "animated.gif").write_bytes(data)
    tools = FileTools(workspace_root=tmp_path)

    result = await invoke_tool(tools.read, {"file_path": "animated.gif"})

    assert result.status == "failed"
    assert result.error_code == "animated_image_unsupported"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "data", "error_code"),
    [
        ("empty.png", b"", "empty_media"),
        ("wrong.png", b"not a png", "media_mime_mismatch"),
        ("truncated.png", b"\x89PNG\r\n\x1a\ntruncated", "image_decode_failed"),
        ("wrong.mp4", b"not an mp4", "media_mime_mismatch"),
    ],
)
async def test_read_fails_clearly_for_invalid_media(
    tmp_path, name, data, error_code
) -> None:
    (tmp_path / name).write_bytes(data)
    tools = FileTools(workspace_root=tmp_path)

    result = await invoke_tool(tools.read, {"file_path": name, "offset": 0, "page": 1})

    assert result.status == "failed"
    assert result.error_code == error_code
    assert result.side_effect_committed is False


@pytest.mark.asyncio
async def test_media_file_tool_enforces_configured_byte_limit(tmp_path) -> None:
    (tmp_path / "shape.png").write_bytes(b"\x89PNG\r\n\x1a\nfixture")
    tools = FileTools(workspace_root=tmp_path, max_media_bytes=8)

    result = await invoke_tool(tools.read, {"file_path": "shape.png"})

    assert result.status == "failed"
    assert result.error_code == "media_too_large"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "data"),
    [
        ("outside-media.png", b"\x89PNG\r\n\x1a\nfixture"),
        ("outside-media.mp4", b"\x00\x00\x00\x18ftypmp42fixture"),
    ],
)
async def test_read_rejects_media_paths_outside_workspace(tmp_path, name, data) -> None:
    outside = tmp_path.parent / name
    outside.write_bytes(data)
    tools = FileTools(workspace_root=tmp_path)

    result = await invoke_tool(
        tools.read, {"file_path": str(outside)}
    )

    assert result.status == "failed"
    assert result.error_code == "path_outside_workspace"


@pytest.mark.asyncio
async def test_write_read_edit_grep_flow(tmp_path):
    tools = FileTools(workspace_root=tmp_path)
    target = tmp_path / "docs" / "example.txt"

    assert (
        await succeeded(
            tools.write, file_path="docs/example.txt", content="alpha\nbeta\nalpha\n"
        )
        == "写入完成"
    )
    assert target.read_text(encoding="utf-8") == "alpha\nbeta\nalpha\n"

    assert (
        await succeeded(tools.read, file_path="docs/example.txt", offset=2, limit=1)
        == "2|beta\n"
    )

    await succeeded(
        tools.edit,
        file_path="docs/example.txt",
        old_string="alpha",
        new_string="gamma",
    )
    await succeeded(
        tools.edit,
        file_path="docs/example.txt",
        old_string="alpha",
        new_string="delta",
        replace_all=True,
    )
    assert target.read_text(encoding="utf-8") == "gamma\nbeta\ndelta\n"

    grep_output = await succeeded(
        tools.grep,
        pattern="DELTA",
        path="docs",
        ignoreCase=True,
    )
    assert grep_output == "example.txt:3: delta"


@pytest.mark.asyncio
async def test_file_tools_resolve_relative_paths_from_workspace_root(tmp_path):
    tools = FileTools(workspace_root=tmp_path)
    target = tmp_path / "docs" / "relative.txt"

    await succeeded(tools.write, file_path="docs/relative.txt", content="alpha\nbeta\n")
    assert (
        await succeeded(tools.read, file_path="docs/relative.txt", offset=2, limit=1)
        == "2|beta\n"
    )
    await succeeded(
        tools.edit,
        file_path="docs/relative.txt",
        old_string="beta",
        new_string="gamma",
    )
    assert target.read_text(encoding="utf-8") == "alpha\ngamma\n"


@pytest.mark.asyncio
async def test_file_tools_restrict_paths_to_workspace_by_default(tmp_path):
    outside = tmp_path.parent / "outside-pygent-path.txt"
    outside.write_text("secret\n", encoding="utf-8")
    tools = FileTools(workspace_root=tmp_path)

    result = await invoke_tool(tools.read, {"file_path": str(outside)})

    assert result.status == "failed"
    assert result.error_code == "path_outside_workspace"
    assert str(outside.resolve()) in (result.error or "")
    assert result.side_effect_committed is False


@pytest.mark.asyncio
async def test_glob_rejects_parent_traversal_outside_workspace(tmp_path):
    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    (outside / "secret.txt").write_text("secret\n", encoding="utf-8")
    tools = FileTools(workspace_root=workspace)

    result = await invoke_tool(tools.glob, {"pattern": "../outside/*.txt"})

    assert result.status == "failed"
    assert result.error_code == "path_outside_workspace"
    assert result.side_effect_committed is False


@pytest.mark.asyncio
async def test_cancelled_file_write_finishes_before_cancellation_returns(tmp_path):
    tools = FileTools(workspace_root=tmp_path)
    target = tmp_path / "late.txt"
    started = threading.Event()

    def slow_write(_file_path: str, content: str) -> str:
        started.set()
        time.sleep(0.2)
        target.write_text(content, encoding="utf-8")
        return "done"

    tools._write = slow_write  # type: ignore[method-assign]
    invocation = asyncio.create_task(
        invoke_tool(tools.write, {"file_path": "ignored.txt", "content": "late"})
    )
    assert await asyncio.to_thread(started.wait, 1)

    invocation.cancel()
    with pytest.raises(asyncio.CancelledError):
        await invocation

    assert target.read_text(encoding="utf-8") == "late"


@pytest.mark.asyncio
async def test_concurrent_edits_to_one_file_do_not_lose_updates(tmp_path, monkeypatch):
    target = tmp_path / "shared.txt"
    target.write_text("alpha beta\n", encoding="utf-8")
    tools = FileTools(workspace_root=tmp_path)
    original_atomic_write = file_module._atomic_write_text

    def slow_atomic_write(path: Path, content: str) -> None:
        time.sleep(0.05)
        original_atomic_write(path, content)

    monkeypatch.setattr(file_module, "_atomic_write_text", slow_atomic_write)

    first, second = await asyncio.gather(
        invoke_tool(
            tools.edit,
            {
                "file_path": "shared.txt",
                "old_string": "alpha",
                "new_string": "one",
            },
            call_id="edit-alpha",
        ),
        invoke_tool(
            tools.edit,
            {
                "file_path": "shared.txt",
                "old_string": "beta",
                "new_string": "two",
            },
            call_id="edit-beta",
        ),
    )

    assert first.status == second.status == "succeeded"
    assert target.read_text(encoding="utf-8") == "one two\n"


@pytest.mark.asyncio
async def test_file_tools_can_disable_workspace_restriction(tmp_path):
    outside = tmp_path.parent / "outside-pygent-unrestricted.txt"
    outside.write_text("alpha\n", encoding="utf-8")
    tools = FileTools(workspace_root=tmp_path, restrict_to_workspace=False)

    assert await succeeded(tools.read, file_path=str(outside)) == "1|alpha\n"


@pytest.mark.asyncio
async def test_file_tools_accept_git_bash_msys_paths_on_windows(tmp_path):
    if os.name != "nt":
        pytest.skip("MSYS drive path compatibility is Windows-specific")

    tools = FileTools(workspace_root=tmp_path)
    target = tmp_path / "docs" / "example.txt"
    msys_target = _to_msys_path(target)
    msys_root = _to_msys_path(tmp_path)

    await succeeded(tools.write, file_path=msys_target, content="alpha\nbeta\n")
    assert (
        await succeeded(tools.read, file_path=msys_target, offset=1, limit=1)
        == "1|alpha\n"
    )
    assert (
        await succeeded(tools.glob, pattern="**/*.txt", path=msys_root)
    ).splitlines() == ["docs/example.txt"]
    grep_output = await succeeded(tools.grep, pattern="beta", path=msys_root)
    assert grep_output == "docs/example.txt:2: beta"
    await succeeded(
        tools.edit,
        file_path=msys_target,
        old_string="beta",
        new_string="gamma",
    )
    assert target.read_text(encoding="utf-8") == "alpha\ngamma\n"


@pytest.mark.asyncio
async def test_file_tool_path_errors_are_structured_tool_results(tmp_path):
    tools = FileTools(workspace_root=tmp_path)
    missing = tmp_path / "missing.txt"

    result = await invoke_tool(tools.read, {"file_path": str(missing)})

    assert result.status == "failed"
    assert result.error_kind == "filesystem_error"
    assert result.error_code == "file_not_found"
    assert "missing.txt" in (result.error or "")
    assert result.output is None


@pytest.mark.asyncio
async def test_glob_grep_and_edit_path_errors_include_standard_codes(tmp_path):
    tools = FileTools(workspace_root=tmp_path)
    missing_dir = tmp_path / "missing-dir"
    missing_file = tmp_path / "missing.txt"

    glob_result = await invoke_tool(
        tools.glob, {"pattern": "*.md", "path": str(missing_dir)}
    )
    grep_result = await invoke_tool(
        tools.grep, {"pattern": "x", "path": str(missing_dir)}
    )
    edit_result = await invoke_tool(
        tools.edit,
        {
            "file_path": str(missing_file),
            "old_string": "x",
            "new_string": "y",
        },
    )

    assert glob_result.error_code == "file_not_found"
    assert grep_result.error_code == "file_not_found"
    assert edit_result.error_code == "file_not_found"
    assert edit_result.side_effect_committed is False
    assert not missing_file.exists()


@pytest.mark.asyncio
async def test_write_uses_workspace_path_schema_and_resolves_relative_paths(tmp_path):
    tools = FileTools(workspace_root=tmp_path)
    target = tmp_path / "strict" / "out.txt"

    await succeeded(tools.write, file_path="strict/out.txt", content="hello\n")
    assert target.read_text(encoding="utf-8") == "hello\n"

    toolkit = ToolKit(tools.write)
    definition = toolkit.definitions[0]
    parameters = definition.parameters.to_dict()
    assert parameters["additionalProperties"] is False
    assert parameters["required"] == ["file_path", "content"]
    assert set(parameters["properties"]) == {"file_path", "content"}
    assert "workspace_root" in parameters["properties"]["file_path"]["description"]
    assert toolkit.specs[0].version == "2.1.0"
    assert "\n\nUsage:\n" in definition.description
    assert "MUST use multiple smaller atomic edit calls" in definition.description
    assert "Do not use omission placeholders" in parameters["properties"]["content"][
        "description"
    ]


@pytest.mark.asyncio
async def test_read_uses_requested_schema_and_reads_text_ranges(tmp_path):
    tools = FileTools(workspace_root=tmp_path)
    target = tmp_path / "strict" / "input.txt"
    target.parent.mkdir()
    target.write_text("alpha\nbeta\ngamma\n", encoding="utf-8")

    assert (
        await succeeded(tools.read, file_path=str(target), offset=2, limit=1)
        == "2|beta\n"
    )
    assert (
        await succeeded(tools.read, file_path="strict/input.txt", offset=1, limit=1)
        == "1|alpha\n"
    )

    parameters = _parameters(tools.read)
    assert parameters["additionalProperties"] is False
    assert parameters["required"] == ["file_path"]
    assert set(parameters["properties"]) == {"file_path", "limit", "offset", "page", "pages"}

    invalid = await invoke_tool(tools.read, {"file_path": str(target), "limit": 0})
    assert invalid.status == "failed"
    assert invalid.error_code == "invalid_read_options"


@pytest.mark.asyncio
async def test_edit_uses_workspace_path_schema_and_exact_replacement(tmp_path):
    tools = FileTools(workspace_root=tmp_path)
    target = tmp_path / "strict" / "edit.txt"
    target.parent.mkdir()
    target.write_text("alpha\nbeta\nalpha\n", encoding="utf-8")

    await succeeded(
        tools.edit, file_path=str(target), old_string="alpha", new_string="gamma"
    )
    await succeeded(
        tools.edit,
        file_path=str(target),
        old_string="alpha",
        new_string="delta",
        replace_all=True,
    )
    await succeeded(
        tools.edit,
        file_path="strict/edit.txt",
        old_string="delta",
        new_string="epsilon",
    )
    assert target.read_text(encoding="utf-8") == "gamma\nbeta\nepsilon\n"

    same = await invoke_tool(
        tools.edit,
        {"file_path": str(target), "old_string": "same", "new_string": "same"},
    )
    assert same.error_code == "identical_replacement"

    toolkit = ToolKit(tools.edit)
    definition = toolkit.definitions[0]
    parameters = definition.parameters.to_dict()
    assert parameters["additionalProperties"] is False
    assert parameters["required"] == ["file_path", "old_string", "new_string"]
    assert set(parameters["properties"]) == {
        "file_path",
        "old_string",
        "new_string",
        "replace_all",
    }
    assert parameters["properties"]["replace_all"]["default"] is False
    assert toolkit.specs[0].version == "2.3.0"
    assert "\n\nUsage:\n" in definition.description
    assert "MUST split" in definition.description
    assert "smaller atomic edit calls" in definition.description
    assert "do not include long runs" in parameters["properties"]["old_string"][
        "description"
    ]


@pytest.mark.asyncio
async def test_edit_matches_anchors_across_line_ending_styles(tmp_path):
    tools = FileTools(workspace_root=tmp_path)
    target = tmp_path / "crlf.txt"
    target.write_bytes(b"alpha\r\nbeta\r\nalpha\r\n")

    # LF anchors match a CRLF file and the file keeps its CRLF style.
    await succeeded(
        tools.edit,
        file_path=str(target),
        old_string="alpha\nbeta",
        new_string="gamma\ndelta",
    )
    assert target.read_bytes() == b"gamma\r\ndelta\r\nalpha\r\n"

    repeated = tmp_path / "repeated.txt"
    repeated.write_bytes(b"a\r\nb\r\na\r\nb\r\n")
    await succeeded(
        tools.edit,
        file_path=str(repeated),
        old_string="a\nb",
        new_string="x\ny",
        replace_all=True,
    )
    assert repeated.read_bytes() == b"x\r\ny\r\nx\r\ny\r\n"

    # A match opening on a folded CRLF consumes that CR instead of orphaning it.
    boundary = tmp_path / "boundary.txt"
    boundary.write_bytes(b"head\r\ntail\r\nmore\r\n")
    await succeeded(
        tools.edit,
        file_path=str(boundary),
        old_string="\ntail\nmore",
        new_string="\nHEAD\nMORE",
    )
    assert boundary.read_bytes() == b"head\r\nHEAD\r\nMORE\r\n"

    # CRLF anchors also match LF files; the changed endings land verbatim.
    source = tmp_path / "lf.txt"
    source.write_bytes(b"one\ntwo\n")
    await succeeded(
        tools.edit,
        file_path=str(source),
        old_string="one\r\ntwo",
        new_string="three\nfour",
    )
    assert source.read_bytes() == b"three\nfour\n"

    # Byte-exact anchors with a consistent ending sequence adopt the region style.
    exact = tmp_path / "exact.txt"
    exact.write_bytes(b"keep\r\nme\r\n")
    await succeeded(
        tools.edit,
        file_path=str(exact),
        old_string="keep\r\nme",
        new_string="kept\r\nyou",
    )
    assert exact.read_bytes() == b"kept\r\nyou\r\n"

    missing = await invoke_tool(
        tools.edit,
        {
            "file_path": str(target),
            "old_string": "absent\nanchor",
            "new_string": "x",
        },
    )
    assert missing.error_code == "match_not_found"


@pytest.mark.asyncio
async def test_edit_replacement_line_endings_are_unified_and_reported(tmp_path):
    tools = FileTools(workspace_root=tmp_path)

    # Exact single-line anchors follow the same EOL adoption as tolerant ones.
    target = tmp_path / "crlf.txt"
    target.write_bytes(b"A\r\nB\r\nC")
    report = await succeeded(
        tools.edit, file_path=str(target), old_string="B", new_string="X\nY"
    )
    assert target.read_bytes() == b"A\r\nX\r\nY\r\nC"
    assert report == "替换完成(1 处,新文本行尾已适配为 CRLF)"

    # An anchor carrying CRLF with a changed ending sequence lands verbatim.
    explicit = tmp_path / "explicit.txt"
    explicit.write_bytes(b"keep\r\nme\r\n")
    report = await succeeded(
        tools.edit,
        file_path=str(explicit),
        old_string="keep\r\nme",
        new_string="keep\nme",
    )
    assert explicit.read_bytes() == b"keep\nme\r\n"
    assert report == "替换完成(1 处,行尾按 new_string 原样写入)"

    # A byte-exact anchor with CRLF and an all-LF replacement is also explicit.
    rewritten = tmp_path / "rewritten.txt"
    rewritten.write_bytes(b"A\nB\r\nC\r\nD")
    await succeeded(
        tools.edit,
        file_path=str(rewritten),
        old_string="A\nB\r\nC",
        new_string="X\nY\nZ",
    )
    assert rewritten.read_bytes() == b"X\nY\nZ\r\nD"

    # CRLF introduced by new_string is deliberate and lands verbatim.
    inserted = tmp_path / "insert.txt"
    inserted.write_bytes(b"A\nB\n")
    await succeeded(
        tools.edit,
        file_path=str(inserted),
        old_string="B",
        new_string="X\r\nY",
    )
    assert inserted.read_bytes() == b"A\nX\r\nY\n"

    # Mixed regions follow the majority style with a document-level fallback.
    mixed = tmp_path / "mixed.txt"
    mixed.write_bytes(b"A\r\nB\nC\nD\r\nE")
    await succeeded(
        tools.edit,
        file_path=str(mixed),
        old_string="B\nC\nD\n",
        new_string="X\nY\nZ\n",
    )
    assert mixed.read_bytes() == b"A\r\nX\nY\nZ\nE"

    # Region style ties fall back to the document's dominant style.
    tie = tmp_path / "tie.txt"
    tie.write_bytes(b"A\r\nq\r\nr\nB")
    await succeeded(
        tools.edit,
        file_path=str(tie),
        old_string="q\nr\n",
        new_string="s\nt\n",
    )
    assert tie.read_bytes() == b"A\r\ns\r\nt\r\nB"

    # replace_all reports every style applied across differently-styled regions.
    repeated = tmp_path / "repeated.txt"
    repeated.write_bytes(b"p\r\nq\np\nq\n")
    report = await succeeded(
        tools.edit,
        file_path=str(repeated),
        old_string="p\nq",
        new_string="x\ny",
        replace_all=True,
    )
    assert repeated.read_bytes() == b"x\r\ny\nx\ny\n"
    assert report == "替换完成(2 处,新文本行尾已按命中区域适配为 CRLF/LF)"


@pytest.mark.asyncio
async def test_glob_finds_relative_files_and_exposes_pi_schema(tmp_path):
    tools = FileTools(workspace_root=tmp_path)
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    old_match = tmp_path / "src" / "old.py"
    new_match = tmp_path / "tests" / "new.py"
    non_match = tmp_path / "src" / "note.md"
    old_match.write_text("old", encoding="utf-8")
    new_match.write_text("new", encoding="utf-8")
    non_match.write_text("note", encoding="utf-8")
    os.utime(old_match, (100, 100))
    os.utime(new_match, (200, 200))

    assert set((await succeeded(tools.glob, pattern="**/*.py")).splitlines()) == {
        "src/old.py",
        "tests/new.py",
    }
    assert (await succeeded(tools.glob, pattern="*.py", path="src")).splitlines() == [
        "old.py"
    ]
    not_directory = await invoke_tool(
        tools.glob, {"pattern": "*.py", "path": "src/old.py"}
    )
    assert not_directory.error_code == "not_a_directory"

    parameters = _parameters(tools.glob)
    assert parameters["required"] == ["pattern"]
    assert parameters["additionalProperties"] is False
    assert set(parameters["properties"]) == {"pattern", "path", "limit", "include_ignored", "timeout", "is_background"}
    assert parameters["properties"]["include_ignored"]["default"] is False
    assert parameters["properties"]["path"]["type"] == "string"
    assert parameters["properties"]["limit"]["default"] == 1000


def test_grep_tool_exposes_pi_input_schema(tmp_path):
    tools = FileTools(workspace_root=tmp_path)
    parameters = _parameters(tools.grep)
    properties = parameters["properties"]

    assert parameters["additionalProperties"] is False
    assert set(properties) == {
        "pattern",
        "path",
        "glob",
        "ignoreCase",
        "literal",
        "context",
        "limit",
        "include_ignored",
        "timeout",
        "is_background",
    }
    assert parameters["required"] == ["pattern"]
    assert properties["path"]["type"] == "string"
    assert properties["glob"]["type"] == "string"
    assert properties["ignoreCase"]["default"] is False
    assert properties["literal"]["default"] is False
    assert properties["context"]["default"] == 0
    assert properties["limit"]["default"] == 100
    assert properties["include_ignored"]["default"] is False


@pytest.mark.asyncio
async def test_grep_pi_arguments_work_through_tool_call_layer(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.py").write_text("before\nAlpha\nAfter\n", encoding="utf-8")
    (docs / "b.rs").write_text("Alpha rust\n", encoding="utf-8")
    (docs / "c.txt").write_text("Alpha text\n", encoding="utf-8")
    tools = FileTools(workspace_root=tmp_path)

    output = await succeeded(
        tools.grep,
        pattern="alpha",
        path="docs",
        ignoreCase=True,
        context=1,
        glob="*.py",
    )
    assert "a.py-1- before" in output
    assert "a.py:2: Alpha" in output
    assert "a.py-3- After" in output
    assert "b.rs" not in output

    default_output = await succeeded(tools.grep, pattern="Alpha", path="docs")
    assert "a.py:2: Alpha" in default_output
    assert "b.rs:1: Alpha rust" in default_output

    brace_glob = await succeeded(
        tools.grep, pattern="Alpha", path="docs", glob="*.{py,rs}"
    )
    assert "a.py" in brace_glob
    assert "b.rs" in brace_glob
    assert "c.txt" not in brace_glob


@pytest.mark.asyncio
async def test_grep_literal_limit_and_no_match_messages(tmp_path):
    (tmp_path / "notes.txt").write_text("a.b\naxb\na.b\n", encoding="utf-8")
    tools = FileTools(workspace_root=tmp_path)

    output = await succeeded(
        tools.grep,
        pattern="a.b",
        path="notes.txt",
        literal=True,
        limit=1,
    )
    assert output.startswith("notes.txt:1: a.b")
    assert "1 matches limit reached" in output
    assert await succeeded(tools.grep, pattern="missing") == "No matches found"


@pytest.mark.asyncio
async def test_glob_and_grep_respect_gitignore_but_include_unignored_hidden_files(
    tmp_path,
):
    (tmp_path / ".gitignore").write_text(".venv/\n", encoding="utf-8")
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "ignored.py").write_text("needle\n", encoding="utf-8")
    (tmp_path / ".hidden").mkdir()
    (tmp_path / ".hidden" / "visible.py").write_text("needle\n", encoding="utf-8")
    tools = FileTools(workspace_root=tmp_path)

    glob_output = await succeeded(tools.glob, pattern="**/*.py")
    grep_output = await succeeded(tools.grep, pattern="needle", glob="*.py")

    assert ".hidden/visible.py" in glob_output
    assert ".venv/ignored.py" not in glob_output
    assert ".hidden/visible.py:1: needle" in grep_output
    assert ".venv/ignored.py" not in grep_output


def _collapsed_workspace(root: Path) -> None:
    (root / ".gitignore").write_text("build/\n", encoding="utf-8")
    (root / "src").mkdir()
    (root / "src" / "app.py").write_text("needle\n", encoding="utf-8")
    (root / "src" / "other.txt").write_text("no\n", encoding="utf-8")
    (root / ".venv" / "lib").mkdir(parents=True)
    (root / ".venv" / "lib" / "dep.py").write_text("needle\nneedle\n", encoding="utf-8")
    (root / ".venv" / "lib" / "more.py").write_text("needle\n", encoding="utf-8")
    (root / "build").mkdir()
    (root / "build" / "out.py").write_text("needle\n", encoding="utf-8")
    (root / ".git").mkdir()
    (root / ".git" / "config.py").write_text("needle\n", encoding="utf-8")
    (root / ".github").mkdir()
    (root / ".github" / "ci.py").write_text("needle\n", encoding="utf-8")


COLLAPSED_HINT = (
    "Pass path=<dir> to search inside one, or include_ignored=true to search them all"
)


@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.asyncio
async def test_grep_collapses_skipped_directories_largest_first(
    tmp_path, monkeypatch, fallback
):
    _collapsed_workspace(tmp_path)
    if fallback:
        monkeypatch.setattr(file_module, "_search_executable", lambda *_names: None)
    tools = FileTools(workspace_root=tmp_path)

    output = await succeeded(tools.grep, pattern="needle")

    body, notice = output.split("\n\n", 1)
    assert set(body.splitlines()) == {".github/ci.py:1: needle", "src/app.py:1: needle"}
    assert notice == (
        "[Collapsed ignored directories: .venv/ 3 matches in 2 files; "
        f"build/ 1 match in 1 file. {COLLAPSED_HINT}]"
    )


@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.asyncio
async def test_glob_collapses_skipped_directories(tmp_path, monkeypatch, fallback):
    _collapsed_workspace(tmp_path)
    if fallback:
        monkeypatch.setattr(file_module, "_search_executable", lambda *_names: None)
    tools = FileTools(workspace_root=tmp_path)

    output = await succeeded(tools.glob, pattern="**/*.py")

    body, notice = output.split("\n\n", 1)
    assert set(body.splitlines()) == {".github/ci.py", "src/app.py"}
    assert notice == (
        f"[Collapsed ignored directories: .venv/ 2 files; build/ 1 file. {COLLAPSED_HINT}]"
    )


@pytest.mark.asyncio
async def test_collapsed_notice_appears_even_without_visible_matches(tmp_path):
    _collapsed_workspace(tmp_path)
    tools = FileTools(workspace_root=tmp_path)

    grep_output = await succeeded(tools.grep, pattern="needle", glob="dep.py")
    glob_output = await succeeded(tools.glob, pattern="**/dep.py")

    assert grep_output.startswith("No matches found\n\n[Collapsed ignored directories: .venv/ 2 matches in 1 file.")
    assert glob_output.startswith("No files found matching pattern\n\n[Collapsed ignored directories: .venv/ 1 file.")


@pytest.mark.asyncio
async def test_search_output_is_unchanged_when_skipped_directories_have_no_hits(tmp_path):
    _collapsed_workspace(tmp_path)
    tools = FileTools(workspace_root=tmp_path)

    assert await succeeded(tools.grep, pattern="^no") == "src/other.txt:1: no"
    assert await succeeded(tools.glob, pattern="**/*.txt") == "src/other.txt"


@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.asyncio
async def test_include_ignored_searches_everything_but_vcs_internals(
    tmp_path, monkeypatch, fallback
):
    _collapsed_workspace(tmp_path)
    if fallback:
        monkeypatch.setattr(file_module, "_search_executable", lambda *_names: None)
    tools = FileTools(workspace_root=tmp_path)

    grep_output = await succeeded(tools.grep, pattern="needle", include_ignored=True)
    glob_output = await succeeded(tools.glob, pattern="**/*.py", include_ignored=True)

    assert set(grep_output.splitlines()) == {
        ".github/ci.py:1: needle",
        ".venv/lib/dep.py:1: needle",
        ".venv/lib/dep.py:2: needle",
        ".venv/lib/more.py:1: needle",
        "build/out.py:1: needle",
        "src/app.py:1: needle",
    }
    assert set(glob_output.splitlines()) == {
        ".github/ci.py",
        ".venv/lib/dep.py",
        ".venv/lib/more.py",
        "build/out.py",
        "src/app.py",
    }


@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.asyncio
async def test_path_inside_skipped_directory_lifts_ignore_rules(
    tmp_path, monkeypatch, fallback
):
    _collapsed_workspace(tmp_path)
    if fallback:
        monkeypatch.setattr(file_module, "_search_executable", lambda *_names: None)
    tools = FileTools(workspace_root=tmp_path)

    assert set(
        (await succeeded(tools.grep, pattern="needle", path=".venv/lib")).splitlines()
    ) == {"dep.py:1: needle", "dep.py:2: needle", "more.py:1: needle"}
    assert await succeeded(tools.glob, pattern="*.py", path="build") == "out.py"
    assert (
        await succeeded(tools.grep, pattern="needle", path=".venv/lib/more.py")
        == "more.py:1: needle"
    )


@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.asyncio
async def test_collapsed_counts_stop_at_the_configured_cap(tmp_path, monkeypatch, fallback):
    _collapsed_workspace(tmp_path)
    if fallback:
        monkeypatch.setattr(file_module, "_search_executable", lambda *_names: None)
    tools = FileTools(workspace_root=tmp_path, max_collapsed_matches=2)

    output = await succeeded(tools.grep, pattern="needle")

    # File order inside .venv/ is up to the backend, so the cap may be passed by one file.
    assert re.search(
        r"\[Collapsed ignored directories: \.venv/ \u2265[23] matches; build/ 1 match in 1 file\.",
        output,
    )


@pytest.mark.asyncio
async def test_collapsed_counts_report_partial_results_after_the_probe_deadline(tmp_path):
    _collapsed_workspace(tmp_path)
    tools = FileTools(workspace_root=tmp_path, collapsed_probe_seconds=1e-9)

    output = await succeeded(tools.grep, pattern="needle")

    assert output.endswith(
        "[Collapsed ignored directories: 2 directories not probed before the time limit. "
        f"{COLLAPSED_HINT}]"
    )


@pytest.mark.asyncio
async def test_collapsed_fallback_keeps_directories_finished_before_the_deadline_exact(
    tmp_path, monkeypatch
):
    _collapsed_workspace(tmp_path)
    monkeypatch.setattr(file_module, "_search_executable", lambda *_names: None)
    ticks = iter(range(100))
    # One second per clock read: the deadline passes while the second directory is scanned.
    monkeypatch.setattr(file_module, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    tools = FileTools(workspace_root=tmp_path, collapsed_probe_seconds=2.5)

    output = await succeeded(tools.grep, pattern="needle")

    assert output.endswith(
        "[Collapsed ignored directories: .venv/ 3 matches in 2 files; "
        f"1 directory not probed before the time limit. {COLLAPSED_HINT}]"
    )


@pytest.mark.asyncio
async def test_collapsed_notice_lists_at_most_five_directories(tmp_path):
    for index in range(7):
        directory = tmp_path / f"pkg{index}" / "__pycache__"
        directory.mkdir(parents=True)
        (directory / "cached.txt").write_text("needle\n" * (index + 1), encoding="utf-8")
    tools = FileTools(workspace_root=tmp_path)

    output = await succeeded(tools.grep, pattern="needle")

    assert output == (
        "No matches found\n\n[Collapsed ignored directories: "
        "pkg6/__pycache__/ 7 matches in 1 file; pkg5/__pycache__/ 6 matches in 1 file; "
        "pkg4/__pycache__/ 5 matches in 1 file; pkg3/__pycache__/ 4 matches in 1 file; "
        f"pkg2/__pycache__/ 3 matches in 1 file; and 2 more directories with matches. {COLLAPSED_HINT}]"
    )


@pytest.mark.asyncio
async def test_glob_supports_directory_prefixed_patterns_and_limits_results(tmp_path):
    target = tmp_path / "src" / "nested" / "example.spec.py"
    target.parent.mkdir(parents=True)
    target.write_text("pass\n", encoding="utf-8")
    (tmp_path / "src" / "direct.spec.py").write_text("pass\n", encoding="utf-8")
    (tmp_path / "other.py").write_text("pass\n", encoding="utf-8")
    tools = FileTools(workspace_root=tmp_path)

    assert set(
        (await succeeded(tools.glob, pattern="src/**/*.spec.py")).splitlines()
    ) == {"src/direct.spec.py", "src/nested/example.spec.py"}
    assert await succeeded(tools.glob, pattern="src/*.spec.py") == (
        "src/direct.spec.py"
    )
    assert "other.py" in await succeeded(tools.glob, pattern="**/*.py")
    limited = await succeeded(tools.glob, pattern="**/*.py", limit=1)
    assert "1 results limit reached" in limited


@pytest.mark.asyncio
async def test_anchored_gitignore_rules_only_match_at_their_own_level(tmp_path):
    (tmp_path / ".gitignore").write_text("/pygent/\nsrc/*.log\n**/deep/\n", encoding="utf-8")
    for directory in ("pygent", "src/pygent", "src/a/deep", "deep"):
        (tmp_path / directory).mkdir(parents=True)
        (tmp_path / directory / "file.py").write_text("needle\n", encoding="utf-8")
    (tmp_path / "src" / "root.log").write_text("needle\n", encoding="utf-8")
    (tmp_path / "src" / "a" / "nested.log").write_text("needle\n", encoding="utf-8")
    tools = FileTools(workspace_root=tmp_path)

    skipped = sorted(
        path.relative_to(tmp_path).as_posix()
        for path in file_module._skipped_directories(tmp_path, tmp_path)
    )
    walked = sorted(
        path.relative_to(tmp_path).as_posix()
        for path in file_module._walk_search_files(tmp_path, tmp_path, 100, False)
    )

    assert skipped == ["deep", "pygent", "src/a/deep"]
    assert walked == [".gitignore", "src/a/nested.log", "src/pygent/file.py"]
    assert "src/pygent/file.py:1: needle" in await succeeded(tools.grep, pattern="needle")


@pytest.mark.asyncio
async def test_nested_gitignore_rules_do_not_leak_into_siblings(tmp_path):
    for directory in (tmp_path / "a", tmp_path / "b"):
        directory.mkdir()
        (directory / "ignored.txt").write_text("needle\n", encoding="utf-8")
        (directory / "kept.txt").write_text("needle\n", encoding="utf-8")
    (tmp_path / "a" / ".gitignore").write_text("ignored.txt\n", encoding="utf-8")
    tools = FileTools(workspace_root=tmp_path)

    paths = set((await succeeded(tools.glob, pattern="**/*.txt")).splitlines())
    grep_output = await succeeded(tools.grep, pattern="needle", glob="*.txt")

    assert paths == {"a/kept.txt", "b/ignored.txt", "b/kept.txt"}
    assert "a/ignored.txt" not in grep_output
    assert "b/ignored.txt:1: needle" in grep_output


@pytest.mark.asyncio
async def test_glob_and_grep_fall_back_without_external_search_binaries(
    tmp_path, monkeypatch
):
    (tmp_path / ".gitignore").write_text("ignored/\n", encoding="utf-8")
    (tmp_path / "ignored").mkdir()
    (tmp_path / "ignored" / "hidden.py").write_text("needle\n", encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "visible.py").write_text("Needle\n", encoding="utf-8")
    monkeypatch.setattr(file_module, "_search_executable", lambda *_names: None)
    tools = FileTools(workspace_root=tmp_path)

    collapsed = "Collapsed ignored directories: ignored/ "
    glob_output = await succeeded(tools.glob, pattern="**/*.py")
    grep_output = await succeeded(
        tools.grep, pattern="needle", ignoreCase=True, glob="*.py"
    )

    assert glob_output.startswith("src/visible.py\n\n[" + collapsed + "1 file")
    assert grep_output.startswith(
        "src/visible.py:1: Needle\n\n[" + collapsed + "1 match in 1 file"
    )


@pytest.mark.asyncio
async def test_grep_invalid_regex_is_a_failed_tool_result(tmp_path):
    (tmp_path / "example.txt").write_text("text\n", encoding="utf-8")
    tools = FileTools(workspace_root=tmp_path)

    result = await invoke_tool(tools.grep, {"pattern": "["})

    assert result.status == "failed"
    assert result.error_code == "search_backend_failed"


@pytest.mark.asyncio
async def test_cancelled_grep_terminates_its_owned_process(tmp_path, monkeypatch):
    if file_module._search_executable("rg") is None:
        pytest.skip("ripgrep is required to exercise subprocess cancellation")
    (tmp_path / "example.txt").write_text("text\n", encoding="utf-8")
    started: list[asyncio.subprocess.Process] = []

    async def start_slow_process(*_args, **_kwargs):
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            "import time; time.sleep(30)",
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        started.append(process)
        return process

    monkeypatch.setattr(
        FileTools, "_start_search_process", staticmethod(start_slow_process)
    )
    tools = FileTools(workspace_root=tmp_path)
    invocation = asyncio.create_task(tools.grep("text"))
    for _ in range(100):
        if started:
            break
        await asyncio.sleep(0.01)
    assert started

    invocation.cancel()
    with pytest.raises(asyncio.CancelledError):
        await invocation

    assert started[0].returncode is not None


@pytest.mark.asyncio
async def test_search_process_cleanup_drains_full_stdout_pipe():
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        (
            "import os, time\n"
            "chunk = b'x' * 65536\n"
            "for _ in range(64):\n"
            "    os.write(1, chunk)\n"
            "time.sleep(30)\n"
        ),
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    assert process.stderr is not None
    stderr_task = asyncio.create_task(process.stderr.read())
    await asyncio.sleep(0.1)

    await asyncio.wait_for(
        file_module._terminate_search_process(process, stderr_task), timeout=2
    )

    assert process.returncode is not None
    assert stderr_task.done()


@pytest.mark.asyncio
async def test_grep_result_limit_drains_buffered_backend_output(tmp_path, monkeypatch):
    (tmp_path / "example.txt").write_text("text\n", encoding="utf-8")
    monkeypatch.setattr(file_module, "_search_executable", lambda *_names: "rg")
    event = json.dumps(
        {
            "type": "match",
            "data": {
                "path": {"text": "example.txt"},
                "line_number": 1,
                "lines": {"text": "text\n"},
            },
        }
    )
    started: list[asyncio.subprocess.Process] = []

    async def start_noisy_process(*_args, **_kwargs):
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            (
                "import sys\n"
                f"line = {event + chr(10)!r}\n"
                "while True:\n"
                "    sys.stdout.write(line)\n"
                "    sys.stdout.flush()\n"
            ),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        started.append(process)
        await asyncio.sleep(0.1)
        return process

    monkeypatch.setattr(
        FileTools, "_start_search_process", staticmethod(start_noisy_process)
    )
    tools = FileTools(workspace_root=tmp_path)

    output = await asyncio.wait_for(tools.grep("text", limit=1), timeout=2)

    assert output.startswith("example.txt:1: text")
    assert "1 matches limit reached" in output
    assert started[0].returncode is not None


class _OversizedLineBackend:
    """Fake search backend serving match lines, then hitting the stream limit.

    ``readline`` raises the same ``ValueError`` a real stream raises when one
    output line grows past the subprocess stream limit.
    """

    def __init__(self, match_lines: list[bytes]) -> None:
        self._pending = list(match_lines)
        self.returncode: int | None = None
        self.stdout = self
        self.stderr = self
        self.killed = False

    async def readline(self) -> bytes:
        if not self._pending:
            raise ValueError("Separator is not found, and chunk exceed the limit")
        return self._pending.pop(0)

    async def read(self) -> bytes:
        return b""

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    async def wait(self) -> int:
        return 0


def _match_event(path, line_number: int, text: str) -> bytes:
    return (
        json.dumps(
            {
                "type": "match",
                "data": {
                    "path": {"text": str(path)},
                    "line_number": line_number,
                    "lines": {"text": text},
                },
            }
        )
        + "\n"
    ).encode()


class _ScriptedSearchBackend:
    """Fake search backend serving scripted stdout lines, then an exit code.

    Unlike ``_OversizedLineBackend`` it ends the stream normally (EOF) and
    reports a scripted exit code and stderr, which is how the partial-success
    and multi-pass error paths are exercised deterministically.
    """

    def __init__(self, match_lines: list[bytes], code: int, stderr: bytes = b"") -> None:
        self._pending = list(match_lines)
        self._code = code
        self._stderr = stderr
        self.returncode: int | None = None
        self.stdout = self
        self.stderr = self
        self.killed = False

    async def readline(self) -> bytes:
        if not self._pending:
            return b""
        return self._pending.pop(0)

    async def read(self) -> bytes:
        return self._stderr

    def kill(self) -> None:
        self.killed = True
        self.returncode = self._code

    async def wait(self) -> int:
        return self._code


def _start_scripted_backends(monkeypatch, backends: list[_ScriptedSearchBackend]) -> None:
    async def start_scripted(*_args, **_kwargs):
        return backends.pop(0)

    monkeypatch.setattr(
        FileTools, "_start_search_process", staticmethod(start_scripted)
    )


@pytest.mark.asyncio
async def test_grep_partial_matches_with_backend_error_keeps_results_and_notice(
    tmp_path, monkeypatch
):
    (tmp_path / "readable.txt").write_text("needle\n", encoding="utf-8")
    monkeypatch.setattr(file_module, "_search_executable", lambda *_names: "rg")
    _start_scripted_backends(
        monkeypatch,
        [
            _ScriptedSearchBackend(
                [_match_event(tmp_path / "readable.txt", 1, "needle\n")],
                code=2,
                stderr=b"rg: secret.txt: Permission denied (os error 13)\n",
            )
        ],
    )
    tools = FileTools(workspace_root=tmp_path)

    output = await succeeded(
        tools.grep, pattern="needle", path=str(tmp_path)
    )

    # The readable file's match is kept and the degraded scan is surfaced.
    assert "readable.txt:1: needle" in output
    assert (
        "search incomplete: ripgrep exited with code 2; "
        "rg: secret.txt: Permission denied (os error 13)" in output
    )


@pytest.mark.asyncio
async def test_grep_second_pass_error_keeps_first_pass_results_and_reports(
    tmp_path, monkeypatch
):
    # A failing encoding pass must not mask or discard another pass's matches:
    # the passes scan the same tree independently. The notice preserves the
    # failed pass's exit code and its own diagnostic.
    (tmp_path / "readable.txt").write_text("needle\n", encoding="utf-8")
    monkeypatch.setattr(file_module, "_search_executable", lambda *_names: "rg")
    _start_scripted_backends(
        monkeypatch,
        [
            _ScriptedSearchBackend(
                [_match_event(tmp_path / "readable.txt", 1, "needle\n")], code=0
            ),
            _ScriptedSearchBackend(
                [],
                code=2,
                stderr=b"error: unexpected argument '--encoding' found\n",
            ),
        ],
    )
    tools = FileTools(workspace_root=tmp_path)

    # A non-ASCII pattern is what schedules the second encoding pass.
    output = await succeeded(
        tools.grep, pattern="needle中文", path=str(tmp_path)
    )

    assert "readable.txt:1: needle" in output
    assert (
        "search incomplete: ripgrep exited with code 2; "
        "error: unexpected argument '--encoding' found" in output
    )


@pytest.mark.asyncio
async def test_grep_backend_error_without_matches_fails_with_stderr(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(file_module, "_search_executable", lambda *_names: "rg")
    _start_scripted_backends(
        monkeypatch,
        [
            _ScriptedSearchBackend(
                [], code=2, stderr=b"error: regex parse error\n"
            )
        ],
    )
    tools = FileTools(workspace_root=tmp_path)

    result = await invoke_tool(tools.grep, {"pattern": "needle", "path": str(tmp_path)})

    assert result.error_code == "search_backend_failed"
    assert "regex parse error" in result.error


@pytest.mark.asyncio
async def test_grep_identical_pass_errors_dedupe_the_notice(tmp_path, monkeypatch):
    (tmp_path / "readable.txt").write_text("needle\n", encoding="utf-8")
    monkeypatch.setattr(file_module, "_search_executable", lambda *_names: "rg")
    stderr = b"rg: secret.txt: Permission denied (os error 13)\n"
    _start_scripted_backends(
        monkeypatch,
        [
            _ScriptedSearchBackend(
                [_match_event(tmp_path / "readable.txt", 1, "needle\n")],
                code=2,
                stderr=stderr,
            ),
            _ScriptedSearchBackend([], code=2, stderr=stderr),
        ],
    )
    tools = FileTools(workspace_root=tmp_path)

    output = await succeeded(
        tools.grep, pattern="needle中文", path=str(tmp_path)
    )

    assert "readable.txt:1: needle" in output
    assert output.count("search incomplete: ripgrep exited with code 2") == 1
    assert output.count("Permission denied") == 1


@pytest.mark.asyncio
async def test_grep_keeps_matches_when_output_line_exceeds_stream_limit(
    tmp_path, monkeypatch
):
    (tmp_path / "example.txt").write_text("needle\n", encoding="utf-8")
    monkeypatch.setattr(file_module, "_search_executable", lambda *_names: "rg")
    backend = _OversizedLineBackend(
        [_match_event(tmp_path / "example.txt", 1, "needle\n")]
    )

    async def start_oversized_backend(*_args, **_kwargs):
        return backend

    monkeypatch.setattr(
        FileTools, "_start_search_process", staticmethod(start_oversized_backend)
    )
    tools = FileTools(workspace_root=tmp_path)

    output = await succeeded(tools.grep, pattern="needle", path=str(tmp_path))

    assert "example.txt:1: needle" in output
    assert (
        "search incomplete: a matched line exceeded the 16 MiB stream limit" in output
    )
    assert backend.killed is True


@pytest.mark.asyncio
async def test_grep_oversized_line_without_matches_reports_backend_error(
    tmp_path, monkeypatch
):
    (tmp_path / "example.txt").write_text("needle\n", encoding="utf-8")
    monkeypatch.setattr(file_module, "_search_executable", lambda *_names: "rg")

    async def start_oversized_backend(*_args, **_kwargs):
        return _OversizedLineBackend([])

    monkeypatch.setattr(
        FileTools, "_start_search_process", staticmethod(start_oversized_backend)
    )
    tools = FileTools(workspace_root=tmp_path)

    result = await invoke_tool(tools.grep, {"pattern": "needle", "path": str(tmp_path)})

    assert result.error_code == "search_backend_failed"
    assert "stream limit" in result.error


@pytest.mark.asyncio
async def test_grep_real_oversized_single_line_file_reports_backend_error(tmp_path):
    if file_module._search_executable("rg") is None:
        pytest.skip("ripgrep is required for the stream-limit path")
    (tmp_path / "huge.txt").write_bytes(b"needle " + b"x" * (20 * 1024 * 1024))
    tools = FileTools(workspace_root=tmp_path)

    result = await asyncio.wait_for(
        invoke_tool(tools.grep, {"pattern": "needle", "path": str(tmp_path)}),
        timeout=30,
    )

    assert result.error_code == "search_backend_failed"
    assert "16 MiB stream limit" in result.error


@pytest.mark.asyncio
async def test_cancelled_grep_fallback_joins_its_worker_thread(tmp_path, monkeypatch):
    (tmp_path / "example.txt").write_text("text\n", encoding="utf-8")
    monkeypatch.setattr(file_module, "_search_executable", lambda *_names: None)
    started = threading.Event()
    stopped = threading.Event()
    tools = FileTools(workspace_root=tmp_path)

    def slow_fallback(*args):
        cancelled = args[-1]
        started.set()
        cancelled.wait(30)
        stopped.set()
        return "No matches found"

    monkeypatch.setattr(tools, "_grep_fallback", slow_fallback)
    invocation = asyncio.create_task(tools.grep("text"))
    assert await asyncio.to_thread(started.wait, 1)

    invocation.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(invocation, timeout=1)

    assert stopped.is_set()


@pytest.mark.asyncio
async def test_file_tool_errors_are_non_throwing_tool_results(tmp_path):
    tools = FileTools(workspace_root=tmp_path)

    read = await invoke_tool(tools.read, {"file_path": "missing.txt"})
    edit = await invoke_tool(
        tools.edit,
        {"file_path": "missing.txt", "old_string": "a", "new_string": "b"},
    )
    grep = await invoke_tool(tools.grep, {"pattern": "x", "path": "missing"})

    assert read.error_code == "file_not_found"
    assert edit.error_code == "file_not_found"
    assert grep.error_code == "file_not_found"


@pytest.mark.asyncio
async def test_read_describes_unknown_binary_files(tmp_path):
    tools = FileTools(workspace_root=tmp_path)
    (tmp_path / "blob.bin").write_bytes(b"\x00\x01\x02")

    assert "blob.bin" in await succeeded(tools.read, file_path="blob.bin")


@pytest.mark.asyncio
async def test_edit_notebook_insert_replace_and_bounds(tmp_path):
    notebook = tmp_path / "nb.ipynb"
    notebook.write_text(
        json.dumps(
            {
                "cells": [
                    {"cell_type": "markdown", "metadata": {}, "source": ["old text\n"]}
                ],
                "metadata": {},
                "nbformat": 4,
                "nbformat_minor": 5,
            }
        ),
        encoding="utf-8",
    )
    tools = FileTools(workspace_root=tmp_path)

    await succeeded(
        tools.edit_notebook,
        target_notebook="nb.ipynb",
        cell_idx=0,
        is_new_cell=False,
        cell_language="markdown",
        old_string="old",
        new_string="new",
    )
    data = json.loads(notebook.read_text(encoding="utf-8"))
    assert data["cells"][0]["source"] == ["new text\n"]

    await succeeded(
        tools.edit_notebook,
        target_notebook="nb.ipynb",
        cell_idx=1,
        is_new_cell=True,
        cell_language="python",
        old_string="",
        new_string="print('ok')\n",
    )
    data = json.loads(notebook.read_text(encoding="utf-8"))
    assert data["cells"][1]["cell_type"] == "code"
    assert data["cells"][1]["source"] == ["print('ok')\n"]

    bounds = await invoke_tool(
        tools.edit_notebook,
        {
            "target_notebook": "nb.ipynb",
            "cell_idx": 99,
            "is_new_cell": False,
            "cell_language": "markdown",
            "old_string": "x",
            "new_string": "y",
        },
    )
    assert bounds.error_code == "cell_index_out_of_range"
    assert "0..1" in (bounds.error or "")


@pytest.mark.asyncio
async def test_read_lints_reports_python_syntax_diagnostics(tmp_path):
    (tmp_path / "good.py").write_text("value = 1\n", encoding="utf-8")
    (tmp_path / "bad.py").write_text("if True print('bad')\n", encoding="utf-8")
    tools = FileTools(workspace_root=tmp_path)

    output = await succeeded(tools.read_lints, paths=["good.py", "bad.py"])

    diagnostics = json.loads(output)
    assert diagnostics["tool"] == "python.compile"
    assert len(diagnostics["diagnostics"]) == 1
    assert diagnostics["diagnostics"][0]["path"].endswith("bad.py")
    assert diagnostics["diagnostics"][0]["line"] == 1


def test_file_tools_publish_explicit_02_side_effect_and_permission_policies(tmp_path):
    tools = FileTools(workspace_root=tmp_path)
    specs = {item.definition.name: item for item in ToolKit(*tools.handlers).specs}

    assert specs["read"].side_effect is ToolSideEffect.READ
    assert specs["glob"].side_effect is ToolSideEffect.READ
    assert specs["grep"].side_effect is ToolSideEffect.READ
    assert specs["glob"].version == "3.1.0"
    assert specs["grep"].version == "3.1.0"
    assert specs["read_lints"].side_effect is ToolSideEffect.READ
    assert specs["write"].side_effect is ToolSideEffect.WRITE
    assert specs["edit"].side_effect is ToolSideEffect.WRITE
    assert specs["edit_notebook"].side_effect is ToolSideEffect.WRITE
    assert specs["write"].idempotency is IdempotencyPolicy.INHERENT
    assert specs["edit"].idempotency is IdempotencyPolicy.NOT_IDEMPOTENT
    assert specs["edit_notebook"].idempotency is IdempotencyPolicy.NOT_IDEMPOTENT
    assert specs["read"].required_permissions == ("filesystem:read",)
    assert specs["write"].required_permissions == ("filesystem:write",)
    assert all(item.sandbox_profile == "workspace" for item in specs.values())


@pytest.mark.asyncio
@pytest.mark.parametrize("newline", [b"\n", b"\r\n", b"\r"])
async def test_read_offset_reaches_beyond_default_byte_cap(tmp_path, newline):
    tools = FileTools(workspace_root=tmp_path)
    # The skipped line itself exceeds the byte cap and must be scanned in chunks.
    (tmp_path / "large.txt").write_bytes(
        b"x" * (tools.max_read_bytes + 100) + newline + b"target" + newline + b"last"
    )
    assert await succeeded(
        tools.read, file_path="large.txt", offset=2, limit=1
    ) == "2|target\n"
    assert await succeeded(
        tools.read, file_path="large.txt", offset=3, limit=1
    ) == "3|last"
    assert await succeeded(tools.read, file_path="large.txt", offset=4) == ""


@pytest.mark.asyncio
async def test_read_byte_cap_returns_complete_lines_and_next_offset(tmp_path):
    tools = FileTools(workspace_root=tmp_path, max_read_bytes=10)
    (tmp_path / "pages.txt").write_bytes("一二\n三四\n五六\n".encode())
    first = await succeeded(tools.read, file_path="pages.txt")
    assert first.startswith("1|一二\n")
    assert "2|" not in first
    assert "continue with offset=2" in first
    second = await succeeded(tools.read, file_path="pages.txt", offset=2)
    assert second.startswith("2|三四\n")
    assert "continue with offset=3" in second
    assert await succeeded(tools.read, file_path="pages.txt", offset=3) == "3|五六\n"
    assert await succeeded(tools.read, file_path="pages.txt", limit=1) == "1|一二\n"


@pytest.mark.asyncio
async def test_read_oversized_line_explains_partial_line_without_broken_utf8(tmp_path):
    tools = FileTools(workspace_root=tmp_path, max_read_bytes=5)
    (tmp_path / "long.txt").write_bytes("中文中文\nend\n".encode())
    output = await succeeded(tools.read, file_path="long.txt")
    assert output.startswith("1|中\n[read truncated")
    assert "within line 1" in output
    assert "offset cannot retrieve the remainder" in output
    assert "\ufffd" not in output
    assert await succeeded(tools.read, file_path="long.txt", offset=2) == "2|end\n"


@pytest.mark.asyncio
async def test_read_exact_byte_cap_does_not_report_false_truncation(tmp_path):
    tools = FileTools(workspace_root=tmp_path, max_read_bytes=4)
    (tmp_path / "exact.txt").write_bytes(b"abc\n")
    assert await succeeded(tools.read, file_path="exact.txt") == "1|abc\n"


def test_detect_text_encoding_prefers_multibyte_codecs_and_rejects_binary(
    monkeypatch,
):
    monkeypatch.setattr(locale, "getpreferredencoding", lambda _do_setlocale: "cp1252")

    assert detect_text_encoding(b"") == "utf-8-sig"
    assert detect_text_encoding("中文\n".encode()) == "utf-8-sig"
    assert detect_text_encoding("中文测试".encode("gbk")[:5]) == "gb18030"
    assert detect_text_encoding("café\n".encode("cp1252")) == "cp1252"
    assert detect_text_encoding("中文\n".encode("utf-16")) == "utf-16"
    assert detect_text_encoding(b"blob\x00\x01") is None


@pytest.mark.asyncio
async def test_read_decodes_cp936_chinese_text(tmp_path, monkeypatch):
    monkeypatch.setattr(locale, "getpreferredencoding", lambda _do_setlocale: "cp1252")
    (tmp_path / "gbk.txt").write_bytes("中文测试\n第二行\n".encode("gbk"))
    tools = FileTools(workspace_root=tmp_path)

    output = await succeeded(tools.read, file_path="gbk.txt")

    assert output == "1|中文测试\n2|第二行\n"
    assert "\ufffd" not in output


@pytest.mark.asyncio
async def test_read_decodes_cp936_when_the_sample_splits_a_character(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(locale, "getpreferredencoding", lambda _do_setlocale: "cp1252")
    (tmp_path / "gbk.txt").write_bytes("中\n".encode("gbk") + "文".encode("gbk") * 20)
    tools = FileTools(workspace_root=tmp_path, max_read_bytes=5)

    output = await succeeded(tools.read, file_path="gbk.txt")

    assert output.startswith("1|中\n")
    assert "continue with offset=2" in output
    assert "\ufffd" not in output


@pytest.mark.asyncio
async def test_read_decodes_utf16_text_with_bom(tmp_path):
    (tmp_path / "unicode.txt").write_bytes("中文测试\n".encode("utf-16"))
    tools = FileTools(workspace_root=tmp_path)

    assert await succeeded(tools.read, file_path="unicode.txt") == "1|中文测试\n"


@pytest.mark.asyncio
async def test_read_does_not_leak_utf8_bom_into_content(tmp_path):
    (tmp_path / "bom.txt").write_bytes(b"\xef\xbb\xbf" + "中文\n".encode())
    tools = FileTools(workspace_root=tmp_path)

    assert await succeeded(tools.read, file_path="bom.txt") == "1|中文\n"


@pytest.mark.asyncio
async def test_grep_matches_non_ascii_pattern_in_cp936_text(tmp_path, monkeypatch):
    monkeypatch.setattr(locale, "getpreferredencoding", lambda _do_setlocale: "cp1252")
    (tmp_path / "gbk.txt").write_bytes("第一行\n第二行中文说明\n".encode("gbk"))
    tools = FileTools(workspace_root=tmp_path)

    assert await succeeded(tools.grep, pattern="中文说明", path="gbk.txt") == (
        "gbk.txt:2: 第二行中文说明"
    )


@pytest.mark.asyncio
async def test_grep_fallback_matches_non_ascii_pattern_in_cp936_text(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(locale, "getpreferredencoding", lambda _do_setlocale: "cp1252")
    monkeypatch.setattr(file_module, "_search_executable", lambda *_names: None)
    (tmp_path / "gbk.txt").write_bytes("第一行\n第二行中文说明\n".encode("gbk"))
    tools = FileTools(workspace_root=tmp_path)

    assert await succeeded(tools.grep, pattern="中文说明", path="gbk.txt") == (
        "gbk.txt:2: 第二行中文说明"
    )


@pytest.mark.asyncio
async def test_grep_covers_utf8_and_cp936_files_in_one_search(tmp_path, monkeypatch):
    monkeypatch.setattr(locale, "getpreferredencoding", lambda _do_setlocale: "cp1252")
    (tmp_path / "utf8.txt").write_text("中文说明\n", encoding="utf-8")
    (tmp_path / "gbk.txt").write_bytes("中文说明\n".encode("gbk"))
    tools = FileTools(workspace_root=tmp_path)

    output = await succeeded(tools.grep, pattern="中文说明", path=".")

    assert set(output.splitlines()) == {
        "utf8.txt:1: 中文说明",
        "gbk.txt:1: 中文说明",
    }


@pytest.mark.asyncio
async def test_grep_decodes_cp936_line_text_for_ascii_pattern(tmp_path, monkeypatch):
    monkeypatch.setattr(locale, "getpreferredencoding", lambda _do_setlocale: "cp1252")
    # "一" is cp936 D2BB, which is also valid UTF-8, so the matched line alone
    # does not reveal the code page of the file it belongs to.
    (tmp_path / "gbk.txt").write_bytes("value = 一\n第二行中文\n".encode("gbk"))
    tools = FileTools(workspace_root=tmp_path)

    output = await succeeded(tools.grep, pattern="value", path="gbk.txt")

    assert output == "gbk.txt:1: value = 一"
    assert "\ufffd" not in output


@pytest.mark.asyncio
@pytest.mark.parametrize("fallback", [False, True])
async def test_grep_context_lines_decode_cp936_text(tmp_path, monkeypatch, fallback):
    monkeypatch.setattr(locale, "getpreferredencoding", lambda _do_setlocale: "cp1252")
    if fallback:
        monkeypatch.setattr(file_module, "_search_executable", lambda *_names: None)
    (tmp_path / "gbk.txt").write_bytes("第一行\n第二行中文说明\n".encode("gbk"))
    tools = FileTools(workspace_root=tmp_path)

    output = await succeeded(
        tools.grep, pattern="中文说明", path="gbk.txt", context=1
    )

    assert output == "gbk.txt-1- 第一行\ngbk.txt:2: 第二行中文说明\ngbk.txt-3- "
    assert "\ufffd" not in output


@pytest.mark.asyncio
async def test_edit_reads_cp936_text_and_rewrites_utf8(tmp_path, monkeypatch):
    monkeypatch.setattr(locale, "getpreferredencoding", lambda _do_setlocale: "cp1252")
    target = tmp_path / "notes.txt"
    target.write_bytes("第一行\n第二行中文\n".encode("gbk"))
    tools = FileTools(workspace_root=tmp_path)

    assert (
        await succeeded(
            tools.edit,
            file_path="notes.txt",
            old_string="第二行中文",
            new_string="第二行中文改好",
        )
        == "替换完成(1 处,新文本行尾已适配为 LF)"
    )
    assert target.read_text(encoding="utf-8") == "第一行\n第二行中文改好\n"


@pytest.mark.asyncio
async def test_edit_rejects_undecodable_text_file(tmp_path):
    (tmp_path / "blob.bin").write_bytes(b"\x00\x01\x02blob")
    tools = FileTools(workspace_root=tmp_path)

    result = await invoke_tool(
        tools.edit,
        {"file_path": "blob.bin", "old_string": "a", "new_string": "b"},
    )

    assert result.status == "failed"
    assert result.error_code == "unsupported_text_encoding"


@pytest.mark.asyncio
async def test_edit_notebook_reads_cp936_notebook(tmp_path, monkeypatch):
    monkeypatch.setattr(locale, "getpreferredencoding", lambda _do_setlocale: "cp1252")
    notebook = tmp_path / "nb.ipynb"
    notebook.write_bytes(
        json.dumps(
            {
                "cells": [
                    {
                        "cell_type": "markdown",
                        "metadata": {},
                        "source": ["中文说明\n"],
                    }
                ],
                "metadata": {},
                "nbformat": 4,
                "nbformat_minor": 5,
            },
            ensure_ascii=False,
        ).encode("gbk")
    )
    tools = FileTools(workspace_root=tmp_path)

    await succeeded(
        tools.edit_notebook,
        target_notebook="nb.ipynb",
        cell_idx=0,
        is_new_cell=False,
        cell_language="markdown",
        old_string="中文说明",
        new_string="中文已改",
    )

    data = json.loads(notebook.read_text(encoding="utf-8"))
    assert data["cells"][0]["source"] == ["中文已改\n"]


@pytest.mark.asyncio
async def test_read_lints_decodes_cp936_source(tmp_path, monkeypatch):
    monkeypatch.setattr(locale, "getpreferredencoding", lambda _do_setlocale: "cp1252")
    (tmp_path / "chinese.py").write_bytes("中文变量 = 1\n".encode("gbk"))
    tools = FileTools(workspace_root=tmp_path)

    diagnostics = json.loads(await succeeded(tools.read_lints, paths=["chinese.py"]))

    assert diagnostics == {"tool": "python.compile", "diagnostics": []}


@pytest.mark.asyncio
async def test_grep_line_truncation_honors_configured_line_length(tmp_path):
    long_line = "x" * 600 + " needle"
    (tmp_path / "notes.txt").write_text(f"head\n{long_line}\ntail\n", encoding="utf-8")
    tools = FileTools(workspace_root=tmp_path, max_grep_line_length=20)

    output = await succeeded(tools.grep, pattern="needle", path=str(tmp_path))

    assert "... [truncated]" in output
    assert long_line not in output
    assert "truncated to 20 char" in output


@pytest.mark.asyncio
async def test_grep_output_budget_honors_configured_byte_limit(tmp_path):
    for index in range(12):
        (tmp_path / f"file-{index:02d}.txt").write_text(
            "searchable payload line\n", encoding="utf-8"
        )
    tools = FileTools(workspace_root=tmp_path, max_search_output_bytes=64)

    output = await succeeded(tools.grep, pattern="payload", path=str(tmp_path))

    assert "64 bytes limit reached" in output


@pytest.mark.asyncio
async def test_grep_default_output_budget_notice_is_unchanged(tmp_path):
    (tmp_path / "notes.txt").write_text("needle here\n", encoding="utf-8")
    tools = FileTools(workspace_root=tmp_path)

    output = await succeeded(tools.grep, pattern="needle", path=str(tmp_path))

    assert output == "notes.txt:1: needle here"


def test_read_search_line_windows_captures_ranges_and_reports_total(tmp_path):
    target = tmp_path / "data.txt"
    target.write_text("l1\nl2\nl3\n", encoding="utf-8")

    lines, total, truncated = file_module._read_search_line_windows(
        target, [(2, 3)], "utf-8", 500, strip_lone_cr=False
    )

    assert lines == {2: "l2", 3: "l3"}
    assert total == 4  # split-on-newline keeps the trailing empty element
    assert truncated is False


def test_read_search_line_windows_stops_once_all_ranges_are_satisfied(tmp_path):
    target = tmp_path / "data.txt"
    target.write_text("l1\nl2\nl3\n", encoding="utf-8")

    lines, total, _ = file_module._read_search_line_windows(
        target, [(1, 1)], "utf-8", 500, strip_lone_cr=False
    )

    assert lines == {1: "l1"}
    assert total is None


def test_read_search_line_windows_clamps_ranges_at_eof(tmp_path):
    target = tmp_path / "data.txt"
    target.write_text("l1\nl2\nl3\n", encoding="utf-8")

    lines, total, _ = file_module._read_search_line_windows(
        target, [(5, 6)], "utf-8", 500, strip_lone_cr=False
    )

    assert lines == {}
    assert total == 4


def test_read_search_line_windows_preserves_lone_cr_unless_stripped(tmp_path):
    target = tmp_path / "data.txt"
    target.write_bytes(b"x\r\na\rb\r\ny\r\n")

    lines, total, _ = file_module._read_search_line_windows(
        target, [(1, 3)], "utf-8", 500, strip_lone_cr=False
    )

    assert lines == {1: "x", 2: "a\rb", 3: "y"}
    assert total == 4

    stripped, _, _ = file_module._read_search_line_windows(
        target, [(2, 2)], "utf-8", 500, strip_lone_cr=True
    )

    assert stripped == {2: "ab"}


def test_read_search_line_windows_truncates_on_capture(tmp_path):
    target = tmp_path / "data.txt"
    target.write_text("needle " + "z" * 700 + "\n", encoding="utf-8")

    lines, total, truncated = file_module._read_search_line_windows(
        target, [(1, 1)], "utf-8", 500, strip_lone_cr=False
    )

    assert lines == {1: "needle " + "z" * 493 + "... [truncated]"}
    assert total == 2
    assert truncated is True


def test_read_search_line_windows_decodes_utf16_with_bom(tmp_path):
    target = tmp_path / "data.txt"
    target.write_bytes("第一行 needle\n第二行\n".encode("utf-16"))

    lines, total, _ = file_module._read_search_line_windows(
        target, [(1, 2)], "utf-16", 500, strip_lone_cr=False
    )

    assert lines == {1: "第一行 needle", 2: "第二行"}
    assert total == 3


def test_read_search_line_windows_survives_chunk_boundary(tmp_path):
    target = tmp_path / "data.txt"
    # A three-byte UTF-8 character straddles the 256KiB read boundary.
    target.write_bytes(("x" * 262_143 + "中" + "\ntail needle\n").encode("utf-8"))

    lines, total, _ = file_module._read_search_line_windows(
        target, [(1, 2)], "utf-8", 10**6, strip_lone_cr=False
    )

    assert lines == {1: "x" * 262_143 + "中", 2: "tail needle"}
    assert total == 3


def test_read_search_line_windows_reports_binary_and_missing_files(tmp_path):
    binary = tmp_path / "bin.dat"
    binary.write_bytes(b"needle\x00binary")

    assert file_module._read_search_line_windows(
        binary, [(1, 1)], None, 500, strip_lone_cr=False
    ) == (None, None, False)
    assert file_module._read_search_line_windows(
        tmp_path / "missing.txt", [(1, 1)], "utf-8", 500, strip_lone_cr=False
    ) == (None, None, False)


def test_read_search_line_windows_bounds_memory_without_newlines(tmp_path):
    import tracemalloc

    target = tmp_path / "huge.txt"
    target.write_bytes(b"x" * (8 * 1024 * 1024))

    tracemalloc.start()
    lines, total, truncated = file_module._read_search_line_windows(
        target, [(1, 1)], "utf-8", 500, strip_lone_cr=False
    )
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert lines == {1: "x" * 500 + "... [truncated]"}
    assert total == 1
    assert truncated is True
    # The scan retains one capped line prefix, not the decoded file.
    assert peak < 4 * 1024 * 1024


def test_read_search_line_windows_skips_unneeded_lines_without_retaining(tmp_path):
    import tracemalloc

    target = tmp_path / "late.txt"
    target.write_bytes(b"y" * (1024 * 1024) + b"\nneedle\n")

    tracemalloc.start()
    lines, total, truncated = file_module._read_search_line_windows(
        target, [(2, 2)], "utf-8", 10, strip_lone_cr=False
    )
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert lines == {2: "needle"}
    assert total == 3
    assert truncated is False
    assert peak < 4 * 1024 * 1024


def test_read_search_line_windows_truncates_line_spanning_read_chunks(tmp_path):
    target = tmp_path / "spanning.txt"
    target.write_bytes(b"x" * 300_000 + b"\ntail\n")

    lines, total, truncated = file_module._read_search_line_windows(
        target, [(1, 1)], "utf-8", 12, strip_lone_cr=False
    )

    # Line 1 is captured truncated; the scan stops at line 2 because every
    # requested range is already satisfied.
    assert lines == {1: "x" * 12 + "... [truncated]"}
    assert total is None
    assert truncated is True


@pytest.mark.parametrize(
    ("body", "max_len", "strip", "expected_line_1"),
    [
        # Exactly max_line_length + 1 chars ending in CR: the CR strip keeps
        # the line at the limit, so nothing is truncated.
        (b"a" * 20 + b"\r\ntail\n", 20, False, "a" * 20),
        # max_line_length + 2 chars: truncated to the limit.
        (b"a" * 21 + b"\r\ntail\n", 20, False, "a" * 20 + "... [truncated]"),
        # Lone-CR stripping happens before truncation.
        (b"a\rb" * 15 + b"\ntail\n", 20, True, "ab" * 10 + "... [truncated]"),
        # A CR-heavy line stays bounded by the replaced length.
        (b"\r" * 40 + b"x" * 5 + b"\ntail\n", 20, True, "x" * 5),
    ],
)
def test_read_search_line_windows_truncation_boundaries(
    tmp_path, body, max_len, strip, expected_line_1
):
    target = tmp_path / "edges.txt"
    target.write_bytes(body)

    lines, _, truncated = file_module._read_search_line_windows(
        target, [(1, 2)], "utf-8", max_len, strip_lone_cr=strip
    )

    assert lines == {1: expected_line_1, 2: "tail"}
    assert truncated is (expected_line_1.endswith("... [truncated]"))


@pytest.mark.asyncio
async def test_grep_context_output_matches_legacy_renderer(tmp_path):
    content = "".join(
        f"line{i} " + ("needle" if i % 3 == 0 else "x") + "\n" for i in range(1, 21)
    )
    (tmp_path / "d.txt").write_text(content, encoding="utf-8")
    tools = FileTools(workspace_root=tmp_path)

    output = await succeeded(tools.grep, pattern="needle", context=2)

    assert output == 'd.txt-1- line1 x\nd.txt-2- line2 x\nd.txt:3: line3 needle\nd.txt-4- line4 x\nd.txt-5- line5 x\nd.txt-4- line4 x\nd.txt-5- line5 x\nd.txt:6: line6 needle\nd.txt-7- line7 x\nd.txt-8- line8 x\nd.txt-7- line7 x\nd.txt-8- line8 x\nd.txt:9: line9 needle\nd.txt-10- line10 x\nd.txt-11- line11 x\nd.txt-10- line10 x\nd.txt-11- line11 x\nd.txt:12: line12 needle\nd.txt-13- line13 x\nd.txt-14- line14 x\nd.txt-13- line13 x\nd.txt-14- line14 x\nd.txt:15: line15 needle\nd.txt-16- line16 x\nd.txt-17- line17 x\nd.txt-16- line16 x\nd.txt-17- line17 x\nd.txt:18: line18 needle\nd.txt-19- line19 x\nd.txt-20- line20 x'


@pytest.mark.asyncio
async def test_grep_gbk_matches_match_legacy_output(tmp_path):
    (tmp_path / "g.txt").write_bytes('第一行 中文内容\nerror 发生在第二行\n第三行 plain\nerror again 第四行\n第五行\n'.encode("gbk"))
    tools = FileTools(workspace_root=tmp_path)

    assert await succeeded(tools.grep, pattern="error") == 'g.txt:2: error 发生在第二行\ng.txt:4: error again 第四行'
    assert await succeeded(tools.grep, pattern="error", context=2) == 'g.txt-1- 第一行 中文内容\ng.txt:2: error 发生在第二行\ng.txt-3- 第三行 plain\ng.txt-4- error again 第四行\ng.txt-2- error 发生在第二行\ng.txt-3- 第三行 plain\ng.txt:4: error again 第四行\ng.txt-5- 第五行\ng.txt-6- '


@pytest.mark.asyncio
async def test_grep_non_ascii_pattern_matches_legacy_output(tmp_path):
    (tmp_path / "u8.txt").write_text(
        "搜索目标在这里\nplain line\n另一个 搜索 点\n", encoding="utf-8"
    )
    (tmp_path / "g.txt").write_bytes('第一行 中文内容\nerror 发生在第二行\n第三行 plain\nerror again 第四行\n第五行\n'.encode("gbk"))
    tools = FileTools(workspace_root=tmp_path)

    output = await succeeded(tools.grep, pattern="搜索")

    assert output == 'u8.txt:1: 搜索目标在这里\nu8.txt:3: 另一个 搜索 点'


@pytest.mark.asyncio
async def test_grep_limit_notice_matches_legacy_output(tmp_path):
    (tmp_path / "m.txt").write_text(
        "".join(f"hit{i} needle\n" for i in range(100)), encoding="utf-8"
    )
    tools = FileTools(workspace_root=tmp_path)

    output = await succeeded(tools.grep, pattern="needle", limit=5)

    assert output == 'm.txt:1: hit0 needle\nm.txt:2: hit1 needle\nm.txt:3: hit2 needle\nm.txt:4: hit3 needle\nm.txt:5: hit4 needle\n\n[5 matches limit reached. Use limit=10 for more, or refine pattern]'


@pytest.mark.asyncio
async def test_grep_crlf_context_matches_legacy_output(tmp_path):
    (tmp_path / "crlf.txt").write_bytes(
        b"first\r\nneedle second\r\nthird\r\nfourth\r\n"
    )
    tools = FileTools(workspace_root=tmp_path)

    output = await succeeded(tools.grep, pattern="needle", context=1)

    assert output == 'crlf.txt-1- first\ncrlf.txt:2: needle second\ncrlf.txt-3- third'


@pytest.mark.asyncio
async def test_grep_utf16_matches_match_legacy_output(tmp_path):
    (tmp_path / "u16.txt").write_bytes(
        "english needle line\n第二行 needle\n".encode("utf-16")
    )
    tools = FileTools(workspace_root=tmp_path)

    output = await succeeded(tools.grep, pattern="needle")

    assert output == 'u16.txt:1: english needle line\nu16.txt:2: 第二行 needle'


@pytest.mark.asyncio
async def test_grep_context_clamp_matches_legacy_output(tmp_path):
    (tmp_path / "s.txt").write_text("needle one\ntwo\nthree\n", encoding="utf-8")
    tools = FileTools(workspace_root=tmp_path)

    output = await succeeded(tools.grep, pattern="needle", context=5)

    assert output == 's.txt:1: needle one\ns.txt-2- two\ns.txt-3- three\ns.txt-4- '


@pytest.mark.asyncio
async def test_grep_no_trailing_newline_matches_legacy_output(tmp_path):
    (tmp_path / "t.txt").write_text("one\ntwo\nneedle last", encoding="utf-8")
    tools = FileTools(workspace_root=tmp_path)

    output = await succeeded(tools.grep, pattern="needle", context=1)

    assert output == 't.txt-2- two\nt.txt:3: needle last'


@pytest.mark.asyncio
async def test_grep_binary_file_matches_legacy_output(tmp_path):
    (tmp_path / "bin.dat").write_bytes(
        b"needle before NUL\x00\x01\x02garbage needle after\n"
    )
    tools = FileTools(workspace_root=tmp_path)

    output = await succeeded(tools.grep, pattern="needle")

    assert output == 'No matches found'


@pytest.mark.asyncio
async def test_grep_backslash_pattern_error_matches_legacy_behavior(tmp_path):
    (tmp_path / "p1.txt").write_text(
        "path C:\\Users\\demo found\nother line\n", encoding="utf-8"
    )
    tools = FileTools(workspace_root=tmp_path)

    with pytest.raises(file_module.ToolExecutionError, match="regex parse error"):
        await tools.grep(pattern="C:\\Users")


@pytest.mark.asyncio
async def test_grep_small_budget_cut_matches_legacy_output(tmp_path):
    (tmp_path / "m.txt").write_text(
        "".join(f"row{i:03d} needle tail\n" for i in range(30)), encoding="utf-8"
    )
    tools = FileTools(workspace_root=tmp_path, max_search_output_bytes=300)

    output = await succeeded(tools.grep, pattern="needle")

    assert output == 'm.txt:1: row000 needle tail\nm.txt:2: row001 needle tail\nm.txt:3: row002 needle tail\nm.txt:4: row003 needle tail\nm.txt:5: row004 needle tail\nm.txt:6: row005 needle tail\nm.txt:7: row006 needle tail\nm.txt:8: row007 needle tail\nm.txt:9: row008 needle tail\nm.txt:10: row009 needle tail\n\n[300 bytes limit reached]'


@pytest.mark.asyncio
async def test_grep_lone_cr_lines_match_legacy_output(tmp_path):
    cr = "\r"
    long_line = "0123456789" + cr + "a" * 289 + cr + "b" * 310 + " needle"
    content = "first" + cr + "needle mid" + cr + "\n" + long_line + "\nlast\n"
    (tmp_path / "k.txt").write_bytes(content.encode("gbk"))
    tools = FileTools(workspace_root=tmp_path)

    assert await succeeded(tools.grep, pattern="needle") == 'k.txt:1: firstneedle mid\nk.txt:2: 0123456789aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaabbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb... [truncated]\n\n[Some lines truncated to 500 chars. Use read tool to see full lines]'
    assert await succeeded(tools.grep, pattern="needle", context=2) == 'k.txt:1: first\rneedle mid\nk.txt-2- 0123456789\raaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\rbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb... [truncated]\nk.txt-3- last\nk.txt-1- first\rneedle mid\nk.txt:2: 0123456789\raaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\rbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb... [truncated]\nk.txt-3- last\nk.txt-4- \n\n[Some lines truncated to 500 chars. Use read tool to see full lines]'


@pytest.mark.asyncio
async def test_grep_long_line_context_matches_legacy_output(tmp_path):
    (tmp_path / "w.txt").write_text(
        "head\nneedle " + "z" * 700 + "\ntail\n", encoding="utf-8"
    )
    tools = FileTools(workspace_root=tmp_path)

    output = await succeeded(tools.grep, pattern="needle", context=1)

    assert output == 'w.txt-1- head\nw.txt:2: needle zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz... [truncated]\nw.txt-3- tail\n\n[Some lines truncated to 500 chars. Use read tool to see full lines]'


@pytest.mark.asyncio
async def test_grep_disjoint_deep_ranges_match_legacy_output(tmp_path):
    lines = [f"row{i:04d} filler" for i in range(1, 2001)]
    lines[4] = "row0005 needle alpha"
    lines[999] = "row1000 needle beta"
    lines[1999] = "row2000 needle gamma"
    (tmp_path / "e.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    tools = FileTools(workspace_root=tmp_path)

    output = await succeeded(tools.grep, pattern="needle", context=2)

    assert output == 'e.txt-3- row0003 filler\ne.txt-4- row0004 filler\ne.txt:5: row0005 needle alpha\ne.txt-6- row0006 filler\ne.txt-7- row0007 filler\ne.txt-998- row0998 filler\ne.txt-999- row0999 filler\ne.txt:1000: row1000 needle beta\ne.txt-1001- row1001 filler\ne.txt-1002- row1002 filler\ne.txt-1998- row1998 filler\ne.txt-1999- row1999 filler\ne.txt:2000: row2000 needle gamma\ne.txt-2001- '


@pytest.mark.asyncio
async def test_grep_overlapping_windows_match_legacy_output(tmp_path):
    content = "".join(
        f"line{i} " + ("needle" if i in (10, 11, 12) else "x") + "\n"
        for i in range(1, 16)
    )
    (tmp_path / "f.txt").write_text(content, encoding="utf-8")
    tools = FileTools(workspace_root=tmp_path)

    output = await succeeded(tools.grep, pattern="needle", context=2)

    assert output == 'f.txt-8- line8 x\nf.txt-9- line9 x\nf.txt:10: line10 needle\nf.txt-11- line11 needle\nf.txt-12- line12 needle\nf.txt-9- line9 x\nf.txt-10- line10 needle\nf.txt:11: line11 needle\nf.txt-12- line12 needle\nf.txt-13- line13 x\nf.txt-10- line10 needle\nf.txt-11- line11 needle\nf.txt:12: line12 needle\nf.txt-13- line13 x\nf.txt-14- line14 x'


@pytest.mark.asyncio
async def test_grep_utf16_context_matches_legacy_output(tmp_path):
    (tmp_path / "u16.txt").write_bytes(
        "第一行 needle\n第二行 plain\n第三行 needle\n".encode("utf-16")
    )
    tools = FileTools(workspace_root=tmp_path)

    output = await succeeded(tools.grep, pattern="needle", context=1)

    assert output == 'u16.txt:1: 第一行 needle\nu16.txt-2- 第二行 plain\nu16.txt-2- 第二行 plain\nu16.txt:3: 第三行 needle\nu16.txt-4- '


@pytest.mark.asyncio
async def test_grep_eof_clamp_matches_legacy_output(tmp_path):
    (tmp_path / "h.txt").write_text("needle first\ntwo", encoding="utf-8")
    tools = FileTools(workspace_root=tmp_path)

    output = await succeeded(tools.grep, pattern="needle", context=3)

    assert output == 'h.txt:1: needle first\nh.txt-2- two'
