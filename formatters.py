"""Output formatters for faster-whisper transcription results."""

from __future__ import annotations

import io
import json
import zipfile
from typing import Any, Dict, Iterable, List

SUPPORTED_FORMATS = ("txt", "srt", "vtt", "json", "tsv", "lrc")


def format_timestamp(
    seconds: float,
    always_include_hours: bool = False,
    decimal_marker: str = ".",
) -> str:
    """Format a non-negative timestamp in seconds into HH:MM:SS.mmm or MM:SS.mmm."""
    clamped = max(0.0, float(seconds))
    milliseconds = round(clamped * 1000.0)

    hours = milliseconds // 3_600_000
    milliseconds -= hours * 3_600_000

    minutes = milliseconds // 60_000
    milliseconds -= minutes * 60_000

    secs = milliseconds // 1_000
    milliseconds -= secs * 1_000

    hours_marker = f"{hours:02d}:" if always_include_hours or hours > 0 else ""
    return f"{hours_marker}{minutes:02d}:{secs:02d}{decimal_marker}{milliseconds:03d}"


def format_lrc_timestamp(seconds: float) -> str:
    """Format a timestamp in seconds into LRC [MM:SS.xx] format."""
    clamped = max(0.0, float(seconds))
    centiseconds = round(clamped * 100.0)
    minutes = centiseconds // 6_000
    centiseconds -= minutes * 6_000
    secs = centiseconds // 100
    centiseconds -= secs * 100
    return f"[{minutes:02d}:{secs:02d}.{centiseconds:02d}]"


def format_txt(segments: List[Dict[str, Any]], include_timestamps: bool = False) -> str:
    """Render segments as plain text (optionally prefixed with timestamps)."""
    lines: List[str] = []
    for seg in segments:
        text = seg["text"].strip()
        if not text:
            continue
        if include_timestamps:
            start = format_timestamp(seg["start"], always_include_hours=False, decimal_marker=".")
            end = format_timestamp(seg["end"], always_include_hours=False, decimal_marker=".")
            lines.append(f"[{start} -> {end}] {text}")
        else:
            lines.append(text)
    return "\n".join(lines) + ("\n" if lines else "")


def format_srt(segments: List[Dict[str, Any]]) -> str:
    """Render segments in SubRip (.srt) subtitle format."""
    blocks: List[str] = []
    idx = 1
    for seg in segments:
        text = seg["text"].strip()
        if not text:
            continue
        start = format_timestamp(seg["start"], always_include_hours=True, decimal_marker=",")
        end = format_timestamp(seg["end"], always_include_hours=True, decimal_marker=",")
        blocks.append(f"{idx}\n{start} --> {end}\n{text}")
        idx += 1
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def format_vtt(segments: List[Dict[str, Any]]) -> str:
    """Render segments in WebVTT (.vtt) subtitle format."""
    blocks: List[str] = ["WEBVTT"]
    for seg in segments:
        text = seg["text"].strip()
        if not text:
            continue
        start = format_timestamp(seg["start"], always_include_hours=True, decimal_marker=".")
        end = format_timestamp(seg["end"], always_include_hours=True, decimal_marker=".")
        blocks.append(f"{start} --> {end}\n{text}")
    return "\n\n".join(blocks) + "\n"


def format_tsv(segments: List[Dict[str, Any]]) -> str:
    """Render segments in tab-separated values (.tsv) with millisecond bounds."""
    lines: List[str] = ["start\tend\ttext"]
    for seg in segments:
        text = " ".join(seg["text"].strip().split())
        if not text:
            continue
        start_ms = int(round(max(0.0, float(seg["start"])) * 1000))
        end_ms = int(round(max(0.0, float(seg["end"])) * 1000))
        lines.append(f"{start_ms}\t{end_ms}\t{text}")
    return "\n".join(lines) + "\n"


def format_lrc(segments: List[Dict[str, Any]]) -> str:
    """Render segments in synced lyrics (.lrc) format."""
    lines: List[str] = []
    for seg in segments:
        text = " ".join(seg["text"].strip().split())
        if not text:
            continue
        lines.append(f"{format_lrc_timestamp(seg['start'])} {text}")
    return "\n".join(lines) + ("\n" if lines else "")


def format_json(result: Dict[str, Any]) -> str:
    """Render full transcription metadata and segments as formatted JSON."""
    payload = {
        "info": result.get("info", {}),
        "segments": result.get("segments", []),
    }
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


def render_output(
    result: Dict[str, Any],
    fmt: str,
    txt_timestamps: bool = False,
) -> str:
    """Render a transcription result into the requested format string."""
    fmt_lower = fmt.lower()
    segments = result.get("segments", [])
    if fmt_lower == "txt":
        return format_txt(segments, include_timestamps=txt_timestamps)
    if fmt_lower == "srt":
        return format_srt(segments)
    if fmt_lower == "vtt":
        return format_vtt(segments)
    if fmt_lower == "tsv":
        return format_tsv(segments)
    if fmt_lower == "lrc":
        return format_lrc(segments)
    if fmt_lower == "json":
        return format_json(result)
    raise ValueError(f"Unsupported output format: {fmt}")


def build_zip_bundle(
    result: Dict[str, Any],
    formats: Iterable[str],
    base_name: str,
    txt_timestamps: bool = False,
) -> bytes:
    """Package one or more rendered output formats into an in-memory ZIP archive."""
    safe_base = "".join(c if c.isalnum() or c in "-_." else "_" for c in base_name).strip("._") or "transcript"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fmt in formats:
            fmt_lower = fmt.lower()
            if fmt_lower not in SUPPORTED_FORMATS:
                continue
            content = render_output(result, fmt_lower, txt_timestamps=txt_timestamps)
            zf.writestr(f"{safe_base}.{fmt_lower}", content.encode("utf-8"))
    return buf.getvalue()
