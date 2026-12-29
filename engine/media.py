"""Async FFmpeg / FFprobe / FFplay / yt-dlp media pipeline for Blood Studio.

Core invariants enforced by this module:
- Dual-mode audio architecture:
  * **Native AI Audio (default, ``use_original_audio=False``):** preserves each
    scene clip's native AI audio track, normalizing audio into exact-sample-count
    48kHz stereo PCM WAV sidecars (synthesizing exact silence for silent clips
    so mixed batches never fail) and concatenating in a single AAC encode pass
    onto stream-copied video for mathematically zero cumulative A/V drift and
    zero splice clicks — no ``original_audio.m4a`` required.
  * **Opt-In Original Audio (``use_original_audio=True``):** extracts untouched
    original source audio into ``work/original_audio.m4a`` (bit-for-bit AAC copy
    or lossless ALAC, compensating any source A/V ``start_time`` delta > 15ms),
    strips all AI audio (``-an``) from every normalized scene clip, aligns the
    final frame budget to ``original_audio.m4a`` (zero silent overhang), supports
    ``audio_offset_ms`` shifting, and provides cut/silence timeline analysis +
    per-scene audio conditioning slices.
- Zero cumulative video drift across all supported FPS (8/12/16/24/30/60) and
  aspect ratios (16:9, 9:16, 1:1, 4:3, 3:4, 21:9): uniform H.264 ``yuv420p``,
  ``-bf 0``, ``-video_track_timescale 90000``, exact frame counts with ``tpad``
  clone padding for short clips, and error-diffused frame budgeting.
- Safe subprocess execution: every external tool is invoked via
  ``asyncio.create_subprocess_exec`` with explicit argument lists (never
  ``shell=True``).
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import math
import os
import re
import shutil
import sys
import wave
from collections.abc import Callable, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

import models as _models
from models import Project, SceneSpec, slugify

# ---------------------------------------------------------------------------
# Exceptions & Probe Model
# ---------------------------------------------------------------------------


class MediaError(RuntimeError):
    """Raised when an FFmpeg/FFprobe/FFplay/yt-dlp operation fails."""


class ToolMissingError(MediaError):
    """Raised when a required external media executable is unavailable."""


class MediaProbe(BaseModel):
    duration_s: float
    fps: float
    width: int
    height: int
    video_codec: str | None = None
    audio_codec: str | None = None
    has_video: bool = True
    has_audio: bool = False


class SourceTimeline(BaseModel):
    duration_s: float
    visual_cuts: list[float] = Field(default_factory=list)
    silences: list[tuple[float, float]] = Field(default_factory=list)
    suggested_boundaries: list[tuple[float, float]] = Field(default_factory=list)
    audio_offset_ms: int = 0


_ASPECT_RATIO_DIMENSIONS: dict[str, tuple[int, int]] = {
    "16:9": (1920, 1080),
    "9:16": (1080, 1920),
    "1:1": (1080, 1080),
    "4:3": (1440, 1080),
    "3:4": (1080, 1440),
    "21:9": (1920, 824),
}


def dimensions_for_aspect_ratio(aspect_ratio: str) -> tuple[int, int]:
    """Return even target ``(width, height)`` canvas dimensions for an aspect ratio."""
    key = (aspect_ratio or "16:9").strip()
    if key in _ASPECT_RATIO_DIMENSIONS:
        return _ASPECT_RATIO_DIMENSIONS[key]
    if ":" in key:
        parts = key.split(":", 1)
        try:
            rw, rh = float(parts[0]), float(parts[1])
            if rw > 0.0 and rh > 0.0:
                if rw >= rh:
                    w = 1920
                    h = max(2, int(round(1920.0 * rh / rw)) // 2 * 2)
                else:
                    h = 1920
                    w = max(2, int(round(1920.0 * rw / rh)) // 2 * 2)
                return (w, h)
        except ValueError:
            pass
    return (1920, 1080)


# ---------------------------------------------------------------------------
# Internal Helpers: Logging, Tool Discovery, Path Resolution, Subprocess
# ---------------------------------------------------------------------------

_FALLBACK_BIN_DIRS: tuple[Path, ...] = (
    Path("/opt/homebrew/bin"),
    Path("/usr/local/bin"),
)

_REPO_VENV_BIN: Path = Path(__file__).resolve().parent / ".venv" / "bin"


def _emit_log(log_cb: Callable[[str], None] | None, message: str) -> None:
    if log_cb is not None and message:
        try:
            log_cb(message)
        except Exception:
            pass


def _find_binary(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    for directory in _FALLBACK_BIN_DIRS:
        candidate = directory / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def _resolve_yt_dlp_cmd() -> list[str]:
    """Resolve yt-dlp without requiring it to be globally on PATH.

    Resolution order:
    1. ``shutil.which("yt-dlp")``
    2. ``Path(sys.executable).with_name("yt-dlp")`` (active venv)
    3. ``<repo>/.venv/bin/yt-dlp`` (project venv)
    4. ``[sys.executable, "-m", "yt_dlp"]`` (module fallback)
    """
    on_path = shutil.which("yt-dlp")
    if on_path:
        return [on_path]

    venv_sibling = Path(sys.executable).with_name("yt-dlp")
    if venv_sibling.is_file():
        return [str(venv_sibling)]

    repo_venv = _REPO_VENV_BIN / "yt-dlp"
    if repo_venv.is_file():
        return [str(repo_venv)]

    if importlib.util.find_spec("yt_dlp") is not None:
        return [sys.executable, "-m", "yt_dlp"]

    raise ToolMissingError(
        "Required tool 'yt-dlp' was not found on PATH or inside the active Python "
        "environment. Install it in `.venv` via `pip install yt-dlp`."
    )


def _require_tool(name: str) -> str:
    found = _find_binary(name)
    if not found:
        raise ToolMissingError(
            f"Required tool '{name}' not found. Install FFmpeg (e.g. `brew install ffmpeg`) "
            f"and ensure '{name}' is accessible."
        )
    return found


def check_media_tools() -> dict[str, str | None]:
    """Return resolved executable paths (or None) for ffmpeg, ffprobe, ffplay, yt-dlp."""
    yt_dlp_resolved: str | None
    try:
        yt_dlp_cmd = _resolve_yt_dlp_cmd()
        yt_dlp_resolved = " ".join(yt_dlp_cmd)
    except ToolMissingError:
        yt_dlp_resolved = None

    return {
        "ffmpeg": _find_binary("ffmpeg"),
        "ffprobe": _find_binary("ffprobe"),
        "ffplay": _find_binary("ffplay"),
        "yt-dlp": yt_dlp_resolved,
    }


def _resolve_project_path(
    rel_or_abs: str | Path | None, project_dir: Path
) -> Path | None:
    """Resolve a stored project-relative or absolute path against project_dir."""
    if rel_or_abs is None:
        return None
    raw = str(rel_or_abs).strip()
    if not raw:
        return None
    candidate = Path(raw).expanduser()
    if candidate.is_absolute():
        return candidate

    under_project = project_dir / candidate
    if under_project.exists():
        return under_project

    # Fallback if caller stored a path already rooted at repo/cwd (e.g. projects/<slug>/...)
    if candidate.exists():
        return candidate.resolve()

    return under_project


def _escape_concat_path(path: Path) -> str:
    """Escape a filesystem path for use inside single quotes in FFmpeg concat lists."""
    return str(path.resolve()).replace("'", "'\\''")


def _safe_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text or text.upper() == "N/A":
        return default
    try:
        return float(text)
    except ValueError:
        return default


def _parse_fps(rate_str: Any) -> float:
    if rate_str is None:
        return 0.0
    text = str(rate_str).strip()
    if not text or text.upper() == "N/A" or text == "0/0":
        return 0.0
    try:
        if "/" in text:
            num_s, den_s = text.split("/", 1)
            num = float(num_s)
            den = float(den_s)
            if den == 0.0 or num <= 0.0:
                return 0.0
            return float(Fraction(int(round(num)), int(round(den)))) if (
                num.is_integer() and den.is_integer()
            ) else num / den
        val = float(text)
        return val if val > 0.0 else 0.0
    except (ValueError, ZeroDivisionError):
        return 0.0


async def _drain_stream(
    stream: asyncio.StreamReader | None,
    *,
    log_cb: Callable[[str], None] | None = None,
    emit_lines: bool = False,
    log_prefix: str = "",
) -> str:
    """Read an asyncio StreamReader in chunks without risking 64KB readline overflows."""
    if stream is None:
        return ""

    chunks: list[str] = []
    pending = ""
    while True:
        data = await stream.read(4096)
        if not data:
            break
        text = data.decode("utf-8", errors="replace")
        chunks.append(text)
        if emit_lines and log_cb is not None:
            pending += text.replace("\r", "\n")
            while "\n" in pending:
                line, pending = pending.split("\n", 1)
                cleaned = line.strip()
                if cleaned:
                    _emit_log(log_cb, f"{log_prefix}{cleaned}")

    if emit_lines and log_cb is not None and pending.strip():
        _emit_log(log_cb, f"{log_prefix}{pending.strip()}")

    return "".join(chunks)


async def _run_cmd(
    cmd: Sequence[str],
    *,
    log_cb: Callable[[str], None] | None = None,
    stream_stdout: bool = False,
    stream_stderr: bool = False,
    log_prefix: str = "",
) -> tuple[str, str]:
    """Execute a subprocess safely via create_subprocess_exec and check exit status."""
    cmd_list = [str(part) for part in cmd]
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd_list,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except FileNotFoundError as exc:
        raise ToolMissingError(
            f"Executable not found: {cmd_list[0]!r}"
        ) from exc
    except OSError as exc:
        raise MediaError(f"Failed to launch {cmd_list[0]!r}: {exc}") from exc

    stdout_text, stderr_text = await asyncio.gather(
        _drain_stream(
            proc.stdout,
            log_cb=log_cb,
            emit_lines=stream_stdout,
            log_prefix=log_prefix,
        ),
        _drain_stream(
            proc.stderr,
            log_cb=log_cb,
            emit_lines=stream_stderr,
            log_prefix=log_prefix,
        ),
    )
    returncode = await proc.wait()
    if returncode != 0:
        detail = (stderr_text.strip() or stdout_text.strip())[-1200:]
        raise MediaError(
            f"{Path(cmd_list[0]).name} failed (exit {returncode}): {detail}"
        )
    return stdout_text, stderr_text


def _cleanup_file(path: Path) -> None:
    try:
        if path.exists():
            path.unlink()
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Probing
# ---------------------------------------------------------------------------


async def _ffprobe_raw(path: Path) -> dict[str, Any]:
    target = Path(path)
    if not target.is_file():
        raise MediaError(f"Media file not found: {target}")

    ffprobe_bin = _require_tool("ffprobe")
    stdout, _ = await _run_cmd(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(target),
        ]
    )
    try:
        data = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise MediaError(f"Failed to parse ffprobe JSON for {target}: {exc}") from exc
    if not isinstance(data, dict):
        raise MediaError(f"Unexpected ffprobe output for {target}")
    return data


def _extract_streams(data: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    streams = data.get("streams") or []
    video_streams: list[dict[str, Any]] = []
    audio_streams: list[dict[str, Any]] = []
    for stream in streams:
        if not isinstance(stream, dict):
            continue
        codec_type = stream.get("codec_type")
        if codec_type == "video":
            disposition = stream.get("disposition") or {}
            # Ignore embedded cover art / thumbnails inside audio containers
            if disposition.get("attached_pic", 0) == 1:
                continue
            video_streams.append(stream)
        elif codec_type == "audio":
            audio_streams.append(stream)
    return video_streams, audio_streams


def _probe_from_raw(data: dict[str, Any], path: Path) -> MediaProbe:
    video_streams, audio_streams = _extract_streams(data)
    if not video_streams and not audio_streams:
        raise MediaError(f"No valid audio or video streams found in {path}")

    fmt = data.get("format") or {}
    primary_video = video_streams[0] if video_streams else None
    primary_audio = audio_streams[0] if audio_streams else None

    has_video = primary_video is not None
    has_audio = primary_audio is not None

    width = int(primary_video.get("width") or 0) if primary_video else 0
    height = int(primary_video.get("height") or 0) if primary_video else 0
    video_codec = (
        str(primary_video.get("codec_name"))
        if primary_video and primary_video.get("codec_name")
        else None
    )
    audio_codec = (
        str(primary_audio.get("codec_name"))
        if primary_audio and primary_audio.get("codec_name")
        else None
    )

    fps = 0.0
    if primary_video is not None:
        avg_fps = _parse_fps(primary_video.get("avg_frame_rate"))
        r_fps = _parse_fps(primary_video.get("r_frame_rate"))
        if 0.0 < avg_fps <= 240.0:
            fps = round(avg_fps, 4)
        elif 0.0 < r_fps <= 240.0:
            fps = round(r_fps, 4)
        elif avg_fps > 0.0:
            fps = round(avg_fps, 4)
        elif r_fps > 0.0:
            fps = round(r_fps, 4)

    duration_s = _safe_float(fmt.get("duration"), 0.0)
    if duration_s <= 0.0 and primary_video is not None:
        duration_s = _safe_float(primary_video.get("duration"), 0.0)
    if duration_s <= 0.0 and primary_audio is not None:
        duration_s = _safe_float(primary_audio.get("duration"), 0.0)
    if duration_s <= 0.0 and primary_video is not None and fps > 0.0:
        nb_frames = _safe_float(primary_video.get("nb_frames"), 0.0)
        if nb_frames > 0.0:
            duration_s = nb_frames / fps

    return MediaProbe(
        duration_s=round(max(0.0, duration_s), 6),
        fps=fps if has_video else 0.0,
        width=width if has_video else 0,
        height=height if has_video else 0,
        video_codec=video_codec,
        audio_codec=audio_codec,
        has_video=has_video,
        has_audio=has_audio,
    )


_HMS_DURATION_RE = re.compile(r"^(\d+):(\d+):(\d+(?:\.\d+)?)$")


def _parse_tag_duration(value: Any) -> float:
    if not value:
        return 0.0
    m = _HMS_DURATION_RE.match(str(value).strip())
    if not m:
        return 0.0
    hours, mins, secs = int(m.group(1)), int(m.group(2)), float(m.group(3))
    return hours * 3600.0 + mins * 60.0 + secs


async def _probe_video_duration_s(
    path: Path,
    raw: dict[str, Any],
    probe: MediaProbe,
) -> float:
    """Return authoritative video-stream duration (never inflated by a longer audio track)."""
    v_streams, _ = _extract_streams(raw)
    if not v_streams:
        return 0.0
    v0 = v_streams[0]

    stream_dur = _safe_float(v0.get("duration"), 0.0)
    if stream_dur > 0.0:
        return stream_dur

    tags = v0.get("tags") or {}
    for key in ("DURATION", "duration", "DURATION-eng"):
        tag_dur = _parse_tag_duration(tags.get(key))
        if tag_dur > 0.0:
            return tag_dur

    nb_frames = _safe_float(v0.get("nb_frames"), 0.0)
    if nb_frames > 0.0 and probe.fps > 0.0:
        return nb_frames / probe.fps

    # Fallback for containers (e.g. MKV/WebM) omitting stream duration & nb_frames in headers
    if probe.fps > 0.0:
        ffprobe_bin = _require_tool("ffprobe")
        try:
            stdout, _ = await _run_cmd(
                [
                    ffprobe_bin,
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-count_packets",
                    "-show_entries",
                    "stream=nb_read_packets",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(path),
                ]
            )
            pkt_count = _safe_float(stdout.strip(), 0.0)
            if pkt_count > 0.0:
                return pkt_count / probe.fps
        except MediaError:
            pass

    return probe.duration_s


async def probe_media(path: Path) -> MediaProbe:
    """Inspect a video or audio file via ffprobe and return a MediaProbe model."""
    target = Path(path)
    data = await _ffprobe_raw(target)
    return _probe_from_raw(data, target)


# ---------------------------------------------------------------------------
# Audio Extraction (Untouched AAC Copy or Lossless ALAC)
# ---------------------------------------------------------------------------


async def extract_original_audio(
    source_video: Path,
    output_audio: Path,
    log_cb: Callable[[str], None] | None = None,
) -> Path:
    """Extract untouched original audio into ``output_audio`` (`.m4a`).

    - Probes both video and audio stream ``start_time``. If
      ``abs(audio_start - video_start) > 0.015s`` (e.g. YouTube DASH or trimmed
      MOV A/V offset), compensates via ``adelay``/``atrim`` into lossless ALAC
      so ``original_audio.m4a`` always starts at exact video ``t=0.000s``.
    - Otherwise, if source audio codec is ``aac``: stream-copy bit-for-bit
      (``-c:a copy``).
    - If source audio codec is non-AAC (e.g. ``opus``, ``vorbis``, ``pcm_*``,
      ``flac``, ``mp3``): transcode mathematically losslessly to ALAC
      (``-c:a alac``) inside the M4A container.
    """
    src = Path(source_video)
    dst = Path(output_audio)
    raw = await _ffprobe_raw(src)
    probe = _probe_from_raw(raw, src)
    if not probe.has_audio:
        raise MediaError(f"Source media contains no audio stream: {src}")

    v_streams, a_streams = _extract_streams(raw)
    av_delta_s = 0.0
    if v_streams and a_streams:
        v_start = _safe_float(v_streams[0].get("start_time"), 0.0)
        a_start = _safe_float(a_streams[0].get("start_time"), 0.0)
        av_delta_s = a_start - v_start

    ffmpeg_bin = _require_tool("ffmpeg")
    dst.parent.mkdir(parents=True, exist_ok=True)
    suffix = dst.suffix or ".m4a"
    tmp_dst = dst.with_name(f".{dst.stem}.{os.getpid()}.tmp{suffix}")

    audio_codec = (probe.audio_codec or "").lower()
    filter_args: list[str] = []
    if abs(av_delta_s) > 0.015:
        if av_delta_s > 0.0:
            delay_ms = max(1, round(av_delta_s * 1000.0))
            af_expr = f"adelay={delay_ms}:all=1,asetpts=PTS-STARTPTS"
        else:
            trim_s = abs(av_delta_s)
            af_expr = f"atrim=start={trim_s:.6f},asetpts=PTS-STARTPTS"
        filter_args = ["-af", af_expr]
        codec_args = ["-c:a", "alac"]
        _emit_log(
            log_cb,
            f"Compensating source A/V start_time offset ({av_delta_s:+.3f}s) "
            f"losslessly as ALAC -> {dst.name}",
        )
    elif audio_codec == "aac":
        codec_args = ["-c:a", "copy"]
        _emit_log(
            log_cb,
            f"Extracting untouched original AAC audio (bit-for-bit copy) -> {dst.name}",
        )
    else:
        codec_args = ["-c:a", "alac"]
        _emit_log(
            log_cb,
            f"Source audio codec is '{audio_codec or 'unknown'}'; extracting losslessly "
            f"as ALAC into M4A -> {dst.name}",
        )

    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-map",
        "0:a:0",
        "-vn",
        "-sn",
        "-dn",
        *filter_args,
        *codec_args,
        "-movflags",
        "+faststart",
        str(tmp_dst),
    ]
    try:
        await _run_cmd(cmd, log_cb=log_cb)
        verified = await probe_media(tmp_dst)
        if not verified.has_audio or verified.has_video or verified.duration_s <= 0.0:
            raise MediaError(
                f"Extracted audio verification failed for {dst}: {verified.model_dump()}"
            )
        os.replace(tmp_dst, dst)
    except Exception:
        _cleanup_file(tmp_dst)
        raise

    _emit_log(
        log_cb,
        f"Original audio ready: {dst.name} ({verified.audio_codec}, {verified.duration_s:.2f}s)",
    )
    return dst


# ---------------------------------------------------------------------------
# Source Timeline Analysis, Cut/Silence Alignment & Per-Scene Audio Slicing
# ---------------------------------------------------------------------------

_SCENE_PTS_RE = re.compile(r"pts_time:([0-9]+(?:\.[0-9]+)?)")
_SILENCE_START_RE = re.compile(r"silence_start:\s*([0-9]+(?:\.[0-9]+)?)")
_SILENCE_END_RE = re.compile(r"silence_end:\s*([0-9]+(?:\.[0-9]+)?)")


def suggest_cut_aligned_boundaries(
    duration_s: float,
    visual_cuts: list[float],
    silences: list[tuple[float, float]],
    max_scene_s: float = 15.0,
    min_scene_s: float = 4.0,
) -> list[tuple[float, float]]:
    """Segment ``[0.0, duration_s]`` into contiguous beat-locked windows.

    Strongly prefers boundaries where a visual cut coincides with an audio
    silence gap, followed by silence midpoints, followed by standalone visual
    cuts, so scene boundaries avoid slicing mid-dialogue while summing to exact
    ``round(duration_s, 3)``.
    """
    total = round(float(duration_s), 3)
    if total <= 0.0:
        return []

    max_len = max(1.0, float(max_scene_s))
    min_len = max(0.5, min(float(min_scene_s), max_len))

    if total <= max_len + 1e-6:
        return [(0.0, total)]

    # Normalize and clamp cuts & silences
    clean_cuts = sorted(
        {round(float(c), 3) for c in visual_cuts if 0.25 < float(c) < total - 0.25}
    )
    clean_silences: list[tuple[float, float]] = []
    for s0, s1 in silences:
        a = max(0.0, min(total, float(s0)))
        b = max(0.0, min(total, float(s1)))
        if b > a + 0.05:
            clean_silences.append((round(a, 3), round(b, 3)))
    clean_silences.sort()

    # Build scored candidate split timestamps
    candidates: list[tuple[float, float]] = []
    used_cuts: set[float] = set()

    for s0, s1 in clean_silences:
        sil_dur = s1 - s0
        sil_bonus = min(sil_dur, 2.0) * 3.0
        mid = round((s0 + s1) / 2.0, 3)
        if 0.25 < mid < total - 0.25:
            candidates.append((mid, 12.0 + sil_bonus))
        # Visual cuts falling inside or right next to a silence gap are ideal boundaries
        for c in clean_cuts:
            if s0 - 0.35 <= c <= s1 + 0.35:
                snap_ts = round(min(max(c, s0), s1), 3)
                if 0.25 < snap_ts < total - 0.25:
                    candidates.append((snap_ts, 26.0 + sil_bonus))
                used_cuts.add(c)

    for c in clean_cuts:
        if c not in used_cuts:
            candidates.append((c, 6.0))

    boundaries: list[tuple[float, float]] = []
    cur = 0.0
    while total - cur > max_len + 1e-6:
        rem = total - cur
        n_chunks = max(2, math.ceil(rem / max_len))
        ideal = cur + (rem / n_chunks)

        lo = cur + min_len
        hi = min(cur + max_len, total - min_len)
        if hi < lo:
            hi = min(cur + max_len, total - 0.5)
            lo = min(lo, hi)

        window_cands = [(ts, score) for ts, score in candidates if lo <= ts <= hi]
        if window_cands:
            chosen = max(
                window_cands,
                key=lambda item: item[1] - abs(item[0] - ideal) * 1.15,
            )[0]
        else:
            chosen = min(max(ideal, lo), hi)

        chosen = round(chosen, 3)
        if chosen <= cur + 0.1:
            chosen = round(min(cur + max_len, total), 3)
        boundaries.append((round(cur, 3), chosen))
        cur = chosen
        if cur >= total - 1e-6:
            break

    if cur < total - 1e-6:
        boundaries.append((round(cur, 3), total))

    # Merge or rebalance any undersized final sliver (< min_len) so tiny tails
    # (e.g. 0.246s overhang slivers) are never emitted as standalone scenes.
    if len(boundaries) >= 2:
        last_start, last_end = boundaries[-1]
        last_dur = round(last_end - last_start, 3)
        if last_dur < min_len - 1e-3:
            prev_start, _ = boundaries[-2]
            combined_dur = round(total - prev_start, 3)
            if combined_dur <= max_len + 1e-3:
                boundaries[-2] = (prev_start, total)
                boundaries.pop()
            else:
                rebal_lo = prev_start + min_len
                rebal_hi = min(prev_start + max_len, total - min_len)
                if rebal_hi < rebal_lo:
                    mid_split = round((prev_start + total) / 2.0, 3)
                else:
                    ideal_split = (prev_start + total) / 2.0
                    rebal_cands = [
                        (ts, score)
                        for ts, score in candidates
                        if rebal_lo <= ts <= rebal_hi
                    ]
                    if rebal_cands:
                        mid_split = round(
                            max(
                                rebal_cands,
                                key=lambda item: item[1] - abs(item[0] - ideal_split) * 1.15,
                            )[0],
                            3,
                        )
                    else:
                        mid_split = round(min(max(ideal_split, rebal_lo), rebal_hi), 3)
                boundaries[-2] = (prev_start, mid_split)
                boundaries[-1] = (mid_split, total)

    # Guarantee exact contiguous end-to-end alignment
    if boundaries:
        boundaries[0] = (0.0, boundaries[0][1])
        boundaries[-1] = (boundaries[-1][0], total)

    return boundaries


async def analyze_source_timeline(
    source_video: Path,
    original_audio: Path | None = None,
    max_scene_s: float = 15.0,
    min_scene_s: float = 4.0,
    audio_offset_ms: int = 0,
    log_cb: Callable[[str], None] | None = None,
) -> SourceTimeline:
    """Detect visual scene cuts (rebased to first video frame PTS 0.0) and audio
    silence gaps (shifted into the ``audio_offset_ms`` program clock) and compute
    optimal cut/silence-aligned ``suggested_boundaries`` targeting one
    authoritative endpoint with zero undersized tail slivers.
    """
    src_video = Path(source_video)
    video_raw = await _ffprobe_raw(src_video)
    video_probe = _probe_from_raw(video_raw, src_video)
    if not video_probe.has_video:
        raise MediaError(f"Source video has no video stream for timeline analysis: {src_video}")

    video_dur = await _probe_video_duration_s(src_video, video_raw, video_probe)
    audio_src: Path | None = None
    if original_audio is not None and Path(original_audio).is_file():
        audio_src = Path(original_audio)
    elif video_probe.has_audio:
        audio_src = src_video

    offset_s = float(audio_offset_ms) / 1000.0
    if audio_src is not None:
        audio_probe = await probe_media(audio_src)
        base_audio_dur = audio_probe.duration_s if audio_probe.duration_s > 0.0 else video_dur
        min_floor = min(base_audio_dur, 1.0) if base_audio_dur > 0.0 else 0.1
        duration_s = max(min_floor, round(base_audio_dur + offset_s, 3))
    else:
        duration_s = round(video_dur if video_dur > 0.0 else video_probe.duration_s, 3)

    ffmpeg_bin = _require_tool("ffmpeg")
    _emit_log(
        log_cb,
        f"Analyzing source timeline ({src_video.name}, effective={duration_s:.2f}s, "
        f"audio_offset={audio_offset_ms:+d}ms) for visual cuts & silence gaps...",
    )

    async def _detect_cuts() -> list[float]:
        # Rebase frame PTS to first decoded video frame (0.0) via setpts=PTS-STARTPTS
        _, stderr = await _run_cmd(
            [
                ffmpeg_bin,
                "-hide_banner",
                "-i",
                str(src_video),
                "-vf",
                "setpts=PTS-STARTPTS,select='gt(scene,0.32)',showinfo",
                "-an",
                "-f",
                "null",
                "-",
            ]
        )
        raw_cuts = [float(m) for m in _SCENE_PTS_RE.findall(stderr)]
        deduped: list[float] = []
        for ts in sorted(raw_cuts):
            if 0.1 < ts < duration_s - 0.1:
                if not deduped or ts - deduped[-1] >= 0.15:
                    deduped.append(round(ts, 3))
        return deduped

    async def _detect_silences() -> list[tuple[float, float]]:
        if audio_src is None:
            return []
        _, stderr = await _run_cmd(
            [
                ffmpeg_bin,
                "-hide_banner",
                "-i",
                str(audio_src),
                "-vn",
                "-af",
                "silencedetect=noise=-32dB:d=0.25",
                "-f",
                "null",
                "-",
            ]
        )
        raw_intervals: list[tuple[float, float]] = []
        open_start: float | None = None
        for line in stderr.splitlines():
            m_start = _SILENCE_START_RE.search(line)
            if m_start:
                open_start = float(m_start.group(1))
                continue
            m_end = _SILENCE_END_RE.search(line)
            if m_end:
                end_val = float(m_end.group(1))
                start_val = open_start if open_start is not None else 0.0
                if end_val > start_val:
                    raw_intervals.append((start_val, end_val))
                open_start = None
        if open_start is not None:
            raw_end = max(open_start, duration_s - offset_s)
            if raw_end > open_start + 0.05:
                raw_intervals.append((open_start, raw_end))

        # Transform detected silences into the shifted program clock (+offset_s)
        shifted: list[tuple[float, float]] = []
        if offset_s > 0.05:
            shifted.append((0.0, round(min(offset_s, duration_s), 3)))
        for s0, s1 in raw_intervals:
            a = max(0.0, min(duration_s, s0 + offset_s))
            b = max(0.0, min(duration_s, s1 + offset_s))
            if b > a + 0.05:
                shifted.append((round(a, 3), round(b, 3)))

        # Merge adjacent/overlapping silence intervals cleanly
        shifted.sort()
        merged: list[tuple[float, float]] = []
        for a, b in shifted:
            if merged and a <= merged[-1][1] + 0.02:
                merged[-1] = (merged[-1][0], max(merged[-1][1], b))
            else:
                merged.append((a, b))
        return merged

    visual_cuts, silences = await asyncio.gather(_detect_cuts(), _detect_silences())
    suggested = suggest_cut_aligned_boundaries(
        duration_s=duration_s,
        visual_cuts=visual_cuts,
        silences=silences,
        max_scene_s=max_scene_s,
        min_scene_s=min_scene_s,
    )

    _emit_log(
        log_cb,
        f"Timeline analysis complete: {len(visual_cuts)} visual cuts, "
        f"{len(silences)} shifted silence gaps -> {len(suggested)} aligned scene windows.",
    )
    return SourceTimeline(
        duration_s=round(duration_s, 3),
        visual_cuts=visual_cuts,
        silences=silences,
        suggested_boundaries=suggested,
        audio_offset_ms=int(audio_offset_ms),
    )


def check_scene_boundary_alignment(
    scenes: list[SceneSpec],
    timeline: SourceTimeline,
) -> dict[str, Any]:
    """Audit storyboard scene continuity and boundaries against detected silences,
    cuts, and authoritative timeline duration.

    Distinguishes ``status="aligned"``, ``status="misaligned"``, and
    ``status="unknown"`` (when the timeline has no detected visual cuts or
    silences) so empty timelines are never falsely reported as verified-aligned.
    """
    ordered = sorted(scenes, key=lambda s: s.scene_number)
    unaligned_boundaries: list[dict[str, Any]] = []
    continuity_errors: list[dict[str, Any]] = []
    warnings: list[str] = []

    if not ordered:
        return {
            "status": "misaligned",
            "aligned": False,
            "boundaries_checked": 0,
            "aligned_count": 0,
            "unaligned_boundaries": [],
            "continuity_errors": [{"reason": "no scenes defined"}],
            "total_scene_duration_s": 0.0,
            "timeline_duration_s": round(timeline.duration_s, 3),
            "end_overhang_s": round(-timeline.duration_s, 3),
            "warnings": ["No scenes defined."],
        }

    # Explicit continuity checks: start at 0.0 and zero gaps/overlaps between scenes
    if ordered[0].start_s > 0.05:
        err = {
            "scene_number": ordered[0].scene_number,
            "expected_start_s": 0.0,
            "actual_start_s": round(float(ordered[0].start_s), 3),
            "delta_s": round(float(ordered[0].start_s), 3),
            "reason": f"Scene {ordered[0].scene_number:02d} starts at {ordered[0].start_s:.3f}s instead of 0.000s",
        }
        continuity_errors.append(err)
        warnings.append(err["reason"])

    for prev_s, curr_s in zip(ordered, ordered[1:], strict=False):
        gap = round(float(curr_s.start_s) - float(prev_s.end_s), 3)
        if abs(gap) > 0.05:
            kind = "gap" if gap > 0.0 else "overlap"
            err = {
                "prev_scene": prev_s.scene_number,
                "scene_number": curr_s.scene_number,
                "prev_end_s": round(float(prev_s.end_s), 3),
                "curr_start_s": round(float(curr_s.start_s), 3),
                "delta_s": gap,
                "reason": (
                    f"Timeline {kind} of {abs(gap):.3f}s between "
                    f"Scene {prev_s.scene_number:02d} ({prev_s.end_s:.2f}s) and "
                    f"Scene {curr_s.scene_number:02d} ({curr_s.start_s:.2f}s)"
                ),
            }
            continuity_errors.append(err)
            warnings.append(err["reason"])

    has_cues = bool(timeline.silences or timeline.visual_cuts)
    tolerance_s = 0.25
    cut_tolerance_s = 0.35
    for scene in ordered[:-1]:
        boundary = round(float(scene.end_s), 3)
        in_silence = any(
            (s0 - tolerance_s) <= boundary <= (s1 + tolerance_s)
            for s0, s1 in timeline.silences
        )
        nearest_silence_s: float | None = None
        nearest_silence_dist: float | None = None
        if timeline.silences:
            best_sil = min(
                timeline.silences,
                key=lambda iv: 0.0
                if iv[0] <= boundary <= iv[1]
                else min(abs(boundary - iv[0]), abs(boundary - iv[1])),
            )
            nearest_silence_s = round((best_sil[0] + best_sil[1]) / 2.0, 3)
            nearest_silence_dist = (
                0.0
                if best_sil[0] <= boundary <= best_sil[1]
                else min(abs(boundary - best_sil[0]), abs(boundary - best_sil[1]))
            )

        nearest_cut_s: float | None = None
        nearest_cut_dist: float | None = None
        if timeline.visual_cuts:
            best_cut = min(timeline.visual_cuts, key=lambda c: abs(c - boundary))
            nearest_cut_s = round(best_cut, 3)
            nearest_cut_dist = abs(best_cut - boundary)

        # In continuous loud musical sections (no silence within 3s), snapping to a
        # real visual cut is the optimal boundary; otherwise require a silence gap.
        cut_aligned_during_music = (
            nearest_cut_dist is not None
            and nearest_cut_dist <= cut_tolerance_s
            and (nearest_silence_dist is None or nearest_silence_dist > 3.0)
        )

        if has_cues and not (in_silence or cut_aligned_during_music):
            entry = {
                "scene_number": scene.scene_number,
                "boundary_s": boundary,
                "nearest_silence_s": nearest_silence_s,
                "nearest_cut_s": nearest_cut_s,
                "reason": "boundary lands inside active audio/dialogue",
            }
            unaligned_boundaries.append(entry)
            warnings.append(
                f"Scene {scene.scene_number:02d} end ({boundary:.2f}s) cuts inside active "
                f"dialogue/audio (nearest silence: {nearest_silence_s}s, nearest cut: {nearest_cut_s}s)."
            )

    total_scene_duration_s = round(sum(s.duration_s for s in ordered), 3)
    end_overhang_s = round(total_scene_duration_s - timeline.duration_s, 3)
    last_end_delta_s = round(float(ordered[-1].end_s) - timeline.duration_s, 3)
    if abs(end_overhang_s) > 0.15:
        warnings.append(
            f"Total scene duration ({total_scene_duration_s:.3f}s) differs from source "
            f"timeline ({timeline.duration_s:.3f}s) by {end_overhang_s:+.3f}s."
        )
    elif abs(last_end_delta_s) > 0.15:
        warnings.append(
            f"Final scene end ({ordered[-1].end_s:.3f}s) differs from source "
            f"timeline ({timeline.duration_s:.3f}s) by {last_end_delta_s:+.3f}s."
        )

    boundaries_checked = max(0, len(ordered) - 1)
    has_timing_issue = (
        bool(continuity_errors)
        or bool(unaligned_boundaries)
        or abs(end_overhang_s) > 0.15
        or abs(last_end_delta_s) > 0.15
    )

    if has_timing_issue:
        status = "misaligned"
        aligned = False
    elif not has_cues:
        status = "unknown"
        aligned = False
        warnings.append(
            "No visual cuts or silence cues detected in timeline; boundary alignment is unknown."
        )
    else:
        status = "aligned"
        aligned = True

    return {
        "status": status,
        "aligned": aligned,
        "boundaries_checked": boundaries_checked,
        "aligned_count": boundaries_checked - len(unaligned_boundaries),
        "unaligned_boundaries": unaligned_boundaries,
        "continuity_errors": continuity_errors,
        "total_scene_duration_s": total_scene_duration_s,
        "timeline_duration_s": round(timeline.duration_s, 3),
        "end_overhang_s": end_overhang_s,
        "warnings": warnings,
    }


def _build_audio_slice_input_and_filter(
    audio_path: Path,
    start_s: float,
    duration_s: float,
    audio_offset_ms: int = 0,
) -> tuple[list[str], str]:
    """Return ``(input_args, af_expr)`` for sample-accurate audio slicing with offset.

    Sign convention for ``audio_offset_ms``:
    - Positive ``+N ms`` delays audio relative to video (audio plays later).
    - Negative ``-N ms`` advances audio relative to video (audio plays earlier).
    """
    offset_s = float(audio_offset_ms) / 1000.0
    src_start = float(start_s) - offset_s
    target_dur = float(duration_s)

    if src_start < 0.0:
        lead_s = -src_start
        lead_ms = max(1, round(lead_s * 1000.0))
        take_dur = max(0.0, target_dur - lead_s)
        input_args = ["-i", str(audio_path)]
        if take_dur <= 0.0:
            af_expr = (
                f"volume=0,atrim=0:{target_dur:.6f},apad=whole_dur={target_dur:.6f},"
                f"atrim=0:{target_dur:.6f},asetpts=PTS-STARTPTS"
            )
        else:
            af_expr = (
                f"atrim=start=0:duration={take_dur:.6f},asetpts=PTS-STARTPTS,"
                f"adelay={lead_ms}:all=1,apad=whole_dur={target_dur:.6f},"
                f"atrim=0:{target_dur:.6f},asetpts=PTS-STARTPTS"
            )
        return input_args, af_expr

    coarse_ss = max(0.0, src_start - 1.0)
    fine_ss = max(0.0, src_start - coarse_ss)
    input_args = (
        ["-ss", f"{coarse_ss:.3f}", "-i", str(audio_path)]
        if coarse_ss > 0.0
        else ["-i", str(audio_path)]
    )
    af_expr = (
        f"atrim=start={fine_ss:.6f}:duration={target_dur:.6f},asetpts=PTS-STARTPTS,"
        f"apad=whole_dur={target_dur:.6f},atrim=0:{target_dur:.6f},asetpts=PTS-STARTPTS"
    )
    return input_args, af_expr


async def extract_scene_audio_slice(
    original_audio: Path,
    start_s: float,
    duration_s: float,
    output_path: Path,
    audio_offset_ms: int = 0,
    log_cb: Callable[[str], None] | None = None,
) -> Path:
    """Extract a sample-accurate ``[start_s, start_s + duration_s]`` M4A audio slice
    (e.g. ``work/scene_audio/scene_XX.m4a``) for live audio-conditioned video models.
    """
    src = Path(original_audio)
    dst = Path(output_path)
    if not src.is_file():
        raise MediaError(f"Original audio file not found for slicing: {src}")
    if start_s < 0.0:
        raise MediaError(f"Audio slice start_s must be >= 0, got {start_s}")
    if duration_s <= 0.0:
        raise MediaError(f"Audio slice duration_s must be > 0, got {duration_s}")

    ffmpeg_bin = _require_tool("ffmpeg")
    dst.parent.mkdir(parents=True, exist_ok=True)
    suffix = dst.suffix or ".m4a"
    tmp_dst = dst.with_name(f".{dst.stem}.{os.getpid()}.tmp{suffix}")

    in_args, af_expr = _build_audio_slice_input_and_filter(
        src, start_s=start_s, duration_s=duration_s, audio_offset_ms=audio_offset_ms
    )
    _emit_log(
        log_cb,
        f"Extracting audio slice {start_s:.2f}s..{start_s + duration_s:.2f}s "
        f"(offset={audio_offset_ms:+d}ms) -> {dst.name}",
    )

    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        *in_args,
        "-map",
        "0:a:0",
        "-vn",
        "-sn",
        "-dn",
        "-af",
        af_expr,
        "-c:a",
        "aac",
        "-b:a",
        "256k",
        "-avoid_negative_ts",
        "make_zero",
        "-movflags",
        "+faststart",
        str(tmp_dst),
    ]
    try:
        await _run_cmd(cmd, log_cb=log_cb)
        verified = await probe_media(tmp_dst)
        if not verified.has_audio or verified.duration_s <= 0.0:
            raise MediaError(f"Extracted audio slice verification failed: {dst}")
        os.replace(tmp_dst, dst)
    except Exception:
        _cleanup_file(tmp_dst)
        raise

    return dst


# ---------------------------------------------------------------------------
# Source Ingest (YouTube / HTTP URL via yt-dlp OR Local Video File)
# ---------------------------------------------------------------------------


async def _remux_to_mp4(
    src: Path,
    dst: Path,
    log_cb: Callable[[str], None] | None = None,
) -> Path:
    """Copy or remux a local/downloaded video into an MP4 container at ``dst``."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.resolve() == dst.resolve():
        return dst

    tmp_dst = dst.with_name(f".{dst.stem}.{os.getpid()}.tmp.mp4")
    try:
        if src.suffix.lower() == ".mp4":
            _emit_log(log_cb, f"Copying MP4 source -> {dst.name}")
            await asyncio.to_thread(shutil.copy2, src, tmp_dst)
            os.replace(tmp_dst, dst)
            return dst

        ffmpeg_bin = _require_tool("ffmpeg")
        src_probe = await probe_media(src)
        # Prefer stream-copy remux first (preserving untouched AAC/video)
        audio_arg = (
            ["-c:a", "copy"]
            if (src_probe.audio_codec or "").lower() in {"aac", "alac", "mp3"}
            else ["-c:a", "alac"]
        )
        remux_cmd = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src),
            "-map",
            "0:v:0",
            *(["-map", "0:a:0"] if src_probe.has_audio else []),
            "-c:v",
            "copy",
            *(audio_arg if src_probe.has_audio else ["-an"]),
            "-movflags",
            "+faststart",
            str(tmp_dst),
        ]
        try:
            _emit_log(log_cb, f"Remuxing {src.name} into MP4 container -> {dst.name}")
            await _run_cmd(remux_cmd, log_cb=log_cb)
        except MediaError:
            _cleanup_file(tmp_dst)
            _emit_log(
                log_cb,
                f"Direct MP4 remux unsupported for {src.name}; transcoding video to H.264 "
                f"with lossless ALAC audio -> {dst.name}",
            )
            transcode_cmd = [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(src),
                "-map",
                "0:v:0",
                *(["-map", "0:a:0"] if src_probe.has_audio else []),
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                *(["-c:a", "alac"] if src_probe.has_audio else ["-an"]),
                "-movflags",
                "+faststart",
                str(tmp_dst),
            ]
            await _run_cmd(transcode_cmd, log_cb=log_cb)

        os.replace(tmp_dst, dst)
        return dst
    except Exception:
        _cleanup_file(tmp_dst)
        raise


def _find_downloaded_file(work_dir: Path, prefix: str) -> Path | None:
    preferred = work_dir / f"{prefix}.mp4"
    if preferred.is_file():
        return preferred
    candidates = [
        p
        for p in sorted(work_dir.glob(f"{prefix}.*"))
        if p.is_file()
        and p.suffix.lower() not in {".part", ".ytdl", ".tmp", ".temp"}
    ]
    if not candidates:
        return None
    # Prefer largest completed media file
    candidates.sort(key=lambda p: p.stat().st_size, reverse=True)
    return candidates[0]


async def ingest_source(
    source_url_or_path: str,
    project_dir: Path,
    log_cb: Callable[[str], None] | None = None,
    require_audio: bool = False,
) -> tuple[Path, Path | None, MediaProbe]:
    """Ingest a URL (via yt-dlp) or local video path into ``work/source.mp4``
    and extract untouched ``work/original_audio.m4a`` when audio is present.

    When ``require_audio=False`` (default) and the source video has no audio
    stream, audio extraction is skipped cleanly and ``original_audio_path`` is
    returned as ``None``.
    """
    source_spec = (source_url_or_path or "").strip()
    if not source_spec:
        raise MediaError("Source URL or local file path must not be empty.")

    proj_dir = Path(project_dir)
    work_dir = proj_dir / "work"
    work_dir.mkdir(parents=True, exist_ok=True)

    source_video = work_dir / "source.mp4"
    original_audio = work_dir / "original_audio.m4a"
    extracted_audio_path: Path | None = None
    is_url = source_spec.lower().startswith(("http://", "https://"))

    extracted_from_raw = False

    if is_url:
        yt_dlp_cmd = _resolve_yt_dlp_cmd()
        ffmpeg_bin = _require_tool("ffmpeg")
        dl_prefix = f"source_download_{os.getpid()}"
        for stale in work_dir.glob(f"{dl_prefix}.*"):
            _cleanup_file(stale)

        out_template = str(work_dir / f"{dl_prefix}.%(ext)s")
        cmd = [
            *yt_dlp_cmd,
            "--no-playlist",
            "--newline",
            "--force-overwrites",
            "--ffmpeg-location",
            str(Path(ffmpeg_bin).parent),
            "-f",
            "bestvideo[ext=mp4][vcodec^=avc1]+bestaudio[ext=m4a]"
            "/bestvideo[ext=mp4]+bestaudio[ext=m4a]"
            "/best[ext=mp4]/best",
            "--merge-output-format",
            "mp4",
            "-o",
            out_template,
            "--",
            source_spec,
        ]
        _emit_log(log_cb, f"Downloading source via yt-dlp: {source_spec}")
        try:
            await _run_cmd(
                cmd,
                log_cb=log_cb,
                stream_stdout=True,
                stream_stderr=True,
                log_prefix="[yt-dlp] ",
            )
            downloaded = _find_downloaded_file(work_dir, dl_prefix)
            if downloaded is None:
                raise MediaError(
                    f"yt-dlp completed but no output video file was found in {work_dir}"
                )

            if downloaded.suffix.lower() == ".mp4":
                os.replace(downloaded, source_video)
            else:
                dl_probe = await probe_media(downloaded)
                if dl_probe.has_audio:
                    await extract_original_audio(downloaded, original_audio, log_cb=log_cb)
                    extracted_audio_path = original_audio
                    extracted_from_raw = True
                await _remux_to_mp4(downloaded, source_video, log_cb=log_cb)
        finally:
            for leftover in work_dir.glob(f"{dl_prefix}.*"):
                _cleanup_file(leftover)
    else:
        local_path = Path(source_spec).expanduser()
        if not local_path.is_file():
            raise MediaError(f"Local source video file not found: {local_path}")

        local_probe = await probe_media(local_path)
        if not local_probe.has_video:
            raise MediaError(f"Local source file has no video stream: {local_path}")

        _emit_log(
            log_cb,
            f"Ingesting local source: {local_path} "
            f"({local_probe.width}x{local_probe.height}, {local_probe.fps:.2f} fps, "
            f"{local_probe.duration_s:.2f}s)",
        )
        if local_path.suffix.lower() != ".mp4" and local_probe.has_audio:
            # Extract untouched audio directly from source container first
            await extract_original_audio(local_path, original_audio, log_cb=log_cb)
            extracted_audio_path = original_audio
            extracted_from_raw = True
        await _remux_to_mp4(local_path, source_video, log_cb=log_cb)

    source_probe = await probe_media(source_video)
    if not extracted_from_raw:
        if source_probe.has_audio:
            await extract_original_audio(source_video, original_audio, log_cb=log_cb)
            extracted_audio_path = original_audio
        elif require_audio:
            raise MediaError(f"Source media contains no audio stream: {source_video}")
        else:
            _emit_log(
                log_cb,
                f"Source video ({source_video.name}) has no audio stream; "
                f"skipping original audio extraction.",
            )

    audio_note = extracted_audio_path.name if extracted_audio_path is not None else "no audio"
    _emit_log(
        log_cb,
        f"Ingest complete: {source_video.name} ({source_probe.width}x{source_probe.height}, "
        f"{source_probe.fps:.2f} fps, {source_probe.duration_s:.2f}s) + {audio_note}",
    )
    return source_video, extracted_audio_path, source_probe


# ---------------------------------------------------------------------------
# Scene Normalization (Zero AI Audio + Zero Drift)
# ---------------------------------------------------------------------------


async def normalize_scene_clip(
    clip_path: Path,
    output_path: Path,
    target_duration_s: float,
    target_fps: int,
    width: int = 1920,
    height: int = 1080,
    log_cb: Callable[[str], None] | None = None,
) -> Path:
    """Normalize a single generated scene clip for drift-free concatenation.

    Guarantees:
    - Exact ``width x height`` (default 1920x1080) with aspect-preserving letterbox/pillarbox
    - ``setsar=1``, ``yuv420p`` pixel format, H.264 video, timescale 90000
    - Exact constant frame rate ``target_fps`` and exact frame count matching ``target_duration_s``
    - Short clips padded with ``tpad=stop_mode=clone``; long clips cleanly trimmed
    - All audio streams unconditionally stripped (``-an``)
    """
    src = Path(clip_path)
    dst = Path(output_path)

    if target_duration_s <= 0.0:
        raise MediaError(f"target_duration_s must be > 0, got {target_duration_s}")
    if target_fps <= 0:
        raise MediaError(f"target_fps must be > 0, got {target_fps}")
    if width <= 0 or height <= 0:
        raise MediaError(f"Invalid target dimensions: {width}x{height}")

    clip_raw = await _ffprobe_raw(src)
    clip_probe = _probe_from_raw(clip_raw, src)
    if not clip_probe.has_video:
        raise MediaError(f"Scene clip contains no video stream: {src}")

    clip_video_dur = await _probe_video_duration_s(src, clip_raw, clip_probe)

    ffmpeg_bin = _require_tool("ffmpeg")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_name(f".{dst.stem}.{os.getpid()}.tmp.mp4")

    exact_frames = max(1, round(target_duration_s * target_fps))
    exact_duration_s = exact_frames / target_fps

    vf_parts = [
        f"scale={width}:{height}:force_original_aspect_ratio=decrease",
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black",
        "setsar=1",
        f"fps={target_fps}",
    ]
    # Compare against actual video-stream duration (never inflated by a longer audio track)
    if clip_video_dur < exact_duration_s + 0.25:
        pad_s = max(0.5, (exact_duration_s - clip_video_dur) + 1.0)
        vf_parts.append(f"tpad=stop_mode=clone:stop_duration={pad_s:.3f}")
    vf_parts.append("format=yuv420p")
    vf_chain = ",".join(vf_parts)

    _emit_log(
        log_cb,
        f"Normalizing {src.name} ({clip_probe.width}x{clip_probe.height}, "
        f"video={clip_video_dur:.2f}s) -> {dst.name} "
        f"({width}x{height}, {target_fps}fps, {exact_duration_s:.3f}s / {exact_frames}f, muted -an)",
    )

    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-map",
        "0:v:0",
        "-an",
        "-sn",
        "-dn",
        "-vf",
        vf_chain,
        "-r",
        str(target_fps),
        "-fps_mode",
        "cfr",
        "-frames:v",
        str(exact_frames),
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-bf",
        "0",
        "-g",
        str(max(1, target_fps * 2)),
        "-video_track_timescale",
        "90000",
        "-movflags",
        "+faststart",
        str(tmp_dst),
    ]

    try:
        await _run_cmd(cmd, log_cb=log_cb)
        out_raw = await _ffprobe_raw(tmp_dst)
        out_probe = _probe_from_raw(out_raw, tmp_dst)
        out_v_streams, _ = _extract_streams(out_raw)
        if not out_probe.has_video or not out_v_streams:
            raise MediaError(f"Normalized output has no video stream: {dst}")
        if out_probe.has_audio:
            raise MediaError(
                f"Invariant violation: normalized clip unexpectedly contains audio: {dst}"
            )
        if out_probe.width != width or out_probe.height != height:
            raise MediaError(
                f"Normalized clip resolution mismatch: got {out_probe.width}x{out_probe.height}, "
                f"expected {width}x{height}"
            )
        out_frames = int(_safe_float(out_v_streams[0].get("nb_frames"), 0.0))
        if out_frames <= 0 or abs(out_frames - exact_frames) > 1:
            raise MediaError(
                f"Normalized clip frame-count verification failed for {dst.name}: "
                f"got {out_frames} frames, expected {exact_frames} (±1)."
            )
        os.replace(tmp_dst, dst)
    except Exception:
        _cleanup_file(tmp_dst)
        raise

    return dst


# ---------------------------------------------------------------------------
# Stitching & Final Export (Concat + Untouched Original Audio Mux)
# ---------------------------------------------------------------------------


def _locate_original_audio(project: Project, project_dir: Path) -> Path | None:
    resolved = _resolve_project_path(project.original_audio_path, project_dir)
    if resolved is not None and resolved.is_file():
        return resolved
    canonical = project_dir / "work" / "original_audio.m4a"
    if canonical.is_file():
        return canonical
    return None


def _locate_source_video(project: Project, project_dir: Path) -> Path | None:
    resolved = _resolve_project_path(project.source_video_path, project_dir)
    if resolved is not None and resolved.is_file():
        return resolved
    canonical = project_dir / "work" / "source.mp4"
    if canonical.is_file():
        return canonical
    return None


def _select_scene_clip(
    scene: SceneSpec,
    project_dir: Path,
    use_finals_when_available: bool,
) -> tuple[Path | None, str | None]:
    """Return ``(clip_path, tier)`` where tier is ``'final'``, ``'draft'``, or None."""
    final_path = _resolve_project_path(scene.final_1080p_path, project_dir)
    draft_path = _resolve_project_path(scene.draft_480p_path, project_dir)

    if use_finals_when_available:
        if final_path is not None and final_path.is_file():
            return final_path, "final"
        if draft_path is not None and draft_path.is_file():
            return draft_path, "draft"
    else:
        if draft_path is not None and draft_path.is_file():
            return draft_path, "draft"
        if final_path is not None and final_path.is_file():
            return final_path, "final"
    return None, None


async def _normalize_scene_audio_wav(
    clip_path: Path,
    output_wav: Path,
    target_duration_s: float,
    has_audio: bool,
    sample_rate: int = 48000,
    log_cb: Callable[[str], None] | None = None,
) -> Path:
    """Create an exact-sample-count 48kHz stereo PCM WAV sidecar for native-AI-audio stitch.

    At 48kHz, every allowed FPS (8/12/16/24/30/60) divides 48000 evenly, so
    ``exact_samples = round(target_duration_s * 48000)`` matches the normalized
    video clip's exact frame duration with 0.000s error. Clips without an audio
    stream receive exact-duration silence so mixed sound/silent batches never fail.
    """
    ffmpeg_bin = _require_tool("ffmpeg")
    dst = Path(output_wav)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_name(f".{dst.stem}.{os.getpid()}.tmp.wav")

    exact_samples = max(1, round(target_duration_s * sample_rate))
    fade_s = 0.005

    if has_audio:
        af_parts = [
            f"aformat=sample_rates={sample_rate}:channel_layouts=stereo",
            f"aresample={sample_rate}:async=1:first_pts=0",
            f"apad=whole_len={exact_samples}",
            f"atrim=start_sample=0:end_sample={exact_samples}",
            "asetpts=PTS-STARTPTS",
        ]
        if target_duration_s >= 0.05:
            fade_out_st = max(0.0, target_duration_s - fade_s)
            af_parts.append(f"afade=t=in:st=0:d={fade_s:.4f}")
            af_parts.append(f"afade=t=out:st={fade_out_st:.6f}:d={fade_s:.4f}")
        cmd = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(clip_path),
            "-map",
            "0:a:0",
            "-vn",
            "-sn",
            "-dn",
            "-af",
            ",".join(af_parts),
            "-ar",
            str(sample_rate),
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            str(tmp_dst),
        ]
    else:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"anullsrc=channel_layout=stereo:sample_rate={sample_rate}",
            "-af",
            f"atrim=start_sample=0:end_sample={exact_samples},asetpts=PTS-STARTPTS",
            "-ar",
            str(sample_rate),
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            str(tmp_dst),
        ]

    try:
        await _run_cmd(cmd, log_cb=log_cb)
        if not tmp_dst.is_file() or tmp_dst.stat().st_size == 0:
            raise MediaError(f"Failed to build normalized audio WAV sidecar: {dst}")
        with wave.open(str(tmp_dst), "rb") as wf:
            actual_sr = wf.getframerate()
            actual_ch = wf.getnchannels()
            actual_samples = wf.getnframes()
        if actual_sr != sample_rate or actual_ch != 2 or actual_samples != exact_samples:
            raise MediaError(
                f"Normalized WAV verification failed for {dst.name}: "
                f"got {actual_samples} samples ({actual_sr}Hz/{actual_ch}ch), "
                f"expected {exact_samples} samples ({sample_rate}Hz/2ch)."
            )
        os.replace(tmp_dst, dst)
    except Exception:
        _cleanup_file(tmp_dst)
        raise

    return dst


async def stitch_and_export(
    project: Project,
    project_dir: Path,
    use_finals_when_available: bool = True,
    use_original_audio: bool | None = None,
    align_to_audio: bool = True,
    log_cb: Callable[[str], None] | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Normalize all scenes, stitch cleanly, and export ``output/final_anime.mp4``.

    Supports two audio modes:
    - ``use_original_audio=True`` (opt-in for YouTube / local remakes): requires
      ``work/original_audio.m4a``, strips all AI audio (``-an``), optionally
      aligns the final scene frame budget to ``original_audio.m4a`` (zero silent
      tail overhang), applies ``project.audio_offset_ms``, and muxes original audio.
    - ``use_original_audio=False`` (default for new projects / native AI sound):
      no ``original_audio.m4a`` needed; extracts exact-sample-count 48kHz stereo
      WAV sidecars (synthesizing silence for any silent clip) and encodes all
      scenes in a single AAC pass onto stream-copied video for 0.000s cumulative
      A/V drift and zero splice clicks.
    """
    proj_dir = Path(project_dir)
    if not project.scenes:
        raise MediaError("Cannot stitch: project has no scenes defined.")

    orig_mode = (
        bool(getattr(project, "use_original_audio", False))
        if use_original_audio is None
        else bool(use_original_audio)
    )
    audio_offset_ms = int(getattr(project, "audio_offset_ms", 0) or 0)
    aspect_ratio = str(getattr(project, "aspect_ratio", "16:9") or "16:9")
    target_w, target_h = dimensions_for_aspect_ratio(aspect_ratio)

    original_audio: Path | None = None
    audio_probe: MediaProbe | None = None
    if orig_mode:
        original_audio = _locate_original_audio(project, proj_dir)
        if original_audio is None:
            raise MediaError(
                f"Cannot stitch: untouched original audio missing "
                f"(expected {proj_dir / 'work' / 'original_audio.m4a'}). Run Ingest Source first."
            )
        audio_probe = await probe_media(original_audio)
        if not audio_probe.has_audio or audio_probe.duration_s <= 0.0:
            raise MediaError(f"Original audio file is invalid or empty: {original_audio}")

    scenes = sorted(project.scenes, key=lambda s: s.scene_number)
    resolved_clips: list[tuple[SceneSpec, Path, str, MediaProbe]] = []
    missing_scenes: list[int] = []
    used_finals = 0
    used_drafts = 0
    pad_warnings: list[str] = []

    for scene in scenes:
        clip_path, tier = _select_scene_clip(scene, proj_dir, use_finals_when_available)
        if clip_path is None or tier is None:
            missing_scenes.append(scene.scene_number)
        else:
            c_raw = await _ffprobe_raw(clip_path)
            c_probe = _probe_from_raw(c_raw, clip_path)
            c_video_dur = await _probe_video_duration_s(clip_path, c_raw, c_probe)
            delta_clip = c_video_dur - scene.duration_s
            if abs(delta_clip) > 0.5:
                action = "clone-pad tail" if delta_clip < 0.0 else "trim tail"
                warn = (
                    f"Scene {scene.scene_number:02d} clip ({c_video_dur:.2f}s) differs from "
                    f"target ({scene.duration_s:.2f}s) by {delta_clip:+.2f}s ({action})."
                )
                pad_warnings.append(warn)
                _emit_log(log_cb, f"[warn] {warn}")
            resolved_clips.append((scene, clip_path, tier, c_probe))
            if tier == "final":
                used_finals += 1
            else:
                used_drafts += 1

    if missing_scenes:
        raise MediaError(
            f"Cannot stitch: missing generated clips for scene(s): {missing_scenes}."
        )

    ffmpeg_bin = _require_tool("ffmpeg")
    normalized_dir = proj_dir / "work" / "normalized"
    normalized_dir.mkdir(parents=True, exist_ok=True)
    output_dir = proj_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Pre-compute per-scene exact frame budgets with error diffusion.
    target_fps = project.fps
    nominal_total_s = sum(s.duration_s for s in scenes)
    scene_frame_budgets: list[int] = []
    cum_target_s = 0.0
    cum_frames = 0
    for scene, _, _, _ in resolved_clips:
        cum_target_s += scene.duration_s
        target_cum_frames = max(cum_frames + 1, round(cum_target_s * target_fps))
        scene_frame_budgets.append(target_cum_frames - cum_frames)
        cum_frames = target_cum_frames

    # When using original audio with align_to_audio=True, align total video frames to
    # the authoritative shifted audio endpoint, redistributing backward across preceding
    # scenes if removing frames would otherwise underflow the last scene (< 1 frame).
    if orig_mode and align_to_audio and audio_probe is not None:
        effective_audio_dur = max(0.1, audio_probe.duration_s + (audio_offset_ms / 1000.0))
        delta_to_audio = abs(nominal_total_s - effective_audio_dur)
        max_auto_adjust_s = max(2.0, abs(audio_offset_ms) / 1000.0 + 2.0)
        desired_total_frames = max(len(scenes), round(effective_audio_dur * target_fps))
        frame_diff = desired_total_frames - sum(scene_frame_budgets)

        if frame_diff != 0 and delta_to_audio <= max_auto_adjust_s:
            if frame_diff > 0:
                _emit_log(
                    log_cb,
                    f"Extending final scene frame budget by +{frame_diff}f to match shifted "
                    f"original audio clock ({effective_audio_dur:.3f}s).",
                )
                scene_frame_budgets[-1] += frame_diff
            else:
                to_remove = -frame_diff
                adjusted_scenes: list[str] = []
                for idx in range(len(scene_frame_budgets) - 1, -1, -1):
                    if to_remove <= 0:
                        break
                    reducible = scene_frame_budgets[idx] - 1
                    if reducible <= 0:
                        continue
                    take = min(reducible, to_remove)
                    old_f = scene_frame_budgets[idx]
                    scene_frame_budgets[idx] = old_f - take
                    to_remove -= take
                    adjusted_scenes.append(
                        f"S{resolved_clips[idx][0].scene_number:02d}:{old_f}f->{old_f - take}f"
                    )
                if to_remove > 0:
                    raise MediaError(
                        f"Cannot align {len(scenes)} scenes to shifted audio duration "
                        f"{effective_audio_dur:.3f}s ({to_remove} frames remain over budget)."
                    )
                _emit_log(
                    log_cb,
                    f"Aligned frame budgets to original audio clock ({effective_audio_dur:.3f}s): "
                    + ", ".join(adjusted_scenes),
                )
        elif delta_to_audio > max_auto_adjust_s:
            raise MediaError(
                f"Cannot stitch with align_to_audio=True: total scene duration "
                f"({nominal_total_s:.2f}s) differs from shifted original audio "
                f"({effective_audio_dur:.2f}s) by {nominal_total_s - effective_audio_dur:+.2f}s "
                f"(exceeds auto-align limit {max_auto_adjust_s:.2f}s). Rebalance or align scenes first."
            )

    # Normalize every scene video (and exact-sample WAV sidecar when in native AI audio mode)
    normalized_paths: list[Path] = []
    normalized_wavs: list[Path] = []
    native_audio_clips = 0
    silent_padded_clips = 0
    norm_audio_dir = proj_dir / "work" / "normalized_audio"
    if not orig_mode:
        norm_audio_dir.mkdir(parents=True, exist_ok=True)

    for (scene, clip_path, tier, c_probe), scene_frames in zip(
        resolved_clips, scene_frame_budgets, strict=True
    ):
        effective_duration_s = scene_frames / target_fps
        norm_path = normalized_dir / f"scene_{scene.scene_number:02d}.mp4"
        _emit_log(
            log_cb,
            f"Scene {scene.scene_number:02d} [{tier}] -> normalizing {clip_path.name} "
            f"({target_w}x{target_h}, {effective_duration_s:.3f}s @ {target_fps}fps)",
        )
        await normalize_scene_clip(
            clip_path=clip_path,
            output_path=norm_path,
            target_duration_s=effective_duration_s,
            target_fps=target_fps,
            width=target_w,
            height=target_h,
            log_cb=log_cb,
        )
        normalized_paths.append(norm_path)

        if not orig_mode:
            wav_path = norm_audio_dir / f"scene_{scene.scene_number:02d}.wav"
            if c_probe.has_audio:
                native_audio_clips += 1
            else:
                silent_padded_clips += 1
            await _normalize_scene_audio_wav(
                clip_path=clip_path,
                output_wav=wav_path,
                target_duration_s=effective_duration_s,
                has_audio=c_probe.has_audio,
                log_cb=log_cb,
            )
            normalized_wavs.append(wav_path)

    # Write FFmpeg concat demuxer list with safely escaped paths
    concat_list_path = normalized_dir / "concat_list.txt"
    concat_lines = [
        f"file '{_escape_concat_path(norm_path)}'\n" for norm_path in normalized_paths
    ]
    concat_list_path.write_text("".join(concat_lines), encoding="utf-8")

    # Concatenate silent normalized scenes
    stitched_silent = proj_dir / "work" / "stitched_silent.mp4"
    stitched_tmp = proj_dir / "work" / f".stitched_silent.{os.getpid()}.tmp.mp4"
    _emit_log(
        log_cb,
        f"Concatenating {len(normalized_paths)} normalized video scenes -> {stitched_silent.name}",
    )
    concat_cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_list_path),
        "-an",
        "-sn",
        "-dn",
        "-c:v",
        "copy",
        "-movflags",
        "+faststart",
        str(stitched_tmp),
    ]
    try:
        await _run_cmd(concat_cmd, log_cb=log_cb)
        stitched_probe = await probe_media(stitched_tmp)
        if not stitched_probe.has_video or stitched_probe.has_audio:
            raise MediaError(
                f"Silent stitched video failed verification: {stitched_probe.model_dump()}"
            )
        os.replace(stitched_tmp, stitched_silent)
    except Exception:
        _cleanup_file(stitched_tmp)
        raise

    # Final audio mux (either untouched original_audio.m4a OR single-pass native AI audio concat)
    final_output = output_dir / "final_anime.mp4"
    final_tmp = output_dir / f".final_anime.{os.getpid()}.tmp.mp4"

    try:
        if orig_mode:
            assert original_audio is not None and audio_probe is not None
            _emit_log(
                log_cb,
                f"Muxing untouched {original_audio.name} ({audio_probe.audio_codec}, "
                f"offset={audio_offset_ms:+d}ms) onto {stitched_silent.name} -> {final_output.name}",
            )
            if audio_offset_ms == 0:
                mux_copy_cmd = [
                    ffmpeg_bin,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(stitched_silent),
                    "-i",
                    str(original_audio),
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "copy",
                    "-movflags",
                    "+faststart",
                    str(final_tmp),
                ]
                try:
                    await _run_cmd(mux_copy_cmd, log_cb=log_cb)
                except MediaError:
                    _cleanup_file(final_tmp)
                    _emit_log(
                        log_cb,
                        "Direct audio stream-copy mux failed; retrying with lossless ALAC audio.",
                    )
                    mux_alac_cmd = [
                        ffmpeg_bin,
                        "-y",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-i",
                        str(stitched_silent),
                        "-i",
                        str(original_audio),
                        "-map",
                        "0:v:0",
                        "-map",
                        "1:a:0",
                        "-c:v",
                        "copy",
                        "-c:a",
                        "alac",
                        "-movflags",
                        "+faststart",
                        str(final_tmp),
                    ]
                    await _run_cmd(mux_alac_cmd, log_cb=log_cb)
            else:
                if audio_offset_ms > 0:
                    af_offset = f"adelay={audio_offset_ms}:all=1,asetpts=PTS-STARTPTS"
                else:
                    trim_s = abs(audio_offset_ms) / 1000.0
                    af_offset = f"atrim=start={trim_s:.6f},asetpts=PTS-STARTPTS"
                mux_shifted_cmd = [
                    ffmpeg_bin,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(stitched_silent),
                    "-i",
                    str(original_audio),
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0",
                    "-af",
                    af_offset,
                    "-c:v",
                    "copy",
                    "-c:a",
                    "alac",
                    "-movflags",
                    "+faststart",
                    str(final_tmp),
                ]
                try:
                    await _run_cmd(mux_shifted_cmd, log_cb=log_cb)
                except MediaError:
                    _cleanup_file(final_tmp)
                    await _run_cmd(
                        [
                            ffmpeg_bin,
                            "-y",
                            "-hide_banner",
                            "-loglevel",
                            "error",
                            "-i",
                            str(stitched_silent),
                            "-i",
                            str(original_audio),
                            "-map",
                            "0:v:0",
                            "-map",
                            "1:a:0",
                            "-af",
                            af_offset,
                            "-c:v",
                            "copy",
                            "-c:a",
                            "aac",
                            "-b:a",
                            "256k",
                            "-movflags",
                            "+faststart",
                            str(final_tmp),
                        ],
                        log_cb=log_cb,
                    )
        else:
            _emit_log(
                log_cb,
                f"Encoding native AI audio ({native_audio_clips} sound, "
                f"{silent_padded_clips} silent-padded) in single zero-drift AAC pass -> {final_output.name}",
            )
            wav_inputs: list[str] = []
            for wav_p in normalized_wavs:
                wav_inputs.extend(["-i", str(wav_p)])

            n_wavs = len(normalized_wavs)
            if n_wavs == 1:
                fc_audio = "[1:a]asetpts=PTS-STARTPTS[aout]"
            else:
                stream_refs = "".join(f"[{idx}:a]" for idx in range(1, n_wavs + 1))
                fc_audio = f"{stream_refs}concat=n={n_wavs}:v=0:a=1,asetpts=PTS-STARTPTS[aout]"

            native_mux_cmd = [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(stitched_silent),
                *wav_inputs,
                "-filter_complex",
                fc_audio,
                "-map",
                "0:v:0",
                "-map",
                "[aout]",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "256k",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-movflags",
                "+faststart",
                str(final_tmp),
            ]
            await _run_cmd(native_mux_cmd, log_cb=log_cb)

        final_raw = await _ffprobe_raw(final_tmp)
        final_v_streams, final_a_streams = _extract_streams(final_raw)
        if len(final_v_streams) != 1 or len(final_a_streams) != 1:
            raise MediaError(
                f"Final output stream count check failed: "
                f"{len(final_v_streams)} video, {len(final_a_streams)} audio (expected 1 video + 1 audio)."
            )
        final_probe = _probe_from_raw(final_raw, final_tmp)

        final_v_dur = _safe_float(
            final_v_streams[0].get("duration"), stitched_probe.duration_s
        )
        final_a_dur = _safe_float(
            final_a_streams[0].get("duration"),
            audio_probe.duration_s if audio_probe is not None else final_v_dur,
        )
        expected_duration_s = round(sum(scene_frame_budgets) / target_fps, 4)
        concat_drift_s = round(abs(final_v_dur - expected_duration_s), 4)
        drift_s = round(abs(final_v_dur - final_a_dur), 4)

        # Validate staged stream endpoints BEFORE atomically replacing any existing export
        max_endpoint_drift_s = (1.0 / target_fps) + 0.05
        if concat_drift_s > max_endpoint_drift_s:
            raise MediaError(
                f"Staged video duration verification failed ({final_v_dur:.3f}s vs "
                f"expected {expected_duration_s:.3f}s, drift={concat_drift_s:.3f}s)."
            )
        if (not orig_mode or align_to_audio) and drift_s > max_endpoint_drift_s:
            raise MediaError(
                f"Staged A/V endpoint validation failed before export commit: "
                f"video={final_v_dur:.3f}s, audio={final_a_dur:.3f}s, "
                f"drift={drift_s:.3f}s (max {max_endpoint_drift_s:.3f}s). "
                f"Previous output was preserved untouched."
            )

        os.replace(final_tmp, final_output)
    except Exception:
        _cleanup_file(final_tmp)
        raise

    report: dict[str, Any] = {
        "video_duration_s": round(final_v_dur, 4),
        "audio_duration_s": round(final_a_dur, 4),
        "final_duration_s": round(final_probe.duration_s, 4),
        "expected_duration_s": expected_duration_s,
        "drift_s": drift_s,
        "concat_drift_s": concat_drift_s,
        "scenes_count": len(scenes),
        "resolution": f"{final_probe.width}x{final_probe.height}",
        "aspect_ratio": aspect_ratio,
        "fps": final_probe.fps,
        "video_codec": final_probe.video_codec,
        "audio_codec": final_probe.audio_codec,
        "audio_mode": "original" if orig_mode else "native_ai",
        "audio_offset_ms": audio_offset_ms if orig_mode else 0,
        "native_audio_clips": native_audio_clips,
        "silent_padded_clips": silent_padded_clips,
        "pad_warnings": pad_warnings,
        "used_finals": used_finals,
        "used_drafts": used_drafts,
        "output_path": str(final_output),
    }

    _emit_log(
        log_cb,
        f"Export complete [{report['audio_mode']}]: {final_output.name} | "
        f"{report['resolution']} @ {report['fps']}fps | "
        f"video={report['video_duration_s']:.3f}s, audio={report['audio_duration_s']:.3f}s, "
        f"drift={report['drift_s']:.3f}s (finals={used_finals}, drafts={used_drafts})",
    )
    return final_output, report


# ---------------------------------------------------------------------------
# Reference Frame Extraction & 2x2 Variant Contact Sheet
# ---------------------------------------------------------------------------

_FONT_CANDIDATES: tuple[Path, ...] = (
    Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
    Path("/System/Library/Fonts/Helvetica.ttc"),
    Path("/System/Library/Fonts/SFNS.ttf"),
    Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
)


def _find_label_font() -> str | None:
    for candidate in _FONT_CANDIDATES:
        if candidate.is_file():
            return str(candidate)
    return None


def _escape_drawtext_text(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "\\'")
        .replace("%", "\\%")
    )


def _escape_drawtext_path(path: str) -> str:
    return path.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")


async def extract_reference_frame(
    source_video: Path,
    timestamp_s: float,
    output_path: Path,
    max_dim: int = 1920,
    log_cb: Callable[[str], None] | None = None,
) -> Path:
    """Extract a crisp single still image (PNG/JPEG) from ``source_video`` at ``timestamp_s``.

    Clamps ``timestamp_s`` safely to ``[0.0, max(0.0, probe.duration_s - 0.1)]`` so
    timestamps never overrun EOF, scales down cleanly if larger than ``max_dim``,
    and writes atomically via a temporary file + ``os.replace``.
    """
    src = Path(source_video)
    dst = Path(output_path)
    if max_dim <= 0:
        raise MediaError(f"max_dim must be > 0, got {max_dim}")

    probe = await probe_media(src)
    if not probe.has_video:
        raise MediaError(f"Source media has no video stream for frame extraction: {src}")

    max_ts = max(0.0, probe.duration_s - 0.1) if probe.duration_s > 0.0 else 0.0
    clamped_ts = min(max(0.0, float(timestamp_s)), max_ts)

    ffmpeg_bin = _require_tool("ffmpeg")
    dst.parent.mkdir(parents=True, exist_ok=True)
    suffix = dst.suffix or ".png"
    tmp_dst = dst.with_name(f".{dst.stem}.{os.getpid()}.tmp{suffix}")

    vf_chain = (
        f"scale=w='min(iw,{max_dim})':h='min(ih,{max_dim})'"
        f":force_original_aspect_ratio=decrease,setsar=1"
    )
    quality_args = ["-q:v", "2"] if suffix.lower() in {".jpg", ".jpeg"} else []

    _emit_log(
        log_cb,
        f"Extracting reference frame from {src.name} @ {clamped_ts:.2f}s -> {dst.name}",
    )

    def _build_cmd(ts: float, *, accurate_output_seek: bool) -> list[str]:
        if accurate_output_seek:
            seek_and_input = ["-i", str(src), "-ss", f"{ts:.3f}"]
        else:
            seek_and_input = ["-ss", f"{ts:.3f}", "-i", str(src)]
        return [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            *seek_and_input,
            "-map",
            "0:v:0",
            "-frames:v",
            "1",
            "-vf",
            vf_chain,
            "-an",
            "-sn",
            "-dn",
            *quality_args,
            str(tmp_dst),
        ]

    try:
        # Try fast input seek first; fall back to output seek / t=0 if near EOF yields no frame
        attempts = [
            (clamped_ts, False),
            (clamped_ts, True),
            (0.0, False),
        ]
        last_error: Exception | None = None
        extracted = False
        for ts_try, output_seek in attempts:
            _cleanup_file(tmp_dst)
            try:
                await _run_cmd(
                    _build_cmd(ts_try, accurate_output_seek=output_seek),
                    log_cb=log_cb,
                )
                if tmp_dst.is_file() and tmp_dst.stat().st_size > 0:
                    extracted = True
                    break
            except MediaError as exc:
                last_error = exc
                continue

        if not extracted:
            raise MediaError(
                f"Failed to extract reference frame from {src} at {clamped_ts:.2f}s"
                + (f": {last_error}" if last_error else "")
            )

        out_probe = await probe_media(tmp_dst)
        if not out_probe.has_video or out_probe.width <= 0 or out_probe.height <= 0:
            raise MediaError(
                f"Extracted reference frame failed validation: {dst}"
            )
        os.replace(tmp_dst, dst)
    except Exception:
        _cleanup_file(tmp_dst)
        raise

    return dst


async def extract_last_frame(
    video_path: Path,
    output_path: Path,
    max_dim: int = 1920,
    log_cb: Callable[[str], None] | None = None,
) -> Path:
    """Extract the exact final video frame from ``video_path`` for start-frame chaining.

    Uses ``-sseof -0.25`` with ``reverse`` to isolate the true terminal frame
    cleanly (with full-stream reverse & near-EOF timestamp fallbacks for very
    short clips), scales down cleanly if larger than ``max_dim``, and writes
    atomically via temp file + ``os.replace``.
    """
    src = Path(video_path)
    dst = Path(output_path)
    if max_dim <= 0:
        raise MediaError(f"max_dim must be > 0, got {max_dim}")

    raw = await _ffprobe_raw(src)
    probe = _probe_from_raw(raw, src)
    if not probe.has_video:
        raise MediaError(f"Video has no video stream for last-frame extraction: {src}")

    v_dur = await _probe_video_duration_s(src, raw, probe)
    ffmpeg_bin = _require_tool("ffmpeg")
    dst.parent.mkdir(parents=True, exist_ok=True)
    suffix = dst.suffix or ".png"
    tmp_dst = dst.with_name(f".{dst.stem}.{os.getpid()}.tmp{suffix}")

    scale_vf = (
        f"scale=w='min(iw,{max_dim})':h='min(ih,{max_dim})'"
        f":force_original_aspect_ratio=decrease,setsar=1"
    )
    quality_args = ["-q:v", "2"] if suffix.lower() in {".jpg", ".jpeg"} else []

    _emit_log(log_cb, f"Extracting final frame from {src.name} -> {dst.name}")

    attempts: list[list[str]] = [
        [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-sseof",
            "-0.25",
            "-i",
            str(src),
            "-map",
            "0:v:0",
            "-vf",
            f"{scale_vf},reverse",
            "-frames:v",
            "1",
            "-an",
            "-sn",
            "-dn",
            *quality_args,
            str(tmp_dst),
        ],
        [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src),
            "-map",
            "0:v:0",
            "-vf",
            f"{scale_vf},reverse",
            "-frames:v",
            "1",
            "-an",
            "-sn",
            "-dn",
            *quality_args,
            str(tmp_dst),
        ],
    ]

    try:
        extracted = False
        for cmd in attempts:
            _cleanup_file(tmp_dst)
            try:
                await _run_cmd(cmd, log_cb=log_cb)
                if tmp_dst.is_file() and tmp_dst.stat().st_size > 0:
                    extracted = True
                    break
            except MediaError:
                continue

        if not extracted:
            return await extract_reference_frame(
                src,
                timestamp_s=max(0.0, v_dur - 0.05),
                output_path=dst,
                max_dim=max_dim,
                log_cb=log_cb,
            )

        out_probe = await probe_media(tmp_dst)
        if not out_probe.has_video or out_probe.width <= 0 or out_probe.height <= 0:
            raise MediaError(f"Extracted final frame failed validation: {dst}")
        os.replace(tmp_dst, dst)
    except Exception:
        _cleanup_file(tmp_dst)
        raise

    return dst


async def extract_cast_reference_frames(
    project: Project,
    project_dir: Path,
    overwrite: bool = False,
    log_cb: Callable[[str], None] | None = None,
) -> dict[str, Path]:
    """Extract reference still frames from the ingested source video for every cast asset.

    Timestamp priority for each ``CastAsset``:
    1. ``asset.source_ref_timestamp_s`` if already set.
    2. Midpoint of the first ``SceneSpec`` referencing ``asset.tag`` (case-insensitive).
    3. Evenly distributed timestamp across the source video duration.

    Updates ``asset.source_ref_timestamp_s`` (if unset) and ``asset.source_ref_path``
    (project-relative ``"cast/source_refs/<slug>_ref.png"``) in place and returns
    ``{asset.tag: extracted_path}``.
    """
    proj_dir = Path(project_dir)
    source_video = _locate_source_video(project, proj_dir)
    if source_video is None:
        raise MediaError(
            f"Cannot extract cast reference frames: source video missing "
            f"(expected {proj_dir / 'work' / 'source.mp4'}). Run Ingest Source first."
        )

    source_probe = await probe_media(source_video)
    if not source_probe.has_video:
        raise MediaError(f"Source video contains no video stream: {source_video}")

    total_duration_s = (
        source_probe.duration_s
        if source_probe.duration_s > 0.0
        else float(project.source_duration_s or 0.0)
    )
    max_ts = max(0.0, total_duration_s - 0.1) if total_duration_s > 0.0 else 0.0

    refs_dir = proj_dir / "cast" / "source_refs"
    refs_dir.mkdir(parents=True, exist_ok=True)

    ordered_scenes = sorted(project.scenes, key=lambda s: s.scene_number)
    total_cast = max(1, len(project.cast))
    results: dict[str, Path] = {}

    for idx, asset in enumerate(project.cast):
        existing_ts = getattr(asset, "source_ref_timestamp_s", None)
        if existing_ts is not None:
            raw_ts = float(existing_ts)
        else:
            tag_lower = asset.tag.lower()
            matched_scene = next(
                (
                    scene
                    for scene in ordered_scenes
                    if any(t.lower() == tag_lower for t in scene.cast_tags)
                ),
                None,
            )
            if matched_scene is not None:
                raw_ts = (matched_scene.start_s + matched_scene.end_s) / 2.0
            else:
                raw_ts = total_duration_s * (idx + 0.5) / total_cast

        clamped_ts = round(min(max(0.0, raw_ts), max_ts), 3)
        stem_fn = getattr(_models, "asset_file_stem", None)
        stem = stem_fn(asset) if callable(stem_fn) else slugify(asset.tag)
        filename = f"{stem}_ref.png"
        rel_path = f"cast/source_refs/{filename}"
        dest_path = proj_dir / rel_path

        if not overwrite and dest_path.is_file() and dest_path.stat().st_size > 0:
            _emit_log(
                log_cb,
                f"Reusing existing reference frame for {asset.tag}: {rel_path}",
            )
        else:
            await extract_reference_frame(
                source_video=source_video,
                timestamp_s=clamped_ts,
                output_path=dest_path,
                log_cb=log_cb,
            )

        if existing_ts is None:
            asset.source_ref_timestamp_s = clamped_ts
        asset.source_ref_path = rel_path
        results[asset.tag] = dest_path

    return results


def _build_contact_sheet_tile_filter(
    input_ref: str,
    out_label: str,
    width: int,
    height: int,
    badge_text: str,
    accent_hex: str,
    *,
    use_drawtext: bool,
    font_path: str | None,
    tile_size: int,
) -> str:
    """Build filtergraph segment scaling a tile and adding a corner label pill."""
    font_size = max(18, tile_size // 20)
    pill_h = max(36, int(font_size * 1.65))
    # Generous width based on label length so text never overflows the pill
    pill_w = max(72, int(len(badge_text) * font_size * 0.72) + 34)
    margin = max(10, tile_size // 56)

    parts = [
        f"scale={width}:{height}:force_original_aspect_ratio=decrease",
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=0x111827",
        "setsar=1",
        "format=rgba",
        f"drawbox=x={margin}:y={margin}:w={pill_w}:h={pill_h}:color=0x0b1120@0.86:t=fill",
        f"drawbox=x={margin}:y={margin}:w={pill_w}:h={pill_h}:color={accent_hex}@0.95:t=2",
    ]
    if use_drawtext:
        escaped_text = _escape_drawtext_text(badge_text)
        text_x = margin + 16
        text_y = margin + max(6, (pill_h - font_size) // 2)
        dt_opts = [
            f"text='{escaped_text}'",
            f"fontsize={font_size}",
            "fontcolor=0xf8fafc",
            f"x={text_x}",
            f"y={text_y}",
        ]
        if font_path:
            dt_opts.insert(0, f"fontfile='{_escape_drawtext_path(font_path)}'")
        parts.append("drawtext=" + ":".join(dt_opts))

    return f"{input_ref}{','.join(parts)}[{out_label}]"


async def build_variant_contact_sheet(
    variant_paths: list[tuple[int, Path]],
    output_path: Path,
    source_ref_path: Path | None = None,
    tile_size: int = 768,
    log_cb: Callable[[str], None] | None = None,
) -> Path:
    """Build a crisp 2x2 labeled comparison PNG (``V1``..``V4``) from up to 4 variants.

    When ``source_ref_path`` is provided and exists on disk, adds a labeled
    ``SOURCE REF`` panel on the left side of the 2x2 grid so the user can compare
    all 4 variants directly against the original extracted reference frame.

    Uses ``drawbox`` + ``drawtext`` corner pills when available, with an automatic
    fallback to clean bordered pills without ``drawtext`` if font rendering is
    unavailable on the host.
    """
    if tile_size < 64:
        raise MediaError(f"tile_size must be >= 64, got {tile_size}")
    if not variant_paths:
        raise MediaError("At least one variant image is required to build a contact sheet.")

    selected: list[tuple[int, Path]] = []
    for raw_idx, raw_path in variant_paths[:4]:
        p = Path(raw_path)
        if not p.is_file():
            raise MediaError(f"Variant V{raw_idx} image file not found: {p}")
        selected.append((int(raw_idx), p))

    include_ref = False
    ref_file: Path | None = None
    if source_ref_path is not None:
        candidate_ref = Path(source_ref_path)
        if candidate_ref.is_file():
            include_ref = True
            ref_file = candidate_ref
        else:
            _emit_log(
                log_cb,
                f"Source reference image not found ({candidate_ref}); building 2x2 variant grid only.",
            )

    ffmpeg_bin = _require_tool("ffmpeg")
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    suffix = dst.suffix or ".png"
    tmp_dst = dst.with_name(f".{dst.stem}.{os.getpid()}.tmp{suffix}")

    gap = max(8, tile_size // 48)
    grid_h = 2 * tile_size + gap
    font_path = _find_label_font()

    def _build_cmd(*, use_drawtext: bool) -> list[str]:
        input_args: list[str] = []
        filter_parts: list[str] = []
        next_input = 0

        ref_input_idx: int | None = None
        if include_ref and ref_file is not None:
            input_args.extend(["-i", str(ref_file)])
            ref_input_idx = next_input
            next_input += 1

        variant_input_indices: list[tuple[int, int]] = []
        for v_idx, v_path in selected:
            input_args.extend(["-i", str(v_path)])
            variant_input_indices.append((v_idx, next_input))
            next_input += 1

        # Build the 4 tiles for the 2x2 grid (fill missing slots cleanly with dark placeholders)
        for slot in range(4):
            if slot < len(variant_input_indices):
                v_idx, inp_idx = variant_input_indices[slot]
                filter_parts.append(
                    _build_contact_sheet_tile_filter(
                        f"[{inp_idx}:v]",
                        f"t{slot}",
                        tile_size,
                        tile_size,
                        f"V{v_idx}",
                        "0x38bdf8",
                        use_drawtext=use_drawtext,
                        font_path=font_path,
                        tile_size=tile_size,
                    )
                )
            else:
                # Subtle studio placeholder tile for unfilled slot
                placeholder = (
                    f"color=c=0x162033:s={tile_size}x{tile_size}:d=1,format=rgba,"
                    f"drawbox=x=0:y=0:w={tile_size}:h={tile_size}:color=0x24324a:t=2"
                )
                if use_drawtext:
                    dt_opts = [
                        "text='EMPTY'",
                        f"fontsize={max(16, tile_size // 24)}",
                        "fontcolor=0x64748b",
                        "x=(w-text_w)/2",
                        "y=(h-text_h)/2",
                    ]
                    if font_path:
                        dt_opts.insert(0, f"fontfile='{_escape_drawtext_path(font_path)}'")
                    placeholder += ",drawtext=" + ":".join(dt_opts)
                filter_parts.append(f"{placeholder}[t{slot}]")

        step = tile_size + gap
        filter_parts.append(
            f"[t0][t1][t2][t3]xstack=inputs=4:"
            f"layout=0_0|{step}_0|0_{step}|{step}_{step}:"
            f"fill=0x0b1120[grid]"
        )

        if include_ref and ref_input_idx is not None:
            filter_parts.append(
                _build_contact_sheet_tile_filter(
                    f"[{ref_input_idx}:v]",
                    "ref_panel",
                    tile_size,
                    grid_h,
                    "SOURCE REF",
                    "0xf59e0b",
                    use_drawtext=use_drawtext,
                    font_path=font_path,
                    tile_size=tile_size,
                )
            )
            filter_parts.append(
                f"[ref_panel][grid]xstack=inputs=2:"
                f"layout=0_0|{step}_0:fill=0x0b1120[combined]"
            )
            final_input = "[combined]"
        else:
            final_input = "[grid]"

        filter_parts.append(
            f"{final_input}pad=iw+{2 * gap}:ih+{2 * gap}:{gap}:{gap}:color=0x0b1120,"
            f"format=rgb24[out]"
        )

        return [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            *input_args,
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "[out]",
            "-frames:v",
            "1",
            "-an",
            "-sn",
            "-dn",
            str(tmp_dst),
        ]

    _emit_log(
        log_cb,
        f"Building contact sheet ({len(selected)} variants"
        + (" + source ref" if include_ref else "")
        + f") -> {dst.name}",
    )

    try:
        try:
            await _run_cmd(_build_cmd(use_drawtext=True), log_cb=log_cb)
        except MediaError:
            _cleanup_file(tmp_dst)
            _emit_log(
                log_cb,
                "FFmpeg drawtext unavailable; building contact sheet with clean border badges.",
            )
            await _run_cmd(_build_cmd(use_drawtext=False), log_cb=log_cb)

        out_probe = await probe_media(tmp_dst)
        if not out_probe.has_video or out_probe.width <= 0 or out_probe.height <= 0:
            raise MediaError(f"Generated contact sheet failed validation: {dst}")
        os.replace(tmp_dst, dst)
    except Exception:
        _cleanup_file(tmp_dst)
        raise

    _emit_log(
        log_cb,
        f"Contact sheet ready: {dst.name} ({out_probe.width}x{out_probe.height})",
    )
    return dst


# ---------------------------------------------------------------------------
# Synced Preview, Playback & OS Viewer
# ---------------------------------------------------------------------------


async def launch_synced_preview(
    clip_path: Path,
    original_audio_path: Path | None,
    start_s: float,
    duration_s: float,
    preview_dir: Path,
    scene_number: int,
    log_cb: Callable[[str], None] | None = None,
    use_original_audio: bool = True,
    audio_offset_ms: int = 0,
) -> asyncio.subprocess.Process | None:
    """Preview a generated scene clip via ``ffplay`` (or OS viewer fallback) in either audio mode.

    - When ``use_original_audio=False`` or ``original_audio_path is None``:
      plays ``clip_path`` directly preserving its native AI audio.
    - When ``use_original_audio=True``: caps the preview cleanly to the planned
      scene edit window (``min(clip_video_dur, duration_s)``) so over-long clips
      never bleed into the next audio window, applies ``audio_offset_ms``,
      ``apad`` (never truncating tail frames), and ``-avoid_negative_ts make_zero``.
    - If ``ffplay`` is unavailable on the host, gracefully falls back to
      ``open_in_os_viewer(preview_file)`` and returns ``None``.
    """
    clip = Path(clip_path)
    if not clip.is_file():
        raise MediaError(f"Scene clip not found for preview: {clip}")

    if not use_original_audio or original_audio_path is None:
        return await play_video(
            clip,
            title=f"Scene {scene_number} Native Preview",
            log_cb=log_cb,
        )

    audio = Path(original_audio_path)
    out_dir = Path(preview_dir)

    if not audio.is_file():
        raise MediaError(f"Original audio not found for preview: {audio}")
    if start_s < 0.0:
        raise MediaError(f"Preview start_s must be >= 0, got {start_s}")
    if duration_s <= 0.0:
        raise MediaError(f"Preview duration_s must be > 0, got {duration_s}")

    ffmpeg_bin = _require_tool("ffmpeg")
    out_dir.mkdir(parents=True, exist_ok=True)

    clip_raw = await _ffprobe_raw(clip)
    clip_probe = _probe_from_raw(clip_raw, clip)
    clip_video_dur = await _probe_video_duration_s(clip, clip_raw, clip_probe)
    planned_dur = float(duration_s)
    # Cap preview to planned scene duration so an over-long clip (e.g. 12.0s for 11.8s)
    # never bleeds into the following audio window.
    target_dur = (
        min(clip_video_dur, planned_dur) if clip_video_dur > 0.0 else planned_dur
    )
    needs_video_trim = clip_video_dur > planned_dur + 0.05

    preview_file = out_dir / f"scene_{scene_number:02d}_preview.mp4"
    preview_tmp = out_dir / f".scene_{scene_number:02d}_{os.getpid()}.tmp.mp4"

    audio_in_args, af_expr = _build_audio_slice_input_and_filter(
        audio,
        start_s=start_s,
        duration_s=target_dur,
        audio_offset_ms=audio_offset_ms,
    )

    base_inputs = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(clip),
        *audio_in_args,
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-af",
        af_expr,
    ]

    _emit_log(
        log_cb,
        f"Building sample-accurate synced preview for Scene {scene_number:02d} "
        f"(audio slice {start_s:.2f}s..{start_s + target_dur:.2f}s, "
        f"offset={audio_offset_ms:+d}ms)...",
    )

    transcode_cmd = [
        *base_inputs,
        "-t",
        f"{target_dur:.6f}",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "22",
        "-pix_fmt",
        "yuv420p",
        "-bf",
        "0",
        "-c:a",
        "aac",
        "-b:a",
        "256k",
        "-avoid_negative_ts",
        "make_zero",
        "-movflags",
        "+faststart",
        str(preview_tmp),
    ]

    try:
        if needs_video_trim:
            await _run_cmd(transcode_cmd, log_cb=log_cb)
        else:
            try:
                await _run_cmd(
                    [
                        *base_inputs,
                        "-t",
                        f"{target_dur:.6f}",
                        "-c:v",
                        "copy",
                        "-c:a",
                        "aac",
                        "-b:a",
                        "256k",
                        "-avoid_negative_ts",
                        "make_zero",
                        "-movflags",
                        "+faststart",
                        str(preview_tmp),
                    ],
                    log_cb=log_cb,
                )
            except MediaError:
                _cleanup_file(preview_tmp)
                _emit_log(
                    log_cb,
                    "Preview video stream-copy failed; transcoding quick preview...",
                )
                await _run_cmd(transcode_cmd, log_cb=log_cb)
        os.replace(preview_tmp, preview_file)
    except Exception:
        _cleanup_file(preview_tmp)
        raise

    title = f"Scene {scene_number} Synced Preview"
    return await play_video(preview_file, title=title, log_cb=log_cb)


async def play_video(
    path: Path,
    title: str = "Anime Studio Preview",
    log_cb: Callable[[str], None] | None = None,
) -> asyncio.subprocess.Process | None:
    """Launch ``ffplay`` asynchronously on a video file, falling back to OS viewer if absent."""
    target = Path(path)
    if not target.is_file():
        raise MediaError(f"Video file not found: {target}")

    ffplay_bin = _find_binary("ffplay")
    if not ffplay_bin:
        _emit_log(
            log_cb,
            f"ffplay not installed; opening {target.name} in OS default viewer...",
        )
        await open_in_os_viewer(target)
        return None

    _emit_log(log_cb, f"Launching ffplay: {title} ({target.name})")
    try:
        proc = await asyncio.create_subprocess_exec(
            ffplay_bin,
            "-autoexit",
            "-loglevel",
            "warning",
            "-window_title",
            title,
            str(target),
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
    except FileNotFoundError:
        _emit_log(
            log_cb,
            f"ffplay executable missing; opening {target.name} in OS default viewer...",
        )
        await open_in_os_viewer(target)
        return None
    except OSError as exc:
        raise MediaError(f"Failed to launch ffplay: {exc}") from exc

    return proc


async def open_in_os_viewer(path: Path) -> None:
    """Open an image, video, or file in the host OS default viewer."""
    target = Path(path)
    if not target.exists():
        raise MediaError(f"File not found: {target}")

    if sys.platform == "darwin":
        await _run_cmd(["open", str(target)])
    elif sys.platform.startswith("win"):
        startfile = getattr(os, "startfile", None)
        if startfile is None:
            raise MediaError("os.startfile is unavailable on this platform.")
        await asyncio.to_thread(startfile, str(target))
    else:
        opener = _find_binary("xdg-open")
        if not opener:
            raise ToolMissingError("Could not locate 'xdg-open' to open file.")
        await _run_cmd([opener, str(target)])


# ---------------------------------------------------------------------------
# Synchronous Tab 4 Stitch Readiness Checklist Helper
# ---------------------------------------------------------------------------


def check_stitch_readiness(project: Project, project_dir: Path) -> dict[str, Any]:
    """Compute synchronous readiness diagnostics for Tab 4 (Stitch & Export)."""
    proj_dir = Path(project_dir)

    use_original_audio = bool(getattr(project, "use_original_audio", False))
    audio_offset_ms = int(getattr(project, "audio_offset_ms", 0) or 0)
    aspect_ratio = str(getattr(project, "aspect_ratio", "16:9") or "16:9")
    target_w, target_h = dimensions_for_aspect_ratio(aspect_ratio)

    source_video = _locate_source_video(project, proj_dir)
    original_audio = _locate_original_audio(project, proj_dir)

    source_video_present = source_video is not None
    audio_present = original_audio is not None

    scenes = sorted(project.scenes, key=lambda s: s.scene_number)
    scenes_count = len(scenes)
    missing_scenes: list[int] = []
    finals_count = 0
    drafts_count = 0
    drafts_only_count = 0
    ready_scenes_count = 0

    for scene in scenes:
        final_p = _resolve_project_path(scene.final_1080p_path, proj_dir)
        draft_p = _resolve_project_path(scene.draft_480p_path, proj_dir)
        has_final = final_p is not None and final_p.is_file()
        has_draft = draft_p is not None and draft_p.is_file()

        if has_final:
            finals_count += 1
        if has_draft:
            drafts_count += 1
        if has_draft and not has_final:
            drafts_only_count += 1

        if has_final or has_draft:
            ready_scenes_count += 1
        else:
            missing_scenes.append(scene.scene_number)

    total_scene_duration_s = project.total_scene_duration_s()
    source_duration_s = project.source_duration_s
    duration_delta_s: float | None = None
    duration_aligned = False
    if source_duration_s is not None:
        duration_delta_s = round(abs(total_scene_duration_s - source_duration_s), 3)
        duration_aligned = duration_delta_s <= 0.25

    approved_cast_count = len(project.approved_cast())
    total_cast_count = len(project.cast)

    final_output_candidate = (
        _resolve_project_path(project.final_output_path, proj_dir)
        or (proj_dir / "output" / "final_anime.mp4")
    )
    final_output_exists = final_output_candidate.is_file()

    issues: list[str] = []
    if use_original_audio and not audio_present:
        issues.append("Missing work/original_audio.m4a (run Ingest Source on Tab 1).")
    if scenes_count == 0:
        issues.append("No storyboard scenes defined (build storyboard on Tab 1).")
    if missing_scenes:
        issues.append(
            f"Missing generated video clips for scene(s): "
            f"{', '.join(str(n) for n in missing_scenes)}."
        )
    if use_original_audio and duration_delta_s is not None and not duration_aligned:
        issues.append(
            f"Scene duration ({total_scene_duration_s:.2f}s) differs from source "
            f"({source_duration_s:.2f}s) by {duration_delta_s:.2f}s."
        )

    ready = (
        scenes_count > 0
        and len(missing_scenes) == 0
        and (audio_present if use_original_audio else True)
    )

    return {
        "ready": ready,
        "use_original_audio": use_original_audio,
        "audio_offset_ms": audio_offset_ms,
        "aspect_ratio": aspect_ratio,
        "target_dimensions": f"{target_w}x{target_h}",
        "source_video_present": source_video_present,
        "source_video_path": str(source_video) if source_video else None,
        "audio_present": audio_present,
        "original_audio_path": str(original_audio) if original_audio else None,
        "scenes_count": scenes_count,
        "ready_scenes_count": ready_scenes_count,
        "missing_scenes": missing_scenes,
        "finals_count": finals_count,
        "drafts_count": drafts_count,
        "drafts_only_count": drafts_only_count,
        "approved_cast_count": approved_cast_count,
        "total_cast_count": total_cast_count,
        "total_scene_duration_s": total_scene_duration_s,
        "source_duration_s": source_duration_s,
        "duration_delta_s": duration_delta_s,
        "duration_aligned": duration_aligned,
        "final_output_exists": final_output_exists,
        "final_output_path": str(final_output_candidate),
        "issues": issues,
    }


__all__ = [
    "MediaError",
    "ToolMissingError",
    "MediaProbe",
    "SourceTimeline",
    "dimensions_for_aspect_ratio",
    "check_media_tools",
    "probe_media",
    "extract_original_audio",
    "suggest_cut_aligned_boundaries",
    "analyze_source_timeline",
    "check_scene_boundary_alignment",
    "extract_scene_audio_slice",
    "ingest_source",
    "normalize_scene_clip",
    "stitch_and_export",
    "extract_reference_frame",
    "extract_last_frame",
    "extract_cast_reference_frames",
    "build_variant_contact_sheet",
    "launch_synced_preview",
    "play_video",
    "open_in_os_viewer",
    "check_stitch_readiness",
]
