"""The source video owns the presentation timestamps, including on variable-rate clips."""

from __future__ import annotations

import asyncio
import hashlib
import os
from contextlib import ExitStack, closing
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

import continuity
import media


@dataclass
class Timeline:
    base: Fraction
    ticks: np.ndarray  # One PTS per frame, plus the end of the last frame
    views: np.ndarray  # Small luma images, one per frame
    width: int
    height: int
    swatches: np.ndarray | None = None

    @property
    def count(self) -> int:
        return len(self.ticks) - 1

    def time(self, index: int) -> float:
        return float(int(self.ticks[index]) * self.base)

    @property
    def rate(self) -> Fraction:
        return self.count / (int(self.ticks[-1]) * self.base)

    @property
    def visible_end(self) -> int:
        """Only omit a continuous black tail. Keep the fade and every interior black frame."""
        visible = np.flatnonzero(self.views.max(axis=(1, 2)))
        if visible.size:
            end = int(visible[-1]) + 1
            if self.time(end) >= 3 and self.time(self.count) - self.time(end) >= 0.5:
                return end
        return self.count


def scan(path: Path, color: bool = True) -> Timeline:
    with av.open(str(path)) as src:
        video = src.streams.video[0]
        video.codec_context.thread_type = "AUTO"
        pts, views, swatches = [], [], []
        for frame in src.decode(video):
            if frame.pts is None or (pts and frame.pts <= pts[-1]):
                raise media.MediaError("Video frame timestamps are missing or out of order.")
            pts.append(frame.pts)
            view = frame.reformat(36, 20, "gray", interpolation="AREA").to_ndarray().copy()
            if not view.any() and frame.to_ndarray(format="gray").any():
                # Tiny highlights and the last step of a fade can vanish on downsampling.
                view[0, 0] = 1
            views.append(view)
            if color:
                swatches.append(frame.reformat(24, 14, "rgb24", interpolation="AREA").to_ndarray().copy())
        if not pts:
            raise media.MediaError("The video has no decodable frames.")
        duration = frame.duration or ((video.duration or 0) - (pts[-1] - pts[0]))
        if duration <= 0:
            duration = pts[-1] - pts[-2] if len(pts) > 1 else 1
        ticks = np.array([*pts, pts[-1] + duration], dtype=np.int64) - pts[0]
        return Timeline(video.time_base, ticks, np.stack(views), frame.width, frame.height,
                        np.stack(swatches) if swatches else None)


# Seedance edit drafts return 24 fps and can trim a few boundary frames. Send every
# source picture once at that cadence, with expendable handles at both ends.
LEAD = 4
MAX_PICTURES = 421  # 429 pictures including handles, under 18 seconds per edit.


def input_count(count: int) -> int:
    """Pad to a complete four-frame group plus the first frame, and at least four seconds."""
    return max(97, ((count + 2 * LEAD + 2) // 4) * 4 + 1)


def sections(clock: Timeline) -> list[tuple[int, int]]:
    """Split in source frame numbers. Prefer a cut over breaking a gesture across requests."""
    end = clock.visible_end
    if clock.time(end) < 3:
        raise media.MediaError("A remake needs at least 3 seconds of video.")
    out = []
    start = 0
    while end - start > MAX_PICTURES:
        hi = min(start + MAX_PICTURES, end - 96)
        lo = hi - 64
        changes = np.abs(np.diff(clock.views[lo - 1:hi + 1].astype(np.float32), axis=0)).mean(axis=(1, 2))
        # Quiet footage has no real cut. Break near the end at the least motion instead.
        if changes.max() >= max(10, np.median(changes) * 2.5):
            stop = lo + int(np.argmax(changes))
        else:
            stop = hi - 12 + int(np.argmin(changes[-13:] + np.linspace(2, 0, 13)))
        out.append((start, stop))
        start = stop
    return out + [(start, end)]


async def prepare(source: Path, clock: Timeline, start: int, stop: int, target: Path) -> Path:
    """One picture per source frame. Audio never leaves the Mac for a direct edit."""
    count = stop - start
    total = input_count(count)
    tail = total - count - LEAD
    target.parent.mkdir(parents=True, exist_ok=True)
    # Seek just inside the preceding interval. FFmpeg accurate seek then keeps frame 'start'.
    at = max(0, clock.time(start) - 0.00001)
    await media._run_cmd([
        media._require_tool("ffmpeg"), "-v", "error", "-y", "-ss", f"{at:.9f}", "-i", str(source),
        "-map", "0:v:0", "-an", "-vf",
        f"trim=end_frame={count},tpad=start={LEAD}:stop={tail}:start_mode=clone:stop_mode=clone,settb=1/24,setpts=N",
        "-r", "24", "-fps_mode", "cfr", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "11",
        "-preset", "fast", "-bf", "0", "-movflags", "+faststart", str(target),
    ])
    check = await asyncio.to_thread(scan, target, False)
    if check.count != total or check.rate != 24:
        raise media.MediaError("The reference lost frames. No video was submitted.")
    return target


def cuts(views: np.ndarray) -> list[int]:
    """Isolated changes in luma, relative to motion on either side. Ignore pans and fades."""
    changes = np.abs(np.diff(views.astype(np.float32), axis=0)).mean(axis=(1, 2))
    found = []
    for i in np.flatnonzero(changes >= 9):
        local = changes[max(0, i - 9):i + 10]
        if 0 < i < len(changes) - 1 and changes[i - 1] + changes[i + 1] >= 1.5 * changes[i]:
            continue  # Fast fades and continuous motion.
        if changes[i] >= max(2.5 * (np.median(local) + 1), changes[max(0, i - 2):i + 3].max()):
            found.append(int(i + 1))
    return found


def _match_animation(path: Path, timeline: Timeline, clock: Timeline, start: int, stop: int,
                     dest: Path) -> None:
    """Sample the imported clip at actual source times, including variable frame durations."""
    length = clock.time(stop) - clock.time(start)
    times = (clock.ticks[start:stop] - clock.ticks[start]) * float(clock.base)
    # Scale the timeline only for a small rounding difference in the two clip durations.
    times *= timeline.time(timeline.count) / length
    ticks = timeline.ticks[:-1] * float(timeline.base)
    right = np.clip(np.searchsorted(ticks, times), 0, timeline.count - 1)
    left = np.maximum(right - 1, 0)
    wanted = (np.arange(timeline.count) if timeline.count == stop - start else
              np.where(times - ticks[left] < ticks[right] - times, left, right))
    with av.open(str(path)) as src, av.open(str(dest), "w") as out:
        stream = out.add_stream("libx264", rate=24)
        stream.codec_context.width, stream.codec_context.height = timeline.width, timeline.height
        stream.codec_context.pix_fmt = "yuv420p"
        stream.codec_context.options = {"crf": "10", "preset": "fast", "bf": "0"}
        pos = 0
        for i, frame in enumerate(src.decode(video=0)):
            while pos < len(wanted) and wanted[pos] == i:
                frame.pts, frame.time_base = pos, Fraction(1, 24)
                frame.pict_type = av.video.frame.PictureType.NONE
                out.mux(stream.encode(frame))
                pos += 1
            if pos == len(wanted):
                break
        out.mux(stream.encode())


async def conform_animation(clip: Path, clock: Timeline, start: int, stop: int, dest: Path) -> None:
    """Accept one complete section. Discard any audio and never pad missing footage with a still."""
    probe = await media.probe_media(clip)
    if not probe.has_video:
        raise media.MediaError("Choose an animated video clip.")
    timeline = await asyncio.to_thread(scan, clip, False)
    length = clock.time(stop) - clock.time(start)
    exact = timeline.count == stop - start
    if exact and probe.video_codec == "h264":
        await media._run_cmd([
            media._require_tool("ffmpeg"), "-v", "error", "-y", "-i", str(clip), "-map", "0:v:0",
            "-an", "-map_metadata", "-1", "-map_chapters", "-1", "-c:v", "copy", str(dest),
        ])
    elif exact or abs(timeline.time(timeline.count) - length) <= max(0.09, length * 0.02):
        await asyncio.to_thread(_match_animation, clip, timeline, clock, start, stop, dest)
    else:
        raise media.MediaError(
            f"Choose just the animated section for frames {start + 1}–{stop} "
            f"({length:.3f} s or {stop - start} frames). The selected clip has {timeline.count} frames."
        )
    check = await asyncio.to_thread(scan, dest, False)
    if check.count != stop - start:
        raise media.MediaError("The animation could not be matched to every source frame.")
    if not check.views.any() and clock.views[start:stop].any():
        raise media.MediaError("The selected clip is black. Choose a visible animation for this section.")


def shot_boundaries(clock: Timeline, ranges: list[tuple[int, int]]) -> list[int]:
    result = []
    for start, stop in ranges:
        result.append(start)
        result.extend(start + n for n in cuts(clock.views[start:stop]) if 3 < n < stop - start - 3)
    return [*result, ranges[-1][1]]


def frame_map(clock: Timeline, start: int, stop: int, result: Timeline, lead: int = LEAD) -> np.ndarray:
    """Match nearby hard cuts. Never pull a frame over a matched shot boundary."""
    n = stop - start
    if not lead and result.count == n:
        return np.arange(n)
    source = clock.views[start:stop]
    generated = cuts(result.views)
    # Keep the original cadence even if the model drops frames from the padded end.
    first = min(lead, max(0, result.count - n))
    last = min(result.count, first + n)
    anchors = [(0, first)]
    for i in cuts(source):
        target = first + i
        nearby = [j for j in generated if anchors[-1][1] < j < last and abs(j - target) <= 5]
        if nearby:
            anchors.append((i, min(nearby, key=lambda j: abs(j - target))))
    anchors.append((n, last))
    indices = np.empty(n, dtype=np.int64)
    for (a, x), (b, y) in zip(anchors, anchors[1:]):
        # A one-frame shift is common. Correct it at the quietest instant within this shot.
        delta = (y - x) - (b - a)
        if abs(delta) == 1 and b - a >= 4:
            motion = np.abs(np.diff(source[a:b].astype(np.float32), axis=0)).mean(axis=(1, 2))
            where = int(np.argmin(motion[1:-1])) + 2
            indices[a:b] = np.arange(x, x + b - a)
            indices[a + where:b] += delta
        else:
            indices[a:b] = np.rint(np.linspace(x, y - 1, b - a))
    return indices


def fade_envelope(views: np.ndarray, rendered: np.ndarray) -> np.ndarray:
    """Restore a missing edge fade. Don't darken an already correct model fade twice."""
    gain = np.ones(len(views), dtype=np.float32)
    for reverse in (False, True):
        sl = slice(None, None, -1 if reverse else 1)
        edge = np.percentile(views[sl][:90], 98, axis=(1, 2))
        if len(edge) < 5 or edge[0] > 12:
            continue
        end = 1
        while end < len(edge) and edge[end] >= edge[end - 1] - 2:
            if end >= 4 and edge[end] > 48 and edge[end] - edge[end - 3] <= 2:
                break
            end += 1
        if end < 5 or edge[end - 1] < 48:
            continue
        ref = edge[:end] / edge[end - 1]
        gen = np.percentile(rendered[sl][:end], 98, axis=(1, 2))
        ratio = ref * max(gen[-1], 1) / np.maximum(gen, 1)
        gain[sl][:end] = np.clip(ratio, 0, 1)
    return gain


def _palette(pixels: np.ndarray) -> np.ndarray:
    samples = pixels.reshape((-1, 3)).astype(np.float32)
    # Warm accents and letterboxing should not set the background lighting.
    neutral = samples[(samples[:, 0] <= samples[:, 2] + 24) & (samples.max(axis=1) > 8)]
    if len(neutral) > len(samples) // 4:
        samples = neutral
    return np.percentile(samples, [1, 5, 15, 30, 45, 60, 75, 87, 95, 98, 99.5], axis=0)


def _tone_curves(original: np.ndarray, rendered: np.ndarray, boundaries: list[int]) -> np.ndarray:
    """Correct brightened or daylight shots. Interpolate within a shot, never across a cut."""
    curves = np.zeros((len(original), 3, 256), dtype=np.float32)
    levels = np.arange(256)
    kernel = np.hanning(19)
    for a, b in zip(boundaries, boundaries[1:]):
        prev = a
        for i in [*range(a, b - 1, 6), b - 1]:
            window = slice(max(a, i - 16), min(b, i + 17))
            src, dst = original[window], rendered[window]
            strength = np.clip((dst.mean() - src.mean() - 7) / 25, 0, 0.94)
            if strength:
                target, base = _palette(src), _palette(dst)
                for k in range(3):
                    values = np.interp(levels, np.r_[0, base[:, k], 255], np.r_[0, target[:, k], 255])
                    smooth = np.convolve(np.pad(values, 9, mode="edge"), kernel / kernel.sum(), mode="valid")
                    curves[i, k] = (smooth - levels) * strength
            if i > prev:
                curves[prev:i + 1] = np.linspace(curves[prev], curves[i], i - prev + 1)
            prev = i
    return curves


def _grade(frame: av.VideoFrame, curve: np.ndarray | None, gain: float) -> av.VideoFrame:
    if curve is None and gain >= 0.999:
        return frame
    pixels = frame.to_ndarray(format="rgb24")
    rgb = pixels.astype(np.float32)
    if curve is not None:
        r, g, b = rgb.transpose(2, 0, 1)
        warm = np.clip((r - b - 4) / 40, 0, 1) * np.clip((r - g) / 22, 0, 1)
        strength = (1 - 0.84 * warm) * np.clip((r + g + b) / 100, 0, 1)
        for k in range(3):
            rgb[:, :, k] += curve[k][pixels[:, :, k]] * strength
    rgb = np.clip(np.rint(rgb * gain), 0, 255).astype(np.uint8)
    return av.VideoFrame.from_ndarray(rgb, format="rgb24").reformat(format="yuv420p")


def _encode(clock: Timeline, parts: list[tuple[int, int, Path]], target: Path,
            overrides: dict[int, Path], selected: np.ndarray, corrections: continuity.Track = ()) -> None:
    """Decode each take once. Duplicate/drop by the time map, never pad a short scene with a still."""
    with (av.open(str(target), "w", options={"movflags": "+faststart"}) as out,
          closing(continuity.drawings(corrections)) as drawings):
        drawing = next(drawings, None)
        stream = out.add_stream("libx264", rate=clock.rate.limit_denominator(100000))
        stream.time_base = stream.codec_context.time_base = clock.base
        stream.codec_context.pix_fmt = "yuv420p"
        stream.codec_context.options = {"crf": "15", "preset": "fast", "bf": "0"}
        cursor = 0
        durations = dict(zip(clock.ticks[:-1], np.diff(clock.ticks)))

        def mux(packets):
            for packet in packets:
                packet.duration = int(durations[packet.pts])
                out.mux(packet)

        def emit(frame):
            nonlocal cursor, drawing
            if drawing and drawing[0] == cursor:
                # Advance the layer even on traced frames. It belongs only to the animated take.
                if not selected[cursor]:
                    frame = continuity.composite(frame, drawing[1])
                drawing = next(drawings, None)
            frame.pts = int(clock.ticks[cursor])
            frame.time_base = clock.base
            frame.duration = int(clock.ticks[cursor + 1] - clock.ticks[cursor])
            frame.pict_type = av.video.frame.PictureType.NONE
            mux(stream.encode(frame))
            cursor += 1

        for start, stop, path in parts:
            if start != cursor or not start < stop <= clock.count:
                raise media.MediaError("The remake sections have a gap or an overlap.")
            section = slice(start, stop)
            generated = scan(path)
            count = stop - start
            if generated.count < count - 4 or generated.count > input_count(count) + 4:
                raise media.MediaError("The returned clip has an unexpected frame count. It is saved for review.")
            indices = frame_map(clock, start, stop, generated, LEAD if generated.count != count else 0)
            original = clock.views[section]
            gain = fade_envelope(original, generated.views[indices])
            curves = None
            if generated.count != len(indices) and clock.swatches is not None:
                boundaries = [0, *cuts(original), len(indices)]
                curves = _tone_curves(clock.swatches[section], generated.swatches[indices], boundaries)
            with ExitStack() as files:
                src = files.enter_context(av.open(str(path)))
                alternate = None
                if start in overrides:
                    local = files.enter_context(av.open(str(overrides[start])))
                    alternate = local.decode(video=0)
                video = src.streams.video[0]
                video.codec_context.thread_type = "AUTO"
                position = 0
                for index, frame in enumerate(src.decode(video)):
                    if not cursor:
                        stream.codec_context.width, stream.codec_context.height = frame.width, frame.height
                    if (frame.width, frame.height) != (stream.codec_context.width, stream.codec_context.height):
                        raise media.MediaError("The returned clips have different dimensions.")
                    while position < len(indices) and indices[position] == index:
                        trace = next(alternate, None) if alternate is not None else None
                        if selected[cursor]:
                            if trace is None:
                                raise media.MediaError("The local version is missing a frame.")
                            emit(trace)
                        else:
                            curve = curves[position] if curves is not None and curves[position].any() else None
                            emit(_grade(frame, curve, gain[position]))
                        position += 1
                    if position == len(indices):
                        break
                if position != len(indices):
                    raise media.MediaError("A returned video is missing frames.")
        if cursor != clock.visible_end:
            raise media.MediaError("The video sections did not cover the visible source.")
        if drawing:
            raise media.MediaError("A correction falls outside the visible source or overlaps another one.")
        if cursor < clock.count:
            black = av.VideoFrame.from_ndarray(np.zeros((stream.codec_context.height, stream.codec_context.width, 3), np.uint8), format="rgb24")
            black = black.reformat(format="yuv420p")
            while cursor < clock.count:
                emit(black)
        mux(stream.encode(None))


async def finish(clock: Timeline, parts: list[tuple[int, int, Path]], audio: Path | None, output: Path,
                 overrides: dict[int, Path] | None = None, intervals: tuple[tuple[int, int], ...] = (),
                 *, corrections: continuity.Track = ()) -> None:
    """Combine full-video takes and the untouched project track. Commit only after checking every PTS."""
    selected = np.zeros(clock.count, dtype=bool)
    for start, stop in intervals:
        selected[start:stop] = True
    output.parent.mkdir(parents=True, exist_ok=True)
    video = output.with_suffix(".picture.mp4")
    stage = output.with_suffix(".partial.mp4")
    try:
        await asyncio.to_thread(_encode, clock, parts, video, overrides or {}, selected, corrections)
        if audio:
            await media._run_cmd([media._require_tool("ffmpeg"), "-y", "-v", "error", "-i", str(video),
                                  "-i", str(audio), "-map", "0:v:0", "-map", "1:a:0", "-c", "copy",
                                  "-movflags", "+faststart", str(stage)])
        else:
            os.replace(video, stage)
        await asyncio.to_thread(verify, clock, stage)
        if audio and await asyncio.to_thread(audio_digest, audio) != await asyncio.to_thread(audio_digest, stage):
            raise media.MediaError("The original audio did not survive the export unchanged.")
        os.replace(stage, output)
    finally:
        video.unlink(missing_ok=True)
        stage.unlink(missing_ok=True)


def audio_digest(path: Path) -> bytes:
    digest = hashlib.sha256()
    with av.open(str(path)) as src:
        for packet in src.demux(src.streams.audio[0]):
            if packet.pts is not None:
                digest.update(str(packet.pts * packet.time_base).encode())
                digest.update(packet)
    return digest.digest()


def verify(clock: Timeline, path: Path) -> None:
    check = scan(path, False)
    if check.count != clock.count or not np.allclose(
        check.ticks * float(check.base), clock.ticks * float(clock.base), rtol=0, atol=0.00001,
    ):
        raise media.MediaError("The exported video did not match the source frame timestamps.")


async def compare(source: Path, film: Path, dest: Path, clock: Timeline) -> None:
    """Source left, remake right. Use just the finished soundtrack, even if it ends after the picture."""
    height = min(480, clock.height) // 2 * 2
    width = round(height * clock.width / clock.height / 2) * 2
    fit = f"scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1"
    with av.open(str(source)) as left, av.open(str(film)) as right:
        src = left.streams.video[0].codec_context
        dst = right.streams.video[0].codec_context
        # Avoid swscale's intermediate 8-bit RGB conversion. It darkens the right pane when
        # stacking a BT.709 source with an untagged, limited-range BT.601 render.
        convert = src.colorspace == 1 and dst.colorspace in (2, 5, 6) and dst.color_range != 2
        has_audio = bool(right.streams.audio)
    color = "colormatrix=bt601:bt709,setparams=range=tv:colorspace=bt709," if convert else ""
    stage = dest.with_suffix(".partial.mp4")
    try:
        await media._run_cmd([
            media._require_tool("ffmpeg"), "-v", "error", "-y", "-i", str(source), "-i", str(film),
            "-filter_complex", f"[0:v:0]setpts=PTS-STARTPTS,{fit}[a];[1:v:0]setpts=PTS-STARTPTS,{color}{fit}[b];[a][b]hstack[v]",
            "-map", "[v]", "-map", "1:a:0?", "-c:a", "copy", "-fps_mode", "passthrough",
            "-enc_time_base", str(clock.base), "-c:v", "libx264", "-preset", "fast", "-crf", "16",
            "-pix_fmt", "yuv420p", "-bf", "0", "-movflags", "+faststart", str(stage),
        ])
        await asyncio.to_thread(verify, clock, stage)
        if has_audio and await asyncio.to_thread(audio_digest, film) != await asyncio.to_thread(audio_digest, stage):
            raise media.MediaError("The comparison soundtrack changed during export.")
        os.replace(stage, dest)
    finally:
        stage.unlink(missing_ok=True)


def index_times(path: Path) -> np.ndarray:
    """Read real presentation times without decoding the movie on each frame step."""
    with av.open(str(path)) as src:
        stream = src.streams.video[0]
        ticks = np.array(sorted(p.pts for p in src.demux(stream) if p.pts is not None), dtype=np.int64)
        if not len(ticks):
            raise media.MediaError("No frames found for preview.")
        return (ticks - ticks[0]) * float(stream.time_base)


def preview(path: Path, at: float, target: Path) -> dict:
    """Seek to the keyframe before this PTS and decode forward. Use the same PTS on both sides."""
    with av.open(str(path)) as src:
        video = src.streams.video[0]
        pts = (video.start_time or 0) + round(at / float(video.time_base))
        src.seek(pts, stream=video, backward=True)
        for frame in src.decode(video):
            if frame.pts is None or frame.pts < pts:
                continue
            if frame.pts - pts > 1:
                raise media.MediaError("A preview frame is missing at this time.")
            image = frame.to_image()
            image.thumbnail((840, 640))
            target.write_bytes(image.convert("RGBA").tobytes())
            return {"path": str(target), "w": image.width, "h": image.height}
    raise media.MediaError("Cannot read this preview frame.")
