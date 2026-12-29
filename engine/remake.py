"""Whole-video Seedance edits. Only an approved plan may enter render()."""

from __future__ import annotations

import asyncio
import hashlib
import sys
import tempfile
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

import continuity
import media
import remake_timing as timing
from mcp_client import HiggsfieldMCPClient, RemakeDeclined, RemakeFailed
from models import FrameCorrection, Project, Remake, RemakePart, Resolution


def edit_prompt(style: str) -> str:
    look = {
        "1990s Retro Cel": ("refined hand-inked 1990s Japanese cel animation, with crisp thin ink outlines, "
                            "restrained two-tone cel shadows and subtle painted backgrounds"),
        "Action": "hand-drawn action anime with bold contour lines and sharp cel shadows",
    }.get(style, style)
    return (
        f"Perform a strict frame-by-frame rotoscope of the input video. Change only the drawing style to {look}."
        " Trace the exact pixels of the existing composition and motion. Keep the original palette, lighting, "
        "shadows, skin tones, reflections and color accents. Match the original people's features, "
        "apparent age, wardrobe, hair, gaze, pose and expression at each moment. Preserve every gesture, hand "
        "position, prop, eyeglass, background detail and moving reflection. Track each object's identity, "
        "count, shape, holder and purpose across frames. Keep a tool distinct from the object it touches. "
        "When objects overlap or pass between hands or lips, preserve occlusion and release. Never duplicate, "
        "swap or merge props. Keep empty hands empty. Follow every cut at the same "
        "instant, including fast cuts, original fades, dissolves and all superimposed pictures. Preserve all "
        "existing graphics and lettering in their exact positions at their original times. Keep the same "
        "framing, focal length, camera trajectory, aspect ratio, motion speed and exposure. No invented shots, "
        "no inserts, no new text, no extra characters, no reinterpretation, no dialogue. Only redraw surfaces "
        "in place."
    )


def _direction(p: Project, key: str, start: int, stop: int) -> str:
    """Refer to time inside the uploaded 24 fps edit, including its leading handles."""
    lines = []
    for cue in sorted(p.continuity, key=lambda c: c.start):
        a, b = max(start, cue.start), min(stop, cue.stop)
        if cue.source_key == key and a < b:
            first, last = (a - start + timing.LEAD) / 24, (b - start + timing.LEAD) / 24
            lines.append(f"\n{first:.2f}–{last:.2f}s: {cue.text}")
    return "\nSource action in this clip:" + "".join(lines) if lines else ""


@lru_cache(maxsize=24)
def _source_key(path: Path, size: int, modified_ns: int) -> str:
    # Stable across moving or copying a project. Avoid hashing a large movie on every UI update.
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def source_key(source: Path) -> str:
    stat = source.stat()
    return _source_key(source, stat.st_size, stat.st_mtime_ns)


def current(p: Project, source: Path) -> list[Remake]:
    """Most recent first. Keep previous styles and source versions on disk."""
    if not p.remakes:
        return []
    key = source_key(source)
    return [r for r in reversed(p.remakes) if r.source_key == key and r.style == p.style_preset]


def editable_shots(take: Remake) -> set[int]:
    return {start for start in take.boundaries[:-1]
            if any(part.start <= start < part.stop and (not part.local or part.animation_id)
                   for part in take.parts)}


def output(root: Path, take: Remake, *, comparison: bool = False) -> Path:
    name = "remake"
    if take.traced:
        key = hashlib.sha256(str(sorted(take.traced)).encode()).hexdigest()[:10]
        name = "source-motion" if set(take.traced) == editable_shots(take) else f"mix-{key}"
    if comparison:
        name = "compare" if not take.traced else f"compare-{name}"
    folder = root / "output" / "remakes" / str(take.uid)
    # Replacing a filtered section must invalidate both the comparison and every cached mix.
    edits = [(part.start, part.animation_id) for part in take.parts if part.animation_id]
    if edits:
        version = hashlib.sha256(str(edits).encode()).hexdigest()[:12]
        folder /= f"animated-{version}"
    if take.corrections:
        layers = sorted((item.start, item.stop, item.clip_id) for item in take.corrections)
        version = hashlib.sha256(str(layers).encode()).hexdigest()[:12]
        folder /= f"corrected-{version}"
    return folder / f"{name}-{take.resolution.value}.mp4"


def raw(root: Path, take: Remake, index: int) -> Path:
    return root / "work" / "remakes" / str(take.uid) / f"take-{index + 1:03}.mp4"


def animation(root: Path, part: RemakePart) -> Path:
    return root / "work" / "remakes" / "animations" / f"{part.animation_id}.mp4"


async def add_animation(root: Path, clock: timing.Timeline, part: RemakePart, clip: Path,
                        name: str = "Imported animation") -> None:
    """Store a silent copy in the project. Never modify the selected movie or a paid take."""
    folder = animation(root, part).parent
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        saved = Path(tmp) / "animation.mp4"
        await timing.conform_animation(clip, clock, part.start, part.stop, saved)
        key = await asyncio.to_thread(source_key, saved)
        saved.replace(folder / f"{key}.mp4")
    part.animation_id = key
    part.animation_name = name
    part.trace_approved = False


def missing(take: Remake) -> int | None:
    """The first unresolved section. Completed older projects may contain automatic filters."""
    return next((i for i, part in enumerate(take.parts) if part.needs_animation), None)


def repair_section(root: Path, take: Remake) -> int | None:
    """An unfinished section, an unavailable replacement or a previously filtered section."""
    for i, part in enumerate(take.parts):
        if part.animation_id:
            if not animation(root, part).is_file():
                return i
        elif part.needs_animation or (take.complete and part.local):
            return i
    return None


def available(root: Path, take: Remake) -> bool:
    return take.complete and output(root, take).is_file()


def linked(take: Remake, other: Remake, item: FrameCorrection) -> bool:
    """Only a final derived from the same draft performance can share its tracked artwork."""
    if (take.source_key, take.style, take.frames) != (other.source_key, other.style, other.frames):
        return False

    def origin(r: Remake) -> tuple | None:
        for part in r.parts:
            if part.start <= item.start < item.stop <= part.stop:
                if part.animation_id:
                    return part.start, part.stop, "animation", part.animation_id
                job = part.draft_job_id if r.resolution == Resolution.FINAL_1080P else part.job_id
                if job and not part.local:
                    return part.start, part.stop, "draft", job
        return None

    key = origin(take)
    return bool(key and key == origin(other))


def corrected(take: Remake, item: FrameCorrection, remove: bool) -> Remake:
    """Build a candidate cut. Replace the project records only once all outputs verify."""
    new = take.model_copy(deep=True)
    if remove:
        new.corrections.remove(item)
    else:
        if any(c.start < item.stop and item.start < c.stop for c in take.corrections):
            raise media.MediaError("Remove the existing correction before overlapping it with another.")
        new.corrections.append(item.model_copy())
    return new


async def quote(
    client: HiggsfieldMCPClient, p: Project, source: Path, clock: timing.Timeline,
    resolution: Resolution, progress: Callable[[str], None], previous: Remake | None = None,
) -> Remake:
    """Confirm silent uploads and price all new jobs before the first paid call."""
    style = p.style_preset or "1990s Retro Cel"
    key = await asyncio.to_thread(source_key, source)
    ranges = timing.sections(clock)
    final = resolution == Resolution.FINAL_1080P
    drafts = [r for r in current(p, source) if r.resolution == Resolution.DRAFT_480P and r.complete]
    if previous:
        take = previous.model_copy(deep=True)
        if (take.style != style or take.source_key != key or take.resolution != resolution
                or ranges != [(part.start, part.stop) for part in take.parts]):
            raise media.MediaError("The saved render doesn't match this footage and style.")
        take.error = ""
        if final:
            # A saved final may predate prompt forwarding. Match the actual draft receipts,
            # even if there is a newer draft or the default style prompt has since changed.
            jobs = {(part.start, part.stop, part.draft_job_id) for part in take.parts if not part.local}
            matching = next((r for r in drafts if jobs and jobs.issubset(
                {(part.start, part.stop, part.job_id) for part in r.parts if not part.local})), None)
            if matching and matching.prompt.strip():
                take.prompt = matching.prompt
                for part, original in zip(take.parts, matching.parts):
                    if not part.local:
                        part.direction = original.direction
    else:
        draft = drafts[0] if drafts else None
        if final and (not draft or [(part.start, part.stop) for part in draft.parts] != ranges):
            raise media.MediaError("Make a matching draft before finalizing.")
        # Reuse confirmed inputs. A declined piece stays local even when the style changes.
        known = {(part.start, part.stop): part for r in p.remakes
                 if r.source_key == key and r.resolution == Resolution.DRAFT_480P for part in r.parts}
        parts = []
        with tempfile.TemporaryDirectory(prefix="studio-remake-") as folder:
            for i, (start, stop) in enumerate(ranges):
                old = draft.parts[i] if final else known.get((start, stop))
                local = bool(old and old.local)
                reuse = draft.parts[i] if draft and len(draft.parts) == len(ranges) else None
                if reuse and (reuse.start, reuse.stop) != (start, stop):
                    reuse = None
                trace = False
                if final and draft.traced:
                    shots = {s for s in draft.boundaries[:-1] if start <= s < stop}
                    if shots and shots.issubset(draft.traced):
                        local = True  # Never pay to finalize a clip the user entirely replaced.
                        trace = True
                if final and old.local and not old.animation_id and old.trace_approved:
                    trace = True
                mid = old.media_id if old else ""
                if not final and not local and not mid:
                    progress(f"Sending silent video {i + 1}/{len(ranges)}")
                    prepared = await timing.prepare(source, clock, start, stop, Path(folder) / f"part-{i}.mp4")
                    mid = await client.upload_local_video(prepared)
                part = RemakePart(start=start, stop=stop, media_id=mid, price=0, local=local,
                                  trace_approved=trace, draft_job_id=old.job_id if final and not local else "")
                if not local:
                    part.direction = old.direction if final else _direction(p, key, start, stop)
                if local and not trace and reuse and reuse.animation_id:
                    part.animation_id, part.animation_name = reuse.animation_id, reuse.animation_name
                parts.append(part)
        prompt = draft.prompt if final and draft.prompt.strip() else edit_prompt(style)
        take = Remake(source_key=key, style=style, prompt=prompt, resolution=resolution,
                      frames=clock.count, parts=parts, audio=bool(p.use_original_audio))
        if final:
            take.boundaries = draft.boundaries.copy()
            take.traced = sorted(set(draft.traced) & editable_shots(take))
            take.corrections = [item.model_copy() for item in draft.corrections
                                if linked(take, draft, item)]
    for i, part in enumerate(take.parts, 1):
        if not part.local and not part.job_id and not part.submitted:
            progress(f"Pricing video {i}/{len(take.parts)}")
            part.price = await client.estimate_remake(take.params(part))
    return take


async def _local_clip(source: Path, clock: timing.Timeline, part: RemakePart, dest: Path,
                      dimensions: tuple[int, int]) -> None:
    """Apply the source filter only when the user has explicitly selected it."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as folder:
        prepared = await timing.prepare(source, clock, part.start, part.stop, Path(folder) / "reference.mp4")
        temp = Path(folder) / "local.mp4"
        width, height = dimensions
        await media._run_cmd([
            sys.executable, "-B", str(Path(__file__).with_name("cel.py")), str(prepared), str(timing.LEAD),
            str(part.stop - part.start), str(temp), str(width), str(height), media._require_tool("ffmpeg"),
        ])
        temp.replace(dest)


async def _animation_clip(root: Path, part: RemakePart, dimensions: tuple[int, int]) -> Path:
    path = animation(root, part)
    if not path.is_file() or await asyncio.to_thread(source_key, path) != part.animation_id:
        raise media.MediaError(f"Missing or changed animation for frames {part.start + 1}–{part.stop}.")
    probe = await media.probe_media(path)
    if dimensions == (probe.width, probe.height):
        return path
    width, height = dimensions
    fitted = path.with_name(f"{part.animation_id}-{width}x{height}.mp4")
    if not fitted.is_file():
        with tempfile.TemporaryDirectory(dir=path.parent) as folder:
            temp = Path(folder) / "fit.mp4"
            await media._run_cmd([
                media._require_tool("ffmpeg"), "-v", "error", "-y", "-i", str(path), "-an", "-vf",
                f"scale={width}:{height}:force_original_aspect_ratio=decrease:flags=lanczos,"
                f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1",
                "-fps_mode", "passthrough", "-pix_fmt", "yuv420p", "-c:v", "libx264",
                "-crf", "11", "-preset", "fast", "-bf", "0", str(temp),
            ])
            if (await asyncio.to_thread(timing.scan, temp, False)).count != part.stop - part.start:
                raise media.MediaError("Resizing the animation changed its frame count.")
            temp.replace(fitted)
    return fitted


async def render(
    client: HiggsfieldMCPClient, p: Project, root: Path, source: Path, clock: timing.Timeline, take: Remake,
    save: Callable[[Project], None], progress: Callable[[str], None],
) -> None:
    """Persist before and after each paid call. Never replay a submission with unknown outcome."""
    if take.source_key != await asyncio.to_thread(source_key, source) or take.frames != clock.count:
        raise media.MediaError("The source changed. Read the footage again.")
    audio = root / p.original_audio_path if take.audio and p.original_audio_path else None
    if take.audio and (not audio or not audio.is_file()):
        raise media.MediaError("Read the footage again to recover the original audio.")
    if take.error or not any(r is take for r in p.remakes):
        raise media.MediaError("Approve this render before starting it.")
    save(p)
    if missing(take) is not None:
        return
    if take.corrections:
        await asyncio.to_thread(continuity.track, root, take)
    for part in take.parts:
        if part.animation_id and not animation(root, part).is_file():
            raise media.MediaError("Restore the saved animation before starting another paid edit.")
    for i, part in enumerate(take.parts):
        path = raw(root, take, i)
        if part.local:
            continue
        label = f"{i + 1}/{len(take.parts)}"
        try:
            if not part.job_id:
                if part.submitted:
                    raise media.MediaError("A previous submission has no receipt. It won't be sent again.")
                progress(f"Starting video edit {label}")
                params = take.params(part)
                current_price = await client.estimate_remake(params)
                if current_price > part.price:
                    raise RemakeFailed("The price increased. Get a fresh quote to continue.")
                part.price = current_price
                part.submitted = True
                save(p)
                part.job_id = await client.submit_remake(params)
                save(p)
            if not path.is_file() or not path.stat().st_size:
                progress(f"Checking video edit {label}")
                await client.download_remake(part.job_id, path, lambda text: progress(f"{text} · {label}"))
            if not part.charged:
                p.credits_spent = round(p.credits_spent + part.price, 8)
                part.charged = True
                save(p)
        except RemakeDeclined:
            # Keep the receipt, pause before spending anything else and never retry this section.
            part.local = True
            save(p)
            return
        except RemakeFailed as exc:
            if not part.charged:
                part.job_id = ""
                part.submitted = False
            take.error = str(exc)[:240] or "Higgsfield could not finish this video."
            save(p)
            raise
    await assemble(p, root, source, clock, take, progress)
    save(p)


async def assemble(p: Project, root: Path, source: Path, clock: timing.Timeline, take: Remake,
                   progress: Callable[[str], None]) -> None:
    """Rebuild from saved assets only. An absent animation is never a request to filter the source."""
    if take.source_key != await asyncio.to_thread(source_key, source) or take.frames != clock.count:
        raise media.MediaError("The source changed. Read the footage again.")
    audio = root / p.original_audio_path if take.audio and p.original_audio_path else None
    if take.audio and (not audio or not audio.is_file()):
        raise media.MediaError("Read the footage again to recover the original audio.")
    dimensions = None
    for i, part in enumerate(take.parts):
        if not part.local:
            path = raw(root, take, i)
            if not path.is_file():
                raise media.MediaError(f"Restore the saved video for section {i + 1} to rebuild this cut.")
            if not dimensions:
                probe = await media.probe_media(path)
                dimensions = (probe.width, probe.height)
    if not dimensions:
        scale = (480 if take.resolution == Resolution.DRAFT_480P else 1080) / min(clock.height, clock.width)
        dimensions = (2 * round(clock.width * scale / 2), 2 * round(clock.height * scale / 2))
    paths = []
    for i, part in enumerate(take.parts):
        path = raw(root, take, i)
        if part.animation_id:
            path = await _animation_clip(root, part, dimensions)
        elif part.local:
            if not part.trace_approved and not (take.complete and path.is_file()):
                raise media.MediaError(f"Animation is missing for frames {part.start + 1}–{part.stop}.")
            if not path.is_file():
                progress(f"Filtering source section {i + 1}/{len(take.parts)}")
                await _local_clip(source, clock, part, path, dimensions)
        paths.append((part.start, part.stop, path))
    progress("Matching source frames")
    take.boundaries = timing.shot_boundaries(clock, [(part.start, part.stop) for part in take.parts])
    # Keep the full render as well as the chosen mix so the user can restore a shot.
    baseline = take.model_copy(update={"traced": []})
    film = output(root, baseline)
    comparison = output(root, baseline, comparison=True)
    layers = await asyncio.to_thread(continuity.track, root, take)
    await timing.finish(clock, paths, audio, film, corrections=layers)
    if p.source_credit:
        (film.parent / "CREDITS.txt").write_text(p.source_credit + "\n", encoding="utf-8")
    if take.traced:
        await switch_motion(root, source, baseline, set(take.traced) & editable_shots(take), audio, progress)
        take.traced = baseline.traced
    progress("Building comparison")
    await timing.compare(source, film, comparison, clock)
    take.complete = True


async def switch_motion(
    root: Path, source: Path, take: Remake, selected: set[int], audio: Path | None,
    progress: Callable[[str], None],
) -> None:
    """Non-destructive review edit. Neither this path nor its inverse needs an MCP connection."""
    if not selected <= editable_shots(take):
        raise media.MediaError("This shot isn't available for switching.")
    if take.audio and not audio:
        raise media.MediaError("The original soundtrack is missing.")
    new = take.model_copy(update={"traced": sorted(selected)})
    film = output(root, new)
    comparison = output(root, new, comparison=True)
    if not film.is_file() or not comparison.is_file():
        clock = await asyncio.to_thread(timing.scan, source)
        if not film.is_file():
            probe = await media.probe_media(output(root, take))
            intervals = tuple((a, b) for a, b in zip(take.boundaries, take.boundaries[1:]) if a in selected)
            paths, overrides = [], {}
            for i, part in enumerate(take.parts):
                path = raw(root, take, i)
                if part.animation_id:
                    path = await _animation_clip(root, part, (probe.width, probe.height))
                paths.append((part.start, part.stop, path))
                if any(part.start <= a < part.stop for a in selected):
                    trace = raw(root, take, i).with_name(f"source-{i + 1:03}.mp4")
                    if not trace.is_file():
                        progress(f"Tracing source {i + 1}/{len(take.parts)}")
                        await _local_clip(source, clock, part, trace, (probe.width, probe.height))
                    overrides[part.start] = trace
            progress("Matching source motion")
            layers = await asyncio.to_thread(continuity.track, root, new)
            await timing.finish(clock, paths, audio if take.audio else None, film, overrides, intervals,
                                corrections=layers)
        progress("Building comparison")
        await timing.compare(source, film, comparison, clock)
    take.traced = new.traced


class Review:
    """Per-window playhead. Publish complete pairs only, coalescing rapid frame steps."""

    def __init__(self, cache: Path):
        self.directory = tempfile.TemporaryDirectory(dir=cache, prefix="review-")
        self.film: Path | None = None
        self.times = None
        self.frame = 0
        self.pair: dict = {}
        self._lock = asyncio.Lock()
        self._recent: list[Path] = []

    def _nearest(self, at: float) -> int:
        # Always rounding forward makes +1s followed by -1s drift on 29.97 fps footage.
        right = min(len(self.times) - 1, int(self.times.searchsorted(at)))
        if right and at - self.times[right - 1] < self.times[right] - at:
            return right - 1
        return right

    async def show(self, source: Path, film: Path, at: float, frames: int, delta: int = 0,
                   seconds: float = 0, position: float | None = None) -> None:
        async with self._lock:
            if film != self.film:
                times = await asyncio.to_thread(timing.index_times, source)
                if len(times) != frames:
                    raise media.MediaError("The source frame index has changed.")
                keep_position = self.film is not None and film.parent == self.film.parent
                self.times = times
                self.film = film
                if not keep_position:
                    self.frame = self._nearest(at)
                self.pair = {}
            if position is not None:
                self.frame = round((frames - 1) * max(0, min(1, position)))
            if seconds:
                self.frame = self._nearest(self.times[self.frame] + seconds)
            self.frame = max(0, min(frames - 1, self.frame + delta))
            wanted = self.frame
        # Let queued step commands catch up before doing another decode.
        await asyncio.sleep(0)
        async with self._lock:
            if film != self.film or wanted != self.frame or self.pair.get("frame") == wanted + 1:
                return
            at = float(self.times[wanted])
            paths = [Path(self.directory.name) / f"{uuid4()}.rgba" for _ in range(2)]
            left, right = await asyncio.gather(
                asyncio.to_thread(timing.preview, source, at, paths[0]),
                asyncio.to_thread(timing.preview, film, at, paths[1]),
            )
            self.pair = {"frame": wanted + 1, "time": f"{at:.3f} s", "left": left, "right": right}
            self._recent.extend(paths)
            while len(self._recent) > 12:
                self._recent.pop(0).unlink(missing_ok=True)
