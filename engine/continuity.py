"""Local transparent corrections on the original presentation frame grid."""

from __future__ import annotations

import hashlib
import tempfile
from collections.abc import Iterator
from pathlib import Path

import av
import numpy as np
from PIL import Image

import media
from models import FrameCorrection, Remake

Track = tuple[tuple[int, int, Path], ...]


def path(root: Path, key: str) -> Path:
    return root / "work" / "remakes" / "corrections" / f"{key}.mov"


def _digest(clip: Path) -> str:
    with clip.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _check_aspect(w: int, h: int, width: int, height: int) -> None:
    # Allow rounding to an even number of pixels at e.g. 854x480 vs 1920x1080.
    if abs(w * height - width * h) > 2 * max(w, h, width, height):
        raise media.MediaError("Use a full-frame transparent movie with the same aspect ratio as the remake.")


def import_clip(root: Path, clip: Path, start: int, limit: int, width: int, height: int) -> FrameCorrection:
    """Keep a lossless silent copy. Each drawing is one source frame, even on a VFR timeline."""
    folder = path(root, "").parent
    folder.mkdir(parents=True, exist_ok=True)
    count = 0
    painted = False
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        saved = Path(temp) / "layer.mov"
        with av.open(str(clip)) as src, av.open(str(saved), "w") as dst:
            if not src.streams.video:
                raise media.MediaError("The selected file has no video.")
            video = src.streams.video[0]
            stream = dst.add_stream("qtrle", rate=video.average_rate or 24)
            codec = stream.codec_context
            codec.pix_fmt = "argb"
            for frame in src.decode(video):
                if start + count >= limit:
                    raise media.MediaError("The correction continues past the end of this shot.")
                if not count:
                    _check_aspect(frame.width, frame.height, width, height)
                    codec.width, codec.height = frame.width, frame.height
                if not any(c.is_alpha for c in frame.format.components):
                    raise media.MediaError("Choose a movie with transparency, such as ProRes 4444 with alpha.")
                drawing = frame.reformat(format="argb")
                alpha = drawing.to_ndarray()[:, :, 0]
                if alpha.min() == 255:
                    raise media.MediaError("Keep the area outside the correction transparent on every frame.")
                painted |= bool(alpha.any())
                drawing.pts = count
                drawing.time_base = stream.codec_context.time_base or 1 / stream.average_rate
                for packet in stream.encode(drawing):
                    dst.mux(packet)
                count += 1
            if not painted:
                raise media.MediaError("The correction contains no visible drawings.")
            for packet in stream.encode():
                dst.mux(packet)
        key = _digest(saved)
        saved.replace(path(root, key))
    return FrameCorrection(start=start, stop=start + count, clip_id=key)


def track(root: Path, take: Remake) -> Track:
    result = []
    end = 0
    for item in sorted(take.corrections, key=lambda c: c.start):
        if not end <= item.start < item.stop <= take.parts[-1].stop:
            raise media.MediaError("Corrections must stay within the visible footage and cannot overlap.")
        clip = path(root, item.clip_id)
        if not clip.is_file() or _digest(clip) != item.clip_id:
            raise media.MediaError(f"Missing or changed correction for frames {item.start + 1}–{item.stop}.")
        result.append((item.start, item.stop, clip))
        end = item.stop
    return tuple(result)


def drawings(track: Track) -> Iterator[tuple[int, av.VideoFrame]]:
    """At most one open movie and one pending drawing, regardless of film length."""
    for start, stop, clip in track:
        with av.open(str(clip)) as src:
            images = src.decode(video=0)
            for index in range(start, stop):
                image = next(images, None)
                if image is None:
                    raise media.MediaError("The correction is missing drawings.")
                yield index, image
            if next(images, None) is not None:
                raise media.MediaError("The correction has extra drawings.")


def composite(frame: av.VideoFrame, image: av.VideoFrame) -> av.VideoFrame:
    """Blend after color matching. Leave unpainted YUV samples and repeated input frames untouched."""
    w, h = frame.width, frame.height
    layer = Image.fromarray(image.to_ndarray(format="rgba"))
    if layer.size != (w, h):
        _check_aspect(*layer.size, w, h)
        # Pillow resizes RGBA in premultiplied space, preserving antialiased contours.
        layer = layer.resize((w, h), Image.Resampling.LANCZOS)
    box = layer.getbbox()
    if not box:
        return frame
    x, y, right, bottom = box
    x, y, right, bottom = x & ~1, y & ~1, (right + 1) & ~1, (bottom + 1) & ~1
    tile = layer.crop((x, y, right, bottom))
    alpha = np.asarray(tile.getchannel("A"), dtype=np.int32)
    color = av.VideoFrame.from_image(tile.convert("RGB")).to_ndarray(format="yuv444p")
    pixels = frame.to_ndarray(format="yuv420p").copy()
    chroma = pixels[h:].reshape(2, h // 2, w // 2)
    for k, plane in enumerate((pixels[:h], *chroma)):
        scale = 1 if k == 0 else 2
        region = plane[y // scale:bottom // scale, x // scale:right // scale]
        delta = color[k].astype(np.int32) * alpha
        weight = alpha
        if scale == 2:
            # Chroma belongs to a 2x2 block. Weight color before subsampling to avoid black fringes.
            shape = (region.shape[0], 2, region.shape[1], 2)
            delta = delta.reshape(shape).sum(axis=(1, 3))
            weight = alpha.reshape(shape).sum(axis=(1, 3))
        maximum = 255 * scale * scale
        region[:] = (delta + region * (maximum - weight) + maximum // 2) // maximum
    return av.VideoFrame.from_ndarray(pixels, format="yuv420p")
