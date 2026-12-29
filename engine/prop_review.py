"""Flag a narrow class of possible prop duplicates for human review.

Run separately from PyAV, like cel.py. Input is Studio's synchronized source | render movie.
This is shape evidence, not object recognition. Nothing in this check edits or rejects footage.
"""

from __future__ import annotations

import json
import math
import sys
from itertools import combinations
from typing import NamedTuple

import cv2


class Mark(NamedTuple):
    x: float
    y: float
    length: float
    angle: float

    def matches(self, other: Mark, tolerance: float) -> bool:
        angle = abs(self.angle - other.angle) % 180
        size = max(self.length, other.length)
        return (min(angle, 180 - angle) < 27 and size < 1.8 * min(self.length, other.length)
                and math.hypot(self.x - other.x, self.y - other.y) < tolerance * size)

    def ends(self):
        axis = math.radians(self.angle)
        return [(self.x + sign * self.length * math.cos(axis) / 2,
                 self.y + sign * self.length * math.sin(axis) / 2) for sign in (-1, 1)]


def _marks(gray, threshold: int) -> list[Mark]:
    """Short, bright, narrow shapes. Ignore text-dense frames and broad patches of light."""
    mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)[1]
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    short = min(gray.shape)
    marks = []
    for contour in contours:
        _, _, w, h = cv2.boundingRect(contour)
        if not max(6, short / 55) <= max(w, h) <= short / 7:
            continue
        (x, y), (a, b), angle = cv2.minAreaRect(contour)
        if a < b:
            a, b, angle = b, a, angle - 90
        if not max(3.8 * max(1, b), short / 55) <= a <= short / 7:
            continue
        if b > 1 and cv2.contourArea(contour) < .27 * a * b:
            continue
        marks.append(Mark(x, y, a, angle))
        if len(marks) > 48:
            return []
    return marks


def _pairs(frame):
    # The minimum channel excludes saturated highlights. Try two brightness levels for fades.
    b, g, r = cv2.split(frame)
    gray = cv2.min(b, cv2.min(g, r))
    half = gray.shape[1] // 2
    for threshold in (118, 145):
        rendered = _marks(gray[:, half:], threshold)
        if len(rendered) < 2:
            continue
        original = _marks(gray[:, :half], threshold)
        seen = [obj for obj in rendered if any(obj.matches(src, .6) for src in original)]
        if not seen:
            continue
        for a, b in combinations(rendered, 2):
            if (a in seen) == (b in seen) or max(a.length, b.length) > 1.5 * min(a.length, b.length):
                continue
            length = (a.length + b.length) / 2
            distance = math.hypot(a.x - b.x, a.y - b.y)
            if not .8 * length < distance < 3.3 * length:
                continue
            gap = min(math.dist(x, y) for x in a.ends() for y in b.ends()) / length
            if gap < 2.8:
                yield (a, b, gap) if a in seen else (b, a, gap)


def find_ranges(frames):
    """Require a sustained track where a second similar shape starts close and pulls away."""
    tracks = []
    flags = []
    for n, frame in enumerate(frames):
        tracks = [t for t in tracks if n - t[-1][0] <= 3]
        for a, b, gap in _pairs(frame):
            for track in reversed(tracks):
                last, left, right, _ = track[-1]
                if not a.matches(left, .45) or not b.matches(right, .45):
                    continue
                if last != n:
                    track.append((n, a, b, gap))
                    if len(track) > 24:
                        track.pop(0)
                    closest = min(item[3] for item in track)
                    if len(track) >= 6 and closest < .8 and gap > closest + .9:
                        # Merge simultaneous detections and consecutive frames of one gesture.
                        if flags and track[0][0] <= flags[-1][1] + 3:
                            flags[-1] = (min(track[0][0], flags[-1][0]), n + 1)
                        else:
                            flags.append((track[0][0], n + 1))
                break
            else:
                if gap < .8:
                    tracks.append([(n, a, b, gap)])
    return flags


def _read(path: str, expected: int):
    video = cv2.VideoCapture(path)
    try:
        for _ in range(expected):
            ok, frame = video.read()
            if not ok:
                raise ValueError("Could not read the entire comparison.")
            yield frame
    finally:
        video.release()


if __name__ == "__main__":
    print(json.dumps(find_ranges(_read(sys.argv[1], int(sys.argv[2])))))
