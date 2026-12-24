"""Find writing that stands at right angles to the rest of a page.

To save paper and postage, letter writers filled a sheet, gave it a quarter turn
and wrote on, straight across the lines already there. Others ran out of room and
went on in the margin, and a folded letter carries its address sideways. Shown
such a page, an AI service reads the upright lines and mostly leaves out the
others without a word. Shown the page turned, it reads those just as well. So the
pipeline looks at these pages twice, and this module tells it which they are.

The strokes of the pen give it away. In one piece of writing they lean the same
way, and few run at right angles to that. Where many do, and stand in rows
running *up* the page, someone has written with the sheet turned. The rows also
show which way it was turned: letters have more tall parts (b, d, h, l) than
tails (g, p, y), so there is more ink on the upper side of a row.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from PIL import Image

from .ink import _binarize, _smooth, _without_rules
from .models import TranscribedLine

# The longest side of the copy that is examined; the distances below are in its
# pixels.
_WORK_SIZE = 1600
_LINE = 40  # an ordinary distance between lines of writing
# Strokes within this many degrees of each other lean the same way.
_SPREAD = 22
# The page is examined in windows this many times smaller than it is, each half
# over the next, so that a note in the margin stands out as a full page does.
_WINDOWS = 5
# Turned writing takes at least this many points on the outline of the ink (a
# line of it along the page has about as many), and this share of them all.
_LEAST_POINTS = 1600
_LEAST_SHARE = 0.02


def turned_writing(image: Image.Image) -> int:
    """How far a page has to be turned clockwise to read the writing on it that
    is at right angles to the rest: 90 or 270 degrees, or 0 if there is none."""
    outline, lean = _strokes(image)
    if len(lean) < _LEAST_POINTS:
        return 0
    upright, turned = _by_lean(outline, lean)
    steps = 2 * _WINDOWS
    tops = [i * outline.shape[0] // steps for i in range(steps + 1)]
    lefts = [i * outline.shape[1] // steps for i in range(steps + 1)]
    found = above = below = 0.0
    # Strokes that lean as upright writing does count for less: figures in a table
    # and the letters of a typewriter stand in columns, too.
    for strokes, weight in ((turned, 1.0), (upright, 0.25)):
        seen = np.zeros(outline.shape, dtype=np.uint8)
        hits = np.zeros(outline.shape, dtype=np.uint8)
        for top, bottom in zip(tops, tops[2:]):
            for left, right in zip(lefts, lefts[2:]):
                window = strokes[top:bottom, left:right]
                columns = window.sum(0).astype(np.float64)
                seen[top:bottom, left:right] += 1
                # Rows running up the page show as columns. Those of print, letter
                # under letter, are finer than any line of handwriting; rows
                # across the page may be as fine as they like.
                if _unevenness(columns, 13) > max(0.1, 1.2 * _unevenness(window.sum(1), 5)):
                    hits[top:bottom, left:right] += 1
                    before, behind = _beside_rows(columns)
                    above, below = above + before, below + behind
        found += weight * float((hits[strokes] / seen[strokes]).sum())
    if found < max(_LEAST_POINTS, _LEAST_SHARE * len(lean)):
        return 0
    # Turned clockwise, the left of the page becomes its top. That is by far the
    # more common way, so the ink has to speak clearly for the other.
    return 270 if above + below > 500 and above < 0.8 * below else 90


def each_way(
    image: Image.Image, lines: list[TranscribedLine]
) -> Iterator[tuple[Image.Image, list[TranscribedLine]]]:
    """The lines that are read the same way, with the page turned so that they are
    upright, for each of the ways there are on it. Their boxes are turned with the
    page, and back again afterwards."""
    for turned in sorted({line.turned for line in lines}):
        alike = [line for line in lines if line.turned == turned]
        page = image.rotate(-turned, expand=True) if turned else image
        _turn(alike, turned, image)
        yield page, alike
        _turn(alike, -turned, page)


def _turn(lines: list[TranscribedLine], degrees: int, page: Image.Image) -> None:
    for line in lines:
        line.box = line.box.turned(degrees, *page.size)
        for word in line.words or ():
            word.box = word.box.turned(degrees, *page.size)


def _strokes(image: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    """The points on the outline of the ink, as a mask, and which way it runs at
    each of them: 0 to 180 degrees, counterclockwise from level."""
    scale = min(1.0, _WORK_SIZE / max(image.size))
    size = [max(1, round(side * scale)) for side in image.size]
    gray = np.asarray(image.convert("L").resize(size, Image.BOX), dtype=np.float32)
    ink = _binarize(gray)
    inside = ink.copy()
    for axis in (0, 1):
        for step in (1, -1):
            inside &= np.roll(ink, step, axis)
    outline = _without_rules(ink, _LINE) & ~inside
    y, x = np.nonzero(outline)
    bottom, right = gray.shape[0] - 1, gray.shape[1] - 1
    down = gray[np.minimum(y + 1, bottom), x] - gray[np.maximum(y - 1, 0), x]
    across = gray[y, np.minimum(x + 1, right)] - gray[y, np.maximum(x - 1, 0)]
    return outline, (np.degrees(np.arctan2(-down, across)) + 90) % 180


def _by_lean(outline: np.ndarray, lean: np.ndarray) -> list[np.ndarray]:
    """The points where strokes lean as they do in upright writing on this page,
    and those where they run at right angles to it, as masks."""
    points = np.bincount(lean.astype(int) % 180, minlength=180)
    around = np.concatenate([points[-_SPREAD:], points, points[:_SPREAD]])
    alike = np.convolve(around, np.ones(2 * _SPREAD + 1), mode="valid")
    # The two leans that take in the most strokes. Which one is that of upright
    # writing? Letters lean, but they never lie flat.
    upright = 25 + int((alike + np.roll(alike, -90))[25:115].argmax())
    masks = []
    for way in (upright, upright + 90):
        mask = np.zeros_like(outline)
        mask[outline] = np.abs((lean - way + 90) % 180 - 90) <= _SPREAD
        masks.append(mask)
    return masks


def _unevenness(profile: np.ndarray, fine: int) -> float:
    """How clearly ``profile``, the ink along one side of a window, rises and falls
    from line to line of writing. Ups and downs narrower than ``fine`` don't count."""
    mean = profile.mean()
    if not mean:
        return 0.0
    return float(np.square(_smooth(profile, fine) - _smooth(profile, 61)).mean() / mean**2)


def _beside_rows(profile: np.ndarray) -> tuple[float, float]:
    """How much ink lies before and how much behind the middle of the rows in
    ``profile``, where only the tall parts of letters and their tails reach."""
    ink = _smooth(profile, 5)
    wave = ink - _smooth(ink, 91)
    echo = np.correlate(wave, wave, mode="full")[len(wave) - 1:]
    pitch = next(  # the distance at which the rows repeat
        (d for d in range(16, min(120, len(echo) - 1))
         if echo[d] > 0.1 * echo[0] and echo[d - 1] < echo[d] >= echo[d + 1]), 0,
    )
    if not pitch:
        return 0.0, 0.0
    bodies = _smooth(ink, max(3, int(pitch * 0.3)))
    near, far, reach = max(2, int(pitch * 0.22)), int(pitch * 0.5), pitch // 2
    before = behind = 0.0
    for at in range(reach, len(ink) - reach):
        if bodies[at] < max(0.35 * bodies.max(), bodies[at - reach:at + reach + 1].max()):
            continue
        before += ink[max(0, at - far):at - near].sum()
        behind += ink[at + near + 1:at + far + 1].sum()
    return before, behind
