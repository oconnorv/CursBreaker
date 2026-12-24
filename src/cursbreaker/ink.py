"""Settle transcribed lines and words onto the actual writing in the page image.

The AI service says *what* a line reads and roughly *where* it is. Its boxes are
estimates: on some pages they are nearly exact, on others they drift, starting
right at the top and ending a line or more too low at the bottom. And it never
says where the individual words are. Both answers are on the page itself, so
this module looks at the ink:

1. ``_Page`` separates ink from paper, drops ruled lines, and levels the page.
2. ``_choose_rows`` decides which row of writing each line belongs to. Every line
   is tried against the rows near its box and the best *sequence* wins, judged by
   how well the line's words fit the ink there (long and short words leave a
   recognisable pattern of gaps) and by staying in step with its neighbours.
   That is what undoes drift: no single line has to be trusted, only the page as
   a whole.
3. ``_fit_words`` splits the row between the words, cutting at the real gaps in
   the ink and using each word's length only to choose *which* gaps.

Text that came without any positions, because a person typed or pasted it, first
gets rough ones from ``guess_boxes``, which sets the lengths of its lines against
the rows of writing on the page.

Nothing here reads text or changes it, and there is no API call. When the ink
can't be made sense of, lines keep the boxes they came with.

Distances are given in line spacings, so the same numbers suit any scan
resolution and any size of handwriting.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import median
from typing import Collection

import numpy as np
from PIL import Image

from .align import is_sideways
from .hocr import runs_right_to_left
from .models import OcrWord, PixelBox, TranscribedLine

# The analysis runs on a reduced copy of the page: enough to resolve the gap
# between two words, small enough to take a fraction of a second.
_WORK_SIZE = 1600

# How far from its box a line may be looked for, in line spacings.
_REACH = 2.6
# Rows closer together than this (in line spacings) are the same row.
_ROW_APART = 0.55
# How badly words may fit the ink (see ``_Fit.cost``) before the match means
# nothing. The right text on real writing scores about -0.5 and rarely over 0.5;
# text laid over mere noise scores 1.4 and up.
_POOR_FIT = 1.0
# Fewer pixels than this between lines and rows can't be told apart.
_MIN_PITCH = 6


# --------------------------------------------------------------------------- #
# The page as ink
# --------------------------------------------------------------------------- #
def _binarize(gray: np.ndarray) -> np.ndarray:
    """True where there is ink. The threshold follows the local brightness and
    contrast (Sauvola's method), so stains, shadows and faded areas don't read
    as writing. Ink also has to be a little darker than what is around it, or
    the noise in the black surround of a scan would pass for writing."""
    h, w = gray.shape
    size = max(15, h // 40) | 1
    padded = np.pad(gray, size // 2 + 1, mode="edge").astype(np.float64)

    def local_mean(values: np.ndarray) -> np.ndarray:
        c = values.cumsum(0).cumsum(1)
        total = c[size:, size:] - c[:-size, size:] - c[size:, :-size] + c[:-size, :-size]
        return total[:h, :w] / (size * size)

    mean = local_mean(padded)
    spread = np.sqrt(np.maximum(0, local_mean(padded * padded) - mean * mean))
    return gray < np.minimum(mean * (1 + 0.2 * (spread / 128 - 1)), mean - 8)


def _long_runs(mask: np.ndarray, length: int) -> np.ndarray:
    """The pixels of ``mask`` in horizontal runs at least ``length`` long."""
    h, w = mask.shape
    edges = np.diff(np.pad(mask, ((0, 0), (1, 1))).astype(np.int8), axis=1)
    ys, starts = np.nonzero(edges == 1)
    _, ends = np.nonzero(edges == -1)
    keep = ends - starts >= length
    marks = np.zeros((h, w + 1), dtype=np.int32)
    np.add.at(marks, (ys[keep], starts[keep]), 1)
    np.add.at(marks, (ys[keep], ends[keep]), -1)
    return marks.cumsum(1)[:, :w] > 0


def _without_rules(ink: np.ndarray, pitch: float) -> np.ndarray:
    """``ink`` minus ruled lines, table borders and page edges. They are long
    and straight and handwriting isn't. Left in, a rule fills every gap between
    words, and a page edge is taken for the end of the line."""
    run = max(12, int(pitch * 1.2))
    straight = _long_runs(ink, run) | _long_runs(ink.T, run).T
    # A rule or edge that wavers by a pixel is still a rule: look again with
    # the ink thickened, asking for a much longer run.
    tall, wide = ink.copy(), ink.copy()
    for d in (1, 2):
        tall[:, d:] |= ink[:, :-d]
        tall[:, :-d] |= ink[:, d:]
    wide[1:] |= ink[:-1]
    wide[:-1] |= ink[1:]
    straight |= _long_runs(tall.T, int(pitch * 2.5)).T | _long_runs(wide, int(pitch * 7))
    return ink & ~straight


def _level(ink: np.ndarray, slope: float) -> np.ndarray:
    """Slide each column up or down so tilted writing runs level."""
    if not slope:
        return ink
    out = np.zeros_like(ink)
    h, w = ink.shape
    shift = np.round((np.arange(w) - w / 2) * slope).astype(int)
    for s in np.unique(shift):
        cols = shift == s
        if s >= 0:
            out[: h - s, cols] = ink[s:, cols]
        else:
            out[-s:, cols] = ink[: h + s, cols]
    return out


def _find_slope(ink: np.ndarray) -> float:
    """The tilt (rise over run, up to about 3 degrees) that makes the rows of
    writing stand out most sharply from the space between them."""
    small = ink[: ink.shape[0] // 2 * 2, : ink.shape[1] // 2 * 2]
    small = small[::2, ::2] | small[1::2, ::2]

    def sharpness(slope: float) -> float:
        rows = _level(small, slope).sum(1).astype(np.float64)
        return float(np.square(np.diff(rows)).sum())

    best = max((s / 1000 for s in range(-50, 51, 5)), key=sharpness)
    best = max((best + s / 1000 for s in range(-4, 5)), key=sharpness)
    # Only believe a tilt that clearly beats a level page.
    return best if sharpness(best) > 1.1 * sharpness(0.0) else 0.0


def _reduced(image: Image.Image) -> tuple[np.ndarray, float]:
    """The ink of a page on a reduced copy, and how much smaller that is."""
    scale = min(1.0, _WORK_SIZE / max(image.size))
    gray = image.convert("L")
    if scale < 1:
        gray = gray.resize(
            (max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.BOX
        )
    return _binarize(np.asarray(gray, dtype=np.float32)), scale


class _Page:
    """One page's ink, reduced and levelled, and the size and lean of its hand."""

    def __init__(self, image: Image.Image, lines: list[TranscribedLine]):
        self.size = image.size
        ink, self.scale = _reduced(image)
        # Distance from one line of writing down to the next.
        self.pitch = _line_pitch(lines) * self.scale
        self.usable = self.pitch >= _MIN_PITCH
        if not self.usable:
            return
        self.slope = _find_slope(_without_rules(ink, self.pitch))
        self.ink = _without_rules(_level(ink, self.slope), self.pitch)
        self.height, self.width = self.ink.shape
        # Running totals make "how much ink is in this rectangle" instant.
        self.total = np.pad(self.ink.astype(np.int32), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        # Width of an average letter.
        self.letter = max(2.0, median(
            l.box.width() * self.scale / _units(l.text.split()) for l in lines
        ))
        # How far the writing leans: sideways shift per pixel of height.
        self.lean = _find_lean(self, lines)

    def to_work(self, box: PixelBox) -> tuple[float, float, float, float]:
        lift = ((box.x0 + box.x1) / 2 * self.scale - self.width / 2) * self.slope
        return (box.x0 * self.scale, box.y0 * self.scale - lift,
                box.x1 * self.scale, box.y1 * self.scale - lift)

    def to_page(self, x0: float, y0: float, x1: float, y1: float) -> PixelBox:
        lift = ((x0 + x1) / 2 - self.width / 2) * self.slope
        w, h = self.size
        left, top, right, bottom = (round(v / self.scale) for v in (x0, y0 + lift, x1, y1 + lift))
        left, top = max(0, min(w - 1, left)), max(0, min(h - 1, top))
        return PixelBox(x0=left, y0=top, x1=max(left + 1, min(w, right)), y1=max(top + 1, min(h, bottom)))


def _line_pitch(lines: list[TranscribedLine]) -> float:
    """Typical distance between lines, from the boxes they came with."""
    middles = [(l.box.y0 + l.box.y1) / 2 for l in lines]
    steps = [
        b - a for a, b, la, lb in zip(middles, middles[1:], lines, lines[1:])
        if b > a and min(la.box.x1, lb.box.x1) > max(la.box.x0, lb.box.x0)
    ]
    if len(steps) >= 2:
        return median(steps)
    return max(8.0, median(l.box.height() for l in lines) * 1.3)


# --------------------------------------------------------------------------- #
# Rows of writing
# --------------------------------------------------------------------------- #
def _smooth(values: np.ndarray, width: int) -> np.ndarray:
    width = max(1, width) | 1
    if width == 1 or len(values) < width:
        return values
    return np.convolve(np.pad(values, width // 2, mode="edge"), np.ones(width) / width, mode="valid")


def _rows_in(ink: np.ndarray, pitch: float, lo: float, hi: float) -> list[tuple[float, float]]:
    """Rows of writing between the heights ``lo`` and ``hi``, as ``(y, amount of
    ink)``, given the ink at every height. Of any two too close together to be
    separate rows, the stronger is kept."""
    ink = _smooth(ink.astype(np.float64), int(pitch * 0.28))
    lo, hi = int(max(1, lo)), int(min(len(ink) - 1, hi))
    if hi <= lo:
        return []
    here = ink[lo:hi]
    peaks = np.nonzero((here >= ink[lo - 1:hi - 1]) & (here > ink[lo + 1:hi + 1]) & (here > 0))[0] + lo
    kept: list[tuple[float, float]] = []
    for strength, at in sorted(((float(ink[p]), float(p)) for p in peaks), reverse=True):
        if all(abs(at - k[0]) >= _ROW_APART * pitch for k in kept):
            kept.append((at, strength))
    return sorted(kept)


def _rows_near(page: _Page, y: float, x0: float, x1: float, reach: float) -> list[tuple[float, float]]:
    """Rows of writing between two x positions, within ``reach`` line spacings of
    ``y``, as ``(y, amount of ink)``."""
    a = int(max(0, min(page.width - 1, x0)))
    b = max(a + 1, int(min(page.width, x1)))
    ink = np.diff(page.total[:, b] - page.total[:, a])
    return _rows_in(ink, page.pitch, y - reach * page.pitch, y + reach * page.pitch)


def _follow_row(page: _Page, y: float, x0: float, x1: float) -> np.ndarray:
    """The height of the row of writing at every column from ``x0`` to ``x1``.

    Pages curl near the binding and lines sag, so one row can wander by a good
    part of a line spacing between its ends. The row is traced in short steps,
    each allowed to move only a little from the one before."""
    a, b = int(max(0, x0)), int(min(page.width, x1))
    level = np.full(max(1, b - a), float(y))
    count = max(1, round((b - a) / max(8, int(page.pitch * 1.5))))
    reach = max(2, int(page.pitch * 0.45))
    lo, hi = max(0, int(y) - reach), min(page.height, int(y) + reach + 1)
    if count < 3 or hi - lo < 3:
        return level
    marks = np.linspace(a, b, count + 1).astype(int)
    ink = np.diff(np.diff(page.total[lo:hi + 1, marks], axis=1), axis=0).astype(np.float64)
    ink = np.apply_along_axis(_smooth, 0, ink, int(page.pitch * 0.28))
    if ink.max() <= 0:
        return level
    heights = np.arange(lo, hi, dtype=np.float64)
    gain = ink / ink.max() - 0.15 * np.square((heights - y) / reach)[:, None]
    move = 0.25 * np.square((heights[:, None] - heights[None, :]) / (page.pitch * 0.12))
    best, back = gain[:, 0], []
    for k in range(1, count):
        options = best[None, :] - move
        back.append(options.argmax(1))
        best = options.max(1) + gain[:, k]
    at = [int(best.argmax())]
    for step in reversed(back):
        at.append(int(step[at[-1]]))
    return np.interp(np.arange(b - a), (marks[:-1] + marks[1:]) / 2 - a, heights[at[::-1]])


def _band(page: _Page, path: np.ndarray, x0: float, lean: float,
          up: float = 0.24, down: float = 0.24) -> np.ndarray:
    """The strip of ink along ``path`` (which starts at column ``x0``) from
    ``up`` above it to ``down`` below, with ``lean`` undone. The default heights
    take in the bodies of the letters and leave out most tails and loops."""
    above, below = max(2, int(page.pitch * up)), max(2, int(page.pitch * down))
    offsets = np.arange(-above, below + 1)[:, None]
    cols = int(max(0, x0)) + np.arange(len(path))[None, :] - np.round(offsets * lean).astype(int)
    rows = np.round(path).astype(int)[None, :] + offsets
    inside = (cols >= 0) & (cols < page.width) & (rows >= 0) & (rows < page.height)
    return page.ink[np.clip(rows, 0, page.height - 1), np.clip(cols, 0, page.width - 1)] & inside


def _find_lean(page: _Page, lines: list[TranscribedLine]) -> float:
    """The lean that, undone, leaves the cleanest gaps between strokes, judged
    on the page's longest lines."""
    rows = []
    for line in sorted(lines, key=lambda l: -l.box.width())[:12]:
        x0, y0, x1, y1 = page.to_work(line.box)
        near = _rows_near(page, (y0 + y1) / 2, x0, x1, 1.0)
        if near:
            rows.append((_follow_row(page, max(near, key=lambda r: r[1])[0], x0, x1), x0))
    if not rows:
        return 0.0

    def cleanness(lean: float) -> float:
        return sum(
            float(np.square(_band(page, path, x0, lean).sum(0).astype(np.float64)).sum())
            for path, x0 in rows
        )
    return max((s / 10 for s in range(-3, 13)), key=cleanness)


# --------------------------------------------------------------------------- #
# Words within a row
# --------------------------------------------------------------------------- #
_NARROW = set("iljtfrI1.,;:'’!|()[]-")
_WIDE = set("mwMWQOG&@—")


def _word_width(word: str) -> float:
    """Roughly how wide a word is written, in average letters."""
    return sum(
        0.6 if c in _NARROW else 1.45 if c in _WIDE else 1.2 if c.isupper() else 1.0
        for c in word
    )


def _units(words: list[str]) -> float:
    """Expected length of a line of ``words``, spaces included, in letters."""
    return max(1.0, sum(map(_word_width, words)) + 0.9 * max(0, len(words) - 1))


def _left_to_right(text: str) -> list[str]:
    """The words of a line in the order they lie across the page, which for
    Hebrew, Yiddish, Arabic and the like is last word first."""
    words = text.split()
    return words[::-1] if runs_right_to_left(text) else words


@dataclass
class _Fit:
    """How the words of one line sit on one row of ink."""

    cost: float                               # per word; lower is a better match
    spans: list[tuple[float, float]]          # x range of each word, left to right
    path: np.ndarray                          # height of the row at each column
    start: float                              # the column ``path`` begins at


def _ink_pieces(ink: np.ndarray, letter: float) -> tuple[np.ndarray, np.ndarray]:
    """Starts and ends of the stretches of ink along a row. Specks are dropped,
    and long unbroken stretches are cut at their thinnest points, for words
    written without lifting the pen."""
    edges = np.diff(np.pad(ink > 0, 1).astype(np.int8))
    thin = _smooth(ink.astype(np.float64), int(letter * 0.3))
    stride = max(4, int(letter * 1.2))
    pieces: list[tuple[int, int]] = []
    for a, b in zip(np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0]):
        if ink[a:b].sum() < 3:
            continue
        while b - a > stride * 2:
            lo, hi = a + stride // 2, a + stride + stride // 2
            cut = lo + int(np.argmin(thin[lo:hi]))
            pieces.append((a, cut))
            a = cut
        pieces.append((a, b))
    found = np.array(pieces, dtype=np.float64).reshape(-1, 2)
    return found[:, 0], found[:, 1]


def _fit_words(page: _Page, words: list[str], path: np.ndarray, x0: float, letter: float) -> _Fit | None:
    """Deal the pieces of ink along ``path`` out to ``words``, left to right.

    A split is good when every word gets about the width its letters need and
    the cuts fall in the wider gaps. ``None`` when there's too little ink."""
    starts, ends = _ink_pieces(_band(page, path, x0, page.lean).sum(0), letter)
    m, n = len(starts), len(words)
    if m < n or not n:
        return None

    # A gap's worth as a word break, relative to the gaps this line should have.
    gaps = starts[1:] - ends[:-1]
    worth = np.zeros(m - 1)
    if n > 1:
        usual = max(letter * 0.35, float(np.sort(gaps)[::-1][n - 2]))
        worth = np.clip(np.log((gaps + 0.15 * letter) / usual), -2.5, 1.0)

    span = ends[None, :] - starts[:, None]    # width of pieces a..b as one word
    impossible = np.tril(np.ones((m, m), dtype=bool), -1)
    # Ink left over at either end belongs to a neighbour or the margin.
    before = 0.6 * (starts - starts[0]) / letter
    after = 0.6 * (ends[-1] - ends) / letter
    back = np.zeros((n, m), dtype=np.int64)
    best = np.zeros(m)
    for k, word in enumerate(words):
        need = max(0.8, _word_width(word)) * letter
        total = np.square((span - need) / (0.30 * need + 0.45 * letter))
        total[impossible] = np.inf
        if k == 0:
            total += before[:, None]
        else:
            enter = np.full(m, np.inf)
            enter[1:] = best[:-1] - 1.4 * worth
            total += enter[:, None]
        back[k] = np.argmin(total, axis=0)
        best = total[back[k], np.arange(m)]
    last = int(np.argmin(best + after))
    cost = float(best[last] + after[last])
    if not np.isfinite(cost):
        return None
    left = int(max(0, x0))
    spans: list[tuple[float, float]] = []
    j = last
    for k in range(n - 1, -1, -1):
        i = int(back[k][j])
        spans.append((starts[i] + left, ends[j] + left))
        j = i - 1
    return _Fit(cost=cost / n, spans=spans[::-1], path=path, start=x0)


def _best_fit(page: _Page, words: list[str], path: np.ndarray, x0: float) -> _Fit | None:
    """Fit the words at the page's usual letter size and at the size that would
    make them fill this row (headings are often written larger)."""
    fits = [_fit_words(page, words, path, x0, page.letter)]
    filled = np.nonzero(_band(page, path, x0, page.lean).any(0))[0]
    if len(filled):
        own = (filled[-1] - filled[0]) / _units(words)
        change = own / page.letter
        if 0.6 < change < 2.2 and abs(change - 1) > 0.12:
            other = _fit_words(page, words, path, x0, own)
            if other:
                other.cost += 0.6 * abs(float(np.log(change)))
                fits.append(other)
    return min((f for f in fits if f), key=lambda f: f.cost, default=None)


def _word_boxes(page: _Page, fit: _Fit) -> list[PixelBox]:
    """The full extent of each word on the page, tall letters and tails included.

    Starting from the bodies of the letters, ink is followed up and down for as
    long as it stays joined, so a tail hanging from the line above isn't
    mistaken for part of the word."""
    a = int(max(0, fit.start))
    up, down = 0.85, 0.75
    strip = _band(page, fit.path, a, page.lean, up, down)
    middle = max(2, int(page.pitch * up))
    core = max(2, int(page.pitch * 0.2))
    joined = np.zeros_like(strip)
    for direction, end in ((-1, -1), (1, len(strip))):
        live = np.zeros(strip.shape[1], dtype=bool)
        for r in range(middle, end, direction):
            if abs(r - middle) <= core:
                joined[r] = strip[r]
                live |= strip[r]
            else:
                near = live.copy()
                near[1:] |= live[:-1]
                near[:-1] |= live[1:]
                joined[r] = live = strip[r] & near
    pad = 0.05 * page.pitch
    boxes = []
    for k, (x0, x1) in enumerate(fit.spans):
        i, j = max(0, int(x0) - a), max(1, int(x1) - a)
        y = float(fit.path[min(len(fit.path) - 1, (i + j) // 2)]) - middle
        ys, xs = np.nonzero(joined[:, i:j])
        if not len(ys):
            boxes.append(page.to_page(x0, y + middle - 0.4 * page.pitch, x1, y + middle + 0.3 * page.pitch))
            continue
        real = xs + i + a - (ys - middle) * page.lean     # back to where it is on the page
        left, right = float(real.min()) - pad, float(real.max()) + 1 + pad
        # A long loop may hang over the next word; the box stops where that
        # word's own letters begin.
        if k:
            left = max(left, min(x0, fit.spans[k - 1][1]))
        if k + 1 < len(fit.spans):
            right = min(right, max(x1, fit.spans[k + 1][0]))
        boxes.append(page.to_page(left, y + ys.min() - pad, right, y + ys.max() + 1 + pad))
    return boxes


# --------------------------------------------------------------------------- #
# Lines to rows
# --------------------------------------------------------------------------- #
@dataclass
class _Option:
    """One row a line might belong to."""

    y: float
    cost: float
    fit: _Fit | None = None


def _options(page: _Page, words: list[str], box: tuple, reach: float, pull: float) -> list[_Option]:
    """The rows within ``reach`` of the middle of ``box`` that ``words`` could sit
    on, between its two ends. ``pull`` is how strongly the line is held to the
    position it came with."""
    x0, y0, x1, y1 = box
    middle = (y0 + y1) / 2
    rows = _rows_near(page, middle, x0, x1, reach)
    strongest = max((r[1] for r in rows), default=0.0)
    options = []
    for y, strength in rows:
        if strength < 0.2 * strongest:
            continue
        fit = _best_fit(page, words, _follow_row(page, y, x0, x1), x0)
        cost = min(fit.cost, 6.0) if fit else 6.0
        cost += pull * ((y - middle) / page.pitch) ** 2 + 0.8 * (1 - strength / strongest)
        options.append(_Option(y, cost, fit))
    # Staying put is always possible, just never attractive next to real ink.
    return options + [_Option(middle, 7.5)]


def _step_cost(before: _Option, after: _Option, a: tuple, b: tuple, pitch: float) -> float:
    """What it costs to put the line with box ``b`` at ``after`` when the line
    before it, with box ``a``, is at ``before``. Neighbours should be displaced
    alike (drift is gradual), and lines must stay in order down the page."""
    down = ((b[1] + b[3]) - (a[1] + a[3])) / 2 / pitch
    moved = (after.y - before.y) / pitch
    if min(a[2], b[2]) > max(a[0], b[0]):
        out_of_order = down > 0.35 and moved < _ROW_APART
    else:  # side by side, or a short line then an indented one: may share a row
        out_of_order = down > 0.5 and moved < -0.25
    return 1.5 * (moved - down) ** 2 + (25.0 if out_of_order else 0.0)


def _choose_rows(page: _Page, lines: list[TranscribedLine], estimated: list[bool]) -> list[_Option]:
    """Pick a row for every line: the cheapest path through each line's options."""
    boxes = [page.to_work(l.box) for l in lines]
    options = []
    for i, line in enumerate(lines):
        box = boxes[i]
        if estimated[i]:  # nothing is known about where across the page it sits
            near = boxes[max(0, i - 3):i + 4]
            box = (min(n[0] for n in near), box[1], max(n[2] for n in near), box[3])
        words = _left_to_right(line.text)
        # Look a little beyond the box sideways, and further when it is plainly too
        # narrow for the text.
        slack = max(page.pitch * 0.8, 0.03 * page.width)
        short = max(0.0, page.letter * _units(words) * 0.85 - (box[2] - box[0]))
        wide = (max(0, box[0] - slack), box[1], min(page.width, box[2] + slack + short), box[3])
        options.append(_options(page, words, wide, _REACH, pull=0.10 if estimated[i] else 0.25))
    best = [o.cost for o in options[0]]
    back: list[list[int]] = []
    for i in range(1, len(options)):
        came_from, costs = [], []
        for o in options[i]:
            routes = [
                c + _step_cost(p, o, boxes[i - 1], boxes[i], page.pitch)
                for c, p in zip(best, options[i - 1])
            ]
            k = min(range(len(routes)), key=routes.__getitem__)
            came_from.append(k)
            costs.append(routes[k] + o.cost)
        back.append(came_from)
        best = costs
    k = min(range(len(best)), key=best.__getitem__)
    chosen = [options[-1][k]]
    for i in range(len(back) - 1, -1, -1):
        k = back[i][k]
        chosen.append(options[i][k])
    return chosen[::-1]


# --------------------------------------------------------------------------- #
# Text that came without positions
# --------------------------------------------------------------------------- #
# What it costs to find no row for a line of text, and to pass over a row full of
# writing. A row and a line of quite different lengths cost up to 8.
_NO_ROW = 3.0
_ROW_LEFT_OVER = 1.2


@dataclass
class _Row:
    """One row of writing."""

    y: float
    x0: float
    x1: float
    ink: float

    @property
    def width(self) -> float:
        return self.x1 - self.x0


def _written_part(ink: np.ndarray) -> tuple[int, int]:
    """From where to where a row is written, given its ink in every column. A small
    bit further from the rest than it is wide is left out: the dark edge of a page,
    a stain."""
    at = np.nonzero(ink)[0]
    parts = np.split(at, np.nonzero(np.diff(at) > 0.06 * len(ink))[0] + 1)
    for end, beside in ((0, 1), (-1, -2)):
        while len(parts) > 1:
            part, rest = parts[end], parts[beside]
            gap = max(rest[0] - part[-1], part[0] - rest[-1])
            if part[-1] - part[0] >= gap or ink[part].sum() >= 0.25 * ink.sum():
                break
            parts.pop(end)
    return int(parts[0][0]), int(parts[-1][-1]) + 1


def _all_rows(ink: np.ndarray, pitch: float) -> list[_Row]:
    """Every row of writing on the page, if they are ``pitch`` apart."""
    rows = []
    for y, _ in _rows_in(ink.sum(1), pitch, 0, len(ink)):
        band = ink[int(max(0, y - 0.3 * pitch)):int(y + 0.3 * pitch) + 1]
        columns = band.sum(0)
        if columns.any():
            x0, x1 = _written_part(columns)
            rows.append(_Row(y, x0, x1, float(columns[x0:x1].sum()) / len(band)))
    return rows


def _lines_on_rows(units: np.ndarray, rows: list[_Row], page_width: int) -> tuple[float, dict[int, int]]:
    """Which row each line of text is on, both taken in order. ``units`` are the
    lengths the lines should have, in letters. Long lines belong on long rows;
    lines and rows without a counterpart are passed over. Returns how badly text
    and rows agree, and the rows by line."""
    n, m = len(units), len(rows)
    width, ink = np.array([r.width for r in rows]), np.array([r.ink for r in rows])
    # What is typical is best seen in the strongest rows, as many as the text has
    # lines; the others may be mere specks.
    strong = np.argsort(ink)[-n:]
    letter, dark = np.median(width[strong]) / np.median(units), np.median(ink[strong]) / np.median(units)
    passing = 0.15 + _ROW_LEFT_OVER * np.minimum(1, ink / np.median(ink[strong]))
    passing = np.concatenate([[0], passing.cumsum()])
    rows_by_line: dict[int, int] = {}
    # How large the hand is shows only once the lines are on their rows.
    for _ in range(3):
        misfit = np.minimum(4, ((width - np.outer(units, letter)) / (0.18 * page_width)) ** 2)
        misfit += np.minimum(4, np.log(np.maximum(ink, 1e-9) / np.outer(units, dark)) ** 2)
        # best[i, j]: the first i lines dealt out to the first j rows. Rows above and
        # below the text are easier to pass over: letterheads, stamps, stains.
        best = np.empty((n + 1, m + 1))
        best[0] = passing / 2
        takes_line = np.zeros((n + 1, m + 1), dtype=bool)
        takes_row = np.zeros((n + 1, m + 1), dtype=bool)
        for i in range(1, n + 1):
            on_row = np.concatenate([[np.inf], best[i - 1, :-1] + misfit[i - 1]])
            nowhere = best[i - 1] + _NO_ROW
            pass_cost = passing / 2 if i == n else passing
            here = np.minimum(on_row, nowhere) - pass_cost
            lowest = np.minimum.accumulate(here)
            best[i] = lowest + pass_cost
            takes_line[i] = lowest == here
            takes_row[i] = (lowest < here) | (on_row <= nowhere)
        rows_by_line, i, j = {}, n, m
        while i:
            line, row = int(takes_line[i, j]), int(takes_row[i, j])
            if line and row:
                rows_by_line[i - 1] = j - 1
            i, j = i - line, j - row
        if not rows_by_line:
            break
        letter = np.median([width[r] / units[l] for l, r in rows_by_line.items()])
        dark = np.median([ink[r] / units[l] for l, r in rows_by_line.items()])
    return float(best[n, m]), rows_by_line


def guess_boxes(image: Image.Image, texts: list[str]) -> tuple[list[PixelBox], set[int]] | None:
    """A first idea of where each line of ``texts`` is, for text nobody gave any
    positions with, such as a transcription someone typed or pasted.

    How far apart the lines are and where the first one is has to come from the
    page. All sensible distances are tried, and the one with which the lengths of
    the lines agree best with the rows of writing wins. ``settle_on_ink`` can then
    do the fine work. Returns the boxes, and the indexes of the lines no row was
    found for; ``None`` when there is no writing to be seen."""
    if not texts:
        return None
    raw, scale = _reduced(image)
    height, width = raw.shape
    units = np.array([_units(text.split()) for text in texts])
    rough = min(60.0, height / max(20, len(texts)))
    slope = _find_slope(_without_rules(raw, rough))
    level = _level(raw, slope)
    edge = round(0.04 * width)      # often the dark ground a page was scanned on
    best = None
    pitch, widest = max(_MIN_PITCH, height / 90), height / len(texts)
    while pitch <= widest:
        ink = _without_rules(level, pitch)
        ink[:, :edge] = ink[:, width - edge:] = False
        rows = _all_rows(ink, pitch)
        if rows:
            cost, rows_by_line = _lines_on_rows(units, rows, width)
            if rows_by_line and (best is None or cost < best[0]):
                best = cost, {line: rows[r] for line, r in rows_by_line.items()}, pitch
        pitch *= 1.3
    if best is None:
        return None
    _, found, pitch = best
    first, last = min(found), max(found)
    heights = np.interp(range(len(texts)), sorted(found), [found[i].y for i in sorted(found)])
    boxes = []
    for i, y in enumerate(heights):
        y += pitch * (min(0, i - first) + max(0, i - last))   # beyond the rows that were found
        x0, x1 = (found[i].x0, found[i].x1) if i in found else (0.05 * width, 0.95 * width)
        y += ((x0 + x1) / 2 - width / 2) * slope
        half = pitch / 2.6  # what ``_line_pitch`` takes a single line for
        y = min(max(y, half), max(half, height - half))
        boxes.append(PixelBox(
            x0=round(x0 / scale), y0=round((y - half) / scale),
            x1=min(image.width, round(x1 / scale)), y1=min(image.height, round((y + half) / scale)),
        ))
    return boxes, set(range(len(texts))) - set(found)


# --------------------------------------------------------------------------- #
# Entry points
# --------------------------------------------------------------------------- #
def _attach_words(page: _Page, line: TranscribedLine, fit: _Fit) -> None:
    laid = _left_to_right(line.text)
    words = [
        OcrWord(text=w, box=box, confidence=line.confidence)
        for w, box in zip(laid, _word_boxes(page, fit))
    ]
    line.words = words if laid == line.text.split() else words[::-1]


def _usable_lines(lines: list[TranscribedLine]) -> list[TranscribedLine]:
    return [l for l in lines if l.text.split() and l.box.width() > 1 and l.box.height() > 1]


def settle_on_ink(
    image: Image.Image, lines: list[TranscribedLine], *, estimated: Collection[int] = (),
) -> set[int]:
    """Move each line, and each word in it, onto its writing in ``image``.

    Works in place: ``line.box`` and ``line.words`` are replaced where the ink
    supports it and left alone where it doesn't. ``estimated`` holds the indexes
    of lines whose box was a guess to begin with. Returns the indexes of the
    lines that were found on the page with confidence."""
    index = {id(l): i for i, l in enumerate(lines)}
    usable = _usable_lines(lines)
    if not usable or is_sideways([(l.text, l.box.width(), l.box.height()) for l in usable]):
        return set()
    page = _Page(image, usable)
    if not page.usable:
        return set()
    chosen = _choose_rows(page, usable, [index[id(l)] in estimated for l in usable])
    # Judge the page as a whole first: if most lines fit badly, what looked like
    # ink isn't writing (or the text isn't this page's), and nothing should move.
    if median(o.fit.cost if o.fit else _POOR_FIT * 2 for o in chosen) > _POOR_FIT:
        return set()
    found = set()
    for line, option in zip(usable, chosen):
        if option.fit is None:
            continue
        _attach_words(page, line, option.fit)
        line.box = PixelBox(
            x0=min(w.box.x0 for w in line.words), y0=min(w.box.y0 for w in line.words),
            x1=max(w.box.x1 for w in line.words), y1=max(w.box.y1 for w in line.words),
        )
        if option.fit.cost <= _POOR_FIT:
            found.add(index[id(line)])
    return found


def refit_words(image: Image.Image, lines: list[TranscribedLine], which: Collection[int]) -> None:
    """Place the words of the lines at the indexes ``which`` again, in place,
    after a person changed their text or box.

    Their boxes are taken as right and kept; only the words inside are laid out
    afresh. ``lines`` is the whole page, which is what shows how large and how
    slanted the writing is."""
    usable = _usable_lines(lines)
    todo = [lines[i] for i in which if any(lines[i] is l for l in usable)]
    for i in which:
        lines[i].words = None  # split evenly by length unless the ink says better
    if not todo or is_sideways([(l.text, l.box.width(), l.box.height()) for l in usable]):
        return
    page = _Page(image, usable)
    if not page.usable:
        return
    for line in todo:
        box = page.to_work(line.box)
        # Not simply the row with the most ink: lines written across add to that.
        fit = min(_options(
            page, _left_to_right(line.text), box, max(0.4, (box[3] - box[1]) / page.pitch / 2), pull=0.25
        ), key=lambda o: o.cost).fit
        if fit and fit.cost <= _POOR_FIT:
            _attach_words(page, line, fit)
            for word in line.words:
                word.box = PixelBox(
                    x0=max(line.box.x0, min(word.box.x0, line.box.x1 - 1)),
                    y0=max(line.box.y0, min(word.box.y0, line.box.y1 - 1)),
                    x1=min(line.box.x1, max(word.box.x1, line.box.x0 + 1)),
                    y1=min(line.box.y1, max(word.box.y1, line.box.y0 + 1)),
                )
