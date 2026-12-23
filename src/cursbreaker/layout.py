"""Find the columns on a printed page, and the order to read them in.

Tesseract reads print well once it is given one column at a time. Left to find
the columns itself, it runs neighbouring ones together on worn newspaper pages and
takes typed tables apart. Told to take the page as one block, it reads straight
across every column. So the columns are found here.

``_Sheet`` separates print from paper, sets aside printed rules and pictures, and
notes for every point of the page how good a place it would be for a gutter.
``_split`` then cuts the page along its gutters: paths of white, often with a rule
in them, that run down between two stretches of text. A path may lean, as columns
do on a page that was scanned crooked or curls towards the binding. Where
something wide (a heading, an advertisement) blocks a gutter, the page is first
cut across, above or below it. Cutting in that order also gives the order to read
in: what is above comes first, then the columns from left to right.

Nothing here reads text. A page without columns comes back as a single zone.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from .ink import _binarize, _find_slope, _long_runs
from .models import PixelBox

# The page is examined on a reduced copy. A newspaper needs this much to keep the
# gutter between two columns of small print open.
_WORK_SIZE = 2400
# That copy is then brought to this many cells from one line of print to the next,
# so the same numbers suit any scan resolution and any size of type.
_CELLS = 10
# Gutters are traced in steps this many cells tall.
_STEP = 4

# What it takes to believe in a gutter: this many lines on each side of a gap as
# wide as a line is tall. A narrower gap needs more lines, because the gaps
# between words line up by chance for a few lines. One that stops partway for no
# visible reason needs more as well: that is what such chance gaps do.
_LEAST_LINES = 8
_LEAST_PARTWAY = 14
# On a page that has turned out to have columns, a short piece in two columns,
# such as the caption of a photograph, needs fewer if all else is right.
_LEAST_IN_COLUMNS = 4.5
# What it costs a gutter, in lines, to be blocked for one step. A long gutter
# survives a stain or a stray mark, but not a heading.
_BLOCKED = 40.0
# What it costs to step sideways. Gutters are straight; the white that runs down
# through a paragraph by chance is not.
_BEND = 0.3
# White wider than this inside a line separates two entries, not two words: wider
# than the double space a typist leaves after a full stop.
_WIDE_GAP = 16


@dataclass
class Zone:
    """A piece of the page that is read from top to bottom."""

    box: PixelBox
    # The cells of ``box`` that belong to it. Others belong to its neighbours.
    cells: np.ndarray

    def cut_from(self, page: Image.Image, margin: int) -> Image.Image:
        """The zone as an image of its own, in grey. Its neighbours are painted
        over in the tone of its paper, and so is a margin added all around."""
        b = self.box
        tones = np.asarray(page.crop((b.x0, b.y0, b.x1, b.y1)).convert("L"))
        cells = Image.fromarray(self.cells.astype(np.uint8) * 255)
        mine = np.asarray(cells.resize((tones.shape[1], tones.shape[0]), Image.NEAREST)) > 0
        paper = int(np.quantile(tones[mine][::7], 0.7)) if mine.any() else 255
        out = np.full((tones.shape[0] + 2 * margin, tones.shape[1] + 2 * margin), paper, np.uint8)
        out[margin:margin + tones.shape[0], margin:margin + tones.shape[1]] = np.where(mine, tones, paper)
        return Image.fromarray(out)


# --------------------------------------------------------------------------- #
# The page as print, rules and pictures
# --------------------------------------------------------------------------- #
def _line_spacing(ink: np.ndarray) -> float:
    """The usual distance from one line of print to the next, from how rows of
    ink repeat in narrow strips of the page. 0 when nothing repeats."""
    h, w = ink.shape
    wide, tall = max(40, w // 14), max(160, h // 8)
    lags, weights = [], []
    for x in range(0, max(1, w - wide + 1), wide):
        for y in range(0, max(1, h - tall + 1), tall // 2):
            rows = ink[y:y + tall, x:x + wide].sum(1).astype(np.float64)
            if len(rows) < 60:
                continue
            rows -= np.convolve(rows, np.ones(41) / 41, "same")
            power = float(np.square(rows).sum())
            if power < 1:
                continue
            match = np.correlate(rows, rows, "full")[len(rows) - 1:] / power
            for lag in range(6, min(120, len(match) - 1)):
                if match[lag] > 0.35 and match[lag - 1] < match[lag] >= match[lag + 1]:
                    lags.append(lag)
                    weights.append(match[lag])
                    break
    if not lags:
        return 0.0
    order = np.argsort(lags)
    share = np.cumsum(np.asarray(weights)[order])
    return float(np.asarray(lags)[order][np.searchsorted(share, share[-1] / 2)])


def _thicken(mask: np.ndarray, by: int, axis: int) -> np.ndarray:
    out = mask.copy()
    for d in range(1, by + 1):
        if axis == 0:
            out[d:] |= mask[:-d]
            out[:-d] |= mask[d:]
        else:
            out[:, d:] |= mask[:, :-d]
            out[:, :-d] |= mask[:, d:]
    return out


def _box_sum(values: np.ndarray, down: int, across: int) -> np.ndarray:
    """The sum over a window of that size around every point."""
    down, across = down | 1, across | 1
    padded = np.pad(values.astype(np.float32),
                    ((down // 2 + 1, down // 2), (across // 2 + 1, across // 2)))
    c = padded.cumsum(0, dtype=np.float64).cumsum(1)
    return c[down:, across:] - c[:-down, across:] - c[down:, :-across] + c[:-down, :-across]


def _run_heights(mask: np.ndarray) -> np.ndarray:
    """For every point of ``mask``, how tall the run of points it stands in is."""
    h = mask.shape[0]
    rows = np.arange(h, dtype=np.int32)[:, None]
    above = np.maximum.accumulate(np.where(mask, -1, rows), axis=0)
    below = np.minimum.accumulate(np.where(mask, h, rows)[::-1], axis=0)[::-1]
    return np.where(mask, below - above - 1, 0)


def _gaps_filled(mask: np.ndarray, most: int) -> np.ndarray:
    """The gaps of at most that height between two points of ``mask``."""
    gaps = _run_heights(~mask)
    gaps[0] = gaps[-1] = 0
    return (gaps > 0) & (gaps <= most)


def _spread(rows: np.ndarray, marks: np.ndarray) -> np.ndarray:
    """``marks``, carried up and down to the whole height of the row of print
    each one is in."""
    out = marks.copy()
    for order in (range(1, len(out)), range(len(out) - 2, -1, -1)):
        step = -1 if order.step == 1 else 1
        for y in order:
            out[y] |= out[y + step] & rows[y]
    return out


def _in_steps(grid: np.ndarray) -> np.ndarray:
    """``grid`` with the rows of each step on an axis of their own."""
    return grid.reshape(grid.shape[0] // _STEP, _STEP, grid.shape[1])


def _dark_areas(tones: np.ndarray) -> np.ndarray:
    """Photographs, and the dark surround of a microfilm frame. Around print there
    is always light paper to be seen between the letters; in these there is none
    over an area several lines high and wide."""
    def grown(values: np.ndarray) -> np.ndarray:
        for axis in (0, 1):
            wide = values
            for d in range(1, _CELLS // 2 + 1):
                wide = np.maximum(wide, np.maximum(_shifted(values, d, axis), _shifted(values, -d, axis)))
            values = wide
        return values

    ground = 255 - grown(255 - grown(tones))
    paper = np.quantile(ground[::4, ::4], 0.75)
    ink = np.quantile(tones[::4, ::4], 0.05)
    dark = ground < paper - 0.5 * max(80, paper - ink)
    size = 4 * _CELLS + 1
    solid = _box_sum(_box_sum(dark, size, size) >= size * size, size, size) > 0
    dark &= _box_sum(solid, 2 * _CELLS, 2 * _CELLS) > 0
    # Its light parts belong to it too, where they are narrower than any column.
    dark |= _gaps_filled(dark.T, 6 * _CELLS).T
    return dark | _gaps_filled(dark, 2 * _CELLS)


def _filled_out(dark: np.ndarray) -> np.ndarray:
    """``dark`` with the rectangles that it takes up most of. Photographs are
    rectangles, and parts of them can be as light as paper."""
    size = _CELLS // 2
    coarse = dark[::size, ::size].copy()
    h, w = coarse.shape
    grown = True
    while grown:
        grown = False
        left = coarse.copy()  # not looked at yet
        while left.any():
            queue = [divmod(int(left.argmax()), w)]
            left[queue[0]] = False
            for y, x in queue:  # which grows as neighbours are found
                for a, b in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                    if 0 <= a < h and 0 <= b < w and left[a, b]:
                        left[a, b] = False
                        queue.append((a, b))
            (top, first), (bottom, last) = np.min(queue, 0), np.max(queue, 0) + 1
            if top == 0 or first == 0 or bottom == h or last == w:
                continue  # the dark surround of a page is no rectangle
            box = coarse[top:bottom, first:last]
            if box.size / 2 <= len(queue) and not box.all():
                box[:] = grown = True
    return dark | np.repeat(np.repeat(coarse, size, 0), size, 1)[:dark.shape[0], :dark.shape[1]]


def _shifted(values: np.ndarray, by: int, axis: int) -> np.ndarray:
    """``values`` moved along by that much, the edge repeated."""
    at = np.clip(np.arange(values.shape[axis]) - by, 0, values.shape[axis] - 1)
    return values.take(at, axis)


class _Sheet:
    """The page as a grid of cells, ``_CELLS`` of them to a line of print."""

    def __init__(self, image: Image.Image):
        self.size = image.size
        scale = min(1.0, _WORK_SIZE / max(image.size))
        gray = image.convert("L")
        if scale < 1:
            gray = gray.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.BOX)
        tones = np.asarray(gray, dtype=np.float32)
        h, w = tones.shape
        if np.median(tones[h // 5:h - h // 5, w // 5:w - w // 5]) < 100:
            tones = 255 - tones  # light writing on a dark page: a photostat, a negative
        ink = _binarize(tones)
        self.pitch = _line_spacing(ink) / scale  # in pixels of the page
        self.usable = self.pitch > 0
        if not self.usable:
            return
        # Never enlarged: print too small for ten cells to a line gets fewer.
        self.cell = max(1 / scale, self.pitch / _CELLS)
        width = max(1, round(image.width / self.cell))
        height = max(1, round(image.height / self.cell))
        everything = ink
        ink = ink & (_box_sum(ink, 3, 3) >= 3)  # without the dust
        p = self.pitch * scale
        waver = max(1, round(p * 0.1))
        # A rule is long, or thin and still taller than a letter: the rules in a
        # newspaper's gutters are often broken into short pieces.
        thin = ink & ~_long_runs(ink, max(3, round(p * 0.3)))
        down = (_long_runs(_thicken(ink, waver, 1).T, int(p * 6)).T & ink) | _long_runs(
            _thicken(thin, waver, 1).T, int(p * 1.7)).T & thin
        across = _long_runs(_thicken(ink, waver, 0), int(p * 5)) & ink

        def in_cells(values: np.ndarray) -> np.ndarray:
            reduced = Image.fromarray(values.astype(np.uint8)).resize((width, height), Image.BOX)
            return np.pad(np.asarray(reduced), ((0, -height % _STEP), (0, 0)), mode="edge")

        self.pictures = _dark_areas(in_cells(tones))
        self.photographs = _in_steps(_filled_out(self.pictures)).any(1)
        self.marks = in_cells(everything * 255) >= 255 * 0.1
        text = (in_cells((ink & ~down & ~across) * 255) >= 255 * 0.25) & ~self.pictures
        self.print = text
        # Lines of print are rows of letters. A mark on its own is no evidence.
        row = _box_sum(text, 1, 3 * _CELLS) >= 0.18 * 3 * _CELLS
        self.text = text & (_run_heights(row) >= 3)
        self._look_for_gutters(in_cells(down * 255) >= 255 * 0.05)

    def _look_for_gutters(self, rules: np.ndarray) -> None:
        """For every point in every step: the lines of print to its left and to
        its right, whether print runs across it, and where the nearest print is."""
        text = self.text
        h, w = text.shape
        columns = np.arange(w, dtype=np.int32)
        left = np.maximum.accumulate(np.where(text, columns, -1), axis=1)
        right = np.minimum.accumulate(np.where(text, columns, w)[:, ::-1], axis=1)[:, ::-1]
        gap = (right - left - 1).astype(np.float32)
        # Rows of print in the strips beside each point, and how tall they are.
        reach = 4 * _CELLS
        total = np.pad(text.astype(np.int32), ((0, 0), (1, 0))).cumsum(1)
        sides = (total[:, :-1] - total[:, np.maximum(columns - reach, 0)],
                 total[:, np.minimum(columns + 1 + reach, w)] - total[:, 1:])
        starts, heights, rows = [], [], []
        self.slope = _find_slope(text)
        for strip in sides:
            some = strip >= 0.12 * reach
            some[1:-1] |= some[:-2] & some[2:]
            start = np.zeros((h, w), np.float32)
            start[1:] = some[1:] & ~some[:-1]
            starts.append(_in_steps(start).sum(1))
            heights.append(_run_heights(some))
            rows.append(some)
        # The height of the letters on both sides, as seen from where they end.
        letter = np.minimum(np.take_along_axis(heights[0], np.minimum(left + 1, w - 1), 1),
                            np.take_along_axis(heights[1], np.maximum(right - 1, 0), 1))
        # Rows of thin strokes, in a large title, can be too light to be seen as
        # such. Then the strokes themselves tell the height.
        strokes = np.where(text, _run_heights(text), 0)
        strokes = np.minimum(np.take_along_axis(strokes, np.maximum(left, 0), 1),
                             np.take_along_axis(strokes, np.minimum(right, w - 1), 1))
        letter = np.where(strokes >= 1.6 * _CELLS, np.maximum(letter, strokes), letter)
        # The gap between two words grows with the letters. In large type it is as
        # wide as many a gutter, and there are too few lines to tell by.
        word_gap = letter * np.interp(letter, (0.8 * _CELLS, 1.6 * _CELLS), (0.5, 1.2))
        ruled = _box_sum(rules, 1, 3) > 0
        ruled |= _gaps_filled(ruled, int(1.5 * _CELLS))
        # No print crosses a printed rule. But the stem of a letter is not a rule,
        # and neither is a scratch that runs down through the words.
        past = ruled & (_run_heights(ruled) >= 1.3 * letter) & (gap >= 3)
        across = _spread(rows[0] & rows[1], (gap < word_gap) & ~past)
        self.blocked = _in_steps(across).any(1)
        self.letter = _in_steps(letter).max(1)
        # What a line says for a gutter depends on how much white it leaves there.
        narrow = _in_steps(np.where(past, 10 * _CELLS, gap)).min(1)
        self.open = narrow >= 3
        later = np.concatenate((narrow[1:], narrow[-1:]))
        narrow = np.minimum(np.minimum(narrow, later), np.concatenate((later[1:], later[-1:])))
        worth = np.where(narrow >= 10 * _CELLS, 3.0, np.clip((narrow - 2) / 8, 0.05, 1.5))
        self.before, self.after = starts[0] * worth, starts[1] * worth
        self.left = _in_steps(left).max(1)
        self.right = _in_steps(right).min(1)


# --------------------------------------------------------------------------- #
# Cutting the page up
# --------------------------------------------------------------------------- #
@dataclass
class _Region:
    """Part of the sheet: the cells of ``mask``, whose corner is at (top, left).
    ``top`` is always the first row of a step."""

    top: int
    left: int
    mask: np.ndarray

    def on(self, grid: np.ndarray) -> np.ndarray:
        h, w = self.mask.shape
        return grid[self.top:self.top + h, self.left:self.left + w] & self.mask

    def steps_of(self, grid: np.ndarray) -> np.ndarray:
        first = self.top // _STEP
        h, w = self.mask.shape
        return grid[first:first + h // _STEP, self.left:self.left + w]

    def part(self, keep: np.ndarray) -> _Region:
        return _Region(self.top, self.left, self.mask & keep)

    def trimmed(self, grid: np.ndarray) -> _Region | None:
        """Without its empty margins. ``None`` when nothing of ``grid`` is there."""
        marks = self.on(grid)
        rows = np.nonzero(_box_sum(marks.sum(1)[:, None], 3, 1)[:, 0] >= 3)[0]
        cols = np.nonzero(_box_sum(marks.sum(0)[None, :], 1, 3)[0] >= 3)[0]
        if not len(rows) or not len(cols):
            return None
        a, b = rows[0] // _STEP * _STEP, -(-(rows[-1] + 1) // _STEP) * _STEP
        c, d = cols[0], cols[-1] + 1
        return _Region(self.top + a, self.left + c, self.mask[a:b, c:d])


def _best_from(before: np.ndarray, move: float) -> tuple[np.ndarray, np.ndarray]:
    """For each column, the best of itself and its two neighbours one step ago,
    and which of them it was."""
    left = np.concatenate(([-np.inf], before[:-1])) - move
    right = np.concatenate((before[1:], [-np.inf])) - move
    choice = np.argmax((before, left, right), axis=0)
    return np.choose(choice, (before, left, right)), np.array([0, -1, 1], np.int8)[choice]


def _trace(gain: np.ndarray, whole: bool) -> tuple[np.ndarray, int, int]:
    """The path down the page that gains the most, from top to bottom or
    (``whole=False``) wherever it is best to start and stop: its column in every
    step, and its first and last step."""
    steps, width = gain.shape
    best = np.empty((steps, width))
    origin = np.zeros((steps, width), np.int8)
    best[0] = gain[0]
    for s in range(1, steps):
        before, origin[s] = _best_from(best[s - 1], _BEND)
        if not whole:
            fresh = before <= 0
            origin[s][fresh] = 2  # starts here
            before = np.where(fresh, 0, before)
        best[s] = before + gain[s]
    last = steps - 1 if whole else int(np.unravel_index(int(best.argmax()), best.shape)[0])
    path = np.full(steps, int(best[last].argmax()))
    first = last
    while first > 0 and origin[first, path[first]] != 2:
        path[:first] = path[first] + int(origin[first, path[first]])
        first -= 1
    return path, first, last


def _gutter(sheet: _Sheet, region: _Region, in_columns: bool) -> tuple[np.ndarray, int, int, bool] | None:
    """The clearest gutter in a region: its column in every step, its first and
    last step, and whether it runs the whole way from top to bottom, as it does
    if any gutter can. ``None`` when there is no gutter. ``in_columns`` says that
    the page is known to have some."""
    h, w = region.mask.shape
    if w < 2 * _CELLS or h < 3 * _CELLS:
        return None
    # Print beyond the region's own edges doesn't count.
    inside = _in_steps(region.mask).any(1)
    edge = region.left + np.where(inside.any(1), inside.argmax(1), w)[:, None]
    far = region.left + np.where(inside.any(1), w - inside[:, ::-1].argmax(1), 0)[:, None]
    between = (region.steps_of(sheet.left) >= edge) & (region.steps_of(sheet.right) < far)
    before = region.steps_of(sheet.before) * between
    after = region.steps_of(sheet.after) * between
    blocked = region.steps_of(sheet.blocked) & between
    letter = region.steps_of(sheet.letter)
    picture = region.steps_of(sheet.photographs)
    open_ = region.steps_of(sheet.open) | ~between
    steps = np.arange(h // _STEP)
    for whole in (True, False):
        least = _LEAST_IN_COLUMNS if in_columns else _LEAST_LINES
        gain = (before + after) / 2 - (_BLOCKED / 3 if whole else _BLOCKED) * blocked
        for _ in range(8):
            path, first, last = _trace(gain, whole)
            at = steps[first:last + 1], path[first:last + 1]
            lines = (before[at] + after[at]) / 2
            if lines.sum() < least or gain[at].sum() < least:
                break
            if min(before[at].sum(), after[at].sum()) >= least / 2 and (
                _nothing_in_the_way(blocked[at], lines, letter[at]) if whole
                else lines.sum() >= _LEAST_PARTWAY or _ends_for_a_reason(
                    blocked, letter, picture, path, first, last, lines.sum())
            ) and _between_columns(sheet, region, path, first, last, lines.sum()):
                if not whole:
                    first, last = _carried_on(
                        blocked, open_, letter, path, first, last, lines.sum() >= 5 * _LEAST_LINES)
                return path, first, last, first == 0 and last == len(path) - 1
            # It runs along a margin with a few specks in it, or is not a gutter
            # at all. Look for another, outside this stretch of white.
            for s, x in zip(*at):
                y = region.top // _STEP + s
                a, b = sheet.left[y, region.left + x] - region.left, sheet.right[y, region.left + x] - region.left
                gain[s, max(0, min(a + 1, x - _STEP)):max(b, x + _STEP + 1)] = -_BLOCKED
    return None


def _nothing_in_the_way(blocked: np.ndarray, lines: np.ndarray, letter: np.ndarray) -> bool:
    """Whether the few places where a gutter is blocked are no print, but a stain,
    a stray mark, a crease that smears a line. Print beside the gutter goes on
    above and below those. A title has columns below it only."""
    if np.count_nonzero(blocked) * 50 > len(blocked):
        return False
    usual = np.median(letter[letter > 0]) if (letter > 0).any() else 0
    for a, b in np.flatnonzero(np.diff(np.pad(blocked, 1).astype(np.int8))).reshape(-1, 2):
        around = min(lines[:a].sum(), lines[b:].sum())
        if around < _LEAST_LINES or b - a > 4:
            return False
        if b - a > 2 and (around < 4 * _LEAST_LINES or letter[a:b].max() > 1.5 * usual):
            return False
    return True


def _ends_for_a_reason(blocked: np.ndarray, letter: np.ndarray, picture: np.ndarray, path: np.ndarray,
                       first: int, last: int, lines: float) -> bool:
    """Whether a gutter ends at a heading, say, or a picture, and not at one more
    line of the same print. White that lines up by chance for a few lines ends at
    the latter."""
    steps = np.arange(first, last + 1)
    inside = letter[steps, path[steps]]
    usual = np.median(inside[inside > 0]) if (inside > 0).any() else 0
    reasons, others = 0, 0
    for beyond in (range(first - 1, max(-1, first - 8), -1), range(last + 1, min(len(path), last + 8))):
        for s in beyond:
            if picture[s, path[s]] or blocked[s, path[s]]:
                larger = not blocked[s, path[s]] or letter[s, path[s]] >= 1.5 * usual
                reasons += larger
                others += not larger
    return reasons > 0 and (others == 0 or lines >= _LEAST_LINES)


def _carried_on(blocked: np.ndarray, open_: np.ndarray, letter: np.ndarray, path: np.ndarray,
                first: int, last: int, is_long: bool) -> tuple[int, int]:
    """A gutter's ends, carried on up to whatever is in the way. That is not the
    next row of a heading it already runs beside: a gap between the headings of
    two columns is no wider than one between words, but the rows of one heading
    are set in the same type."""
    ends = []
    for s, step, stop in ((first, -1, -1), (last, 1, len(path))):
        beside = letter[[s - step * k for k in range(3 * _CELLS // _STEP) if first <= s - step * k <= last], path[s]].max()
        heading = is_long and beside >= 1.5 * _CELLS
        printed = s  # the last step so far with print beside the gutter
        while s + step != stop:
            near = np.clip(path[s] + np.array((0, -1, 1)), 0, blocked.shape[1] - 1)
            here = ~blocked[s + step, near]
            if heading and letter[s + step, path[s]] <= 1.2 * beside:
                here |= open_[s + step, near]
            if not here.any():
                break
            s += step
            path[s] = near[here.argmax()]
            if blocked[s, path[s]]:
                printed = s
            elif abs(s - printed) > 4 * _CELLS // _STEP:
                # Nothing but white, or a picture: the two sides end here.
                s = printed + 2 * step
                break
        ends.append(s)
    return ends[0], ends[1]


def _lines_beside(sheet: _Sheet, region: _Region, path: np.ndarray, first: int, last: int) -> list[np.ndarray]:
    """The lines of print on the left and on the right of a gutter. For each: how
    far down it is, how far from the gutter it begins, and how long it is."""
    rows = np.arange(first * _STEP, (last + 1) * _STEP)
    x = path[rows // _STEP][:, None]
    away = np.arange(12 * _CELLS)
    margin = len(away)
    text = np.pad(region.on(sheet.print), margin)
    found = []
    for side in (-1, 1):
        # Counted from the gutter outwards, and level although the page may not be.
        tilt = np.round(side * sheet.slope * away).astype(int)
        at = text[rows[:, None] + tilt + margin, (x + away if side > 0 else x - 1 - away) + margin]
        ink_in_row = at.sum(1)
        nearby = np.pad(ink_in_row, _CELLS // 2)
        most = np.max([nearby[d:d + len(rows)] for d in range(_CELLS + 1)], axis=0)
        some = ink_in_row >= np.maximum(2, 0.25 * most)  # more than a few tails and stems
        lines = []
        for a, b in np.flatnonzero(np.diff(np.pad(some, 1).astype(np.int8))).reshape(-1, 2):
            weight = at[a:b].sum(1)
            ink = np.flatnonzero(at[a:b].any(0))
            if b - a < 3 or not len(ink):
                continue
            breaks = np.flatnonzero(np.diff(ink) > _WIDE_GAP)
            end = ink[breaks[0]] if len(breaks) else ink[-1]
            lines.append((rows[a] + np.average(np.arange(b - a), weights=weight), ink[0], end - ink[0] + 1))
        found.append(np.array(lines, float).reshape(-1, 3))
    return found


def _between_columns(sheet: _Sheet, region: _Region, path: np.ndarray, first: int, last: int, lines: float) -> bool:
    """Whether the print on the two sides of a gutter is to be read one after the
    other. In a table, or where names or dates stand beside the text they belong
    to, it is read across."""
    left, right = _lines_beside(sheet, region, path, first, last)
    if not len(left) or not len(right):
        return False
    level, running, flush = _compare(left, right)
    if lines < _LEAST_LINES:
        return running >= 0.6 and flush >= 0.75
    if lines < 3 * _LEAST_LINES and flush < 0.45:
        return False  # gaps that happen to lie above one another, as in a drawing
    return level < 0.75 or running >= 0.5


def _compare(left: np.ndarray, right: np.ndarray) -> tuple[float, float, float]:
    """The share of the lines on one side that are level with a line on the other;
    the share that are as long as lines of running text; the share that begin
    straight below one another. (Of the last two, on the lesser and the better
    side.)"""
    few, many = sorted((left, right), key=len)
    level = np.mean(np.abs(few[:, :1] - many[None, :, 0]).min(1) <= 0.25 * _CELLS)
    running = min(np.mean(side[:, 2] >= 7 * _CELLS) for side in (left, right))
    flush = max(
        np.mean([abs(near - np.median(side[max(0, i - 3):i + 4, 1])) <= 1.5 for i, near in enumerate(side[:, 1])])
        for side in (left, right)
    )
    return float(level), float(running), float(flush)


def _cut_across(text: np.ndarray, x: int, y: int) -> np.ndarray:
    """A path from the left edge to the right one that passes ``(x, y)`` and
    crosses as little print as it can: the row it is on in every column."""
    reach = 3 * _CELLS
    lo, hi = max(0, y - reach), min(text.shape[0], y + reach + 1)
    cost = text[lo:hi].astype(np.float64)
    rows = np.arange(lo, hi)
    out = np.empty(text.shape[1], int)

    def follow(columns: range) -> None:
        best = np.where(rows == y, 0.0, np.inf)
        back = []
        for c in columns:
            stay, up, down = best, np.append(best[1:], np.inf), np.insert(best[:-1], 0, np.inf)
            choice = np.argmin((stay, up + 0.02, down + 0.02), axis=0)
            best = np.choose(choice, (stay, up + 0.02, down + 0.02)) + cost[:, c]
            back.append(np.array([0, 1, -1])[choice])
        if not back:
            return
        at = int((best + 0.002 * np.abs(rows - y)).argmin())
        for c, origin in zip(reversed(columns), reversed(back)):
            out[c] = rows[at]
            at += int(origin[at])

    out[x] = y
    follow(range(x + 1, text.shape[1]))
    follow(range(x - 1, -1, -1))
    return out


def _split(sheet: _Sheet, region: _Region, depth: int = 0) -> list[_Region]:
    """Cut a region into single columns, in reading order."""
    core = region.trimmed(sheet.text)
    found = _gutter(sheet, core, depth > 0) if core and depth < 40 else None
    if found is None:
        return [region]
    path, first, last, whole = found
    h, w = region.mask.shape
    rows, down, right = np.arange(h), core.top - region.top, core.left - region.left
    x = right + path[np.clip((rows - down) // _STEP, 0, len(path) - 1)]
    here = np.arange(w) < x[:, None]
    if whole:
        cut = _below_title(sheet, region, here)
    else:
        # Something wide is in the way, above or below. Cut next to it.
        above = first > len(path) - 1 - last
        y = down + (first * _STEP if above else (last + 1) * _STEP - 1)
        cut = _cut_across(region.on(sheet.text), int(x[min(h - 1, y)]), min(h - 1, y))
    if cut is not None:
        parts = [region.part(rows[:, None] < cut), region.part(rows[:, None] >= cut)]
    if cut is None or not all(part.on(sheet.text).any() for part in parts):
        parts = [region.part(here), region.part(~here)]
    return [r for part in parts for r in _split(sheet, part, depth + 1)]


def _below_title(sheet: _Sheet, region: _Region, left: np.ndarray) -> np.ndarray | None:
    """Where to cut off a title that stands above the columns but is narrower than
    the page, so that a gutter runs up beside it: the row to cut at in every
    column. ``None`` when there is no such title."""
    text = region.on(sheet.text)
    h, w = text.shape
    starts = [np.flatnonzero(_box_sum((text & side).sum(1)[:, None], 3, 1)[:, 0] >= 3) for side in (left, ~left)]
    if not all(map(len, starts)):
        return None
    begin, end = sorted(int(s[0]) for s in starts)
    if end - begin < 1.5 * _CELLS:
        return None
    # The last white band before both sides have print, level with the rows.
    tilt = np.round(sheet.slope * (np.arange(w) - w / 2)).astype(int)
    level = np.clip(np.arange(h)[:, None] + tilt, 0, h - 1)
    empty = ~text[level, np.arange(w)][:end + 1].any(1)
    bands = [(a, b) for a, b in np.flatnonzero(np.diff(np.pad(empty, 1).astype(np.int8))).reshape(-1, 2)
             if a > begin and b - a >= 0.7 * _CELLS]
    return (bands[-1][0] + bands[-1][1]) // 2 + tilt if bands else None


def find_zones(image: Image.Image) -> list[Zone]:
    """The page's columns, in reading order."""
    whole = Zone(PixelBox(x0=0, y0=0, x1=image.width, y1=image.height), np.ones((1, 1), bool))
    sheet = _Sheet(image)
    if not sheet.usable:
        return [whole]
    regions = _split(sheet, _Region(0, 0, np.ones_like(sheet.text)))
    if len(regions) == 1:
        return [whole]
    zones = []
    for region in filter(None, (r.trimmed(sheet.marks) for r in regions)):
        h, w = region.mask.shape
        c = sheet.cell
        zones.append(Zone(
            PixelBox(x0=round(region.left * c), y0=round(region.top * c),
                     x1=min(image.width, round((region.left + w) * c)),
                     y1=min(image.height, round((region.top + h) * c))),
            region.mask,
        ))
    return zones
