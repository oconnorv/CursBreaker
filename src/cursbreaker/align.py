"""Pair the accurate transcription with the detected line boxes (two-pass mode).

Pass 1 gives the most accurate transcription: a list of text lines in reading
order. Pass 2 gives line boxes, each with a rough reading of its own. We want
the *accurate* text on the *detected* boxes.

The two passes are independent readings of difficult handwriting, so they rarely
agree letter for letter, and they don't always agree on how many lines there
are. Lines are therefore paired by how *similar* their text is, in an order-
preserving alignment that may leave a line on either side unpaired. One missed
or extra line then costs only that line, instead of shifting everything below
it onto the wrong box.

This module works from text and geometry alone. ``ink`` afterwards settles the
result onto the actual writing in the page image.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from functools import lru_cache
from statistics import median

from .models import LineBox, OcrWord, PixelBox, PlacedLine

# Coordinates here are the model's normalized 0-1000 grid.

# Two boxes sharing more than this fraction of the shorter one's height sit on
# the same physical row.
_SAME_ROW_OVERLAP = 0.5
# Below this similarity two readings are not evidence of being the same line.
# (Different lines of the same letter score about 0.1-0.25; two readings of one
# line stay well above 0.4 even in a hard hand.)
_MIN_SIMILARITY = 0.25
# A leftover pair this similar is the same line even when it's out of sequence,
# e.g. a date the two passes read at different points.
_RESCUE_SIMILARITY = 0.6
# A box under this fraction of the width its text needs is a partial detection.
_NARROW_WIDTH_RATIO = 0.5
# A box over this multiple of the typical height has swallowed blank space (or
# its neighbour) and would overlap the next line.
_TALL_HEIGHT_RATIO = 1.3


# --------------------------------------------------------------------------- #
# Reading order
# --------------------------------------------------------------------------- #
def _center_y(box: list[int]) -> float:
    return (box[0] + box[2]) / 2


def _same_row(a: list[int], b: list[int]) -> bool:
    overlap = min(a[2], b[2]) - max(a[0], b[0])
    shortest = min(a[2] - a[0], b[2] - b[0])
    return shortest > 0 and overlap / shortest > _SAME_ROW_OVERLAP


def _x_overlaps(a: list[int], b: list[int]) -> bool:
    return min(a[3], b[3]) > max(a[1], b[1])


def _find_gutter(boxes: list[LineBox]) -> float | None:
    """The x position of a real column gutter, or ``None`` for one column.

    A gutter is a vertical strip that almost no line crosses, with at least two
    lines running down *both* sides of it at the same height on the page. That
    is what separates a two-column index from an ordinary letter whose date or
    signature merely sits at the right: the letter's body lines run straight
    across the gap."""
    edges = sorted({b.box_2d[1] for b in boxes} | {b.box_2d[3] for b in boxes})
    best, best_score = None, 0.0
    for lo, hi in zip(edges, edges[1:]):
        x = (lo + hi) / 2
        left = [b.box_2d for b in boxes if b.box_2d[3] <= x]
        right = [b.box_2d for b in boxes if b.box_2d[1] >= x]
        crossing = len(boxes) - len(left) - len(right)
        if min(len(left), len(right)) < 2 or crossing > 0.2 * len(boxes):
            continue
        # Both sides must run down the page together, not one after the other.
        shared = (min(max(b[2] for b in left), max(b[2] for b in right))
                  - max(min(b[0] for b in left), min(b[0] for b in right)))
        shorter = min(max(b[2] for b in s) - min(b[0] for b in s) for s in (left, right))
        if shorter <= 0 or shared / shorter < 0.5:
            continue
        score = min(len(left), len(right)) - crossing + (hi - lo) / 1000
        if score > best_score:
            best, best_score = x, score
    return best


def sort_for_reading_order(boxes: list[LineBox]) -> list[LineBox]:
    """Return ``boxes`` in reading order: down each column, columns left to
    right. A line that spans the columns (a page heading, say) is read between
    whatever sits above and below it."""
    ordered = sorted(boxes, key=lambda b: (_center_y(b.box_2d), b.box_2d[1]))
    gutter = _find_gutter(ordered) if len(ordered) > 3 else None
    if gutter is None:
        return _rows_left_to_right(ordered)
    out: list[LineBox] = []
    left: list[LineBox] = []
    right: list[LineBox] = []
    for b in ordered:
        if b.box_2d[3] <= gutter:
            left.append(b)
        elif b.box_2d[1] >= gutter:
            right.append(b)
        else:  # spans the columns: finish what's above it first
            out += sort_for_reading_order(left) + sort_for_reading_order(right) + [b]
            left, right = [], []
    return out + sort_for_reading_order(left) + sort_for_reading_order(right)


def _rows_left_to_right(ordered: list[LineBox]) -> list[LineBox]:
    """Within one column, read boxes that share a row left to right, however
    their centres happen to jitter."""
    out: list[LineBox] = []
    row: list[LineBox] = []
    for b in ordered:
        if row and not _same_row(row[0].box_2d, b.box_2d):
            out += sorted(row, key=lambda r: r.box_2d[1])
            row = []
        row.append(b)
    return out + sorted(row, key=lambda r: r.box_2d[1])


# --------------------------------------------------------------------------- #
# Text similarity
# --------------------------------------------------------------------------- #
# Every line is compared with every other, so what is worked out about each is kept.
_remembered = lru_cache(maxsize=2048)


@_remembered
def _letters(text: str) -> str:
    """Letters and digits only, unaccented and lowercase: spacing, punctuation
    and capitals are where two readings of the same line differ most."""
    text = unicodedata.normalize("NFKD", text.replace("ſ", "s")).lower()
    return "".join(c for c in text if c.isalnum())


@_remembered
def _pairs(letters: str) -> Counter:
    """Adjacent letter pairs, with the ends marked so one-letter lines count.
    There is one more of them than there are letters."""
    padded = f"^{letters}$"
    return Counter(padded[i:i + 2] for i in range(len(padded) - 1))


def _shared_pairs(a: str, b: str) -> int:
    others = _pairs(b)
    return sum(min(n, others.get(pair, 0)) for pair, n in _pairs(a).items())


def similarity(a: str, b: str) -> float:
    """How alike two readings are, 0-1 (shared letter pairs, order-insensitive
    and forgiving of a misread letter here and there)."""
    a, b = _letters(a), _letters(b)
    if not a or not b:
        return 0.0
    return 2 * _shared_pairs(a, b) / (len(a) + len(b) + 2)


def _pair_score(text: str, reading: str) -> float | None:
    """Value of pairing a transcription line with a detected reading, or
    ``None`` when they can't be the same line. An unreadable detection of about
    the right length may still be paired on position, for very little credit."""
    s = similarity(text, reading)
    if s >= _MIN_SIMILARITY:
        return 0.1 + s
    la, lb = len(_letters(text)), len(_letters(reading))
    if max(la, lb) and min(la, lb) / max(la, lb) < 0.5:
        return None
    return 0.1 + s / 2


# --------------------------------------------------------------------------- #
# Pairing
# --------------------------------------------------------------------------- #
# Transcription lines paired with detected boxes, by index. Usually one of each.
_Match = tuple[tuple[int, ...], tuple[int, ...]]

# The most lines one side may have run together (a whole paragraph returned as
# one line, or as one box).
_MAX_RUN = 8


def _align_in_order(texts: list[str], boxes: list[LineBox]) -> tuple[float, list[_Match]]:
    """Best order-preserving pairing of ``texts`` with ``boxes`` (dynamic
    programming). Besides one-to-one it allows several lines run together on
    either side: one box drawn round a paragraph, a paragraph transcribed
    without its line breaks, or a line detected as two boxes side by side."""
    n, m = len(texts), len(boxes)
    size_t = [len(_letters(t)) for t in texts]
    size_b = [len(_letters(b.text)) for b in boxes]
    best = [[0.0] * (m + 1) for _ in range(n + 1)]
    step: list[list[_Match | None]] = [[None] * (m + 1) for _ in range(n + 1)]

    def run_together(whole: str, parts: list[str]) -> float | None:
        s = similarity(whole, " ".join(parts))
        # Worth a little more than leaving all but one of the parts unpaired.
        return 0.1 * len(parts) + s if s > _RESCUE_SIMILARITY else None

    for i in range(n + 1):
        for j in range(m + 1):
            options: list[tuple[float, _Match]] = []
            if i:
                options.append((best[i - 1][j], ((i - 1,), ())))
            if j:
                options.append((best[i][j - 1], ((), (j - 1,))))
            if i and j:
                one = _pair_score(texts[i - 1], boxes[j - 1].text)
                if one is not None:
                    options.append((best[i - 1][j - 1] + one, ((i - 1,), (j - 1,))))
                for k in range(2, _MAX_RUN + 1):
                    # Only when the other side is long enough to hold them all.
                    if k <= j and size_t[i - 1] > 0.6 * sum(size_b[j - k:j]) and size_t[i - 1] > 1.2 * max(size_b[j - k:j]):
                        s = run_together(texts[i - 1], [b.text for b in boxes[j - k:j]])
                        if s is not None:
                            options.append((best[i - 1][j - k] + s, ((i - 1,), tuple(range(j - k, j)))))
                    if k <= i and size_b[j - 1] > 0.6 * sum(size_t[i - k:i]) and size_b[j - 1] > 1.2 * max(size_t[i - k:i]):
                        s = run_together(boxes[j - 1].text, texts[i - k:i])
                        if s is not None:
                            options.append((best[i - k][j - 1] + s, (tuple(range(i - k, i)), (j - 1,))))
            if options:
                best[i][j], step[i][j] = max(options, key=lambda o: o[0])
    matches: list[_Match] = []
    i, j = n, m
    while i or j:
        ts, bs = step[i][j]  # type: ignore[misc]
        if ts and bs:
            matches.append((ts, bs))
        i, j = i - len(ts), j - len(bs)
    return best[n][m], matches[::-1]


def _split_like(text: str, readings: list[str]) -> list[str]:
    """Break ``text`` into one piece per reading, at the word boundaries that
    make each piece most like its reading."""
    words = text.split()
    if len(words) < len(readings):
        return [text]
    # best[w]: score and cuts for the first w words over the readings so far
    best: dict[int, tuple[float, list[int]]] = {0: (0.0, [0])}
    for reading in readings:
        reached: dict[int, tuple[float, list[int]]] = {}
        for start, (score, cuts) in best.items():
            for end in range(start + 1, len(words) + 1):
                s = score + similarity(" ".join(words[start:end]), reading) * len(_letters(reading))
                if end not in reached or s > reached[end][0]:
                    reached[end] = (s, cuts + [end])
        best = reached
    if len(words) not in best:
        return [text]
    cuts = best[len(words)][1]
    return [" ".join(words[a:b]) for a, b in zip(cuts, cuts[1:])]


def _restore_line_breaks(texts: list[str], boxes: list[LineBox]) -> list[list[str]]:
    """Put back line breaks the transcription ran together, using the lines that
    were detected one above the other. Returns the pieces of each text."""
    boxes, matches = _match_lines(texts, boxes)
    out: list[list[str]] = []
    paired = {ts[0]: bs for ts, bs in matches if len(ts) == 1 and len(bs) > 1}
    for i, text in enumerate(texts):
        rows: list[list[LineBox]] = []
        for b in paired.get(i, ()):
            if rows and _same_row(rows[-1][-1].box_2d, boxes[b].box_2d):
                rows[-1].append(boxes[b])
            else:
                rows.append([boxes[b]])
        readings = [" ".join(b.text for b in row) for row in rows]
        out.append(_split_like(text, readings) if len(rows) > 1 else [text])
    return out


def _match_lines(texts: list[str], boxes: list[LineBox]) -> tuple[list[LineBox], list[_Match]]:
    """Pair texts with boxes, returning the box list the matches index into.

    The model is asked for reading order but sometimes walks a multi-column page
    row by row, so both its own order and the geometric one are tried and the
    better-matching one wins. Any leftovers whose text plainly matches are then
    paired regardless of sequence."""
    in_order = sort_for_reading_order(boxes)
    boxes, (_, matches) = max(
        ((order, _align_in_order(texts, order)) for order in (in_order, boxes)),
        key=lambda r: r[1][0],
    )
    used_t = {t for ts, _ in matches for t in ts}
    used_b = {b for _, bs in matches for b in bs}
    leftovers = sorted(
        ((similarity(texts[t], boxes[b].text), t, b)
         for t in range(len(texts)) if t not in used_t
         for b in range(len(boxes)) if b not in used_b),
        reverse=True,
    )
    for s, t, b in leftovers:
        if s < _RESCUE_SIMILARITY:
            break
        if t not in used_t and b not in used_b:
            matches.append(((t,), (b,)))
            used_t.add(t)
            used_b.add(b)
    return boxes, matches


# --------------------------------------------------------------------------- #
# Boxes
# --------------------------------------------------------------------------- #
def is_sideways(lines: list[tuple[str, int, int]]) -> bool:
    """True when a page was scanned turned on its side: given ``(text, width,
    height)`` of each line, most of the longer ones are taller than they are
    wide. Rules about rows and line heights don't apply to such a page."""
    shapes = [h > w for text, w, h in lines if len(text) >= 12]
    return sum(shapes) * 2 > len(shapes)


def _clean_boxes(detected: list[LineBox]) -> list[LineBox]:
    """Drop unusable boxes and repair swapped or out-of-range coordinates."""
    out = []
    for d in detected:
        if len(d.box_2d) != 4:
            continue
        y0, x0, y1, x1 = (max(0, min(1000, int(v))) for v in d.box_2d)
        y0, y1, x0, x1 = min(y0, y1), max(y0, y1), min(x0, x1), max(x0, x1)
        if y1 > y0 and x1 > x0:
            out.append(LineBox(text=d.text, box_2d=[y0, x0, y1, x1]))
    return out


def _union(boxes: list[list[int]]) -> list[int]:
    return [min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes)]


def _repair_sizes(placed: dict[int, PlacedLine]) -> None:
    """Fix boxes whose size can't be right for their text, in place.

    A box far too narrow for its words covers only part of the line, so it is
    widened to what the text needs. A box narrow because the *line* is short --
    a salutation, a signature, the end of a paragraph -- is left alone. A box
    much taller than its neighbours is cut back to the usual height."""
    lines = list(placed.values())
    if len(lines) < 3 or is_sideways(
        [(p.text, p.box_2d[3] - p.box_2d[1], p.box_2d[2] - p.box_2d[0]) for p in lines]
    ):
        return
    per_letter = median(
        (p.box_2d[3] - p.box_2d[1]) / max(1, len(p.text)) for p in lines
    )
    height = median(p.box_2d[2] - p.box_2d[0] for p in lines)
    right_edge = max(p.box_2d[3] for p in lines)
    for p in lines:
        y0, x0, y1, x1 = p.box_2d
        needed = per_letter * len(p.text)
        if x1 - x0 < needed * _NARROW_WIDTH_RATIO:
            x1 = max(x1, min(right_edge, round(x0 + needed)))
        if y1 - y0 > height * _TALL_HEIGHT_RATIO:
            y1 = round(y0 + height)
        p.box_2d = [y0, x0, y1, x1]


def _typical_step(boxes: list[list[int]], fallback: float) -> float:
    """Median distance from one line down to the next in the same column."""
    steps = [
        b[0] - a[0] for a, b in zip(boxes, boxes[1:])
        if b[0] > a[0] and _x_overlaps(a, b) and not _same_row(a, b)
    ]
    return median(steps) if steps else fallback


def _estimate_missing(texts: list[str], placed: dict[int, PlacedLine]) -> None:
    """Give every undetected line a box, in place: spread evenly in the space
    between the lines read before and after it, or continued at the column's
    usual spacing when there is nothing on the other side."""
    known = [placed[i].box_2d for i in sorted(placed)]
    height = median(b[2] - b[0] for b in known)
    step = max(_typical_step(known, height * 1.25), height + 1)
    per_letter = median(
        (p.box_2d[3] - p.box_2d[1]) / max(1, len(p.text)) for p in placed.values()
    )
    i = 0
    while i < len(texts):
        if i in placed:
            i += 1
            continue
        j = i
        while j < len(texts) and j not in placed:
            j += 1
        before = placed[i - 1].box_2d if i else None
        after = placed[j].box_2d if j < len(texts) else None
        ref = before or after
        between = (before and after and _x_overlaps(before, after)
                   and _center_y(after) > _center_y(before))
        for k in range(j - i):
            if between:
                cy = _center_y(before) + (_center_y(after) - _center_y(before)) * (k + 1) / (j - i + 1)
            elif before:
                cy = _center_y(before) + step * (k + 1)
            else:
                cy = _center_y(after) - step * (j - i - k)
            y0 = max(0, min(990, round(cy - height / 2)))
            width = per_letter * len(texts[i + k])
            x1 = max(ref[3] if width > (ref[3] - ref[1]) * 0.7 else 0, round(ref[1] + width))
            placed[i + k] = PlacedLine(
                text=texts[i + k],
                box_2d=[y0, ref[1], min(1000, round(y0 + height)), min(1000, x1)],
                is_interpolated=True,
            )
        i = j


def _is_repeat(extra: LineBox, placed: list[PlacedLine]) -> bool:
    """True when an unpaired detection adds nothing: a second or partial box for
    a line that already has its text, or a stray mark beside one."""
    letters = _letters(extra.text)
    return any(
        len(letters) <= 2
        or _shared_pairs(letters, _letters(p.text)) / (len(letters) + 1) > _RESCUE_SIMILARITY
        for p in placed if _same_row(p.box_2d, extra.box_2d)
    )


def _reading_place(box: list[int], lines: list[list[int]]) -> int:
    """Where among the boxes of ``lines``, which are in reading order, ``box`` is
    read: by its height, in the column it is nearest to."""
    y = _center_y(box)
    tops = [_center_y(b) for b in lines]
    height = median(b[2] - b[0] for b in lines)
    # Reading order jumps back up where the next column begins.
    starts = [0] + [i for i in range(1, len(lines)) if tops[i] < tops[i - 1] - 2 * height]
    places = []
    for start, end in zip(starts, starts[1:] + [len(lines)]):
        at = max((i + 1 for i in range(start, end) if tops[i] <= y), default=start)
        distance = min(
            abs(tops[i] - y) + max(0, lines[i][1] - box[3], box[1] - lines[i][3])
            for i in range(max(start, at - 1), min(end, at + 1))
        )
        places.append((distance, -at))
    return -min(places)[1]


def align_lines(
    transcription_lines: list[str], detected: list[LineBox]
) -> list[PlacedLine]:
    """Return ``PlacedLine`` items carrying the accurate transcription text.

    Every word of the transcription is returned, in order and unchanged, one
    item per line (a paragraph transcribed without its line breaks gets them
    back). The boxes are still in normalized 0-1000 space. ``is_interpolated``
    marks lines whose box had to be estimated because no detection matched, and
    ``second_reading`` keeps what the locating pass made of the line when the
    letters differ, so a reviewer can see where the two readings disagree. A
    detected line the transcription left out (a letterhead, a page number) is
    kept with its own text, marked ``is_extra``, so it stays findable.
    """
    texts: list[str] = []
    starts: set[int] = set()  # indexes of texts that follow a blank line
    for before, text in zip(["x", *transcription_lines], transcription_lines):
        if text.strip():
            if texts and not before.strip():
                starts.add(len(texts))
            texts.append(text)
    boxes = _clean_boxes(detected)
    if not texts:
        return [PlacedLine(text=b.text, box_2d=b.box_2d) for b in sort_for_reading_order(boxes)]
    if not boxes:
        # No spatial information at all: stack lines into evenly spaced,
        # full-width boxes so the page is still usable/searchable.
        return _synthetic_layout(texts, starts)

    if len(boxes) > len(texts):
        pieces = _restore_line_breaks(texts, boxes)
        starts = {sum(map(len, pieces[:i])) for i in starts}
        texts = [piece for line in pieces for piece in line]
    boxes, matches = _match_lines(texts, boxes)
    placed: dict[int, PlacedLine] = {}
    for ts, bs in matches:
        box = _union([boxes[b].box_2d for b in bs])
        reading = " ".join(boxes[b].text for b in bs)
        for k, t in enumerate(ts):  # one box over two lines: share it out
            h = (box[2] - box[0]) / len(ts)
            placed[t] = PlacedLine(
                text=texts[t],
                box_2d=[round(box[0] + k * h), box[1], round(box[0] + (k + 1) * h), box[3]],
                second_reading=reading if len(ts) == 1 and _letters(reading) != _letters(texts[t]) else "",
            )
    if not placed:
        return _synthetic_layout(texts, starts)
    _repair_sizes(placed)
    _estimate_missing(texts, placed)
    for i in starts:
        placed[i].new_paragraph = True
    result = [placed[i] for i in range(len(texts))]

    used = {b for _, bs in matches for b in bs}
    for j, extra in enumerate(boxes):
        if j in used or not extra.text.strip() or _is_repeat(extra, result):
            continue
        at = _reading_place(extra.box_2d, [p.box_2d for p in result])
        result.insert(at, PlacedLine(text=extra.text, box_2d=extra.box_2d, is_extra=True))
    return result


def _synthetic_layout(lines: list[str], starts: set[int]) -> list[PlacedLine]:
    if not lines:
        return []
    n = len(lines)
    margin = 40
    usable = 1000 - 2 * margin
    step = usable / n
    out: list[PlacedLine] = []
    for i, text in enumerate(lines):
        ymin = int(margin + i * step)
        ymax = int(margin + (i + 1) * step) - 4
        out.append(
            PlacedLine(
                text=text,
                box_2d=[ymin, margin, ymax, 1000 - margin],
                is_interpolated=True,
                new_paragraph=i in starts,
            )
        )
    return out


# --------------------------------------------------------------------------- #
# Word boxes from Tesseract
# --------------------------------------------------------------------------- #
_WORD_EDGE = re.compile(r"^\W+|\W+$", re.UNICODE)


def _norm_word(s: str) -> str:
    """Normalize a single token for matching: drop surrounding punctuation and
    lowercase, so 'Death,' and 'death' compare equal."""
    return _WORD_EDGE.sub("", s).lower()


def align_words(
    line_text: str,
    ocr_words: list[OcrWord],
    line_box: PixelBox,
    *,
    matched_conf: int,
    fallback_conf: int,
    fallback: list[OcrWord] | None = None,
) -> list[OcrWord]:
    """Place each word of ``line_text`` on a real OCR box where the two agree.

    ``line_text`` is the authoritative (Gemini) transcription of one line;
    ``ocr_words`` are Tesseract's per-word detections for that line, in page
    pixels. Every word of ``line_text`` is returned, in order, with its text
    unchanged -- the OCR engine never edits the transcription. A real OCR box is
    adopted only for words whose text *matches* an OCR word (so a misread can't
    drag a word to the wrong place); the rest keep their ``fallback`` box when
    given one, and otherwise get a box interpolated between their matched
    neighbours, or split proportionally across ``line_box`` when there are none.
    ``matched_conf`` is written for adopted boxes, ``fallback_conf`` for
    synthesized ones.
    """
    gold = line_text.split()
    if not gold:
        return []
    assigned: list[OcrWord | None] = [None] * len(gold)
    if ocr_words:
        norm_g = [_norm_word(w) for w in gold]
        norm_o = [_norm_word(w.text) for w in ocr_words]
        matcher = SequenceMatcher(a=norm_g, b=norm_o, autojunk=False)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag != "equal":
                # Only adopt geometry where the text agrees; replace/delete/
                # insert all fall through to interpolation below.
                continue
            for k in range(i2 - i1):
                assigned[i1 + k] = OcrWord(
                    text=gold[i1 + k],
                    box=ocr_words[j1 + k].box,
                    confidence=matched_conf,
                )
    if fallback and len(fallback) == len(gold):
        return [a or f for a, f in zip(assigned, fallback)]
    return _fill_word_gaps(gold, assigned, line_box, fallback_conf)


def _fill_word_gaps(
    gold: list[str],
    assigned: list[OcrWord | None],
    line_box: PixelBox,
    fallback_conf: int,
) -> list[OcrWord]:
    """Give every still-unmatched word a synthesized box in the horizontal gap
    between its nearest matched neighbours (or the line edges), distributed by
    word length. Vertical extent is borrowed from a neighbour, else the line."""
    n = len(gold)
    out: list[OcrWord] = [None] * n  # type: ignore[list-item]
    i = 0
    while i < n:
        if assigned[i] is not None:
            out[i] = assigned[i]  # type: ignore[assignment]
            i += 1
            continue
        j = i
        while j < n and assigned[j] is None:
            j += 1
        left = assigned[i - 1].box if i > 0 else None
        right = assigned[j].box if j < n else None
        x_left = left.x1 if left else line_box.x0
        x_right = right.x0 if right else line_box.x1
        if x_right <= x_left:
            x_right = x_left + 1
        ref = left or right
        y0 = ref.y0 if ref else line_box.y0
        y1 = ref.y1 if ref else line_box.y1
        run = gold[i:j]
        total = max(1, sum(len(w) for w in run) + max(0, len(run) - 1))
        span = x_right - x_left
        cursor = 0
        for k, word in enumerate(run):
            start, end = cursor, cursor + len(word)
            wx0 = x_left + round(start / total * span)
            wx1 = x_left + round(end / total * span)
            if wx1 <= wx0:
                wx1 = wx0 + 1
            out[i + k] = OcrWord(
                text=word,
                box=PixelBox(x0=wx0, y0=y0, x1=wx1, y1=y1),
                confidence=fallback_conf,
            )
            cursor = end + 1
        i = j
    return out
