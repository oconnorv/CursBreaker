"""Build valid hOCR 1.2 from transcribed lines.

hOCR is an HTML microformat: an ``ocr_page`` contains lines (``ocr_line``) which
contain words (``ocrx_word``). Each element carries a ``title`` attribute whose
``bbox x0 y0 x1 y1`` gives its pixel rectangle (origin top-left). Pairing this
file with the page image makes the text searchable and findable on the page.

The AI services return *line* boxes, never reliable word boxes. Word boxes are
measured from the ink of the page (see ``ink``); where that isn't possible a line
box is split in proportion to word length, which keeps words individually
searchable.
"""

from __future__ import annotations

import html
import re
import unicodedata
from collections.abc import Callable

import lxml.html
from lxml import etree

from .models import (
    CHECKED_CONFIDENCE,
    UNSURE_CONFIDENCE,
    FinishedText,
    OcrWord,
    PageResult,
    PixelBox,
    TranscribedLine,
)

XHTML_NS = "http://www.w3.org/1999/xhtml"
XML_NS = "http://www.w3.org/XML/1998/namespace"
DOCTYPE = (
    '<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.0 Transitional//EN" '
    '"http://www.w3.org/TR/xhtml1/DTD/xhtml1-transitional.dtd">'
)
CAPABILITIES = "ocr_page ocr_carea ocr_par ocr_line ocrx_word"


def _clamp(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, v))


def normalized_to_pixel(box_2d: list[int], width: int, height: int) -> PixelBox:
    """Convert Gemini's ``[ymin, xmin, ymax, xmax]`` (0-1000) to pixels."""
    ymin, xmin, ymax, xmax = box_2d[0], box_2d[1], box_2d[2], box_2d[3]
    x0 = round(xmin / 1000.0 * width)
    x1 = round(xmax / 1000.0 * width)
    y0 = round(ymin / 1000.0 * height)
    y1 = round(ymax / 1000.0 * height)
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    return PixelBox(
        x0=_clamp(x0, 0, width),
        y0=_clamp(y0, 0, height),
        x1=_clamp(x1, 0, width),
        y1=_clamp(y1, 0, height),
    )


def runs_right_to_left(text: str) -> bool:
    """True for text in Hebrew, Yiddish, Arabic and the like."""
    kinds = [unicodedata.bidirectional(c) for c in text if c.isalpha()]
    return sum(k in ("R", "AL") for k in kinds) * 2 > len(kinds)


def split_line_into_words(
    text: str, box: PixelBox, turned: int = 0
) -> list[tuple[str, PixelBox]]:
    """Split a line box into per-word boxes proportional to word length. ``turned``
    is how far the page has to be turned clockwise to read the line."""
    if turned:
        upright = split_line_into_words(text, box.turned(turned))
        return [(word, b.turned(-turned)) for word, b in upright]
    words = text.split()
    if not words:
        return []
    if runs_right_to_left(text):  # the first word is at the right
        flip = box.x0 + box.x1
        return [
            (word, PixelBox(x0=flip - b.x1, y0=b.y0, x1=flip - b.x0, y1=b.y1))
            for word, b in _split_left_to_right(words, box)
        ]
    return _split_left_to_right(words, box)


def _split_left_to_right(words: list[str], box: PixelBox) -> list[tuple[str, PixelBox]]:
    joined = " ".join(words)
    total = len(joined)
    span = box.x1 - box.x0
    out: list[tuple[str, PixelBox]] = []
    cursor = 0
    for word in words:
        start, end = cursor, cursor + len(word)
        if total > 0:
            wx0 = box.x0 + round(start / total * span)
            wx1 = box.x0 + round(end / total * span)
        else:
            wx0, wx1 = box.x0, box.x1
        if wx1 <= wx0:
            wx1 = wx0 + 1
        out.append((word, PixelBox(x0=wx0, y0=box.y0, x1=wx1, y1=box.y1)))
        cursor = end + 1  # skip the separating space
    boxes = sanitize_word_boxes([b for _, b in out], box)
    return [(word, b) for (word, _), b in zip(out, boxes)]


def sanitize_word_boxes(
    boxes: list[PixelBox], line_box: PixelBox, *, min_width: int = 2
) -> list[PixelBox]:
    """Clean per-word boxes in reading order: clip any overlap between adjacent
    boxes at their shared midpoint, then grow degenerate (sub-``min_width``)
    boxes into the surrounding gap. Length- and order-preserving. Synthesized
    boxes carry inter-word gaps to grow into, so a word whose proportional slice
    rounded to nothing becomes a real box instead of a 1px sliver."""
    if not boxes:
        return list(boxes)
    xs = [[b.x0, b.y0, b.x1, b.y1] for b in boxes]
    lo = min([line_box.x0, *(b[0] for b in xs)])   # widen to any legit overhang
    hi = max([line_box.x1, *(b[2] for b in xs)])
    for i in range(len(xs) - 1):
        a, b = xs[i], xs[i + 1]
        if b[0] < a[2]:                            # clip the overlap at the midpoint
            mid = (b[0] + a[2]) // 2
            a[2] = b[0] = mid
    for i, box in enumerate(xs):
        if box[2] - box[0] >= min_width:
            continue
        right = xs[i + 1][0] if i + 1 < len(xs) else hi
        left = xs[i - 1][2] if i - 1 >= 0 else lo
        box[2] = min(max(box[2], box[0] + min_width), right)
        if box[2] - box[0] < min_width:
            box[0] = max(min(box[0], box[2] - min_width), left)
        if box[2] <= box[0]:                       # truly no room -> at least 1px
            box[2] = box[0] + 1
    return [PixelBox(x0=b[0], y0=b[1], x1=b[2], y1=b[3]) for b in xs]


def word_boxes_sane(
    boxes: list[PixelBox], line_box: PixelBox, *, min_width: int = 2, max_overlap: float = 0.5
) -> bool:
    """True when a line's per-word boxes are usable: none degenerate, and no pair
    overlapping more than ``max_overlap`` of the smaller box. Shaky word detection
    (e.g. Tesseract on a hard hand) can return nested or zero-width boxes; when it
    does, the builders fall back to the clean proportional split instead."""
    if not boxes:
        return True
    if any(b.width() < min_width or b.height() < min_width for b in boxes):
        return False
    for a, b in zip(boxes, boxes[1:]):
        ix = max(0, min(a.x1, b.x1) - max(a.x0, b.x0))
        iy = max(0, min(a.y1, b.y1) - max(a.y0, b.y0))
        smaller = min(a.width() * a.height(), b.width() * b.height())
        if smaller and (ix * iy) / smaller > max_overlap:
            return False
    return True


def word_boxes_for_line(line: TranscribedLine) -> list[tuple[str, PixelBox, int]]:
    """Per-word ``(text, box, confidence)`` for a line. Uses measured boxes when
    the line carries usable ones; otherwise -- or when those boxes fail the
    sanity check -- falls back to the sanitized proportional split, so a line
    never emits word geometry worse than the synthesized boxes."""
    if line.words and word_boxes_sane([w.box for w in line.words], line.box):
        words = [(w.text, w.box, w.confidence) for w in line.words]
    else:
        words = [
            (text, wbox, line.confidence)
            for text, wbox in split_line_into_words(line.text, line.box, line.turned)
        ]
    if line.checked:
        return [(text, wbox, CHECKED_CONFIDENCE) for text, wbox, _ in words]
    return [(text, wbox, min(conf, CHECKED_CONFIDENCE - 1)) for text, wbox, conf in words]


def _bbox(b: PixelBox) -> str:
    return f"bbox {b.x0} {b.y0} {b.x1} {b.y1}"


def _union(lines: list[TranscribedLine], width: int, height: int) -> PixelBox:
    if not lines:
        return PixelBox(x0=0, y0=0, x1=width, y1=height)
    x0 = min(l.box.x0 for l in lines)
    y0 = min(l.box.y0 for l in lines)
    x1 = max(l.box.x1 for l in lines)
    y1 = max(l.box.y1 for l in lines)
    return PixelBox(x0=x0, y0=y0, x1=x1, y1=y1)


def split_before(
    lines: list[TranscribedLine], starts: Callable[[TranscribedLine], bool]
) -> list[list[TranscribedLine]]:
    """``lines`` in pieces, a new one beginning with every line that ``starts`` one."""
    pieces: list[list[TranscribedLine]] = []
    for line in lines:
        if not pieces or starts(line):
            pieces.append([])
        pieces[-1].append(line)
    return pieces


def _q(tag: str) -> str:
    return f"{{{XHTML_NS}}}{tag}"


def _sub(parent, tag: str, **attrib) -> etree._Element:
    el = etree.SubElement(parent, _q(tag))
    for k, v in attrib.items():
        el.set(k.replace("_", "-") if k == "http_equiv" else k, v)
    return el


def build_hocr(
    pages: list[PageResult],
    *,
    ocr_system: str = "CursBreaker",
    language: str = "en",
) -> bytes:
    root = etree.Element(_q("html"), nsmap={None: XHTML_NS})
    root.set(f"{{{XML_NS}}}lang", language)

    head = _sub(root, "head")
    title = _sub(head, "title")
    title.text = "CursBreaker hOCR"
    _sub(head, "meta", http_equiv="Content-Type", content="text/html; charset=utf-8")
    _sub(head, "meta", name="ocr-system", content=ocr_system)
    _sub(head, "meta", name="ocr-capabilities", content=CAPABILITIES)

    body = _sub(root, "body")
    for pi, page in enumerate(pages, start=1):
        _build_page(body, page, pi, language=language)

    return etree.tostring(
        etree.ElementTree(root),
        xml_declaration=True,
        encoding="UTF-8",
        pretty_print=True,
        doctype=DOCTYPE,
    )


def _build_page(body, page: PageResult, pi: int, *, language: str) -> None:
    page_div = _sub(
        body,
        "div",
        **{
            "class": "ocr_page",
            "id": f"page_{pi}",
            "title": f'image "{page.source or page.image_name}"; bbox 0 0 {page.width} {page.height}; ppageno {pi - 1}',
        },
    )
    par_number = line_number = 0
    blocks = split_before(page.lines, lambda line: line.new_block)
    for block_number, block in enumerate(blocks or [[]], start=1):
        carea = _sub(
            page_div,
            "div",
            **{
                "class": "ocr_carea",
                "id": f"block_{pi}_{block_number}",
                "title": _bbox(_union(block, page.width, page.height)),
            },
        )
        for paragraph in split_before(block, lambda line: line.new_paragraph):
            par_number += 1
            par = _sub(
                carea,
                "p",
                **{
                    "class": "ocr_par",
                    "id": f"par_{pi}_{par_number}",
                    "title": f"{_bbox(_union(paragraph, page.width, page.height))}; lang {language}",
                },
            )
            for line in paragraph:
                line_number += 1
                _build_line(par, line, f"{pi}_{line_number}", language=language)


def _build_line(par, line: TranscribedLine, number: str, *, language: str) -> None:
    # Approximate baseline ~20 % above the line's bottom edge (typical
    # descender depth). hOCR baseline offset is measured upward from the
    # bbox bottom and written as a negative number. Lines that run up or down the
    # page have their direction there instead, as Tesseract writes it.
    descender = max(1, line.box.height() // 5)
    direction = f"textangle {line.turned}" if line.turned else f"baseline 0 -{descender}"
    line_span = _sub(
        par,
        "span",
        **{
            "class": "ocr_line",
            "id": f"line_{number}",
            "title": f"{_bbox(line.box)}; {direction}; lang {language}"
            + ("; x_not_in_text 1" if line.is_extra and not line.checked else ""),
        },
    )
    word_iter = word_boxes_for_line(line)
    for wi, (word_text, wbox, wconf) in enumerate(word_iter, start=1):
        w = _sub(
            line_span,
            "span",
            **{
                "class": "ocrx_word",
                "id": f"word_{number}_{wi}",
                "title": f"{_bbox(wbox)}; x_wconf {wconf}",
            },
        )
        w.text = word_text


# ---- reading hOCR back --------------------------------------------------------
_LINE_CLASSES = (
    "ocr_line", "ocrx_line", "ocr_header", "ocr_footer", "ocr_caption", "ocr_textfloat",
)


def read_hocr(data: bytes) -> FinishedText:
    """Read an hOCR file, ours or another program's, so that it can be corrected.
    Raises ``ValueError`` if it has no pages."""
    # XML itself doesn't know HTML's names for characters, like &nbsp;.
    data = re.sub(
        rb"&(?!(?:amp|lt|gt|quot|apos);)[A-Za-z0-9]+;",
        lambda name: html.unescape(name[0].decode()).encode("ascii", "xmlcharrefreplace"),
        data,
    )
    try:
        root = etree.fromstring(data, etree.XMLParser(resolve_entities=False, no_network=True))
    except etree.XMLSyntaxError:  # plain HTML
        try:
            root = lxml.html.fromstring(data, parser=lxml.html.HTMLParser(encoding="utf-8"))
        except (etree.ParserError, etree.XMLSyntaxError) as exc:
            raise ValueError("it isn't an hOCR file") from exc
    system = "".join(root.xpath('//*[local-name()="meta"][@name="ocr-system"]/@content')[:1])
    pages = [_read_page(el) for el in _with_class(root, "ocr_page")]
    if not pages:
        raise ValueError("it has no pages")
    # In our own files, the confidence also says what a person has checked and, for
    # handwriting, which positions are guesses.
    ours = "CursBreaker" in system
    handwriting = system.startswith("CursBreaker (") and "(text)" not in system
    for line in (line for page in pages for line in page.lines if line.words):
        sure = [word.confidence for word in line.words]
        line.checked = ours and min(sure) == CHECKED_CONFIDENCE
        line.position_estimated |= handwriting and max(sure) <= UNSURE_CONFIDENCE
    for page in pages:
        page.plain_text = page.text_from_lines()
    if not ours:
        system = f"{system or 'unknown'}; corrected in CursBreaker"
    return FinishedText(ocr_system=system, pages=pages)


def _read_page(page_el) -> PageResult:
    corners = _property(page_el, "bbox")
    if len(corners) != 4 or corners[2] <= 0 or corners[3] <= 0:
        raise ValueError("it doesn't say how large its pages are")
    width, height = round(corners[2]), round(corners[3])
    lines: list[TranscribedLine] = []
    paragraph = block = None
    for el in _with_class(page_el, *_LINE_CLASSES):
        if _with_class(el, *_LINE_CLASSES):
            continue  # a block that holds lines
        words = [w for w in _with_class(el, "ocrx_word") if _text(w)]
        text = " ".join(map(_text, words)) or _text(el)
        if not text:
            continue
        line = TranscribedLine(text=text, box=PixelBox(x0=0, y0=0, x1=width, y1=height))
        corners = _property(el, "bbox")
        if len(corners) == 4:
            line.box = box_on_page(corners, width, height)
        else:
            line.position_estimated = True
        line.turned = round(sum(_property(el, "textangle")[:1]) / 90) * 90 % 360
        if words and all(len(_property(w, "bbox")) == 4 for w in words):
            line.words = [
                OcrWord(text=part, box=part_box, confidence=round(sure))
                for w in words
                for sure in _property(w, "x_wconf")[:1] or [line.confidence]
                for part, part_box in split_line_into_words(
                    _text(w), box_on_page(_property(w, "bbox"), width, height), line.turned
                )
            ]
        line.is_extra = bool(_property(el, "x_not_in_text"))
        before = paragraph, block
        paragraph = _around(el, "ocr_par", paragraph)
        block = _around(el, "ocr_carea", block)
        line.new_paragraph = bool(lines) and paragraph is not before[0]
        line.new_block = bool(lines) and (
            block is not before[1] or line.turned != lines[-1].turned
        )
        lines.append(line)
    return PageResult(image_name="", width=width, height=height, lines=lines, plain_text="")


def _with_class(el, *names: str) -> list:
    """The elements inside ``el`` that have one of these classes."""
    has = " or ".join(
        f'contains(concat(" ", normalize-space(@class), " "), " {name} ")' for name in names
    )
    return el.xpath(f".//*[{has}]")


def _around(el, name: str, otherwise):
    """The nearest element of this class that ``el`` is in, if there is one."""
    return next(iter(el.xpath(f'ancestor::*[contains(@class, "{name}")][1]')), otherwise)


def _text(el) -> str:
    return " ".join("".join(el.itertext()).split())


def _property(el, name: str) -> list[float]:
    """The numbers of one property in an hOCR title, as in ``bbox 10 20 30 40``."""
    match = re.search(rf"(?:^|;)\s*{name}((?:\s+-?[\d.]+)+)", el.get("title", ""))
    return [float(n) for n in match.group(1).split()] if match else []


def box_on_page(corners, width: int, height: int) -> PixelBox:
    """A box from two opposite corners, kept on the page and never empty."""
    x0, y0, x1, y1 = (round(c) for c in corners)
    x0, x1 = sorted((_clamp(x0, 0, width), _clamp(x1, 0, width)))
    y0, y1 = sorted((_clamp(y0, 0, height), _clamp(y1, 0, height)))
    x0, y0 = min(x0, max(0, width - 2)), min(y0, max(0, height - 2))
    return PixelBox(x0=x0, y0=y0, x1=max(x1, x0 + 2), y1=max(y1, y0 + 2))
