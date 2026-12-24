"""Build a searchable PDF: page image + invisible OCR text overlay.

Each PDF page shows the rendered page image and carries an *invisible*
text layer placed at the bounding-box positions. Users see the original
handwriting, and any PDF viewer can select/search the transcribed text
on top of it.

The text uses PyMuPDF's ``render_mode=3``, which writes the characters
into the PDF content stream without filling or stroking them: invisible
on screen, but harvested by every PDF text extractor and search index.

The same text is what a screen reader reads aloud (see ``tagged_pdf``).
"""

from __future__ import annotations

import io
import os
import re
import shutil
from itertools import combinations, groupby, pairwise, zip_longest
from pathlib import Path
from statistics import median

import pymupdf

from . import tagged_pdf
from .hocr import runs_right_to_left, word_boxes_for_line
from .models import PageResult

_FONT_NAME = "cb-uni"
_FONT_PATH = Path(__file__).parent / "fonts" / "DejaVuSans.ttf"
_FONT: pymupdf.Font | None = None


def _overlay_font() -> pymupdf.Font | None:
    """The bundled Unicode font, parsed once and shared across pages and documents.
    None if the file is somehow missing."""
    global _FONT
    if _FONT is None and _FONT_PATH.is_file():
        _FONT = pymupdf.Font(fontfile=str(_FONT_PATH))
    return _FONT


def _turned_back(turned: int, page: pymupdf.Rect) -> pymupdf.Matrix:
    """From places on a page that has been turned clockwise by this many degrees to
    the same places on the page as it is."""
    return {
        90: pymupdf.Matrix(0, -1, 1, 0, 0, page.height),
        180: pymupdf.Matrix(-1, 0, 0, -1, page.width, page.height),
        270: pymupdf.Matrix(0, 1, -1, 0, page.width, 0),
    }.get(turned, pymupdf.Identity)


def _text_of(pdf_page, page_result: PageResult, marked: bool) -> tuple[str, list[list[int]]]:
    """What writes the invisible (``3 Tr``) OCR text of a page, as PDF content. The
    words and their places come from the same source as in hOCR and ALTO. With
    ``marked``, every line gets a number for ``tagged_pdf``. The second result has
    these numbers, paragraph by paragraph.

    Box coordinates are in the OCR image's pixel space (the upright render the
    model saw); we scale them to the page's displayed size, then map them through
    the derotation matrix for pages stored with a rotation (placement verified
    for 90/180/270). Words that run up or down the page are worked out with the
    page turned so that they are upright."""
    content, paragraphs = "", []
    if not page_result.width or not page_result.height:
        return content, paragraphs
    shown, rotation = pdf_page.rect, pdf_page.rotation  # as it is displayed
    scale = pymupdf.Matrix(shown.width / page_result.width, shown.height / page_result.height)
    derotated = pdf_page.derotation_matrix
    if _overlay_font():
        pdf_page.insert_font(fontname=_FONT_NAME, fontfile=str(_FONT_PATH))
    begins = True  # whether the next line begins a paragraph
    pdf_page.set_rotation(0)  # the text is written on the page as it is stored
    try:
        for line in page_result.lines:
            begins = begins or line.new_paragraph or line.new_block
            back = _turned_back(line.turned, shown)
            words = [
                (word, pymupdf.Rect(box.x0, box.y0, box.x1, box.y1) * scale * ~back)
                for word, box, _ in word_boxes_for_line(line)
                if box.x1 > box.x0 and box.y1 > box.y0
            ]
            if not words:
                continue
            words = zip((word for word, _ in words), _evenly([place for _, place in words]))
            written = "".join(
                (_in_our_font if ours else _in_other_fonts)(pdf_page, run, back * derotated)
                for ours, run in groupby(words, key=lambda item: _in_reach(item[0]))
            )
            if begins:
                paragraphs.append([])
            number = sum(map(len, paragraphs))
            paragraphs[-1].append(number)
            content += tagged_pdf.marked(number, written) if marked else written
            begins = False
    finally:
        pdf_page.set_rotation(rotation)
    return content, paragraphs


def _evenly(places: list[pymupdf.Rect]) -> list[pymupdf.Rect]:
    """The places of the words in a line, but all of one height, along one straight
    line, and with a space between them.

    Handwritten words are as tall as their letters happen to be, and run into each
    other. Many programs take the text out of a PDF by where it is, though: to them,
    words without a space are one word, and uneven ones belong to different lines. On
    twenty pages of George Washington's letter book, this brought Firefox from 73% of
    the words in the right order to 99.8%. pdftotext, by which many library systems
    fill their search, went from 58% to 97% (on pages of natural size). It covers the
    written words no less than their own boxes did."""
    middles = sorted(((p.x0 + p.x1) / 2, (p.y0 + p.y1) / 2) for p in places)
    apart = median(p.height for p in places)  # closer ones don't tell much about the slope
    slopes = [
        (y2 - y1) / (x2 - x1)
        for (x1, y1), (x2, y2) in combinations(middles, 2) if x2 - x1 > apart
    ]
    slope = median(slopes) if slopes and len(places) > 3 else 0
    level = median(y - slope * x for x, y in middles)
    line = [level + slope * (p.x0 + p.x1) / 2 for p in places]
    # As far up and down from there as seven of ten words need it.
    enough = int(0.7 * len(places))
    up = sorted(y - p.y0 for p, y in zip(places, line))[enough]
    down = sorted(p.y1 - y for p, y in zip(places, line))[enough]
    even = [pymupdf.Rect(p.x0, y - up, p.x1, y + down) for p, y in zip(places, line)]
    space = 0.22 * (up + down)  # a quarter of the text size
    for one, following in pairwise(sorted(even, key=lambda p: p.x0)):
        one.x1 = max(min(one.x1, following.x0 - space), (one.x0 + one.x1) / 2)
    return even


def _in_reach(word: str) -> bool:
    font = _overlay_font()
    return bool(font) and all(font.has_glyph(ord(c)) for c in word)


def _in_our_font(pdf_page, words, turn: pymupdf.Matrix) -> str:
    """Words as ``(word, place)``, on a page that ``turn`` takes to the one that is
    stored.

    What a PDF viewer highlights is the font's rectangle around the word. So each
    word is sized to make that rectangle exactly as tall as its place and stretched
    to be exactly as wide: search and selection then cover the handwritten word,
    however widely it was written. A space after each word keeps them apart for
    programs that go by the text alone."""
    font = _overlay_font()
    to_pdf = turn * ~pdf_page.transformation_matrix
    content = "BT 3 Tr\n"
    for word, place in words:
        size = place.height / (font.ascender - font.descender)
        stretch = place.width / font.text_length(word, size)
        # The baseline, high enough above the box's bottom to leave room for tails.
        baseline = place.y1 + font.descender * size
        where = pymupdf.Matrix(stretch, 0, 0, -1, place.x0, baseline) * to_pdf
        numbers = " ".join(f"{n:.4f}" for n in where)  # PDF doesn't know 1e-05
        # PDF text is stored in the order it's seen, left to right.
        seen = word[::-1] if runs_right_to_left(word) else word
        glyphs = "".join(f"{font.has_glyph(ord(c)):04x}" for c in seen + " ")
        content += f"/{_FONT_NAME} {size:.4f} Tf {numbers} Tm <{glyphs}> Tj\n"
    return content + "ET\n"


def _in_other_fonts(pdf_page, words, turn: pymupdf.Matrix) -> str:
    """The same for words in scripts the bundled font lacks (Chinese, Japanese, Korean,
    Hindi ...). PyMuPDF's ``TextWriter`` finds a font that has them, but can't stretch
    words one by one, so these are only sized to fit inside their box."""
    font = _overlay_font() or pymupdf.Font("helv")
    writer = pymupdf.TextWriter(pdf_page.rect)
    for word, place in words:
        size = max(1.0, min(place.width / max(0.1, font.text_length(word, 1)), place.height))
        baseline = (place.y0 + place.y1) / 2 + 0.35 * size
        writer.append(pymupdf.Point(place.x0, baseline), word + " ", font=font, fontsize=size)
    writer.write_text(
        pdf_page, render_mode=3,
        matrix=None if turn == pymupdf.Identity else writer.ctm * turn * writer.ictm,
    )
    # It has added this to the page. We put it where it belongs among the other text.
    stream, doc = pdf_page.get_contents()[-1], pdf_page.parent
    content = doc.xref_stream(stream).decode("latin-1")
    doc.update_stream(stream, b" ")
    return content


_TEXT_ONLY = {b"q", b"Q", b"BT", b"ET", b"cm", b"Tm", b"Tf", b"Tr", b"TJ", b"w", b"M"}


def _is_text_layer(stream: bytes) -> bool:
    """True for a content stream that does nothing but write invisible text. That
    is how earlier versions of this module added theirs to a page."""
    bare = re.sub(rb"<[0-9A-Fa-f]*>|/\S+", b"", stream)  # without the text and the names
    texts = bare.split(b"BT")[1:]
    return (
        bool(texts)
        and set(re.findall(rb"[A-Za-z]+", bare)) <= _TEXT_ONLY
        and set(re.findall(rb"(\S+) Tr\b", bare)) == {b"3"}
        and all(b"3 Tr" in text.partition(b"TJ")[0] for text in texts)
    )


def _streams_without_text(pdf_page, by_earlier_versions: bool) -> list[int]:
    """The page's content, without the text an earlier run or an earlier round of
    corrections laid over it."""
    doc = pdf_page.parent
    keep = [x for x in pdf_page.get_contents() if not tagged_pdf.is_ours(doc, x)]
    if by_earlier_versions:
        keep = [x for x in keep if not _is_text_layer(doc.xref_stream(x))]
    tagged_pdf.set_contents(pdf_page, keep)
    pdf_page.wrap_contents()  # what it leaves behind, such as a scale, isn't for our text
    streams = pdf_page.get_contents()
    for added in set(streams) - set(keep):
        tagged_pdf.claim(doc, added)
    return streams


def _add_text(
    doc: pymupdf.Document, pages: list[PageResult], title: str, language: str
) -> None:
    """The text of all pages, and what it takes to have the document read aloud. Pages
    after the last of ``pages`` haven't been read yet, and get no text."""
    known = doc.xref_length()
    marked = tagged_pdf.can_be_tagged(doc)
    marks = tagged_pdf.ScanMarks(doc)
    spoken = []
    for pdf_page, page_result in zip_longest(doc, pages):
        streams = _streams_without_text(pdf_page, by_earlier_versions=bool(page_result))
        text, paragraphs = _text_of(pdf_page, page_result, marked) if page_result else ("", [])
        if marked:
            streams = marks.around(streams, has_text=bool(paragraphs))
        if text:
            streams.append(tagged_pdf.new_stream(doc, text))
        tagged_pdf.set_contents(pdf_page, streams)
        spoken.append(paragraphs)
    if marked:
        tagged_pdf.add_structure(doc, spoken, title)
    tagged_pdf.name_document(doc, title, language)
    # Text in the new fonts is written in glyph numbers. That is what a reader assumes
    # anyway, but the standards for archiving (PDF/A) want it said.
    for xref in range(known, doc.xref_length()):
        if doc.xref_get_key(xref, "Subtype")[1] == "/CIDFontType2":
            doc.xref_set_key(xref, "CIDToGIDMap", "/Identity")


def write_searchable_pdf_over_source(
    src_pdf_path: str | Path, pages: list[PageResult], out_path: str | Path,
    *, title: str = "", language: str = "",
) -> None:
    """Searchable PDF for a *PDF* input: overlay the invisible OCR text onto a
    copy of the original PDF, preserving its images/vectors, page sizes and
    orientation exactly -- no re-rasterization, so the user keeps their original
    image quality. ``pages[i]`` corresponds to source page ``i``.

    A text layer that CursBreaker added before is replaced. So this also puts
    corrections into a finished PDF, in place: ``out_path`` may be the source.

    The text layer is *appended* to a byte-for-byte copy of the source with an
    incremental save: PyMuPDF writes only the new overlay objects (a few KB per
    page) to the end of the file, never rewriting or serializing the whole
    document. Memory stays flat no matter how large the PDF is -- the earlier
    approach built the entire PDF in RAM (``doc.tobytes()``) and could raise
    ``MemoryError`` on big files -- and the user's original bytes are left
    untouched (the output is the original with the searchable layer appended).
    If a particular PDF can't be saved incrementally (e.g. PyMuPDF had to repair
    it on open), we fall back to a full save, still streamed to a file rather
    than held in memory."""
    src_pdf_path = Path(src_pdf_path)
    out_path = Path(out_path)
    # Validate against the source before creating any output file.
    with pymupdf.open(str(src_pdf_path)) as src:
        if len(pages) > src.page_count:
            raise ValueError("more OCR pages than the source PDF has")
    # Copy first, then open the copy: an incremental save can only append to a
    # file that already holds the original, and this keeps the source read-only.
    # The copy takes the output's name only once it is complete and closed (on
    # Windows an open file can't be replaced), so a full disk leaves no half file.
    copy = out_path.with_name(out_path.name + ".tmp")
    full = out_path.with_name(out_path.name + ".full.tmp")
    finished = copy
    try:
        shutil.copyfile(src_pdf_path, copy)
        with pymupdf.open(str(copy), filetype="pdf") as doc:
            _add_text(doc, pages, title, language)
            try:
                # Append only our new objects to the copied original; deflate
                # compresses the added text streams. Existing page images are
                # untouched (not re-encoded).
                doc.save(
                    str(copy),
                    incremental=True,
                    encryption=pymupdf.PDF_ENCRYPT_KEEP,
                    deflate=True,
                )
            except Exception:
                # Some inputs can't be saved incrementally (e.g. a PDF PyMuPDF had
                # to repair on open). A full save streams to the file, so there is
                # still no whole-document blob in memory.
                doc.save(str(full), garbage=3, deflate=True)
                finished = full
        os.replace(finished, out_path)
    finally:
        copy.unlink(missing_ok=True)
        full.unlink(missing_ok=True)


def write_searchable_pdf_from_images(
    images, pages: list[PageResult], out_path: str | Path,
    *, title: str = "", language: str = "",
) -> None:
    """Searchable PDF for *image* inputs: one page per full-resolution source
    image, as large as the paper was, with the invisible OCR text overlaid.
    ``images`` are ``OutputImage`` specs: a passthrough one embeds the user's
    original bytes untouched (a JPEG stays byte-for-byte identical), a decoded one
    embeds full-resolution pixels losslessly -- never the downscaled/enhanced OCR
    render."""
    if len(pages) > len(images):
        raise ValueError("more OCR pages than source images")
    doc = pymupdf.open()
    try:
        for spec in images:
            points = 72 / spec.dpi  # in one pixel
            page = doc.new_page(width=spec.width * points, height=spec.height * points)
            rect = page.rect
            if spec.data is not None:
                # Embed the original encoded bytes as-is (JPEG -> DCTDecode, exact);
                # rotate reproduces the source's EXIF orientation.
                page.insert_image(rect, stream=spec.data, rotate=spec.rotate)
            else:
                buf = io.BytesIO()
                # Lossless: original pixels kept. The PDF compresses them itself.
                spec.image.save(buf, format="PNG", compress_level=1)
                page.insert_image(rect, stream=buf.getvalue())
        _add_text(doc, pages, title, language)
        doc.save(str(out_path), deflate=True)
    finally:
        doc.close()
