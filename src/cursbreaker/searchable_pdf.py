"""Build a searchable PDF: page image + invisible OCR text overlay.

Each PDF page shows the rendered page image and carries an *invisible*
text layer placed at the bounding-box positions. Users see the original
handwriting, and any PDF viewer can select/search the transcribed text
on top of it.

The text uses PyMuPDF's ``render_mode=3``, which writes the characters
into the PDF content stream without filling or stroking them: invisible
on screen, but harvested by every PDF text extractor and search index.
"""

from __future__ import annotations

import io
import os
import re
import shutil
from pathlib import Path

import pymupdf

from .hocr import runs_right_to_left, word_boxes_for_line
from .models import PageResult

_FONT_NAME = "cb-uni"
_FONT_PATH = Path(__file__).parent / "fonts" / "DejaVuSans.ttf"
_FONT: pymupdf.Font | None = None


def _overlay_font() -> pymupdf.Font:
    """The bundled Unicode font, parsed once and shared across pages and
    documents. Falls back to PyMuPDF's built-in Helvetica if the file is somehow
    missing."""
    global _FONT
    if _FONT is None:
        try:
            _FONT = pymupdf.Font(fontfile=str(_FONT_PATH))
        except Exception:
            _FONT = pymupdf.Font("helv")
    return _FONT


def _iter_overlay_words(page_result: PageResult):
    """Yield ``(word, box, turned)`` for every word on the page, from the same source
    as hOCR and ALTO so all three put a word in the same place. ``turned`` is how far
    the page has to be turned clockwise to read it."""
    for line in page_result.lines:
        for word, box, _ in word_boxes_for_line(line):
            if box.x1 > box.x0 and box.y1 > box.y0:
                yield word, box, line.turned


def _turned_back(turned: int, page: pymupdf.Rect) -> pymupdf.Matrix:
    """From places on a page that has been turned clockwise by this many degrees to
    the same places on the page as it is."""
    return {
        90: pymupdf.Matrix(0, -1, 1, 0, 0, page.height),
        180: pymupdf.Matrix(-1, 0, 0, -1, page.width, page.height),
        270: pymupdf.Matrix(0, 1, -1, 0, page.width, 0),
    }.get(turned, pymupdf.Identity)


def _overlay_text(pdf_page, page_result: PageResult) -> None:
    """Lay the invisible (``render_mode=3``) OCR text onto an open PDF page.

    Box coordinates are in the OCR image's pixel space (the upright render the
    model saw); we scale them to the page's displayed size, then map them through
    the derotation matrix for pages stored with a rotation (placement verified
    for 90/180/270). Words that run up or down the page are worked out with the
    page turned so that they are upright.

    What a PDF viewer highlights is the font's rectangle around the word, not our
    box. So each word is sized to make that rectangle exactly as tall as its box
    and stretched to be exactly as wide: search and selection then cover the
    handwritten word, however widely it was written. A trailing space after each
    word keeps tightly packed boxes from merging ("the cat" -> "thecat") on
    extraction.

    Everything goes into one content stream per page. A stream per word, hundreds
    on a dense page, once bloated a text-heavy document by ~50x."""
    rect = pdf_page.rect  # displayed size, with any rotation already applied
    if not page_result.width or not page_result.height:
        return
    sx = rect.width / page_result.width
    sy = rect.height / page_result.height
    rot = pdf_page.rotation
    derot = pdf_page.derotation_matrix
    font = _overlay_font()
    if _FONT_PATH.is_file():
        name = _FONT_NAME
        pdf_page.insert_font(fontname=name, fontfile=str(_FONT_PATH))
    else:
        name = "helv"

    shape = pdf_page.new_shape()
    other_scripts = []
    for word, box, turned in _iter_overlay_words(page_result):
        back = _turned_back(turned, rect)
        place = pymupdf.Rect(box.x0 * sx, box.y0 * sy, box.x1 * sx, box.y1 * sy) * ~back
        if not all(font.has_glyph(ord(c)) for c in word):
            other_scripts.append((word, place, turned))
            continue
        size = place.height / (font.ascender - font.descender)
        natural = font.text_length(word, size)
        if size <= 0 or natural <= 0:
            continue
        stretch = place.width / natural
        # The baseline, high enough above the box's bottom to leave room for tails.
        point = pymupdf.Point(place.x0, place.y1 + font.descender * size) * back * derot
        angle = (rot + turned) % 360
        along = pymupdf.Matrix(stretch, 1) if angle in (0, 180) else pymupdf.Matrix(1, stretch)
        # PDF text is stored in the order it's seen, left to right.
        seen = word[::-1] if runs_right_to_left(word) else word
        shape.insert_text(
            point, seen + " ", fontsize=size, fontname=name,
            render_mode=3, rotate=angle, morph=(point, along),
        )
    shape.commit()
    if other_scripts:
        _overlay_other_scripts(pdf_page, other_scripts)


def _overlay_other_scripts(pdf_page, items) -> None:
    """Words in scripts the bundled font lacks (Chinese, Japanese, Korean, Hindi
    ...), as ``(word, place, turned)``. PyMuPDF's ``TextWriter`` finds a font that
    has them, but can't stretch words one by one, so these are only sized to fit
    inside their box."""
    font = _overlay_font()
    # TextWriter lays text out on an unrotated page; turn the finished layer.
    rotation, derot, shown = pdf_page.rotation, pdf_page.derotation_matrix, pdf_page.rect
    pdf_page.set_rotation(0)
    try:
        for way in sorted({turned for _, _, turned in items}):
            writer = pymupdf.TextWriter(pdf_page.rect)
            for word, place, _ in (item for item in items if item[2] == way):
                size = max(
                    1.0, min(place.width / max(0.1, font.text_length(word, 1)), place.height)
                )
                baseline = (place.y0 + place.y1) / 2 + 0.35 * size
                writer.append(
                    pymupdf.Point(place.x0, baseline), word + " ", font=font, fontsize=size
                )
            turn = _turned_back(way, shown) * derot
            writer.write_text(
                pdf_page, render_mode=3,
                matrix=writer.ctm * turn * writer.ictm if rotation or way else None,
            )
    finally:
        pdf_page.set_rotation(rotation)


_TEXT_ONLY = {b"q", b"Q", b"BT", b"ET", b"cm", b"Tm", b"Tf", b"Tr", b"TJ", b"w", b"M"}


def _is_text_layer(stream: bytes) -> bool:
    """True for a content stream that does nothing but write invisible text. That
    is how this module, in every version, adds its text to a page."""
    bare = re.sub(rb"<[0-9A-Fa-f]*>|/\S+", b"", stream)  # without the text and the names
    texts = bare.split(b"BT")[1:]
    return (
        bool(texts)
        and set(re.findall(rb"[A-Za-z]+", bare)) <= _TEXT_ONLY
        and set(re.findall(rb"(\S+) Tr\b", bare)) == {b"3"}
        and all(b"3 Tr" in text.partition(b"TJ")[0] for text in texts)
    )


def _drop_text_layer(pdf_page) -> None:
    """Take off the text an earlier run or an earlier round of corrections laid
    over the page, so that the new text replaces it."""
    doc = pdf_page.parent
    streams = pdf_page.get_contents()
    keep = [x for x in streams if not _is_text_layer(doc.xref_stream(x))]
    if len(keep) < len(streams):
        refs = " ".join(f"{x} 0 R" for x in keep)
        doc.xref_set_key(pdf_page.xref, "Contents", f"[{refs}]")


def write_searchable_pdf_over_source(
    src_pdf_path: str | Path, pages: list[PageResult], out_path: str | Path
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
            for i, page_result in enumerate(pages):
                _drop_text_layer(doc[i])
                _overlay_text(doc[i], page_result)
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
    images, pages: list[PageResult], out_path: str | Path
) -> None:
    """Searchable PDF for *image* inputs: one page per full-resolution source
    image, with the invisible OCR text overlaid. ``images`` are ``OutputImage``
    specs: a passthrough one embeds the user's original bytes untouched (a JPEG
    stays byte-for-byte identical), a decoded one embeds full-resolution pixels
    losslessly -- never the downscaled/enhanced OCR render."""
    if len(images) != len(pages):
        raise ValueError("images and pages must have the same length")
    doc = pymupdf.open()
    try:
        for spec, page_result in zip(images, pages):
            w, h = spec.width, spec.height
            page = doc.new_page(width=w, height=h)
            rect = pymupdf.Rect(0, 0, w, h)
            if spec.data is not None:
                # Embed the original encoded bytes as-is (JPEG -> DCTDecode, exact);
                # rotate reproduces the source's EXIF orientation.
                page.insert_image(rect, stream=spec.data, rotate=spec.rotate)
            else:
                buf = io.BytesIO()
                # Lossless: original pixels kept. The PDF compresses them itself.
                spec.image.save(buf, format="PNG", compress_level=1)
                page.insert_image(rect, stream=buf.getvalue())
            _overlay_text(page, page_result)
        doc.save(str(out_path), deflate=True)
    finally:
        doc.close()
