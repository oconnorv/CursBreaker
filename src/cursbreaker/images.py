"""Load and normalize input images.

Supports TIFF, JPEG, PNG and GIF (raster, including multi-frame) plus PDF
(rasterized per page with PyMuPDF). Every page is returned as an RGB PIL image at
its full size, on which the words are placed. What is sent to the AI service is a
smaller copy of it (``LoadedPage.for_upload``).
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Collection, Iterator

import pymupdf
from PIL import Image, ImageEnhance, ImageFilter, ImageOps, UnidentifiedImageError

RASTER_EXT = {".tif", ".tiff", ".jpg", ".jpeg", ".png", ".gif"}
PDF_EXT = {".pdf"}
SUPPORTED_EXT = RASTER_EXT | PDF_EXT


# No service takes an image with a longer side than this, or many more bytes.
_MOST_PIXELS = 7900
_MOST_BYTES = 6_000_000


@dataclass
class LoadedPage:
    """A single page ready for transcription. ``image`` has the size of the user's
    page, upright: every position in the outputs refers to it."""

    image: Image.Image
    source_path: Path
    page_index: int  # 0 for single images; page number within a PDF/multiframe
    output_stem: str  # base name for the .txt/.hocr/.png outputs

    def for_upload(self, longest_side: int = 0) -> bytes:
        """The page as a JPEG to send, at most ``longest_side`` pixels long (0: its own
        size, as far as the services take it). A letter in color comes to about 1 MB,
        where a PNG of the scan would be more than 20: that decides whether a slow
        connection can do it. Positions come back as fractions of the page, so its
        size doesn't matter for them."""
        longest = min(longest_side or _MOST_PIXELS, _MOST_PIXELS)
        while True:
            image = self.image
            if max(image.size) > longest:
                image = image.copy()
                image.thumbnail((longest, longest), Image.LANCZOS)
            buf = io.BytesIO()
            image.save(buf, format="JPEG", quality=90)
            if buf.tell() <= _MOST_BYTES:
                return buf.getvalue()
            longest = round(max(image.size) * 0.8)


def is_supported(path: str | Path) -> bool:
    return Path(path).suffix.lower() in SUPPORTED_EXT


def _is_thumbnail_frame(im: Image.Image) -> bool:
    """Return True for a TIFF frame flagged as a reduced-resolution thumbnail
    or transparency mask via the ``NewSubfileType`` tag (254).

    Many scanners embed a thumbnail as a second internal frame, which Pillow's
    ``n_frames`` would otherwise count as a page.
    """
    try:
        nst = im.tag_v2.get(254, 0)
    except (AttributeError, KeyError, TypeError):
        return False
    # Bit 0 (= 1): reduced-resolution version of another image (thumbnail).
    # Bit 2 (= 4): transparency mask for another image in this file.
    return bool(nst & 0b101)


def count_content_pages(path: str | Path) -> int:
    """Return the number of *content* pages, skipping embedded thumbnails."""
    path = Path(path)
    ext = path.suffix.lower()
    try:
        if ext in PDF_EXT:
            with pymupdf.open(path) as doc:
                return doc.page_count
        with Image.open(path) as im:
            n = getattr(im, "n_frames", 1)
            if n <= 1:
                return n
            keep = 0
            for i in range(n):
                im.seek(i)
                if not _is_thumbnail_frame(im):
                    keep += 1
            # If every frame is somehow flagged, fall back to the raw count
            # rather than reporting zero pages.
            return keep or n
    except Exception:
        pass
    try:  # what Pillow can't read, PyMuPDF will (see ``_raster_frames``)
        with pymupdf.open(path) as doc:
            return doc.page_count or 1
    except Exception:
        return 1


def page_size(path: str | Path, *, dpi: int = 300) -> tuple[int, int]:
    """The size in pixels of a file's first page, without loading the page."""
    path = Path(path)
    if path.suffix.lower() in PDF_EXT:
        with pymupdf.open(path) as doc:
            rect = doc[0].rect
            return round(rect.width * dpi / 72), round(rect.height * dpi / 72)
    with Image.open(path) as im:
        turned = im.getexif().get(274, 1) in (5, 6, 7, 8)
        return (im.height, im.width) if turned else im.size


def pdf_has_text_layer(
    path: str | Path,
    *,
    max_pages_scanned: int = 50,
    min_chars: int = 100,
    min_ratio: float = 0.5,
) -> bool:
    """True if a PDF already carries a real, extractable text layer -- i.e. most
    of its (sampled) pages hold a substantial amount of selectable text, the
    hallmark of a document that was born digital or already OCR'd. Image inputs
    and non-PDFs never have one.

    Only page *text* is read (no rasterization), and at most ``max_pages_scanned``
    pages are inspected, so this stays fast even on a huge PDF. Biased against
    false positives -- a running header/footer alone won't clear ``min_chars`` --
    so we never offer to skip our overlay for a document that isn't really
    searchable."""
    path = Path(path)
    if path.suffix.lower() not in PDF_EXT:
        return False
    try:
        with pymupdf.open(path) as doc:
            scanned = min(doc.page_count, max_pages_scanned)
            if scanned <= 0:
                return False
            with_text = sum(
                1 for i in range(scanned)
                if len(doc[i].get_text().strip()) >= min_chars
            )
            return with_text / scanned >= min_ratio
    except Exception:
        return False


def _preprocess(img: Image.Image, *, enabled: bool) -> Image.Image:
    """Conservative preprocessing. Aggressive filters can hurt handwriting, so
    we only normalize color and apply gentle enhancement."""
    if img.mode != "RGB":
        img = img.convert("RGB")
    if enabled:
        img = ImageEnhance.Brightness(img).enhance(1.05)
        img = ImageEnhance.Contrast(img).enhance(1.05)
        img = img.filter(ImageFilter.MedianFilter(size=3))  # mild denoise
    return img


def _raster_frames(path: Path) -> list[Image.Image]:
    """Return every content frame of a raster file (1 for normal images, N for
    multi-frame TIFF/animated GIF). Embedded thumbnails / reduced-resolution
    preview frames (TIFF ``NewSubfileType`` flag) are skipped.

    Tries Pillow first. Falls back to PyMuPDF (already a dependency) for
    files Pillow can't decode -- most commonly TIFFs whose compression
    isn't supported by Pillow's bundled libtiff (old fax/JBIG/JPEG-in-
    TIFF variants and similar).
    """
    try:
        frames: list[Image.Image] = []
        with Image.open(path) as im:
            n = getattr(im, "n_frames", 1)
            for i in range(n):
                im.seek(i)
                if n > 1 and _is_thumbnail_frame(im):
                    continue
                frames.append(im.copy())
        if not frames:
            # Every frame was flagged; keep the first so we never return
            # nothing for an otherwise readable file.
            with Image.open(path) as im:
                im.seek(0)
                frames = [im.copy()]
        return frames
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
        return [frame for _, frame in _iter_fitz_frames(path)]


def _iter_fitz_frames(
    path: Path,
    *,
    zoom: float = 0.0,
    widths: list[int] | None = None,
    wanted: Collection[int] | None = None,
) -> Iterator[tuple[int, Image.Image]]:
    """Rasterize a PDF (or Pillow-undecodable file) one page at a time with
    PyMuPDF, yielding lazily so a caller can stop early -- only the current page
    is held in memory, and cancellation isn't blocked behind a whole-document
    render. ``widths`` gives each page's width in pixels, instead of ``zoom``. With
    neither, an image keeps the pixels it has."""
    with pymupdf.open(path) as doc:
        for i in range(doc.page_count):
            if wanted is not None and i not in wanted:
                continue
            page = doc[i]
            scale = zoom
            if widths:
                scale = widths[i] / page.rect.width
            elif not zoom:
                scale = page.get_image_info()[0]["width"] / page.rect.width
            pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
            yield i, Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def page_stem(stem: str, index: int) -> str:
    """What page ``index`` (from 0) of a file of several pages is called."""
    return f"{stem}_page_{index + 1:04d}"


def page_stems(stem: str, count: int) -> list[str]:
    """What every page of a file is called: like the file, if it has only one."""
    return [stem] if count <= 1 else [page_stem(stem, i) for i in range(count)]


def iter_pages(
    path: str | Path,
    *,
    preprocess: bool = True,
    pdf_dpi: int = 300,
    stem: str | None = None,
    pdf_widths: list[int] | None = None,
    wanted: Collection[int] | None = None,
) -> Iterator[LoadedPage]:
    """Yield one ``LoadedPage`` at a time. PDFs are rasterized lazily (one page
    per ``next()``), so a large document doesn't block the caller in a single
    long render and only one page sits in memory at once. Raster files (usually
    1 frame; multi-frame TIFF/GIF are small) load eagerly to keep their
    decode-fallback robust. ``wanted`` leaves out all pages but these (from 0).
    ``stem`` names the outputs (default: the file's own name). ``pdf_widths``
    renders each PDF page that many pixels wide instead of at ``pdf_dpi``."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXT:
        raise ValueError(f"Unsupported file type: {ext}")
    # Whether to suffix output stems with a page number -- from a cheap metadata
    # read, so it doesn't depend on having rendered everything first.
    stems = page_stems(stem or path.stem, count_content_pages(path))

    if ext in PDF_EXT:
        frames = _iter_fitz_frames(path, zoom=pdf_dpi / 72.0, widths=pdf_widths, wanted=wanted)
    else:
        frames = enumerate(_raster_frames(path))

    for i, frame in frames:
        if wanted is not None and i not in wanted:
            continue
        frame = ImageOps.exif_transpose(frame)  # honor camera/scanner rotation
        yield LoadedPage(
            image=_preprocess(frame, enabled=preprocess),
            source_path=path,
            page_index=i,
            output_stem=stems[i],
        )


# EXIF orientation tag -> the ``rotate`` PyMuPDF's insert_image needs to display
# the *stored* image upright. Verified empirically: 6 and 8 are the opposite of
# the naive "rotate clockwise" reading. Flips (2/4/5/7) aren't pure rotations and
# fall through to a decoded, EXIF-corrected embed instead.
_EXIF_INSERT_ROTATE = {1: 0, 3: 180, 6: 270, 8: 90}


@dataclass
class OutputImage:
    """One image to embed in the output PDF, in upright (displayed) orientation
    that matches the OCR coordinate space.

    Either ``data`` -- the *original encoded bytes*, embedded as-is so a JPEG
    stays byte-for-byte the user's file (PDF stores it as DCTDecode; PNG stays
    lossless) -- displayed with ``rotate``; or ``image`` -- a decoded PIL image
    embedded losslessly (the fallback for multi-frame files, EXIF flips, or
    formats PDF can't carry natively, where pixels are still preserved exactly)."""

    width: int
    height: int
    data: bytes | None = None
    rotate: int = 0
    image: Image.Image | None = None
    dpi: float = 300


def _scanned_at(image: Image.Image) -> float:
    """Its dots per inch, or the usual 300 if it doesn't say, or says something that
    can't be. Cameras write 72, because they have to write something."""
    try:
        dpi = float(image.info["dpi"][0])
    except (KeyError, IndexError, TypeError, ValueError, ZeroDivisionError):
        dpi = 0
    return dpi if 100 <= dpi <= 1200 else 300


def load_output_images(path: str | Path) -> list[OutputImage]:
    """Per content-frame images for the output searchable PDF, preserving the
    user's original as closely as the PDF format allows.

    A single-frame JPEG or PNG is passed through byte-for-byte (only its EXIF
    rotation is reproduced via the page rotation), so the embedded image is the
    user's untouched original. Anything else -- multi-frame TIFF/GIF, an EXIF
    flip, a thumbnail-bearing file, or a Pillow-undecodable file -- is decoded,
    oriented upright and embedded losslessly (pixels identical, never downscaled
    or enhanced). Frame N matches OCR page N."""
    path = Path(path)
    if path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
        try:
            data = path.read_bytes()
            with Image.open(io.BytesIO(data)) as im:
                orientation = im.getexif().get(274, 1) or 1
                if getattr(im, "n_frames", 1) == 1 and orientation in _EXIF_INSERT_ROTATE:
                    rotate = _EXIF_INSERT_ROTATE[orientation]
                    w, h = im.size
                    if rotate in (90, 270):  # upright dimensions after rotation
                        w, h = h, w
                    return [OutputImage(
                        width=w, height=h, data=data, rotate=rotate, dpi=_scanned_at(im)
                    )]
        except Exception:
            pass  # fall through to the decode path
    out = []
    for frame in _raster_frames(path):
        img = ImageOps.exif_transpose(frame).convert("RGB")
        out.append(OutputImage(
            width=img.width, height=img.height, image=img, dpi=_scanned_at(frame)
        ))
    return out
