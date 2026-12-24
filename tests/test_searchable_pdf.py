import io
import re

import pymupdf
import pytest
from PIL import Image

from cursbreaker import searchable_pdf
from cursbreaker.images import OutputImage, load_output_images
from cursbreaker.models import OcrWord, PageResult, PixelBox, TranscribedLine
from cursbreaker.searchable_pdf import (
    write_searchable_pdf_from_images,
    write_searchable_pdf_over_source,
)


def _img(size=(400, 200), color="white"):
    return Image.new("RGB", size, color)


def _decoded(img):
    """An OutputImage that embeds a decoded PIL image (the lossless fallback), at a
    point for each pixel."""
    return OutputImage(width=img.width, height=img.height, image=img, dpi=72)


def _page(width, height, lines, plain=""):
    return PageResult(
        image_name="p.png", width=width, height=height, lines=lines, plain_text=plain
    )


# --- image inputs: embed the full-resolution original + invisible text ---- #

def test_image_pdf_has_invisible_text_and_image(tmp_path):
    page = _page(400, 200, [
        TranscribedLine(text="hello world", box=PixelBox(x0=10, y0=20, x1=300, y1=60)),
        TranscribedLine(text="second line here", box=PixelBox(x0=10, y0=80, x1=380, y1=120)),
    ], "hello world\nsecond line here")
    out = tmp_path / "out.pdf"
    write_searchable_pdf_from_images([_decoded(_img((400, 200)))], [page], out)
    with pymupdf.open(out) as doc:
        assert doc.page_count == 1
        assert round(doc[0].rect.width) == 400 and round(doc[0].rect.height) == 200
        text = doc[0].get_text()
        for word in ("hello", "world", "second", "line", "here"):
            assert word in text, f"missing {word!r}"
        assert len(doc[0].get_images()) >= 1


def test_image_pdf_embeds_full_res_even_when_ocr_downscaled(tmp_path):
    # OCR ran on a 200x100 downscale; the output must embed the 800x400 original.
    page = _page(200, 100, [
        TranscribedLine(text="big page", box=PixelBox(x0=10, y0=10, x1=180, y1=40)),
    ], "big page")
    out = tmp_path / "full.pdf"
    write_searchable_pdf_from_images([_decoded(_img((800, 400)))], [page], out)
    with pymupdf.open(out) as doc:
        assert round(doc[0].rect.width) == 800 and round(doc[0].rect.height) == 400
        assert "big" in doc[0].get_text()


def test_unicode_round_trips(tmp_path):
    page = _page(700, 240, [
        TranscribedLine(text="Café naïveté résumé", box=PixelBox(x0=10, y0=20, x1=600, y1=60)),
        TranscribedLine(text="Привет мир", box=PixelBox(x0=10, y0=90, x1=500, y1=130)),
        TranscribedLine(text="Καλημέρα κόσμε", box=PixelBox(x0=10, y0=160, x1=600, y1=200)),
    ])
    out = tmp_path / "u.pdf"
    write_searchable_pdf_from_images([_decoded(_img((700, 240)))], [page], out)
    with pymupdf.open(out) as doc:
        text = doc[0].get_text()
    for word in ("Café", "naïveté", "résumé", "Привет", "мир", "Καλημέρα", "κόσμε"):
        assert word in text, f"missing {word!r}"


def test_image_length_mismatch_raises(tmp_path):
    page = _page(400, 200, [])
    try:
        write_searchable_pdf_from_images([_decoded(_img())], [page, page], tmp_path / "x.pdf")
    except ValueError:
        return
    raise AssertionError("expected ValueError for mismatched lengths")


def test_passthrough_embeds_original_bytes_unaltered(tmp_path):
    # A passthrough OutputImage carries the user's original encoded bytes; the
    # PDF must store them byte-for-byte (JPEG -> DCTDecode), so the user's image
    # comes back completely unaltered except for the added searchable layer.
    buf = io.BytesIO()
    _img((500, 300), "white").save(buf, format="JPEG", quality=90)
    jpeg_bytes = buf.getvalue()
    spec = OutputImage(width=500, height=300, data=jpeg_bytes)
    page = _page(500, 300, [
        TranscribedLine(text="overlay text", box=PixelBox(x0=10, y0=10, x1=300, y1=60)),
    ], "overlay text")
    out = tmp_path / "passthrough.pdf"
    write_searchable_pdf_from_images([spec], [page], out)
    with pymupdf.open(out) as doc:
        xref = doc[0].get_images()[0][0]
        info = doc.extract_image(xref)
        assert info["image"] == jpeg_bytes  # exact original JPEG, no re-encode
        assert "overlay" in doc[0].get_text()  # still searchable


@pytest.mark.parametrize("said, taken", [(200, 200), (600, 600), (72, 300), (None, 300), (1, 300)])
def test_a_page_is_as_large_as_the_paper_was(tmp_path, said, taken):
    # A camera says 72 dots per inch, which would make a page of a photo five feet high.
    for name in ("scan.jpg", "scan.png", "scan.tif"):
        with_dpi = {"dpi": (said, said)} if said else {}
        _img((1700, 2200)).save(tmp_path / name, **with_dpi)
        out = tmp_path / "out.pdf"
        write_searchable_pdf_from_images(load_output_images(tmp_path / name), [], out)
        with pymupdf.open(out) as doc:
            assert doc[0].rect.width == pytest.approx(1700 / taken * 72, abs=0.1), name
            assert doc[0].rect.height == pytest.approx(2200 / taken * 72, abs=0.1), name


# --- PDF inputs: overlay text on the original PDF (no re-rasterization) ---- #

def _source_pdf(path, n=2, width=612, height=792, rotation=0):
    doc = pymupdf.open()
    for i in range(n):
        p = doc.new_page(width=width, height=height)
        p.insert_text((72, 100), f"ORIGINAL {i + 1}")
        if rotation:
            p.set_rotation(rotation)
    doc.save(path)
    doc.close()


def test_pdf_overlay_preserves_original_pages(tmp_path):
    src = tmp_path / "src.pdf"
    _source_pdf(src, n=2)
    # OCR results came from a 300-dpi render (612*4.17 x 792*4.17 ~= 2550x3300),
    # but we overlay on the original, so the output keeps the 612x792 page size.
    pages = [
        _page(2550, 3300, [
            TranscribedLine(text=f"ocr page {i + 1}", box=PixelBox(x0=100, y0=100, x1=900, y1=220)),
        ], f"ocr page {i + 1}")
        for i in range(2)
    ]
    out = tmp_path / "over.pdf"
    write_searchable_pdf_over_source(src, pages, out)
    with pymupdf.open(out) as doc:
        assert doc.page_count == 2
        for i in range(2):
            # Original page size kept (not the pixel-sized page a re-raster makes).
            assert round(doc[i].rect.width) == 612 and round(doc[i].rect.height) == 792
            text = doc[i].get_text()
            assert f"ORIGINAL {i + 1}" in text   # original content survives
            assert "ocr" in text and "page" in text  # plus the searchable overlay


def test_pdf_overlay_keeps_rotation_and_stays_searchable(tmp_path):
    src = tmp_path / "rot.pdf"
    _source_pdf(src, n=1, rotation=90)
    # A 90-rotated 612x792 page displays landscape (792x612); the OCR render is
    # that displayed orientation at 300 dpi (~3300x2550).
    page = _page(3300, 2550, [
        TranscribedLine(text="sideways words", box=PixelBox(x0=100, y0=100, x1=1200, y1=260)),
    ], "sideways words")
    out = tmp_path / "rot_out.pdf"
    write_searchable_pdf_over_source(src, [page], out)
    with pymupdf.open(out) as doc:
        assert doc[0].rotation == 90              # original orientation preserved
        text = doc[0].get_text()
        assert "ORIGINAL" in text                 # original content survives
        assert "sideways" in text and "words" in text  # overlay is searchable


def test_pdf_overlay_more_pages_than_source_raises(tmp_path):
    src = tmp_path / "one.pdf"
    _source_pdf(src, n=1)
    pages = [_page(612, 792, []), _page(612, 792, [])]
    out = tmp_path / "x.pdf"
    try:
        write_searchable_pdf_over_source(src, pages, out)
    except ValueError:
        # Validated before any output file is created.
        assert not out.exists()
        return
    raise AssertionError("expected ValueError when OCR pages exceed source pages")


def test_pdf_overlay_appends_to_the_unaltered_original(tmp_path):
    # The text layer is appended incrementally: the output begins with the
    # source's exact bytes (original untouched) with only the searchable layer
    # added on the end. That append-don't-rebuild approach is also what keeps
    # memory flat on huge PDFs -- we never serialize the whole document at once.
    src = tmp_path / "src.pdf"
    _source_pdf(src, n=3)
    original = src.read_bytes()
    pages = [
        _page(612, 792, [
            TranscribedLine(text=f"layer {i + 1}", box=PixelBox(x0=72, y0=120, x1=400, y1=160)),
        ], f"layer {i + 1}")
        for i in range(3)
    ]
    out = tmp_path / "appended.pdf"
    write_searchable_pdf_over_source(src, pages, out)
    result = out.read_bytes()
    assert result.startswith(original)   # original bytes preserved verbatim
    assert len(result) > len(original)   # plus the appended text layer
    with pymupdf.open(out) as doc:
        assert doc.page_count == 3
        assert "ORIGINAL 1" in doc[0].get_text() and "layer" in doc[0].get_text()


def test_pdf_overlay_writes_one_content_stream_per_page(tmp_path):
    # Regression: the invisible text layer is written as a single content stream
    # per page, not one per word. The old per-word insert_text appended a separate
    # content stream for every word (~hundreds on a dense page), which bloated
    # text-heavy PDFs by ~50x. Here each page carries 1,200 words but must stay at one
    # original + one overlay stream, and two marks that all pages share.
    src = tmp_path / "src.pdf"
    _source_pdf(src, n=2)  # each source page starts with a single content stream
    many = " ".join(f"word{i}" for i in range(60))
    pages = [
        _page(612, 792, [
            TranscribedLine(
                text=many,
                box=PixelBox(x0=40, y0=40 + r * 20, x1=560, y1=54 + r * 20),
            )
            for r in range(20)  # 20 lines x 60 words = 1,200 words/page
        ], many)
        for _ in range(2)
    ]
    out = tmp_path / "dense.pdf"
    write_searchable_pdf_over_source(src, pages, out)
    with pymupdf.open(out) as doc:
        (begin, _, end, text), (also_begin, _, also_end, other_text) = (
            page.get_contents() for page in doc
        )
        assert (begin, end) == (also_begin, also_end) and text != other_text
        for page in doc:
            assert "word0" in page.get_text() and "word59" in page.get_text()


def test_pdf_overlay_falls_back_to_full_save(tmp_path, monkeypatch):
    # When a PDF can't be saved incrementally (PyMuPDF refuses, e.g. it repaired
    # the file on open), we fall back to a full save to a temp file and swap it
    # in -- still producing a correct, searchable PDF and cleaning up the temp.
    src = tmp_path / "src.pdf"
    _source_pdf(src, n=1)
    page = _page(612, 792, [
        TranscribedLine(text="fallback works", box=PixelBox(x0=72, y0=120, x1=400, y1=160)),
    ], "fallback works")
    out = tmp_path / "fb.pdf"

    real_save = pymupdf.Document.save

    def reject_incremental(self, *args, **kwargs):
        if kwargs.get("incremental"):
            raise RuntimeError("simulated: incremental save not possible")
        return real_save(self, *args, **kwargs)

    monkeypatch.setattr(pymupdf.Document, "save", reject_incremental)
    write_searchable_pdf_over_source(src, [page], out)

    with pymupdf.open(out) as doc:
        text = doc[0].get_text()
        assert "fallback" in text and "ORIGINAL 1" in text
    assert not out.with_name(out.name + ".tmp").exists()  # temp swapped in & gone


# --- where the words are, and replacing them ------------------------------ #

@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_search_highlights_cover_the_handwritten_word(tmp_path, rotation):
    src, out = tmp_path / "src.pdf", tmp_path / "out.pdf"
    _source_pdf(src, n=1, width=600, height=800, rotation=rotation)
    width, height = (1200, 1600) if rotation in (0, 180) else (1600, 1200)
    # The same word twice, written wide and written small.
    boxes = [PixelBox(x0=300, y0=500, x1=900, y1=560), PixelBox(x0=310, y0=700, x1=400, y1=760)]
    lines = [TranscribedLine(text="Fleming", box=box) for box in boxes]
    write_searchable_pdf_over_source(src, [_page(width, height, lines)], out)
    with pymupdf.open(out) as doc:
        hits = [hit * doc[0].rotation_matrix for hit in doc[0].search_for("Fleming")]
    assert len(hits) == 2
    for box, hit in zip(boxes, sorted(hits, key=lambda r: r.y0)):  # one PDF point is two pixels
        for found, wanted in zip(hit, (box.x0, box.y0, box.x1, box.y1)):
            assert abs(2 * found - wanted) <= 3


def _raw_text(path, page=0):
    with pymupdf.open(path) as doc:
        return " ".join(doc[page].get_text().split())


@pytest.mark.parametrize("rotation", [0, 90])
def test_new_text_replaces_what_an_earlier_run_added(tmp_path, rotation):
    src, out = tmp_path / "src.pdf", tmp_path / "out.pdf"
    _source_pdf(src, n=2, rotation=rotation)
    size = (612, 792) if rotation == 0 else (792, 612)
    box = PixelBox(x0=72, y0=200, x1=300, y1=230)
    first = [_page(*size, [TranscribedLine(text="Barrel \u66f8\u7c21", box=box)])] * 2
    write_searchable_pdf_over_source(src, first, out)
    with pymupdf.open(out) as doc:
        before = [page.get_pixmap().samples for page in doc]
        assert doc[0].search_for("Barrel")

    corrected = [_page(*size, [TranscribedLine(text="Bushel", box=box)]), first[1]]
    for _ in range(2):  # in place, as often as someone makes corrections
        write_searchable_pdf_over_source(out, corrected, out)
    # The page's own text and looks are as they were, and only the new text is left.
    assert _raw_text(out) == "ORIGINAL 1 Bushel"
    assert _raw_text(out, 1).startswith("ORIGINAL 2 Barrel")
    with pymupdf.open(out) as doc:
        assert [page.get_pixmap().samples for page in doc] == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out.pdf", "src.pdf"]


def test_new_text_replaces_the_old_in_a_pdf_made_from_images(tmp_path):
    out = tmp_path / "out.pdf"
    box = PixelBox(x0=10, y0=20, x1=300, y1=60)
    write_searchable_pdf_from_images(
        [_decoded(_img())], [_page(400, 200, [TranscribedLine(text="Barrel", box=box)])], out)
    write_searchable_pdf_over_source(
        out, [_page(400, 200, [TranscribedLine(text="Bushel", box=box)])], out)
    assert _raw_text(out) == "Bushel"
    with pymupdf.open(out) as doc:
        assert len(doc[0].get_images()) == 1


def test_someone_elses_invisible_text_is_not_mistaken_for_ours(tmp_path):
    # A Tesseract PDF, say, has its text and its image in one content stream.
    src, out = tmp_path / "src.pdf", tmp_path / "out.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((72, 72), "Scanned elsewhere", render_mode=3)
        page.draw_rect(pymupdf.Rect(100, 100, 200, 200), fill=(0, 0, 0))
        page.clean_contents()  # into one stream
        doc.save(src)
    line = TranscribedLine(text="ours", box=PixelBox(x0=72, y0=300, x1=200, y1=330))
    write_searchable_pdf_over_source(src, [_page(595, 842, [line])], out)
    assert _raw_text(out) == "Scanned elsewhere ours"
    with pymupdf.open(src) as old, pymupdf.open(out) as new:
        assert old[0].get_pixmap().samples == new[0].get_pixmap().samples


def test_words_in_other_scripts_are_found_where_they_are_written(tmp_path):
    out = tmp_path / "out.pdf"
    boxes = {  # Hebrew and Arabic run from the right; the bundled font has no Chinese
        "\u05e9\u05dc\u05d5\u05dd": PixelBox(x0=400, y0=20, x1=560, y1=60),
        "\u0643\u062a\u0627\u0628": PixelBox(x0=400, y0=80, x1=560, y1=120),
        "\u66f8\u7c21": PixelBox(x0=40, y0=140, x1=200, y1=180),
        "\u041f\u0438\u0441\u044c\u043c\u043e": PixelBox(x0=40, y0=20, x1=200, y1=60),
    }
    lines = [TranscribedLine(text=word, box=box) for word, box in boxes.items()]
    write_searchable_pdf_from_images([_decoded(_img((600, 200)))], [_page(600, 200, lines)], out)
    with pymupdf.open(out) as doc:
        for word, box in boxes.items():
            hits = doc[0].search_for(word)
            assert hits, word
            found = pymupdf.Rect(hits[0])
            for hit in hits:  # a word from right to left is reported in pieces
                found |= hit
            assert box.x0 <= (found.x0 + found.x1) / 2 <= box.x1
            assert box.y0 <= (found.y0 + found.y1) / 2 <= box.y1


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
@pytest.mark.parametrize("turned", [0, 90, 180, 270])
def test_words_are_in_place_on_a_page_that_is_cropped_and_rotated(tmp_path, rotation, turned):
    src, out = tmp_path / "src.pdf", tmp_path / "out.pdf"
    _source_pdf(src, n=1, rotation=rotation)
    with pymupdf.open(src) as doc:
        doc.xref_set_key(doc[0].xref, "MediaBox", "[-20 30 580 830]")
        doc.xref_set_key(doc[0].xref, "CropBox", "[40 90 500 700]")
        doc.saveIncr()
    width, height = (920, 1220) if rotation in (0, 180) else (1220, 920)  # two pixels a point
    boxes = {
        "Wilmington": PixelBox(x0=30, y0=40, x1=330, y1=90),
        "Raleigh": PixelBox(x0=500, y0=700, x1=700, y1=760),
    } if turned in (0, 180) else {
        "Wilmington": PixelBox(x0=30, y0=40, x1=80, y1=340),
        "Raleigh": PixelBox(x0=700, y0=500, x1=760, y1=700),
    }
    lines = [TranscribedLine(text=word, box=box, turned=turned) for word, box in boxes.items()]
    write_searchable_pdf_over_source(src, [_page(width, height, lines)], out)
    with pymupdf.open(out) as doc:
        for word, box in boxes.items():
            (hit,) = doc[0].search_for(word)
            for found, wanted in zip(
                (hit * doc[0].rotation_matrix).normalize(), (box.x0, box.y0, box.x1, box.y1)
            ):
                assert abs(2 * found - wanted) <= 3, (word, hit)


# --- the text as other programs take it out ------------------------------- #

def _handwritten(*words, **more):
    """A line of words, each with its box: ``("only", 263, 324, 423, 442)``."""
    boxes = [OcrWord(text=w, box=PixelBox(x0=a, y0=b, x1=c, y1=d)) for w, a, b, c, d in words]
    whole = PixelBox(
        x0=min(w.box.x0 for w in boxes), y0=min(w.box.y0 for w in boxes),
        x1=max(w.box.x1 for w in boxes), y1=max(w.box.y1 for w in boxes),
    )
    return TranscribedLine(text=" ".join(w.text for w in boxes), box=whole, words=boxes, **more)


# As George Washington's clerk wrote them: closely, and with letters of all heights.
CLOSE = (
    ("only", 263, 324, 423, 442), ("for", 426, 328, 563, 431), ("the", 576, 316, 718, 400),
    ("publick", 713, 330, 1040, 425), ("use,", 1047, 362, 1216, 415),
    ("unless", 1215, 337, 1460, 433), ("by", 1467, 334, 1557, 437),
    ("particu-", 1554, 346, 1891, 418),
)


def _written(tmp_path, line, size=(2035, 3311)):
    """Its words as other programs see them, each with the font's rectangle around it."""
    out = tmp_path / "out.pdf"
    write_searchable_pdf_from_images([_decoded(_img(size))], [_page(*size, [line])], out)
    with pymupdf.open(out) as doc:
        return [(word[4], pymupdf.Rect(word[:4])) for word in doc[0].get_text("words")]


def _spaces(places):
    """Between neighbors, as a share of the text size."""
    places = sorted(places, key=lambda place: place.x0)
    return [(b.x0 - a.x1) / (a.height / 1.164) for a, b in zip(places, places[1:])]


def test_words_that_run_into_each_other_are_kept_apart(tmp_path):
    words = _written(tmp_path, _handwritten(*CLOSE))
    assert [word for word, _ in words] == [word for word, *_ in CLOSE]
    # pdftotext asks for a fifth, and Firefox for half of that.
    assert min(_spaces(place for _, place in words)) > 0.2
    for (_, place), (_, x0, _, x1, _) in zip(words, CLOSE):  # and yet they are in place
        assert abs(place.x0 - x0) <= 1 and x1 - 30 <= place.x1 <= x1 + 1


def test_the_words_of_a_line_are_on_one_line(tmp_path):
    words = _written(tmp_path, _handwritten(*CLOSE))
    assert len({round(place.height, 1) for _, place in words}) == 1
    bottoms = [place.y1 for _, place in words]
    assert max(bottoms) - min(bottoms) < 10  # as it climbs a little; 42 the way it was written
    for (_, place), (_, _, y0, _, y1) in zip(words, CLOSE):
        assert (min(place.y1, y1) - max(place.y0, y0)) / (y1 - y0) > 0.65


def test_a_line_that_climbs_is_followed(tmp_path):
    climbing = [
        (word, 100 + 200 * i, 900 - 40 * i, 280 + 200 * i, 980 - 40 * i)
        for i, word in enumerate("I take my pen in hand to write".split())
    ]
    words = _written(tmp_path, _handwritten(*climbing))
    assert len(words) == len(climbing)
    for (_, place), (_, _, y0, _, y1) in zip(words, climbing):
        assert abs(place.y0 - y0) <= 2 and abs(place.y1 - y1) <= 2


def test_words_from_right_to_left_are_kept_apart_too(tmp_path):
    words = _written(tmp_path, _handwritten(
        ("\u05e9\u05dc\u05d5\u05dd", 700, 100, 900, 160), ("\u05e2\u05dc", 600, 104, 702, 150),
        ("\u05d9\u05e9\u05e8\u05d0\u05dc", 300, 98, 598, 170),
    ), size=(1000, 400))
    assert len(words) == 3 and min(_spaces(place for _, place in words)) > 0.2


def test_the_pdf_content_is_valid(tmp_path):
    # Archives check their files. PDF has no 1e-05, allows no change of the coordinates
    # inside a text object, and wants the glyph numbers of a font explained (PDF/A).
    src, out = tmp_path / "src.pdf", tmp_path / "out.pdf"
    _source_pdf(src, n=1, rotation=90)
    write_searchable_pdf_over_source(
        src, [_page(3300, 2550, [_handwritten(*CLOSE), _handwritten(("\u66f8", 10, 10, 90, 90))])],
        out,
    )
    with pymupdf.open(out) as doc:
        content = doc[0].read_contents()
        ours = content.partition(b"/P <<")[2]
        assert ours.count(b"Tj") >= len(CLOSE)
        assert not re.search(rb"\d[eE][-+]?\d", re.sub(rb"<[0-9a-f]+>", b"", ours))
        for text_object in re.findall(rb"\bBT\b(.*?)\bET\b", ours, re.S):
            assert not re.search(rb"\bcm\b", text_object)
        fonts = [
            xref for xref in range(1, doc.xref_length())
            if doc.xref_get_key(xref, "Subtype")[1] == "/CIDFontType2"
        ]
        assert fonts
        assert all(doc.xref_get_key(xref, "CIDToGIDMap")[1] == "/Identity" for xref in fonts)


def test_without_its_font_the_text_is_still_searchable(tmp_path, monkeypatch):
    monkeypatch.setattr(searchable_pdf, "_FONT", None)
    monkeypatch.setattr(searchable_pdf, "_FONT_PATH", tmp_path / "gone.ttf")
    out = tmp_path / "out.pdf"
    line = TranscribedLine(text="Barrel of Flour", box=PixelBox(x0=10, y0=20, x1=300, y1=60))
    write_searchable_pdf_from_images([_decoded(_img())], [_page(400, 200, [line])], out)
    assert _raw_text(out) == "Barrel of Flour"
