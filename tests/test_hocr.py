import pytest
from lxml import etree

from cursbreaker.hocr import (
    XHTML_NS,
    build_hocr,
    normalized_to_pixel,
    read_hocr,
    sanitize_word_boxes,
    split_line_into_words,
    word_boxes_for_line,
    word_boxes_sane,
)
from cursbreaker.models import OcrWord, PageResult, PixelBox, TranscribedLine

NS = {"x": XHTML_NS}


def test_normalized_to_pixel_full_box():
    box = normalized_to_pixel([0, 0, 1000, 1000], 800, 600)
    assert (box.x0, box.y0, box.x1, box.y1) == (0, 0, 800, 600)


def test_normalized_to_pixel_midpoint_and_order():
    box = normalized_to_pixel([100, 200, 300, 400], 1000, 1000)
    # [ymin, xmin, ymax, xmax] -> x0=200, y0=100, x1=400, y1=300
    assert (box.x0, box.y0, box.x1, box.y1) == (200, 100, 400, 300)


def test_normalized_to_pixel_swaps_inverted():
    box = normalized_to_pixel([300, 400, 100, 200], 1000, 1000)
    assert box.x0 <= box.x1 and box.y0 <= box.y1


def test_word_split_is_monotonic_and_bounded():
    box = PixelBox(x0=100, y0=50, x1=900, y1=90)
    words = split_line_into_words("alpha bb ccccc", box)
    assert [w for w, _ in words] == ["alpha", "bb", "ccccc"]
    prev = box.x0
    for _, wb in words:
        assert wb.x0 >= box.x0 and wb.x1 <= box.x1
        assert wb.x1 > wb.x0
        assert wb.x0 >= prev - 1  # left-to-right
        prev = wb.x1
        assert (wb.y0, wb.y1) == (box.y0, box.y1)


def test_single_word_spans_line():
    box = PixelBox(x0=10, y0=0, x1=110, y1=20)
    (word, wb), = split_line_into_words("solo", box)
    assert word == "solo"
    assert (wb.x0, wb.x1) == (10, 110)


def _page(lines):
    return PageResult(
        image_name="sample.png", width=800, height=600, lines=lines, plain_text="x"
    )


def test_build_hocr_structure_and_bbox():
    lines = [
        TranscribedLine(text="hello world", box=PixelBox(x0=10, y0=10, x1=300, y1=40)),
        TranscribedLine(text="second line", box=PixelBox(x0=10, y0=50, x1=320, y1=80)),
    ]
    out = build_hocr([_page(lines)])
    root = etree.fromstring(out)

    assert root.xpath("//x:meta[@name='ocr-system']/@content", namespaces=NS)
    caps = root.xpath("//x:meta[@name='ocr-capabilities']/@content", namespaces=NS)[0]
    assert "ocrx_word" in caps and "ocr_line" in caps

    page = root.xpath("//x:div[@class='ocr_page']", namespaces=NS)[0]
    assert 'image "sample.png"' in page.get("title")
    assert "bbox 0 0 800 600" in page.get("title")

    line_spans = root.xpath("//x:span[@class='ocr_line']", namespaces=NS)
    assert len(line_spans) == 2
    assert "bbox 10 10 300 40" in line_spans[0].get("title")

    words = line_spans[0].xpath("./x:span[@class='ocrx_word']", namespaces=NS)
    assert [w.text for w in words] == ["hello", "world"]
    assert "x_wconf" in words[0].get("title")


def test_build_hocr_escapes_special_characters():
    lines = [TranscribedLine(text="a < b & c", box=PixelBox(x0=0, y0=0, x1=100, y1=20))]
    out = build_hocr([_page(lines)])
    # Must remain well-formed and round-trip the literal characters.
    root = etree.fromstring(out)
    words = root.xpath("//x:span[@class='ocrx_word']/text()", namespaces=NS)
    assert words == ["a", "<", "b", "&", "c"]


def test_build_hocr_multiple_pages():
    out = build_hocr([_page([]), _page([])])
    root = etree.fromstring(out)
    assert len(root.xpath("//x:div[@class='ocr_page']", namespaces=NS)) == 2


def test_build_hocr_uses_real_word_boxes_when_present():
    # A Tesseract-style line where `words` carries per-word data: the builder
    # must use those exact boxes and confidences, NOT the proportional split.
    words = [
        OcrWord(text="hello",  box=PixelBox(x0=10,  y0=10, x1=100, y1=40), confidence=92),
        OcrWord(text="world!", box=PixelBox(x0=200, y0=10, x1=350, y1=40), confidence=70),
    ]
    line = TranscribedLine(
        text="hello world!",
        box=PixelBox(x0=10, y0=10, x1=350, y1=40),
        confidence=95,
        words=words,
    )
    out = build_hocr([_page([line])])
    root = etree.fromstring(out)
    word_spans = root.xpath("//x:span[@class='ocrx_word']", namespaces=NS)
    titles = [w.get("title") for w in word_spans]
    texts = [w.text for w in word_spans]
    assert texts == ["hello", "world!"]
    # Real boxes show through verbatim.
    assert "bbox 10 10 100 40" in titles[0]
    assert "bbox 200 10 350 40" in titles[1]
    # And per-word confidence comes from the OcrWord, not the line-level fallback.
    assert "x_wconf 92" in titles[0]
    assert "x_wconf 70" in titles[1]


def test_build_hocr_falls_back_to_synthesized_words_when_no_word_data():
    # A Gemini-style line with no per-word data: builder must still emit words
    # via proportional split (existing behavior preserved).
    line = TranscribedLine(
        text="alpha beta",
        box=PixelBox(x0=0, y0=0, x1=200, y1=20),
        confidence=80,
    )
    out = build_hocr([_page([line])])
    root = etree.fromstring(out)
    texts = [w.text for w in root.xpath("//x:span[@class='ocrx_word']", namespaces=NS)]
    assert texts == ["alpha", "beta"]
    titles = [w.get("title") for w in root.xpath("//x:span[@class='ocrx_word']", namespaces=NS)]
    # Both words inherit the line-level confidence in the fallback path.
    assert all("x_wconf 80" in t for t in titles)


def test_build_hocr_emits_language_and_baseline_and_per_line_confidence():
    lines = [
        TranscribedLine(
            text="detected line",
            box=PixelBox(x0=10, y0=10, x1=300, y1=110),  # height 100
            confidence=95,
        ),
        TranscribedLine(
            text="guessed line",
            box=PixelBox(x0=10, y0=130, x1=300, y1=230),
            confidence=60,
        ),
    ]
    out = build_hocr([_page(lines)], language="fr")
    root = etree.fromstring(out)

    # html-level language picks up the setting
    xml_lang = root.get("{http://www.w3.org/XML/1998/namespace}lang")
    assert xml_lang == "fr"

    # ocr_par carries the language too
    par_title = root.xpath("//x:p[@class='ocr_par']/@title", namespaces=NS)[0]
    assert "lang fr" in par_title

    # Each line title contains a real baseline offset (not 0 0) and the lang.
    line_titles = root.xpath("//x:span[@class='ocr_line']/@title", namespaces=NS)
    assert all("lang fr" in t for t in line_titles)
    # 100 / 5 = 20 so the first line gets "baseline 0 -20".
    assert "baseline 0 -20" in line_titles[0]
    assert "baseline 0 0" not in line_titles[0]

    # Word confidences come from each line, not a shared default.
    line_spans = root.xpath("//x:span[@class='ocr_line']", namespaces=NS)
    confs_line1 = [
        w.get("title") for w in line_spans[0].xpath(
            "./x:span[@class='ocrx_word']", namespaces=NS
        )
    ]
    confs_line2 = [
        w.get("title") for w in line_spans[1].xpath(
            "./x:span[@class='ocrx_word']", namespaces=NS
        )
    ]
    assert all("x_wconf 95" in t for t in confs_line1)
    assert all("x_wconf 60" in t for t in confs_line2)


# --- A0: word-box sanitization + sane-or-synthesize fallback -------------- #
def test_sanitize_grows_degenerate_into_gap():
    line = PixelBox(x0=0, y0=0, x1=200, y1=20)
    boxes = [
        PixelBox(x0=0, y0=0, x1=50, y1=20),
        PixelBox(x0=90, y0=0, x1=91, y1=20),    # 1px sliver, with a gap on each side
        PixelBox(x0=150, y0=0, x1=200, y1=20),
    ]
    out = sanitize_word_boxes(boxes, line)
    assert all(b.width() >= 2 for b in out)
    assert out[0].x1 <= out[1].x0 and out[1].x1 <= out[2].x0  # still ordered, no overlap


def test_sanitize_clips_overlap():
    line = PixelBox(x0=0, y0=0, x1=200, y1=20)
    boxes = [PixelBox(x0=0, y0=0, x1=120, y1=20), PixelBox(x0=80, y0=0, x1=200, y1=20)]
    out = sanitize_word_boxes(boxes, line)
    assert out[0].x1 <= out[1].x0  # the 80..120 overlap is clipped away


def test_sanitize_leaves_clean_boxes_unchanged():
    line = PixelBox(x0=10, y0=10, x1=350, y1=40)
    boxes = [PixelBox(x0=10, y0=10, x1=100, y1=40), PixelBox(x0=200, y0=10, x1=350, y1=40)]
    assert sanitize_word_boxes(boxes, line) == boxes


def test_word_boxes_sane_flags_degenerate_and_nested():
    line = PixelBox(x0=0, y0=0, x1=200, y1=20)
    good = [PixelBox(x0=0, y0=0, x1=80, y1=20), PixelBox(x0=100, y0=0, x1=200, y1=20)]
    degenerate = [PixelBox(x0=0, y0=0, x1=1, y1=20), PixelBox(x0=100, y0=0, x1=200, y1=20)]
    nested = [PixelBox(x0=0, y0=0, x1=200, y1=20), PixelBox(x0=50, y0=0, x1=120, y1=20)]
    assert word_boxes_sane(good, line)
    assert not word_boxes_sane(degenerate, line)
    assert not word_boxes_sane(nested, line)


def test_word_boxes_for_line_uses_clean_real_boxes_verbatim():
    words = [
        OcrWord(text="hi", box=PixelBox(x0=10, y0=10, x1=60, y1=40), confidence=90),
        OcrWord(text="there", box=PixelBox(x0=80, y0=10, x1=200, y1=40), confidence=88),
    ]
    line = TranscribedLine(text="hi there", box=PixelBox(x0=10, y0=10, x1=200, y1=40), words=words)
    got = word_boxes_for_line(line)
    assert [t for t, _, _ in got] == ["hi", "there"]
    assert [b for _, b, _ in got] == [w.box for w in words]  # used as-is


def test_word_boxes_for_line_rejects_garbage_and_synthesizes():
    # Nested + degenerate "real" boxes (the funeral-ALTO failure mode) are dropped
    # in favour of the clean proportional split; the TEXT is always preserved.
    words = [
        OcrWord(text="cause", box=PixelBox(x0=0, y0=0, x1=200, y1=20), confidence=90),
        OcrWord(text="of", box=PixelBox(x0=40, y0=0, x1=80, y1=20), confidence=90),
        OcrWord(text="death", box=PixelBox(x0=199, y0=0, x1=200, y1=20), confidence=90),
    ]
    line = TranscribedLine(text="cause of death", box=PixelBox(x0=0, y0=0, x1=200, y1=20), words=words)
    got = word_boxes_for_line(line)
    assert [t for t, _, _ in got] == ["cause", "of", "death"]
    boxes = [b for _, b, _ in got]
    assert word_boxes_sane(boxes, line.box)            # the fallback is clean
    assert boxes != [w.box for w in words]             # not the garbage input


def test_build_hocr_falls_back_when_word_boxes_are_garbage():
    words = [
        OcrWord(text="a", box=PixelBox(x0=0, y0=0, x1=300, y1=20), confidence=90),
        OcrWord(text="b", box=PixelBox(x0=1, y0=0, x1=2, y1=20), confidence=90),  # 1px
    ]
    line = TranscribedLine(text="a b", box=PixelBox(x0=0, y0=0, x1=300, y1=20), words=words)
    root = etree.fromstring(build_hocr([_page([line])]))
    titles = [w.get("title") for w in root.xpath("//x:span[@class='ocrx_word']", namespaces=NS)]
    assert len(titles) == 2 and "bbox 1 0 2 20" not in titles[1]  # the 1px box was not emitted


# --- paragraphs, and what a person has checked --------------------------- #
def _line(number, text="two words", **extra):
    return TranscribedLine(
        text=text, box=PixelBox(x0=10, y0=100 * number, x1=300, y1=100 * number + 40), **extra
    )


def test_build_hocr_keeps_the_paragraphs():
    lines = [_line(1), _line(2), _line(3, new_paragraph=True), _line(4)]
    root = etree.fromstring(build_hocr([_page(lines)]))
    paragraphs = root.xpath("//x:p[@class='ocr_par']", namespaces=NS)
    assert [len(p) for p in paragraphs] == [2, 2]
    assert paragraphs[0].get("title").startswith("bbox 10 100 300 240")
    assert paragraphs[1].get("title").startswith("bbox 10 300 300 440")


def test_build_hocr_has_a_block_for_every_column():
    lines = [_line(1), _line(2, new_paragraph=True), _line(3), _line(4, new_block=True, new_paragraph=True)]
    root = etree.fromstring(build_hocr([_page(lines), _page(lines[:1])]))
    blocks = root.xpath("//x:div[@class='ocr_carea']", namespaces=NS)
    assert [b.get("id") for b in blocks] == ["block_1_1", "block_1_2", "block_2_1"]
    assert [b.get("title") for b in blocks[:2]] == ["bbox 10 100 300 340", "bbox 10 400 300 440"]
    assert [[len(p) for p in b] for b in blocks] == [[1, 2], [1], [1]]
    # Lines are numbered through the page, whatever block they are in.
    ids = root.xpath("//x:span[@class='ocr_line']/@id", namespaces=NS)
    assert ids == ["line_1_1", "line_1_2", "line_1_3", "line_1_4", "line_2_1"]


def test_only_checked_lines_are_certain():
    sure = [OcrWord(text="sure", box=PixelBox(x0=10, y0=200, x1=90, y1=240), confidence=100)]
    lines = [_line(1, checked=True, confidence=60), _line(2, "sure", words=sure)]
    assert [c for _, _, c in word_boxes_for_line(lines[0])] == [100, 100]
    assert [c for _, _, c in word_boxes_for_line(lines[1])] == [99]


# --- reading hOCR back --------------------------------------------------- #
def test_hocr_can_be_read_back():
    lines = [
        _line(1, "Tom & Co. <Ltd.>", checked=True),
        _line(2, "its place is a guess", confidence=60, position_estimated=True),
        _line(3, "a new paragraph", new_paragraph=True),
        _line(4, "page 7", is_extra=True),
        _line(5, "page 8", is_extra=True, checked=True),
        _line(1, "another column", new_block=True, new_paragraph=True),
    ]
    pages = [_page(lines), _page([]), _page(lines[:1])]
    system = "CursBreaker (handwriting/two_pass)"
    back = read_hocr(build_hocr(pages, ocr_system=system))
    assert back.ocr_system == system
    assert [(p.width, p.height, len(p.lines)) for p in back.pages] == [(800, 600, 6), (800, 600, 0), (800, 600, 1)]
    for old, new in zip(lines, back.pages[0].lines):
        for field in ("text", "box", "checked", "position_estimated", "new_paragraph", "new_block"):
            assert getattr(new, field) == getattr(old, field), field
        assert word_boxes_for_line(new) == word_boxes_for_line(old)
    # Lines the text file leaves out are still left out; a checked one is in.
    assert back.pages[0].plain_text == (
        "Tom & Co. <Ltd.>\nits place is a guess\n\na new paragraph\npage 8\n\nanother column"
    )


TESSERACT = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.0 Transitional//EN"
    "http://www.w3.org/TR/xhtml1/DTD/xhtml1-transitional.dtd">
<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="en" lang="en">
 <head><title></title><meta name='ocr-system' content='tesseract 5.3.0' /></head>
 <body>
  <div class='ocr_page' id='page_1' title='image "a b.png"; bbox 0 0 600 800; ppageno 0; scan_res 300 300'>
   <div class='ocr_carea' id='block_1_1' title="bbox 10 10 500 60">
    <p class='ocr_par' id='par_1_1' lang='eng' title="bbox 10 10 500 60">
     <span class='ocr_header' title="bbox 10 10 500 60; baseline 0.004 -12; x_size 40">
      <span class='ocrx_word' title='bbox 10 10 200 60; x_wconf 96'>O&#39;Neill&nbsp;&amp;</span>
      <span class='ocrx_word' title='bbox 220 10 300 60; x_wconf 41'><strong>Co.</strong></span>
     </span>
    </p>
    <p class='ocr_par' id='par_1_2' lang='eng' title="bbox 10 90 200 120">
     <span class='ocr_line' title="bbox 10 90 200 120"><span class='ocrx_word' title='bbox 10 90 200 120; x_wconf 100'>Caf\u00e9</span></span>
    </p>
   </div>
  </div>
 </body>
</html>"""


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "iso-8859-1"])
def test_read_hocr_from_another_program(encoding):
    declared = "utf-8" if encoding == "utf-8-sig" else encoding
    data = TESSERACT.replace("UTF-8", declared).encode(encoding)
    text = read_hocr(data)
    assert text.ocr_system == "tesseract 5.3.0; corrected in CursBreaker"
    header, line = text.pages[0].lines
    assert (header.text, line.text) == ("O'Neill & Co.", "Caf\u00e9")
    assert (header.box.y0, header.box.y1) == (10, 60)
    # A "word" holding two is divided, so that words and boxes stay in step.
    assert [w.text for w in header.words] == ["O'Neill", "&", "Co."]
    assert header.doubt == "unsure"
    assert line.new_paragraph
    # Its confidence of 100 is the program's, not a person's.
    assert not line.checked


def test_read_hocr_written_as_plain_html():
    text = read_hocr(
        b"<html><meta name=ocr-system content=ocropy><body><div class=ocr_page title='bbox 0 0 100 200'>"
        b"<span class=ocr_line title='bbox 1 2 50 20'>Just a line<br></span>"
        b"<span class=ocr_line>And one without a place</div>"
    )
    first, second = text.pages[0].lines
    assert (first.text, first.words, first.doubt) == ("Just a line", None, "")
    assert (second.text, second.doubt) == ("And one without a place", "position")


@pytest.mark.parametrize("data, reason", [
    (b"", "isn't an hOCR file"),
    (b"%PDF-1.7 something else", "no pages"),
    (b"<html><body><p>A web page</p></body></html>", "no pages"),
    (b"<html><body><div class='ocr_page'>A page</div></body></html>", "how large"),
])
def test_read_hocr_says_what_is_wrong(data, reason):
    with pytest.raises(ValueError, match=reason):
        read_hocr(data)


def test_read_hocr_never_opens_other_files(tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("SECRET")
    text = read_hocr(
        f'<!DOCTYPE x [<!ENTITY e SYSTEM "{secret.as_uri()}">]><html><body>'
        '<div class="ocr_page" title="bbox 0 0 99 99">'
        '<span class="ocr_line" title="bbox 0 0 50 50">a &e; b</span></div></body></html>'.encode()
    )
    assert "SECRET" not in text.model_dump_json()
