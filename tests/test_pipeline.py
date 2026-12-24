import errno
from pathlib import Path

import pymupdf
import pytest
from PIL import Image, ImageDraw, ImageFont
from lxml import etree, html

from cursbreaker import tesseract_client
from cursbreaker.config import Settings
from cursbreaker.gemini_client import MockProvider
from cursbreaker.hocr import XHTML_NS, read_hocr
from cursbreaker.images import iter_pages
from cursbreaker.models import LineBox, TokenUsage
from cursbreaker.pipeline import (
    JobCancelled,
    Patient,
    estimate_usage,
    load_page,
    process_batch,
    process_file,
    process_page,
)
from cursbreaker.providers import Trouble
from cursbreaker.review import LineEdit, apply_edits
from test_ink import LETTER, draw, on_target
from test_tesseract_client import LEFT, RIGHT, _two_columns

NS = {"x": XHTML_NS}


def _font(size: int = 36) -> "ImageFont.ImageFont":
    try:
        return ImageFont.truetype("src/cursbreaker/fonts/DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _printed_page(tmp_path, name="printed.png", size=(900, 240)):
    img = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(img)
    font = _font(36)
    draw.text((40, 30),  "First printed line",  fill="black", font=font)
    draw.text((40, 110), "Second printed line", fill="black", font=font)
    p = tmp_path / name
    img.save(p)
    return p


@pytest.mark.parametrize("mode", ["two_pass", "one_pass"])
def test_process_image_writes_outputs(png_path, tmp_path, mode):
    out = tmp_path / "out"
    settings = Settings(mode=mode)
    result = process_file(png_path, MockProvider(), settings, out)

    assert result.error is None
    assert result.n_pages == 1
    assert result.n_lines == 4  # the mock returns four lines

    txt = (out / "sample.txt").read_text("utf-8")
    assert "CursBreaker mock transcription" in txt

    hocr = (out / "sample.hocr").read_bytes()
    root = etree.fromstring(hocr)
    assert len(root.xpath("//x:span[@class='ocr_line']", namespaces=NS)) == 4
    # A copy of the page is kept for the correction screen. What people have, and so
    # what the hOCR file names, is their own scan.
    assert (out / "sample.jpg").exists()
    assert 'image "sample.png"' in root.xpath(
        "//x:div[@class='ocr_page']/@title", namespaces=NS
    )[0]
    # A searchable PDF is written alongside the other outputs.
    assert (out / "sample.pdf").exists()
    assert result.pdf_name == "sample.pdf"

    # So is a page for people to read, and both know what they are called.
    assert result.html_name == "sample.html"
    page = html.document_fromstring((out / "sample.html").read_text("utf-8"))
    assert page.findtext(".//title") == "sample" and page.get("lang") == settings.language
    assert "CursBreaker mock transcription" in page.text_content()
    assert "handwriting/" in page.xpath("//meta[@name='generator']/@content")[0]
    with pymupdf.open(out / "sample.pdf") as doc:
        assert doc.metadata["title"] == "sample"
        assert doc.xref_get_key(doc.pdf_catalog(), "Lang")[1] == settings.language

    # ALTO XML is written too, parses, and carries one TextLine per line.
    assert result.alto_name == "sample.alto.xml"
    alto_root = etree.fromstring((out / "sample.alto.xml").read_bytes())
    ans = {"a": "http://www.loc.gov/standards/alto/ns-v4#"}
    assert len(alto_root.xpath("//a:TextLine", namespaces=ans)) == 4


def test_process_pdf_multipage(pdf_path, tmp_path):
    out = tmp_path / "out"
    settings = Settings(pdf_dpi=120)
    result = process_file(pdf_path, MockProvider(), settings, out)

    assert result.n_pages == 2
    assert (out / "doc.txt").exists()
    assert (out / "doc_page_0001.jpg").exists()
    assert (out / "doc_page_0002.jpg").exists()

    root = etree.fromstring((out / "doc.hocr").read_bytes())
    assert len(root.xpath("//x:div[@class='ocr_page']", namespaces=NS)) == 2


def test_batch_isolates_failures(png_path, tmp_path):
    out = tmp_path / "out"
    settings = Settings()
    missing = tmp_path / "does_not_exist.png"
    results = process_batch([png_path, missing], MockProvider(), settings, out)
    assert results[0].error is None
    assert results[1].error is not None  # bad file captured, batch survives


def test_content_type_text_uses_tesseract_only(tmp_path):
    if not tesseract_client.is_available():
        pytest.skip("no Tesseract for this computer")
    out = tmp_path / "out"
    page = _printed_page(tmp_path)
    settings = Settings(content_type="text")  # no API key, no mock — no Gemini
    result = process_file(page, MockProvider(), settings, out)

    assert result.error is None
    assert result.n_pages == 1
    # Tesseract finds at least the two lines we drew.
    assert result.n_lines >= 2

    txt = (out / page.stem + ".txt").read_text("utf-8").lower() if False else (
        (out / f"{page.stem}.txt").read_text("utf-8").lower()
    )
    assert "first" in txt and "second" in txt

    # hOCR carries REAL Tesseract per-word x_wconf (varies), not the nominal 95.
    hocr = (out / f"{page.stem}.hocr").read_text("utf-8")
    assert "ocr-system" in hocr
    assert "CursBreaker (text)" in hocr  # mode label flips to "text"


def test_a_page_in_columns_is_read_column_by_column(tmp_path):
    """In every file: the columns one after the other, each a block of its own."""
    if not tesseract_client.is_available():
        pytest.skip("no Tesseract for this computer")
    _two_columns().save(tmp_path / "paper.png")
    out = tmp_path / "out"
    result = process_file(tmp_path / "paper.png", None, Settings(content_type="text"), out)
    assert result.error is None
    assert (out / "paper.txt").read_text("utf-8").strip().split("\n") == [*LEFT, "", *RIGHT]
    hocr = etree.fromstring((out / "paper.hocr").read_bytes())
    alto = etree.fromstring((out / "paper.alto.xml").read_bytes())
    words = [
        [" ".join(b.itertext()).split() for b in hocr.xpath("//x:div[@class='ocr_carea']", namespaces=NS)],
        [b.xpath(".//@CONTENT") for b in alto.xpath("//*[local-name()='TextBlock']")],
    ]
    assert words == [[" ".join(LEFT).split(), " ".join(RIGHT).split()]] * 2
    with pymupdf.open(out / "paper.pdf") as pdf:
        assert pdf[0].get_text().split() == " ".join(LEFT + RIGHT).split()
    # And it is still so once a person has deleted the first line of the second one.
    page = load_page(out, "paper.jpg")
    gone = page.lines[len(LEFT)].id
    edits = [
        LineEdit(id=l.id, text=l.text, box=(l.box.x0, l.box.y0, l.box.x1, l.box.y1))
        for l in page.lines if l.id != gone
    ]
    edited = apply_edits(page, Image.open(out / "paper.jpg"), edits)
    assert edited.plain_text.split("\n") == [*LEFT, "", *RIGHT[1:]]
    assert [l.text for l in edited.lines if l.new_block] == [RIGHT[1]]


def test_content_type_text_errors_clearly_when_tesseract_missing(monkeypatch, tmp_path):
    # Force status -> not installed so we hit the require_available guard
    # regardless of what's actually installed in the test env.
    monkeypatch.setattr(
        tesseract_client,
        "status",
        lambda: tesseract_client.TesseractStatus(
            installed=False, error="Tesseract is missing. Install it ..."
        ),
    )
    out = tmp_path / "out"
    page = _printed_page(tmp_path)
    settings = Settings(content_type="text")
    # process_batch is the layer that catches per-file errors; it must surface
    # the missing-Tesseract failure with a useful message instead of crashing.
    results = process_batch([page], MockProvider(), settings, out)
    assert results[0].error and "tesseract" in results[0].error.lower()


class _MatchingProvider(MockProvider):
    """A mock whose Gemini transcription matches the printed test page, so the
    refine step has something Tesseract can agree with."""

    _TEXT = "First printed line\nSecond printed line"

    def transcribe_text(self, image_png: bytes, mime: str = "image/png", note: str = "") -> str:
        return self._TEXT

    def detect_lines(self, image_png: bytes, mime: str = "image/png", note: str = ""):
        return [
            LineBox(text="First printed line", box_2d=[110, 40, 300, 960]),
            LineBox(text="Second printed line", box_2d=[440, 40, 640, 960]),
        ]

    transcribe_with_boxes = detect_lines


def _load_one(page):
    return next(iter_pages(page))


def test_a_text_without_any_positions_still_lands_on_the_writing(tmp_path):
    """The service read the page but couldn't say where anything is."""
    class NoPlaces(MockProvider):
        def transcribe_text(self, *a, **k):
            return "\n".join(["Here is the text of the page:", "", *LETTER[:9]])

        def detect_lines(self, *a, **k):
            return []

    image, truth = draw(LETTER[:9])     # the lower half of the paper is empty
    image.save(tmp_path / "letter.png")
    page = process_page(_load_one(tmp_path / "letter.png"), NoPlaces(), Settings(mode="two_pass"))
    assert [line.text for line in page.lines[1:]] == LETTER[:9]
    assert on_target(page.lines[1:], truth) >= 0.95
    # The remark isn't on the page, and nothing pretends that it is.
    assert [line.position_estimated for line in page.lines] == [True] + [False] * 9
    assert page.lines[0].box.y1 <= page.lines[1].box.y1


def test_refine_word_boxes_adopts_real_tesseract_boxes_keeping_gemini_text(tmp_path):
    if not tesseract_client.is_available():
        pytest.skip("no Tesseract for this computer")
    page = _printed_page(tmp_path)
    settings = Settings(
        content_type="handwriting", mode="two_pass", refine_word_boxes=True
    )
    loaded = _load_one(page)
    result = process_page(loaded, _MatchingProvider(), settings)

    line = next(l for l in result.lines if l.text == "First printed line")
    # Refinement attached real per-word data; the *text* is still Gemini's words.
    assert line.words is not None
    assert [w.text for w in line.words] == ["First", "printed", "line"]
    # Every word matched a Tesseract word, so all carry the matched confidence
    # (synthesized fallback boxes would use interpolated_confidence instead).
    assert all(w.confidence == settings.word_confidence for w in line.words)
    # Real boxes advance left-to-right and sit within the page.
    xs = [w.box.x0 for w in line.words]
    assert xs == sorted(xs)
    assert all(0 <= w.box.x0 < w.box.x1 <= loaded.image.width for w in line.words)


def test_refine_off_leaves_word_boxes_unsynthesized(tmp_path):
    # With the toggle off, the handwriting flow is unchanged: no per-word data,
    # so hOCR falls back to proportional splitting (words=None).
    page = _printed_page(tmp_path)
    settings = Settings(content_type="handwriting", refine_word_boxes=False)
    loaded = _load_one(page)
    result = process_page(loaded, _MatchingProvider(), settings)
    assert all(l.words is None for l in result.lines)


def test_refine_never_changes_transcription_text(tmp_path):
    # The whole point: the plain-text transcription must be byte-for-byte the
    # Gemini output regardless of what Tesseract reads.
    if not tesseract_client.is_available():
        pytest.skip("no Tesseract for this computer")
    page = _printed_page(tmp_path)
    loaded = _load_one(page)
    on = process_page(
        loaded,
        _MatchingProvider(),
        Settings(content_type="handwriting", refine_word_boxes=True),
    )
    off = process_page(
        loaded,
        _MatchingProvider(),
        Settings(content_type="handwriting", refine_word_boxes=False),
    )
    assert on.plain_text == off.plain_text == _MatchingProvider._TEXT


def test_refine_word_boxes_label_in_hocr(tmp_path):
    if not tesseract_client.is_available():
        pytest.skip("no Tesseract for this computer")
    out = tmp_path / "out"
    page = _printed_page(tmp_path)
    settings = Settings(
        content_type="handwriting", mode="two_pass", refine_word_boxes=True
    )
    process_file(page, _MatchingProvider(), settings, out)
    hocr = (out / f"{page.stem}.hocr").read_text("utf-8")
    assert "handwriting/two_pass+wordboxes" in hocr


# --- token usage + cost estimate ----------------------------------------- #

class _BillingProvider(MockProvider):
    """A mock that also bills, a different amount for every kind of question."""

    def _bill(self, input, output):
        self.usage_by_model.setdefault(self.model, TokenUsage()).add(input=input, output=output)

    def transcribe_text(self, *a, **k):
        self._bill(100, 10)
        return super().transcribe_text(*a, **k)

    def detect_lines(self, *a, **k):
        self._bill(100, 15)
        return super().detect_lines(*a, **k)

    def transcribe_with_boxes(self, *a, **k):
        self._bill(100, 20)
        return super().transcribe_with_boxes(*a, **k)


def test_process_file_records_per_file_token_usage(png_path, tmp_path):
    out = tmp_path / "out"
    result = process_file(png_path, _BillingProvider(), Settings(mode="two_pass"), out)
    # Two-pass on one page = transcribe + detect = 2 calls.
    assert result.token_usage.calls == 2
    assert result.token_usage.input == 200
    assert result.token_usage.output == 25


def test_per_file_usage_is_a_delta_not_the_running_total(png_path, tmp_path):
    prov = _BillingProvider()  # shared across both files
    first = process_file(png_path, prov, Settings(), tmp_path / "one")
    prov.model = "another-model"
    second = process_file(png_path, prov, Settings(), tmp_path / "two")
    # Each file reports only its own one call, and which model answered it.
    assert {m: u.calls for m, u in first.usage_by_model.items()} == {"mock-model": 1}
    assert {m: u.calls for m, u in second.usage_by_model.items()} == {"another-model": 1}


# --- what it will cost, without asking anyone ----------------------------- #

@pytest.mark.parametrize("content", ["text", "own"])
def test_nothing_is_billed_when_no_ai_service_reads(png_path, content):
    d = estimate_usage([png_path], Settings(content_type=content))
    assert d["pages"] == 1 and not d["billable"]
    assert d["cost_low"] is None and d["cost_high"] is None


def test_estimate_prices_every_page_of_every_file(png_path, pdf_path):
    settings = Settings(chosen_models={"gemini": "gemini-3.5-flash-lite"})  # $0.30 / $2.50
    d = estimate_usage([png_path, pdf_path], settings)
    assert (d["files"], d["pages"]) == (2, 3)
    per_page_in = 1120 + 400  # Gemini counts an image as 1120 tokens, whatever its size
    assert d["cost_low"] == pytest.approx(3 * (per_page_in * 0.30 + 500 * 2.50) / 1e6)
    assert d["cost_high"] == pytest.approx(3 * (per_page_in * 0.30 + 3000 * 2.50) / 1e6)
    assert d["model_label"] == "Gemini 3.5 Flash-Lite"
    assert d["free_possible"] and d["prices_as_of"]


def test_asking_twice_costs_about_twice_as_much(png_path):
    once = estimate_usage([png_path], Settings(provider="anthropic", mode="one_pass"))
    twice = estimate_usage([png_path], Settings(provider="anthropic", mode="two_pass"))
    assert 1.5 < twice["cost_high"] / once["cost_high"] < 2.2
    assert not once["free_possible"]


def test_a_large_scan_costs_what_its_smaller_copy_does(tmp_path):
    big = tmp_path / "big.png"
    Image.new("1", (5100, 6600)).save(big)
    small = tmp_path / "small.png"
    Image.new("1", (1990, 2576)).save(small)
    settings = Settings(provider="anthropic")
    assert estimate_usage([big], settings)["cost_low"] == pytest.approx(
        estimate_usage([small], settings)["cost_low"]
    )


def test_a_model_without_a_known_price_gets_no_estimate(png_path):
    d = estimate_usage([png_path], Settings(chosen_models={"gemini": "gemini-9-future"}))
    assert d["billable"] and d["cost_low"] is None and d["cost_high"] is None
    assert d["model_label"] == "gemini-9-future"


def test_no_upper_end_is_made_up_for_a_model_told_to_think_longer(png_path):
    d = estimate_usage([png_path], Settings(provider="openai", thinking_level="high"))
    assert d["cost_low"] > 0 and d["cost_high"] is None


# --- progress reporting -------------------------------------------------- #

def _collect_progress(paths, provider, settings, out, units_total=0):
    events = []
    process_batch(paths, provider, settings, out, events.append, units_total=units_total)
    return events


def test_progress_reports_step_sequence_two_pass(pdf_path, tmp_path):
    out = tmp_path / "out"
    settings = Settings(content_type="handwriting", mode="two_pass", pdf_dpi=120)
    events = _collect_progress([pdf_path], MockProvider(), settings, out, units_total=2)
    msgs = [e.message for e in events]
    joined = "\n".join(msgs)
    for needle in [
        "2 page(s) to read",
        "Page 1/2 · transcribing (Gemini)", "Page 1/2 · locating lines (Gemini)", "Page 1/2 done",
        "Page 2/2 · transcribing", "Page 2/2 · locating", "Page 2/2 done",
        "Writing outputs", "Done: 2 page(s)",
    ]:
        assert needle in joined, needle
    assert "refining word positions" not in joined  # refine off by default
    # The page counter advances once per finished page and ends at 2/2.
    page_done = [e for e in events if e.stage == "page_done"]
    assert [e.units_done for e in page_done] == [1, 2]
    assert all(e.units_total == 2 for e in events)
    # Single-file job: no filename prefix.
    assert all(not m.startswith(pdf_path.name) for m in msgs)


def test_progress_one_pass_single_call(png_path, tmp_path):
    out = tmp_path / "out"
    settings = Settings(content_type="handwriting", mode="one_pass")
    events = _collect_progress([png_path], MockProvider(), settings, out, units_total=1)
    joined = "\n".join(e.message for e in events)
    assert "Page 1/1 · reading (Gemini)" in joined
    assert "locating lines (Gemini)" not in joined  # no separate detect step


class _StoppingProvider(MockProvider):
    """An AI service that gets no further than two of the four lines in some of
    its answers."""

    def __init__(self, *stops_in):
        super().__init__()
        self.stops_in, self.calls = stops_in, []

    def _answer(self, call, lines):
        self.calls.append(call)
        self.stopped_early = call in self.stops_in
        return lines[:2] if self.stopped_early else lines

    def transcribe_text(self, image_png, mime="image/png", note=""):
        return "\n".join(self._answer("text", self._LINES))

    def detect_lines(self, image_png, mime="image/png", note=""):
        return self._answer("boxes", self._boxes())

    def transcribe_with_boxes(self, image_png, mime="image/png", note=""):
        return self._answer("both", self._boxes())


@pytest.mark.parametrize("mode, stops_in, calls", [
    ("one_pass", "both", ["both", "text"]),  # the text alone takes less room
    ("two_pass", "boxes", ["text", "boxes"]),
])
def test_a_page_too_long_for_one_answer_keeps_all_its_text(png_path, tmp_path, mode, stops_in, calls):
    out = tmp_path / "out"
    provider = _StoppingProvider(stops_in)
    result = process_file(png_path, provider, Settings(mode=mode), out)
    assert provider.calls == calls
    assert (out / "sample.txt").read_text("utf-8").splitlines() == provider._LINES
    (page,) = read_hocr((out / "sample.hocr").read_bytes()).pages
    assert [line.text for line in page.lines] == provider._LINES
    assert not any(line.is_cut_off for line in load_page(out, result.image_names[0]).lines)


def test_a_transcription_that_stopped_early_is_pointed_out(png_path, tmp_path):
    out = tmp_path / "out"
    provider = _StoppingProvider("text")
    events = _collect_progress([png_path], provider, Settings(mode="two_pass"), out)
    assert any("may be missing" in e.message for e in events)
    lines = load_page(out, "sample.jpg").lines
    # The last line it did write is marked; what only the other pass saw is an extra.
    assert [line.doubt for line in lines] == ["", "cut_off", "extra", "extra"]


def test_a_page_only_the_locating_pass_could_read_is_not_left_empty(png_path, tmp_path):
    class Silent(MockProvider):
        def transcribe_text(self, image_png, mime="image/png", note=""):
            return ""

    out = tmp_path / "out"
    process_file(png_path, Silent(), Settings(mode="two_pass"), out)
    assert (out / "sample.txt").read_text("utf-8").splitlines() == MockProvider._LINES


def test_a_malformed_box_costs_only_its_position(png_path, tmp_path):
    class Sloppy(MockProvider):
        def _boxes(self):
            boxes = super()._boxes()
            boxes[1].box_2d = [300, 80, 410]
            return boxes

    out = tmp_path / "out"
    process_file(png_path, Sloppy(), Settings(mode="one_pass"), out)
    (page,) = read_hocr((out / "sample.hocr").read_bytes()).pages
    assert [line.text for line in page.lines] == MockProvider._LINES


def test_progress_text_mode_uses_tesseract_wording(tmp_path):
    if not tesseract_client.is_available():
        pytest.skip("no Tesseract for this computer")
    out = tmp_path / "out"
    page = _printed_page(tmp_path)
    settings = Settings(content_type="text")
    events = _collect_progress([page], MockProvider(), settings, out, units_total=1)
    joined = "\n".join(e.message for e in events)
    assert "reading print (Tesseract)" in joined
    assert "Gemini" not in joined


def test_progress_batch_prefixes_filenames(png_path, tmp_path):
    out = tmp_path / "out"
    second = tmp_path / "second.png"
    second.write_bytes(png_path.read_bytes())
    settings = Settings(content_type="handwriting", mode="one_pass")
    events = _collect_progress([png_path, second], MockProvider(), settings, out, units_total=2)
    page_lines = [e.message for e in events if e.stage == "page"]
    assert any(m.startswith(png_path.name + " · ") for m in page_lines)
    assert any(m.startswith("second.png · ") for m in page_lines)
    assert any(e.stage == "batch_done" for e in events)  # batch cap line


def test_failed_file_still_advances_page_counter(png_path, tmp_path):
    """A file counted in the up-front total but that errors never emits a
    ``page_done``; the counter must still reconcile to ``done == total`` at the
    file boundary so the bar reaches 100% instead of freezing partway (the
    "stuck at 558/830 while the log keeps flowing" bug)."""
    out = tmp_path / "out"
    bad = tmp_path / "unreadable.xyz"   # unsupported -> process_file raises
    bad.write_bytes(b"not an image")
    settings = Settings(content_type="handwriting", mode="one_pass")
    events = []
    # Budget one page each; only the good file can ever report a page_done.
    process_batch(
        [png_path, bad], MockProvider(), settings, out, events.append,
        units_total=2, unit_counts=[1, 1],
    )
    assert any(e.stage == "error" for e in events)   # the bad file is surfaced
    assert [e.units_done for e in events if e.stage == "page_done"] == [1]
    # The final event reconciles the counter past the failed file: 2/2, not 1/2.
    assert events[-1].units_done == 2
    assert events[-1].units_total == 2


def test_page_counter_without_unit_counts_is_unchanged(png_path, tmp_path):
    """Back-compat: with no ``unit_counts`` the counter only advances on real
    ``page_done`` events (a failed file leaves the bar short, as before)."""
    out = tmp_path / "out"
    bad = tmp_path / "unreadable.xyz"
    bad.write_bytes(b"not an image")
    settings = Settings(content_type="handwriting", mode="one_pass")
    events = []
    process_batch([png_path, bad], MockProvider(), settings, out, events.append, units_total=2)
    assert events[-1].units_done == 1  # no reconciliation without the budget


# --- when something goes wrong ------------------------------------------- #

class _TroubledProvider(MockProvider):
    """An AI service that answers, or raises, whatever it is told to, in turn. After
    that it simply works."""

    def __init__(self, *turns):
        super().__init__()
        self.turns, self.calls = list(turns), 0

    def transcribe_with_boxes(self, *a, **k):
        self.calls += 1
        turn = self.turns.pop(0) if self.turns else None
        if turn is not None:
            raise turn
        return super().transcribe_with_boxes(*a, **k)


def _give_up(trouble):
    raise JobCancelled


def _page_trouble(why="It says: no."):
    return Trouble("page", why)


@pytest.fixture
def waits(monkeypatch):
    """Every wait, in seconds, without waiting."""
    waited = []
    monkeypatch.setattr(Patient, "sleep", lambda self, seconds: waited.append(seconds))
    return waited


@pytest.fixture
def four_pages(tmp_path):
    doc = pymupdf.open()
    for _ in range(4):
        doc.new_page(width=300, height=400)
    path = tmp_path / "ledger.pdf"
    doc.save(path)
    doc.close()
    return path


def test_a_hiccup_is_not_worth_mentioning(png_path, tmp_path, waits):
    provider = _TroubledProvider(Trouble("busy", "busy"), Trouble("offline", "offline"))
    told = []
    (result,) = process_batch(
        [png_path], provider, Settings(), tmp_path / "out", on_trouble=told.append
    )
    assert result.error is None and provider.calls == 3
    assert waits == [2, 4] and not told


def test_it_takes_a_break_for_as_long_as_the_service_asks(png_path, tmp_path, waits):
    provider = _TroubledProvider(
        Trouble("slow_down", "Not so fast.", wait=17), Trouble("slow_down", "Not so fast.")
    )
    events = []
    (result,) = process_batch([png_path], provider, Settings(), tmp_path / "out", events.append)
    assert result.error is None
    assert waits == [17, 30]  # the second time it didn't say how long
    assert [e.message for e in events if e.stage == "wait"] == [
        "Not so fast. Carrying on in 17 seconds.", "Not so fast. Carrying on in 30 seconds.",
    ]


@pytest.mark.parametrize("kind", ["credit", "key", "tomorrow", "model", "refused", "busy"])
def test_work_waits_until_it_makes_sense_to_go_on_and_loses_nothing(
    four_pages, tmp_path, waits, kind
):
    # The second page fails, for good as far as short waits are concerned.
    old = _TroubledProvider(None, *[Trouble(kind, "What to do")] * 4)
    new = _TroubledProvider()
    new.model = "another-model"
    told = []

    def ask_the_person(trouble):
        told.append(str(trouble))
        assert load_page(tmp_path / "out", "ledger_page_0001.jpg").lines  # already safe
        return new

    (result,) = process_batch(
        [four_pages], old, Settings(), tmp_path / "out", on_trouble=ask_the_person
    )
    assert told == ["What to do"]
    assert (result.error, result.n_left, result.problems) == (None, 0, [])
    assert new.calls == 3  # pages 2 to 4, and none of them twice
    assert "handwriting/one_pass; mock-model; another-model" in result.ocr_system


def test_stopping_keeps_what_was_read_and_the_rest_can_be_read_later(four_pages, tmp_path):
    out = tmp_path / "out"
    first = _TroubledProvider(None, None, Trouble("credit", "No credit left"))
    events = []
    other = tmp_path / "other.png"
    Image.new("RGB", (300, 400), "white").save(other)
    results = process_batch(
        [four_pages, other], first, Settings(), out, events.append, on_trouble=_give_up
    )
    assert [(r.n_pages, r.n_left, r.error) for r in results] == [(4, 2, None), (1, 1, None)]
    assert events[-1].stage == "stopped"
    # What there is, is complete and usable.
    assert (out / "ledger.txt").read_text("utf-8").count("mock transcription") == 2
    with pymupdf.open(out / "ledger.pdf") as doc:
        assert [bool(page.get_text().strip()) for page in doc] == [True, True, False, False]
    assert not (out / "other.txt").exists()

    second = _TroubledProvider()
    results = process_batch([four_pages, other], second, Settings(), out, stems=["ledger", "other"])
    assert [(r.n_left, r.error) for r in results] == [(0, None), (0, None)]
    assert second.calls == 3  # two pages of the ledger, and the other file
    assert (out / "ledger.txt").read_text("utf-8").count("mock transcription") == 4
    with pymupdf.open(out / "ledger.pdf") as doc:
        assert all(page.get_text().count("mock") == 1 for page in doc)


def test_one_bad_page_does_not_cost_the_others(four_pages, tmp_path):
    out = tmp_path / "out"
    provider = _TroubledProvider(None, _page_trouble("Too blurry"), None, ValueError("a bug"))
    events = []
    (result,) = process_batch([four_pages], provider, Settings(), out, events.append)
    assert result.error is None and result.n_left == 0
    assert result.problems == [(2, "Too blurry"), (4, "a bug")]
    assert "couldn't be read: Too blurry" in " ".join(e.message for e in events)
    # The pages keep their places in every output.
    pages = read_hocr((out / "ledger.hocr").read_bytes()).pages
    assert [bool(page.lines) for page in pages] == [True, False, True, False]
    # A second try is for these two only.
    again = _TroubledProvider()
    (result,) = process_batch([four_pages], again, Settings(), out)
    assert again.calls == 2 and result.problems == []


def test_a_file_none_of_whose_pages_could_be_read_has_failed(png_path, tmp_path):
    (result,) = process_batch(
        [png_path], _TroubledProvider(_page_trouble("Too blurry")), Settings(), tmp_path / "out"
    )
    assert result.error == "Too blurry"
    assert result.image_names == ["sample.jpg"]  # someone may want to type its text


def test_it_asks_after_three_failures_in_a_row_instead_of_going_through_the_whole_box(
    png_path, tmp_path
):
    paths = []
    for i in range(6):
        paths.append(tmp_path / f"letter{i}.png")
        paths[-1].write_bytes(png_path.read_bytes())
    provider = _TroubledProvider(
        _page_trouble(), None, _page_trouble(), _page_trouble(), _page_trouble("It says: 400")
    )
    told = []

    def stop(trouble):
        told.append((trouble.kind, str(trouble)))
        raise JobCancelled

    results = process_batch(paths, provider, Settings(), tmp_path / "out", on_trouble=stop)
    ((kind, message),) = told
    assert kind == "stuck" and "It says: 400" in message
    assert provider.calls == 5
    assert [r.n_left for r in results] == [0, 0, 0, 0, 0, 1]


def test_without_anyone_to_ask_a_trouble_ends_the_file_but_not_what_was_read(
    four_pages, tmp_path
):
    provider = _TroubledProvider(None, Trouble("credit", "No credit left"))
    (result,) = process_batch([four_pages], provider, Settings(), tmp_path / "out")
    assert result.error == "No credit left"
    assert result.n_left == 3 and result.txt_name == "ledger.txt"


def test_is_disk_full_detects_enospc_through_exception_chain():
    from cursbreaker.pipeline import _is_disk_full
    assert _is_disk_full(OSError(errno.ENOSPC, "No space left on device"))
    assert not _is_disk_full(OSError(errno.EACCES, "permission denied"))
    assert not _is_disk_full(ValueError("not a disk error"))
    try:
        try:
            raise OSError(errno.ENOSPC, "full")
        except OSError as inner:
            raise RuntimeError("could not write output") from inner
    except RuntimeError as wrapped:
        assert _is_disk_full(wrapped)  # found via the __cause__ chain


def _full_disk(monkeypatch, name, times=1):
    """The first calls of this pipeline function find no room on the disk."""
    from cursbreaker import pipeline

    real, left = getattr(pipeline, name), [times]

    def write(*a, **k):
        if left[0]:
            left[0] -= 1
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(*a, **k)

    monkeypatch.setattr(pipeline, name, write)


@pytest.mark.parametrize("what", ["save_page", "write_outputs"])
def test_a_full_disk_costs_no_page_that_was_paid_for(png_path, tmp_path, monkeypatch, what):
    _full_disk(monkeypatch, what)
    provider = _TroubledProvider()
    told = []

    def make_room(trouble):
        told.append(trouble.kind)
        return provider

    (result,) = process_batch(
        [png_path], provider, Settings(), tmp_path / "out", on_trouble=make_room
    )
    assert told == ["disk"]
    assert provider.calls == 1
    assert result.error is None and (tmp_path / "out" / "sample.pdf").exists()


def test_stopping_at_a_full_disk_leaves_the_file_to_be_written_later(
    png_path, tmp_path, monkeypatch
):
    _full_disk(monkeypatch, "write_outputs")
    other = tmp_path / "b.png"
    other.write_bytes(png_path.read_bytes())
    provider = _TroubledProvider()
    paths, out = [png_path, other], tmp_path / "out"
    results = process_batch(paths, provider, Settings(), out, on_trouble=_give_up)
    assert "disk" in results[0].error and results[1].n_left == 1
    assert provider.calls == 1
    results = process_batch(paths, provider, Settings(), out)
    assert [r.error for r in results] == [None, None]
    assert provider.calls == 2  # the first file only had to be written


# --- output-format selection --------------------------------------------- #

def test_outputs_only_hocr_writes_just_the_hocr_document(png_path, tmp_path):
    out = tmp_path / "out"
    r = process_file(png_path, MockProvider(), Settings(mode="one_pass"), out, outputs={"hocr"})
    assert r.hocr_name and (out / r.hocr_name).exists()
    assert r.names == {"hocr": r.hocr_name}
    # Page images and their lines are always kept (they back the correction
    # screen), but aren't documents.
    assert r.image_names and all((out / n).exists() for n in r.image_names)
    docs = sorted(p.name for p in out.iterdir() if not p.name.endswith((".jpg", ".json")))
    assert docs == [r.hocr_name]  # hOCR is the only document on disk


def test_outputs_pdf_builds_from_retained_page_pngs(png_path, tmp_path):
    out = tmp_path / "out"
    r = process_file(png_path, MockProvider(), Settings(mode="one_pass"), out, outputs={"pdf"})
    assert r.pdf_name and (out / r.pdf_name).exists()
    assert r.names == {"pdf": r.pdf_name}
    # PNGs are kept (not deleted) so Preview still works after a PDF-only run.
    assert r.image_names and all((out / n).exists() for n in r.image_names)


def test_page_images_written_even_for_minimal_text_output(png_path, tmp_path):
    out = tmp_path / "out"
    r = process_file(png_path, MockProvider(), Settings(mode="one_pass"), out, outputs={"txt"})
    assert r.txt_name and (out / r.txt_name).exists()
    assert r.image_names and all((out / n).exists() for n in r.image_names)


def test_images_is_not_a_selectable_output(png_path, tmp_path):
    from cursbreaker.pipeline import OUTPUT_FORMATS
    assert "images" not in OUTPUT_FORMATS
    # A stray "images" request is unrecognized, so it falls through to everything.
    out = tmp_path / "out"
    r = process_file(png_path, MockProvider(), Settings(mode="one_pass"), out, outputs=["images"])
    assert set(r.names) == set(OUTPUT_FORMATS)


def test_outputs_empty_means_every_document(png_path, tmp_path):
    out = tmp_path / "out"
    r = process_file(png_path, MockProvider(), Settings(mode="one_pass"), out, outputs=[])
    assert set(r.names) == {"txt", "html", "hocr", "alto", "pdf"} and r.image_names
    for n in (*r.names.values(), *r.image_names):
        assert (out / n).exists()


# --- searchable PDF preserves original quality --------------------------- #

def test_pdf_input_searchable_pdf_overlays_the_original(pdf_path, tmp_path):
    """A PDF input gets the text overlaid on a copy of the *original* PDF: the
    output keeps the source page size (no 300-dpi re-rasterization) and the
    original page content survives alongside the searchable layer."""
    import pymupdf
    out = tmp_path / "out"
    r = process_file(pdf_path, MockProvider(), Settings(mode="one_pass"), out, outputs={"pdf"})
    assert r.pdf_name
    with pymupdf.open(out / r.pdf_name) as doc:
        assert doc.page_count == 2
        # 612x792 source page preserved -> overlay, not a pixel-sized re-raster.
        assert round(doc[0].rect.width) == 612 and round(doc[0].rect.height) == 792
        assert "Page 1 text" in doc[0].get_text()  # original content survives


def test_image_input_searchable_pdf_embeds_full_resolution(png_path, tmp_path):
    """An image input embeds the full-resolution original, even when the OCR
    render was downscaled -- so the user never gets a down-scaled image back."""
    import pymupdf
    from PIL import Image
    ow, oh = Image.open(png_path).size  # 800x600
    out = tmp_path / "out"
    r = process_file(
        png_path, MockProvider(), Settings(mode="one_pass", max_dimension=200), out,
        outputs={"pdf"},
    )
    assert r.pdf_name
    with pymupdf.open(out / r.pdf_name) as doc:
        embedded = doc.extract_image(doc[0].get_images()[0][0])
        assert (embedded["width"], embedded["height"]) == (ow, oh)


# --- skip our overlay for PDFs that already have a searchable text layer --- #

def _text_layer_pdf(path, n=2):
    """A PDF that already carries a real, substantial text layer (above the
    detection threshold), like a born-digital or already-OCR'd document."""
    import pymupdf
    doc = pymupdf.open()
    for _ in range(n):
        doc.new_page(width=612, height=792).insert_text(
            (72, 100), "This page already carries a real searchable text layer. " * 6
        )
    doc.save(path)
    doc.close()


def _image_only_pdf(path, n=2):
    """A scanned PDF with no text layer -- each page is just an image."""
    import pymupdf
    doc = pymupdf.open()
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 40, 40))
    pix.clear_with(220)
    for _ in range(n):
        doc.new_page(width=612, height=792).insert_image(
            pymupdf.Rect(0, 0, 612, 792), pixmap=pix
        )
    doc.save(path)
    doc.close()


def test_skip_overlay_passes_already_searchable_pdf_through_unchanged(tmp_path):
    src = tmp_path / "searchable.pdf"
    _text_layer_pdf(src)
    original = src.read_bytes()
    out = tmp_path / "out"
    r = process_file(
        src, MockProvider(), Settings(mode="one_pass"), out,
        outputs={"pdf"}, skip_text_overlay=True,
    )
    assert r.pdf_name
    # Already searchable -> passed through byte-for-byte: no second overlay, no
    # size growth.
    assert (out / r.pdf_name).read_bytes() == original


def test_skip_overlay_still_overlays_a_scan_without_text(tmp_path):
    import pymupdf
    src = tmp_path / "scan.pdf"
    _image_only_pdf(src)
    original = src.read_bytes()
    out = tmp_path / "out"
    r = process_file(
        src, MockProvider(), Settings(mode="one_pass"), out,
        outputs={"pdf"}, skip_text_overlay=True,
    )
    # No existing layer -> the batch-wide skip doesn't apply to this file; our
    # searchable overlay is still added.
    assert (out / r.pdf_name).read_bytes() != original
    with pymupdf.open(out / r.pdf_name) as doc:
        assert doc[0].get_text().strip()  # now searchable


def test_without_skip_flag_overlays_even_an_already_searchable_pdf(tmp_path):
    src = tmp_path / "searchable.pdf"
    _text_layer_pdf(src)
    original = src.read_bytes()
    out = tmp_path / "out"
    r = process_file(
        src, MockProvider(), Settings(mode="one_pass"), out, outputs={"pdf"},
    )  # skip_text_overlay defaults to False -> behaviour unchanged
    assert (out / r.pdf_name).read_bytes() != original  # our overlay is applied


def test_progress_default_report_is_optional(png_path, tmp_path):
    # process_file/process_page still work with no reporter passed (back-compat).
    out = tmp_path / "out"
    result = process_file(png_path, MockProvider(), Settings(), out)
    assert result.error is None and result.n_pages == 1


# --- cooperative cancellation -------------------------------------------- #

class _CountingProvider(MockProvider):
    """Counts how many pages were actually transcribed (to prove cancellation
    stops the expensive work, not just the loop)."""

    def __init__(self):
        super().__init__()
        self.transcribe_calls = 0

    def transcribe_text(self, *a, **k):
        self.transcribe_calls += 1
        return super().transcribe_text(*a, **k)

    def transcribe_with_boxes(self, *a, **k):
        self.transcribe_calls += 1
        return super().transcribe_with_boxes(*a, **k)

    def detect_lines(self, *a, **k):
        return super().detect_lines(*a, **k)


def test_cancel_stops_before_next_file(png_path, tmp_path):
    out = tmp_path / "out"
    f2 = tmp_path / "b.png"; f2.write_bytes(png_path.read_bytes())
    f3 = tmp_path / "c.png"; f3.write_bytes(png_path.read_bytes())
    events = []
    # Cancel once the first file has fully finished (its .txt is written), so it
    # completes and the batch stops before the second file.
    done_first = out / "sample.txt"
    results = process_batch(
        [png_path, f2, f3], MockProvider(), Settings(), out, events.append,
        units_total=3, should_cancel=lambda: done_first.exists(),
    )
    assert [r.n_left for r in results] == [0, 1, 1]
    assert results[0].error is None and results[0].txt_name
    assert events[-1].stage == "stopped"


def test_cancel_mid_file_keeps_the_pages_that_were_read(pdf_path, tmp_path):
    out = tmp_path / "out"
    prov = _CountingProvider()
    # 2-page file; cancel once page 1 is saved -> page 2 is never rendered
    # or transcribed.
    after_p1 = out / "doc_page_0001.json"
    (result,) = process_batch(
        [pdf_path], prov, Settings(pdf_dpi=120), out,
        units_total=2, should_cancel=lambda: after_p1.exists(),
    )
    assert prov.transcribe_calls == 1
    assert result.n_left == 1 and result.error is None
    assert (out / "doc.txt").read_text("utf-8").splitlines() == MockProvider._LINES


def test_cancel_immediately_does_no_work(pdf_path, tmp_path):
    # A cancel that's already set when the job starts renders/transcribes nothing
    # (the lazy loader is never advanced -- no minute-long blocking rasterize).
    prov = _CountingProvider()
    (result,) = process_batch(
        [pdf_path], prov, Settings(), tmp_path / "out", should_cancel=lambda: True
    )
    assert result.n_left == 2 and not result.names
    assert prov.transcribe_calls == 0


def test_cancel_during_first_pass_skips_second_call(png_path, tmp_path):
    # Two-pass: a cancel that lands during the first call (transcribe)
    # must prevent the second (locate) call -- so the user isn't billed for a
    # request they no longer want, and cancellation is prompt.
    state = {"cancel": False, "detect_calls": 0}

    class _P(MockProvider):
        def transcribe_text(self, *a, **k):
            state["cancel"] = True            # user cancels while pass 1 runs
            return super().transcribe_text(*a, **k)

        def detect_lines(self, *a, **k):
            state["detect_calls"] += 1
            return super().detect_lines(*a, **k)

    (result,) = process_batch(
        [png_path], _P(), Settings(mode="two_pass"), tmp_path / "out",
        should_cancel=lambda: state["cancel"],
    )
    assert result.n_left == 1
    assert state["detect_calls"] == 0          # the second, billed call never ran


def test_stopping_does_not_wait_for_a_wait_to_end(png_path, tmp_path):
    import time

    provider = _TroubledProvider(Trouble("slow_down", "Not so fast.", wait=60))
    started = time.monotonic()
    (result,) = process_batch(
        [png_path], provider, Settings(), tmp_path / "out",
        should_cancel=lambda: provider.calls > 0,
    )
    assert result.n_left == 1 and time.monotonic() - started < 10


def test_no_cancel_completes_normally(png_path, tmp_path):
    out = tmp_path / "out"
    results = process_batch(
        [png_path], MockProvider(), Settings(), out, should_cancel=lambda: False
    )
    assert len(results) == 1 and results[0].error is None


# --- positions, and never losing the text -------------------------------- #

@pytest.mark.parametrize("orientation, size", [(1, (900, 1140)), (6, (1140, 900))])
def test_positions_fit_the_original_scan_when_a_smaller_copy_was_sent(tmp_path, orientation, size):
    # The AI service gets a smaller copy, and a camera may store
    # a photo on its side. People pair the hOCR with their own file, seen upright.
    exif = Image.Exif()
    exif[0x0112] = orientation
    photo = tmp_path / "photo.jpg"
    Image.new("RGB", size, "white").save(photo, exif=exif)
    out = tmp_path / "out"
    process_file(photo, MockProvider(), Settings(max_dimension=500), out)
    (page,) = read_hocr((out / "photo.hocr").read_bytes()).pages
    assert (page.width, page.height) == (900, 1140)
    top = MockProvider()._boxes()[0].box_2d
    box = page.lines[0].box
    for found, wanted in zip(
        (box.y0, box.x0, box.y1, box.x1), (top[0] * 1.14, top[1] * 0.9, top[2] * 1.14, top[3] * 0.9)
    ):
        assert abs(found - wanted) <= 2
    assert Image.open(out / "photo.jpg").size == (900, 1140)


def test_trouble_placing_words_never_loses_the_text(png_path, tmp_path, monkeypatch):
    from cursbreaker import pipeline

    def broken(*args, **kwargs):
        raise MemoryError

    monkeypatch.setattr(pipeline, "settle_on_ink", broken)
    out = tmp_path / "out"
    result = process_file(png_path, MockProvider(), Settings(), out)
    assert result.error is None
    assert (out / "sample.txt").read_text("utf-8").splitlines() == MockProvider._LINES
    (page,) = read_hocr((out / "sample.hocr").read_bytes()).pages
    assert [line.text for line in page.lines] == MockProvider._LINES


def test_files_of_the_same_name_do_not_overwrite_each_other(png_path, tmp_path):
    paths = []
    for folder in ("box1", "box2", "box3"):
        (tmp_path / folder).mkdir()
        paths.append(tmp_path / folder / "Letter.png")
        paths[-1].write_bytes(png_path.read_bytes())
    paths[2] = paths[2].rename(paths[2].with_name("letter.PNG"))  # the same name to Windows
    out = tmp_path / "out"
    results = process_batch(paths, MockProvider(), Settings(), out, outputs=["txt"])
    assert [r.txt_name for r in results] == ["Letter.txt", "Letter_2.txt", "letter_3.txt"]
    assert sorted(p.name for p in out.glob("*.txt")) == ["Letter.txt", "Letter_2.txt", "letter_3.txt"]
    assert [r.image_names for r in results] == [["Letter.jpg"], ["Letter_2.jpg"], ["letter_3.jpg"]]


@pytest.mark.parametrize("image_first", [False, True])
def test_a_page_image_is_not_mistaken_for_a_page_of_its_document(
    png_path, pdf_path, tmp_path, image_first
):
    # A folder can hold both ledger.pdf and ledger_page_0001.png, and that is what
    # the image of its first page is called here.
    image = png_path.rename(png_path.with_name(f"{pdf_path.stem}_page_0001.png"))
    files = [(image, 1), (pdf_path, 2)] if image_first else [(pdf_path, 2), (image, 1)]
    paths, counts = zip(*files)
    results = process_batch(
        list(paths), MockProvider(), Settings(), tmp_path / "out", unit_counts=list(counts)
    )
    names = [name for r in results for name in r.image_names]
    assert len(names) == 3 and len(set(names)) == 3
    # On its own it keeps its name.
    (alone,) = process_batch([image], MockProvider(), Settings(), tmp_path / "alone", unit_counts=[1])
    assert alone.txt_name == f"{pdf_path.stem}_page_0001.txt"


@pytest.mark.parametrize("provider, name", [("anthropic", "Claude"), ("openai", "ChatGPT")])
def test_progress_names_the_service_in_use(png_path, tmp_path, provider, name):
    settings = Settings(provider=provider, mode="two_pass")
    events = _collect_progress([png_path], MockProvider(), settings, tmp_path / "out")
    messages = " ".join(e.message for e in events)
    assert f"transcribing ({name})" in messages and f"locating lines ({name})" in messages
    assert "Gemini" not in messages
