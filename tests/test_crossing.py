"""Letters written on both ways: down the page and then, with the sheet turned,
across it.

The pages are drawn by the test in slanted writing, so every word's true place is
known. (What was measured on real letters is described in benchmark/README.md.)
"""

import io
import random

import pymupdf
import pytest
from lxml import etree
from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageStat

from cursbreaker import pipeline, tesseract_client
from cursbreaker.config import Settings
from cursbreaker.crossing import each_way, turned_writing
from cursbreaker.hocr import read_hocr, word_boxes_for_line
from cursbreaker.models import LineBox, PixelBox, TokenUsage, TranscribedLine
from cursbreaker.pipeline import load_page, process_file
from cursbreaker.review import LineEdit, apply_edits, page_view
from test_ink import FONT, LETTER, draw

W, H, PAPER = 1000, 1200, 230
FIRST = [" ".join(line.split()[:5]) for line in LETTER]
SECOND = [" ".join(line.split()[:6]) for line in reversed(LETTER)]


def write(texts, size=(W, H), *, left=60, top=70, seed=0):
    """Slanted writing on a sheet of this size. Returns the sheet and, for each
    line, the true ``(word, box)`` list."""
    rng, font = random.Random(seed), ImageFont.truetype(str(FONT), 36)
    sheet, truth = Image.new("L", size, PAPER), []
    for i, text in enumerate(texts):
        x, y, words = left + rng.randint(0, 20), top + 54 * i, []
        for word in text.split():
            ink = Image.new("L", (round(font.getlength(word)) + 60, 72), PAPER)
            ImageDraw.Draw(ink).text((10, 10), word, font=font, fill=45)
            ink = ink.transform(
                ink.size, Image.AFFINE, (1, 0.45, -22, 0, 1, 0), Image.BILINEAR, fillcolor=PAPER)
            x0, y0, x1, y1 = ink.point(lambda v: 255 * (v < 180)).getbbox()
            around = (x - x0, y, x - x0 + ink.width, y + ink.height)
            sheet.paste(ImageChops.darker(ink, sheet.crop(around)), around)
            words.append((word, PixelBox(x0=x, y0=y + y0, x1=x + x1 - x0, y1=y + y1)))
            x += x1 - x0 + rng.randint(12, 26)
        truth.append(words)
    return sheet, truth


def crossed(turned=90):
    """A letter written on both ways, and its lines by how far the page has to be
    turned clockwise to read them. Their boxes are those on the page so turned."""
    first, truth = write(FIRST)
    second, across = write(SECOND, (H, W), seed=1)
    return ImageChops.darker(first, second.rotate(turned, expand=True)), {0: truth, turned: across}


def text_of(words):
    return " ".join(word for word, _ in words)


class Reader:
    """Stands in for the AI service. Like the real ones, it reads what runs from
    left to right on the image it is shown and says nothing of the rest."""

    def __init__(self, page, truth):
        self.page, self.truth = page, truth
        self.usage, self.stopped_early = TokenUsage(), False
        self.asked = []  # for each request: how far the page was turned, whether with the note

    def _look(self, png, note):
        shown = Image.open(io.BytesIO(png)).convert("L")

        def unlike(turned):
            page = self.page.rotate(-turned, expand=True).resize(shown.size)
            return ImageStat.Stat(ImageChops.difference(page, shown)).mean[0]

        turned = min((0, 90, 180, 270), key=unlike)
        self.asked.append((turned, bool(note)))
        if not note or turned in self.truth:
            return shown.size, self.truth.get(turned, [])
        upside_down = (turned + 180) % 360 in self.truth
        return shown.size, "UPSIDE DOWN" if upside_down else "NONE."

    def transcribe_text(self, png, mime="image/png", note=""):
        _, lines = self._look(png, note)
        return lines if isinstance(lines, str) else "\n".join(map(text_of, lines))

    def detect_lines(self, png, mime="image/png", note=""):
        (w, h), lines = self._look(png, note)
        if isinstance(lines, str):
            return [LineBox(text=lines, box_2d=[0, 0, 0, 0])]
        return [
            LineBox(text=text_of(words), box_2d=[
                round(1000 * min(b.y0 for _, b in words) / h), round(1000 * words[0][1].x0 / w),
                round(1000 * max(b.y1 for _, b in words) / h), round(1000 * words[-1][1].x1 / w),
            ])
            for words in lines
        ]

    def transcribe_with_boxes(self, png, mime="image/png", note=""):
        return self.detect_lines(png, mime, note)


def transcribe(reader, folder, **settings):
    """Run the page through the whole program."""
    folder.mkdir(exist_ok=True)
    reader.page.save(folder / "letter.png")
    result = process_file(folder / "letter.png", reader, Settings(**settings), folder / "out")
    assert result.error is None
    return load_page(folder / "out", "letter.jpg")


def on_target(page, truth):
    """The share of the words whose box is centred on the true word, for each way
    of writing."""
    shares = {}
    for turned, true_lines in truth.items():
        lines = [line for line in page.lines if line.turned == turned]
        assert [line.text for line in lines] == [text_of(words) for words in true_lines]
        hits = [
            t.x0 <= (b.x0 + b.x1) / 2 <= t.x1 and t.y0 <= (b.y0 + b.y1) / 2 <= t.y1
            for line, words in zip(lines, true_lines)
            for b, (_, t) in zip(
                (b.turned(turned, page.width, page.height) for _, b, _ in word_boxes_for_line(line)),
                words,
            )
        ]
        shares[turned] = sum(hits) / len(hits)
    return shares


@pytest.fixture(scope="module")
def letter(tmp_path_factory):
    """A letter written on both ways and transcribed: its folder, its page as
    saved, the image and the truth."""
    folder = tmp_path_factory.mktemp("letter")
    image, truth = crossed()
    return folder, transcribe(Reader(image, truth), folder), image, truth


# ---- noticing such writing -------------------------------------------------- #
@pytest.mark.parametrize("turned", [90, 270])
def test_writing_across_the_lines_is_noticed_and_which_way_it_runs(turned):
    assert turned_writing(crossed(turned)[0]) == turned


@pytest.mark.parametrize("turned", [90, 270])
def test_a_note_in_the_margin_is_enough(turned):
    note = [" ".join(LETTER)[:52], " ".join(LETTER)[60:112]]
    page = ImageChops.darker(
        write(FIRST, left=130)[0], write(note, (H, W), left=20, top=0)[0].rotate(turned, expand=True))
    assert turned_writing(page) == turned


def _typed():
    """Letters exactly under letters, as a typewriter sets them."""
    img = Image.new("L", (W, H), PAPER)
    text, font = " ".join(LETTER), ImageFont.truetype(str(FONT), 20)
    for i in range(38 * 60):
        at = (70 + 14 * (i % 60), 60 + 28 * (i // 60))
        ImageDraw.Draw(img).text(at, text[(i * 7) % len(text)], font=font, fill=60)
    return img


def _figures():
    """A ruled table of figures, which stand in columns."""
    img = Image.new("L", (W, H), PAPER)
    d, rng, font = ImageDraw.Draw(img), random.Random(0), ImageFont.truetype(str(FONT), 22)
    for column in range(7):
        d.line((60 + 130 * column, 40, 60 + 130 * column, H - 40), fill=90)
        for row in range(32 if column < 6 else 0):
            d.text((74 + 130 * column, 50 + 34 * row), f"{rng.randint(1000, 99999) / 100}", font=font, fill=50)
    return img


@pytest.mark.parametrize("page", [
    lambda: write(FIRST)[0], lambda: draw()[0], lambda: draw(ruled=True)[0], _typed, _figures,
    lambda: Image.new("L", (W, H), PAPER), lambda: Image.new("RGB", (1, 1)),
], ids=["slanted", "upright", "ruled", "typed", "table", "blank", "tiny"])
def test_ordinary_pages_are_not_mistaken_for_it(page):
    assert turned_writing(page()) == 0


def test_lines_are_shown_upright_and_go_back_where_they_were():
    image, truth = crossed()
    boxes = {t: [PixelBox(x0=min(b.x0 for _, b in l), y0=min(b.y0 for _, b in l),
                          x1=max(b.x1 for _, b in l), y1=max(b.y1 for _, b in l)) for l in lines]
             for t, lines in truth.items()}
    across = [TranscribedLine(text=text_of(l), box=b.turned(-90, H, W), turned=90)
              for l, b in zip(truth[90], boxes[90])]
    upright = [TranscribedLine(text=text_of(l), box=b) for l, b in zip(truth[0], boxes[0])]
    before = [line.box for line in across]
    seen = {}
    for page, alike in each_way(image, [*across, *upright]):
        seen[alike[0].turned] = page.size
        assert [line.box for line in alike] == boxes[alike[0].turned]
        alike[0].box = PixelBox(x0=1, y0=2, x1=3, y1=5)  # moved on the page as it is shown
    assert seen == {0: (W, H), 90: (H, W)}
    assert [line.box for line in across[1:]] == before[1:]
    assert across[0].box == PixelBox(x0=2, y0=H - 3, x1=5, y1=H - 1)


# ---- reading it ------------------------------------------------------------- #
@pytest.mark.parametrize("mode", ["two_pass", "one_pass"])
@pytest.mark.parametrize("turned", [90, 270])
def test_both_ways_of_writing_are_read_and_placed(tmp_path, turned, mode):
    image, truth = crossed(turned)
    reader = Reader(image, truth)
    page = transcribe(reader, tmp_path, mode=mode)
    assert reader.asked == [
        (way, True) for way in (0, turned) for _ in range(2 if mode == "two_pass" else 1)
    ]
    assert min(on_target(page, truth).values()) >= 0.9
    # What was written on across comes after the page it was written on.
    assert (tmp_path / "out" / "letter.txt").read_text(encoding="utf-8").strip() == (
        "\n".join(map(text_of, truth[0])) + "\n\n" + "\n".join(map(text_of, truth[turned]))
    )


@pytest.mark.skipif(not tesseract_client.is_available(), reason="Tesseract not available")
def test_refining_with_tesseract_follows_the_direction_too(tmp_path):
    image, truth = crossed()
    plain = transcribe(Reader(image, truth), tmp_path / "plain")
    refined = transcribe(Reader(image, truth), tmp_path / "refined", refine_word_boxes=True)
    assert min(on_target(refined, truth).values()) >= 0.9
    # Something was refined among the lines written across, not only the others.
    changed = {a.turned for a, b in zip(refined.lines, plain.lines) if a.words != b.words}
    assert changed == {0, 90}


@pytest.mark.parametrize("mode", ["two_pass", "one_pass"])
def test_a_page_shown_upside_down_is_turned_over(tmp_path, monkeypatch, mode):
    image, truth = crossed(270)
    monkeypatch.setattr(pipeline, "turned_writing", lambda image: 90)  # a wrong guess
    reader = Reader(image, truth)
    page = transcribe(reader, tmp_path, mode=mode)
    assert min(on_target(page, truth).values()) >= 0.9
    assert reader.asked.count((90, True)) == 1  # no more is asked than whether it is


@pytest.mark.parametrize("mode", ["two_pass", "one_pass"])
def test_an_ordinary_page_is_read_once_and_a_false_alarm_changes_nothing(tmp_path, monkeypatch, mode):
    image, words = write(FIRST)
    reader = Reader(image, {0: words})
    page = transcribe(reader, tmp_path / "once", mode=mode)
    assert set(reader.asked) == {(0, False)}
    monkeypatch.setattr(pipeline, "turned_writing", lambda image: 90)
    reader = Reader(image, {0: words})
    again = transcribe(reader, tmp_path / "alarm", mode=mode)
    assert reader.asked[-1] == (90, True) and reader.asked.count((90, True)) == 1
    assert again.lines == page.lines and again.plain_text == page.plain_text


def test_a_page_that_lies_on_its_side_is_read(tmp_path):
    first, words = write(FIRST, (H, W))
    image = first.rotate(90, expand=True)
    page = transcribe(Reader(image, {90: words}), tmp_path)
    assert on_target(page, {90: words})[90] >= 0.9


def test_upright_lines_are_asked_for_again_when_none_is_admitted(tmp_path):
    image, truth = crossed()

    class Mistaken(Reader):
        def transcribe_text(self, png, mime="image/png", note=""):
            text = super().transcribe_text(png, mime, note)
            return "NONE" if note and self.asked[-1][0] == 0 else text

    page = transcribe(Mistaken(image, truth), tmp_path)
    assert min(on_target(page, truth).values()) >= 0.9


@pytest.mark.parametrize("mode", ["two_pass", "one_pass"])
def test_a_line_that_both_looks_report_is_kept_once(tmp_path, mode):
    image, truth = crossed()

    class Careless(Reader):
        """Also reports a line that crosses the ones it was asked for."""

        def transcribe_text(self, png, mime="image/png", note=""):
            text = super().transcribe_text(png, mime, note)
            return text if self.asked[-1][0] else text + "\n" + text_of(truth[90][8]).lower()

        def detect_lines(self, png, mime="image/png", note=""):
            lines = super().detect_lines(png, mime, note)
            stray = LineBox(text=text_of(truth[90][8]).lower(), box_2d=[200, 500, 940, 560])
            return lines if self.asked[-1][0] else [*lines, stray]

    page = transcribe(Careless(image, truth), tmp_path, mode=mode)
    assert min(on_target(page, truth).values()) >= 0.9  # and no other lines


def test_nothing_more_is_asked_once_cancelled(tmp_path):
    image, truth = crossed()
    reader = Reader(image, truth)
    image.save(tmp_path / "letter.png")
    result = process_file(tmp_path / "letter.png", reader, Settings(mode="two_pass"),
                          tmp_path / "out", should_cancel=lambda: len(reader.asked) == 3)
    assert reader.asked == [(0, True), (0, True), (90, True)]
    assert result.n_left == 1 and not result.names


def test_without_ink_to_go_by_words_are_shared_out_along_the_line():
    box = PixelBox(x0=10, y0=100, x1=40, y1=500)
    for turned, first in ((90, "lower"), (270, "upper")):
        [(_, a, _), (_, b, _)] = word_boxes_for_line(
            TranscribedLine(text="Yours truly", box=box, turned=turned))
        assert (a.x0, a.x1, b.x0, b.x1) == (10, 40, 10, 40)
        lower, upper = (a, b) if first == "lower" else (b, a)
        assert upper.y0 == 100 and upper.y1 <= lower.y0 and lower.y1 == 500


# ---- the files that come of it ---------------------------------------------- #
def test_hocr_keeps_the_direction_and_comes_back_the_same(letter):
    folder, page, _, truth = letter
    [again] = read_hocr((folder / "out" / "letter.hocr").read_bytes()).pages
    for line, back in zip(page.lines, again.lines, strict=True):
        assert (back.text, back.box, back.turned, back.new_block) == (
            line.text, line.box, line.turned, line.new_block)
        assert [w.box for w in back.words] == [b for _, b, _ in word_boxes_for_line(line)]
    assert on_target(again, truth) == on_target(page, truth)
    root = etree.parse(str(folder / "out" / "letter.hocr"))
    blocks = root.xpath('//*[@class="ocr_carea"]')
    lines = [block.xpath('.//*[@class="ocr_line"]/@title') for block in blocks]
    assert [len(titles) for titles in lines] == [len(FIRST), len(SECOND)]
    assert all("textangle" not in title and "baseline" in title for title in lines[0])
    assert all("textangle 90" in title and "baseline" not in title for title in lines[1])


def test_alto_gives_the_direction_of_each_block(letter):
    folder, page, _, _ = letter
    root = etree.parse(str(folder / "out" / "letter.alto.xml")).getroot()
    blocks = root.findall(".//{*}TextBlock")
    assert [block.get("ROTATION") for block in blocks] == [None, "90"]
    assert [len(block.findall("{*}TextLine")) for block in blocks] == [len(FIRST), len(SECOND)]


def test_words_in_the_pdf_run_along_their_writing(letter):
    folder, page, _, truth = letter
    with pymupdf.open(folder / "out" / "letter.pdf") as pdf:
        scale = page.width / pdf[0].rect.width
        found = [
            (span["text"].strip(), line["dir"], pymupdf.Rect(span["bbox"]) * scale)
            for block in pdf[0].get_text("dict")["blocks"]
            for line in block.get("lines", ())
            for span in line["spans"] if span["text"].strip()
        ]
        for text, way in ((FIRST, (1, 0)), (SECOND, (0, -1))):
            got = [word for spans, d, _ in found if d == pytest.approx(way) for word in spans.split()]
            assert sorted(got) == sorted(" ".join(text).split())
        # Searching the PDF marks the word where it is written.
        [hit] = [r * scale for r in pdf[0].search_for("Reasmers.")]
    true = next(b for line in truth[90] for w, b in line if w == "Reasmers.").turned(-90, H, W)
    assert true.x0 < (hit.x0 + hit.x1) / 2 < true.x1 and true.y0 < (hit.y0 + hit.y1) / 2 < true.y1


# ---- correcting it ---------------------------------------------------------- #
def _edit(page, image, n, **changes):
    """Save the page with line ``n`` changed, as the correction screen does."""
    lines = [LineEdit(**{k: line[k] for k in LineEdit.model_fields}) for line in page_view(page)["lines"]]
    lines[n] = lines[n].model_copy(update=changes)
    return apply_edits(page, image, lines)


def test_corrected_words_land_on_writing_that_runs_across(letter):
    _, page, image, truth = letter
    right = on_target(page, truth)
    n = len(FIRST) + 7  # "Captain Cockes Company, at Nicholas Reasmers."
    misread = _edit(page, image, n, text="Captain CockesCompany, at Nich olas Reasmers.")
    assert misread.lines[n].text != page.lines[n].text
    assert misread.lines[n].turned == 90 and misread.lines[n].box == page.lines[n].box
    corrected = _edit(misread, image, n, text=page.lines[n].text, checked=True)
    assert on_target(corrected, truth) == pytest.approx(right, abs=0.02)
    assert [l.words for l in corrected.lines[:n]] == [l.words for l in page.lines[:n]]


def test_a_line_can_be_turned_and_a_note_added(letter):
    _, page, image, truth = letter
    n = len(FIRST) + 3
    upright = _edit(page, image, n, turned=0)  # as if someone had drawn a new box for it
    assert upright.lines[n].turned == 0
    back = _edit(upright, image, n, turned=90)
    assert min(on_target(back, truth).values()) >= 0.9
    # A line that was left out, added by hand.
    without = page.model_copy(update={"lines": [l for l in page.lines if l is not page.lines[n]]})
    lines = [LineEdit(**{k: l[k] for k in LineEdit.model_fields}) for l in page_view(without)["lines"]]
    box = page.lines[n].box
    lines.insert(n, LineEdit(id=99, text=page.lines[n].text, box=(box.x0, box.y0, box.x1, box.y1), turned=90))
    added = apply_edits(without, image, lines)
    assert min(on_target(added, truth).values()) >= 0.9
