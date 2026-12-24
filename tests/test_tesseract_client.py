import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont

from cursbreaker import tesseract_client
from cursbreaker.models import PixelBox, TranscribedLine

ROOT = Path(__file__).resolve().parents[1]
LINES = ("Hello world", "Second line here")


@pytest.fixture
def engine():
    if not tesseract_client.is_available():
        pytest.skip("no Tesseract for this computer")


def _printed_page(size=(800, 200), lines=LINES, x=30, y=30):
    img = Image.new("RGB", size, "white")
    _print(img, x, y, lines)
    return img


def _print(img, x, y, lines, size=36, step=60):
    font = ImageFont.truetype(str(ROOT / "src/cursbreaker/fonts/DejaVuSans.ttf"), size)
    for n, line in enumerate(lines):
        ImageDraw.Draw(img).text((x, y + n * step), line, fill="black", font=font)


# --- the engine and its languages ------------------------------------------ #

def test_status_says_what_it_can_read(engine):
    """Everything comes with the app: nothing was installed or set for this test."""
    st = tesseract_client.status()
    assert st.installed and not st.error
    assert st.version[0].isdigit()
    assert st.languages == ["eng"]


def test_without_the_engine_the_error_says_what_to_do(monkeypatch):
    monkeypatch.setitem(sys.modules, "tesserocr", None)
    assert not tesseract_client.is_available()
    with pytest.raises(RuntimeError, match="Install CursBreaker again"):
        tesseract_client.require_available()


@pytest.mark.parametrize("system, release, machine, reason", [
    ("darwin", "23.6.0", "arm64", "macOS 15"),
    ("darwin", "24.1.0", "arm64", "Install CursBreaker again"),
    ("win32", "11", "ARM64", "ARM64"),
    ("win32", "11", "AMD64", "Install CursBreaker again"),
    ("linux", "6.8.0-1028-aws", "x86_64", "Install CursBreaker again"),
])
def test_where_there_is_no_engine_the_error_names_the_reason(monkeypatch, system, release, machine, reason):
    """The same computers as in pyproject.toml. Installing again doesn't help there."""
    monkeypatch.setitem(sys.modules, "tesserocr", None)
    monkeypatch.setattr(sys, "platform", system)
    monkeypatch.setattr(tesseract_client.platform, "release", lambda: release)
    monkeypatch.setattr(tesseract_client.platform, "machine", lambda: machine)
    assert reason in tesseract_client.status().error


def test_people_can_add_languages(engine):
    """A second language is made from the English data, under another name."""
    folder = tesseract_client.languages_dir()
    folder.mkdir(parents=True)
    ours = ROOT / "src/cursbreaker/tessdata/eng.traineddata"
    shutil.copy(ours, folder / "xyz.traineddata")
    shutil.copy(ours, folder / "osd.traineddata")  # not a language
    assert tesseract_client.status().languages == ["eng", "xyz"]
    page = _printed_page()
    expected = [line.text for line in tesseract_client.transcribe_page(page)]
    # The second one needs data from two folders at once.
    for lang in ("xyz", "eng+xyz", " eng + xyz ", ""):
        assert [line.text for line in tesseract_client.transcribe_page(page, lang=lang)] == expected


def test_a_missing_language_is_named(engine):
    with pytest.raises(RuntimeError) as e:
        tesseract_client.transcribe_page(_printed_page(), lang="eng+fra")
    assert "fra.traineddata" in str(e.value) and "eng.traineddata" not in str(e.value)
    assert str(tesseract_client.languages_dir()) in str(e.value)


def test_a_damaged_language_file_is_named(engine):
    folder = tesseract_client.languages_dir()
    folder.mkdir(parents=True)
    (folder / "bad.traineddata").write_bytes(b"not what it should be")
    with pytest.raises(RuntimeError, match="bad") as e:
        tesseract_client.transcribe_page(_printed_page(), lang="bad")
    assert str(folder) in str(e.value)
    # And it can go on in another language.
    assert tesseract_client.transcribe_page(_printed_page())


# --- reading --------------------------------------------------------------- #

def test_transcribe_page_returns_real_word_boxes(engine):
    lines = tesseract_client.transcribe_page(_printed_page())
    assert [line.text for line in lines] == list(LINES)
    for line in lines:
        assert " ".join(w.text for w in line.words) == line.text
        for w in line.words:
            assert line.box.x0 <= w.box.x0 < w.box.x1 <= line.box.x1
            assert line.box.y0 <= w.box.y0 < w.box.y1 <= line.box.y1
            assert 0 <= w.confidence <= 100
    # The words are where they were drawn: the first line at 30, the second 60 below.
    assert all(abs(line.box.x0 - 30) < 8 for line in lines)
    assert 52 <= lines[1].box.y0 - lines[0].box.y0 <= 68


def test_transcribe_region_offsets_coordinates(engine):
    img = _printed_page()
    whole = tesseract_client.transcribe_region(img)[0]
    piece = tesseract_client.transcribe_region(img.crop((20, 20, 500, 85)), offset=(20, 20))[0]
    assert piece.text == whole.text
    for corner in ("x0", "y0", "x1", "y1"):
        assert abs(getattr(piece.box, corner) - getattr(whole.box, corner)) <= 3


@pytest.mark.parametrize("mode", ["1", "L", "P", "LA", "RGBA", "CMYK"])
def test_any_kind_of_image(engine, mode):
    lines = tesseract_client.transcribe_page(_printed_page().convert(mode))
    assert [line.text for line in lines] == list(LINES)


def test_an_empty_page(engine):
    assert tesseract_client.transcribe_page(Image.new("RGB", (600, 800), "white")) == []


def test_a_page_too_large_for_the_engine_is_explained(engine):
    with pytest.raises(RuntimeError, match="40000 by 30 pixels"):
        tesseract_client.transcribe_page(Image.new("L", (40000, 30), 255))


LEFT = """The county fair opened on
Monday morning with a parade
through the center of town.
Nearly every farm had sent its
best cattle, and the judges
were busy until late in the
evening. Prizes were given
for corn, cotton and quilts.
The weather stayed fine all
week and the crowds were
larger than in any other year
since the war. Visitors came
by train from as far away as
Raleigh and Charleston.""".split("\n")
RIGHT = """A meeting of the library
board was held at the home of
the president on Friday. The
members voted to buy three
hundred new books for the
children of the mill villages.
A wagon will carry them from
door to door twice a month.
Money for the horse is still
wanted, and gifts may be left
at the bank. The next meeting
will be in the new building
on Trade Street, which is to
open before Christmas.""".split("\n")


def _two_columns():
    page = Image.new("RGB", (1500, 1000), "white")
    _print(page, 60, 80, LEFT, size=32, step=58)
    _print(page, 800, 80, RIGHT, size=32, step=58)
    return page


def test_columns_are_read_one_after_the_other(engine):
    lines = tesseract_client.transcribe_page(_two_columns())
    assert [line.text for line in lines] == LEFT + RIGHT
    # The second column is a block of its own, and it is where it was drawn.
    assert [i for i, line in enumerate(lines) if line.new_block] == [len(LEFT)]
    assert [i for i, line in enumerate(lines) if line.new_paragraph] == [len(LEFT)]
    assert all(line.box.x1 < 760 for line in lines[:14])
    assert all(line.box.x0 >= 795 for line in lines[14:])


def test_a_surprise_while_looking_for_columns_loses_no_text(engine, monkeypatch, caplog):
    def surprise(image):
        raise IndexError("oh")

    monkeypatch.setattr(tesseract_client, "find_zones", surprise)
    assert [line.text for line in tesseract_client.transcribe_page(_printed_page())] == list(LINES)
    assert "columns" in caplog.text


def test_reading_in_several_threads(engine):
    pages = [_printed_page(lines=(f"Page number {n}", *LINES), size=(800, 260)) for n in range(1, 9)]
    alone = [tesseract_client.transcribe_page(page) for page in pages]
    with ThreadPoolExecutor(8) as pool:
        together = list(pool.map(tesseract_client.transcribe_page, pages))
    assert together == alone
    assert [lines[0].text for lines in alone] == [f"Page number {n}" for n in range(1, 9)]


def test_words_keep_the_order_tesseract_gives_them():
    """In Hebrew the first word of a line is the one furthest to the right."""
    row = "5\t1\t1\t1\t1\t{}\t{}\t10\t80\t30\t{}\t{}"
    table = "\n".join([
        "1\t1\t0\t0\t0\t0\t0\t0\t500\t50\t-1\t",
        "4\t1\t1\t1\t1\t0\t20\t10\t400\t30\t-1\t",
        row.format(1, 320, "91.7", "שלום"), row.format(2, 200, "88", "עולם"), row.format(3, 20, "95", " "),
        "5\t1\t1\t1\t2\t1\t5\t60\t40\t30\t30.2\tnext", "",
    ])
    lines = tesseract_client._lines(table, (1000, 100))
    assert [line.text for line in lines] == ["שלום עולם", "next"]
    assert lines[0].box == PixelBox(x0=1200, y0=110, x1=1400, y1=140)
    assert [w.confidence for w in lines[0].words] == [91, 88] and lines[0].confidence == 90


def test_transcribed_line_words_field_is_optional():
    # Existing call sites that don't pass `words` must keep working.
    line = TranscribedLine(text="hi", box=PixelBox(x0=0, y0=0, x1=10, y1=10))
    assert line.words is None
