"""Checking and correcting a finished transcription: the correction screen's API,
what ends up in the output files, and that a person's work isn't lost on the way.

The page is drawn by the test (see ``test_ink``), so the true place of every word
is known.
"""

import errno
import io
import re
import time
import zipfile

import pymupdf
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from cursbreaker import server
from cursbreaker.hocr import read_hocr
from cursbreaker.models import LineBox, OcrWord, PageResult, PixelBox, TokenUsage, TranscribedLine
from cursbreaker.review import LineEdit, apply_edits, page_view
from test_ink import H, LETTER, W, draw

client = TestClient(server.app)
API_KEY = "AIza_test_dummy_key_ABCDEF"
NAME = "Letter #1, 100%.png"  # characters that mean something in a URL


class Reader:
    """Stands in for the AI service. Its second pass misreads a word of line 2 and
    also sees a page number, which the transcription leaves out."""

    def __init__(self, truth):
        self.usage, self.stopped_early = TokenUsage(), False
        self.boxes = [
            LineBox(text=text, box_2d=[
                round(1000 * min(b.y0 for _, b in words) / H), round(1000 * words[0][1].x0 / W),
                round(1000 * max(b.y1 for _, b in words) / H), round(1000 * words[-1][1].x1 / W),
            ])
            for text, words in zip(LETTER, truth)
        ]
        self.boxes[1].text = "sent down a Bannel of Flour to"
        self.boxes.append(LineBox(text="page 7", box_2d=[930, 850, 950, 930]))

    def transcribe_text(self, image_png, mime="image/png", note=""):
        return "\n".join(LETTER)

    def detect_lines(self, image_png, mime="image/png", note=""):
        return self.boxes


@pytest.fixture(autouse=True)
def workspace(tmp_path, monkeypatch):
    """A workspace of the test's own, as a fresh launch would have."""
    _launch(monkeypatch, tmp_path / "cursbreaker_first")


def _launch(monkeypatch, base):
    for folder in ("jobs", "stage"):
        (base / folder).mkdir(parents=True)
    monkeypatch.setattr(server, "_BASE", base)
    monkeypatch.setattr(server, "JOBS_DIR", base / "jobs")
    monkeypatch.setattr(server, "STAGE_DIR", base / "stage")
    monkeypatch.setattr(server, "JOBS", {})
    monkeypatch.setattr(server, "_RESTORED", [])


@pytest.fixture
def letter():
    """The drawn page and, for every line, the words with their true boxes."""
    image, truth = draw()
    corners = ("x0", "y0", "x1", "y1")
    return image, [[(w, PixelBox(**dict(zip(corners, b)))) for w, b in line] for line in truth]


@pytest.fixture
def scan(letter):
    out = io.BytesIO()
    letter[0].save(out, "PNG")
    return out.getvalue()


@pytest.fixture
def result(letter, scan, monkeypatch):
    """The result of transcribing the letter."""
    monkeypatch.setattr(server, "make_provider", lambda settings: Reader(letter[1]))
    client.post("/api/settings", json={"api_key": API_KEY})
    staged = client.post("/api/upload", files={"files": (NAME, scan)}).json()["files"]
    started = client.post("/api/process", json={"file_ids": [staged[0]["id"]]})
    return _finish(started)["results"][0]


def _finish(started):
    assert started.status_code == 200, started.text
    for _ in range(400):
        job = client.get(f"/api/jobs/{started.json()['job_id']}").json()
        if job["status"] != "running":
            assert job["status"] == "done", job
            return job
        time.sleep(0.05)
    raise AssertionError("job did not finish in time")


def _open(*files):
    return client.post("/api/open", files=[("files", f) for f in files])


def _lines(result, page=0):
    return client.get(result["pages"][page]["url"]).json()["lines"]


def _correct(result, change, page=0):
    """Fetch a page, let ``change`` edit its list of lines, and save it."""
    lines = _lines(result, page)
    change(lines)
    sent = [{k: line[k] for k in ("id", "text", "box", "checked")} for line in lines]
    return client.put(result["pages"][page]["url"], json={"lines": sent})


def _barrel_to_bushel(lines):
    lines[1].update(text=lines[1]["text"].replace("Barrel", "Bushel"), checked=True)


def _state():
    """The latest job's first result, as the page sees it."""
    job_id = client.get("/api/session").json()["job_id"]
    return client.get(f"/api/jobs/{job_id}").json()["results"][0]


# --- what the screen shows ------------------------------------------------ #
def test_the_screen_gets_every_line_with_its_place_and_words(result, letter):
    lines = _lines(result)
    assert [line["text"] for line in lines] == [*LETTER, "page 7"]
    for line, words in zip(lines, letter[1]):
        assert len(line["words"]) == len(words)
        for (x0, y0, x1, y1), (_, true) in zip(line["words"], words):
            assert true.x0 <= (x0 + x1) / 2 <= true.x1 and true.y0 <= (y0 + y1) / 2 <= true.y1
    assert not any(line["checked"] for line in lines)


def test_the_screen_says_what_needs_a_look(result):
    lines = _lines(result)
    # Where the two passes read a word differently, the other reading is on offer.
    assert ["Bannel", True] in lines[1]["second_reading"]
    assert ["Flour", False] in lines[1]["second_reading"]
    assert not lines[0]["second_reading"]
    # Only one pass saw the page number, so the text file leaves it out for now.
    assert [line["doubt"] for line in lines] == [""] * len(LETTER) + ["extra"]
    assert result["pages"][0] | {"lines": 17, "checked": 0, "doubts": 1} == result["pages"][0]


def test_the_scan_is_sent_at_a_size_a_screen_can_use(result, monkeypatch):
    monkeypatch.setattr(server, "_SCREEN_SIZE", 300)
    image = client.get(result["pages"][0]["url"] + "/image")
    assert max(Image.open(io.BytesIO(image.content)).size) == 300


def test_unknown_pages_are_404(result):
    url = result["pages"][0]["url"]
    job = url.split("/")[3]
    for bad in (url.replace(job, "nope"), f"/api/pages/{job}/nope.png",
                f"/api/pages/{job}/..%2f..%2fsettings.json"):
        assert client.get(bad).status_code == 404
        assert client.get(bad + "/image").status_code == 404
        assert client.put(bad, json={"lines": []}).status_code == 404


# --- what a correction changes --------------------------------------------- #
def test_a_correction_reaches_every_output_file(result, letter):
    before = client.get(result["pdf"]).content
    assert _correct(result, _barrel_to_bushel).status_code == 200

    text = client.get(result["txt"]).text
    assert "a Bushel of Flour" in text and "Barrel" not in text

    hocr = read_hocr(client.get(result["hocr"]).content).pages[0]
    assert hocr.lines[1].text == "sent down a Bushel of Flour to"
    assert [line.checked for line in hocr.lines] == [False, True] + [False] * 15

    alto = client.get(result["alto"]).text
    assert 'CONTENT="Bushel"' in alto and "Barrel" not in alto
    assert alto.count('CS="true"') == 1

    pdf = client.get(result["pdf"]).content
    with pymupdf.open(stream=pdf) as new, pymupdf.open(stream=before) as old:
        assert not new[0].search_for("Barrel")
        (hit,) = new[0].search_for("Bushel")
        true = dict(letter[1][1])["Barrel"]
        # The corrected word is found where the word is written.
        assert true.x0 <= (hit.x0 + hit.x1) / 2 <= true.x1
        assert true.y0 <= (hit.y0 + hit.y1) / 2 <= true.y1
        # Nothing about the page itself has changed.
        assert new[0].get_pixmap().samples == old[0].get_pixmap().samples


def test_the_zip_has_the_corrections_too(result):
    _correct(result, _barrel_to_bushel)
    job = result["txt"].split("/")[3]
    zipped = client.get(f"/api/download/{job}.zip?types=txt,hocr")
    with zipfile.ZipFile(io.BytesIO(zipped.content)) as z:
        assert len(z.namelist()) == 2
        assert all(b"Bushel" in z.read(name) for name in z.namelist())


def test_extra_lines_join_the_text_file_once_checked(result):
    assert "page 7" not in client.get(result["txt"]).text
    _correct(result, lambda lines: lines[-1].update(checked=True))
    assert client.get(result["txt"]).text.endswith("page 7")
    assert result["pages"][0]["doubts"] == 1 and _state()["pages"][0]["doubts"] == 0


def test_emptied_lines_are_left_out_of_every_file(result):
    _correct(result, lambda lines: lines[0].update(text="  "))
    assert "October 1755" not in client.get(result["txt"]).text
    assert len(read_hocr(client.get(result["hocr"]).content).pages[0].lines) == 16
    assert "1755" not in client.get(result["alto"]).text
    with pymupdf.open(stream=client.get(result["pdf"]).content) as pdf:
        assert "1755" not in pdf[0].get_text()
    assert _lines(result)[0]["text"] == LETTER[1]


def test_a_pdf_that_kept_its_own_text_is_left_alone(letter, monkeypatch):
    source = pymupdf.open()
    source.new_page().insert_text((72, 72), "Typed, and searchable already.\n" * 9)
    source = source.tobytes()
    monkeypatch.setattr(server, "make_provider", lambda settings: Reader(letter[1]))
    client.post("/api/settings", json={"api_key": API_KEY})
    staged = client.post("/api/upload", files={"files": ("typed.pdf", source)}).json()["files"]
    result = _finish(client.post("/api/process", json={
        "file_ids": [staged[0]["id"]], "skip_existing_text_overlay": True,
    }))["results"][0]
    _correct(result, _barrel_to_bushel)
    assert client.get(result["pdf"]).content == source
    assert "Bushel" in client.get(result["txt"]).text


# --- not losing anyone's work ---------------------------------------------- #
def test_only_a_real_download_counts_as_downloaded(result):
    assert not _state()["undownloaded"]
    _correct(result, _barrel_to_bushel)
    assert _state()["undownloaded"]
    assert client.get(result["txt"] + "?probe=1").json() == {"ok": True}
    assert _state()["undownloaded"]  # that only got the file ready
    client.get(result["txt"])
    assert not _state()["undownloaded"]


def test_a_full_disk_keeps_what_was_saved_before(result, monkeypatch):
    _correct(result, _barrel_to_bushel)
    before = _lines(result)

    def full(*args):
        raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr("os.replace", full)
        answer = _correct(result, lambda lines: lines[2].update(text="lost"))
        assert answer.status_code == 507 and "Not saved" in answer.json()["detail"]
    assert _lines(result) == before


def test_a_file_that_cannot_be_written_is_reported_before_the_download(result, monkeypatch):
    _correct(result, _barrel_to_bushel)

    def full(*args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(server, "write_outputs", full)
        answer = client.get(result["txt"] + "?probe=1")
        assert answer.status_code == 507 and "no space left" in answer.json()["detail"]
    assert "Bushel" in client.get(result["txt"]).text  # and it can be tried again


@pytest.mark.parametrize("crashed", [False, True])
def test_undownloaded_corrections_come_back_after_a_restart(
    result, monkeypatch, tmp_path, crashed
):
    _correct(result, _barrel_to_bushel)
    first = server._BASE
    if not crashed:
        server._cleanup_workspace()
    _launch(monkeypatch, tmp_path / "cursbreaker_second")
    server.sweep_stale_workspaces()

    job_id = client.get("/api/session").json()["job_id"]
    job = client.get(f"/api/jobs/{job_id}").json()
    assert job["restored"] and job["status"] == "done"
    back = job["results"][0]
    assert back["undownloaded"] and back["pages"][0]["checked"] == 1
    assert not (first / "stage").exists()  # the scans themselves aren't needed for it
    # They can be corrected further, and downloaded.
    _correct(back, lambda lines: lines[0].update(text="Letters and Orders", checked=True))
    text = client.get(back["txt"]).text
    assert text.startswith("Letters and Orders\n") and "Bushel" in text
    # Now that they are, nothing has to be kept.
    server._cleanup_workspace()
    assert not first.exists() and not server._BASE.exists()


def test_nothing_comes_back_when_there_is_nothing_to_lose(result, monkeypatch, tmp_path):
    _correct(result, _barrel_to_bushel)
    client.get(result["txt"])
    first = server._BASE
    _launch(monkeypatch, tmp_path / "cursbreaker_second")
    server.sweep_stale_workspaces()
    assert not first.exists()
    assert client.get("/api/session").json() == {"job_id": None}


def test_api_keys_are_not_written_into_the_workspace(result):
    _correct(result, _barrel_to_bushel)
    records = list(server._BASE.rglob("job.json"))
    assert len(records) == 1
    assert API_KEY not in records[0].read_text("utf-8")


# --- opening finished files to correct them later --------------------------- #
@pytest.mark.parametrize("kind", ["scan", "pdf"])
def test_finished_files_can_be_opened_and_corrected_later(result, scan, monkeypatch, kind):
    _correct(result, _barrel_to_bushel)
    hocr = client.get(result["hocr"]).content
    lines, text = _lines(result), client.get(result["txt"]).text
    source = ("Letter.PNG", scan) if kind == "scan" else ("Letter.pdf", client.get(result["pdf"]).content)

    def no_service(settings):
        raise AssertionError("opening finished files must not use an AI service")

    monkeypatch.setattr(server, "make_provider", no_service)
    client.delete("/api/settings/api-key")  # nor need a key
    again = _finish(_open(source, ("letter.hocr", hocr)))["results"][0]
    assert again["error"] is None
    assert not list(server.STAGE_DIR.rglob("[Ll]etter.*"))  # the copies are gone already
    reopened = _lines(again)
    for key in ("text", "box", "words", "checked", "doubt"):
        assert [line[key] for line in reopened] == [line[key] for line in lines]
    assert client.get(again["txt"]).text == text

    _correct(again, lambda lines: lines[2].update(text="Winchester, and", checked=True))
    pdf = client.get(again["pdf"]).content
    with pymupdf.open(stream=pdf) as doc:
        found = " ".join(doc[0].get_text().split())
    assert "Bushel" in found and "Winchester, and of Flour" in found
    assert found.count("Letters Orders") == 1  # one text layer, not a second on top


def test_older_files_are_placed_on_the_ink_when_opened(letter, scan):
    """Earlier versions divided a line evenly over its words."""
    page = PageResult(image_name="x.png", width=W, height=H, plain_text="", lines=[
        TranscribedLine(text=text, box=PixelBox(
            x0=words[0][1].x0, y0=words[0][1].y0 - 9, x1=words[-1][1].x1, y1=words[0][1].y1 - 5,
        ))
        for text, words in zip(LETTER, letter[1])
    ])
    from cursbreaker.hocr import build_hocr

    old = build_hocr([page], ocr_system="CursBreaker (handwriting/two_pass)")
    opened = _finish(_open(("a.png", scan), ("a.hocr", old)))["results"][0]
    for line, words in zip(_lines(opened), letter[1]):
        for (x0, _, x1, _), (_, true) in zip(line["words"], words):
            assert true.x0 <= (x0 + x1) / 2 <= true.x1


def test_files_without_their_other_half_are_reported(result, scan):
    hocr = client.get(result["hocr"]).content
    answer = _open(("a.png", scan), ("a.hocr", hocr), ("b.png", scan), ("c.hocr", hocr))
    assert answer.json()["left_out"] == ["b.png", "c.hocr"]
    assert [r["source_name"] for r in _finish(answer)["results"]] == ["a.png"]


def test_a_scan_is_preferred_to_the_pdf_made_from_it(result, scan):
    pdf = client.get(result["pdf"]).content
    hocr = client.get(result["hocr"]).content
    for order in ((("a.pdf", pdf), ("a.png", scan)), (("a.png", scan), ("a.pdf", pdf))):
        answer = _open(*order, ("a.hocr", hocr))
        assert answer.json()["left_out"] == []
        assert _finish(answer)["results"][0]["source_name"] == "a.png"


def test_opening_the_wrong_files_explains_itself(result, scan):
    hocr = client.get(result["hocr"]).content
    for files, message in [
        ([("a.png", scan)], "together with its .hocr file"),
        ([("a.png", scan), ("b.hocr", hocr)], "same name"),
        ([("a.png", scan), ("a.hocr", b"%PDF-1.7 not hOCR")], "a.hocr can't be opened"),
        ([("a.png", scan), ("a.hocr", b"")], "a.hocr can't be opened"),
    ]:
        answer = _open(*files)
        assert answer.status_code == 400 and message in answer.json()["detail"]
    assert not list(server.STAGE_DIR.glob("*/a.*"))  # nothing left behind


def test_a_scan_that_does_not_fit_its_text_is_refused(result, scan):
    hocr = client.get(result["hocr"]).content
    out = io.BytesIO()
    Image.new("L", (H, W), "white").save(out, "PNG")
    for files, message in [
        ([("a.png", out.getvalue()), ("a.hocr", hocr)], "different shape"),
        ([("a.png", scan), ("a.hocr", re.sub(
            rb"(<div class=\"ocr_page\".*</div>)", rb"\1\1", hocr, flags=re.S))], "Do they belong together"),
    ]:
        error = _finish(_open(*files))["results"][0]["error"]
        assert message in error


def test_a_scan_of_another_size_still_fits(result, letter, scan):
    """The same scan, saved at half the size it had when it was transcribed."""
    out = io.BytesIO()
    letter[0].resize((W // 2, H // 2)).save(out, "PNG")
    hocr = client.get(result["hocr"]).content
    page = client.get(_finish(_open(("a.png", out.getvalue()), ("a.hocr", hocr)))
                      ["results"][0]["pages"][0]["url"]).json()
    assert (page["width"], page["height"]) == (W // 2, H // 2)
    for line, words in zip(page["lines"], letter[1]):
        for (x0, _, x1, _), (_, true) in zip(line["words"], words):
            assert true.x0 <= x0 + x1 <= true.x1


# --- putting edits into a page ---------------------------------------------- #
def _page(*lines):
    return PageResult(image_name="p.png", width=W, height=H, lines=list(lines), plain_text="")


def _line(number, text="two words", **extra):
    y = 100 * number
    box = PixelBox(x0=50, y0=y, x1=250, y1=y + 40)
    words = [
        OcrWord(text=w, box=PixelBox(x0=50 + 110 * i, y0=y, x1=140 + 110 * i, y1=y + 40), confidence=95)
        for i, w in enumerate(text.split())
    ]
    return TranscribedLine(id=number, text=text, box=box, words=words, **extra)


def _edit(line, **changes):
    b = line.box
    return LineEdit(**{"id": line.id, "text": line.text, "box": (b.x0, b.y0, b.x1, b.y1),
                       "checked": line.checked, **changes})


BLANK = Image.new("L", (W, H), 255)


def test_checking_a_line_leaves_its_words_where_they_are():
    line = _line(1)
    page = apply_edits(_page(line), BLANK, [_edit(line, checked=True)])
    assert page.lines[0].checked
    assert page.lines[0].words == line.words


def test_lines_can_be_added_moved_and_removed():
    first, second = _line(1, "first line"), _line(2, "second line", position_estimated=True)
    page = apply_edits(_page(first, second), BLANK, [
        _edit(second, box=(300, 210, 500, 260)),
        LineEdit(id=3, text="added below", box=(40, 400, 300, 450), checked=True),
    ])
    assert [line.text for line in page.lines] == ["second line", "added below"]
    assert page.lines[0].box == PixelBox(x0=300, y0=210, x1=500, y1=260)
    assert not page.lines[0].position_estimated  # a person has drawn it now
    assert page.plain_text == "second line\nadded below"
    for line in page_view(page)["lines"]:
        x0, y0, x1, y1 = line["box"]
        assert len(line["words"]) == 2
        assert all(x0 <= w[0] < w[2] <= x1 and y0 <= w[1] < w[3] <= y1 for w in line["words"])


def test_edits_are_kept_on_the_page_and_on_one_line():
    line = _line(1)
    page = apply_edits(_page(line), BLANK, [
        _edit(line, text="pasted\nfrom elsewhere ", box=(-40, 90, 5000, 95)),
    ])
    assert page.lines[0].text == "pasted from elsewhere"
    box = page.lines[0].box
    assert 0 <= box.x0 < box.x1 <= W and 0 <= box.y0 < box.y1 <= H


def test_a_second_reading_that_only_differs_in_punctuation_is_not_shown():
    page = _page(_line(1, "To Captain Ashby,", second_reading="to captain Ashby"),
                 _line(2, "To Captain Ashby,", second_reading="To Captain Ashley"))
    same, other = page_view(page)["lines"]
    assert same["second_reading"] == []
    assert other["second_reading"] == [("To", False), ("Captain", False), ("Ashley", True)]
