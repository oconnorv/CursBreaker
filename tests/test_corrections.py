"""Checking and correcting a finished transcription, or giving a page another text: the
correction screen's API, what ends up in the output files, and that a person's work isn't
lost on the way.

The page is drawn by the test (see ``test_ink``), so the true place of every word
is known.
"""

import errno
import io
import re
import time
import zipfile
from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from cursbreaker import jobs, server
from cursbreaker.hocr import read_hocr
from cursbreaker.models import (
    LineBox, OcrWord, PageResult, PixelBox, TokenUsage, TranscribedLine,
)
from cursbreaker.prompts import PROMPT_TRANSCRIBE
from cursbreaker.providers import Trouble
from cursbreaker.review import LineEdit, apply_edits, page_view
from test_ink import H, LETTER, W, draw

client = TestClient(server.app)
API_KEY = "AIza_test_dummy_key_ABCDEF"
NAME = "Letter #1, 100%.png"  # characters that mean something in a URL


class Reader:
    """Stands in for the AI service. Its second pass misreads a word of line 2 and
    also sees a page number, which the transcription leaves out."""

    def __init__(self, truth):
        self.model, self.usage_by_model, self.stopped_early = "reader", {}, False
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
    monkeypatch.setattr(jobs, "make_provider", lambda settings: Reader(letter[1]))
    client.post("/api/settings", json={"api_key": API_KEY, "mode": "two_pass"})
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


def _job():
    """The latest job, as the page sees it."""
    return client.get(f"/api/jobs/{client.get('/api/jobs').json()['jobs'][0]['id']}").json()


def _folder():
    """What is in the person's own folder for it: the text of each file by its name."""
    return {path.name: path.read_bytes() for path in Path(_job()["folder"]).iterdir()}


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

    page = client.get(result["html"]).text
    assert "a Bushel of Flour" in page and "Barrel" not in page
    assert "A person has checked 1 of its 17 lines." in page

    pdf = client.get(result["pdf"]).content
    with pymupdf.open(stream=pdf) as new, pymupdf.open(stream=before) as old:
        assert not new[0].search_for("Barrel")
        (hit,) = new[0].search_for("Bushel")
        hit *= pymupdf.Matrix(300 / 72, 300 / 72)  # from points to dots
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
    # It is called what the batch is called, not "download (3).zip".
    assert "Letter%20%231%2C%20100%25.zip" in zipped.headers["content-disposition"]
    with zipfile.ZipFile(io.BytesIO(zipped.content)) as z:
        assert len(z.namelist()) == 2
        assert all(b"Bushel" in z.read(name) for name in z.namelist())


def test_extra_lines_join_the_text_file_once_checked(result):
    assert "page 7" not in client.get(result["txt"]).text
    _correct(result, lambda lines: lines[-1].update(checked=True))
    assert client.get(result["txt"]).text.endswith("page 7")
    assert result["pages"][0]["doubts"] == 1 and _job()["results"][0]["pages"][0]["doubts"] == 0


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
    monkeypatch.setattr(jobs, "make_provider", lambda settings: Reader(letter[1]))
    client.post("/api/settings", json={"api_key": API_KEY, "mode": "two_pass"})
    staged = client.post("/api/upload", files={"files": ("typed.pdf", source)}).json()["files"]
    result = _finish(client.post("/api/process", json={
        "file_ids": [staged[0]["id"]], "skip_existing_text_overlay": True,
    }))["results"][0]
    _correct(result, _barrel_to_bushel)
    assert client.get(result["pdf"]).content == source
    assert "Bushel" in client.get(result["txt"]).text


# --- not losing anyone's work ---------------------------------------------- #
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
        patch.setattr(jobs, "write_outputs", full)
        answer = client.get(result["txt"] + "?probe=1")
        assert answer.status_code == 507 and "no space left" in answer.json()["detail"]
    assert "Bushel" in client.get(result["txt"]).text  # and it can be tried again


def test_corrections_reach_the_persons_folder_when_the_screen_is_closed(result):
    before = _folder()
    assert len(before) == 5 and not _job()["results"][0]["unsaved"]
    _correct(result, _barrel_to_bushel)
    assert _job()["results"][0]["unsaved"] and _folder() == before
    saved = client.post(f"/api/jobs/{_job()['id']}/save").json()
    assert not saved["results"][0]["unsaved"] and saved["folder_problem"] == ""
    now = _folder()
    assert set(now) == set(before)  # in place of the files that were there
    assert all(b"Bushel" in now[name] for name in now if not name.endswith(".pdf"))
    assert now["Letter #1, 100%.pdf"] == client.get(result["pdf"]).content


@pytest.mark.parametrize("crashed", [False, True])
def test_corrections_are_saved_when_the_program_ends_or_starts_again(result, crashed):
    _correct(result, _barrel_to_bushel)
    if not crashed:
        jobs.tidy_up()
        assert any(b"Bushel" in data for data in _folder().values())
    jobs.open_workspace()  # the next launch
    assert any(b"Bushel" in data for data in _folder().values())
    # The batch is still there too, to go on with it.
    job = _job()
    assert job["status"] == "done" and job["results"][0]["pages"][0]["checked"] == 1
    _correct(job["results"][0], lambda lines: lines[0].update(text="Letters, Orders", checked=True))
    text = client.get(job["results"][0]["txt"]).text
    assert text.startswith("Letters, Orders\n") and "Bushel" in text


def test_a_page_cannot_be_changed_while_its_file_is_being_read(result):
    (job,) = jobs.JOBS.values()
    job._in_work = list(job.files)
    url = result["pages"][0]["url"]
    for answer in (
        _correct(result, _barrel_to_bushel), client.post(f"{url}/again"),
        client.put(f"{url}/text", json={"text": "Mine"}), client.post(f"{url}/other"),
    ):
        assert answer.status_code == 409 and "is being read" in answer.json()["detail"]
    assert [line["text"] for line in _lines(result)] == [*LETTER, "page 7"]


def test_api_keys_are_not_written_into_the_workspace(result):
    _correct(result, _barrel_to_bushel)
    records = list(jobs.workspace().rglob("job.json"))
    assert len(records) == 1
    assert API_KEY not in records[0].read_text("utf-8")


# --- another text for a page ------------------------------------------------- #
class Stronger(Reader):
    """The other models of the service. They read a word as the first one didn't."""

    refuses: dict = {}  # what some of them raise
    asked: list = []

    def __init__(self, truth, settings):
        super().__init__(truth)
        self.model = settings.model

    def transcribe_text(self, image_png, mime="image/png", note=""):
        self.asked.append(self.model)
        self.usage_by_model[self.model] = TokenUsage(input=1000, output=1000, calls=1)
        if self.model in self.refuses:
            raise self.refuses[self.model]
        return "\n".join(LETTER).replace("Barrel", "Kettle")


@pytest.fixture
def stronger(result, letter, monkeypatch):
    """The letter has been read by the best-value model. Now the others can be asked."""
    monkeypatch.setattr(Stronger, "refuses", {})
    monkeypatch.setattr(Stronger, "asked", [])
    monkeypatch.setattr(jobs, "make_provider", lambda settings: Stronger(letter[1], settings))
    (job,) = jobs.JOBS.values()
    page = job.page(job.files[0].pages[0])
    page.read_by = "gemini-3.5-flash-lite"
    jobs.save_page(job.folder, page)
    return Stronger


def _url(result):
    return result["pages"][0]["url"]


def test_a_page_checked_completely_shows_how_well_its_model_read(result):
    def all_checked(lines):
        _barrel_to_bushel(lines)
        for line in lines:
            line["checked"] = True

    _correct(result, all_checked)
    measured = client.get("/api/models").json()["own_others"]["reader"]
    assert measured["pages"] == 1 and 90 < measured["words_right"] < 100


def test_a_page_that_came_out_badly_can_be_read_by_a_stronger_model(result, stronger):
    _correct(result, _barrel_to_bushel)
    about = client.get(f"{_url(result)}/again").json()
    assert about["ready"] and about["again"] and about["stronger"]
    assert about["model"] == "gemini-3.1-pro-preview"
    assert 0 < about["cost_low"] < about["cost_high"] < 0.2

    page = client.post(f"{_url(result)}/again").json()
    assert stronger.asked == ["gemini-3.1-pro-preview"]
    assert page["lines"][1]["text"] == "sent down a Kettle of Flour to"
    assert page["other"] == "earlier" and not any(line["checked"] for line in page["lines"])
    # Its words are on the ink like all others.
    assert all(len(line["words"]) == len(line["text"].split()) for line in page["lines"])

    job = _job()
    assert job["tokens"]["models"] == ["Gemini 3.1 Pro (preview)"] and job["tokens"]["cost"] > 0
    assert "Kettle" in client.get(result["txt"]).text
    hocr = client.get(result["hocr"]).text  # says who has read it
    assert re.search(r'name="ocr-system" content="[^"]*gemini-3\.1-pro-preview', hocr)


def test_no_text_of_a_page_is_lost_by_trying_another(result, stronger):
    _correct(result, _barrel_to_bushel)
    corrected = _lines(result)
    client.post(f"{_url(result)}/again")
    back = client.post(f"{_url(result)}/other").json()
    assert back["lines"] == corrected and back["other"] == "newer"
    assert "Bushel" in client.get(result["txt"]).text
    newer = client.post(f"{_url(result)}/other").json()
    assert newer["other"] == "earlier" and "Kettle" in newer["lines"][1]["text"]
    client.post("/api/jobs/%s/save" % _job()["id"])
    assert b"Kettle" in _folder()["Letter #1, 100%.txt"]


@pytest.mark.parametrize("kind", ["model", "tomorrow"])
def test_with_a_free_key_the_best_free_model_reads_it(result, stronger, kind):
    # Google's strongest model takes a key with billing. Nobody can tell beforehand.
    assert client.get(f"{_url(result)}/again").json()["or_free"] == "Gemini 4 Hydrogen"
    stronger.refuses = {"gemini-3.1-pro-preview": Trouble(kind, "Not with this key.")}
    page = client.post(f"{_url(result)}/again").json()
    assert stronger.asked == ["gemini-3.1-pro-preview", "gemini-4-hydrogen"]
    assert "Kettle" in page["lines"][1]["text"]


def test_if_reading_again_fails_the_page_stays_as_it_was(result, stronger):
    before = client.get(_url(result)).json()
    everyone = ("gemini-3.1-pro-preview", "gemini-4-hydrogen", "gemini-3.8-flash")
    stronger.refuses = dict.fromkeys(everyone, Trouble("tomorrow", "No more pages today."))
    answer = client.post(f"{_url(result)}/again")
    assert (answer.status_code, answer.json()["detail"]) == (502, "No more pages today.")
    assert tuple(stronger.asked) == everyone
    # Trouble that another model wouldn't get around isn't tried on all of them.
    stronger.asked.clear()
    stronger.refuses = {everyone[0]: Trouble("credit", "No credit left.")}
    assert client.post(f"{_url(result)}/again").json()["detail"] == "No credit left."
    assert stronger.asked == ["gemini-3.1-pro-preview"]
    assert client.get(_url(result)).json() == before


def test_a_blank_answer_does_not_replace_a_text(result, stronger, monkeypatch):
    monkeypatch.setattr(Stronger, "transcribe_text", lambda self, *a, **k: "")
    monkeypatch.setattr(Stronger, "detect_lines", lambda self, *a, **k: [])
    answer = client.post(f"{_url(result)}/again")
    assert answer.status_code == 502 and "found no writing" in answer.json()["detail"]
    assert _lines(result)[0]["text"] == LETTER[0]


def test_without_a_key_nobody_is_sent_into_a_dead_end(result, stronger):
    client.delete("/api/settings/api_key")
    assert client.get(f"{_url(result)}/again").json()["ready"] is False


def test_a_text_that_someone_has_typed_goes_on_the_ink(result, letter):
    typed = "\n".join(LETTER).replace("Barrel", "Basket")
    page = client.put(f"{_url(result)}/text", json={"text": f"```\n{typed}\n```"}).json()
    assert [line["text"] for line in page["lines"]] == typed.splitlines()  # no fence from a chat
    placed = [
        true.x0 <= (x0 + x1) / 2 <= true.x1 and true.y0 <= (y0 + y1) / 2 <= true.y1
        for line, words in zip(page["lines"], letter[1])
        for (x0, y0, x1, y1), (_, true) in zip(line["words"], words)
    ]
    assert len(placed) > 90 and sum(placed) / len(placed) > 0.95
    assert page["other"] == "earlier"
    assert "Basket" in client.get(result["txt"]).text
    for nothing in ("", " \n "):
        answer = client.put(f"{_url(result)}/text", json={"text": nothing})
        assert answer.status_code == 400 and "Type or paste" in answer.json()["detail"]


def test_a_batch_that_nobody_reads_gets_its_text_page_by_page(scan, monkeypatch):
    def no_service(settings):
        raise AssertionError("an AI service was asked")

    monkeypatch.setattr(jobs, "make_provider", no_service)
    client.post("/api/settings", json={"content_type": "own"})  # and no key
    staged = client.post("/api/upload", files=[
        ("files", (name, scan)) for name in ("one.png", "two.png")
    ]).json()["files"]
    first, second = _finish(client.post("/api/process", json={
        "file_ids": [f["id"] for f in staged],
    }))["results"]
    assert _job()["unfinished"] and _job()["with_text"] == 0 and _job()["folder"] == ""
    assert client.get(_url(first)).json()["lines"] == []
    client.put(f"{_url(first)}/text", json={"text": "\n".join(LETTER)})
    client.post(f"/api/jobs/{_job()['id']}/save")
    assert _job()["unfinished"] and _job()["with_text"] == 1
    assert sorted(_folder()) == ["one.alto.xml", "one.hocr", "one.html", "one.pdf", "one.txt"]
    client.put(f"{_url(second)}/text", json={"text": "\n".join(LETTER)})
    assert not _job()["unfinished"]


def test_a_chat_in_the_browser_is_asked_the_same_as_a_service():
    assert client.get("/api/question").json() == {"text": PROMPT_TRANSCRIBE}


# --- opening finished files to correct them later --------------------------- #
@pytest.mark.parametrize("kind", ["scan", "pdf"])
def test_finished_files_can_be_opened_and_corrected_later(result, scan, monkeypatch, kind):
    _correct(result, _barrel_to_bushel)
    hocr = client.get(result["hocr"]).content
    lines, text = _lines(result), client.get(result["txt"]).text
    source = ("Letter.PNG", scan) if kind == "scan" else ("Letter.pdf", client.get(result["pdf"]).content)

    def no_service(settings):
        raise AssertionError("opening finished files must not use an AI service")

    monkeypatch.setattr(jobs, "make_provider", no_service)
    client.delete("/api/settings/api_key")  # nor need a key
    again = _finish(_open(source, ("letter.hocr", hocr)))["results"][0]
    assert again["error"] is None
    client.post("/api/clear")
    assert not list(jobs.uploads().iterdir())  # the copies aren't needed any more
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
    assert not list(jobs.uploads().glob("*/a.*"))  # nothing left behind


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


def test_a_page_that_could_not_be_read_says_why_until_it_has_a_text():
    page = _page()
    page.problem = "The service was too busy."
    assert page_view(page)["problem"] == "The service was too busy."
    image = Image.new("L", (400, 300), "white")
    edited = apply_edits(page, image, [LineEdit(id=1, text="Mine", box=(10, 10, 100, 40))])
    assert page_view(edited)["problem"] == ""


def test_a_second_reading_that_only_differs_in_punctuation_is_not_shown():
    page = _page(_line(1, "To Captain Ashby,", second_reading="to captain Ashby"),
                 _line(2, "To Captain Ashby,", second_reading="To Captain Ashley"))
    same, other = page_view(page)["lines"]
    assert same["second_reading"] == []
    assert other["second_reading"] == [("To", False), ("Captain", False), ("Ashley", True)]
