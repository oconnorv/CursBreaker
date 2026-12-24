"""A batch from start to finish when things don't go smoothly: the connection fails, the
credit runs out, the program is closed, the power goes. The rule is that no page that
was read is ever lost, or read a second time.
"""

import errno
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from cursbreaker import jobs, pipeline, server
from cursbreaker.config import Settings, load_settings, save_settings
from cursbreaker.gemini_client import MockProvider
from cursbreaker.models import TokenUsage
from cursbreaker.pipeline import Patient
from cursbreaker.pricing import ON_PLAN
from cursbreaker.providers import Trouble

client = TestClient(server.app)


class Service(MockProvider):
    """Reads pages until it has done ``until`` of them. After that it always raises
    ``trouble``."""

    def __init__(self, until=1000, trouble=None, model="gemini-3.5-flash-lite"):
        super().__init__()
        self.until, self.trouble, self.model, self.read = until, trouble, model, 0

    def transcribe_with_boxes(self, *a, **k):
        if self.read >= self.until:
            raise self.trouble
        self.read += 1
        self.usage_by_model.setdefault(self.model, TokenUsage()).add(input=1000, output=100)
        return super().transcribe_with_boxes(*a, **k)


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    """No waiting for small hiccups, and a key, so that jobs can begin."""
    monkeypatch.setattr(Patient, "sleep", lambda self, seconds: None)
    save_settings(Settings(api_key="AIza-first-key"))


@pytest.fixture
def services(monkeypatch):
    """The services that jobs get, one after the other. The last one stays."""
    queue = []

    def next_service(settings):
        service = queue.pop(0) if len(queue) > 1 else queue[0]
        service.key = settings.resolved_api_key()
        return service

    monkeypatch.setattr(jobs, "make_provider", next_service)
    return queue


@pytest.fixture
def ledger(tmp_path):
    """Four pages."""
    doc = pymupdf.open()
    for _ in range(4):
        doc.new_page(width=300, height=400)
    path = tmp_path / "ledger.pdf"
    doc.save(path)
    return path


def _begin(*paths, **settings):
    now = load_settings()
    for name, value in settings.items():
        setattr(now, name, value)
    return jobs.new_job(list(paths), now)


def _until(job, *statuses):
    for _ in range(3000):
        if job.status in statuses:
            return job.public()
        time.sleep(0.02)
    raise AssertionError(f"still {job.status}: {job.public()}")


def _texts(job):
    """How many pages of each text file in the person's folder have text."""
    return {
        path.name: path.read_text("utf-8").count("mock transcription")
        for path in Path(job.results_folder).glob("*.txt")
    }


# --- what it has cost ------------------------------------------------------- #
def test_what_a_plan_has_paid_for_is_not_charged_again():
    used = TokenUsage(input=1_000_000, output=100_000, calls=9)
    paid = jobs.usage_view({"gpt-6.2-sol": used})
    assert (paid["cost"], paid["on_plan"], paid["models"]) == (3.0, "", ["GPT-6.2 Sol"])
    both = jobs.usage_view({"gpt-6.2-sol": used, ON_PLAN + "gpt-6.2-sol": used})
    assert (both["cost"], both["on_plan"], both["models"]) == (3.0, "some", ["GPT-6.2 Sol"])
    assert both["calls"] == 18
    planned = jobs.usage_view({ON_PLAN + "gpt-6.2-sol": used})
    assert (planned["cost"], planned["on_plan"]) == (0, "all")
    # A model without a known price: no sum is better than a wrong one.
    assert jobs.usage_view({"gpt-6.2-sol": used, "gemini-5-new": used})["cost"] is None
    nothing = jobs.usage_view({})
    assert (nothing["calls"], nothing["on_plan"], nothing["free_possible"]) == (0, "", False)


# --- waiting ---------------------------------------------------------------- #

def test_out_of_credit_it_waits_and_then_goes_on_where_it_was(services, ledger):
    services += [
        Service(2, Trouble("credit", "No credit left.", link="https://billing")),
        Service(model="gemini-3.8-flash"),
    ]
    first, second = services
    job = _begin(ledger)
    shown = _until(job, "waiting")
    assert shown["waiting"] == {
        "kind": "credit", "message": "No credit left.", "link": "https://billing", "until": None,
    }
    assert (shown["done_units"], shown["total_units"]) == (2, 4)
    assert not job.keeps_program_open  # it can't go on by itself
    # Meanwhile the person has made another key.
    save_settings(Settings(api_key="AIza-second-key"))
    client.post(f"/api/jobs/{job.id}/try-again")
    shown = _until(job, "done")
    assert (first.key, second.key) == ("AIza-first-key", "AIza-second-key")
    assert (first.read, second.read) == (2, 2)
    assert _texts(job) == {"ledger.txt": 4}
    # What both have cost is added up, each at its own price.
    assert shown["tokens"]["calls"] == 4 and shown["tokens"]["cost"] > 0
    assert shown["tokens"]["models"] == ["Gemini 3.5 Flash-Lite", "Gemini 3.8 Flash"]
    assert shown["results"][0]["tokens"]["calls"] == 4


def test_it_goes_on_by_itself_once_the_connection_is_back(services, ledger, monkeypatch):
    monkeypatch.setitem(jobs._WAITS, "offline", (0.05, 0.1))
    services += [Service(1, Trouble("offline", "No connection."))] * 3 + [Service()]
    job = _begin(ledger)
    shown = _until(job, "done")
    assert shown["done_units"] == 4 and shown["waiting"] is None
    assert shown["log"].count("No connection.") >= 2


def test_it_waits_longer_each_time_until_a_page_gets_through():
    job = jobs.Job(id="x", started=0, files=[], settings=Settings())
    busy = Trouble("busy", "")
    now = time.time()
    waits = [round(job._next_try(busy) - now) for _ in range(6)]
    assert waits == [30, 60, 120, 300, 300, 300]
    job._note(pipeline.ProgressEvent("", "page_done", 0, 1, "", 1, 4), 0)
    assert round(job._next_try(busy) - now) == 30


@pytest.mark.parametrize("now, then", [
    ("2026-12-23 02:00", "2026-12-23 08:05"), ("2026-12-23 09:00", "2026-12-24 08:05"),
    ("2026-12-31 23:00", "2027-01-01 08:05"),
])
def test_googles_day_begins_at_midnight_pacific_time(monkeypatch, now, then):
    def at(text):
        return datetime.fromisoformat(text).replace(tzinfo=timezone.utc).timestamp()

    monkeypatch.setattr(jobs.time, "time", lambda: at(now))
    job = jobs.Job(id="x", started=0, files=[], settings=Settings())
    assert job._next_try(Trouble("tomorrow", "")) == at(then)
    # The others don't say when, so it asks now and then.
    job.settings.provider = "openai"
    assert job._next_try(Trouble("tomorrow", "")) == at(now) + 3600


def test_the_program_stays_open_for_a_short_wait_but_not_overnight():
    job = jobs.Job(id="x", started=0, files=[], settings=Settings(), status="waiting")
    for seconds, stays in ((60, True), (6 * 3600, False)):
        job._waiting = {"until": time.time() + seconds}
        assert job.keeps_program_open is stays
    job._waiting = {"until": None}
    assert not job.keeps_program_open
    job.status = "running"
    assert job.keeps_program_open
    job.status = "done"
    assert not job.keeps_program_open


def test_a_missing_key_is_something_to_wait_for_too(ledger):
    job = _begin(ledger, api_key="")
    save_settings(Settings())  # removed just after the start
    assert _until(job, "waiting", "running")
    job.stop()
    _until(job, "stopped")


def test_a_full_disk_is_waited_out_without_an_ai_service_too(ledger, monkeypatch):
    save_settings(Settings(content_type="own"))  # no key, and none is needed
    real, full = pipeline.save_page, [True]

    def save_page(*args):
        if full[0]:
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(*args)

    monkeypatch.setattr(pipeline, "save_page", save_page)
    job = _begin(ledger)
    assert "no space left" in _until(job, "waiting")["waiting"]["message"]
    full[0] = False
    job.try_again()
    assert _until(job, "done")["done_units"] == 4


# --- stopping, and going on ---------------------------------------------------- #

def test_stopping_keeps_what_there_is_and_the_rest_can_be_read_later(services, ledger, tmp_path):
    other = tmp_path / "letter.png"
    Image.new("RGB", (300, 400), "white").save(other)
    services += [Service(3, Trouble("credit", "No credit left.")), Service()]
    job = _begin(ledger, other)
    _until(job, "waiting")
    client.post(f"/api/jobs/{job.id}/stop")
    shown = _until(job, "stopped")
    assert shown["unfinished"] and (shown["done_units"], shown["total_units"]) == (3, 5)
    assert [(r["source_name"], r["n_left"]) for r in shown["results"]] == [("ledger.pdf", 1)]
    assert _texts(job) == {"ledger.txt": 3}

    client.post(f"/api/jobs/{job.id}/continue")
    shown = _until(job, "done")
    assert not shown["unfinished"] and services[-1].read == 2
    assert _texts(job) == {"ledger.txt": 4, "letter.txt": 1}  # in the same folder


def test_pages_that_could_not_be_read_are_tried_again(services, ledger, monkeypatch):
    class Picky(Service):
        def transcribe_with_boxes(self, *a, **k):
            if self.read == 1:
                self.read += 1
                raise Trouble("page", "Too blurry.")
            return super().transcribe_with_boxes(*a, **k)

    services += [Picky(), Service()]
    job = _begin(ledger)
    shown = _until(job, "done")
    assert shown["failed"] == 1 and not shown["unfinished"]
    assert shown["results"][0]["problems"] == [{"page": 2, "why": "Too blurry."}]
    client.post(f"/api/jobs/{job.id}/continue")
    shown = _until(job, "done")
    assert shown["failed"] == 0 and services[-1].read == 1
    assert _texts(job) == {"ledger.txt": 4}


def test_a_page_typed_by_hand_is_not_read_again(services, ledger):
    services += [Service(0, Trouble("page", "Too blurry.")), Service()]
    job = _begin(ledger)
    _until(job, "waiting")  # three pages in a row: it asks
    job.stop()
    shown = _until(job, "stopped")
    url = shown["results"][0]["pages"][0]["url"]
    client.put(url, json={"lines": [{"id": 1, "text": "Typed", "box": [30, 40, 200, 60]}]})
    client.post(f"/api/jobs/{job.id}/continue")
    _until(job, "done")
    assert services[-1].read == 3
    assert Path(job.results_folder, "ledger.txt").read_text("utf-8").startswith("Typed")


# --- the program, or the computer, ends -------------------------------------------- #

@pytest.mark.parametrize("uploaded", [True, False])
def test_an_interrupted_batch_can_be_gone_on_with_after_a_restart(services, ledger, uploaded):
    services += [Service(2, Trouble("credit", "No credit left.")), Service()]
    if uploaded:
        added = client.post("/api/upload", files={"files": ("ledger.pdf", ledger.read_bytes())})
        ledger.unlink()
    else:
        added = client.post("/api/stage-path", json={"path": str(ledger)})
    started = client.post("/api/process", json={"file_ids": [added.json()["files"][0]["id"]]})
    before = jobs.JOBS[started.json()["job_id"]]
    _until(before, "waiting")
    for _ in range(200):  # it says so a moment before it is written down
        if '"status":"waiting"' in (before.folder / "job.json").read_text("utf-8"):
            break
        time.sleep(0.02)

    jobs.open_workspace()  # the next launch finds what was on the disk at that moment
    ((shown),) = client.get("/api/jobs").json()["jobs"]
    assert (shown["name"], shown["status"], shown["unfinished"]) == ("ledger", "stopped", True)
    assert (shown["done_units"], shown["total_units"]) == (2, 4)
    job = jobs.JOBS[shown["id"]]
    assert job is not before
    client.post(f"/api/jobs/{job.id}/continue")
    assert _until(job, "done")["tokens"]["calls"] == 4  # also those from before
    assert services[-1].read == 2 and _texts(job) == {"ledger.txt": 4}
    before.stop()


def test_no_key_is_written_down_with_a_batch(services, ledger):
    services.append(Service())
    job = _begin(ledger)
    _until(job, "done")
    assert "AIza" not in (job.folder / "job.json").read_text("utf-8")


def test_a_damaged_record_does_not_keep_the_program_from_starting(services, ledger):
    services.append(Service())
    good, bad = _begin(ledger), _begin(ledger)
    for job in (good, bad):
        _until(job, "done")
    (bad.folder / "job.json").write_text("{ half of")
    jobs.open_workspace()
    assert list(jobs.JOBS) == [good.id]
    assert not bad.folder.exists() and Path(bad.results_folder, "ledger.txt").exists()


def test_two_programs_at_once_leave_each_others_batches_alone(services, ledger):
    running = set()

    def launch(address):
        folder = jobs.open_workspace(address, running.__contains__)
        running.add(address)
        return folder

    services.append(Service())
    first = launch("http://127.0.0.1:8765/")
    job = _begin(ledger)
    _until(job, "done")
    second = launch("http://127.0.0.1:9000/")
    assert first != second and not jobs.JOBS and job.folder.exists()
    running.clear()  # both have ended, and one is started again
    assert launch("http://127.0.0.1:9000/") == first
    assert list(jobs.JOBS) == [job.id]


def test_old_batches_make_room_but_never_unfinished_ones(services, ledger, monkeypatch):
    monkeypatch.setattr(jobs, "_KEEP", 2)
    services += [Service(1, Trouble("credit", "No credit left.")), Service()]
    unfinished = _begin(ledger)
    _until(unfinished, "waiting")
    unfinished.stop()
    _until(unfinished, "stopped")
    done = [_begin(ledger) for _ in range(4)]
    for job in done:
        _until(job, "done")
    jobs.tidy_up()
    assert set(jobs.JOBS) == {unfinished.id, done[2].id, done[3].id}
    assert not done[0].folder.exists() and Path(done[0].results_folder).exists()


def test_a_batch_can_be_removed_once_it_is_not_being_read(services, ledger):
    services += [Service(1, Trouble("credit", "No credit left."))]
    job = _begin(ledger)
    _until(job, "waiting")
    assert client.delete(f"/api/jobs/{job.id}").status_code == 409
    job.stop()
    _until(job, "stopped")
    assert client.delete(f"/api/jobs/{job.id}").json() == {"ok": True}
    assert not job.folder.exists() and _texts(job) == {"ledger.txt": 1}
    assert client.get("/api/jobs").json() == {"jobs": []}


# --- the person's folder --------------------------------------------------------- #

def test_files_that_cannot_be_put_into_the_folder_are_kept_until_they_can(
    services, ledger, monkeypatch
):
    def full(*args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    services.append(Service())
    with monkeypatch.context() as patch:
        patch.setattr(jobs.results, "put", full)
        job = _begin(ledger)
        shown = _until(job, "done")
        assert shown["folder_problem"] == "There is no space left on the disk."
        assert shown["results"][0]["unsaved"]
        assert client.delete(f"/api/jobs/{job.id}").status_code == 409
    shown = client.post(f"/api/jobs/{job.id}/save").json()
    assert shown["folder_problem"] == "" and _texts(job) == {"ledger.txt": 4}


def test_the_folder_opens_on_the_persons_screen(services, ledger, monkeypatch):
    services.append(Service())
    job = _begin(ledger)
    _until(job, "done")
    opened = []
    monkeypatch.setattr(jobs.results, "show", opened.append)
    assert client.post(f"/api/jobs/{job.id}/open-folder").json() == {"ok": True}
    assert opened == [Path(job.results_folder)]
    job.results_folder = "/no/such/folder"
    assert client.post(f"/api/jobs/{job.id}/open-folder").status_code == 404


def test_scans_without_any_text_yet_are_not_put_into_the_folder(ledger):
    save_settings(Settings(content_type="own"))
    job = _begin(ledger)
    shown = _until(job, "done")
    assert shown["unfinished"] and shown["folder"] == ""
    # The record says so to the next launch as well, and the scans aren't needed for it.
    record = json.loads((job.folder / "job.json").read_text("utf-8"))
    assert record["status"] == "done"
    jobs.open_workspace()
    assert client.get("/api/jobs").json()["jobs"][0]["with_text"] == 0
