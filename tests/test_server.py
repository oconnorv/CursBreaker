import io
import re
import time
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from cursbreaker import jobs, server, tesseract_client
from cursbreaker.providers import PROVIDERS
from cursbreaker.server import app

client = TestClient(app)


def _wait_done(job_id, timeout=20.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        status = client.get(f"/api/jobs/{job_id}").json()
        if status["status"] not in ("running", "waiting"):
            return status
        time.sleep(0.05)
    raise AssertionError("job did not finish in time")


def _wait_pages(file_ids, timeout=10.0):
    """Poll /api/staged until the background worker has counted every id."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        pages = {f["id"]: f["pages"] for f in client.get("/api/staged").json()["files"]}
        if all(pages.get(i) is not None for i in file_ids):
            return pages
        time.sleep(0.05)
    raise AssertionError("page counts not computed in time")


@pytest.fixture
def run_with_mock(monkeypatch):
    """Run real jobs with the deterministic MockProvider -- no network or live
    key. Demo mode no longer exists, so tests opt into the mock explicitly by
    stubbing the provider factory and storing a dummy key so the 'no key' guard
    passes (the dummy is never validated, since make_provider is replaced)."""
    from cursbreaker.gemini_client import MockProvider

    monkeypatch.setattr(jobs, "make_provider", lambda s: MockProvider())
    client.post("/api/settings", json={"api_key": "AIza_test_dummy_key_ABCDEF"})
    return MockProvider


@pytest.fixture
def run_with_slow_mock(monkeypatch):
    """Like run_with_mock but each Gemini call sleeps briefly, so a job stays
    'running' long enough to be cancelled deterministically."""
    import time as _time
    from cursbreaker.gemini_client import MockProvider

    class _Slow(MockProvider):
        def transcribe_text(self, *a, **k):
            _time.sleep(0.2); return super().transcribe_text(*a, **k)

        def detect_lines(self, *a, **k):
            _time.sleep(0.2); return super().detect_lines(*a, **k)

        def transcribe_with_boxes(self, *a, **k):
            _time.sleep(0.2); return super().transcribe_with_boxes(*a, **k)

    monkeypatch.setattr(jobs, "make_provider", lambda s: _Slow())
    client.post("/api/settings", json={"api_key": "AIza_test_dummy_key_ABCDEF"})
    return _Slow


# --- settings ------------------------------------------------------------- #

def _settings(**changes):
    return client.post("/api/settings", json=changes)


def test_a_key_is_stored_but_never_sent_back(tmp_path):
    before = client.get("/api/settings").json()["keys"]["gemini"]
    assert before == {"set": False, "hint": "", "source": None}
    after = _settings(api_key="AIza-secret-key-XYZ34")
    assert "secret-key" not in after.text and "secret-key" not in client.get("/api/settings").text
    assert after.json()["keys"]["gemini"] == {"set": True, "hint": "••••YZ34", "source": "config"}
    # Saving something else, or an empty field, leaves it alone.
    _settings(api_key="", pdf_dpi=200)
    assert client.get("/api/settings").json()["keys"]["gemini"]["set"]
    client.delete("/api/settings/api_key")
    assert not client.get("/api/settings").json()["keys"]["gemini"]["set"]


def test_a_key_is_kept_for_each_service_and_removed_one_by_one():
    # A person who has two keys can move between services without pasting anything again.
    _settings(api_key="AIza_gemini_key_123456")
    _settings(provider="anthropic", anthropic_api_key="sk-ant-key-123456")
    data = _settings(provider="gemini").json()
    assert [data["keys"][p]["set"] for p in PROVIDERS] == [True, True, False]
    client.delete("/api/settings/api_key?provider=anthropic")
    keys = client.get("/api/settings").json()["keys"]
    assert keys["gemini"]["set"] and not keys["anthropic"]["set"]


def test_a_key_from_the_environment_comes_first(monkeypatch):
    _settings(api_key="stored-key")
    monkeypatch.setenv("GEMINI_API_KEY", "environment-ENDS")
    assert client.get("/api/settings").json()["keys"]["gemini"] == {
        "set": True, "hint": "••••ENDS", "source": "env",
    }


def test_a_key_is_cleaned_of_what_was_copied_along_with_it(monkeypatch):
    from cursbreaker.config import load_settings

    _settings(api_key="  AIza_abc\n def \n")
    assert load_settings().api_key == "AIza_abcdef"


def test_a_key_in_the_wrong_field_is_explained():
    answer = _settings(provider="gemini", api_key="sk-ant-api03-abc")
    assert answer.status_code == 400
    assert "a key for Anthropic Claude, not for Google Gemini" in answer.json()["detail"]
    assert not client.get("/api/settings").json()["keys"]["gemini"]["set"]


def test_each_service_reads_with_its_best_value_until_a_model_is_chosen():
    assert client.get("/api/settings").json()["model"] == "gemini-3.5-flash-lite"
    data = _settings(chosen_models={"anthropic": "claude-opus-5-6"}).json()
    assert data["model"] == "gemini-3.5-flash-lite"  # it was chosen for Claude
    assert _settings(provider="anthropic").json()["model"] == "claude-opus-5-6"
    # Choosing for one service doesn't undo the choice for another ...
    data = _settings(chosen_models={"gemini": "gemini-3.1-pro-preview"}).json()
    assert data["chosen_models"] == {
        "anthropic": "claude-opus-5-6", "gemini": "gemini-3.1-pro-preview",
    }
    # ... and it can be taken back.
    data = _settings(chosen_models={"anthropic": ""}).json()
    assert data["model"] == "claude-sonnet-5-6"
    assert data["chosen_models"] == {"gemini": "gemini-3.1-pro-preview"}


def test_a_model_is_called_by_its_name():
    assert client.get("/api/settings").json()["model_label"] == "Gemini 3.5 Flash-Lite"
    # One that isn't in the price list can be used all the same.
    data = _settings(chosen_models={"gemini": " gemini-5-new "}).json()
    assert (data["model"], data["model_label"]) == ("gemini-5-new", "gemini-5-new")


def test_everything_can_be_put_back_as_recommended_except_who_reads(tmp_path):
    fresh = client.get("/api/settings").json()
    _settings(
        provider="anthropic", anthropic_api_key="sk-ant-api03-x", content_type="text",
        chosen_models={"anthropic": "claude-fable-5-2"}, mode="two_pass", pdf_dpi=600,
        thinking_level="high", outputs=["txt"], language="de", results_folder=str(tmp_path),
    )
    now = client.post("/api/settings/recommended").json()
    assert now == client.get("/api/settings").json()  # it is saved
    assert now["keys"]["anthropic"]["set"]
    kept = {"provider": "anthropic", "content_type": "text", "model": "claude-sonnet-5-6",
            "model_label": "Claude Sonnet 5.6", "keys": now["keys"]}
    assert now == fresh | kept


def test_a_setting_that_makes_no_sense_is_refused():
    answer = _settings(pdf_dpi="many")
    assert answer.status_code == 400 and "pdf_dpi" in answer.json()["detail"]
    assert client.get("/api/settings").json()["pdf_dpi"] == 300


def test_full_flow(run_with_mock, png_path):
    with open(png_path, "rb") as fh:
        up = client.post(
            "/api/upload", files={"files": ("sample.png", fh, "image/png")}
        ).json()
    file_id = up["files"][0]["id"]
    # Page counts are computed off the request: null in the response, then filled
    # in by the background worker (Transcribe doesn't wait on them).
    assert up["files"][0]["pages"] is None
    assert _wait_pages([file_id])[file_id] == 1

    started = client.post("/api/process", json={"file_ids": [file_id]}).json()
    status = _wait_done(started["job_id"])
    assert status["status"] == "done"

    result = status["results"][0]
    assert result["error"] is None
    assert result["n_lines"] == 4

    txt = client.get(result["txt"])
    assert txt.status_code == 200
    assert b"mock transcription" in txt.content

    hocr = client.get(result["hocr"])
    assert hocr.status_code == 200
    assert b"ocr_line" in hocr.content

    # Everything is in the person's own folder already, without a download.
    assert Path(status["folder"]).name.endswith(" sample")
    assert sorted(p.name for p in Path(status["folder"]).iterdir()) == [
        "sample.alto.xml", "sample.hocr", "sample.html", "sample.pdf", "sample.txt",
    ]

    scan = client.get(result["pages"][0]["url"] + "/image")
    assert scan.status_code == 200
    assert scan.headers["content-type"] == "image/jpeg"

    # Searchable PDF download
    assert result["pdf"], "searchable PDF URL missing from job result"
    pdf = client.get(result["pdf"])
    assert pdf.status_code == 200
    assert pdf.content[:4] == b"%PDF"

    # ALTO XML download
    assert result["alto"], "ALTO URL missing from job result"
    alto = client.get(result["alto"])
    assert alto.status_code == 200
    assert b"<alto" in alto.content and b"ns-v4" in alto.content

    zipped = client.get(f"/api/download/{started['job_id']}.zip")
    assert zipped.status_code == 200
    assert zipped.content[:2] == b"PK"
    names = zipfile.ZipFile(io.BytesIO(zipped.content)).namelist()
    assert "sample.alto.xml" in names and "sample.hocr" in names
    # Page images are internal scaffolding -- never swept into a download.
    assert len(names) == 5

    # Type-filtered zip: just the hOCR (the common "I only want hOCR" case).
    only_hocr = client.get(f"/api/download/{started['job_id']}.zip?types=hocr")
    assert only_hocr.status_code == 200
    h = zipfile.ZipFile(io.BytesIO(only_hocr.content)).namelist()
    assert h and all(n.endswith(".hocr") for n in h)

    # Multiple types combine into one archive; unrequested types stay out.
    two = client.get(f"/api/download/{started['job_id']}.zip?types=hocr,txt")
    t = set(zipfile.ZipFile(io.BytesIO(two.content)).namelist())
    assert any(n.endswith(".hocr") for n in t) and any(n.endswith(".txt") for n in t)
    assert not any(n.endswith((".pdf", ".alto.xml", ".png")) for n in t)

    # An unrecognized type is a 400 — never a silent full download.
    assert client.get(f"/api/download/{started['job_id']}.zip?types=bogus").status_code == 400


def test_upload_streams_multiple_files_in_one_batch(png_path, pdf_path):
    # The browser uploads in batches; one request can carry several files. Each
    # is streamed to disk (not read whole into memory) and staged immediately
    # with a deferred (null) page count.
    with open(png_path, "rb") as p, open(pdf_path, "rb") as d:
        up = client.post(
            "/api/upload",
            files=[
                ("files", ("a.png", p, "image/png")),
                ("files", ("b.pdf", d, "application/pdf")),
            ],
        ).json()
    by_name = {f["name"]: f for f in up["files"]}
    assert set(by_name) == {"a.png", "b.pdf"}
    assert by_name["a.png"]["pages"] is None and by_name["b.pdf"]["pages"] is None
    # The background worker then fills in the real counts.
    pages = _wait_pages([by_name["a.png"]["id"], by_name["b.pdf"]["id"]])
    assert pages[by_name["a.png"]["id"]] == 1
    assert pages[by_name["b.pdf"]["id"]] == 2  # the 2-page PDF fixture


def test_staged_pages_are_deferred_then_filled_in(png_path):
    # Staging never blocks on page counting: the upload returns null, and the
    # count appears on /api/staged once the background worker computes it.
    with open(png_path, "rb") as fh:
        up = client.post(
            "/api/upload", files={"files": ("sample.png", fh, "image/png")}
        ).json()
    fid = up["files"][0]["id"]
    assert up["files"][0]["pages"] is None
    assert _wait_pages([fid])[fid] == 1


def _searchable_pdf_bytes():
    import pymupdf
    doc = pymupdf.open()
    for _ in range(2):
        doc.new_page(width=612, height=792).insert_text(
            (72, 100), "Lots of real, already-searchable text on this page. " * 6
        )
    data = doc.tobytes()
    doc.close()
    return data


def test_staged_pages_report_existing_text_layer(png_path):
    # The background scan also flags whether each staged file already carries a
    # searchable text layer, so the UI can offer the batch-wide skip.
    pdf = _searchable_pdf_bytes()
    up = client.post(
        "/api/upload",
        files=[
            ("files", ("textdoc.pdf", pdf, "application/pdf")),
            ("files", ("sample.png", png_path.read_bytes(), "image/png")),
        ],
    ).json()
    ids = {f["name"]: f["id"] for f in up["files"]}
    _wait_pages(list(ids.values()))
    layers = {f["id"]: f["has_text"] for f in client.get("/api/staged").json()["files"]}
    assert layers[ids["textdoc.pdf"]] is True    # already searchable
    assert layers[ids["sample.png"]] is False    # an image never is


def test_the_list_of_files_can_be_loaded_again(png_path):
    # The page is loaded again when someone comes back from signing in, or presses F5.
    client.post("/api/clear")
    files = [("files", (name, png_path.read_bytes(), "image/png")) for name in ("a.png", "b.png")]
    first, second = client.post("/api/upload", files=files).json()["files"]
    listed = client.get("/api/staged").json()["files"]
    assert [(f["id"], f["name"]) for f in listed] == [
        (first["id"], "a.png"), (second["id"], "b.png")]
    # A file that was taken off the list stays off, and one that is gone is no trouble.
    for _ in range(2):
        assert client.delete(f"/api/staged/{first['id']}").status_code == 200
    assert [f["name"] for f in client.get("/api/staged").json()["files"]] == ["b.png"]
    client.post("/api/clear")
    assert client.get("/api/staged").json()["files"] == []


def test_process_skip_existing_text_overlay_passes_pdf_through(run_with_mock):
    # End-to-end: a batch with skip enabled hands back the already-searchable PDF
    # unchanged (the produced "searchable PDF" is byte-for-byte the original).
    pdf = _searchable_pdf_bytes()
    up = client.post(
        "/api/upload", files={"files": ("textdoc.pdf", pdf, "application/pdf")}
    ).json()
    fid = up["files"][0]["id"]
    _settings(outputs=["pdf"])
    started = client.post(
        "/api/process", json={"file_ids": [fid], "skip_existing_text_overlay": True},
    ).json()
    status = _wait_done(started["job_id"])
    assert status["status"] == "done"
    result = status["results"][0]
    assert result["pdf"]
    assert client.get(result["pdf"]).content == pdf  # original passed through


def test_uploaded_bytes_survive_streaming_roundtrip(png_path):
    # Streaming the body to disk must reproduce the source exactly -- a corrupt
    # copy would surface as a wrong page count or a failed decode downstream.
    from cursbreaker import server

    with open(png_path, "rb") as fh:
        up = client.post(
            "/api/upload", files={"files": ("sample.png", fh, "image/png")}
        ).json()
    staged_path = server.STAGED[up["files"][0]["id"]]
    assert staged_path.read_bytes() == png_path.read_bytes()


def test_upload_rejects_unsupported_types(tmp_path):
    bad = tmp_path / "notes.docx"
    bad.write_bytes(b"nope")
    with open(bad, "rb") as fh:
        r = client.post(
            "/api/upload", files={"files": ("notes.docx", fh, "application/octet-stream")}
        )
    assert r.status_code == 400


def test_download_unknown_job_is_404():
    r = client.get("/api/download/does-not-exist/whatever.txt")
    assert r.status_code == 404


def test_index_credits_mark_humphries_and_authorship():
    html = client.get("/").text
    assert "Mark Humphries" in html
    assert "Generative History" in html
    assert "generativehistory.substack.com" in html
    assert "John O'Connor" in html


def test_every_service_explains_how_to_get_a_key():
    data = client.get("/api/providers").json()
    assert [p["id"] for p in data["providers"]] == ["gemini", "anthropic", "openai"]
    for entry in data["providers"]:
        assert entry["console_url"].startswith("https://"), entry
        assert len(entry["key_steps"]) >= 3 and entry["cost_note"], entry
        assert 20 < len(entry["in_brief"]) < 160, entry  # beside its name, to choose by
        assert entry["label"] == f"{entry['company']} {entry['short_label']}"
    # The key field is published so the browser never hardcodes the mapping, and the
    # environment variables so that it can name the right one.
    assert {p["id"]: p["key_field"] for p in data["providers"]} == {
        "gemini": "api_key", "anthropic": "anthropic_api_key", "openai": "openai_api_key",
    }
    assert "ANTHROPIC_API_KEY" in data["providers"][1]["env_vars"]


def test_advanced_settings_compare_the_models_of_every_service():
    data = client.get("/api/models").json()
    by_service = {}
    for m in data["models"]:
        by_service.setdefault(m["provider"], []).append(m)
        assert m["purpose"] and m["per_hundred_letters"] > 0 and m["input_per_mtok"] > 0
        assert m["own"] is None  # nobody has checked a page yet
        assert (m["words_right"] is None) == (m["id"] == "gpt-6-luna")  # not in the test
    assert set(by_service) == {"gemini", "anthropic", "openai"}
    for models in by_service.values():  # the best value first, and only that one
        assert [m["best_value"] for m in models] == [True] + [False] * (len(models) - 1)
    assert data["published_test"]["date"] and len(data["price_lists"]) == 3


def test_models_quote_the_price_in_force_today(monkeypatch):
    # End to end, not just the resolver: once an introductory rate has ended, the
    # price shown must be the new one, with nobody editing anything.
    from datetime import date

    from cursbreaker import pricing

    def flash_on(day):
        monkeypatch.setattr(pricing, "date", type("Day", (date,), {"today": classmethod(lambda _: day)}))
        models = client.get("/api/models").json()["models"]
        return next(m for m in models if m["id"] == "gemini-3.8-flash")

    before, after = flash_on(date(2026, 12, 31)), flash_on(date(2027, 1, 1))
    assert (before["input_per_mtok"], before["output_per_mtok"]) == (0.75, 3.75)
    assert (after["input_per_mtok"], after["output_per_mtok"]) == (1.50, 7.50)
    assert after["per_hundred_letters"] == pytest.approx(2 * before["per_hundred_letters"], abs=0.02)


def test_reading_without_a_key_says_for_which_service_it_is_missing(png_path):
    # Telling a Claude user to add a Gemini key would send them to the
    # wrong place entirely.
    _settings(provider="anthropic")
    with open(png_path, "rb") as fh:
        up = client.post(
            "/api/upload", files={"files": ("sample.png", fh, "image/png")}
        ).json()
    r = client.post("/api/process", json={"file_ids": [up["files"][0]["id"]]})
    assert r.status_code == 400
    assert "Anthropic Claude" in r.json()["detail"]


def test_index_has_global_live_region_announcer():
    # A single always-present polite live region carries transient status
    # (key saved/cleared, estimate ready, job done) to screen readers reliably.
    html = client.get("/").text
    assert 'id="a11y-status" class="sr-only" role="status" aria-live="polite"' in html


def test_the_scripts_speak_through_the_live_region():
    # Guard the wiring so the live region isn't an unused empty element: announce()
    # exists, targets #a11y-status, and is used; and a rejected key marks its field
    # for assistive tech.
    common = client.get("/static/common.js").text
    assert "function announce(" in common and "a11y-status" in common
    for name in ("app.js", "files.js", "settings.js"):
        assert "announce(" in client.get(f"/static/{name}").text, name
    assert 'setAttribute("aria-invalid"' in client.get("/static/settings.js").text


def test_good_and_bad_news_differ_by_more_than_color():
    # Red-green colour blindness makes the green of good news and the red of bad news
    # nearly the same, so each state must also carry a sign rather than rely on hue alone.
    css = client.get("/static/styles.css").text
    assert re.search(r'\.state\.good::before \{ content: "\\2713"; \}', css)  # a check mark
    assert re.search(r'\.state\.bad::before \{ content: "!"; \}', css)


def test_staged_list_keeps_list_semantics():
    # list-style:none strips the implicit list role in Safari/VoiceOver, so the
    # staged-files list carries an explicit role="list" to stay announced.
    html = client.get("/").text
    assert '<ul id="staged" class="staged" role="list"' in html


def test_favicon_route_never_500s():
    # 200 when a favicon file is present; 204 when it isn't — never a 404/500.
    r = client.get("/favicon.ico")
    assert r.status_code in (200, 204)


def test_the_page_is_told_whether_print_can_be_read():
    now = client.get("/api/settings").json()["print"]
    assert now["knows_language"] and (not now["error"] or "Tesseract" in now["error"])
    now = client.post("/api/settings", json={"language": "nv"}).json()["print"]
    assert not now["knows_language"]  # Navajo


def test_every_language_of_print_can_be_chosen():
    offered = client.get("/static/settings.js").text.split("DOCUMENT_LANGUAGES = [")[1].split("]")[0]
    assert set(tesseract_client._CODES) <= set(re.findall(r'"([^"]+)"', offered))


def test_content_type_round_trips_through_settings_api():
    r = client.post(
        "/api/settings", json={"content_type": "handwriting"}
    ).json()
    assert r["content_type"] == "handwriting"


def test_refine_word_boxes_round_trips_through_settings_api():
    r = client.post("/api/settings", json={"refine_word_boxes": True}).json()
    assert r["refine_word_boxes"] is True


def test_legacy_mixed_content_type_migrates_to_handwriting_plus_refine():
    # "mixed" was retired; posting it (e.g. from an old client) must migrate to
    # the handwriting flow with word-box refinement on, not persist "mixed".
    r = client.post("/api/settings", json={"content_type": "mixed"}).json()
    assert r["content_type"] == "handwriting"
    assert r["refine_word_boxes"] is True


def test_the_page_offers_every_way_to_read():
    html = client.get("/").text
    # This computer, or the person. settings.js adds one choice for each AI service.
    for way in ("text", "own"):
        assert f'<input type="radio" name="who" value="{way}" />' in html
    assert 'name="who" value="${' in client.get("/static/settings.js").text
    # What is only for some people is in the advanced settings, not on the first page.
    first, _, advanced = html.partition('<dialog id="advanced"')
    for setting in ("mode", "thinking_level", "pdf_dpi", "refine_word_boxes", "language"):
        assert f'data-setting="{setting}"' in advanced and f'"{setting}"' not in first
    assert 'id="models"' in advanced and "model" not in re.sub(r"<!--.*?-->|<dd>.*?</dd>", "", first)
    # What to do when Tesseract doesn't work here.
    assert 'id="print-note"' in first


def test_demo_mode_is_gone():
    # The user-facing demo/mock mode was removed entirely.
    html = client.get("/").text
    assert 'id="use_mock"' not in html
    assert "Demo mode" not in html
    # ...and it isn't a setting the API exposes or accepts.
    settings = client.get("/api/settings").json()
    assert "use_mock" not in settings
    client.post("/api/settings", json={"use_mock": True})
    assert "use_mock" not in client.get("/api/settings").json()


def test_heartbeat_endpoint_updates_timestamp():
    from cursbreaker import server
    server._LAST_PING_AT = None
    r = client.post("/api/heartbeat")
    assert r.status_code == 200
    assert server._LAST_PING_AT is not None


def test_heartbeat_bye_pulls_timestamp_back():
    from cursbreaker import server
    import time

    server._LAST_PING_AT = None
    before = time.time()
    client.post("/api/heartbeat?bye=true")
    # The bye signal moves the last-seen time into the past so the watchdog
    # fires soon, while still leaving a few seconds for a refresh.
    assert server._LAST_PING_AT is not None
    assert server._LAST_PING_AT < before + 0.5


def test_should_shutdown_predicate():
    from cursbreaker.server import _should_shutdown
    # No ping yet -> never shut down
    assert _should_shutdown(None, 10, now=100) is False
    # Recent ping -> stay up
    assert _should_shutdown(95, 10, now=100) is False
    # Stale ping -> shut down
    assert _should_shutdown(50, 10, now=100) is True
    # Job in flight pins the server alive even past the grace period
    assert _should_shutdown(50, 10, now=100, jobs_running=True) is False


def test_autoshutdown_waits_for_first_ping_before_arming(monkeypatch):
    """A failed browser-open means no tab ever connects; the watchdog must not
    quit the server on its own before then, or the user can never reach the
    printed URL. start_autoshutdown leaves the last-seen time unset until a real
    ping lands (None -> _should_shutdown stays False)."""
    from cursbreaker import server

    class _StubThread:  # don't spawn a real watchdog in the test
        def __init__(self, *a, **k): pass
        def start(self): pass

    monkeypatch.setattr(server, "_AUTOSHUTDOWN_STARTED", False)
    monkeypatch.setattr(server, "_LAST_PING_AT", 1234.0)  # stale value to be cleared
    monkeypatch.setattr(server.threading, "Thread", _StubThread)
    server.start_autoshutdown(grace_seconds=1, poll_seconds=1)
    assert server._LAST_PING_AT is None
    assert server._should_shutdown(server._LAST_PING_AT, 1, now=1_000_000) is False


def _make_access_record(status: int) -> "logging.LogRecord":
    import logging
    return logging.LogRecord(
        name="uvicorn.access", level=logging.INFO, pathname="", lineno=0,
        msg='%s - "%s %s HTTP/%s" %d',
        args=("127.0.0.1:12345", "GET", "/x", "1.1", status),
        exc_info=None,
    )


def test_pretty_access_formatter_marks_status_classes():
    from cursbreaker.server import PrettyAccessFormatter
    fmt = PrettyAccessFormatter(use_colors=False)
    assert " ok " in fmt.format(_make_access_record(200))
    assert " ok " in fmt.format(_make_access_record(304))
    assert "warn" in fmt.format(_make_access_record(404))
    assert " err" in fmt.format(_make_access_record(500))
    # The leading "INFO" prefix from the default formatter is gone.
    assert "INFO" not in fmt.format(_make_access_record(200))


def test_pretty_access_formatter_emits_ansi_when_colors_on():
    from cursbreaker.server import PrettyAccessFormatter
    out = PrettyAccessFormatter(use_colors=True).format(_make_access_record(200))
    assert "\x1b[32m" in out and "\x1b[0m" in out  # green + reset

    out = PrettyAccessFormatter(use_colors=True).format(_make_access_record(500))
    assert "\x1b[31m" in out and "\x1b[0m" in out  # red + reset

    # use_colors=False should leave the line free of escape codes.
    out = PrettyAccessFormatter(use_colors=False).format(_make_access_record(200))
    assert "\x1b[" not in out


def test_pretty_access_formatter_falls_back_for_non_access_records():
    import logging
    from cursbreaker.server import PrettyAccessFormatter
    record = logging.LogRecord(
        name="uvicorn.error", level=logging.INFO, pathname="", lineno=0,
        msg="some lifecycle message", args=None, exc_info=None,
    )
    out = PrettyAccessFormatter(use_colors=False).format(record)
    assert "some lifecycle message" in out


def test_access_log_filter_drops_heartbeat_keeps_others():
    import logging

    from cursbreaker.server import install_access_log_filter

    install_access_log_filter()
    logger = logging.getLogger("uvicorn.access")
    our = next(
        f for f in logger.filters
        if getattr(f, "_cursbreaker_heartbeat", False)
    )

    fmt = '%s - "%s %s HTTP/%s" %d'
    hb = logger.makeRecord(
        "uvicorn.access", logging.INFO, "", 0, fmt,
        ("127.0.0.1:12345", "POST", "/api/heartbeat", "1.1", 200),
        None,
    )
    hb_bye = logger.makeRecord(
        "uvicorn.access", logging.INFO, "", 0, fmt,
        ("127.0.0.1:12345", "POST", "/api/heartbeat?bye=true", "1.1", 200),
        None,
    )
    upload = logger.makeRecord(
        "uvicorn.access", logging.INFO, "", 0, fmt,
        ("127.0.0.1:12345", "POST", "/api/upload", "1.1", 200),
        None,
    )

    assert our.filter(hb) is False
    assert our.filter(hb_bye) is False
    assert our.filter(upload) is True

    # Idempotent: calling twice doesn't stack duplicate filters.
    before = sum(
        1 for f in logger.filters
        if getattr(f, "_cursbreaker_heartbeat", False)
    )
    install_access_log_filter()
    after = sum(
        1 for f in logger.filters
        if getattr(f, "_cursbreaker_heartbeat", False)
    )
    assert before == after == 1


def test_key_status_no_key_by_default():
    # Fresh isolated config + cleared env -> nothing stored.
    assert client.get("/api/key-status").json()["state"] == "no_key"


def test_key_status_reports_invalid_revoked_key(monkeypatch):
    from cursbreaker import gemini_client

    monkeypatch.setenv("GEMINI_API_KEY", "revoked-key")

    def boom(key):
        e = Exception("400 API key not valid. Please pass a valid API key.")
        e.code = 400
        raise e

    monkeypatch.setattr(gemini_client, "probe_key", boom)
    r = client.get("/api/key-status").json()
    assert r["state"] == "invalid"
    assert r["message"]


def test_process_outputs_only_creates_selected_formats(run_with_mock, png_path):
    with open(png_path, "rb") as fh:
        up = client.post("/api/upload", files={"files": ("p.png", fh, "image/png")}).json()
    fid = up["files"][0]["id"]
    _settings(outputs=["hocr"])
    started = client.post("/api/process", json={"file_ids": [fid]}).json()
    status = _wait_done(started["job_id"])

    assert status["status"] == "done"
    res = status["results"][0]
    assert res["hocr"]                                   # the one requested document
    assert res["txt"] is None and res["alto"] is None and res["pdf"] is None
    # Page images are still produced, but only for the correction screen: each
    # page has a URL there and no download URL.
    assert res["pages"] and all("download" not in p and p.get("url") for p in res["pages"])


def _run_default_job(png_path):
    with open(png_path, "rb") as fh:
        up = client.post("/api/upload", files={"files": ("p.png", fh, "image/png")}).json()
    started = client.post("/api/process", json={"file_ids": [up["files"][0]["id"]]}).json()
    job_id = started["job_id"]
    _wait_done(job_id)
    return job_id


def test_download_zip_reports_disk_full_clearly(run_with_mock, png_path, monkeypatch):
    """A full disk can't build the temp zip. Instead of failing silently (or a
    500 mid-write that reads as a crash), the endpoint returns 507 with a clear
    message -- and the probe reports it the same way, before any download starts."""
    import collections
    from cursbreaker import server

    job_id = _run_default_job(png_path)
    Usage = collections.namedtuple("Usage", "total used free")
    monkeypatch.setattr(server.shutil, "disk_usage", lambda p: Usage(10**9, 10**9, 0))
    r = client.get(f"/api/download/{job_id}.zip")
    assert r.status_code == 507
    assert "disk space" in r.json()["detail"].lower()
    assert client.get(f"/api/download/{job_id}.zip?probe=1").status_code == 507


def test_download_probe_ok_then_real_download_works(run_with_mock, png_path):
    job_id = _run_default_job(png_path)
    # Plenty of space in the test env -> probe is a cheap green light...
    probe = client.get(f"/api/download/{job_id}.zip?probe=1")
    assert probe.status_code == 200 and probe.json() == {"ok": True}
    # ...and the real download still streams a zip.
    z = client.get(f"/api/download/{job_id}.zip")
    assert z.status_code == 200 and z.content[:2] == b"PK"


def test_job_status_exposes_activity_log_and_unit_counters(run_with_mock, pdf_path):
    client.post("/api/settings", json={"mode": "two_pass"})
    with open(pdf_path, "rb") as fh:
        up = client.post(
            "/api/upload", files={"files": ("doc.pdf", fh, "application/pdf")}
        ).json()
    file_id = up["files"][0]["id"]
    started = client.post("/api/process", json={"file_ids": [file_id]}).json()
    status = _wait_done(started["job_id"])

    assert status["status"] == "done"
    # Page-driven bar units: the 2-page fixture -> 2 of 2.
    assert status["total_units"] == 2
    assert status["done_units"] == 2
    # Verbose activity log is present and captures the real steps.
    log = status["log"]
    assert isinstance(log, list) and log
    joined = "\n".join(log)
    assert "2 page(s) to read" in joined
    assert "Page 1/2" in joined and "Page 2/2" in joined
    assert "Writing outputs" in joined
    assert isinstance(status["current"], str) and status["current"]
    assert "stage" in status
    # Nothing private is ever serialized to the client.
    assert not [key for key in status if key.startswith("_")] and "settings" not in status


def test_an_unknown_job_is_404():
    for ask in ("", "/stop", "/try-again", "/continue", "/save", "/open-folder"):
        answer = (client.post if ask else client.get)(f"/api/jobs/does-not-exist{ask}")
        assert answer.status_code == 404


def test_upload_out_of_space_is_clean_507_not_500(monkeypatch, png_path):
    # Disk-full mid-write used to bubble up as a 500 + traceback; it should be a
    # clean 507 with a helpful message, and the partial file must be rolled back.
    import errno

    def boom(src, dst, length=0):  # simulate the disk filling during the copy
        raise OSError(errno.ENOSPC, "No space left on device")

    before = len(list(jobs.uploads().iterdir()))
    monkeypatch.setattr(server.shutil, "copyfileobj", boom)
    with open(png_path, "rb") as fh:
        r = client.post("/api/upload", files={"files": ("sample.png", fh, "image/png")})
    assert r.status_code == 507
    assert "disk space" in r.json()["detail"].lower()
    assert len(list(jobs.uploads().iterdir())) == before  # no half-written dir left


def test_stage_path_reads_files_in_place_without_copying(tmp_path, png_path):
    # Pointing at a folder stages the originals BY PATH -- no copy into the
    # server's workspace -- and skips unsupported files.
    from cursbreaker import server

    book = tmp_path / "book"
    book.mkdir()
    data = open(png_path, "rb").read()
    (book / "page1.png").write_bytes(data)
    (book / "page2.png").write_bytes(data)
    (book / "notes.txt").write_text("not an image")

    r = client.post("/api/stage-path", json={"path": str(book)})
    assert r.status_code == 200
    body = r.json()
    assert {f["name"] for f in body["files"]} == {"page1.png", "page2.png"}
    assert body["skipped"] == 1
    for f in body["files"]:
        staged = server.STAGED[f["id"]]
        assert staged.parent == book                   # the original location
        assert jobs.workspace() not in staged.parents  # not a copy of ours


def test_stage_path_accepts_a_single_file(png_path):
    r = client.post("/api/stage-path", json={"path": str(png_path)})
    assert r.status_code == 200
    assert len(r.json()["files"]) == 1


def test_stage_path_strips_windows_copy_as_path_quotes(png_path):
    # Windows "Copy as path" wraps the path in double quotes.
    r = client.post("/api/stage-path", json={"path": f'"{png_path}"'})
    assert r.status_code == 200
    assert len(r.json()["files"]) == 1


def test_stage_path_missing_is_404(tmp_path):
    r = client.post("/api/stage-path", json={"path": str(tmp_path / "nope")})
    assert r.status_code == 404


def test_stage_path_empty_is_400():
    assert client.post("/api/stage-path", json={"path": "   "}).status_code == 400


def test_stage_path_folder_without_supported_files_is_400(tmp_path):
    d = tmp_path / "docs"
    d.mkdir()
    (d / "a.txt").write_text("x")
    assert client.post("/api/stage-path", json={"path": str(d)}).status_code == 400


def _staged(png_path):
    return [client.post("/api/stage-path", json={"path": str(png_path)}).json()["files"][0]["id"]]


def test_the_cost_is_known_before_there_is_a_key(png_path):
    # Whoever is deciding on a service wants to know that first.
    ids = _staged(png_path)
    for provider, info in PROVIDERS.items():
        _settings(provider=provider)
        r = client.post("/api/estimate", json={"file_ids": ids}).json()
        assert r["billable"] and 0 < r["cost_low"] < r["cost_high"]
        assert r["provider_label"] == info.label and r["pricing_url"] == info.pricing_url


def test_the_estimate_says_what_a_free_key_can_read(png_path):
    ids = _staged(png_path)
    free = client.post("/api/estimate", json={"file_ids": ids}).json()
    assert free["free_possible"] and free["free_per_day"] == 500
    _settings(chosen_models={"gemini": "gemini-3.1-pro-preview"})
    paid = client.post("/api/estimate", json={"file_ids": ids}).json()
    assert not paid["free_possible"] and paid["free_per_day"] == 0


@pytest.mark.parametrize("content", ["text", "own"])
def test_nothing_is_billed_for_print_or_for_ones_own_text(png_path, content):
    _settings(content_type=content)
    r = client.post("/api/estimate", json={"file_ids": _staged(png_path)}).json()
    assert r["billable"] is False and r["cost_low"] is None


def test_estimate_no_staged_files_is_400():
    r = client.post("/api/estimate", json={"file_ids": ["nope"]})
    assert r.status_code == 400


def test_the_page_says_what_it_costs():
    html = client.get("/").text
    assert 'id="price"' in html and 'id="price-basis"' in html  # before,
    assert 'id="batch-cost"' in html and 'id="batch-usage"' in html  # and after
    assert 'id="model-prices"' in html  # for those who choose a model
    # Prices are looked up; nobody has to type them in.
    assert "price_input" not in html and "price_output" not in html


def test_clearing_removes_our_copies_and_nothing_else(run_with_slow_mock, png_path):
    with open(png_path, "rb") as fh:
        up = client.post("/api/upload", files={"files": ("sample.png", fh, "image/png")}).json()
    copy = server.STAGED[up["files"][0]["id"]]
    _staged(png_path)  # the user's own file, read where it is
    job_id = client.post("/api/process", json={"file_ids": [up["files"][0]["id"]]}).json()["job_id"]
    # A new batch can be put together while the last one is still being read.
    client.post("/api/clear")
    assert server.STAGED == {} and copy.exists()
    assert _wait_done(job_id)["status"] == "done"
    client.post("/api/clear")
    assert not copy.exists() and png_path.exists()
    # The batch itself is kept, to go on correcting it.
    assert [job["id"] for job in client.get("/api/jobs").json()["jobs"]] == [job_id]


def test_another_website_cannot_change_anything(png_path):
    ids = _staged(png_path)
    for origin, status in (
        ("https://example.org", 403), ("null", 403), ("http://testserver", 200), (None, 200),
    ):
        headers = {"origin": origin} if origin else {}
        assert client.post("/api/heartbeat", headers=headers).status_code == status, origin
    assert client.post("/api/clear", headers={"origin": "http://127.0.0.1:1"}).status_code == 403
    assert list(server.STAGED) == ids


def test_browse_lists_subfolders_and_counts_supported_files(tmp_path, png_path):
    # A dedicated folder so the png_path fixture (which also lives in tmp_path)
    # doesn't inflate the supported-file count.
    root = tmp_path / "browseroot"
    root.mkdir()
    (root / "sub1").mkdir()
    (root / "sub2").mkdir()
    (root / ".hidden").mkdir()  # dot-folders are hidden from the picker
    (root / "a.png").write_bytes(png_path.read_bytes())
    (root / "b.png").write_bytes(png_path.read_bytes())
    (root / "notes.txt").write_text("x")  # unsupported -> not counted

    r = client.get("/api/browse", params={"path": str(root)}).json()
    assert r["path"] == str(root.resolve())
    assert r["parent"] == str(root.resolve().parent)
    assert {d["name"] for d in r["dirs"]} == {"sub1", "sub2"}
    assert r["supported_files"] == 2
    assert isinstance(r["roots"], list) and r["roots"]  # at least one drive/root


def test_browse_defaults_to_home_dir():
    r = client.get("/api/browse").json()
    assert r["path"] == str(Path.home().resolve())


def test_browse_missing_path_is_404():
    r = client.get("/api/browse", params={"path": "/no/such/place/xyz987"})
    assert r.status_code == 404


def test_browse_on_a_file_browses_its_parent(tmp_path, png_path):
    f = tmp_path / "scan.png"
    f.write_bytes(png_path.read_bytes())
    r = client.get("/api/browse", params={"path": str(f)}).json()
    assert r["path"] == str(tmp_path.resolve())  # the folder holding the file
    assert r["supported_files"] >= 1


def test_printed_only_needs_no_api_key(png_path, monkeypatch):
    """Tesseract reads printed pages on this computer, so nobody has to sign up
    for an AI service to use it."""
    from cursbreaker import tesseract_client
    from cursbreaker.models import PixelBox, TranscribedLine

    line = TranscribedLine(text="hello world", box=PixelBox(x0=50, y0=50, x1=120, y1=62))
    monkeypatch.setattr(tesseract_client, "require_available", lambda: None)
    monkeypatch.setattr(tesseract_client, "transcribe_page", lambda image, lang: [line])
    client.post("/api/settings", json={"content_type": "text"})
    with open(png_path, "rb") as fh:
        up = client.post("/api/upload", files={"files": ("p.png", fh, "image/png")}).json()
    started = client.post("/api/process", json={"file_ids": [up["files"][0]["id"]]})
    assert started.status_code == 200, started.text
    status = _wait_done(started.json()["job_id"])
    assert status["status"] == "done" and status["tokens"]["calls"] == 0
    assert client.get(status["results"][0]["txt"]).text == "hello world"


def test_a_sleeping_computer_is_not_a_closed_browser(monkeypatch):
    """After hours asleep, the page can't have pinged. Quitting then would end the
    session under someone's hands."""
    clock = {"now": 1000.0, "naps": 0}
    quits = []

    class Stop(Exception):
        pass

    def sleep(seconds):
        clock["naps"] += 1
        clock["now"] += seconds + (3 * 3600 if clock["naps"] == 2 else 0)  # the lid was closed
        if clock["naps"] > 5:
            raise Stop

    threads = []
    monkeypatch.setattr(server.time, "time", lambda: clock["now"])
    monkeypatch.setattr(server.time, "sleep", sleep)
    monkeypatch.setattr(server, "_AUTOSHUTDOWN_STARTED", False)
    monkeypatch.setattr(server, "_quit_process", lambda: quits.append(clock["now"]))
    monkeypatch.setattr(
        server.threading, "Thread", lambda target, **kw: type("T", (), {"start": lambda s: threads.append(target)})()
    )
    server.start_autoshutdown(grace_seconds=180, poll_seconds=2)
    monkeypatch.setattr(server, "_LAST_PING_AT", clock["now"])
    with pytest.raises(Stop):
        threads[0]()
    assert not quits


def test_the_logo_is_there_and_not_read_out():
    page = client.get("/").text
    assert re.search(r'<img class="logo" src="/static/logo\.svg" alt=""', page)
    for name in ("logo.svg", "favicon.svg", "favicon.png"):
        assert f"/static/{name}" in page
        assert client.get(f"/static/{name}").headers["content-type"].startswith("image/")
