"""The figures of the published test, and how newer ones get here."""

import json
import os
import time
from datetime import date, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from cursbreaker import figures, jobs, server
from cursbreaker.pricing import pricing_for

client = TestClient(server.app)


def _file(day="2030-01-02", **changes):
    data = json.loads(figures._SHIPPED.read_text("utf-8"))
    data["date"] = day
    data["models"]["gemini-3.8-flash"]["words_right"] = 99.5
    return json.dumps(data | changes)


@pytest.fixture
def asked(monkeypatch):
    """Downloads happen at once, and are counted."""
    calls = []

    class AtOnce:
        def __init__(self, target, args, daemon):
            self.start = lambda: target(*args)

    monkeypatch.setattr(figures.threading, "Thread", AtOnce)
    monkeypatch.setattr(figures, "_fetch", lambda: calls.append(1) or _file())
    return calls


def test_the_figures_that_ship_are_in_order(tmp_path):
    shipped = figures.current(tmp_path)
    assert shipped.date <= date.today() + timedelta(days=1)  # a mistyped one would stay for years
    for model, found in shipped.models.items():
        assert pricing_for(model), model
        assert 90 < found.words_right <= 100 and found.letters_wrong < 5 and found.cost > 0


def test_newer_figures_are_shown_the_next_time(asked):
    def flash():
        data = client.get("/api/models").json()
        model = next(m for m in data["models"] if m["id"] == "gemini-3.8-flash")
        return data["published_test"]["date"], model["words_right"]

    assert flash()[1] != 99.5
    assert flash() == ("2030-01-02", 99.5)
    flash()
    assert len(asked) == 1  # once a week is enough
    old = time.time() - 8 * 24 * 3600
    os.utime(jobs.workspace() / "published_test.json", (old, old))
    figures._tried_at = old
    flash()
    assert len(asked) == 2


def test_it_does_not_ask_if_the_person_does_not_want_that(asked):
    client.post("/api/settings", json={"update_figures": False})
    client.get("/api/models")
    assert not asked
    assert client.post("/api/settings/recommended").json()["update_figures"] is False


def test_older_figures_do_not_replace_those_that_ship(tmp_path):
    (tmp_path / "published_test.json").write_text(_file("2020-01-01"))
    assert figures.current(tmp_path).date.year > 2020


@pytest.mark.parametrize("answer", [
    "", "<html>", _file(url="javascript:alert(1)"), _file(models={}),
    _file(models={"gpt-6-luna": {"words_right": 101, "letters_wrong": 1, "cost": 1}}),
])
def test_what_is_not_in_order_is_not_kept(tmp_path, asked, monkeypatch, answer):
    monkeypatch.setattr(figures, "_fetch", lambda: asked.append(1) or answer)
    figures.look_for_newer(tmp_path)
    assert len(asked) == 1 and not list(tmp_path.glob("published_test.json*"))
    figures.look_for_newer(tmp_path)
    assert len(asked) == 1  # not again right away
    (tmp_path / "published_test.json").write_text(answer)
    assert figures.current(tmp_path).date.year < 2030


def test_what_downloads_them_comes_with_the_program():
    # It once was a requirement of the tests only, so that packages came without it.
    project = (Path(__file__).parents[1] / "pyproject.toml").read_text("utf-8")
    required = project.partition("\ndependencies = [")[2].partition("\n]")[0]
    assert '"httpx' in required
