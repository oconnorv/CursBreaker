"""Run the tests of the page's scripts under pytest, so that they execute in CI.

The actual assertions live in the .mjs files, which load the scripts into a page without
a browser (tests/js/page.mjs); this just shells out to `node` and fails if any of them
exits non-zero. Skips cleanly when `node` isn't on PATH (it is on CI's ubuntu image).
"""
import json
import shutil
import subprocess
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from cursbreaker import jobs, server
from cursbreaker.gemini_client import MockProvider

JS_DIR = Path(__file__).parent / "js"
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node not available")


def _node(*args):
    return subprocess.run(["node", *map(str, args)], capture_output=True, encoding="utf-8")


@pytest.mark.parametrize("harness", sorted(p.name for p in JS_DIR.glob("test_*.mjs")))
def test_js_harness(harness):
    proc = _node(JS_DIR / harness)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def _check_fields(sample, real, where):
    """Both have the same fields, all the way down. The first item of a list stands for
    the others."""
    if isinstance(sample, dict) and isinstance(real, dict):
        assert sample.keys() == real.keys(), where
        for name in sample:
            _check_fields(sample[name], real[name], f"{where}.{name}")
    elif sample and real and isinstance(sample, list) and isinstance(real, list):
        _check_fields(sample[0], real[0], f"{where}[0]")


def test_the_scripts_are_tested_with_what_the_server_really_says(monkeypatch, png_path):
    """They only get samples of its answers. Those have to look like the real ones, or a
    field that is renamed on one side only would go unnoticed."""
    client = TestClient(server.app)
    monkeypatch.setattr(jobs, "make_provider", lambda settings: MockProvider())
    client.post("/api/settings", json={"api_key": "AIza-test"})
    client.post("/api/clear")
    staged = client.post("/api/stage-path", json={"path": str(png_path)}).json()["files"]
    ids = {"file_ids": [f["id"] for f in staged]}
    job = client.post("/api/process", json=ids).json()["job_id"]
    for _ in range(200):
        if client.get(f"/api/jobs/{job}").json()["status"] == "done":
            break
        time.sleep(0.05)
    page = client.get(f"/api/jobs/{job}").json()["results"][0]["pages"][0]["url"]

    samples = json.loads(_node(JS_DIR / "page.mjs", "--samples").stdout)
    for name, real in {
        "providers": client.get("/api/providers"), "settings": client.get("/api/settings"),
        "staged": client.get("/api/staged"), "estimate": client.post("/api/estimate", json=ids),
        "jobs": client.get("/api/jobs"), "job": client.get(f"/api/jobs/{job}"),
        "page": client.get(page), "again": client.get(f"{page}/again"),
        "fetching": client.get("/api/fetching"),
        "browse": client.get("/api/browse", params={"path": str(png_path.parent)}),
    }.items():
        assert real.status_code == 200, name
        _check_fields(samples.pop(name), real.json(), name)
    assert not samples, "a sample that isn't compared with anything"
