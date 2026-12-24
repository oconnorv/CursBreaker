import pymupdf
import pytest
from PIL import Image, ImageDraw


@pytest.fixture(autouse=True)
def isolated_config(tmp_path, monkeypatch):
    """Keep tests away from the real settings, any ambient API keys, languages for
    Tesseract that happen to be on this computer, and above all from the batches and the
    documents of whoever runs them."""
    monkeypatch.setenv("CURSBREAKER_CONFIG", str(tmp_path / "settings.json"))
    monkeypatch.setenv("CURSBREAKER_WORK_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("CURSBREAKER_RESULTS_DIR", str(tmp_path / "Documents"))
    from cursbreaker import jobs, server, tesseract_client
    from cursbreaker.providers import PROVIDERS

    for info in PROVIDERS.values():
        for name in info.env_vars:
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(jobs, "_WORKSPACE", None)  # opened when it is first needed
    monkeypatch.setattr(jobs, "JOBS", {})
    monkeypatch.setattr(server, "STAGED", {})
    monkeypatch.setattr(tesseract_client, "_DATA_ELSEWHERE", ())
    monkeypatch.setattr(tesseract_client, "languages_dir", lambda: tmp_path / "languages")


@pytest.fixture
def png_path(tmp_path):
    img = Image.new("RGB", (800, 600), "white")
    draw = ImageDraw.Draw(img)
    draw.text((50, 50), "hello world", fill="black")
    p = tmp_path / "sample.png"
    img.save(p)
    return p


@pytest.fixture
def pdf_path(tmp_path):
    doc = pymupdf.open()
    for i in range(2):
        page = doc.new_page(width=612, height=792)
        page.insert_text((72, 72), f"Page {i + 1} text")
    p = tmp_path / "doc.pdf"
    doc.save(p)
    doc.close()
    return p
