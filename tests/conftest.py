import pymupdf
import pytest
from PIL import Image, ImageDraw


@pytest.fixture(autouse=True)
def isolated_config(tmp_path, monkeypatch):
    """Keep tests away from the real user config, any ambient API keys, and
    languages for Tesseract that happen to be on this computer."""
    monkeypatch.setenv("CURSBREAKER_CONFIG", str(tmp_path / "settings.json"))
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    from cursbreaker import tesseract_client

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
