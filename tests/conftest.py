import os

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
    from cursbreaker import cloud, figures, jobs, server, tesseract_client
    from cursbreaker.providers import PROVIDERS

    for info in PROVIDERS.values():
        for name in info.env_vars:
            monkeypatch.delenv(name, raising=False)
    # Nor does any get at a cloud that whoever runs them is signed in to.
    for name in [n for n in os.environ if n.startswith(("AWS_", "AZURE_", "GOOGLE_", "CLOUDSDK_"))]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "no-aws"))
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-aws-config"))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.setenv("CLOUDSDK_CONFIG", str(tmp_path / "no-gcloud"))
    monkeypatch.setenv("NO_GCE_CHECK", "true")
    monkeypatch.setenv("AZURE_CONFIG_DIR", str(tmp_path / "no-azure"))
    monkeypatch.setattr(cloud, "_STORES", {})
    monkeypatch.setattr(server, "FETCHING", server.Fetching())
    monkeypatch.setattr(figures, "_fetch", lambda: "")  # no test asks the internet
    monkeypatch.setattr(figures, "_tried_at", 0.0)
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
