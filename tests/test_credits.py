"""The credits page: everybody's license has to come along with their work."""
import re

import lxml.html
from fastapi.testclient import TestClient

from cursbreaker import credits
from cursbreaker.server import app

# Empty packages, there only so that pip replaces older versions of PyMuPDF properly.
EMPTY = {"pymupdf4llm", "pymupdf_layout"}


def test_every_library_brings_its_license():
    libraries = {lib.name: lib for lib in credits.libraries()}
    # Asked for directly, by a library, and only through an extra ("uvicorn[standard]").
    assert {"tesserocr", "pillow", "boto3", "certifi", "httptools"} <= set(libraries)
    assert {name for name, lib in libraries.items() if not lib.texts} <= EMPTY
    assert all(lib.url.startswith("https://") for lib in libraries.values())


def test_the_page_shows_them_and_credits_tesseract():
    html = TestClient(app).get("/credits").text
    page = lxml.html.fromstring(html)
    assert page.xpath("//a[@href='https://github.com/tesseract-ocr/tesseract']")
    shown = "\n".join(page.xpath("//pre/text()"))
    for words in ("Ray Smith", "Apache License", "PYTHON SOFTWARE FOUNDATION LICENSE", "The FreeType Project",
                  "Bitstream", "Mozilla Public License", "Leptonica", "John MacFarlane"):
        assert words in shown, words
    assert len(page.xpath("//details")) > 40
    assert "<!-- libraries -->" not in html
    ids = page.xpath("//@id")
    assert len(ids) == len(set(ids))
    for link in page.xpath("//a[@target='_blank']"):
        assert "(in a new tab)" in link.text_content()


def test_the_start_page_leads_there():
    page = lxml.html.fromstring(TestClient(app).get("/").text)
    (footer,) = page.xpath("//footer")
    assert footer.xpath(".//a[@href='/credits']")
    assert re.search(r"Print is read by\s+Tesseract", footer.text_content())
