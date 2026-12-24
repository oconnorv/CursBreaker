"""What a screen reader finds in a searchable PDF: its structure, title and language."""

import re

import pymupdf
import pytest
from PIL import Image

from cursbreaker import searchable_pdf
from cursbreaker.images import OutputImage
from cursbreaker.models import PageResult, PixelBox, TranscribedLine
from cursbreaker.searchable_pdf import (
    write_searchable_pdf_from_images,
    write_searchable_pdf_over_source,
)

SIZE = 600, 800


def _page(*lines):
    """A page with these lines. One that begins with ¶ begins a paragraph."""
    return PageResult(
        image_name="p.jpg", width=SIZE[0], height=SIZE[1], plain_text="", lines=[
            TranscribedLine(
                text=text.lstrip("¶"), new_paragraph=text.startswith("¶"),
                box=PixelBox(x0=50, y0=50 + 40 * i, x1=400, y1=80 + 40 * i),
            )
            for i, text in enumerate(lines)
        ],
    )


LETTER = _page("Dear Mary,", "¶I am well and hope", "you are too.", "¶Your William")
SPOKEN = [["Dear Mary,"], ["I am well and hope", "you are too."], ["Your William"]]


@pytest.fixture
def scan(tmp_path):
    """A PDF of three pages with something on them."""
    path = tmp_path / "scan.pdf"
    with pymupdf.open() as doc:
        for i in range(3):
            doc.new_page(width=SIZE[0], height=SIZE[1]).draw_rect((10, 10, 90, 90 + i), fill=(0,))
        doc.save(path)
    return path


class Read:
    """A PDF the way a screen reader goes through it: from the root of its structure to
    the pieces of content with the numbers it gives."""

    def __init__(self, path):
        with pymupdf.open(path) as self.doc:
            catalog = self.doc.pdf_catalog()
            self.root = self._xrefs(catalog, "StructTreeRoot")
            self.tagged = self.doc.xref_get_key(catalog, "MarkInfo/Marked")[1] == "true"
            self.language = self.doc.xref_get_key(catalog, "Lang")[1]
            self.shows_title = self.doc.xref_get_key(
                catalog, "ViewerPreferences/DisplayDocTitle")[1] == "true"
            self.title = self.doc.metadata["title"]
            self.about = self.doc.get_xml_metadata()
            self.content = [page.read_contents() for page in self.doc]
            self.streams = [len(page.get_contents()) for page in self.doc]
            self.pages = self._pages() if self.root else None

    def _key(self, xref, key):
        return self.doc.xref_get_key(xref, key)[1]

    def _xrefs(self, xref, key):
        return [int(n) for n in re.findall(r"(\d+) 0 R", self._key(xref, key))]

    def _pages(self):
        (whole,) = self._xrefs(self.root[0], "K")
        assert self._key(whole, "S") == "/Document"
        (tree,) = self._xrefs(self.root[0], "ParentTree")
        numbers = re.findall(r"(\d+) (\d+) 0 R", self._key(tree, "Nums"))
        owners = {int(at): [int(n) for n in re.findall(r"(\d+) 0 R", self.doc.xref_object(int(x)))]
                  for at, x in numbers}
        pages = []
        for at, section in enumerate(self._xrefs(whole, "K")):
            assert self._key(section, "S") == "/Sect" and self._xrefs(section, "P") == [whole]
            page = self.doc[at]
            assert self._key(page.xref, "StructParents") == str(at)
            said, owned = [], []
            for part in self._xrefs(section, "K"):
                assert self._xrefs(part, "Pg") == [page.xref]
                assert self._xrefs(part, "P") == [section]
                pieces = [int(n) for n in re.findall(r"\d+", self._key(part, "K"))]
                owned += [(n, part) for n in pieces]
                if self._key(part, "S") == "/Figure":
                    said.append(self._key(part, "Alt"))
                else:
                    assert self._key(part, "S") == "/P"
                    said.append([self._piece(at, n) for n in pieces])
            # From a piece of the page back to what it belongs to.
            assert owners[at] == [part for _, part in sorted(owned)]
            pages.append(said)
        return pages

    def _piece(self, page, number):
        (piece,) = re.findall(rb"/P <</MCID %d>> BDC\n(.*?)EMC" % number, self.content[page], re.S)
        font = searchable_pdf._overlay_font()
        letters = {font.has_glyph(c): chr(c) for c in font.valid_codepoints()}
        glyphs = b"".join(re.findall(rb"<([0-9a-f]+)> Tj", piece))
        return "".join(
            letters[int(glyphs[i:i + 4], 16)] for i in range(0, len(glyphs), 4)
        ).rstrip()


def test_it_is_read_paragraph_by_paragraph(scan, tmp_path):
    out = tmp_path / "out.pdf"
    write_searchable_pdf_over_source(
        scan, [LETTER, _page("Two")], out, title="Letter to Mary", language="de")
    read = Read(out)
    # The third page hasn't been read yet, and its picture isn't passed over in silence.
    assert read.pages == [SPOKEN, [["Two"]], ["Page 3, without a transcription."]]
    assert read.tagged and read.language == "de"
    assert read.title == "Letter to Mary" and read.shows_title
    assert "<rdf:li xml:lang=\"x-default\">Letter to Mary</rdf:li>" in read.about


def test_a_pdf_made_from_images_can_be_read_aloud_too(tmp_path):
    images = [OutputImage(*SIZE, image=Image.new("RGB", SIZE, "white"))] * 2
    out = tmp_path / "out.pdf"
    write_searchable_pdf_from_images(
        images, [LETTER, _page()], out, title="M & W <1862>", language="en")
    read = Read(out)
    assert read.pages == [SPOKEN, ["Page 2, without a transcription."]]
    assert read.title == "M & W <1862>" and "M &amp; W &lt;1862&gt;" in read.about


def test_the_scan_is_passed_over_where_there_is_text(scan, tmp_path):
    out = tmp_path / "out.pdf"
    write_searchable_pdf_over_source(scan, [LETTER], out)
    first, second, _ = Read(out).content
    before, _, after = first.partition(b"EMC")
    assert before.startswith(b"/Artifact BMC") and b" re" in before  # the drawing
    assert after.count(b"BDC") == after.count(b"EMC") == after.count(b"/P ") == 4
    assert second.startswith(b"/Figure <</MCID 0>> BDC") and second.count(b"EMC") == 1


def test_words_in_another_script_are_read_in_their_place(scan, tmp_path):
    out = tmp_path / "out.pdf"
    write_searchable_pdf_over_source(scan, [_page("One 書簡 more", "and two")], out)
    (text,), *_ = Read(out).pages
    assert [line.split() for line in text] == [["One", "more"], ["and", "two"]]  # ours alone
    content = Read(out).content[0]
    line = content.partition(b"/P <</MCID 0>> BDC")[2].partition(b"EMC")[0]
    assert line.count(b"BT") == 3  # the Chinese between the others, within the same line


def test_corrections_replace_both_the_text_and_the_structure(scan, tmp_path):
    out = tmp_path / "out.pdf"
    write_searchable_pdf_over_source(scan, [LETTER, LETTER], out, title="Letter")
    first = Read(out)
    for text in ("Dear Molly,", "Dear Martha,"):
        write_searchable_pdf_over_source(
            out, [_page(text), LETTER], out, title="Another name")
        read = Read(out)
        assert read.pages == [[[text]], SPOKEN, ["Page 3, without a transcription."]]
        assert read.streams == first.streams and read.title == "Letter"
    with pymupdf.open(out) as doc:
        assert doc[0].get_text().split() == ["Dear", "Martha,"]


def test_what_a_scan_leaves_behind_does_not_move_the_text(tmp_path):
    # Some programs change the scale of a page and never change it back.
    path, out = tmp_path / "scan.pdf", tmp_path / "out.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=SIZE[0], height=SIZE[1])
        page.draw_rect((10, 10, 90, 90))
        doc.update_stream(page.get_contents()[0], b"q 0.24 0 0 0.24 0 0 cm 5 5 90 90 re f")
        doc.save(path)
    for source in (path, out, out):
        write_searchable_pdf_over_source(source, [_page("Barrel")], out)
        with pymupdf.open(out) as doc:
            (hit,) = doc[0].search_for("Barrel")
            assert abs(hit.x0 - 50) < 2 and abs(hit.y0 - 50) < 2
        assert Read(out).streams == [5]  # nothing piles up


def test_a_structure_that_was_there_before_is_kept(scan, tmp_path):
    out = tmp_path / "out.pdf"
    with pymupdf.open(scan) as doc:
        root = doc.get_new_xref()
        doc.update_object(root, "<</Type/StructTreeRoot>>")
        doc.xref_set_key(doc.pdf_catalog(), "StructTreeRoot", f"{root} 0 R")
        doc.xref_set_key(doc.pdf_catalog(), "Lang", "(fr)")
        doc.set_metadata({"title": "Une lettre", "author": "Marie"})
        doc.saveIncr()
    write_searchable_pdf_over_source(scan, [LETTER], out, title="Letter", language="en")
    with pymupdf.open(out) as doc:
        assert doc.xref_get_key(doc.pdf_catalog(), "StructTreeRoot")[1] == f"{root} 0 R"
        assert b"MCID" not in doc[0].read_contents() and doc[0].search_for("Mary")
        assert doc.metadata["title"] == "Une lettre" and doc.metadata["author"] == "Marie"
        assert doc.xref_get_key(doc.pdf_catalog(), "Lang")[1] == "fr"


def test_an_archival_pdf_does_not_get_a_title_that_makes_it_invalid(scan, tmp_path):
    # In PDF/A, the title has to be the same in two places, and we only change one.
    out = tmp_path / "out.pdf"
    about = '<x:xmpmeta xmlns:x="adobe:ns:meta/"><pdfaid:part>2</pdfaid:part></x:xmpmeta>'
    with pymupdf.open(scan) as doc:
        doc.set_xml_metadata(about)
        doc.saveIncr()
    write_searchable_pdf_over_source(scan, [LETTER], out, title="Letter", language="en")
    read = Read(out)
    assert not read.title and read.about == about
    assert read.pages[0] == SPOKEN and read.language == "en"


def test_viewer_settings_in_an_object_of_their_own(scan, tmp_path):
    out = tmp_path / "out.pdf"
    with pymupdf.open(scan) as doc:
        settings = doc.get_new_xref()
        doc.update_object(settings, "<</FitWindow true>>")
        doc.xref_set_key(doc.pdf_catalog(), "ViewerPreferences", f"{settings} 0 R")
        doc.saveIncr()
    write_searchable_pdf_over_source(scan, [LETTER], out)
    with pymupdf.open(out) as doc:
        assert doc.xref_get_key(settings, "FitWindow")[1] == "true"
        assert doc.xref_get_key(settings, "DisplayDocTitle")[1] == "true"


def test_a_page_with_nothing_on_it(tmp_path):
    path, out = tmp_path / "empty.pdf", tmp_path / "out.pdf"
    with pymupdf.open() as doc:
        doc.new_page()
        doc.new_page()
        doc.save(path)
    write_searchable_pdf_over_source(path, [_page(), LETTER], out)
    assert Read(out).pages == [[], SPOKEN]
