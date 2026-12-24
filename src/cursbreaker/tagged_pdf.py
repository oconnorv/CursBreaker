"""The part of a searchable PDF that is for the ear.

A program that reads a PDF aloud doesn't go by what is seen on a page. It follows the
document's structure: a tree of its parts in the order they are read, in which every
paragraph points to pieces of the page's content that have been marked for it. Without
one ("untagged") it has to guess, and some don't read the text at all.

``searchable_pdf`` marks the lines while it writes them, and tells which of them make up
a paragraph. The rest is done here: the scan is marked as something to pass over,
since the text says what is on it, and the tree is built, with the title and the
language of the document. A page without any text counts as a picture, with a few words
in its place that say so.

A PDF that came with a structure of its own keeps that one, and doesn't get ours.
"""

from __future__ import annotations

from html import escape

import pymupdf

_OURS = "CursBreaker"  # a key in every object made here, to find it by later on


def claim(doc: pymupdf.Document, xref: int) -> None:
    doc.xref_set_key(xref, _OURS, "true")


def is_ours(doc: pymupdf.Document, xref: int) -> bool:
    return doc.xref_get_key(xref, _OURS)[1] == "true"


def can_be_tagged(doc: pymupdf.Document) -> bool:
    """Whether there is no structure yet, or one that was made here before."""
    kind, value = doc.xref_get_key(doc.pdf_catalog(), "StructTreeRoot")
    return kind == "null" or kind == "xref" and is_ours(doc, int(value.split()[0]))


def new_stream(doc: pymupdf.Document, content: str) -> int:
    """A piece of page content, for ``set_contents``."""
    xref = _new(doc, "<<>>")
    doc.update_stream(xref, content.encode("latin-1"), new=True)
    claim(doc, xref)
    return xref


def set_contents(page: pymupdf.Page, streams: list[int]) -> None:
    page.parent.xref_set_key(page.xref, "Contents", f"[{_refs(streams)}]")


def marked(number: int, content: str) -> str:
    """A line of a page's text, with a number that no other one on the page has."""
    return f"/P <</MCID {number}>> BDC\n{content}EMC\n"


class ScanMarks:
    """Marks what was on the pages of one document. They all share the same streams."""

    def __init__(self, doc: pymupdf.Document):
        self.doc = doc
        self._made: dict[str, int] = {}

    def around(self, streams: list[int], has_text: bool) -> list[int]:
        """Something to pass over if there is text, or else a picture."""
        if not streams:
            return []
        begin = "/Artifact BMC\n" if has_text else "/Figure <</MCID 0>> BDC\n"
        return [self._stream(begin), *streams, self._stream("\nEMC\n")]

    def _stream(self, content: str) -> int:
        if content not in self._made:
            self._made[content] = new_stream(self.doc, content)
        return self._made[content]


def _new(doc: pymupdf.Document, content: str) -> int:
    xref = doc.get_new_xref()
    doc.update_object(xref, content)
    return xref


def add_structure(doc: pymupdf.Document, spoken: list[list[list[int]]], title: str) -> None:
    """``spoken`` has the paragraphs of every page, each as the numbers its lines were
    marked with."""
    text = pymupdf.get_pdf_str
    root, whole = _new(doc, "<<>>"), _new(doc, "<<>>")
    parts, owners = [], []
    for at, (page, paragraphs) in enumerate(zip(doc, spoken)):
        part = _new(doc, "<<>>")
        shared = f"/Type/StructElem/P {part} 0 R/Pg {page.xref} 0 R"
        kids, owner_of = [], {}
        for numbers in paragraphs:
            kids.append(_new(doc, f"<<{shared}/S/P/K[{' '.join(map(str, numbers))}]>>"))
            owner_of.update(dict.fromkeys(numbers, kids[-1]))
        if not kids and page.get_contents():  # see ScanMarks
            x0, y0, x1, y1 = page.mediabox
            words = text(f"Page {at + 1}, without a transcription.")
            kids.append(_new(
                doc, f"<<{shared}/S/Figure/K 0/Alt{words}/Lang(en)"
                f"/A<</O/Layout/Placement/Block/BBox[{x0:g} {y0:g} {x1:g} {y1:g}]>>>>",
            ))
            owner_of[0] = kids[-1]
        doc.update_object(part, (
            f"<</Type/StructElem/S/Sect/P {whole} 0 R/T{text(f'Page {at + 1}')}"
            f"/K[{_refs(kids)}]>>"
        ))
        parts.append(part)
        doc.xref_set_key(page.xref, "StructParents", str(at))
        owners.append(_new(doc, f"[{_refs(owner_of[n] for n in sorted(owner_of))}]"))
    doc.update_object(
        whole, f"<</Type/StructElem/S/Document/P {root} 0 R/T{text(title)}/K[{_refs(parts)}]>>"
    )
    by_page = " ".join(f"{at} {xref} 0 R" for at, xref in enumerate(owners))
    tree = _new(doc, f"<</Nums[{by_page}]>>")
    doc.update_object(root, (
        f"<</Type/StructTreeRoot/K {whole} 0 R/ParentTree {tree} 0 R"
        f"/ParentTreeNextKey {len(owners)}/{_OURS} true>>"
    ))
    catalog = doc.pdf_catalog()
    doc.xref_set_key(catalog, "StructTreeRoot", f"{root} 0 R")
    doc.xref_set_key(catalog, "MarkInfo", "<</Marked true>>")


def _refs(xrefs) -> str:
    return " ".join(f"{xref} 0 R" for xref in xrefs)


def name_document(doc: pymupdf.Document, title: str, language: str) -> None:
    """Give it a title, to be shown and read out instead of the name of the file, and
    its language, which decides how it is pronounced. What it has already is kept."""
    catalog = doc.pdf_catalog()
    if doc.xref_get_key(catalog, "Lang")[0] == "null" and language:
        doc.xref_set_key(catalog, "Lang", pymupdf.get_pdf_str(language))
    kind, value = doc.xref_get_key(catalog, "ViewerPreferences")
    if kind == "xref":
        doc.xref_set_key(int(value.split()[0]), "DisplayDocTitle", "true")
    else:
        doc.xref_set_key(catalog, "ViewerPreferences/DisplayDocTitle", "true")
    described = doc.get_xml_metadata()
    # In an archival PDF (PDF/A) the title has to be the same in both places, or to be
    # missing from both.
    if title and not (doc.metadata or {}).get("title") and "pdfaid" not in described:
        doc.set_metadata({"title": title})
    if not described:
        doc.set_xml_metadata(_XMP.format(
            title=escape((doc.metadata or {}).get("title") or title), language=escape(language)
        ))


_XMP = """<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about="" xmlns:dc="http://purl.org/dc/elements/1.1/">
   <dc:title><rdf:Alt><rdf:li xml:lang="x-default">{title}</rdf:li></rdf:Alt></dc:title>
   <dc:language><rdf:Bag><rdf:li>{language}</rdf:li></rdf:Bag></dc:language>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>"""
