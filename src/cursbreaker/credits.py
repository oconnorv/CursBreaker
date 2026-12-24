"""Whose work CursBreaker is built on, and the licenses it came under.

Nearly all of those licenses ask that their text goes along with every copy. The list is
made from what is installed, so that it is never out of date. ``packaging/cursbreaker.spec``
puts the same files into the standalone builds, where people have no other way to see them.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from functools import lru_cache
from html import escape
from importlib import metadata
from pathlib import Path

from packaging.requirements import Requirement

_HERE = Path(__file__).parent
_LICENSE_FILE = re.compile(r"(licen[cs]es?|copying|notices?|authors|thirdpartynotices)\b(?!.*\.(py|pyc|json|gz)$)", re.I)

# In the standalone builds too, though CursBreaker doesn't ask for them itself.
BUILT_IN = ("setuptools", "pyinstaller")


@dataclass(frozen=True)
class Library:
    name: str
    version: str
    license: str  # its name, as short as the library gives it
    url: str
    texts: tuple[str, ...]


def _key(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def distributions() -> list[metadata.Distribution]:
    """Everything CursBreaker needs on this computer, and what that needs in turn."""
    found: dict[str, metadata.Distribution] = {}
    done: set[tuple[str, str]] = set()
    todo = [("cursbreaker", "")] + [(name, "") for name in BUILT_IN if getattr(sys, "frozen", False)]
    while todo:
        name, extra = todo.pop()
        if (_key(name), extra) in done:
            continue
        done.add((_key(name), extra))
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue  # not there for this kind of computer
        found[_key(name)] = dist
        for text in dist.requires or []:
            need = Requirement(text)
            if need.marker is None or need.marker.evaluate({"extra": extra}):
                todo += [(need.name, e) for e in ("", *need.extras)]
    found.pop("cursbreaker", None)
    return [found[key] for key in sorted(found)]


def license_files(dist: metadata.Distribution) -> list[metadata.PackagePath]:
    return [f for f in dist.files or [] if _LICENSE_FILE.match(f.name)]


def _license_name(about) -> str:
    said = about.get("License-Expression") or about.get("License") or ""
    if said and "\n" not in said and len(said) <= 80 and not said.startswith("Copyright"):
        return said
    kinds = [c.split(" :: ")[-1] for c in about.get_all("Classifier") or [] if c.startswith("License ::")]
    return ", ".join(kinds)


def _url(about) -> str:
    links = {}
    for line in about.get_all("Project-URL") or []:
        label, _, url = line.partition(",")
        links[label.strip().lower()] = url.strip()
    for url in (about.get("Home-page"), *(links.get(k) for k in ("homepage", "home", "source", "repository", "source code"))):
        if url and url.startswith("https://"):
            return url
    return f"https://pypi.org/project/{about['Name']}/"


def _read(path) -> str:
    try:
        return Path(path).read_text("utf-8", errors="replace").strip()
    except OSError:
        return ""


@lru_cache(maxsize=1)
def libraries() -> tuple[Library, ...]:
    out = []
    for dist in distributions():
        about = dist.metadata
        texts = dict.fromkeys(_read(dist.locate_file(f)) for f in license_files(dist))
        out.append(Library(about["Name"], dist.version, _license_name(about), _url(about),
                           tuple(text for text in texts if text)))
    return tuple(out)


def _entry(title: str, texts) -> str:
    pre = "".join(f'<pre class="license-text">{escape(text)}</pre>' for text in texts)
    return f'<li><details class="more"><summary>{title}</summary>{pre}</details></li>'


def page() -> str:
    """The page with all of this, ready to be shown."""
    ours = [
        ("Tesseract and the libraries in it", ("licenses/tesseract.txt", "tessdata/LICENSE.tessdata")),
        ("What MuPDF contains", ("licenses/mupdf.txt",)),
        ("DejaVu Sans, the font in searchable PDFs", ("fonts/LICENSE.dejavu",)),
        ("Python", ("licenses/python.txt",)),
    ]
    entries = [_entry(escape(title), [_read(_HERE / f) for f in files]) for title, files in ours]
    for lib in libraries():
        title = escape(f"{lib.name} {lib.version}" + (f": {lib.license}" if lib.license else ""))
        link = (f'<a href="{escape(lib.url)}" target="_blank" rel="noopener noreferrer">'
                f"{escape(lib.name)}'s own page (in a new tab)</a>")
        if lib.texts:
            entries.append(_entry(title, lib.texts).replace("</summary>", f"</summary><p>{link}</p>", 1))
        else:
            entries.append(f"<li><p>{title}. {link}</p></li>")
    template = (_HERE / "static" / "credits.html").read_text("utf-8")
    return template.replace("<!-- libraries -->", "\n".join(entries))
