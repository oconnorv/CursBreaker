"""Read printed text on this computer, with Tesseract.

Tesseract is built in: the ``tesserocr`` package holds the whole engine, so there
is no program to install or to look for. It costs nothing, needs no network, and
says where every word is and how sure it is of it.

* :func:`status` -- whether it works here, its version and its languages.
* :func:`transcribe_page` -- read a whole page, column by column.
* :func:`transcribe_region` -- read a piece of a page.

There is no ready-made engine for a few kinds of computer (see pyproject.toml).
Everything but print works there without it, so it is loaded only when needed.
"""

from __future__ import annotations

import logging
import os
import platform
import shutil
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image
from platformdirs import user_data_dir

from .layout import Zone, find_zones
from .models import OcrWord, PixelBox, TranscribedLine

log = logging.getLogger(__name__)

# How Tesseract is to take the image it is given.
_COLUMN = 4  # one column, whose type may vary in size
_BLOCK = 6  # one even block of lines, tables included: read straight across

# Paper to add around a column, in pixels. Tesseract misses letters at the edge.
_MARGIN = 12
# It refuses images that are wider or taller than this.
_LARGEST = 32767

# English comes with CursBreaker. A Tesseract that was installed separately may
# have brought other languages; they work here too.
_OUR_DATA = Path(__file__).parent / "tessdata"
_DATA_ELSEWHERE = (
    "$TESSDATA_PREFIX",
    "/usr/share/tesseract-ocr/5/tessdata",
    "/usr/share/tesseract-ocr/4.00/tessdata",
    "/usr/share/tessdata",
    "/usr/local/share/tessdata",
    "/opt/homebrew/share/tessdata",
    r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tessdata",
    r"%ProgramFiles%\Tesseract-OCR\tessdata",
)
# Files that look like languages and aren't: page orientation, equations.
_NOT_LANGUAGES = {"osd", "equ"}


@dataclass
class TesseractStatus:
    """Whether print can be read on this computer, and in which languages."""

    installed: bool
    version: str = ""
    languages: list[str] = field(default_factory=list)
    languages_dir: str = ""  # where people can add more
    error: str = ""  # what to tell the user when it isn't installed


# --------------------------------------------------------------------------- #
# The engine and its languages
# --------------------------------------------------------------------------- #
def status() -> TesseractStatus:
    try:
        import tesserocr
    except Exception as exc:  # also when a library in it doesn't load
        return TesseractStatus(installed=False, error=_why_missing(exc))
    languages = {f.stem for d in _data_folders() for f in d.glob("*.traineddata")}
    return TesseractStatus(
        installed=True,
        version=tesserocr.tesseract_version().split("\n")[0].removeprefix("tesseract "),
        languages=sorted(languages - _NOT_LANGUAGES),
        languages_dir=str(languages_dir()),
    )


def is_available() -> bool:
    return status().installed


def require_available() -> None:
    """Raise an error that says what to do if print can't be read here."""
    st = status()
    if not st.installed:
        raise RuntimeError(st.error)


def _why_missing(exc: Exception) -> str:
    part = "Tesseract, the part of CursBreaker that reads print,"
    release = platform.release().split(".")[0]
    if sys.platform == "darwin" and release.isdigit() and int(release) < 24:
        return f"{part} needs macOS 15 or later."
    if sys.platform == "win32" and platform.machine() != "AMD64":
        return f"{part} isn't available for Python on this kind of Windows computer ({platform.machine()})."
    return f"{part} is missing or damaged ({exc}). Install CursBreaker again, then restart it."


def languages_dir() -> Path:
    """The folder where people can add languages: one ``.traineddata`` file each."""
    return Path(user_data_dir("CursBreaker", appauthor=False)) / "tesseract" / "tessdata"


def _data_folders() -> list[Path]:
    """Where to look for languages. What people have added themselves comes first."""
    elsewhere = (Path(os.path.expandvars(folder)) for folder in _DATA_ELSEWHERE)
    return [d for d in (languages_dir(), _OUR_DATA, *elsewhere) if d.is_dir()]


_gathered: dict[str, tempfile.TemporaryDirectory] = {}
_gathering = threading.Lock()


def _data_folder(lang: str) -> Path:
    """The folder with the data for a language, or for several (``eng+fra``)."""
    names = [f"{code}.traineddata" for code in lang.split("+")]
    folders = _data_folders()
    for folder in folders:
        if all((folder / name).is_file() for name in names):
            return folder
    found = {name: next((d / name for d in folders if (d / name).is_file()), None) for name in names}
    missing = [name for name, file in found.items() if file is None]
    if missing:
        raise RuntimeError(
            f"Tesseract has no data for the language “{lang}”. It has: {', '.join(status().languages)}. "
            f"To add a language, put its file ({', '.join(missing)}, from "
            f"https://github.com/tesseract-ocr/tessdata_fast) into the folder {languages_dir()}"
        )
    with _gathering:  # Tesseract wants them side by side
        if lang not in _gathered:
            together = tempfile.TemporaryDirectory(prefix="cursbreaker-tessdata-")
            for name, file in found.items():
                shutil.copy(file, Path(together.name) / name)
            _gathered[lang] = together
        return Path(_gathered[lang].name)


def _name_for_engine(folder: Path) -> bytes:
    """A folder's name as Tesseract needs it. On Windows it knows only the letters
    of the country the computer is set up for, but a folder with others in its name
    has a short name as well, without them."""
    if sys.platform != "win32":
        return os.fsencode(folder)
    try:
        return str(folder).encode("mbcs")
    except UnicodeEncodeError:
        import ctypes

        short = ctypes.create_unicode_buffer(32768)
        ctypes.windll.kernel32.GetShortPathNameW(str(folder), short, len(short))
        return short.value.encode("mbcs")


_this_thread = threading.local()


def _engine(lang: str):
    """This thread's own engine. Getting one ready takes a moment, so it's kept."""
    lang = "".join(lang.split()) or "eng"
    if getattr(_this_thread, "lang", None) != lang:
        import tesserocr

        folder = _data_folder(lang)
        _this_thread.lang = _this_thread.engine = None
        try:
            engine = tesserocr.PyTessBaseAPI(
                path=_name_for_engine(folder), lang=lang, variables={"debug_file": os.devnull}
            )
        except RuntimeError as exc:
            raise RuntimeError(f"Tesseract couldn't load the language “{lang}” from {folder}") from exc
        _this_thread.lang, _this_thread.engine = lang, engine
    return _this_thread.engine


# --------------------------------------------------------------------------- #
# Reading
# --------------------------------------------------------------------------- #
def transcribe_page(image: Image.Image, *, lang: str = "eng") -> list[TranscribedLine]:
    """Read a page of print. Where it is set in columns, they are read one after
    the other, and each becomes a block of text of its own."""
    try:
        zones = find_zones(image)
    except Exception:
        log.exception("Couldn't look for columns, so the page is read straight across")
        zones = []
    if len(zones) < 2:
        return transcribe_region(image, lang=lang)

    def read(zone: Zone) -> list[TranscribedLine]:
        corner = (zone.box.x0 - _MARGIN, zone.box.y0 - _MARGIN)
        return transcribe_region(zone.cut_from(image, _MARGIN), lang=lang, psm=_COLUMN, offset=corner)

    with ThreadPoolExecutor(min(len(zones), 8, os.cpu_count() or 1)) as pool:
        columns = [lines for lines in pool.map(read, zones) if lines]
    for lines in columns[1:]:
        lines[0].new_block = lines[0].new_paragraph = True
    return [line for lines in columns for line in lines]


def transcribe_region(
    image: Image.Image,
    *,
    lang: str = "eng",
    psm: int = _BLOCK,
    offset: tuple[int, int] = (0, 0),
) -> list[TranscribedLine]:
    """Read ``image``, which may be a piece of a page. ``offset`` is where on the
    page its corner is; the lines come back with their places on the page."""
    if max(image.size) > _LARGEST:
        raise RuntimeError(
            f"This page is {image.width} by {image.height} pixels, more than the {_LARGEST} that "
            "Tesseract can take. Set a max image dimension under Settings, Advanced."
        )
    engine = _engine(lang)
    engine.SetPageSegMode(psm)
    # Always a copy: an image opened from a JPEG would be compressed once more.
    engine.SetImage(image.convert("L" if image.mode == "L" else "RGB"))
    try:
        return _lines(engine.GetTSVText(0), offset)
    finally:
        engine.Clear()


def _lines(table: str, offset: tuple[int, int]) -> list[TranscribedLine]:
    """The lines of text in Tesseract's table. A word's row holds: 5, the numbers of
    its page, block, paragraph, line and word, its corner and size, how sure
    Tesseract is of it, and the word itself."""
    lines: dict[tuple[str, ...], list[OcrWord]] = {}
    for row in table.split("\n"):
        cells = row.split("\t", 11)
        if cells[0] != "5":
            continue
        sure, text = float(cells[10]), cells[11].strip()
        if not text or sure < 0:
            continue
        x, y, width, height = map(int, cells[6:10])
        x, y = x + offset[0], y + offset[1]
        lines.setdefault(tuple(cells[1:5]), []).append(OcrWord(
            text=text, box=PixelBox(x0=x, y0=y, x1=x + width, y1=y + height), confidence=int(sure)
        ))
    return [
        TranscribedLine(
            text=" ".join(w.text for w in words),
            box=PixelBox(
                x0=min(w.box.x0 for w in words), y0=min(w.box.y0 for w in words),
                x1=max(w.box.x1 for w in words), y1=max(w.box.y1 for w in words),
            ),
            confidence=round(sum(w.confidence for w in words) / len(words)),
            words=words,
        )
        for words in lines.values()
    ]
