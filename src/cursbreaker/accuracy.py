"""How well each model has read the pages of the person using it.

When someone has checked every line of a page, two texts are known: what the model
read, and what is right. This keeps, for each such page, how many words there are and
how many the model got wrong, so that Advanced settings can show it beside the figures
of a published test. It stays up to date by itself as people correct their pages.

Only pages that are checked completely count. People who look only at doubtful lines
would otherwise make every model look worse than it is.

The numbers stay on this computer, in one small file. No text is in it, nor the name of
a document, and it outlives the batches it is about.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from difflib import SequenceMatcher
from pathlib import Path

from .benchmark import normalize
from .config import write_whole
from .models import PageResult

log = logging.getLogger(__name__)

_FILE = "accuracy.json"
_lock = threading.Lock()


def words_wrong(right: str, read: str) -> tuple[int, int]:
    """How many words a text has, and how many of them were read wrong, left out or
    made up. Capitals, and punctuation around words, don't count."""
    ours, theirs = normalize(right).split(), normalize(read).split()
    steps = SequenceMatcher(None, ours, theirs, autojunk=False).get_opcodes()
    wrong = sum(max(b - a, d - c) for what, a, b, c, d in steps if what != "equal")
    return len(ours), wrong


def _load(folder: Path) -> dict[str, dict]:
    try:
        data = json.loads((folder / _FILE).read_text("utf-8"))
        return data if isinstance(data, dict) else {}
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        log.warning("Could not read %s", folder / _FILE, exc_info=True)
        return {}


def note(folder: Path, job_id: str, page: PageResult) -> None:
    """Record how well ``page`` was read, if that is known now, and take it out again
    if it isn't any more. ``folder`` is where the file is kept."""
    if not page.read_by or page.read_text is None:
        return
    name = f"{job_id}/{page.image_name}/{page.version}"
    key = hashlib.sha256(name.encode()).hexdigest()[:20]
    progress = page.progress()
    known = progress["lines"] > 0 and progress["checked"] == progress["lines"]
    with _lock:
        pages = _load(folder)
        entry = None
        if known:
            words, wrong = words_wrong(page.plain_text, page.read_text)
            entry = {"model": page.read_by, "words": words, "wrong": wrong}
        if pages.get(key) == entry:
            return
        if entry:
            pages[key] = entry
        else:
            del pages[key]
        write_whole(folder / _FILE, json.dumps(pages))


def by_model(folder: Path) -> dict[str, dict]:
    """For each model: the pages and words it was measured on, and how many words in a
    hundred it read right."""
    totals: dict[str, list[int]] = {}
    with _lock:
        pages = _load(folder)
    for entry in pages.values():
        total = totals.setdefault(entry["model"], [0, 0, 0])
        for i, n in enumerate((1, entry["words"], entry["wrong"])):
            total[i] += n
    return {
        model: {"pages": n, "words": words, "words_right": round(100 * max(0, words - wrong) / words, 1)}
        for model, (n, words, wrong) in totals.items() if words
    }
