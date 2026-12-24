"""How well the models read old handwriting, by a test that others have published.

The figures are in ``published_test.json``: for each model how many words in a hundred it
got right, how many letters wrong, and the dollars that a hundred images cost there. That
cost can be far above ``pricing.cost_per_hundred_letters``, which leaves out thinking.
Only what stands in the test for exactly that model goes in; "gpt-6-luna" wasn't tested.

To refresh them: copy the figures by hand, and set the date. Once that is on the main
branch, every CursBreaker finds the new file there by itself: opening Advanced settings
asks for it, once a week at most, unless the person has turned that off. The request says
nothing about them or their pages. Whatever goes wrong with it, the figures that are there
already stay.
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import date
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .config import write_whole

log = logging.getLogger(__name__)

ADDRESS = (
    "https://raw.githubusercontent.com/oconnorv/CursBreaker/main/"
    "src/cursbreaker/published_test.json"
)
_SHIPPED = Path(__file__).with_name("published_test.json")
_DOWNLOADED = "published_test.json"
_WEEK = 7 * 24 * 3600
_HOUR = 3600
_MOST_BYTES = 200_000

_lock = threading.Lock()
_tried_at = 0.0


class Figures(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    words_right: float = Field(ge=0, le=100)
    letters_wrong: float = Field(ge=0)
    cost: float = Field(ge=0)


class PublishedTest(BaseModel):
    by: str = Field(min_length=1, max_length=100)
    url: str = Field(pattern=r"^https://\S+$", max_length=300)
    date: date
    models: dict[str, Figures] = Field(min_length=1)


def current(folder: Path) -> PublishedTest:
    """The newer of the figures that came with the program and those downloaded into
    ``folder``."""
    shipped = PublishedTest.model_validate_json(_SHIPPED.read_bytes())
    try:
        downloaded = PublishedTest.model_validate_json((folder / _DOWNLOADED).read_bytes())
    except FileNotFoundError:
        return shipped
    except (OSError, ValidationError):
        log.warning("Could not read the downloaded figures", exc_info=True)
        return shipped
    return downloaded if downloaded.date > shipped.date else shipped


def look_for_newer(folder: Path) -> None:
    """Ask for newer figures if that hasn't been done for a week. Nobody waits for the
    answer: it is shown the next time."""
    global _tried_at
    now = time.time()
    with _lock:
        try:
            age = now - (folder / _DOWNLOADED).stat().st_mtime
        except OSError:
            age = _WEEK
        # Without an answer, such as when there is no internet, try again after an hour.
        if 0 <= age < _WEEK or 0 <= now - _tried_at < _HOUR:
            return
        _tried_at = now
    threading.Thread(target=_download, args=(folder,), daemon=True).start()


def _download(folder: Path) -> None:
    try:
        text = _fetch()
        PublishedTest.model_validate_json(text)
        write_whole(folder / _DOWNLOADED, text)
    except Exception as exc:  # none of it matters enough to bother anyone
        log.info("No newer figures: %s", exc)


def _fetch() -> str:
    import httpx

    with httpx.stream("GET", ADDRESS, timeout=20) as answer:
        answer.raise_for_status()
        data = b""
        for part in answer.iter_bytes():
            data += part
            if len(data) > _MOST_BYTES:
                raise ValueError("The file is too large.")
    return data.decode("utf-8")
