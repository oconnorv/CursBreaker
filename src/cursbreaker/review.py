"""Let a person check and correct a finished transcription.

The pipeline keeps the lines of every page beside its image
(``pipeline.save_page``). This module turns a page into what the correction
screen shows, and puts the person's edits back into it. Nothing here calls the
AI service: the outputs are written again from the corrected pages.
"""

from __future__ import annotations

from difflib import SequenceMatcher
from typing import Literal

from PIL import Image
from pydantic import BaseModel

from .crossing import each_way
from .hocr import box_on_page, word_boxes_for_line
from .ink import refit_words
from .models import PageResult, PixelBox, TranscribedLine


class LineEdit(BaseModel):
    """One line as it stands on the correction screen."""

    id: int
    text: str
    box: tuple[int, int, int, int]  # x0, y0, x1, y1 in page-image pixels
    turned: Literal[0, 90, 180, 270] = 0  # as on ``TranscribedLine``
    checked: bool = False


class PageEdit(BaseModel):
    """Every line of a page, in reading order. A line left out is deleted."""

    lines: list[LineEdit]


def _corners(box: PixelBox) -> list[int]:
    return [box.x0, box.y0, box.x1, box.y1]


def _marked_differences(reading: str, text: str) -> list[tuple[str, bool]]:
    """``reading`` word by word, as ``(word, differs from text)``. Empty if none
    does."""
    def plain(word: str) -> str:
        return "".join(c for c in word.lower() if c.isalnum()) or word

    theirs, ours = reading.split(), text.split()
    same = {
        i + k
        for i, _, size in SequenceMatcher(
            None, [plain(w) for w in theirs], [plain(w) for w in ours], autojunk=False
        ).get_matching_blocks()
        for k in range(size)
    }
    marked = [(word, i not in same) for i, word in enumerate(theirs)]
    return marked if any(differs for _, differs in marked) or len(theirs) != len(ours) else []


def page_view(page: PageResult) -> dict:
    """What the correction screen needs to show one page. Lines that a person has
    emptied are gone as far as they are concerned."""
    return {
        "width": page.width,
        "height": page.height,
        "problem": page.problem,
        "lines": [
            {
                "id": line.id,
                "text": line.text,
                "box": _corners(line.box),
                "turned": line.turned,
                "words": [_corners(box) for _, box, _ in word_boxes_for_line(line)],
                "checked": line.checked,
                "doubt": line.doubt,
                "second_reading": _marked_differences(line.second_reading, line.text),
            }
            for line in page.lines if line.text.strip()
        ],
    }


def apply_edits(page: PageResult, image: Image.Image, edits: list[LineEdit]) -> PageResult:
    """The page with a person's edits in place of its lines. The words of lines
    that changed are placed on the ink of ``image`` afresh."""
    sent = {edit.id for edit in edits}
    known = {line.id: line for line in page.lines_without(lambda line: line.id not in sent)}
    lines: list[TranscribedLine] = []
    changed: set[int] = set()
    for edit in edits:
        text = " ".join(edit.text.splitlines()).rstrip()
        box = box_on_page(edit.box, page.width, page.height)
        old = known.get(edit.id)
        if old is None:
            line = TranscribedLine(id=edit.id, text=text, box=box)
        else:
            line = old.model_copy(deep=True)
        moved = old is None or (box, edit.turned) != (old.box, old.turned)
        if moved or text != old.text:
            changed.add(line.id)
            line.text, line.box, line.turned = text, box, edit.turned
        if moved:
            line.position_estimated = False
        line.checked = edit.checked
        lines.append(line)
    if changed and image.size != (page.width, page.height):  # a smaller copy was sent
        image = image.convert("RGB").resize((page.width, page.height))
    for turned_image, alike in each_way(image, lines):
        refit_words(
            turned_image, alike, [i for i, line in enumerate(alike) if line.id in changed]
        )
    edited = page.model_copy(update={"lines": lines})
    # Pages that were corrected before this was kept have lost what the model read.
    if page.read_by and page.read_text is None and not any(line.checked for line in page.lines):
        edited.read_text = page.plain_text
    if lines:
        edited.problem = ""  # whatever kept it from being read, it has text now
    edited.plain_text = edited.text_from_lines()
    return edited
