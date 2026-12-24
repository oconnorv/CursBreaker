"""How well each model read the pages that a person has checked completely."""

import json

from PIL import Image

from cursbreaker import accuracy
from cursbreaker.models import PageResult, PixelBox, TranscribedLine
from cursbreaker.review import LineEdit, apply_edits

IMAGE = Image.new("RGB", (400, 300), "white")


def _page(*texts, model="gemini-3.8-flash", name="p.png", **more):
    lines = [
        TranscribedLine(id=i, text=text, box=PixelBox(x0=10, y0=40 * i, x1=300, y1=40 * i + 30))
        for i, text in enumerate(texts, 1)
    ]
    return PageResult(image_name=name, width=400, height=300, lines=lines,
                      plain_text="\n".join(texts), read_by=model, **more)


def _checked(page, *texts, checked=None):
    return apply_edits(page, IMAGE, [
        LineEdit(id=i, text=text, box=(10, 40 * i, 300, 40 * i + 30),
                 checked=checked is None or i in checked)
        for i, text in enumerate(texts, 1)
    ])


def test_words_wrong():
    assert accuracy.words_wrong("Dear Mary, I am well.", "dear Mary I am well") == (5, 0)
    assert accuracy.words_wrong("a barrel of flour", "a bushel of") == (4, 2)
    assert accuracy.words_wrong("of flour", "of the best flour") == (2, 2)
    assert accuracy.words_wrong("", "") == (0, 0)


def test_only_pages_checked_completely_count(tmp_path):
    page = _checked(_page("one barrel", "of flour"), "one bushel", "of flour", checked={1})
    accuracy.note(tmp_path, "job", page)
    assert accuracy.by_model(tmp_path) == {}
    page = _checked(page, "one bushel", "of flour")
    accuracy.note(tmp_path, "job", page)
    # What the model read is remembered from before the first correction.
    assert accuracy.by_model(tmp_path) == {
        "gemini-3.8-flash": {"pages": 1, "words": 4, "words_right": 75.0}}
    accuracy.note(tmp_path, "job", _checked(page, "one bushel", "of flower"))
    assert accuracy.by_model(tmp_path)["gemini-3.8-flash"]["words_right"] == 50.0  # not twice
    accuracy.note(tmp_path, "job", _checked(page, "one bushel", "of flour", checked={2}))
    assert accuracy.by_model(tmp_path) == {}  # taken back


def test_models_are_counted_apart_and_nothing_private_is_kept(tmp_path):
    accuracy.note(tmp_path, "job", _checked(_page("secret letter", name="Mary.png"), "secret letter"))
    accuracy.note(tmp_path, "job", _checked(_page("two words", model="gpt-6-luna", version=2), "two birds"))
    accuracy.note(tmp_path, "job", _checked(_page("typed", model="", name="own.png"), "typed"))
    found = accuracy.by_model(tmp_path)
    assert {m: v["words_right"] for m, v in found.items()} == {"gemini-3.8-flash": 100.0, "gpt-6-luna": 50.0}
    kept = (tmp_path / "accuracy.json").read_text()
    assert "secret" not in kept and "Mary" not in kept
    assert all(set(entry) == {"model", "words", "wrong"} for entry in json.loads(kept).values())


def test_a_page_corrected_before_this_was_kept_does_not_count(tmp_path):
    page = _page("already corrected")
    page.lines[0].checked = True
    accuracy.note(tmp_path, "job", _checked(page, "already corrected"))
    assert accuracy.by_model(tmp_path) == {}


def test_a_damaged_file_is_not_the_end(tmp_path):
    (tmp_path / "accuracy.json").write_text("{")
    assert accuracy.by_model(tmp_path) == {}
