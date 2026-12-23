"""Settling lines and words onto the ink of the page.

The pages here are drawn by the test, so every word's true box is known. Words
are set with uneven letter spacing and uneven gaps, as handwriting is, which is
exactly what splitting a line by letter count gets wrong. (Measurements on real
18th-century handwriting are described in benchmark/README.md.)
"""

import random
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

import cursbreaker
from cursbreaker.hocr import split_line_into_words, word_boxes_sane
from cursbreaker.ink import refit_words, settle_on_ink
from cursbreaker.models import PixelBox, TranscribedLine

FONT = Path(cursbreaker.__file__).parent / "fonts" / "DejaVuSans.ttf"
W, H, PITCH, TOP = 900, 1140, 44, 84
LETTER = """Letters Orders and Instructions October 1755
sent down a Barrel of Flour to
Winchester, and about two thousand weight
of Flour, for the two Companies of Rangers;
twelve hundred of which to be delivered
to Captain Ashby and Company, at the
Plantation of Charles Sellars; the rest to
Captain Cockes Company, at Nicholas Reasmers.
October 26th
You are hereby ordered to send an
exact account of the provisions which
have been received and delivered since
your arrival at this place, and to be
very careful that nothing is wasted.
I am, Sir,
Your humble Servant""".split("\n")


def draw(texts=LETTER, *, seed=0, rtl=False, ruled=False):
    """Draw ``texts`` as loosely spaced words. Returns the page image and, for
    each line, the true ``(word, box)`` list in reading order."""
    rng = random.Random(seed)
    img = Image.new("L", (W, H), 228)
    d = ImageDraw.Draw(img)
    font = ImageFont.truetype(str(FONT), 20)
    truth = []
    for i, text in enumerate(texts):
        x, y = 78 + rng.randint(-9, 24), TOP + i * PITCH
        words = []
        order = text.split()[::-1] if rtl else text.split()
        for word in order:
            spread = rng.choice((0, 1, 4, 6))  # written tight or loose
            x0, box = x, None
            for ch in word:
                b = [round(v) for v in d.textbbox((x, y), ch, font=font)]
                d.text((x, y), ch, font=font, fill=45)
                box = b if box is None else (
                    min(box[0], b[0]), min(box[1], b[1]), max(box[2], b[2]), max(box[3], b[3]))
                x += d.textlength(ch, font=font) + spread
            words.append((word, box))
            x += rng.randint(12, 36)
        truth.append(words[::-1] if rtl else words)
        if ruled:
            d.line((24, y + 24, W - 24, y + 24), fill=120, width=1)
    return img, truth


def line_box(words):
    return PixelBox(
        x0=min(b[0] for _, b in words), y0=min(b[1] for _, b in words),
        x1=max(b[2] for _, b in words), y1=max(b[3] for _, b in words),
    )


def as_lines(truth, shift=lambda i: 0, widen=0):
    """The lines as a model might report them: right text, boxes ``shift(i)``
    pixels too low."""
    out = []
    for i, words in enumerate(truth):
        b, dy = line_box(words), round(shift(i))
        out.append(TranscribedLine(
            text=" ".join(w for w, _ in words),
            box=PixelBox(x0=b.x0 - widen, y0=b.y0 + dy, x1=b.x1 + widen, y1=b.y1 + dy),
        ))
    return out


def on_target(lines, truth) -> float:
    """Share of words whose placed box is centred on the true word."""
    hits = total = 0
    for line, words in zip(lines, truth):
        placed = [(w.text, w.box) for w in line.words] if line.words else split_line_into_words(line.text, line.box)
        assert [w for w, _ in placed] == [w for w, _ in words]
        for (_, p), (_, t) in zip(placed, words):
            cx, cy = (p.x0 + p.x1) / 2, (p.y0 + p.y1) / 2
            hits += t[0] <= cx <= t[2] and t[1] <= cy <= t[3]
            total += 1
    return hits / total


def test_words_land_on_their_ink_even_with_exact_line_boxes():
    img, truth = draw()
    before = as_lines(truth)
    lines = as_lines(truth)
    assert on_target(before, truth) < 0.93          # what splitting by length gives
    assert settle_on_ink(img, lines) == set(range(len(lines)))
    assert on_target(lines, truth) >= 0.98


@pytest.mark.parametrize("name, shift", [
    ("steady offset", lambda i: 0.6 * PITCH),
    # What a real model did on a real page: right at the top, more than a whole
    # line too low at the bottom.
    ("growing drift", lambda i: 1.4 * PITCH * i / 15),
    ("drift upwards", lambda i: -1.4 * PITCH * i / 15),
    ("wobble", lambda i: (0.35, -0.3, 0.1, -0.35)[i % 4] * PITCH),
])
def test_misplaced_boxes_are_pulled_back_to_the_right_row(name, shift):
    img, truth = draw()
    lines = as_lines(truth, shift)
    assert on_target(lines, truth) < 0.9
    settle_on_ink(img, lines)
    assert on_target(lines, truth) >= 0.95, name


def test_text_is_never_changed():
    img, truth = draw()
    lines = as_lines(truth, lambda i: PITCH * i / 12)
    texts = [l.text for l in lines]
    settle_on_ink(img, lines)
    assert [l.text for l in lines] == texts
    assert all(" ".join(w.text for w in l.words) == l.text for l in lines if l.words)


def test_word_boxes_are_usable_by_every_writer():
    img, truth = draw()
    lines = as_lines(truth)
    settle_on_ink(img, lines)
    for line in lines:
        assert word_boxes_sane([w.box for w in line.words], line.box)
        for w in line.words:
            assert 0 <= w.box.x0 < w.box.x1 <= W and 0 <= w.box.y0 < w.box.y1 <= H


def test_ruled_paper():
    img, truth = draw(ruled=True)
    lines = as_lines(truth, lambda i: 0.4 * PITCH)
    settle_on_ink(img, lines)
    assert on_target(lines, truth) >= 0.95


@pytest.mark.parametrize("degrees", [1.5, -2])
def test_tilted_page(degrees):
    img, truth = draw()
    turned = img.rotate(degrees, resample=Image.BILINEAR, fillcolor=228)
    a = np.deg2rad(degrees)

    def move(b):
        dx, dy = (b[0] + b[2] - W) / 2, (b[1] + b[3] - H) / 2
        cx, cy = W / 2 + dx * np.cos(a) + dy * np.sin(a), H / 2 - dx * np.sin(a) + dy * np.cos(a)
        w, h = (b[2] - b[0]) / 2, (b[3] - b[1]) / 2
        return (cx - w, cy - h, cx + w, cy + h)

    truth = [[(w, move(b)) for w, b in words] for words in truth]
    lines = [
        TranscribedLine(text=" ".join(w for w, _ in words), box=PixelBox(
            x0=round(b[0]), y0=round(b[1]), x1=round(b[2]), y1=round(b[3])))
        for words in truth
        for b in [(min(b[0] for _, b in words), min(b[1] for _, b in words),
                   max(b[2] for _, b in words), max(b[3] for _, b in words))]
    ]
    settle_on_ink(turned, lines)
    assert on_target(lines, truth) >= 0.95


def test_hebrew_runs_from_the_right():
    texts = ["שלום לכם אחי היקר מאד", "קבלתי את מכתבך היום בשמחה", "ואנחנו כולנו בריאים תודה לאל",
             "בקרוב אכתוב לך עוד דברים", "אחיך האוהב יעקב"]
    img, truth = draw(texts, rtl=True)
    lines = as_lines(truth)
    settle_on_ink(img, lines)
    assert on_target(lines, truth) >= 0.95
    first, last = lines[0].words[0].box, lines[0].words[-1].box
    assert first.x0 > last.x0                       # the first word is at the right


@pytest.mark.parametrize("name, page", [
    ("blank", np.full((H, W), 235.0)),
    ("black", np.zeros((H, W))),
    ("static", np.random.default_rng(0).normal(128, 60, (H, W)).clip(0, 255)),
])
def test_boxes_stay_put_when_there_is_no_writing(name, page):
    _, truth = draw()
    lines = as_lines(truth)
    before = [l.model_copy(deep=True) for l in lines]
    assert settle_on_ink(Image.fromarray(page.astype(np.uint8)), lines) == set()
    assert lines == before


def test_sideways_page_is_left_alone():
    img, truth = draw()
    lines = [
        TranscribedLine(text=l.text, box=PixelBox(x0=l.box.y0, y0=l.box.x0, x1=l.box.y1, y1=l.box.x1))
        for l in as_lines(truth)
    ]
    before = [l.model_copy(deep=True) for l in lines]
    assert settle_on_ink(img.transpose(Image.TRANSPOSE), lines) == set()
    assert lines == before


@pytest.mark.parametrize("size", [(1, 1), (30, 40)])
def test_tiny_images_are_harmless(size):
    line = TranscribedLine(text="a few words", box=PixelBox(x0=0, y0=0, x1=size[0], y1=size[1]))
    settle_on_ink(Image.new("L", size, 200), [line])
    assert settle_on_ink(Image.new("L", size, 200), []) == set()


def test_estimated_line_is_found_and_reported():
    img, truth = draw()
    lines = as_lines(truth)
    # "October 26th" was never detected: its box is a guess in the wrong place.
    lines[8].box = PixelBox(x0=420, y0=lines[8].box.y0 + 12, x1=780, y1=lines[8].box.y1 + 12)
    assert 8 in settle_on_ink(img, lines, estimated={8})
    assert on_target(lines[8:9], truth[8:9]) == 1.0


# ---- after a person's correction --------------------------------------------
def test_corrected_words_are_placed_again_inside_the_line():
    img, truth = draw()
    lines = as_lines(truth)
    settle_on_ink(img, lines)
    # The model had run two words together; a person puts them right.
    wrong = "sent down a Barrelof Flour to"
    lines[1].text = wrong
    refit_words(img, lines, [1])
    assert [w.text for w in lines[1].words] == wrong.split()
    box = lines[1].box.model_copy()
    lines[1].text = " ".join(w for w, _ in truth[1])
    refit_words(img, lines, [1])
    assert on_target(lines[1:2], truth[1:2]) == 1.0
    assert lines[1].box == box                      # the line itself stays put
    for w in lines[1].words:
        assert box.x0 <= w.box.x0 < w.box.x1 <= box.x1
        assert box.y0 <= w.box.y0 < w.box.y1 <= box.y1


def test_refitting_one_line_leaves_the_others_alone():
    img, truth = draw()
    lines = as_lines(truth)
    settle_on_ink(img, lines)
    before = [l.model_copy(deep=True) for l in lines]
    lines[2].text = "Winchester and about three thousand weight"
    refit_words(img, lines, [2])
    assert [l for i, l in enumerate(lines) if i != 2] == [l for i, l in enumerate(before) if i != 2]


def test_a_box_drawn_over_blank_paper_still_works():
    img, truth = draw()
    lines = as_lines(truth)
    lines.append(TranscribedLine(text="not really there", box=PixelBox(x0=540, y0=960, x1=780, y1=996)))
    refit_words(img, lines, [len(lines) - 1])
    assert lines[-1].words is None                  # split evenly by the writers
