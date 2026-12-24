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
from cursbreaker.ink import guess_boxes, refit_words, settle_on_ink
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
    for page in (Image.new("L", size, 200), Image.effect_noise(size, 90)):
        guess_boxes(page, ["a few words"] * 7)
        guess_boxes(page, ["a few words"])


def test_estimated_line_is_found_and_reported():
    img, truth = draw()
    lines = as_lines(truth)
    # "October 26th" was never detected: its box is a guess in the wrong place.
    lines[8].box = PixelBox(x0=420, y0=lines[8].box.y0 + 12, x1=780, y1=lines[8].box.y1 + 12)
    assert 8 in settle_on_ink(img, lines, estimated={8})
    assert on_target(lines[8:9], truth[8:9]) == 1.0


# ---- text without any positions ---------------------------------------------
def assert_found(img, texts, truth, *, pitch=PITCH, missing=()):
    """A text that someone typed is put on the right rows, from end to end, and
    then every word in its place. ``missing`` are lines the page doesn't have."""
    boxes, nowhere = guess_boxes(img, texts)
    assert nowhere == set(missing)
    lines = [TranscribedLine(text=t, box=b) for t, b in zip(texts, boxes, strict=True)]
    there = [line for i, line in enumerate(lines) if i not in missing]
    for line, words in zip(there, truth, strict=True):
        box, true = line.box, line_box(words)
        assert 0 <= box.x0 < box.x1 <= img.width and 0 <= box.y0 < box.y1 <= img.height
        assert (box.y0 + box.y1) / 2 == pytest.approx((true.y0 + true.y1) / 2, abs=0.25 * pitch), line.text
        assert (box.x0, box.x1) == pytest.approx((true.x0, true.x1), abs=0.05 * img.width), line.text
    assert settle_on_ink(img, there) == set(range(len(there)))
    assert on_target(there, truth) >= 0.95


def part_of_page(first, last, **how):
    """A page with only these lines of the letter on it, each in its usual place."""
    img, truth = draw([t if first <= i < last else "" for i, t in enumerate(LETTER)], **how)
    return img, LETTER[first:last], truth[first:last]


@pytest.mark.parametrize("first, last", [
    (0, 16),    # a full page
    (0, 6),     # the rest of the paper is empty
    (9, 16),    # it begins halfway down
    (5, 8),
    (15, 16),   # one line, as on the back of a photograph
])
def test_typed_text_finds_its_place(first, last):
    assert_found(*part_of_page(first, last))


def test_typed_text_on_ruled_paper():
    assert_found(*part_of_page(5, 11, ruled=True))


@pytest.mark.parametrize("first, last", [(1, 12), (15, 16)])
@pytest.mark.parametrize("inside", [0, 20])
def test_typed_text_beside_the_dark_edge_of_a_scan(first, last, inside):
    img, texts, truth = part_of_page(first, last)
    d, rng = ImageDraw.Draw(img), random.Random(3)
    for y in range(0, H, 11):       # ragged, or it would pass for a ruled line
        d.rectangle((inside, y, inside + rng.randint(2, 11), y + rng.randint(4, 9)), fill=20)
        d.rectangle((W - inside - rng.randint(4, 14), y, W - inside, y + rng.randint(4, 9)), fill=20)
    assert_found(img, texts, truth)


def test_typed_text_with_a_stain_beside_it():
    img, texts, truth = part_of_page(15, 16)
    ImageDraw.Draw(img).ellipse((790, 746, 802, 764), fill=60)
    assert_found(img, texts, truth)


def test_typed_text_on_speckled_paper():
    img, texts, truth = part_of_page(5, 7)
    d, rng = ImageDraw.Draw(img), random.Random(5)
    for _ in range(300):
        x, y = rng.randint(50, W - 50), rng.randint(0, H)
        d.ellipse((x, y, x + 2, y + 2), fill=90)
    boxes, nowhere = guess_boxes(img, texts)
    assert nowhere == set()
    for box, words in zip(boxes, truth, strict=True):
        true = line_box(words)
        assert (box.y0 + box.y1) / 2 == pytest.approx((true.y0 + true.y1) / 2, abs=0.3 * PITCH)


@pytest.mark.parametrize("first, last", [(0, 16), (15, 16)])
def test_typed_text_on_a_tilted_page(first, last):
    img, texts, truth = part_of_page(first, last)
    turn = 2.2
    sin, cos = np.sin(np.radians(turn)), np.cos(np.radians(turn))

    def tilted(box):
        x, y = (box[0] + box[2] - W) / 2, (box[1] + box[3] - H) / 2
        dx, dy = round(x * cos + y * sin - x), round(y * cos - x * sin - y)
        return box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy

    img = img.rotate(turn, fillcolor=228, resample=Image.BICUBIC)
    # The middle of a tilted line is where the middle of the level one went.
    boxes, _ = guess_boxes(img, texts)
    for box, words in zip(boxes, truth, strict=True):
        level = line_box(words)
        true = tilted((level.x0, level.y0, level.x1, level.y1))
        assert (box.y0 + box.y1) / 2 == pytest.approx((true[1] + true[3]) / 2, abs=0.2 * PITCH)
    lines = [TranscribedLine(text=t, box=b) for t, b in zip(texts, boxes)]
    settle_on_ink(img, lines)
    assert on_target(lines, [[(w, tilted(box)) for w, box in words] for words in truth]) >= 0.95


@pytest.mark.parametrize("first, last", [(0, 6), (6, 7)])
def test_typed_text_that_fills_the_picture(first, last):
    """An envelope, a caption cut out of an album page."""
    img, texts, truth = part_of_page(first, last)
    top, bottom = line_box(truth[0]).y0 - 12, line_box(truth[-1]).y1 + 12
    img = img.crop((0, top, W, bottom)).resize((W * 3, (bottom - top) * 3))
    assert_found(img, texts, [
        [(w, (x0 * 3, (y0 - top) * 3, x1 * 3, (y1 - top) * 3)) for w, (x0, y0, x1, y1) in words]
        for words in truth
    ], pitch=3 * PITCH)


def test_typed_account_with_a_short_line_after_every_long_one():
    texts = []
    for name, sum_ in (("Captain Hogg", "£ 12"), ("Captain Ashby", "£ 9"), ("Mister Dick", "£ 31"), ("Mister Boyd", "£ 7")):
        texts += [f"Paid to {name} for the use of his waggon", sum_]
    img, truth = draw(texts)
    assert_found(img, texts, truth)


def test_typed_text_may_leave_out_what_is_on_the_page():
    img, truth = draw()
    typed = [i for i in range(16) if i not in (0, 1, 8)]   # the heading, and the date
    assert_found(img, [LETTER[i] for i in typed], [truth[i] for i in typed])


def test_typed_text_may_say_more_than_the_page():
    img, truth = draw()
    remark = "(Copied by the secretary, who signs for it below)"
    assert_found(img, [*LETTER[:8], remark, *LETTER[8:]], truth, missing=(8,))
    # The paper is full, so there is no room at all for three lines more.
    img, texts, truth = part_of_page(0, 6)
    img = img.crop((0, 0, W, line_box(truth[-1]).y1 + 12))
    assert_found(img, ["[Page 12]", *texts, "[Page 13]", remark], truth, missing=(0, 7, 8))


def test_typed_hebrew_runs_from_the_right():
    texts = ["שלום רב לך ידידי היקר מאוד", "קיבלתי את מכתבך אתמול בערב", "ואני שמח לשמוע", "שהכול בסדר אצלכם בבית", "להתראות בקרוב"]
    img, truth = draw(texts, rtl=True)
    assert_found(img, texts, truth)


def test_a_page_without_writing_gives_no_place():
    assert guess_boxes(Image.new("L", (W, H), 235), LETTER[:4]) is None
    assert guess_boxes(draw()[0], []) is None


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
