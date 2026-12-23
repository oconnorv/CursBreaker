"""Finding the columns on a printed page. The pages are drawn here, with the font
that comes with the app; their words are made up so that no line looks like another."""

import random

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from cursbreaker.layout import find_zones

FONT = "src/cursbreaker/fonts/DejaVuSans.ttf"
STEP = 34  # from one line to the next


def _font(size=22):
    return ImageFont.truetype(FONT, size)


class _Sheet:
    """A page to print on. It remembers which words went into which column."""

    def __init__(self, width=1700, height=2200, seed=1):
        self.image = Image.new("RGB", (width, height), (246, 243, 236))
        self.draw = ImageDraw.Draw(self.image)
        self.random = random.Random(seed)
        self.words = []  # (column, line, box)

    def _word(self):
        syllables = "ba con dre fi gor hal in lu mer no pra qui ros ste tun ver wil".split()
        return "".join(self.random.choices(syllables, k=self.random.randint(1, 3)))

    def text(self, column, x, y, width, lines, font=None, step=STEP, indent=0):
        """Lines of running text, ragged at the right as on a typewriter."""
        font = font or _font()
        for n in range(lines):
            at = x + (indent if n % 7 == 0 else 0)
            while True:
                word = self._word()
                long = self.draw.textlength(word, font=font)
                if at + long > x + width:
                    break
                self.draw.text((at, y + n * step), word, fill=(35, 35, 35), font=font)
                self.words.append((column, n, (at, y + n * step + 4, at + long, y + n * step + 24)))
                at += long + self.draw.textlength(" ", font=font)

    def title(self, words, x, y, size=70):
        self.draw.text((x, y), words, fill=(35, 35, 35), font=_font(size))
        long = self.draw.textlength(words, font=_font(size))
        self.words.append(("title", 0, (x, y + 10, x + long, y + size)))

    def table(self, x, y, columns, rows):
        for n in range(rows):
            for c, width in enumerate(columns):
                at = x + sum(columns[:c])
                entry = str(self.random.randint(1, 9999)) if c else self._word().title()
                self.draw.text((at, y + n * STEP), entry, fill=(35, 35, 35), font=_font())
                long = self.draw.textlength(entry, font=_font())
                self.words.append(("table", n, (at, y + n * STEP + 4, at + long, y + n * STEP + 24)))

    def zones(self):
        """The zones, and for each word the number of the zone it is in."""
        zones = find_zones(self.image)

        def zone_of(box):
            x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            for i, zone in enumerate(zones):
                b = zone.box
                if b.x0 <= x < b.x1 and b.y0 <= y < b.y1:
                    h, w = zone.cells.shape
                    if zone.cells[int((y - b.y0) / b.height() * h), int((x - b.x0) / b.width() * w)]:
                        return i
            return None

        return zones, [(column, line, zone_of(box)) for column, line, box in self.words]


def _read_in_order(sheet, columns):
    """Checks that every column is in zones of its own, and that they come in this
    order."""
    _, placed = sheet.zones()
    zones_of = {c: {zone for column, _, zone in placed if column == c} for c in columns}
    assert None not in set().union(*zones_of.values()), "a word is in no zone"
    for before, after in zip(columns, columns[1:]):
        assert max(zones_of[before]) < min(zones_of[after]), f"{before} runs into {after}: {zones_of}"


def test_a_letter_is_read_as_one():
    sheet = _Sheet()
    sheet.text("letter", 180, 200, 1300, 50, indent=90)
    zones, _ = sheet.zones()
    assert len(zones) == 1
    box = zones[0].box
    assert (box.x0, box.y0, box.x1, box.y1) == (0, 0, 1700, 2200)


def test_a_table_is_read_across():
    """Its columns are as straight as a newspaper's, but each row belongs together."""
    sheet = _Sheet()
    sheet.table(150, 200, [500, 300, 300, 300], 50)
    zones, _ = sheet.zones()
    assert len(zones) == 1


def test_dates_beside_their_entries_are_read_across():
    sheet = _Sheet()
    sheet.table(150, 200, [160], 45)
    for n in range(45):
        sheet.text("entry", 400, 200 + n * STEP, 1000, 1)
    zones, _ = sheet.zones()
    assert len(zones) == 1


def test_two_columns():
    sheet = _Sheet()
    sheet.text("left", 120, 200, 700, 52)
    sheet.text("right", 880, 212, 700, 52)
    _read_in_order(sheet, ["left", "right"])


def test_a_newspaper():
    """A title across the page, then narrow columns with a rule between them."""
    sheet = _Sheet()
    sheet.title("THE COUNTY GAZETTE", 330, 60, 90)
    for c in range(4):
        sheet.text(c, 90 + 390 * c, 230 + 5 * c, 350, 52)
        if c:
            sheet.draw.line((72 + 390 * c, 225, 72 + 390 * c, 2050), fill=(70, 70, 70), width=2)
    _read_in_order(sheet, ["title", 0, 1, 2, 3])


def test_a_heading_over_two_of_three_columns():
    """What is under the heading is read before the column beside it."""
    sheet = _Sheet()
    sheet.title("FLOOD TAKES BRIDGE", 100, 200, 80)
    sheet.text("a", 90, 340, 450, 48)
    sheet.text("b", 600, 345, 450, 48)
    sheet.text("c", 1120, 205, 450, 52)
    _read_in_order(sheet, ["title", "a", "b", "c"])


def test_a_caption_in_two_columns_under_a_photograph():
    sheet = _Sheet()
    sheet.text("first", 90, 200, 450, 54)
    dots = np.random.default_rng(1).normal(80, 25, (800, 960)).clip(0, 255).astype(np.uint8)
    dots[200:500, 300:420] = 225  # a white shirt
    sheet.image.paste(Image.fromarray(dots), (600, 200))
    sheet.text("caption, left", 600, 1025, 450, 7)
    sheet.text("caption, right", 1110, 1025, 450, 7)
    sheet.text("below, left", 600, 1330, 450, 20)
    sheet.text("below, right", 1110, 1330, 450, 20)
    _, placed = sheet.zones()
    zone = {}
    for column, _, z in placed:
        zone.setdefault(column, set()).add(z)
    assert not zone["caption, left"] & zone["caption, right"]
    assert not zone["below, left"] & zone["below, right"]
    assert max(zone["first"]) < min(zone["caption, left"])


@pytest.mark.parametrize("degrees", [-1.5, 1.5])
def test_a_crooked_scan(degrees):
    sheet = _Sheet()
    sheet.text("left", 200, 260, 620, 48)
    sheet.text("right", 880, 260, 620, 48)
    sheet.image = sheet.image.rotate(degrees, Image.BICUBIC, fillcolor=(246, 243, 236))
    turn, (cx, cy) = np.radians(-degrees), (850, 1100)
    for i, (column, line, (x0, y0, x1, y1)) in enumerate(sheet.words):
        x, y = (x0 + x1) / 2 - cx, (y0 + y1) / 2 - cy
        x, y = cx + x * np.cos(turn) - y * np.sin(turn), cy + x * np.sin(turn) + y * np.cos(turn)
        sheet.words[i] = (column, line, (x - 1, y - 1, x + 1, y + 1))
    _read_in_order(sheet, ["left", "right"])


def test_white_on_black():
    """A photostat."""
    sheet = _Sheet()
    sheet.text("left", 120, 200, 700, 52)
    sheet.text("right", 880, 212, 700, 52)
    sheet.image = Image.eval(sheet.image, lambda tone: 255 - tone)
    _read_in_order(sheet, ["left", "right"])


@pytest.mark.parametrize("size", [(1, 1), (3, 900), (900, 3), (60, 60), (1200, 1600)])
@pytest.mark.parametrize("ground", ["white", "black"])
def test_an_empty_page_is_one_zone(size, ground):
    (zone,) = find_zones(Image.new("RGB", size, ground))
    assert (zone.box.x1, zone.box.y1) == size


def test_a_zone_is_cut_out_without_its_neighbours():
    sheet = _Sheet()
    sheet.text("left", 120, 200, 700, 52)
    sheet.text("right", 880, 212, 700, 52)
    left, right = find_zones(sheet.image)
    page = np.asarray(sheet.image.convert("L"))
    for zone, side in ((left, slice(0, 850)), (right, slice(850, 1700))):
        cut = np.asarray(zone.cut_from(sheet.image, 10))
        assert cut.shape == (zone.box.height() + 20, zone.box.width() + 20)
        # All the ink of its own column, and none of the other one's.
        assert np.count_nonzero(cut < 128) == np.count_nonzero(page[:, side] < 128)
        assert cut[0, 0] == cut[-1, -1] > 230  # the margin is as light as the paper
