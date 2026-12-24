"""The web page with nothing but the text."""

import pytest
from lxml import html

from cursbreaker.models import PageResult, PixelBox, TranscribedLine
from cursbreaker.reading_copy import build_reading_copy

AI = "CursBreaker (handwriting/two_pass; gemini-3.5-flash-lite)"


def _page(text, checked=0):
    lines = [
        TranscribedLine(text=line, box=PixelBox(x0=0, y0=0, x1=9, y1=9), checked=i < checked)
        for i, line in enumerate(filter(str.strip, text.split("\n")))
    ]
    return PageResult(image_name="p.jpg", width=9, height=9, lines=lines, plain_text=text)


def _built(*pages, **more):
    text = build_reading_copy(list(pages), **{"title": "Letter", "ocr_system": AI, **more})
    assert text.startswith("<!DOCTYPE html>\n")
    return html.document_fromstring(text)


LETTER = _page("Wilmington\nMay 3rd 1862\n\nDear Mary, I am\nwell & hope <you> are too.\n")


def test_it_has_the_text_the_way_it_was_written():
    page = _built(LETTER)
    assert [p.text_content() for p in page.xpath("//*[@class='written']")] == [
        "Wilmington\nMay 3rd 1862", "Dear Mary, I am\nwell & hope <you> are too."]
    assert page.findtext(".//title") == page.findtext(".//h1") == "Letter"
    # Its lines are kept, and spaces such as those in an account book.
    assert "white-space: pre-wrap" in page.findtext(".//style")


def test_a_screen_reader_can_find_its_way():
    page = _built(LETTER, _page(""), _page("Three"), title="Diary & <notes>", language="de")
    assert page.get("lang") == "de" and page.findtext(".//h1") == "Diary & <notes>"
    assert page.findtext(".//title") == "Diary & <notes>"
    headings = page.xpath("//main/h2")
    assert [h.text for h in headings] == ["Page 1", "Page 2", "Page 3"]
    links = page.xpath("//nav[@aria-label='Pages']//a")
    assert [a.get("href") for a in links] == [f"#{h.get('id')}" for h in headings]
    # What isn't part of the letter is in English, whatever that is in.
    ours = page.xpath("//main/*[not(self::h1) and not(@class='written')]")
    assert ours and all(e.get("lang") == "en" for e in ours)
    assert page.xpath("//h2[2]/following-sibling::*[1]")[0].text == (
        "There is no transcription of this page.")


def test_a_single_page_needs_no_page_headings():
    page = _built(LETTER)
    assert not page.xpath("//h2 | //nav")


@pytest.mark.parametrize("checked, made_by, said", [
    (0, AI, "AI has read this text from a scan, so there may be mistakes in it. "
            "No one has checked it yet."),
    (3, AI, "AI has read this text from a scan, so there may be mistakes in it. "
            "A person has checked 3 of its 4 lines."),
    (4, AI, "AI has read this text from a scan, and a person has checked all of it."),
    (0, "CursBreaker (text)", "A computer has read this text from a scan, so there may be "
                              "mistakes in it. No one has checked it yet."),
    (0, "CursBreaker (own)", None),  # someone has typed it
])
def test_it_says_whose_reading_it_is(checked, made_by, said):
    page = _built(_page(LETTER.plain_text, checked), ocr_system=made_by)
    assert [p.text for p in page.xpath("//*[@class='origin']")] == ([said] if said else [])
    assert page.xpath("//meta[@name='generator']/@content") == [made_by]


def test_nothing_is_said_about_text_that_is_not_there():
    page = _built(_page(""))
    assert not page.xpath("//*[@class='origin']")
    assert "There is no transcription of this page." in page.text_content()


def test_it_can_go_anywhere():
    # Nothing in it is loaded from elsewhere, and no script runs.
    page = _built(LETTER, LETTER)
    assert not page.xpath("//script | //link | //img | //iframe | //@src")
    assert all(href.startswith("#") for href in page.xpath("//@href"))
    assert "url(" not in page.findtext(".//style")


def test_the_reader_chooses_colors_and_size():
    style = _built(LETTER).findtext(".//style")
    assert "color-scheme: light dark" in style and "Canvas" in style
    assert "#" not in style and "rgb" not in style  # no colors of our own
    assert "px" not in style.replace("1px solid", "")
    assert "max-width" in style and "text-align: justify" not in style
