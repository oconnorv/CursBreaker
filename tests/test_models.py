from types import SimpleNamespace

from cursbreaker.models import OcrWord, PageResult, PixelBox, TokenUsage, TranscribedLine


def test_add_response_from_sdk_object():
    u = TokenUsage()
    u.add_response(
        SimpleNamespace(
            prompt_token_count=1000,
            candidates_token_count=200,
            thoughts_token_count=50,
            total_token_count=1250,
        )
    )
    assert u.input == 1000
    assert u.output == 200
    assert u.thinking == 50
    assert u.calls == 1
    assert u.total == 1250


def test_add_response_from_dict():
    u = TokenUsage()
    u.add_response({"prompt_token_count": 10, "candidates_token_count": 5})
    assert (u.input, u.output, u.thinking, u.calls) == (10, 5, 0, 1)


def test_add_response_derives_output_from_total_when_candidates_missing():
    # Some SDK/model combinations omit candidates but report a total.
    u = TokenUsage()
    u.add_response(
        SimpleNamespace(
            prompt_token_count=100, thoughts_token_count=20, total_token_count=170
        )
    )
    assert u.output == 50  # 170 - 100 - 20
    assert u.total == 170


def test_add_response_none_still_counts_the_call():
    u = TokenUsage()
    u.add_response(None)
    assert u.calls == 1
    assert u.total == 0


def test_add_response_tolerates_none_fields():
    u = TokenUsage()
    u.add_response(
        SimpleNamespace(
            prompt_token_count=None,
            candidates_token_count=None,
            thoughts_token_count=None,
        )
    )
    assert (u.input, u.output, u.thinking, u.calls) == (0, 0, 0, 1)


def test_add_accumulates_across_calls():
    u = TokenUsage()
    md = {"prompt_token_count": 100, "candidates_token_count": 20}
    u.add_response(md)
    u.add_response(md)
    assert u.input == 200
    assert u.output == 40
    assert u.calls == 2


def test_add_and_sub_are_fieldwise():
    a = TokenUsage(input=100, output=20, thinking=5, calls=1)
    b = TokenUsage(input=50, output=10, thinking=1, calls=1)
    s = a + b
    assert (s.input, s.output, s.thinking, s.calls) == (150, 30, 6, 2)
    d = a - b
    assert (d.input, d.output, d.thinking, d.calls) == (50, 10, 4, 0)


def test_sub_clamps_at_zero():
    # A per-file delta must never go negative even if usage is read oddly.
    d = TokenUsage(input=1) - TokenUsage(input=5)
    assert d.input == 0


def test_cost_bills_thinking_at_the_output_rate():
    u = TokenUsage(input=1_000_000, output=500_000, thinking=500_000)
    # input: 1M * $2 = $2 ; (output + thinking) = 1M * $10 = $10
    assert u.cost(2.0, 10.0) == 12.0


def test_cost_zero_prices_is_zero():
    assert TokenUsage(input=999, output=999, thinking=999).cost(0.0, 0.0) == 0.0


# --- pages and lines ----------------------------------------------------- #
BOX = PixelBox(x0=10, y0=20, x1=110, y1=40)


def _page(*lines):
    return PageResult(image_name="p.png", width=200, height=100, lines=list(lines), plain_text="")


def test_a_line_says_why_it_needs_a_look():
    unsure = [OcrWord(text="x", box=BOX, confidence=60)]
    for expected, facts in {
        "": {"second_reading": "read differently"},
        "extra": {"is_extra": True, "position_estimated": True},
        "position": {"position_estimated": True, "words": unsure},
        "unsure": {"words": unsure},
    }.items():
        line = TranscribedLine(text="x", box=BOX, **facts)
        assert line.doubt == expected
        assert line.model_copy(update={"checked": True}).doubt == ""


def test_text_is_rebuilt_from_the_lines():
    def line(text, **facts):
        return TranscribedLine(text=text, box=BOX, **facts)

    page = _page(
        line("LETTERHEAD", is_extra=True), line("Dear Sir,", new_paragraph=True),
        line(""), line("I write to you", new_paragraph=True), line("in haste."),
        line("page 7", is_extra=True, checked=True),
    )
    # No blank line before the first, and nothing of the emptied or unchecked ones.
    assert page.text_from_lines() == "Dear Sir,\n\nI write to you\nin haste.\npage 7"
    assert page.progress() == {"lines": 5, "checked": 1, "doubts": 1}


def test_a_paragraph_or_column_outlives_its_first_line():
    """People empty lines and delete them. What began there begins one line later."""
    def line(text, **facts):
        return TranscribedLine(text=text, box=BOX, **facts)

    page = _page(
        line("first"), line("", new_paragraph=True), line("second"),
        line("", new_block=True, new_paragraph=True), line(" "), line("third"), line("fourth"),
    )
    assert page.text_from_lines() == "first\n\nsecond\n\nthird\nfourth"
    kept = page.lines_without(lambda line: not line.text.strip())
    assert [(l.text, l.new_paragraph, l.new_block) for l in kept] == [
        ("first", False, False), ("second", True, False), ("third", True, True), ("fourth", False, False),
    ]
    assert not page.lines[2].new_paragraph  # the page itself is as it was


def test_a_page_can_be_measured_in_pixels_of_another_size():
    words = [OcrWord(text="x", box=PixelBox(x0=10, y0=20, x1=60, y1=40), confidence=95)]
    page = _page(TranscribedLine(text="x", box=BOX, words=words))
    double = page.resized(400, 300)
    assert (double.width, double.height) == (400, 300)
    assert double.lines[0].box == PixelBox(x0=20, y0=60, x1=220, y1=120)
    assert double.lines[0].words[0].box == PixelBox(x0=20, y0=60, x1=120, y1=120)
    assert page.lines[0].box == BOX  # the original is untouched
