"""Claude: request shape, reply handling and token accounting.

No network: a fake client is swapped in after construction, so what's under test is
the part CursBreaker owns: what it asks for, what it does with the answer, and what
it records as spent. What errors mean is in ``test_providers``.
"""

import base64
from types import SimpleNamespace

import pytest

from cursbreaker.anthropic_client import Client
from cursbreaker.config import Settings
from cursbreaker.models import LineBox
from cursbreaker.providers import Trouble


def _usage(input_tokens=0, output_tokens=0, thinking=None):
    details = SimpleNamespace(thinking_tokens=thinking) if thinking is not None else None
    return SimpleNamespace(
        input_tokens=input_tokens, output_tokens=output_tokens, output_tokens_details=details
    )


def _resp(text="", usage=None, stop_reason="end_turn"):
    content = [SimpleNamespace(type="text", text=text)] if text else []
    return SimpleNamespace(content=content, usage=usage, stop_reason=stop_reason)


def _client(resp, **overrides):
    client = Client(Settings(provider="anthropic", anthropic_api_key="test-key", **overrides))
    client.asked = []
    client.client = SimpleNamespace(messages=SimpleNamespace(
        create=lambda **request: client.asked.append(request) or resp
    ))
    return client


def test_transcribe_text_sends_the_image_and_returns_the_text():
    client = _client(_resp("  line one\nline two  "))
    assert client.transcribe_text(b"JPEG-bytes") == "line one\nline two"
    (sent,) = client.asked
    assert sent["model"] == "claude-sonnet-5-6"
    image, prompt = sent["messages"][0]["content"]
    assert image["source"]["media_type"] == "image/jpeg"
    # The image must arrive intact -- a mangled encoding would transcribe blank
    # pages at full price.
    assert base64.standard_b64decode(image["source"]["data"]) == b"JPEG-bytes"
    assert prompt["type"] == "text" and prompt["text"]


def test_the_model_a_person_has_chosen_reads():
    client = _client(_resp("x"), chosen_models={"anthropic": "claude-opus-5-6"})
    client.transcribe_text(b"d")
    assert client.asked[0]["model"] == client.model == "claude-opus-5-6"


@pytest.mark.parametrize("level, effort", [("", "low"), ("high", "high")])
def test_reasoning_stays_low_unless_the_person_asks_for_more(level, effort):
    # More of it was found to make handwriting worse, and it is billed.
    client = _client(_resp("x"), thinking_level=level)
    client.transcribe_text(b"d")
    assert client.asked[0]["output_config"] == {"effort": effort}


def test_boxes_come_from_the_structured_reply():
    client = _client(_resp('{"lines": [{"text": "hello", "box_2d": [10, 20, 30, 40]}]}'))
    assert client.transcribe_with_boxes(b"d") == [LineBox(text="hello", box_2d=[10, 20, 30, 40])]
    # The schema is requested, not hoped for, and doesn't displace the effort.
    asked = client.asked[0]["output_config"]
    assert asked["format"]["type"] == "json_schema"
    assert asked["format"]["schema"]["required"] == ["lines"]
    assert asked["effort"] == "low"


def test_boxes_are_read_even_when_the_schema_is_skipped():
    raw = '```json\n{"lines": [{"text": "hi", "box_2d": [1, 2, 3, 4]}]}\n```'
    assert _client(_resp(raw)).detect_lines(b"d") == [LineBox(text="hi", box_2d=[1, 2, 3, 4])]


@pytest.mark.parametrize("ask", ["transcribe_text", "detect_lines", "transcribe_with_boxes"])
def test_a_note_about_the_page_is_part_of_every_prompt(ask):
    client = _client(_resp('{"lines": []}'))
    getattr(client, ask)(b"d", note=" Mind the margin.")
    assert " Mind the margin." in client.asked[0]["messages"][0]["content"][1]["text"]


def test_a_reply_cut_off_at_the_limit_costs_neither_the_page_nor_the_count():
    client = _client(_resp(
        '{"lines": [{"text": "one", "box_2d": [1, 2, 3, 4]}, {"text": "tw',
        usage=_usage(1000, 16384), stop_reason="max_tokens",
    ))
    assert client.detect_lines(b"d") == [LineBox(text="one", box_2d=[1, 2, 3, 4])]
    assert client.stopped_early and client.usage.total == 17384


def test_a_refusal_is_not_a_blank_page():
    with pytest.raises(Trouble, match="declined to read this page"):
        _client(_resp(stop_reason="refusal")).transcribe_text(b"d")


def test_thinking_is_shown_by_itself_without_inflating_the_total():
    # Claude bills it inside output_tokens, so the split must preserve the total.
    client = _client(_resp("x", usage=_usage(100, 500, thinking=200)))
    client.transcribe_text(b"d")
    usage = client.usage_by_model["claude-sonnet-5-6"]
    assert (usage.input, usage.output, usage.thinking) == (100, 300, 200)
    assert usage.total == 600 and usage.calls == 1


def test_a_call_with_no_usage_metadata_still_counts_as_a_call():
    client = _client(_resp("x"))
    client.transcribe_text(b"d")
    assert client.usage.calls == 1 and client.usage.total == 0
