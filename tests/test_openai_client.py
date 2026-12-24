"""ChatGPT: request shape, reply handling and token accounting.

No network: a fake client is swapped in after construction. What errors mean is in
``test_providers``.
"""

import base64
from types import SimpleNamespace

import pytest

from cursbreaker.config import Settings
from cursbreaker.models import LineBox
from cursbreaker.openai_client import Client
from cursbreaker.providers import Trouble


def _usage(input_tokens=0, output_tokens=0, reasoning=None):
    details = SimpleNamespace(reasoning_tokens=reasoning) if reasoning is not None else None
    return SimpleNamespace(
        input_tokens=input_tokens, output_tokens=output_tokens, output_tokens_details=details
    )


def _resp(text="", usage=None, unfinished="", refusal=""):
    part = SimpleNamespace(type="refusal", refusal=refusal) if refusal else SimpleNamespace(
        type="output_text", text=text
    )
    return SimpleNamespace(
        output_text=text, usage=usage, status="incomplete" if unfinished else "completed",
        incomplete_details=SimpleNamespace(reason=unfinished) if unfinished else None,
        output=[SimpleNamespace(type="reasoning"), SimpleNamespace(type="message", content=[part])],
    )


def _client(resp, **overrides):
    client = Client(Settings(provider="openai", openai_api_key="test-key", **overrides))
    client.asked = []
    client.client = SimpleNamespace(responses=SimpleNamespace(
        create=lambda **request: client.asked.append(request) or resp
    ))
    return client


def test_transcribe_text_sends_a_data_url_image_and_returns_the_text():
    client = _client(_resp("  transcribed  "))
    assert client.transcribe_text(b"JPEG-bytes") == "transcribed"
    (sent,) = client.asked
    assert sent["model"] == "gpt-6.2-sol"
    image, prompt = sent["input"][0]["content"]
    start, payload = image["image_url"].split(",", 1)
    assert start == "data:image/jpeg;base64"
    assert base64.standard_b64decode(payload) == b"JPEG-bytes"
    assert prompt["type"] == "input_text" and prompt["text"]


@pytest.mark.parametrize("settings, detail, effort", [
    ({}, "high", "low"),
    # Never coarser than "high": its "low" can't make out handwriting.
    ({"media_resolution": "low"}, "high", "low"),
    ({"media_resolution": "highest", "thinking_level": "medium"}, "original", "medium"),
])
def test_how_closely_it_looks_and_how_long_it_thinks(settings, detail, effort):
    client = _client(_resp("x"), **settings)
    client.transcribe_text(b"d")
    (sent,) = client.asked
    assert sent["input"][0]["content"][0]["detail"] == detail
    assert sent["reasoning"] == {"effort": effort}


def test_a_model_that_does_not_know_every_setting_still_looks_closely():
    class Refused(Exception):
        status_code, body = 400, {"message": "Unsupported parameter: reasoning"}

    client = _client(_resp("text"), media_resolution="highest")
    answer = client.client.responses.create

    def create(**request):
        if "reasoning" in request:
            client.asked.append(request)
            raise Refused("Unsupported parameter: reasoning")
        return answer(**request)

    client.client.responses.create = create
    assert client.transcribe_text(b"d") == "text"
    first, second = client.asked
    assert first["input"][0]["content"][0]["detail"] == "original"
    assert second["input"][0]["content"][0]["detail"] == "high" and "reasoning" not in second


def test_boxes_come_from_the_structured_reply():
    client = _client(_resp('{"lines": [{"text": "hello", "box_2d": [10, 20, 30, 40]}]}'))
    assert client.transcribe_with_boxes(b"d") == [LineBox(text="hello", box_2d=[10, 20, 30, 40])]
    asked = client.asked[0]["text"]["format"]
    assert asked["type"] == "json_schema" and asked["strict"] is True
    assert asked["schema"]["required"] == ["lines"]


def test_boxes_are_read_even_when_the_schema_is_skipped():
    client = _client(_resp('[{"text": "hi", "box_2d": [1,2,3,4]}]'))
    assert client.detect_lines(b"d") == [LineBox(text="hi", box_2d=[1, 2, 3, 4])]


@pytest.mark.parametrize("ask", ["transcribe_text", "detect_lines", "transcribe_with_boxes"])
def test_a_note_about_the_page_is_part_of_every_prompt(ask):
    client = _client(_resp('{"lines": []}'))
    getattr(client, ask)(b"d", note=" Mind the margin.")
    assert " Mind the margin." in client.asked[0]["input"][0]["content"][1]["text"]


def test_a_reply_cut_off_at_the_limit_costs_neither_the_page_nor_the_count():
    client = _client(_resp(
        '{"lines": [{"text": "one", "box_2d": [1, 2, 3, 4]}, {"text": "tw',
        usage=_usage(1000, 16384), unfinished="max_output_tokens",
    ))
    assert client.detect_lines(b"d") == [LineBox(text="one", box_2d=[1, 2, 3, 4])]
    assert client.stopped_early and client.usage.total == 17384


@pytest.mark.parametrize("resp", [
    _resp(refusal="I can't help with that."), _resp(unfinished="content_filter"),
])
def test_a_refusal_is_not_a_blank_page(resp):
    with pytest.raises(Trouble, match="declined to read this page"):
        _client(resp).transcribe_text(b"d")


def test_thinking_is_shown_by_itself_without_inflating_the_total():
    client = _client(_resp("x", usage=_usage(10, 400, reasoning=150)))
    client.transcribe_text(b"d")
    usage = client.usage_by_model["gpt-6.2-sol"]
    assert (usage.input, usage.output, usage.thinking) == (10, 250, 150)
    assert usage.total == 410 and usage.calls == 1
