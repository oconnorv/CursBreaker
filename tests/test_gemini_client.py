"""Gemini: request shape, reply handling and token accounting.

No network: a fake client is swapped in after construction. What errors mean is in
``test_providers``.
"""

from types import SimpleNamespace

import pytest
from google.genai import types

from cursbreaker.config import Settings
from cursbreaker.gemini_client import Client
from cursbreaker.models import LineBox
from cursbreaker.providers import Trouble


def _resp(text="", reason="STOP", usage=None, blocked=None):
    return types.GenerateContentResponse(
        candidates=None if blocked else [types.Candidate(
            content=types.Content(parts=[types.Part(text=text)]), finish_reason=reason,
        )],
        prompt_feedback={"block_reason": blocked} if blocked else None,
        usage_metadata=usage,
    )


def _client(resp, **overrides):
    client = Client(Settings(api_key="test-key", **overrides))
    client.asked = []
    client.client = SimpleNamespace(models=SimpleNamespace(
        generate_content=lambda **request: client.asked.append(request) or resp
    ))
    return client


def test_transcribe_text_sends_the_image_and_returns_the_text():
    client = _client(_resp("  line one\nline two  "))
    assert client.transcribe_text(b"JPEG-bytes") == "line one\nline two"
    (sent,) = client.asked
    assert sent["model"] == "gemini-3.5-flash-lite"
    prompt, image = sent["contents"]
    assert prompt and image.inline_data.mime_type == "image/jpeg"
    assert image.inline_data.data == b"JPEG-bytes"


@pytest.mark.parametrize("model, chosen, asked_for", [
    ("gemini-3.5-flash-lite", "", "MINIMAL"),  # as little as each model allows
    ("gemini-3.8-flash", "", "LOW"),
    ("typed-in", "", "LOW"),
    ("gemini-3.5-flash-lite", "high", "HIGH"),
])
def test_it_thinks_as_little_as_it_may_unless_the_person_asks_for_more(model, chosen, asked_for):
    client = _client(_resp("x"), thinking_level=chosen, chosen_models={"gemini": model})
    client.transcribe_text(b"d")
    assert client.asked[0]["config"].thinking_config.thinking_level == asked_for


@pytest.mark.parametrize("detail, asked_for", [
    ("high", "HIGH"), ("highest", "HIGH"), ("medium", "MEDIUM"), ("low", "LOW"),
])
def test_how_closely_it_looks(detail, asked_for):
    client = _client(_resp("x"), media_resolution=detail)
    client.transcribe_text(b"d")
    assert client.asked[0]["config"].media_resolution == f"MEDIA_RESOLUTION_{asked_for}"


def test_boxes_are_asked_for_as_a_list_and_read_from_it():
    client = _client(_resp('[{"text": "hello", "box_2d": [10, 20, 30, 40]}]'))
    assert client.transcribe_with_boxes(b"d") == [LineBox(text="hello", box_2d=[10, 20, 30, 40])]
    config = client.asked[0]["config"]
    assert config.response_mime_type == "application/json"
    assert config.response_schema == list[LineBox]
    # The envelope that the other services need would contradict that.
    assert '"lines"' not in client.asked[0]["contents"][0]


@pytest.mark.parametrize("ask", ["transcribe_text", "detect_lines", "transcribe_with_boxes"])
def test_a_note_about_the_page_is_part_of_every_prompt(ask):
    client = _client(_resp("[]"))
    getattr(client, ask)(b"d", note=" Mind the margin.")
    assert " Mind the margin." in client.asked[0]["contents"][0]


def test_a_reply_cut_off_at_the_limit_keeps_its_complete_lines():
    client = _client(_resp(
        '[{"text": "one", "box_2d": [1, 2, 3, 4]}, {"text": "tw', reason="MAX_TOKENS"
    ))
    assert client.detect_lines(b"d") == [LineBox(text="one", box_2d=[1, 2, 3, 4])]
    assert client.stopped_early


@pytest.mark.parametrize("resp", [
    _resp(reason="SAFETY"), _resp(reason="RECITATION"), _resp(blocked="PROHIBITED_CONTENT"),
])
def test_a_refusal_is_not_a_blank_page(resp):
    with pytest.raises(Trouble, match="declined to read this page"):
        _client(resp).transcribe_text(b"d")


def test_what_an_answer_used_is_added_up():
    client = _client(_resp("ok", usage={
        "prompt_token_count": 300, "candidates_token_count": 40,
        "thoughts_token_count": 10, "total_token_count": 350,
    }))
    assert client.usage.calls == 0  # nothing billed before the first call
    client.transcribe_text(b"d")
    client.transcribe_text(b"d")
    usage = client.usage_by_model["gemini-3.5-flash-lite"]
    assert (usage.input, usage.output, usage.thinking, usage.calls) == (600, 80, 20, 2)
