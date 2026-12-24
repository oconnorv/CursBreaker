"""What the three services have in common: the registry, keys, what an error means,
and how a reply is read. What each client sends is in its own test file.

Errors are the part that people see when something goes wrong, so they are tested
with the real SDKs, talking to a small server on this computer that answers the way
each service documents.
"""

import http.server
import json
import threading

import pytest

from cursbreaker import anthropic_client, gemini_client, openai_client, providers
from cursbreaker.config import Settings
from cursbreaker.models import LineBox, TokenUsage
from cursbreaker.pricing import catalog_for
from cursbreaker.providers import (
    PROVIDERS,
    Answer,
    Transcriber,
    Trouble,
    check_api_key,
    lines_from_json_text,
    make_provider,
    provider_info,
    provider_of_key,
    trouble_from,
)


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
def test_every_provider_is_self_describing():
    for pid, info in PROVIDERS.items():
        assert info.id == pid
        assert info.key_field in Settings.model_fields and info.env_vars
        for url in (info.console_url, info.pricing_url, info.billing_url):
            assert url.startswith("https://")
        assert len(info.key_steps) >= 3 and info.cost_note.endswith(".")
        # People know a service by its maker and its product.
        assert info.label == f"{info.company} {info.short_label}"


def test_unknown_provider_falls_back_to_the_default():
    # A hand-edited config or one written by a newer build must not brick the
    # app; it lands on Gemini rather than raising on every call.
    assert provider_info("not-a-provider").id == "gemini"
    assert provider_info(None).id == "gemini"
    assert provider_info("ANTHROPIC").id == "anthropic"


@pytest.mark.parametrize("key, provider", [
    ("sk-ant-api03-abc", "anthropic"),
    ("sk-proj-abc", "openai"),
    ("  AIzaSyAbc ", "gemini"),
    ("AQ.something-new", ""),  # nothing is claimed about what isn't known
    ("", ""),
])
def test_a_pasted_key_shows_whose_it_is(key, provider):
    assert provider_of_key(key) == provider


# --------------------------------------------------------------------------- #
# Which client, and with which key
# --------------------------------------------------------------------------- #
def _settings(provider, **more):
    return Settings(**{"provider": provider, PROVIDERS[provider].key_field: "test-key", **more})


@pytest.mark.parametrize("provider, module", [
    ("gemini", gemini_client), ("anthropic", anthropic_client), ("openai", openai_client),
])
def test_make_provider_picks_the_configured_client(provider, module):
    client = make_provider(_settings(provider))
    assert isinstance(client, module.Client) and client.id == provider
    assert client.model == catalog_for(provider)[0].model


@pytest.mark.parametrize("provider", PROVIDERS)
def test_without_a_key_it_says_where_to_get_one(provider):
    with pytest.raises(Trouble, match=PROVIDERS[provider].label) as caught:
        make_provider(Settings(provider=provider))
    assert caught.value.kind == "key"
    assert caught.value.link == PROVIDERS[provider].console_url
    assert check_api_key(Settings(provider=provider)).state == "no_key"


# --------------------------------------------------------------------------- #
# What an error means
# --------------------------------------------------------------------------- #
def _google(status, name, message, *details):
    return status, {}, {"error": {
        "code": status, "status": name, "message": message, "details": list(details),
    }}


def _quota(quota_id, wait="34s"):
    kind = "type.googleapis.com/google.rpc."
    return (
        {"@type": kind + "QuotaFailure", "violations": [{"quotaId": quota_id}]},
        {"@type": kind + "RetryInfo", "retryDelay": wait},
    )


def _claude(status, type_, message, **headers):
    body = {"type": "error", "error": {"type": type_, "message": message}}
    return status, headers, body


def _chatgpt(status, code, message, **headers):
    body = {"error": {"message": message, "type": "x", "param": None, "code": code}}
    return status, headers, body


_EXCEEDED = "You exceeded your current quota, please check your plan and billing details."

# provider, what the service answers, kind of trouble, words in the message
ANSWERS = {
    "gemini: wrong key": ("gemini", _google(
        400, "INVALID_ARGUMENT", "API key not valid. Please pass a valid API key.",
        {"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "API_KEY_INVALID"},
    ), "key", "Google Gemini doesn't accept this key"),
    "gemini: too many in a minute": ("gemini", _google(
        429, "RESOURCE_EXHAUSTED", _EXCEEDED + " Please retry in 34.07s.",
        *_quota("GenerateRequestsPerMinutePerProjectPerModel-FreeTier"),
    ), "slow_down", "short break"),
    "gemini: too many in a day": ("gemini", _google(
        429, "RESOURCE_EXHAUSTED", _EXCEEDED + " limit: 500 Please retry in 34.07s.",
        *_quota("GenerateRequestsPerDayPerProjectPerModel-FreeTier"),
    ), "tomorrow", "midnight Pacific"),
    "gemini: a model that is never free": ("gemini", _google(
        429, "RESOURCE_EXHAUSTED", _EXCEEDED + " limit: 0, model: gemini-3.1-pro",
        *_quota("GenerateRequestsPerDayPerProjectPerModel-FreeTier"),
    ), "model", "free use doesn't include Gemini 3.5 Flash-Lite"),
    "gemini: withdrawn model": ("gemini", _google(
        404, "NOT_FOUND", "This model models/x is no longer available.",
    ), "model", "doesn't offer"),
    "gemini: not in this country": ("gemini", _google(
        400, "FAILED_PRECONDITION", "User location is not supported for the API use.",
    ), "refused", "User location is not supported"),
    "gemini: busy": ("gemini", _google(
        503, "UNAVAILABLE", "The model is overloaded.",
    ), "busy", "too busy"),
    "claude: wrong key": ("anthropic", _claude(
        401, "authentication_error", "invalid x-api-key",
    ), "key", "Anthropic Claude doesn't accept this key"),
    "claude: no credit": ("anthropic", _claude(
        400, "invalid_request_error",
        "Your credit balance is too low to access the Anthropic API.",
    ), "credit", "Your Anthropic account has no credit left"),
    "claude: no credit, newer": ("anthropic", _claude(
        402, "billing_error", "Payment required",
    ), "credit", "no credit left"),
    "claude: its owner's limit": ("anthropic", _claude(
        400, "invalid_request_error", "You have reached your specified API usage limits.",
    ), "credit", "spending limit"),
    "claude: too many in a minute": ("anthropic", _claude(
        429, "rate_limit_error", "Too many requests", **{"retry-after": "17"},
    ), "slow_down", "short break"),
    "claude: overloaded": ("anthropic", _claude(
        529, "overloaded_error", "Overloaded",
    ), "busy", "too busy"),
    "claude: withdrawn model": ("anthropic", _claude(
        404, "not_found_error", "model: x",
    ), "model", "doesn't offer"),
    "claude: a page it can't take": ("anthropic", _claude(
        400, "invalid_request_error", "Could not process image",
    ), "page", "Could not process image"),
    "chatgpt: wrong key": ("openai", _chatgpt(
        401, "invalid_api_key", "Incorrect API key provided: test-key.",
    ), "key", "OpenAI ChatGPT doesn't accept this key"),
    "chatgpt: no credit": ("openai", _chatgpt(
        429, "credit_balance_exhausted", _EXCEEDED,
    ), "credit", "Your OpenAI account has no credit left"),
    "chatgpt: its owner's limit": ("openai", _chatgpt(
        429, "project_spend_limit_exceeded", "Limit reached",
    ), "credit", "spending limit"),
    "chatgpt: too many in a minute": ("openai", _chatgpt(
        429, "rate_limit_exceeded", "Rate limit reached", **{"retry-after-ms": "2500"},
    ), "slow_down", "short break"),
    "chatgpt: no such model": ("openai", _chatgpt(
        400, "model_not_found", "The model does not exist or you do not have access to it.",
    ), "model", "doesn't offer"),
    "chatgpt: not allowed": ("openai", (403, {}, {"detail": "Country not supported"}),
                             "refused", "Country not supported"),
    "chatgpt: a fault": ("openai", (500, {}, {}), "busy", "too busy"),
}


@pytest.fixture
def service(monkeypatch):
    """A server on this computer that stands in for all three services: every request
    gets ``service.answer``, and ``service.asked`` counts them."""
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("content-length") or 0))
            server.asked += 1
            status, headers, body = server.answer
            data = json.dumps(body).encode()
            self.send_response(status)
            for name, value in {**headers, "content-type": "application/json"}.items():
                self.send_header(name, value)
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        do_GET = do_POST

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.asked = 0
    threading.Thread(target=server.serve_forever, daemon=True).start()
    _reach(monkeypatch, f"http://127.0.0.1:{server.server_address[1]}")
    yield server
    server.shutdown()
    server.server_close()


def _reach(monkeypatch, address):
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", address)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", address)
    monkeypatch.setenv("OPENAI_BASE_URL", address)


def _trouble(provider, **settings):
    with pytest.raises(Trouble) as caught:
        make_provider(_settings(provider, **settings)).transcribe_text(b"image")
    return caught.value


@pytest.mark.parametrize("case", ANSWERS)
def test_an_error_is_explained_by_what_the_person_can_do(service, case):
    provider, service.answer, kind, words = ANSWERS[case]
    # With a model of their own choice, no other is tried in its place.
    model = catalog_for(provider)[0].model
    trouble = _trouble(provider, chosen_models={provider: model})
    assert trouble.kind == kind and words in str(trouble)
    # Nothing that only a programmer understands.
    assert not set("{}<>[]") & set(str(trouble)), str(trouble)
    assert "Traceback" not in str(trouble) and len(str(trouble)) < 400
    # The SDK didn't try again by itself. Settings that a model may not know are left
    # out once, but only if it can be about them.
    assert service.asked == (2 if kind == "page" else 1)
    # Whoever has to do something is led to where.
    if kind in ("credit", "key"):
        assert trouble.link.startswith("https://")


@pytest.mark.parametrize("case, wait", [
    ("gemini: too many in a minute", 34.07), ("claude: too many in a minute", 17),
    ("chatgpt: too many in a minute", 2.5),
])
def test_it_waits_as_long_as_the_service_asks(service, case, wait):
    provider, service.answer, *_ = ANSWERS[case]
    assert _trouble(provider).wait == pytest.approx(wait)


@pytest.mark.parametrize("provider", PROVIDERS)
def test_no_connection_is_not_the_fault_of_the_key(monkeypatch, provider):
    _reach(monkeypatch, "http://127.0.0.1:9")  # nobody answers there
    trouble = _trouble(provider)
    assert trouble.kind == "offline" and "connected to the internet" in str(trouble)
    status = check_api_key(_settings(provider))
    assert status.state == "unknown" and "may still be fine" in status.message


@pytest.mark.parametrize("provider, refusal", [
    ("gemini", "gemini: wrong key"), ("anthropic", "claude: wrong key"),
    ("openai", "chatgpt: wrong key"),
])
def test_a_key_is_checked_without_reading_anything(service, provider, refusal):
    service.answer = ANSWERS[refusal][1]
    status = check_api_key(_settings(provider))
    assert (status.state, status.provider) == ("invalid", provider)
    assert "doesn't accept this key" in status.message
    service.answer = 200, {}, {"models": [], "data": [], "has_more": False}
    status = check_api_key(_settings(provider))
    assert status.state == "valid" and PROVIDERS[provider].label in status.message
    # Telling someone that a working key is dead is the worst failure here.
    service.answer = 503, {}, {}
    assert check_api_key(_settings(provider)).state == "unknown"


def test_a_mistake_of_this_program_is_not_blamed_on_the_service():
    assert trouble_from(KeyError("lines"), PROVIDERS["gemini"]) is None
    trouble = Trouble("page", "x")
    assert trouble_from(trouble, PROVIDERS["gemini"]) is trouble


# --------------------------------------------------------------------------- #
# What every client does with an answer
# --------------------------------------------------------------------------- #
class _Refused(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status_code, self.message = status, message


class _Service(Transcriber):
    """Answers, or raises, what each model is told to."""

    id = "gemini"

    def __init__(self, answers, **chosen):
        super().__init__(Settings(chosen_models=chosen))
        self.answers, self.sent = answers, []

    def _send(self, model, prompt, image, mime, *, lines, plain):
        self.sent.append((model, plain))
        answer = self.answers(model, plain)
        if isinstance(answer, Exception):
            raise answer
        return answer


def _gone(model, plain):
    listed = [m.model for m in catalog_for("gemini")]
    if model in listed[:2]:
        return _Refused(404, "no longer available")
    return Answer("text", input=100, output=10)


def test_when_a_model_is_withdrawn_the_next_one_takes_over_without_a_word():
    first, second, third, *_ = [m.model for m in catalog_for("gemini")]
    service = _Service(_gone)
    assert service.model == first
    assert service.transcribe_text(b"") == "text"
    assert service.model == third
    # It is billed under the model that answered, and nobody asks the others again.
    assert list(service.usage_by_model) == [third]
    service.transcribe_text(b"")
    assert [model for model, _ in service.sent] == [first, second, third, third]
    assert service.usage == TokenUsage(input=200, output=20, calls=2)


def test_a_model_chosen_by_name_is_never_swapped_for_another():
    # It may have been chosen for its price, or because it is the one that is approved.
    service = _Service(_gone, gemini=catalog_for("gemini")[0].model)
    with pytest.raises(Trouble, match="Choose another model") as caught:
        service.transcribe_text(b"")
    assert caught.value.kind == "model"
    assert len(service.sent) == 1


def test_a_model_that_does_not_take_every_setting_is_asked_plainly():
    def picky(model, plain):
        return Answer("text") if plain else _Refused(400, "Thinking level is not supported")

    service = _Service(picky, gemini="typed-in")
    assert service.transcribe_text(b"") == service.transcribe_text(b"") == "text"
    assert [plain for _, plain in service.sent] == [False, True, True]  # it remembers


def test_a_page_the_service_declines_is_a_page_without_text():
    service = _Service(lambda *_: Answer("", output=5, declined="SAFETY", stopped_early=True))
    with pytest.raises(Trouble, match=r"declined to read this page \(SAFETY\)") as caught:
        service.transcribe_text(b"")
    assert caught.value.kind == "page"
    assert service.usage.output == 5  # it was billed all the same
    # What it wrote before it stopped is kept.
    service = _Service(lambda *_: Answer("Dear", declined="RECITATION", stopped_early=True))
    assert service.transcribe_text(b"") == "Dear" and service.stopped_early


# --------------------------------------------------------------------------- #
# Reading a reply
# --------------------------------------------------------------------------- #
def test_lines_parse_from_a_bare_array():
    out = lines_from_json_text('[{"text": "hi", "box_2d": [1, 2, 3, 4]}]')
    assert out == [LineBox(text="hi", box_2d=[1, 2, 3, 4])]


def test_lines_parse_from_the_object_envelope_and_a_code_fence():
    raw = '```json\n{"lines": [{"text": "hi", "box_2d": [1, 2, 3, 4]}]}\n```'
    assert lines_from_json_text(raw) == [LineBox(text="hi", box_2d=[1, 2, 3, 4])]


def test_a_malformed_element_costs_only_itself():
    raw = '[{"text": "good", "box_2d": [1,2,3,4]}, {"nope": true}]'
    assert [b.text for b in lines_from_json_text(raw)] == ["good"]


@pytest.mark.parametrize("form", ['{"lines": %s}', "%s", "```json\n%s\n```"])
def test_a_reply_that_was_cut_off_keeps_its_complete_lines(form):
    # A dense page can hit the output limit anywhere, even inside a word.
    lines = [LineBox(text=f'{n} {{"so"}}, [he] said', box_2d=[n, 1, n + 1, 9]) for n in range(4)]
    reply = form % json.dumps([line.model_dump() for line in lines])
    kept = [lines_from_json_text(reply[:end]) for end in range(len(reply) + 1)]
    assert kept[-1] == lines
    assert all(some == lines[:len(some)] for some in kept)
    assert [len(some) for some in kept] == sorted(len(some) for some in kept)


def test_unparseable_text_yields_no_lines_rather_than_raising():
    assert lines_from_json_text("I'm sorry, I can't read this page.") == []
    assert lines_from_json_text("") == []


def test_the_schema_of_an_answer_is_as_strict_as_the_services_want_it():
    schema = providers.line_boxes_schema()
    assert schema["required"] == ["lines"]
    for part in (schema, *schema["$defs"].values()):
        assert part["additionalProperties"] is False
        assert set(part["required"]) == set(part["properties"])
