"""Signing in with a ChatGPT plan, and reading pages on it, against a make-believe
OpenAI (see ``fake_openai``) that is as strict as its description of the real one."""

import stat
import sys
import time
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from fake_openai import FakeOpenAI, point_to
from fastapi.testclient import TestClient

from cursbreaker import chatgpt_plan, server
from cursbreaker.config import Settings, load_settings, save_settings
from cursbreaker.models import LineBox
from cursbreaker.pricing import cost_of
from cursbreaker.providers import Trouble, check_api_key, is_ready, make_provider

PLAN = Settings(provider="openai", chatgpt_plan=True)


@pytest.fixture
def openai(monkeypatch):
    fake = FakeOpenAI()
    point_to(fake, monkeypatch)
    monkeypatch.setattr(chatgpt_plan, "_attempt", None)
    monkeypatch.setattr(server, "_sign_in_problem", "")
    yield fake
    fake.stop()


def _answer(to: str) -> dict:
    """What the browser brings back after the person has agreed on the page ``to``."""
    back = httpx.get(to).headers["location"]
    return {name: value for name, (value, *_) in parse_qs(urlsplit(back).query).items()}


def _sign_in() -> None:
    chatgpt_plan.finish(_answer(chatgpt_plan.begin(8765)))


# ---- signing in ------------------------------------------------------------- #
def test_signing_in_the_first_time_registers_this_copy_of_the_program(openai):
    assert not chatgpt_plan.signed_in() and not is_ready(PLAN)
    to = chatgpt_plan.begin(8765)
    assert chatgpt_plan.signing_in()
    chatgpt_plan.finish(_answer(to))
    assert not chatgpt_plan.signing_in()
    assert chatgpt_plan.signed_in() and chatgpt_plan.account() == "mary@example.org"
    (first,) = openai.to("/api/accounts/authorize")
    assert first["client_id"] == "dynamic_agent_client" and first["agent_name_hint"]
    assert first["redirect_uri"] == "http://127.0.0.1:8765/auth/callback"

    # Later, it is the same copy, whichever port it uses then.
    chatgpt_plan.finish(_answer(chatgpt_plan.begin(9000)))
    again = openai.to("/api/accounts/authorize")[1]
    assert again["client_id"] == "oaiapp_1" and "agent_name_hint" not in again
    assert again["ext_agent_host_id"] == first["ext_agent_host_id"]
    assert again["id_token_hint"] and again["state"] != first["state"]


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no such permissions")
def test_only_the_owner_of_the_computer_can_read_what_is_kept(openai):
    _sign_in()
    assert stat.S_IMODE(chatgpt_plan._file().stat().st_mode) == 0o600


@pytest.mark.parametrize("change, says", [
    ({"state": "of someone else"}, "sign in again"),
    ({"error": "access_denied"}, "didn't allow"),
    ({"error": "server_error", "code": ""}, "server_error"),
    ({"client_id": ""}, "doesn't fit"),
])
def test_only_an_answer_to_what_was_asked_is_taken(openai, change, says):
    answer = _answer(chatgpt_plan.begin(8765)) | change
    with pytest.raises(Trouble, match=says):
        chatgpt_plan.finish(answer)
    assert not chatgpt_plan.signed_in() and not openai.to("/api/accounts/oauth/token")


def test_an_answer_counts_once(openai):
    answer = _answer(chatgpt_plan.begin(8765))
    chatgpt_plan.finish(answer)
    with pytest.raises(Trouble, match="sign in again"):
        chatgpt_plan.finish(answer)
    assert chatgpt_plan.signed_in()


@pytest.mark.parametrize("claims", [
    {"iss": "https://example.org"}, {"aud": "oaiapp_2"}, {"nonce": "another"},
    {"exp": 1_000_000_000},
])
def test_an_identity_that_is_not_meant_for_this_sign_in_is_refused(openai, claims):
    openai.claims = claims
    with pytest.raises(Trouble, match="couldn't be verified"):
        _sign_in()
    assert not chatgpt_plan.signed_in()


def test_an_identity_that_openai_has_not_signed_is_refused(openai, monkeypatch):
    signed = openai.signed

    def forged(claims):
        head, body, signature = signed(claims).split(".")
        return ".".join([head, signed(claims | {"email": "eve@example.org"}).split(".")[1], signature])

    monkeypatch.setattr(openai, "signed", forged)
    with pytest.raises(Trouble, match="couldn't be verified"):
        _sign_in()
    assert not chatgpt_plan.signed_in()


def test_an_account_whose_plan_may_not_be_used_is_told_so(openai):
    openai.scope = "openid email"
    with pytest.raises(Trouble, match="administrator"):
        _sign_in()
    assert not chatgpt_plan.signed_in()


def test_without_the_internet_it_says_so_before_the_browser_leaves(openai):
    openai.stop()
    with pytest.raises(Trouble) as caught:
        chatgpt_plan.begin(8765)
    assert caught.value.kind == "offline" and not chatgpt_plan.signing_in()


def test_signing_out_ends_it_at_openai_too(openai):
    _sign_in()
    assert chatgpt_plan.sign_out() is True
    assert openai.to("/api/accounts/oauth/revoke")[0]["token"] == "refresh-1"
    assert not chatgpt_plan.signed_in() and chatgpt_plan.account() == ""
    chatgpt_plan.begin(8765)
    assert chatgpt_plan._load().client_id == "oaiapp_1"  # which it stays registered as


def test_signing_out_works_here_even_if_openai_cannot_be_told(openai):
    _sign_in()
    openai.errors["/api/accounts/oauth/revoke"] = (503, {})
    assert chatgpt_plan.sign_out() is False
    assert not chatgpt_plan.signed_in()


# ---- staying signed in --------------------------------------------------------- #
def test_a_token_is_renewed_before_it_ends_and_the_new_ones_replace_it(openai):
    openai.life = 60
    _sign_in()
    openai.life = 3600
    assert chatgpt_plan.offered_models() == ["gpt-6.2-sol", "gpt-6.2-new"]
    assert chatgpt_plan._load().refresh_token == "refresh-2"
    chatgpt_plan.offered_models()
    assert [sent["grant_type"] for sent in openai.to("/api/accounts/oauth/token")] == [
        "authorization_code", "refresh_token"
    ]


def test_a_token_that_was_taken_back_is_renewed_once(openai):
    _sign_in()
    openai.access = "another"
    assert chatgpt_plan.offered_models()
    assert chatgpt_plan._load().access_token == "access-2"


def test_when_the_login_has_ended_the_person_signs_in_again(openai):
    _sign_in()
    openai.access = openai.refresh = "ended"
    with pytest.raises(Trouble, match="Sign in again") as caught:
        chatgpt_plan.offered_models()
    assert caught.value.kind == "key" and not chatgpt_plan.signed_in()
    assert check_api_key(PLAN).state == "no_key"


def test_a_fault_at_openai_does_not_end_the_login(openai):
    openai.life = 60
    _sign_in()
    openai.errors["/api/accounts/oauth/token"] = (503, {})
    with pytest.raises(Trouble) as caught:
        chatgpt_plan.offered_models()
    assert caught.value.kind == "busy" and chatgpt_plan.signed_in()
    assert check_api_key(PLAN).state == "unknown"


# ---- reading ---------------------------------------------------------------------- #
def test_a_page_is_read_on_the_plan_and_costs_nothing_extra(openai):
    _sign_in()
    client = make_provider(PLAN)
    assert client.transcribe_text(b"JPEG") == "Dear Mary," and client.model == "gpt-6.2-sol"
    (sent,) = openai.to("/v1/responses")
    assert sent["input"][0]["content"][0]["image_url"].startswith("data:image/jpeg;base64,")
    used = client.usage_by_model["plan:gpt-6.2-sol"]
    assert (used.input, used.output, used.thinking, used.calls) == (1500, 300, 100, 1)
    assert cost_of(client.usage_by_model) == 0


def test_lines_come_in_the_form_that_is_asked_for(openai):
    _sign_in()
    openai.text = '{"lines": [{"text": "hello", "box_2d": [10, 20, 30, 40]}]}'
    assert make_provider(PLAN).transcribe_with_boxes(b"d") == [
        LineBox(text="hello", box_2d=[10, 20, 30, 40])
    ]
    assert openai.to("/v1/responses")[0]["text"]["format"]["type"] == "json_schema"


def test_what_a_plan_does_not_take_is_left_out_from_then_on(openai, monkeypatch):
    _sign_in()
    monkeypatch.setattr("fake_openai.UNSUPPORTED", {"text", "reasoning"})
    openai.text = '{"lines": [{"text": "hello", "box_2d": [10, 20, 30, 40]}]}'
    client = make_provider(PLAN)
    assert client.transcribe_with_boxes(b"d") and client.transcribe_with_boxes(b"e")
    assert ["text" in sent for sent in openai.to("/v1/responses")] == [True, False, False]


@pytest.mark.parametrize("offered, reads", [
    (["gpt-6.2-new", "gpt-6.2-sol"], "gpt-6.2-sol"),  # the best value among those we know
    (["gpt-9", "gpt-8"], "gpt-9"),                    # none of them: OpenAI's own order
    ([], "gpt-6.2-sol"),                              # it doesn't say
])
def test_it_reads_with_a_model_that_the_plan_has(openai, offered, reads):
    _sign_in()
    openai.models = [{"slug": m, "visibility": "list"} for m in offered]
    assert make_provider(PLAN).model == reads


def test_a_model_that_someone_has_chosen_is_kept(openai):
    _sign_in()
    chosen = PLAN.model_copy(update={"chosen_models": {"openai": "gpt-9"}})
    assert make_provider(chosen).model == "gpt-9"


def _error(code, status=0, **more):
    return (status, {"error": {"code": code, "message": "It says why.", **more}})


@pytest.mark.parametrize("error, kind", [
    (_error("subscription_sharing_usage_limit_exceeded", 429), "tomorrow"),
    (_error("subscription_sharing_user_not_eligible", 403), "refused"),
    (_error("subscription_sharing_usage_unavailable", 503), "busy"),
    (_error("subscription_sharing_user_unavailable", 503), "busy"),
    (_error("subscription_sharing_unsupported_capability", 400, param="model"), "model"),
    (_error("chatpass_v2_scope_not_authorized", 403), "refused"),
    ((403, {"detail": "Not in this region."}), "refused"),
    ((503, {"detail": "Later."}), "busy"),
])
def test_what_is_in_the_way_is_said_in_plain_words(openai, error, kind):
    _sign_in()
    openai.models = [{"slug": "gpt-6.2-sol", "visibility": "list"}]
    client = make_provider(PLAN)
    openai.errors["/v1/responses"] = error
    with pytest.raises(Trouble) as caught:
        client.transcribe_text(b"d")
    assert caught.value.kind == kind and chatgpt_plan.signed_in()


@pytest.mark.parametrize("last, kind", [
    ({"type": "response.failed", "response": {
        "id": "r", "object": "response", "status": "failed", "output": [],
        "error": {"code": "subscription_sharing_usage_limit_exceeded", "message": "No more."},
    }}, "tomorrow"),
    ({"type": "response.failed", "response": {
        "id": "r", "object": "response", "status": "failed", "output": [],
        "error": {"code": "server_error", "message": "Sorry."},
    }}, "busy"),
    ({"type": "error", "code": "rate_limit_exceeded", "message": "Slowly."}, "slow_down"),
    ({"type": "response.output_text.delta", "delta": "Mary", "item_id": "m",
      "output_index": 0, "content_index": 0}, "busy"),  # and then nothing more
])
def test_an_answer_that_breaks_off_does_not_count(openai, last, kind):
    _sign_in()
    client = make_provider(PLAN)
    openai.events = [{"type": "response.output_text.delta", "delta": "Dear ", "item_id": "m",
                      "output_index": 0, "content_index": 0}, last]
    with pytest.raises(Trouble) as caught:
        client.transcribe_text(b"d")
    assert caught.value.kind == kind and not client.usage_by_model


def test_a_refusal_is_not_a_blank_page(openai):
    _sign_in()
    client = make_provider(PLAN)
    done = {"id": "r", "object": "response", "status": "completed", "output": []}
    openai.events = [
        {"type": "response.refusal.delta", "delta": "I can't help with that.", "item_id": "m",
         "output_index": 0, "content_index": 0},
        {"type": "response.completed", "response": done},
    ]
    with pytest.raises(Trouble, match="declined"):
        client.transcribe_text(b"d")


# ---- in the browser ------------------------------------------------------------------ #
@pytest.fixture
def browser(openai):
    return TestClient(server.app, base_url="http://127.0.0.1:8765", follow_redirects=False)


def _go_there_and_back(browser):
    to = browser.get("/auth/begin")
    back = httpx.get(to.headers["location"]).headers["location"]
    return browser.get(back.removeprefix("http://127.0.0.1:8765"))


def test_the_browser_goes_to_openai_and_comes_back_signed_in(browser):
    save_settings(Settings(provider="gemini", content_type="text", openai_api_key="sk-1"))
    assert _go_there_and_back(browser).headers["location"] == "/#signed-in"
    now = browser.get("/api/settings").json()
    assert now["provider"] == "openai" and now["content_type"] == "handwriting"
    assert now["chatgpt_plan"] is True
    assert now["chatgpt"] == {"signed_in": True, "account": "mary@example.org", "problem": ""}
    assert browser.get("/api/key-status").json()["state"] == "valid"
    # The key is still there, for whoever wants to go back to it.
    assert load_settings().openai_api_key == "sk-1"


def test_no_token_is_ever_given_to_the_page(browser):
    _go_there_and_back(browser)
    shown = browser.get("/api/settings").text + browser.get("/api/models").text
    assert "access-" not in shown and "refresh-" not in shown


def test_the_page_can_say_why_it_did_not_work(browser):
    to = browser.get("/auth/begin").headers["location"]
    state = parse_qs(urlsplit(to).query)["state"][0]
    back = browser.get(f"/auth/callback?error=access_denied&state={state}")
    assert back.headers["location"] == "/#sign-in"
    now = browser.get("/api/settings").json()
    assert "didn't allow" in now["chatgpt"]["problem"] and now["chatgpt_plan"] is False


def test_it_can_only_be_done_on_the_computer_itself(browser):
    answer = browser.get("/auth/begin", headers={"Host": "192.168.1.5:8765"})
    assert answer.headers["location"] == "/#sign-in"
    assert "computer" in browser.get("/api/settings").json()["chatgpt"]["problem"]


def test_the_program_stays_open_while_someone_is_signing_in(browser, openai, monkeypatch):
    browser.post("/api/heartbeat?bye=true")  # the page has been left
    to = browser.get("/auth/begin").headers["location"]
    assert chatgpt_plan.signing_in()
    left_at = server._LAST_PING_AT
    browser.get(httpx.get(to).headers["location"].removeprefix("http://127.0.0.1:8765"))
    assert server._LAST_PING_AT > left_at  # it is back, though it hasn't pinged yet
    chatgpt_plan.begin(8765)
    later = time.time() + 3600
    monkeypatch.setattr(chatgpt_plan.time, "time", lambda: later)
    assert not chatgpt_plan.signing_in()  # they won't come back


def test_signing_out_does_not_turn_to_a_key_that_costs_money(browser):
    save_settings(Settings(provider="openai", openai_api_key="sk-1"))
    _go_there_and_back(browser)
    now = browser.delete("/api/settings/chatgpt").json()
    assert now["ended"] is True and now["chatgpt"]["signed_in"] is False
    assert now["chatgpt_plan"] is True and not is_ready(load_settings())


def test_pasting_a_key_means_that_it_is_used(browser):
    _go_there_and_back(browser)
    now = browser.post("/api/settings", json={"openai_api_key": "sk-proj-1"}).json()
    assert now["chatgpt_plan"] is False and now["chatgpt"]["signed_in"] is True
    assert browser.post("/api/settings", json={"chatgpt_plan": True}).json()["chatgpt_plan"]


def test_the_models_of_the_plan_are_offered_without_a_price(browser):
    _go_there_and_back(browser)
    models = browser.get("/api/models").json()["models"]
    listed = [m for m in models if m["provider"] == "openai"]
    assert [m["id"] for m in listed] == ["gpt-6.2-sol", "gpt-6.2-new"]
    assert listed[1]["input_per_mtok"] is None
    assert [m["on_plan"] for m in models] == [m["provider"] == "openai" for m in models]


def test_the_way_back_is_not_written_into_the_log():
    import logging

    line = server.PrettyAccessFormatter(use_colors=False).format(logging.LogRecord(
        "uvicorn.access", logging.INFO, "", 0, "",
        ("127.0.0.1:1", "GET", "/auth/callback?code=secret&state=secret", "1.1", 303), None,
    ))
    assert "/auth/callback" in line and "secret" not in line
