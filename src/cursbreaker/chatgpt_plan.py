"""ChatGPT on the plan that a person already pays for, instead of with a key.

OpenAI offers this to open-source programs that run on the person's own computer
(https://developers.openai.com/siwc/token-sharing-open-source). They sign in to ChatGPT
in their browser, and allow CursBreaker to use their plan. Their password never comes
here. What does is a token that is good for an hour, and another one to renew it with.
Both are kept like a key: on this computer, for its owner's eyes only.

How it goes: ``begin`` gives the address where they sign in, ``finish`` takes what their
browser brings back from there, and ``Client`` reads pages with it. The same person may
also have a key. Which of the two is used is their choice (``Settings.chatgpt_plan``),
and never changes by itself, because one of them costs extra.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import secrets
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlencode

from pydantic import BaseModel

from . import openai_client
from .config import APP_NAME, Settings, config_path, write_whole
from .pricing import ON_PLAN
from .providers import (
    REQUEST_TIMEOUT_S,
    Answer,
    Transcriber,
    Trouble,
    error_body,
    provider_info,
    trouble_from,
)

log = logging.getLogger(__name__)

_ISSUER = "https://auth.openai.com"
_AUTHORIZE = _ISSUER + "/api/accounts/authorize"
_TOKEN = _ISSUER + "/api/accounts/oauth/token"
_REVOKE = _ISSUER + "/api/accounts/oauth/revoke"
_SIGNING_KEYS = _ISSUER + "/.well-known/jwks.json"
_API = "https://api.openai.com/v1"
USAGE_PAGE = "https://chatgpt.com/settings/usage"

CALLBACK = "/auth/callback"  # where the browser comes back to. It has to stay the same.
_USE_PLAN = "chatgpt.tokens.use.direct"
_SCOPES = f"openid profile email offline_access resource.invoke {_USE_PLAN}"
_INFO = provider_info("openai")


# --------------------------------------------------------------------------- #
# What is kept
# --------------------------------------------------------------------------- #
class _Login(BaseModel):
    host_id: str = ""        # this copy of the program, by a number of its own
    client_id: str = ""      # what OpenAI has registered it as, the first time
    email: str = ""          # whose account it is
    id_token: str = ""
    access_token: str = ""
    expires: float = 0.0     # when that one ends
    refresh_token: str = ""  # each one works once


_LOCK = threading.RLock()


def _file() -> Path:
    return config_path().with_name("chatgpt.json")


def _load() -> _Login:
    try:
        return _Login.model_validate_json(_file().read_text("utf-8"))
    except (OSError, ValueError):
        return _Login()


def _save(login: _Login) -> None:
    _file().parent.mkdir(parents=True, exist_ok=True)
    write_whole(_file(), login.model_dump_json(), private=True)


def _forget(login: _Login) -> None:
    """Forget who it was, but not what this program is registered as."""
    _save(_Login(host_id=login.host_id, client_id=login.client_id))


def signed_in() -> bool:
    return bool(_load().refresh_token)


def account() -> str:
    """The e-mail address of whoever has signed in."""
    return _load().email


# --------------------------------------------------------------------------- #
# Signing in and out
# --------------------------------------------------------------------------- #
@dataclass
class _Attempt:
    """A sign-in that has been begun. Only what belongs to it is accepted."""

    client_id: str
    redirect_uri: str
    state: str
    nonce: str
    verifier: str
    begun: float


_attempt: _Attempt | None = None


def signing_in() -> bool:
    """Whether the person is at OpenAI's page now, and may be back at any moment."""
    return _attempt is not None and time.time() - _attempt.begun < 1800


def _random() -> str:
    return secrets.token_urlsafe(48)


def _unpadded(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def begin(port: int) -> str:
    """The address where the person signs in. The browser then comes back to
    ``CALLBACK`` on this port. Raises ``Trouble`` if OpenAI can't be reached: here that
    can be explained, and the browser would only show an error."""
    global _attempt
    _answer_to(lambda http: http.get(_SIGNING_KEYS))
    with _LOCK:
        login = _load()
        if not login.host_id:
            login.host_id = f"urn:uuid:{uuid.uuid4()}"
            _save(login)
        _attempt = _Attempt(
            client_id=login.client_id, redirect_uri=f"http://127.0.0.1:{port}{CALLBACK}",
            state=_random(), nonce=_random(), verifier=_random(), begun=time.time(),
        )
    query = {
        "client_id": login.client_id or "dynamic_agent_client",
        "ext_agent_host_id": login.host_id,
        "response_type": "code",
        "redirect_uri": _attempt.redirect_uri,
        "scope": _SCOPES,
        "resource": _API,
        "state": _attempt.state,
        "nonce": _attempt.nonce,
        "code_challenge": _unpadded(hashlib.sha256(_attempt.verifier.encode()).digest()),
        "code_challenge_method": "S256",
    }
    if not login.client_id:
        query["agent_name_hint"] = APP_NAME
    if login.id_token:  # signing in again: the same account is the likely one
        query["id_token_hint"] = login.id_token
    return f"{_AUTHORIZE}?{urlencode(query)}"


def finish(answer: dict[str, str]) -> None:
    """The browser is back, with ``answer`` in its address. Raises ``Trouble`` if the
    person isn't signed in after all."""
    global _attempt
    with _LOCK:
        attempt, _attempt = _attempt, None
        if not attempt or not secrets.compare_digest(answer.get("state", ""), attempt.state):
            raise Trouble("key", "That took too long, or was begun twice. Please sign in again.")
        if answer.get("error") == "access_denied":
            raise Trouble("key", "ChatGPT says that you didn't allow CursBreaker to use your plan.")
        if not answer.get("code"):
            raise Trouble(
                "key", f"OpenAI couldn't sign you in ({answer.get('error') or 'it gave no reason'}). "
                "Please try again.",
            )
        client_id = attempt.client_id or answer.get("client_id", "")
        if answer.get("client_id", client_id) != client_id or not client_id:
            raise Trouble("refused", "OpenAI's answer doesn't fit what was asked. Please try again.")
        login = _load()
        login.client_id = client_id  # registered from now on, whatever comes next
        _save(login)
        try:
            tokens = _post(
                _TOKEN, grant_type="authorization_code", client_id=client_id,
                code=answer["code"], code_verifier=attempt.verifier,
                redirect_uri=attempt.redirect_uri, resource=_API,
            )
        except _Refused as exc:
            raise Trouble("key", f"OpenAI didn't accept the sign-in ({exc}). Please try again.") from exc
        if _USE_PLAN not in str(tokens.get("scope") or answer.get("scope")).split():
            raise Trouble(
                "refused", "ChatGPT has signed you in, but doesn't let CursBreaker use your plan. "
                "If your account belongs to an organization, an administrator may have to allow it.",
            )
        try:
            login.email = str(_checked(tokens["id_token"], client_id, attempt.nonce).get("email", ""))
        except Trouble:
            raise
        except Exception as exc:
            log.warning("The ID token isn't right", exc_info=True)
            raise Trouble(
                "refused", "OpenAI's answer couldn't be verified, so you aren't signed in. Is the "
                "clock of this computer right? Then please try again.",
            ) from exc
        _take(login, tokens)


def sign_out() -> bool:
    """Forget the login here, and have OpenAI end it. False if it couldn't be told."""
    with _LOCK:
        login = _load()
        _forget(login)
    if not login.refresh_token:
        return True
    try:
        _post(
            _REVOKE, token=login.refresh_token, token_type_hint="refresh_token",
            client_id=login.client_id,
        )
        return True
    except (Trouble, _Refused):
        return False


class _Refused(Exception):
    """OpenAI's sign-in has said no. The text is its code for why."""


# With one of these, only signing in again helps.
_ENDED = {
    "invalid_grant", "invalid_refresh_token", "token_expired", "refresh_token_expired",
    "refresh_token_invalidated", "refresh_token_reused",
}
_SIGN_IN_AGAIN = "You aren't signed in to ChatGPT any more. Sign in again in step 2."


def _http():
    import openai  # imported lazily so the app loads without the SDK

    # With whatever certificates it trusts. What is sent is for this address only.
    return openai.DefaultHttpxClient(timeout=30.0, follow_redirects=False)


def _answer_to(send) -> tuple[int, dict]:
    """The status and the content of OpenAI's answer to ``send(http)``."""
    try:
        with _http() as http:
            answer = send(http)
    except Exception as exc:
        raise trouble_from(exc, _INFO) or exc
    try:
        body = answer.json()
    except ValueError:  # empty, or not from OpenAI at all
        body = {}
    return answer.status_code, body if isinstance(body, dict) else {}


def _post(url: str, **fields: str) -> dict:
    status, body = _answer_to(lambda http: http.post(url, data=fields))
    if status >= 500 or status == 429:
        raise Trouble("busy", "Signing in to ChatGPT doesn't work at the moment.")
    if status >= 400:
        error = body.get("error")
        code = error.get("code") if isinstance(error, dict) else error
        raise _Refused(str(code or f"status {status}"))
    return body


def _take(login: _Login, tokens: dict) -> None:
    """Keep new tokens. They come together, and replace the old ones together."""
    login.access_token = tokens["access_token"]
    login.expires = time.time() + float(tokens.get("expires_in") or 3600)
    login.refresh_token = tokens.get("refresh_token") or login.refresh_token
    login.id_token = tokens.get("id_token") or login.id_token
    _save(login)


def _token(renew: bool = False) -> str:
    """The token to ask with, a new one if the last is about to end. One at a time:
    renewing makes the old ones useless."""
    with _LOCK:
        login = _load()
        if not login.refresh_token:
            raise Trouble("key", _SIGN_IN_AGAIN)
        if renew or time.time() > login.expires - 120:
            try:
                _take(login, _post(
                    _TOKEN, grant_type="refresh_token", client_id=login.client_id,
                    refresh_token=login.refresh_token, resource=_API,
                ))
            except _Refused as exc:
                if str(exc) not in _ENDED:
                    raise Trouble("refused", f"OpenAI doesn't renew your sign-in ({exc}).") from exc
                _forget(login)
                raise Trouble("key", _SIGN_IN_AGAIN) from exc
        return login.access_token


def _checked(token: str, client_id: str, nonce: str) -> dict:
    """What an ID token says, after making sure that OpenAI has signed it, for this
    program, just now. Raises something if any of it is wrong."""
    from cryptography.hazmat.primitives.asymmetric.padding import PKCS1v15
    from cryptography.hazmat.primitives.asymmetric.rsa import RSAPublicNumbers
    from cryptography.hazmat.primitives.hashes import SHA256

    def plain(part: str) -> bytes:
        return base64.urlsafe_b64decode(part + "=" * (-len(part) % 4))

    def number(part: str) -> int:
        return int.from_bytes(plain(part), "big")

    head, content, signature = token.split(".")
    header, claims = json.loads(plain(head)), json.loads(plain(content))
    _, known = _answer_to(lambda http: http.get(_SIGNING_KEYS))
    key = next(k for k in known["keys"] if k["kid"] == header["kid"])
    if header["alg"] != "RS256" or key["kty"] != "RSA":
        raise ValueError("signed in another way than agreed")
    RSAPublicNumbers(number(key["e"]), number(key["n"])).public_key().verify(
        plain(signature), f"{head}.{content}".encode(), PKCS1v15(), SHA256()
    )
    audience = claims["aud"] if isinstance(claims["aud"], list) else [claims["aud"]]
    if claims["iss"] != _ISSUER or client_id not in audience or claims["nonce"] != nonce:
        raise ValueError("not meant for this sign-in")
    if claims["exp"] < time.time() - 300:  # clocks differ a little
        raise ValueError("it has ended already")
    return claims


# --------------------------------------------------------------------------- #
# Reading pages
# --------------------------------------------------------------------------- #
def _trouble(status: int, error: dict) -> Trouble | None:
    """What an error that has to do with the plan means. ``None`` for the others."""
    code = str(error.get("code") or "")
    if code == "subscription_sharing_unsupported_capability" and error.get("param") == "model":
        return Trouble(
            "model", "Your ChatGPT plan doesn't include this model. Choose another in Advanced "
            "settings.",
        )
    if code == "subscription_sharing_usage_limit_exceeded":
        return Trouble(
            "tomorrow", "You have reached the limit of your ChatGPT plan for now.", link=USAGE_PAGE
        )
    if code == "subscription_sharing_user_not_eligible":
        return Trouble(
            "refused", "Your ChatGPT account can't be used for this. If it belongs to an "
            "organization, an administrator may have to allow it. You can use a key instead.",
        )
    if code in ("subscription_sharing_usage_unavailable", "subscription_sharing_user_unavailable"):
        return Trouble("busy", "ChatGPT can't look at your plan at the moment.")
    if status == 401 or code == "subscription_sharing_invalid_user":
        return Trouble("key", _SIGN_IN_AGAIN)
    if status == 403:
        said = str(error.get("message") or error.get("detail") or code)
        return Trouble(
            "refused", f"OpenAI doesn't let CursBreaker use your ChatGPT plan. It says: {said}"
        )
    return None


def offered_models() -> list[str]:
    """The models that the person's plan has, in OpenAI's order. Asking is free, and
    shows whether the sign-in still works."""
    for renew in (False, True):  # a token can be taken back before its time is over
        token = _token(renew)
        status, body = _answer_to(lambda http: http.get(
            f"{_API}/models", headers={"Authorization": f"Bearer {token}"}
        ))
        if status != 401:
            break
    if status >= 400:
        error = body.get("error")
        raise _trouble(status, error if isinstance(error, dict) else body) or Trouble(
            "busy", "ChatGPT is too busy at the moment, or has a fault."
        )
    return [
        m["slug"] for m in body.get("models") or ()
        if m.get("visibility") == "list" and m.get("slug")
    ]


class Client(openai_client.Client):
    """ChatGPT, on the plan of the person who has signed in."""

    def __init__(self, settings: Settings):
        Transcriber.__init__(self, settings)
        self._offered = offered_models()  # says right away if they have to sign in

    def _models(self) -> list[str]:
        """Of the models we know, those that the plan has. If there are none, its own."""
        listed = super()._models()
        if self.settings.chosen_models.get(self.id):
            return listed
        return [m for m in listed if m in self._offered] or self._offered or listed

    def _counts_as(self, model: str) -> str:
        return ON_PLAN + model

    def _send(self, model, prompt, image, mime, *, lines, plain) -> Answer:
        import openai

        # What it must not be given here, such as a limit for the length of its answer,
        # isn't in this. A form for the answer isn't mentioned in OpenAI's description.
        # If it won't have one, the words of the question have to do.
        request = self._request(model, prompt, image, mime, lines=lines and not plain, plain=plain)
        for renew in (False, True):
            client = openai_client.connect(_token(renew), REQUEST_TIMEOUT_S)
            try:
                with client.responses.create(**request, store=False, stream=True) as events:
                    return _answer_in(events)
            except openai.APIConnectionError:
                raise
            except openai.APIStatusError as exc:
                if exc.status_code == 401 and not renew:
                    continue
                trouble = _trouble(exc.status_code, error_body(exc))
                if trouble:
                    raise trouble from exc
                raise
            except openai.APIError as exc:  # it broke off with an error
                raise _failed(str(exc.code or ""), exc.message) from exc
        raise AssertionError("unreachable")


def _answer_in(events) -> Answer:
    """Put the pieces of an answer together. It only counts once it is complete."""
    text = refusal = ""
    for event in events:
        if event.type == "response.output_text.delta":
            text += event.delta
        elif event.type == "response.refusal.delta":
            refusal += event.delta
        elif event.type in ("response.completed", "response.incomplete"):
            answer = openai_client.answer_from(event.response, text)
            answer.declined = answer.declined or refusal
            return answer
        elif event.type == "response.failed":
            error = event.response.error
            raise _failed(getattr(error, "code", "") or "", getattr(error, "message", "") or "")
        elif event.type == "error":
            raise _failed(event.code or "", event.message)
    raise Trouble("busy", "ChatGPT's answer broke off.")


def _failed(code: str, message: str) -> Trouble:
    """The trouble behind an error that came after the answer had begun."""
    trouble = _trouble(0, {"code": code})
    if trouble:
        return trouble
    if code == "rate_limit_exceeded":
        return Trouble("slow_down", "ChatGPT asks for a short break.")
    if code in ("server_error", "server_is_overloaded", "slow_down"):
        return Trouble("busy", "ChatGPT is too busy at the moment, or has a fault.")
    return Trouble("page", f"ChatGPT couldn't read this page. It says: {message or code}")
