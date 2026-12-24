"""The services that can read a page, and what they have in common.

CursBreaker sends page images to a hosted model and gets text (and, for the
box-producing calls, line boxes) back. Three services can do that job, and an
institution will often have approved exactly one of them, so the provider is a
user setting rather than a build-time choice:

* ``gemini``    -- Google Gemini (the original)
* ``anthropic`` -- Anthropic Claude
* ``openai``    -- OpenAI ChatGPT

Each has a small client of its own (``gemini_client``, ``anthropic_client``,
``openai_client``) that knows how to send one request. All the rest is here: what
is asked, which model answers, what it used, how a reply is read, and what an error
means. So the pipeline, server and hOCR export never learn which service produced a
line.

Nothing here waits or tries again. A failed request is raised as a ``Trouble``,
which says in plain words what is wrong and whether it will pass by itself; the
pipeline and the person at the screen decide what to do about it.
"""

from __future__ import annotations

import errno
import json
import re
import socket
import ssl
from dataclasses import dataclass

from .config import Settings
from .models import LineBox, LineBoxes, TokenUsage
from .pricing import catalog_for, pricing_for
from .prompts import (
    PROMPT_DETECT,
    PROMPT_LINES_ENVELOPE,
    PROMPT_ONE_PASS,
    PROMPT_TRANSCRIBE,
)


@dataclass(frozen=True)
class ProviderInfo:
    """Everything the app and UI need to know about one service.

    ``key_field`` is the ``Settings`` attribute holding that provider's key;
    ``env_vars`` are the environment variables that override it, in precedence
    order."""

    id: str
    label: str                  # user-facing name, e.g. "Anthropic Claude"
    short_label: str            # for tight UI spots, e.g. "Claude"
    company: str                # who sends the bill
    key_field: str
    env_vars: tuple[str, ...]
    console_url: str            # where a person creates a key ...
    key_steps: tuple[str, ...]  # ... and how, step by step
    billing_url: str            # where they add credit
    pricing_url: str
    in_brief: str               # one line, for choosing between the services
    cost_note: str              # what it costs, and what is done with the pages


PROVIDERS: dict[str, ProviderInfo] = {
    "gemini": ProviderInfo(
        id="gemini",
        label="Google Gemini",
        short_label="Gemini",
        company="Google",
        key_field="api_key",
        env_vars=("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        console_url="https://aistudio.google.com/apikey",
        key_steps=(
            "Open Google AI Studio with the link below, and sign in with a Google "
            "account. Any Gmail address will do.",
            "Agree to the terms if you are asked to.",
            "Press “Create API key”. If Google has already made one for you, you can "
            "use that.",
            "Copy the key, a long row of letters and numbers, and paste it here.",
        ),
        billing_url="https://aistudio.google.com/apikey",
        pricing_url="https://aistudio.google.com/docs/pricing",
        in_brief="Free for up to about 500 pages a day. You need a Google account.",
        cost_note=(
            "Free for up to about 500 pages a day, without a credit card. For free "
            "use, Google may keep your pages and use them to improve its products. "
            "It doesn't if you turn on billing."
        ),
    ),
    "anthropic": ProviderInfo(
        id="anthropic",
        label="Anthropic Claude",
        short_label="Claude",
        company="Anthropic",
        key_field="anthropic_api_key",
        env_vars=("ANTHROPIC_API_KEY",),
        console_url="https://platform.claude.com/keys/api-keys",
        key_steps=(
            "Open the Claude Console with the link below, and sign in or make an "
            "account.",
            "Under Billing, buy some credit. $5 is the least you can buy, and enough "
            "for about 250 pages.",
            "Under API keys, press “Create key”. If you are asked how you want to "
            "connect, choose “Somewhere else”. Give the key any name.",
            "Copy the key, which starts with sk-ant-, and paste it here.",
        ),
        billing_url="https://platform.claude.com/",
        pricing_url="https://claude.com/pricing#api",
        in_brief="About 2 cents a page. You need an account with credit at Anthropic.",
        cost_note=(
            "About 2 cents a page, paid in advance to Anthropic. The Max and Team "
            "subscriptions come with some credit for this; Pro doesn't."
        ),
    ),
    "openai": ProviderInfo(
        id="openai",
        label="OpenAI ChatGPT",
        short_label="ChatGPT",
        company="OpenAI",
        key_field="openai_api_key",
        env_vars=("OPENAI_API_KEY",),
        console_url="https://platform.openai.com/api-keys",
        key_steps=(
            "Open OpenAI's page for developers with the link below, and sign in or "
            "make an account.",
            "Under Billing, buy some credit.",
            "Under API keys, press “Create new secret key”. Give the key any name.",
            "Copy the key, which starts with sk-, and paste it here.",
        ),
        billing_url="https://platform.openai.com/settings/organization/billing",
        pricing_url="https://developers.openai.com/api/docs/pricing",
        in_brief=(
            "Included in a ChatGPT plan such as Plus: just sign in. Or about 1½ cents a "
            "page with a key."
        ),
        cost_note=(
            "If you have a ChatGPT plan such as Plus, sign in with it. There is nothing "
            "more to pay, and every page counts toward the limits of your plan. With a "
            "key, it is about 1½ cents a page, paid in advance to OpenAI."
        ),
    ),
}

DEFAULT_PROVIDER = "gemini"


def provider_info(provider: str | None) -> ProviderInfo:
    """Metadata for a provider id, falling back to the default for anything
    unrecognized (a config from a newer build, or a hand-edited file)."""
    return PROVIDERS.get((provider or "").lower(), PROVIDERS[DEFAULT_PROVIDER])


def provider_of_key(key: str) -> str:
    """Which service a pasted key is for, or "" if it doesn't show."""
    key = key.strip()
    if key.startswith("sk-ant-"):
        return "anthropic"
    if key.startswith("sk-"):
        return "openai"
    if key.startswith("AIza"):
        return "gemini"
    return ""


# --------------------------------------------------------------------------- #
# What can go wrong
# --------------------------------------------------------------------------- #
class Trouble(Exception):
    """Why a page wasn't read, in words for the person at the screen.

    ``kind`` says what helps:

    * ``offline``, ``busy``: it will pass. Wait a little and try again.
    * ``slow_down``: too much in one minute. Wait ``wait`` seconds.
    * ``tomorrow``: the day's share is used up.
    * ``credit``, ``key``, ``model``, ``refused``: the person has to do something.
      ``link`` may lead to where.
    * ``page``: this page can't be read; the next one may be fine."""

    def __init__(self, kind: str, message: str, *, wait: float = 0.0, link: str = ""):
        super().__init__(message)
        self.kind = kind
        self.wait = wait
        self.link = link


# Words in an error that say the key itself is no good.
_KEY_REFUSED = (
    "api_key_invalid", "api key not valid", "api key expired", "reported as leaked",
    "invalid_api_key", "incorrect api key", "authentication_error", "unauthenticated",
)
_NO_CREDIT = (
    "credit balance is too low", "credit_balance_exhausted", "insufficient_quota",
    "billing_not_active", "billing_error", "credits are depleted",
)
_SPENDING_LIMIT = (
    "spend_limit", "usage_limit_exceeded", "usage limits", "spending cap", "spend cap",
)
_NO_SUCH_MODEL = (
    "model_not_found", "not_found", "no longer available", "is not found",
    "does not exist", "unknown model", "does not have access to model",
    "in order to access this model",
)


def _causes(exc: BaseException) -> list[BaseException]:
    """An exception and what led to it."""
    chain: list[BaseException] = []
    while exc is not None and exc not in chain:
        chain.append(exc)
        exc = exc.__cause__ or exc.__context__
    return chain


def _status(exc: Exception) -> int:
    """The HTTP status an SDK's exception carries, or 0 if no answer came."""
    for name in ("status_code", "code"):
        value = getattr(exc, name, None)
        if isinstance(value, int):
            return value
    return 0


def error_body(exc: Exception) -> dict:
    """What the service said about the error, as data."""
    for name in ("body", "details"):  # Claude and ChatGPT; Gemini
        body = getattr(exc, name, None)
        if isinstance(body, dict):
            inner = body.get("error")
            return inner if isinstance(inner, dict) else body
    return {}


def said_by_service(exc: Exception) -> str:
    """The service's own sentence about an error, on one short line."""
    body = error_body(exc)
    text = str(body.get("message") or body.get("detail") or getattr(exc, "message", "") or exc)
    text = " ".join(text.split("{", 1)[0].split())
    return text if len(text) <= 200 else text[:199].rstrip() + "…"


def _wait_asked_for(exc: Exception, words: str) -> float:
    """How many seconds the service asks us to wait, or 0 if it doesn't say."""
    headers = getattr(getattr(exc, "response", None), "headers", None) or {}
    for name, unit in (("retry-after-ms", 0.001), ("retry-after", 1.0)):
        try:
            return float(headers.get(name)) * unit
        except (TypeError, ValueError):
            pass  # not there, or a date
    asked = re.search(r'"retrydelay": "([\d.]+)s"|retry in ([\d.]+)s', words)
    return float(asked[1] or asked[2]) if asked else 0.0


def _no_answer(exc: Exception, info: ProviderInfo) -> Trouble | None:
    """The trouble behind an exception without an HTTP status, or ``None`` if it has
    nothing to do with the connection."""
    causes = _causes(exc)
    names = [f"{type(e).__module__}.{type(e).__name__}" for e in causes]
    if any(isinstance(e, ssl.SSLCertVerificationError) for e in causes):
        return Trouble(
            "refused",
            f"A safe connection to {info.label} can't be made. A filter or virus scanner "
            "on this network may be in the way. Please ask whoever looks after your "
            "computers.",
        )
    unreachable = (errno.ENETUNREACH, errno.EHOSTUNREACH, errno.ENETDOWN, errno.ECONNREFUSED)
    if any(
        isinstance(e, socket.gaierror)
        or isinstance(e, OSError) and e.errno in unreachable
        or name.endswith((".ConnectError", ".ConnectTimeout"))
        for e, name in zip(causes, names)
    ):
        return Trouble(
            "offline",
            f"{info.label} can't be reached. Is this computer connected to the internet?",
        )
    if any(
        isinstance(e, (ConnectionError, TimeoutError))
        or name.startswith(("httpx", "httpcore"))
        or name.endswith((".APIConnectionError", ".APITimeoutError"))
        for e, name in zip(causes, names)
    ):
        return Trouble("busy", f"{info.label} didn't answer in time.")
    return None


def trouble_from(exc: Exception, info: ProviderInfo, model: str = "") -> Trouble | None:
    """What an SDK's exception means for the person. ``None`` if it isn't about the
    service at all, but a mistake in this program.

    Never blames the key for anything else: someone whose good key was called
    invalid because the service was busy would go and make a new one."""
    if isinstance(exc, Trouble):
        return exc
    status = _status(exc)
    if not status:
        return _no_answer(exc, info)
    words = f"{exc} {json.dumps(error_body(exc), default=str)}".lower()
    said = said_by_service(exc)
    entry = pricing_for(model)
    name = entry.label if entry else model

    def has(marks: tuple[str, ...]) -> bool:
        return any(mark in words for mark in marks)

    if status == 401 or has(_KEY_REFUSED):
        return Trouble(
            "key",
            f"{info.label} doesn't accept this key. It may have been mistyped, or have "
            "expired. Paste a key that works. If you made this one just now, wait a "
            "minute and try again.",
            link=info.console_url,
        )
    if status == 402 or has(_NO_CREDIT):
        return Trouble(
            "credit",
            f"Your {info.company} account has no credit left. Add some there, then try "
            "again.",
            link=info.billing_url,
        )
    if has(_SPENDING_LIMIT):
        return Trouble(
            "credit",
            f"Your {info.company} account has reached its spending limit. Raise the limit "
            f"there, or wait until it starts again. (It says: {said})",
            link=info.billing_url,
        )
    if status == 429 and re.search(r"limit: 0\b", words):
        return Trouble(
            "model",
            f"Google's free use doesn't include {name}. Choose another model in Advanced "
            "settings, or turn on billing at Google.",
            link=info.billing_url,
        )
    if status == 429 and has(("perday", "per day")):
        return Trouble(
            "tomorrow",
            f"Your {info.company} key has read as many pages as it may in one day."
            + (" Google starts counting again at midnight Pacific time."
               if info.id == "gemini" else ""),
        )
    if status == 429:
        return Trouble(
            "slow_down",
            f"{info.label} asks for a short break, after so many pages in one minute.",
            wait=_wait_asked_for(exc, words),
        )
    if status == 404 or (status < 500 and has(_NO_SUCH_MODEL)):
        return Trouble(
            "model",
            f"{info.label} doesn't offer {name or 'this model'} to your key. Choose another "
            f"model in Advanced settings. (It says: {said})",
        )
    if status == 403 or "failed_precondition" in words:
        return Trouble(
            "refused", f"{info.label} doesn't let this key read pages. It says: {said}",
            link=info.console_url,
        )
    if status in (408, 409) or status >= 500:
        return Trouble("busy", f"{info.label} is too busy at the moment, or has a fault.")
    return Trouble("page", f"{info.label} couldn't read this page. It says: {said}")


# --------------------------------------------------------------------------- #
# Reading model replies
# --------------------------------------------------------------------------- #
def strip_code_fence(text: str) -> str:
    """Drop a ```-fenced wrapper. Every provider is told not to use fences and
    every provider occasionally does anyway."""
    text = (text or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return text


def line_boxes_schema() -> dict:
    """The JSON schema of a ``LineBoxes`` reply, in the strict form that Claude and
    OpenAI want: no properties besides the ones it names."""
    schema = LineBoxes.model_json_schema()
    for part in (schema, *schema["$defs"].values()):
        part["additionalProperties"] = False
    return schema


def _whole_items(text: str) -> list:
    """The complete objects in a JSON list that breaks off somewhere."""
    decoder = json.JSONDecoder()
    items = []
    at = text.find("[")
    while at >= 0:
        at = text.find("{", at)
        if at < 0:
            break
        try:
            item, at = decoder.raw_decode(text, at)
            items.append(item)
        except json.JSONDecodeError:
            at += 1
    return items


def lines_from_json_text(text: str) -> list[LineBox]:
    """Line boxes from a raw JSON reply: a bare array, or the ``{"lines": [...]}``
    envelope the object-only structured-output modes produce, fenced or not.

    Forgiving, because a page has been paid for: a malformed element is skipped,
    and a reply that was cut off at the output limit gives the lines it does
    hold. (The SDKs' own parsers raise on one, or return nothing.)"""
    text = strip_code_fence(text)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = _whole_items(text)
    if isinstance(data, dict):
        data = data.get("lines")
    if not isinstance(data, list):
        return []
    out = []
    for item in data:
        if isinstance(item, dict):
            try:
                out.append(LineBox(**item))
            except Exception:  # noqa: BLE001 -- skip a malformed element
                continue
    return out


# --------------------------------------------------------------------------- #
# What every client does
# --------------------------------------------------------------------------- #
# A dense page can legitimately take minutes.
REQUEST_TIMEOUT_S = 300.0


@dataclass
class Answer:
    """One reply, as each client reports it."""

    text: str
    input: int = 0     # tokens, as billed
    output: int = 0    # without the thinking
    thinking: int = 0
    # It ended before it was finished, nearly always at the output limit. What it
    # does hold is good; the rest is missing.
    stopped_early: bool = False
    declined: str = ""  # why the service wouldn't read the page, in its own words


class Transcriber:
    """A service that reads page images. A client only adds ``_send``."""

    id = ""
    # Added when lines are asked for. Claude and ChatGPT can only be held to answering
    # with an object, not with a bare list.
    envelope = PROMPT_LINES_ENVELOPE

    def __init__(self, settings: Settings):
        self.settings = settings
        self.info = provider_info(self.id)
        # What has been billed so far. Only answers count: a request that failed
        # isn't charged. Read live by the server.
        self.usage_by_model: dict[str, TokenUsage] = {}
        self.stopped_early = False  # whether the last answer did
        self._withdrawn: set[str] = set()
        self._plain: set[str] = set()  # models that don't know every setting

    def _send(
        self, model: str, prompt: str, image: bytes, mime: str, *, lines: bool, plain: bool
    ) -> Answer:
        """Ask once. With ``lines``, the answer is to be a list of ``LineBox``, in its
        envelope if there is one. ``plain``: leave out the settings that some models
        don't take."""
        raise NotImplementedError

    @property
    def usage(self) -> TokenUsage:
        return sum(self.usage_by_model.values(), TokenUsage())

    @property
    def model(self) -> str:
        """The model that reads now: the one the person has chosen, or else the best
        value there is."""
        return self._models()[0]

    def _models(self) -> list[str]:
        chosen = self.settings.chosen_models.get(self.id)
        if chosen:
            return [chosen]
        listed = [m.model for m in catalog_for(self.id)]
        return [m for m in listed if m not in self._withdrawn] or listed

    def _counts_as(self, model: str) -> str:
        """The name its use is noted under, which is what its price goes by."""
        return model

    # ``note`` is added to what is asked, for a page that needs it.
    def transcribe_text(self, image: bytes, mime: str = "image/jpeg", note: str = "") -> str:
        """The text of a page."""
        return self._ask(PROMPT_TRANSCRIBE + note, image, mime).strip()

    def detect_lines(
        self, image: bytes, mime: str = "image/jpeg", note: str = ""
    ) -> list[LineBox]:
        """Its lines, to know where each one is."""
        return self._ask_for_lines(PROMPT_DETECT + note, image, mime)

    def transcribe_with_boxes(
        self, image: bytes, mime: str = "image/jpeg", note: str = ""
    ) -> list[LineBox]:
        """Both at once."""
        return self._ask_for_lines(PROMPT_ONE_PASS + note, image, mime)

    def _ask_for_lines(self, prompt: str, image: bytes, mime: str) -> list[LineBox]:
        return lines_from_json_text(
            self._ask(prompt + self.envelope, image, mime, lines=True)
        )

    def _ask(self, prompt: str, image: bytes, mime: str, lines: bool = False) -> str:
        """Send one request, and raise ``Trouble`` if it fails. When a model has been
        withdrawn and the person hadn't asked for it by name, the next one takes
        over: which model reads is not something they should have to know about."""
        models = self._models()
        for model in models:
            try:
                answer = self._send_as_it_takes(model, prompt, image, mime, lines=lines)
            except Exception as exc:
                trouble = trouble_from(exc, self.info, model)
                if trouble is None:
                    raise
                if trouble.kind == "model" and model != models[-1]:
                    self._withdrawn.add(model)
                    continue
                raise trouble from exc
            self.usage_by_model.setdefault(self._counts_as(model), TokenUsage()).add(
                input=answer.input, output=answer.output, thinking=answer.thinking
            )
            self.stopped_early = answer.stopped_early
            if answer.declined and not answer.text.strip():
                raise Trouble(
                    "page",
                    f"{self.info.label} declined to read this page ({answer.declined}).",
                )
            return answer.text
        raise AssertionError("unreachable")

    def _send_as_it_takes(self, model: str, *what, lines: bool) -> Answer:
        """``_send``, once more without the finer settings if it turns out that the
        model, which can be any that a person has typed in, doesn't take them."""
        plain = model in self._plain
        try:
            return self._send(model, *what, lines=lines, plain=plain)
        except Exception as exc:
            trouble = trouble_from(exc, self.info, model)
            if plain or _status(exc) != 400 or trouble.kind != "page":
                raise
        answer = self._send(model, *what, lines=lines, plain=True)
        self._plain.add(model)
        return answer


def on_plan(settings: Settings) -> bool:
    """Whether ChatGPT is asked on the person's own plan (see ``chatgpt_plan``)."""
    return settings.provider == "openai" and settings.chatgpt_plan


def is_ready(settings: Settings) -> bool:
    """Whether the service that is set can be asked: with a key, or signed in."""
    if on_plan(settings):
        from . import chatgpt_plan

        return chatgpt_plan.signed_in()
    return bool(settings.resolved_api_key())


def make_provider(settings: Settings) -> Transcriber:
    """The client for the service that is set. Raises ``Trouble`` if it isn't ready."""
    info = provider_info(settings.provider)
    if on_plan(settings):
        from . import chatgpt_plan

        return chatgpt_plan.Client(settings)
    if not settings.resolved_api_key():
        raise Trouble(
            "key", f"There is no key for {info.label} yet. Paste one in step 2.",
            link=info.console_url,
        )
    return _client_module(info.id).Client(settings)


def _client_module(provider: str):
    if provider == "anthropic":
        from . import anthropic_client as module
    elif provider == "openai":
        from . import openai_client as module
    else:
        from . import gemini_client as module
    return module


# --------------------------------------------------------------------------- #
# Checking a key
# --------------------------------------------------------------------------- #
@dataclass
class KeyStatus:
    """Result of a cheap, generation-free check that an API key still works."""

    state: str          # valid | invalid | unknown | no_key
    message: str = ""
    provider: str = ""


def check_api_key(settings: Settings) -> KeyStatus:
    """Verify the active provider's key without spending anything, so a revoked or
    mistyped one surfaces when it is pasted and not in the middle of a batch. Every
    service lets one list its models for free, which is what ``probe_key`` does."""
    info = provider_info(settings.provider)
    key = settings.resolved_api_key()
    if not is_ready(settings):
        return KeyStatus("no_key", "There is no key yet.", info.id)
    try:
        if on_plan(settings):
            from . import chatgpt_plan

            chatgpt_plan.offered_models()
        else:
            _client_module(info.id).probe_key(key)
    except Exception as exc:  # noqa: BLE001 -- classify, never propagate
        trouble = trouble_from(exc, info)
        if trouble and trouble.kind in ("key", "refused"):
            return KeyStatus("invalid", str(trouble), info.id)
        return KeyStatus(
            "unknown",
            f"The key couldn't be checked, because {info.label} can't be reached right "
            "now. It may still be fine.",
            info.id,
        )
    return KeyStatus("valid", f"Connected to {info.label}.", info.id)
