"""Google Gemini transcription provider.

``GeminiProvider`` wraps the official ``google-genai`` SDK and defines the
``TranscriptionProvider`` contract that every provider implements (Claude and
OpenAI live in ``anthropic_client`` / ``openai_client``; ``providers`` picks
between them). ``MockProvider`` returns deterministic sample output and exists
only for the test suite, so the pipeline and hOCR export can be exercised
without a real API key or network -- it is not exposed to users.

The defaults follow the recipe from Mark Humphries' "Gemini 3 Solves
Handwriting Recognition": temperature 0, high media resolution, and a
deliberately *low* thinking budget (extra reasoning was found to hurt
handwriting accuracy).

The prompts are shared across providers (see ``prompts``), and so is error
classification (see ``providers``): the private ``_is_*`` names here are thin
aliases kept because they are this module's long-standing vocabulary.
"""

from __future__ import annotations

import sys
import time
from typing import Protocol

from .config import Settings
from .models import LineBox, TokenUsage
from .prompts import PROMPT_DETECT, PROMPT_ONE_PASS, PROMPT_TRANSCRIBE
from .providers import (
    KeyStatus,
    is_auth_error as _is_auth_error,
    is_model_unavailable as _is_model_unavailable,
    is_transient as _is_transient,
    lines_from_json_text,
    short_error as _short_error,
)

def _catalogued_models() -> list[str]:
    """The Gemini models this app offers, newest/most capable first.

    Both the suggestion list and the retirement fallbacks read from the priced
    catalog rather than keeping their own copy. That is deliberate: a
    hardcoded list goes stale silently, and a fallback onto a model that isn't
    in the catalog would run the job at a price the app can't report -- or, if
    the id had since been deprecated, wouldn't run it at all."""
    from .pricing import catalog_for

    return [m.model for m in catalog_for("gemini")]


# Shown as hints only when the live model list is unavailable; the UI prefers
# the live list from the user's key. Kept to currently-callable models:
# retired names (e.g. the Gemini 2.5 line) still show up in the API's
# ListModels output but must not be used, so suggesting them would mislead.
SUGGESTED_MODELS = _catalogued_models()

# Models to fall back to when the configured one has been retired (preview
# models get removed without notice). Ordered best-first, and drawn from the
# catalog so a fallback is always a model the app both supports and can price.
FALLBACK_MODELS = _catalogued_models()



class TranscriptionProvider(Protocol):
    # ``note`` is added to what the service is asked, for a page that needs it.
    def transcribe_text(
        self, image_png: bytes, mime: str = "image/png", note: str = ""
    ) -> str: ...

    def detect_lines(
        self, image_png: bytes, mime: str = "image/png", note: str = ""
    ) -> list[LineBox]: ...

    def transcribe_with_boxes(
        self, image_png: bytes, mime: str = "image/png", note: str = ""
    ) -> list[LineBox]: ...

    def list_models(self) -> list[str]: ...

    # Running total of tokens this provider has spent (input/output/thinking/
    # calls). The pipeline snapshots deltas per file; the server reads it live.
    usage: TokenUsage

    # Whether the last answer ended before it was finished, nearly always because
    # it reached the output limit. What it does hold is good; the rest is missing.
    stopped_early: bool

    def count_input_tokens(
        self, image_png: bytes, mime: str = "image/png"
    ) -> int: ...


# A dense map scan can legitimately take minutes, and a one-off 503/deadline
# usually clears on a retry. Gemini keeps its own retry loop (rather than the
# shared ``call_with_retries``) because retries here are interleaved with the
# model-fallback walk in ``_generate``.
_MAX_RETRIES = 3
_RETRY_BASE_DELAY = 2.0          # seconds; doubles each attempt (2, 4, 8)
_REQUEST_TIMEOUT_MS = 300_000    # 5-minute client timeout for slow, large images


def _transient_message(exc: Exception) -> str:
    """Actionable guidance when retries are exhausted on a transient error."""
    return (
        f"Gemini was unavailable or timed out ({_short_error(exc)}). This often "
        "happens with very large or dense images -- a high-resolution map or "
        "scan is a common cause. Try again; if it keeps happening, lower 'Max "
        "image dimension' in Advanced (e.g. 3000-4000) and/or set 'Media "
        "resolution' to medium so each request is lighter. For a printed map you "
        "can also use 'Printed only' mode, which runs locally with no API call."
    )


def probe_key(key: str) -> None:
    """The provider-registry entry point for key verification (see
    ``providers.check_api_key``). Delegates so that stubbing ``_probe_models``
    -- this module's long-standing seam -- still takes effect."""
    _probe_models(key)


def _probe_models(key: str) -> None:
    """One ListModels request to verify a key. Free -- it returns metadata only,
    spending no generation tokens or quota. Returns on success; raises on
    failure. Isolated so tests can stub it without the SDK or a network."""
    from google import genai

    client = genai.Client(api_key=key)
    for _ in client.models.list():
        return  # a single item proves the key authenticated
    return       # an empty list still means auth succeeded


def check_api_key(settings: Settings) -> "KeyStatus":
    """Verify a stored key is still active *without* spending generation quota.

    Uses the free ListModels endpoint so a revoked/expired/mistyped key is
    caught here -- in Settings -- instead of mid-transcription. A genuine auth
    failure is reported as ``invalid``; anything ambiguous (offline, timeout,
    5xx, rate-limit) is ``unknown`` so a good key is never called dead."""
    key = settings.resolved_api_key("gemini")
    if not key:
        return KeyStatus("no_key", "No API key is stored.")
    try:
        _probe_models(key)
        return KeyStatus("valid", "Key verified -- it's active.")
    except Exception as exc:  # noqa: BLE001 -- classify, never propagate
        if _is_auth_error(exc):
            return KeyStatus(
                "invalid",
                "This key was rejected -- it may have been revoked, expired, or "
                "mistyped. Paste a current key.",
            )
        return KeyStatus(
            "unknown",
            "Couldn't verify the key right now (a network or service issue); "
            "it may still be fine.",
        )


class GeminiProvider:
    def __init__(self, settings: Settings):
        from google import genai  # imported lazily so the rest of the app loads without the SDK

        api_key = settings.resolved_api_key("gemini")
        if not api_key:
            raise RuntimeError(
                "No Gemini API key set. Add one in Settings or set the "
                "GEMINI_API_KEY environment variable."
            )
        self.settings = settings
        self._genai = genai
        # A generous client timeout so one slow (large/dense) image isn't cut off
        # early; tolerate SDK variations in the option's shape.
        try:
            from google.genai import types

            self.client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(timeout=_REQUEST_TIMEOUT_MS),
            )
        except Exception:
            self.client = genai.Client(api_key=api_key)
        # Models that returned "not found" this session; skip re-trying them and
        # go straight to a fallback so we don't repeat the failed call per page.
        self._dead_models: set[str] = set()
        # Models that actually produced billed output, in first-use order. A
        # fallback changes what the run costs (Pro and Flash are ~3x apart), so
        # the cost report prices what ran, not what was configured.
        self.models_used: list[str] = []
        # Running token total across every billed call (input/output/thinking/
        # calls). Read live by the server for the in-progress token counter.
        self.usage = TokenUsage()
        self.stopped_early = False

    # -- public API ---------------------------------------------------------

    def transcribe_text(
        self, image_png: bytes, mime: str = "image/png", note: str = ""
    ) -> str:
        resp = self._generate(
            self.settings.transcription_model,
            PROMPT_TRANSCRIBE + note,
            image_png,
            mime,
        )
        return (getattr(resp, "text", "") or "").strip()

    def detect_lines(
        self, image_png: bytes, mime: str = "image/png", note: str = ""
    ) -> list[LineBox]:
        resp = self._generate(
            self.settings.detection_model,
            PROMPT_DETECT + note,
            image_png,
            mime,
            schema=list[LineBox],
        )
        return _parse_lineboxes(resp)

    def transcribe_with_boxes(
        self, image_png: bytes, mime: str = "image/png", note: str = ""
    ) -> list[LineBox]:
        resp = self._generate(
            self.settings.transcription_model,
            PROMPT_ONE_PASS + note,
            image_png,
            mime,
            schema=list[LineBox],
        )
        return _parse_lineboxes(resp)

    def list_models(self) -> list[str]:
        names: list[str] = []
        try:
            for m in self.client.models.list():
                name = (getattr(m, "name", "") or "").replace("models/", "")
                if "gemini" in name:
                    names.append(name)
        except Exception:
            return SUGGESTED_MODELS
        return sorted(set(names)) or SUGGESTED_MODELS

    def count_input_tokens(
        self, image_png: bytes, mime: str = "image/png"
    ) -> int:
        """How many *input* tokens this page (image + transcription prompt) will
        cost, via the SDK's ``count_tokens``. This is metadata-only -- it spends
        no generation quota -- so it powers a free pre-flight estimate. Output
        tokens can't be known until the text is generated, so only the (usually
        dominant) image-input side is measured here. Returns 0 on any failure so
        an estimate never blocks the workflow."""
        from google.genai import types

        part = types.Part.from_bytes(data=image_png, mime_type=mime)
        model = self._model_candidates(self.settings.transcription_model)[0]
        try:
            resp = self.client.models.count_tokens(
                model=model, contents=[PROMPT_TRANSCRIBE, part]
            )
        except Exception:
            return 0
        return int(getattr(resp, "total_tokens", 0) or 0)

    # -- internals ----------------------------------------------------------

    def _generate(self, model, prompt, image_png, mime, schema=None):
        """Call ``model``; if it has been retired (404 / not-found), fall back to
        a stable model so a stale config can't kill the job. Any other failure
        (auth, bad request, network) is surfaced unchanged -- we only switch
        models when the model itself is the problem."""
        last_exc: Exception | None = None
        candidates = self._model_candidates(model)
        for m in candidates:
            try:
                return self._invoke(m, prompt, image_png, mime, schema)
            except Exception as exc:
                if _is_model_unavailable(exc):
                    self._dead_models.add(m)
                    last_exc = exc
                    if m != candidates[-1]:
                        print(
                            f"WARNING: Gemini model '{m}' is unavailable (it may "
                            "have been retired); falling back to another model.",
                            file=sys.stderr,
                        )
                    continue
                if _is_transient(exc):
                    # _invoke already retried with backoff; give actionable
                    # guidance rather than surfacing a raw 503/deadline.
                    raise RuntimeError(_transient_message(exc)) from exc
                raise  # auth / bad request / etc. -- surface unchanged
        raise RuntimeError(
            "The configured Gemini model is unavailable and no fallback worked "
            f"(tried: {', '.join(candidates)}). It may have been retired -- pick "
            f"a current model in Settings. Last error: {last_exc}"
        )

    def _model_candidates(self, model: str) -> list[str]:
        """Requested model first, then stable fallbacks, minus any already known
        unavailable this session."""
        ordered = [model] + [m for m in FALLBACK_MODELS if m != model]
        live = [m for m in ordered if m not in self._dead_models]
        return live or ordered

    def _invoke(self, model, prompt, image_png, mime, schema):
        """One model attempt, with the optional-knob minimal-config retry. A
        not-found error is re-raised at once so ``_generate`` can fall back
        without wasting the minimal retry on a model that's gone."""
        from google.genai import types

        part = types.Part.from_bytes(data=image_png, mime_type=mime)
        contents = [prompt, part]
        try:
            cfg = self._config(types, schema=schema, minimal=False)
            return self._call(model, contents, cfg)
        except Exception as exc:
            if _is_model_unavailable(exc) or _is_transient(exc):
                raise  # model fallback / already-retried transient: no minimal retry
            # Optional knobs (thinking/media resolution) aren't supported by
            # every model; retry once with a minimal config before giving up.
            cfg = self._config(types, schema=schema, minimal=True)
            return self._call(model, contents, cfg)

    def _call(self, model, contents, cfg):
        """``generate_content`` with exponential backoff on transient failures
        (503/UNAVAILABLE, deadline-exceeded, 429, 5xx, network blips). A retried
        success keeps a one-off timeout from killing the whole job."""
        delay = _RETRY_BASE_DELAY
        for attempt in range(_MAX_RETRIES + 1):
            try:
                resp = self.client.models.generate_content(
                    model=model, contents=contents, config=cfg
                )
                # Tally what this (successful) call actually billed. Failed
                # attempts before a retry are not counted -- they produced no
                # output -- so this reflects tokens we were charged for.
                self.usage.add_response(getattr(resp, "usage_metadata", None))
                if model not in self.models_used:
                    self.models_used.append(model)
                self.stopped_early = _stopped_early(resp)
                return resp
            except Exception as exc:
                if attempt >= _MAX_RETRIES or not _is_transient(exc):
                    raise
                print(
                    f"WARNING: Gemini call failed ({_short_error(exc)}); retrying "
                    f"in {delay:.0f}s ({attempt + 1}/{_MAX_RETRIES})…",
                    file=sys.stderr,
                )
                time.sleep(delay)
                delay *= 2

    def _config(self, types, *, schema, minimal: bool):
        kwargs: dict = {
            "temperature": self.settings.temperature,
            "max_output_tokens": self.settings.max_output_tokens,
        }
        if schema is not None:
            kwargs["response_mime_type"] = "application/json"
            kwargs["response_schema"] = schema
        if not minimal:
            tc = self._thinking_config(types)
            if tc is not None:
                kwargs["thinking_config"] = tc
            mr = self._media_resolution(types)
            if mr is not None:
                kwargs["media_resolution"] = mr
        return types.GenerateContentConfig(**kwargs)

    def _thinking_config(self, types):
        # Prefer Gemini 3's thinking_level; fall back to a token budget.
        level = self.settings.thinking_level
        if level:
            try:
                return types.ThinkingConfig(thinking_level=level)
            except Exception:
                pass
        try:
            return types.ThinkingConfig(thinking_budget=self.settings.thinking_budget)
        except Exception:
            return None

    def _media_resolution(self, types):
        mapping = {
            "high": "MEDIA_RESOLUTION_HIGH",
            "medium": "MEDIA_RESOLUTION_MEDIUM",
            "low": "MEDIA_RESOLUTION_LOW",
        }
        attr = mapping.get(self.settings.media_resolution)
        if not attr:
            return None
        return getattr(types.MediaResolution, attr, None)


def _stopped_early(resp) -> bool:
    first = (getattr(resp, "candidates", None) or [None])[0]
    reason = getattr(first, "finish_reason", None)
    return getattr(reason, "value", reason) not in (None, "STOP", "FINISH_REASON_UNSPECIFIED")


def _parse_lineboxes(resp) -> list[LineBox]:
    parsed = getattr(resp, "parsed", None)
    if parsed:
        out: list[LineBox] = []
        for item in parsed:
            if isinstance(item, LineBox):
                out.append(item)
            elif isinstance(item, dict):
                out.append(LineBox(**item))
        if out:
            return out
    # The SDK leaves ``parsed`` empty when the reply isn't the JSON it expects, as
    # when it was cut off.
    return lines_from_json_text(getattr(resp, "text", "") or "")


class MockProvider:
    """Deterministic sample output for the test suite only -- it lets the
    pipeline, hOCR and server be exercised without a real key or network. Not
    wired to any user-facing setting (there is no demo mode)."""

    _LINES = [
        "This is a CursBreaker mock transcription.",
        "It runs without a Gemini API key.",
        "Each detected line carries a bounding box.",
        "Add your own key in Settings for real results.",
    ]

    def __init__(self):
        # Makes no real API call, so nothing is billed; the counter stays at zero.
        self.usage = TokenUsage()
        self.stopped_early = False

    def transcribe_text(
        self, image_png: bytes, mime: str = "image/png", note: str = ""
    ) -> str:
        return "\n".join(self._LINES)

    def detect_lines(
        self, image_png: bytes, mime: str = "image/png", note: str = ""
    ) -> list[LineBox]:
        return self._boxes()

    def transcribe_with_boxes(
        self, image_png: bytes, mime: str = "image/png", note: str = ""
    ) -> list[LineBox]:
        return self._boxes()

    def list_models(self) -> list[str]:
        return ["mock-model", *SUGGESTED_MODELS]

    def count_input_tokens(
        self, image_png: bytes, mime: str = "image/png"
    ) -> int:
        return 0

    def _boxes(self) -> list[LineBox]:
        out: list[LineBox] = []
        top = 120
        step = 180
        height = 110
        for i, text in enumerate(self._LINES):
            ymin = top + i * step
            out.append(
                LineBox(text=text, box_2d=[ymin, 80, ymin + height, 920])
            )
        return out
