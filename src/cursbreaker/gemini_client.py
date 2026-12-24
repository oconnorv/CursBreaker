"""Google Gemini, through the official ``google-genai`` SDK.

What it is asked and what happens with the answer is in ``providers``; this only
knows how to send a request. It follows the recipe from Mark Humphries' "Gemini 3
Solves Handwriting Recognition": a close look at the image, and as little reasoning
as the model allows, because more of it was found to make handwriting worse.

``MockProvider`` returns deterministic sample output and exists only for the test
suite, so the pipeline and hOCR export can be exercised without a real API key or
network -- it is not exposed to users.
"""

from __future__ import annotations

from .config import Settings
from .models import LineBox, TokenUsage
from .pricing import pricing_for
from .providers import REQUEST_TIMEOUT_S, Answer, Transcriber


def _connect(key: str, timeout: float):
    from google import genai  # imported lazily so the rest of the app loads without the SDK
    from google.genai import types

    # One attempt per call: the pipeline decides when to try again.
    return genai.Client(api_key=key, http_options=types.HttpOptions(
        timeout=int(timeout * 1000), retry_options=types.HttpRetryOptions(attempts=1),
    ))


def probe_key(key: str) -> None:
    """One ListModels request to verify a key. Free: it spends no generation tokens
    or quota. Returns on success; raises on failure."""
    client = _connect(key, 30.0)
    for _ in client.models.list():
        return  # a single item proves the key authenticated


class Client(Transcriber):
    id = "gemini"
    envelope = ""  # it takes the schema of a bare list

    def __init__(self, settings: Settings):
        super().__init__(settings)
        self.client = _connect(settings.resolved_api_key(self.id), REQUEST_TIMEOUT_S)

    def _send(self, model, prompt, image, mime, *, lines, plain) -> Answer:
        from google.genai import types

        config: dict = {
            "temperature": self.settings.temperature,  # the newest models ignore it
            "max_output_tokens": self.settings.max_output_tokens,
        }
        if lines:
            config["response_mime_type"] = "application/json"
            config["response_schema"] = list[LineBox]
        if not plain:
            config["thinking_config"] = types.ThinkingConfig(
                thinking_level=self._thinking_level(model)
            )
            detail = self.settings.media_resolution
            config["media_resolution"] = {
                "low": types.MediaResolution.MEDIA_RESOLUTION_LOW,
                "medium": types.MediaResolution.MEDIA_RESOLUTION_MEDIUM,
            }.get(detail, types.MediaResolution.MEDIA_RESOLUTION_HIGH)
        resp = self.client.models.generate_content(
            model=model,
            contents=[prompt, types.Part.from_bytes(data=image, mime_type=mime)],
            config=types.GenerateContentConfig(**config),
        )
        used = TokenUsage()
        used.add_response(getattr(resp, "usage_metadata", None))
        why = _why_it_ended(resp)
        return Answer(
            text=getattr(resp, "text", "") or "",
            input=used.input, output=used.output, thinking=used.thinking,
            stopped_early=bool(why),
            declined="" if why == "MAX_TOKENS" else why,
        )

    def _thinking_level(self, model: str) -> str:
        entry = pricing_for(model)
        least = entry.least_thinking if entry else "low"
        return self.settings.thinking_level or least


def _why_it_ended(resp) -> str:
    """Google's word for why an answer ended, or "" if it was simply finished."""
    blocked = getattr(getattr(resp, "prompt_feedback", None), "block_reason", None)
    first = (getattr(resp, "candidates", None) or [None])[0]
    reason = blocked or getattr(first, "finish_reason", None)
    word = str(getattr(reason, "value", reason) or "")
    return "" if word in ("STOP", "FINISH_REASON_UNSPECIFIED") else word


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

    model = "mock-model"

    def __init__(self):
        # Makes no real API call, so nothing is billed.
        self.usage_by_model: dict[str, TokenUsage] = {}
        self.stopped_early = False

    def transcribe_text(self, image: bytes, mime: str = "image/jpeg", note: str = "") -> str:
        return "\n".join(self._LINES)

    def detect_lines(
        self, image: bytes, mime: str = "image/jpeg", note: str = ""
    ) -> list[LineBox]:
        return self._boxes()

    def transcribe_with_boxes(
        self, image: bytes, mime: str = "image/jpeg", note: str = ""
    ) -> list[LineBox]:
        return self._boxes()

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
