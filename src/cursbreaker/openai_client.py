"""OpenAI ChatGPT, through the official ``openai`` SDK and its Responses API.

What it is asked and what happens with the answer is in ``providers``; this only
knows how to send a request.
"""

from __future__ import annotations

import base64

from .config import Settings
from .providers import REQUEST_TIMEOUT_S, Answer, Transcriber, line_boxes_schema


def connect(key: str, timeout: float):
    import openai  # imported lazily so the app loads without the SDK

    # No attempts by the SDK itself: the pipeline decides when to try again.
    return openai.OpenAI(api_key=key, timeout=timeout, max_retries=0)


def probe_key(key: str) -> None:
    """One models-list request to verify a key. Metadata only -- it spends no
    generation tokens. Returns on success, raises on failure."""
    for _ in connect(key, 30.0).models.list():
        return  # a single item proves the key authenticated


class Client(Transcriber):
    id = "openai"

    def __init__(self, settings: Settings):
        super().__init__(settings)
        self.client = connect(settings.resolved_api_key(self.id), REQUEST_TIMEOUT_S)

    def _request(self, model, prompt, image, mime, *, lines, plain) -> dict:
        """What is asked, whichever way it is paid for."""
        data = base64.standard_b64encode(image).decode("ascii")
        request: dict = {
            "model": model,
            "input": [{"role": "user", "content": [
                {
                    "type": "input_image", "image_url": f"data:{mime};base64,{data}",
                    "detail": "high" if plain
                    else _DETAIL.get(self.settings.media_resolution, "high"),
                },
                {"type": "input_text", "text": prompt},
            ]}],
        }
        if not plain:
            request["reasoning"] = {"effort": self.settings.thinking_level or "low"}
        if lines:
            request["text"] = {"format": {
                "type": "json_schema", "name": "LineBoxes", "strict": True,
                "schema": line_boxes_schema(),
            }}
        return request

    def _send(self, model, prompt, image, mime, *, lines, plain) -> Answer:
        resp = self.client.responses.create(
            **self._request(model, prompt, image, mime, lines=lines, plain=plain),
            max_output_tokens=self.settings.max_output_tokens,
        )
        return answer_from(resp, getattr(resp, "output_text", "") or "")


# How closely it looks at an image. (Its "low" is too coarse for handwriting.)
_DETAIL = {"highest": "original"}


def answer_from(resp, text: str) -> Answer:
    """What a finished response holds."""
    unfinished = getattr(resp, "status", None) == "incomplete"
    why = getattr(getattr(resp, "incomplete_details", None), "reason", "") if unfinished else ""
    refusals = [
        part.refusal
        for item in getattr(resp, "output", None) or ()
        for part in getattr(item, "content", None) or ()
        if getattr(part, "type", "") == "refusal"
    ]
    usage = getattr(resp, "usage", None)
    # Thinking is part of ``output_tokens``. It is shown separately, so it is taken
    # out here: together they must come to what is billed.
    output = getattr(usage, "output_tokens", 0) or 0
    details = getattr(usage, "output_tokens_details", None)
    thinking = min(getattr(details, "reasoning_tokens", 0) or 0, output)
    return Answer(
        text=text,
        input=getattr(usage, "input_tokens", 0) or 0,
        output=output - thinking,
        thinking=thinking,
        stopped_early=unfinished,
        declined=" ".join(refusals) or ("" if why == "max_output_tokens" else why or ""),
    )
