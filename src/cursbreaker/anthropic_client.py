"""Anthropic Claude, through the official ``anthropic`` SDK.

What it is asked and what happens with the answer is in ``providers``; this only
knows how to send a request. Reasoning is governed by ``output_config.effort``. It
stays low unless the person asks for more: extra reasoning was found to make
handwriting worse, and it is billed.
"""

from __future__ import annotations

import base64

from .config import Settings
from .providers import REQUEST_TIMEOUT_S, Answer, Transcriber, line_boxes_schema


def _connect(key: str, timeout: float):
    import anthropic  # imported lazily so the app loads without the SDK

    # No attempts by the SDK itself: the pipeline decides when to try again.
    return anthropic.Anthropic(api_key=key, timeout=timeout, max_retries=0)


def probe_key(key: str) -> None:
    """One models-list request to verify a key. Metadata only -- it spends no
    generation tokens. Returns on success, raises on failure."""
    for _ in _connect(key, 30.0).models.list():
        return  # a single item proves the key authenticated


class Client(Transcriber):
    id = "anthropic"

    def __init__(self, settings: Settings):
        super().__init__(settings)
        self.client = _connect(settings.resolved_api_key(self.id), REQUEST_TIMEOUT_S)

    def _send(self, model, prompt, image, mime, *, lines, plain) -> Answer:
        output_config: dict = {}
        if not plain:
            output_config["effort"] = self.settings.thinking_level or "low"
        if lines:
            output_config["format"] = {"type": "json_schema", "schema": line_boxes_schema()}
        resp = self.client.messages.create(
            model=model,
            max_tokens=self.settings.max_output_tokens,
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {
                    "type": "base64", "media_type": mime,
                    "data": base64.standard_b64encode(image).decode("ascii"),
                }},
                {"type": "text", "text": prompt},
            ]}],
            **({"output_config": output_config} if output_config else {}),
        )
        why = getattr(resp, "stop_reason", None) or "end_turn"
        usage = getattr(resp, "usage", None)
        # Thinking is part of ``output_tokens``. It is shown separately, so it is
        # taken out here: together they must come to what is billed.
        output = getattr(usage, "output_tokens", 0) or 0
        details = getattr(usage, "output_tokens_details", None)
        thinking = min(getattr(details, "thinking_tokens", 0) or 0, output)
        return Answer(
            text="\n".join(
                b.text for b in resp.content or () if getattr(b, "type", "") == "text"
            ),
            input=getattr(usage, "input_tokens", 0) or 0,
            output=output - thinking,
            thinking=thinking,
            stopped_early=why != "end_turn",
            declined="" if why in ("end_turn", "max_tokens") else why,
        )
