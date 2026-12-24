"""The models this app knows, what each one costs, and which it reads with.

The simple screen never asks about models: every service reads with its
*best-value* one, the first it has in ``CATALOG``. Advanced settings offer the
others, and take the name of any model that isn't listed here.

A cost can be worked out before a run, on this computer and without asking the
service, because all three publish how they count an image (``image_tokens``) and
what a token costs. Prices do change, so ``PRICES_AS_OF`` is shown with them, and
every figure stays an estimate.

An entry can also hold a price change that has already been *announced*
(``scheduled_from`` and the ``*_from`` rates). ``current_rates`` picks the price in
force on the day, so an introductory rate stops being quoted when it ends instead
of when someone notices.

To refresh this list: edit the entries and set ``PRICES_AS_OF``. A model that isn't
in it still runs, but without a dollar figure.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import ceil

PRICES_AS_OF = "2026-12-23"

# Stands before the name of a model in what was used on a person's ChatGPT plan, where
# no page costs anything extra.
ON_PLAN = "plan:"


@dataclass(frozen=True)
class ModelPricing:
    """A model and its price in US dollars per million tokens.

    Some models are *tiered*: a request whose prompt is longer than
    ``tier_threshold`` tokens costs the ``*_high`` rates. 0 means one price for all.

    ``scheduled_from`` (an ISO date) and the ``*_from`` rates describe a price
    change that was announced for that day. They apply to the base rates only."""

    model: str
    label: str
    input_per_mtok: float
    output_per_mtok: float
    provider: str
    purpose: str = ""  # what it is good for, shown where a person chooses
    # Google only: whether a key without billing can use it, for how many pages a day
    # (Google doesn't publish that; it is what people report), and how little
    # thinking it accepts. Thinking is paid for, and doesn't help with handwriting.
    free: bool = False
    free_per_day: int = 0
    least_thinking: str = "low"
    # The one to ask when a page was too hard for the best-value model.
    strongest: bool = False
    tier_threshold: int = 0
    input_per_mtok_high: float = 0.0
    output_per_mtok_high: float = 0.0
    scheduled_from: str = ""
    input_per_mtok_from: float = 0.0
    output_per_mtok_from: float = 0.0


# For each service: its best-value model, then the others from cheap to dear. When
# a model is withdrawn, the next one that a key can use takes over.
CATALOG: list[ModelPricing] = [
    # --- Google Gemini (aistudio.google.com/docs/pricing) ---
    ModelPricing(
        "gemini-3.5-flash-lite", "Gemini 3.5 Flash-Lite", 0.30, 2.50, "gemini",
        "The best value, and the only one whose free use goes a long way: about "
        "500 pages a day.",
        free=True, free_per_day=500, least_thinking="minimal",
    ),
    ModelPricing(
        "gemini-3.8-flash", "Gemini 3.8 Flash", 0.75, 3.75, "gemini",
        "Reads more carefully. Free use covers only about 20 pages a day.",
        free=True, free_per_day=20,
        scheduled_from="2027-01-01", input_per_mtok_from=1.50, output_per_mtok_from=7.50,
    ),
    ModelPricing(
        "gemini-4-hydrogen", "Gemini 4 Hydrogen", 1.50, 7.50, "gemini",
        "The cheapest of Google's newest models. A little of it is free.",
        free=True,
    ),
    ModelPricing(
        "gemini-3.1-pro-preview", "Gemini 3.1 Pro (preview)", 2.00, 12.00, "gemini",
        "An older one. Never free.",
        strongest=True,
        tier_threshold=200_000, input_per_mtok_high=4.00, output_per_mtok_high=18.00,
    ),
    ModelPricing(
        "gemini-4-neon", "Gemini 4 Neon", 3.00, 15.00, "gemini",
        "Newer and stronger than 3.1 Pro in general. Never free.",
    ),
    ModelPricing(
        "gemini-4-carbon", "Gemini 4 Carbon", 4.00, 20.00, "gemini",
        "The most capable model Google has. Never free.",
    ),
    # --- Anthropic Claude (platform.claude.com/docs/en/models/overview) ---
    ModelPricing(
        "claude-sonnet-5-6", "Claude Sonnet 5.6", 2.00, 10.00, "anthropic",
        "The best value.",
    ),
    ModelPricing(
        "claude-haiku-5-5", "Claude Haiku 5.5", 0.10, 0.50, "anthropic",
        "By far the cheapest.",
    ),
    ModelPricing(
        "claude-opus-5-6", "Claude Opus 5.6", 4.00, 20.00, "anthropic",
        "More capable in general, for the hardest pages.",
        strongest=True,
    ),
    ModelPricing(
        "claude-fable-5-2", "Claude Fable 5.2", 8.00, 40.00, "anthropic",
        "The most capable model Anthropic offers to everyone.",
    ),
    # --- OpenAI ChatGPT (developers.openai.com/api/docs/pricing) ---
    ModelPricing(
        "gpt-6.2-sol", "GPT-6.2 Sol", 2.00, 10.00, "openai",
        "The best value.",
    ),
    ModelPricing(
        "gpt-6-luna", "GPT-6 Luna", 0.10, 0.50, "openai",
        "By far the cheapest, and the smallest.",
    ),
    ModelPricing(
        "gpt-6.1-terra", "GPT-6.1 Terra", 1.00, 5.00, "openai",
        "In between: half the price of Sol.",
    ),
    ModelPricing(
        "gpt-6.3-astra", "GPT-6.3 Astra", 8.00, 40.00, "openai",
        "The most capable model OpenAI has, for the hardest pages.",
        strongest=True,
    ),
]

_BY_MODEL = {m.model: m for m in CATALOG}

# How well they read old handwriting, by a test that others have published: words right
# and letters wrong, each in a hundred, and the dollars that a hundred images cost there.
# That cost can be far above ``cost_per_hundred_letters``, which leaves out thinking. Only
# what stands there for exactly this model goes in here; "gpt-6-luna" wasn't tested. To
# refresh: copy the figures by hand, and set the date.
PUBLISHED_TEST = {
    "by": "Genea Research",
    "url": "https://www.genea.ca/rankings/",
    "date": "2026-12-21",
}
PUBLISHED_ACCURACY: dict[str, tuple[float, float, float]] = {
    "gemini-3.5-flash-lite": (96.55, 0.86, 0.16),
    "gemini-3.8-flash": (96.39, 0.75, 2.32),
    "gemini-4-hydrogen": (97.49, 0.6, 4.77),
    "gemini-3.1-pro-preview": (96.55, 0.78, 6.61),
    "gemini-4-neon": (97.02, 0.6, 23.20),
    "gemini-4-carbon": (96.86, 0.6, 4.58),
    "claude-sonnet-5-6": (96.94, 0.65, 1.57),
    "claude-haiku-5-5": (95.06, 1.09, 0.14),
    "claude-opus-5-6": (97.1, 0.61, 3.14),
    "claude-fable-5-2": (97.33, 0.53, 6.28),
    "gpt-6.2-sol": (97.02, 0.64, 1.01),
    "gpt-6.1-terra": (95.69, 0.87, 0.94),
    "gpt-6.3-astra": (96.78, 0.76, 3.78),
}

# The models earlier versions offered, and the nearest one offered now. Only for
# settings that were saved by such a version (see ``config``): someone who picked the
# cheap model there must not end up on a dear one.
SUCCESSORS: dict[str, str] = {
    "gemini-3.5-flash": "gemini-3.8-flash",
    "gemini-3.1-flash-lite": "gemini-3.5-flash-lite",
    "claude-opus-5": "claude-opus-5-6",
    "claude-sonnet-5": "claude-sonnet-5-6",
    "claude-haiku-4-5": "claude-haiku-5-5",
    "gpt-6-astra": "gpt-6.3-astra",
    "gpt-5.6-sol": "gpt-6.2-sol",
    "gpt-5.6-terra": "gpt-6.1-terra",
    "gpt-5.6-luna": "gpt-6-luna",
}


def pricing_for(model: str | None) -> ModelPricing | None:
    """The catalog entry of a model, or ``None`` if we have no price for it."""
    return _BY_MODEL.get(model or "")


def catalog_for(provider: str | None) -> list[ModelPricing]:
    """Every listed model of one service, its best-value one first."""
    return [m for m in CATALOG if m.provider == (provider or "")]


def default_model_for(provider: str | None) -> str:
    """The model a service reads with unless the person has chosen another."""
    entries = catalog_for(provider)
    return entries[0].model if entries else ""


def stronger_models(provider: str | None, than: str = "") -> list[str]:
    """What to ask about a page that came out badly with the model ``than``: the
    strongest model first, then those a Google key without billing can use, best
    first. Never one that is cheaper than ``than``."""
    entries = catalog_for(provider)
    current = pricing_for(than)
    if current:
        entries = [m for m in entries if m.output_per_mtok > current.output_per_mtok]
    best = [m for m in entries if m.strongest]
    free = [m for m in reversed(entries) if m.free and not m.strongest]
    return [m.model for m in (best or entries[-1:]) + free if m.model != than]


# --------------------------------------------------------------------------- #
# What a page costs
# --------------------------------------------------------------------------- #
# Claude makes a larger picture smaller before it looks at it. So nothing is gained
# by sending more, and this is what every service is sent (``Settings.max_dimension``).
LARGEST_USEFUL_SIDE = 2576
_CLAUDE_MOST_TOKENS = 4784


def image_tokens(provider: str, width: int, height: int, detail: str = "high") -> int:
    """What one page image counts for, by the rule its service publishes."""
    if provider == "gemini":  # by the detail asked for, whatever the image's size
        return {"low": 280, "medium": 560}.get(detail, 1120)
    if provider == "anthropic":  # squares of 28 pixels, once it has been made smaller
        shrink = min(1.0, LARGEST_USEFUL_SIDE / max(width, height, 1))
        squares = ceil(width * shrink / 28) * ceil(height * shrink / 28)
        return min(squares, _CLAUDE_MOST_TOKENS)
    # ChatGPT: squares of 32 pixels, times a factor.
    squares = ceil(width / 32) * ceil(height / 32)
    return ceil(1.2 * min(squares, 30_000 if detail == "highest" else 2_500))


def current_rates(
    pricing: ModelPricing, *, today: date | None = None
) -> tuple[float, float]:
    """The (input, output) base rates in effect on ``today``, by this computer's
    date. That can be some hours off on the day of a change, which is a far smaller
    error than quoting a withdrawn price for months."""
    if pricing.scheduled_from:
        starts = date.fromisoformat(pricing.scheduled_from)
        if (today or date.today()) >= starts:
            return pricing.input_per_mtok_from, pricing.output_per_mtok_from
    return pricing.input_per_mtok, pricing.output_per_mtok


def effective_rates(
    pricing: ModelPricing, usage, *, today: date | None = None
) -> tuple[float, float]:
    """The (input, output) per-million rates that apply to ``usage``. One request
    holds one page, so the average prompt per call is what a tier is measured by."""
    if (
        pricing.tier_threshold
        and usage is not None
        and usage.calls
        and (usage.input / usage.calls) > pricing.tier_threshold
    ):
        return pricing.input_per_mtok_high, pricing.output_per_mtok_high
    return current_rates(pricing, today=today)


def cost_for(pricing: ModelPricing, usage, *, today: date | None = None) -> float:
    """US dollars for ``usage``, at the rates in force on ``today``. Thinking is
    billed as output."""
    in_rate, out_rate = effective_rates(pricing, usage, today=today)
    return usage.cost(in_rate, out_rate)


def cost_of(usage_by_model: dict, *, today: date | None = None) -> float | None:
    """US dollars for everything that was used, by model. ``None`` if there is no
    price for one of them: a sum that leaves something out would mislead."""
    total = 0.0
    for model, usage in usage_by_model.items():
        if model.startswith(ON_PLAN):
            continue
        pricing = pricing_for(model)
        if pricing is None:
            return None
        total += cost_for(pricing, usage, today=today)
    return total


# A page of an old letter, as measured on such pages.
_LETTER = (2000, 2576)      # what is sent of it, in pixels
_LETTER_PROMPT = 400        # tokens of instructions
_LETTER_TEXT = 750          # tokens of text, with a position for every line


def cost_per_hundred_letters(entry: ModelPricing, *, today: date | None = None) -> float:
    """What a hundred pages of old letters come to, to compare models by. Without the
    thinking, which some models do and none lets one know beforehand."""
    in_rate, out_rate = current_rates(entry, today=today)
    tokens_in = image_tokens(entry.provider, *_LETTER) + _LETTER_PROMPT
    return 100 * (tokens_in * in_rate + _LETTER_TEXT * out_rate) / 1_000_000
