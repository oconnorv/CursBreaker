from datetime import date

import pytest

from cursbreaker.models import TokenUsage
from cursbreaker.pricing import (
    CATALOG,
    PRICES_AS_OF,
    SUCCESSORS,
    catalog_for,
    cost_for,
    cost_of,
    cost_per_hundred_letters,
    current_rates,
    default_model_for,
    effective_rates,
    image_tokens,
    pricing_for,
    stronger_models,
)
from cursbreaker.providers import PROVIDERS


# --- the catalog ---------------------------------------------------------- #

def test_the_catalog_is_complete_and_unambiguous():
    # pricing_for() is a flat lookup by id, so a duplicate id would silently
    # price one provider's model at another's rate.
    assert len({m.model for m in CATALOG}) == len(CATALOG)
    assert {m.provider for m in CATALOG} == set(PROVIDERS)
    for m in CATALOG:
        # Every model must carry a real price, or the estimate it backs would
        # quietly read $0.00, and say what it is good for.
        assert m.input_per_mtok > 0 and m.output_per_mtok > 0, m.model
        assert m.label and m.purpose.endswith("."), m.model
    date.fromisoformat(PRICES_AS_OF)


@pytest.mark.parametrize("provider", PROVIDERS)
def test_a_service_lists_its_best_value_first_and_one_strongest_model(provider):
    best_value, *others = catalog_for(provider)
    assert default_model_for(provider) == best_value.model
    assert not best_value.strongest
    (strongest,) = [m for m in others if m.strongest]
    # Nobody who hasn't asked for it pays the price of a top model.
    assert strongest.output_per_mtok >= 2 * best_value.output_per_mtok


def test_what_the_simple_screen_reads_with():
    # A deliberate choice, pinned: the free model at Google, and at the other two the
    # one that reads about as well as the flagship for a fraction of its price.
    assert {p: default_model_for(p) for p in PROVIDERS} == {
        "gemini": "gemini-3.5-flash-lite",
        "anthropic": "claude-sonnet-5-6",
        "openai": "gpt-6.2-sol",
    }
    assert pricing_for("gemini-3.5-flash-lite").free


def test_a_hard_page_goes_to_a_stronger_model_and_never_to_a_cheaper_one():
    assert stronger_models("gemini", "gemini-3.5-flash-lite") == [
        "gemini-3.1-pro-preview", "gemini-4-hydrogen", "gemini-3.8-flash",
    ]  # the last two are for a key without billing
    assert stronger_models("anthropic", "claude-sonnet-5-6") == ["claude-opus-5-6"]
    assert stronger_models("openai", "gpt-6.2-sol") == ["gpt-6.3-astra"]
    assert stronger_models("anthropic", "claude-opus-5-6") == ["claude-fable-5-2"]
    assert stronger_models("anthropic", "claude-fable-5-2") == []
    assert stronger_models("openai", "one-that-was-typed-in") == ["gpt-6.3-astra"]


def test_every_former_model_has_a_successor_that_exists_at_the_same_service():
    for old, new in SUCCESSORS.items():
        assert pricing_for(old) is None, f"{old} is still offered"
        assert pricing_for(new) is not None, new
        assert old.split("-")[0] == new.split("-")[0]


def test_pricing_for_unknown_model_is_none():
    assert pricing_for("not-a-real-model") is None
    assert pricing_for(None) is None
    assert default_model_for("nobody") == ""


# --- what an image counts for --------------------------------------------- #

@pytest.mark.parametrize("provider, size, detail, tokens", [
    ("gemini", (300, 400), "high", 1120),         # the same for every image
    ("gemini", (2000, 2576), "low", 280),
    ("anthropic", (280, 280), "high", 100),       # squares of 28 pixels
    ("anthropic", (2000, 2576), "high", 4784),    # as many as it looks at
    ("anthropic", (4000, 5152), "high", 4784),    # it makes this one smaller
    ("openai", (320, 320), "high", 120),          # squares of 32 pixels, times 1.2
    ("openai", (2000, 2576), "high", 3000),
    ("openai", (2000, 2576), "highest", 6124),
])
def test_image_tokens_follow_the_published_rules(provider, size, detail, tokens):
    assert image_tokens(provider, *size, detail) == tokens


# --- what it comes to ------------------------------------------------------ #

def test_flat_model_cost():
    p = pricing_for("claude-sonnet-5-6")  # $2 in / $10 out
    usage = TokenUsage(input=1_000_000, output=500_000, thinking=500_000, calls=2)
    # input: 1M * $2 ; output+thinking: 1M * $10
    assert cost_for(p, usage) == 2 + 10


def test_the_cost_of_a_run_adds_up_the_models_that_read():
    million = TokenUsage(input=1_000_000, output=1_000_000, calls=1)
    assert cost_of({"claude-sonnet-5-6": million, "claude-opus-5-6": million}) == 12 + 24
    assert cost_of({}) == 0
    # Rather no sum than one that leaves something out.
    assert cost_of({"claude-sonnet-5-6": million, "typed-in": million}) is None


def test_models_can_be_compared_by_what_a_hundred_letters_cost():
    cost = {m.model: cost_per_hundred_letters(m, today=date(2026, 12, 23)) for m in CATALOG}
    assert cost["gemini-3.5-flash-lite"] == pytest.approx(0.23, abs=0.01)
    assert cost["claude-sonnet-5-6"] == pytest.approx(1.79, abs=0.01)
    assert cost["gpt-6.2-sol"] == pytest.approx(1.43, abs=0.01)
    assert cost["claude-haiku-5-5"] < 0.10


def test_tiered_model_uses_low_tier_for_small_prompts():
    p = pricing_for("gemini-3.1-pro-preview")
    # One page per call, well under the 200K-token threshold -> low tier.
    usage = TokenUsage(input=4000, output=1000, calls=2)
    assert effective_rates(p, usage) == (2.00, 12.00)
    assert cost_for(p, usage) == pytest.approx(4000 / 1e6 * 2.00 + 1000 / 1e6 * 12.00)


def test_tiered_model_uses_high_tier_when_prompt_exceeds_threshold():
    p = pricing_for("gemini-3.1-pro-preview")
    # Average prompt per call above 200K input tokens -> high tier.
    usage = TokenUsage(input=500_000, output=1000, calls=1)
    assert effective_rates(p, usage) == (4.00, 18.00)


def test_effective_rates_with_zero_calls_falls_back_to_base():
    # No calls yet -> can't be in the high tier; base rates apply.
    p = pricing_for("gemini-3.1-pro-preview")
    assert effective_rates(p, TokenUsage()) == (2.00, 12.00)


# --- scheduled price changes ---------------------------------------------- #
# An introductory rate expires on a published date. The catalog declares both
# prices so estimates switch by themselves; these pin that switch.
INTRO = date(2026, 12, 31)      # last day of the introductory rate
STANDARD = date(2027, 1, 1)     # first day of the standard rate


def test_the_rate_changes_on_the_announced_day():
    flash = pricing_for("gemini-3.8-flash")
    assert current_rates(flash, today=date(2026, 9, 11)) == (0.75, 3.75)
    assert current_rates(flash, today=INTRO) == (0.75, 3.75)
    assert current_rates(flash, today=STANDARD) == (1.50, 7.50)
    assert current_rates(flash, today=date(2028, 6, 1)) == (1.50, 7.50)


def test_a_run_after_the_change_is_costed_at_the_standard_rate():
    # The whole point: without this the estimate would read half the real cost
    # from January until someone noticed and edited the catalog.
    flash = pricing_for("gemini-3.8-flash")
    usage = TokenUsage(input=1_000_000, output=1_000_000, calls=1)
    for day, rates in ((INTRO, (0.75, 3.75)), (STANDARD, (1.50, 7.50))):
        assert effective_rates(flash, usage, today=day) == rates
        assert cost_for(flash, usage, today=day) == pytest.approx(sum(rates))
        assert cost_of({flash.model: usage}, today=day) == pytest.approx(sum(rates))


def test_a_scheduled_change_is_complete():
    for m in CATALOG:
        if not m.scheduled_from:
            # Nothing announced: the date makes no difference.
            assert current_rates(m, today=date(2030, 1, 1)) == (
                m.input_per_mtok, m.output_per_mtok
            ), m.model
            continue
        date.fromisoformat(m.scheduled_from)          # parses, or this fails
        assert m.input_per_mtok_from > 0 and m.output_per_mtok_from > 0, m.model
        # current_rates resolves the base rates only. A tiered model with a
        # scheduled change would keep quoting its stale *_high rates after the
        # change, so the combination is disallowed rather than half-supported.
        assert not m.tier_threshold, m.model


def test_published_figures_are_of_models_that_are_offered():
    from cursbreaker.pricing import PUBLISHED_ACCURACY

    for model, (words_right, letters_wrong, cost) in PUBLISHED_ACCURACY.items():
        assert pricing_for(model), model
        assert 90 < words_right <= 100 and 0 <= letters_wrong < 5 and cost > 0
