"""Settings on the disk: what is written, and what becomes of files that earlier versions
wrote."""

import json
import os
import stat

import pytest

from cursbreaker.config import Settings, config_path, load_settings, save_settings


def _saved(**values):
    config_path().write_text(json.dumps(values), "utf-8")
    return load_settings()


def test_only_what_was_chosen_is_written():
    # So that a better default reaches everybody who hasn't chosen otherwise.
    save_settings(Settings(api_key="k", pdf_dpi=200))
    assert json.loads(config_path().read_text("utf-8")) == {"api_key": "k", "pdf_dpi": 200}
    assert load_settings() == Settings(api_key="k", pdf_dpi=200)


@pytest.mark.skipif(os.name == "nt", reason="Windows keeps a user's folder private itself")
def test_the_file_with_the_keys_is_for_its_owner_only():
    config_path().write_text("{}")
    config_path().chmod(0o644)  # as an earlier program may have left it
    save_settings(Settings(api_key="k"))
    assert stat.S_IMODE(config_path().stat().st_mode) == 0o600


# What version 1 wrote for someone who had only entered a key.
OLD = {
    "provider": "gemini", "api_key": "k", "anthropic_api_key": "", "openai_api_key": "",
    "transcription_model": "gemini-3.1-pro-preview", "detection_model": "gemini-3.1-pro-preview",
    "temperature": 0.3, "thinking_level": "", "thinking_budget": 128, "media_resolution": "high",
    "max_output_tokens": 8192, "mode": "two_pass", "content_type": "handwriting",
    "pdf_dpi": 300, "max_dimension": 0, "preprocess": True, "language": "en",
}


def test_an_old_file_with_nothing_chosen_gets_the_new_defaults():
    # It used to read every page twice with the dearest model, because nobody had said
    # otherwise.
    assert _saved(**OLD) == Settings(api_key="k")


@pytest.mark.parametrize("old, new", [
    ("gemini-3.8-flash", "gemini-3.8-flash"),
    ("gemini-3.1-flash-lite", "gemini-3.5-flash-lite"),  # withdrawn: the nearest one
    ("claude-sonnet-5", "claude-sonnet-5-6"),
])
def test_a_model_that_was_chosen_in_an_old_file_stays_chosen(old, new):
    settings = _saved(**{**OLD, "transcription_model": old})
    assert list(settings.chosen_models.values()) == [new]


def test_other_choices_in_an_old_file_stay_too():
    settings = _saved(**{**OLD, "mode": "one_pass", "pdf_dpi": 200, "max_dimension": 3000})
    assert (settings.pdf_dpi, settings.max_dimension, settings.api_key) == (200, 3000, "k")


def test_values_nobody_knows_any_more_are_put_right():
    settings = _saved(content_type="mixed", provider="from-the-future", chosen_models={"gemini": " "})
    assert settings.content_type == "handwriting" and settings.refine_word_boxes
    assert settings.provider == "gemini" and settings.model == "gemini-3.5-flash-lite"
    assert _saved(content_type="paintings").content_type == "handwriting"


@pytest.mark.parametrize("content", ["", "{", "[]", '{"pdf_dpi": "many"}'])
def test_a_damaged_file_does_not_keep_the_program_from_starting(content):
    config_path().write_text(content)
    assert load_settings() == Settings()


@pytest.mark.parametrize("old, language, now", [
    ("eng", "en", "en"), ("eng", "fr", "fr"), ("fra", "en", "fr"), ("eng + fra", "en", "fr"),
    ("fra", "it", "it"), ("deu_latf", "en", "de-Latf"), ("xyz", "en", "en"), ("eng", "zh", "zh-Hant"),
])
def test_the_languages_of_print_and_of_the_documents_are_one(old, language, now):
    assert _saved(tesseract_language=old, language=language).language == now
