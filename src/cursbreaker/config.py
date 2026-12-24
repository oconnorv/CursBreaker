"""Persistent user settings.

Settings live in a small JSON file in the per-user config directory. API keys
belong to the *user* (never bundled), so they are stored locally with
owner-only permissions and can always be overridden by environment variables.

One key is stored per provider, not one key overall: a user may hold keys for
several services, and switching provider must not make them re-paste anything.
The provider table (``providers.PROVIDERS``) owns which field and which
environment variables back each one; this module only reads that table, so
adding a provider never means editing key handling here.

Only what a person has set is written to the file. Everything else follows the
defaults, so that an update which reads better or costs less reaches everybody who
hasn't chosen otherwise.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from platformdirs import user_config_dir
from pydantic import BaseModel, model_validator

from .pricing import LARGEST_USEFUL_SIDE, SUCCESSORS, default_model_for, pricing_for

APP_NAME = "CursBreaker"

# Never sent to the page, nor written into the record of a batch.
CLOUD_SECRETS = ("s3_secret", "gcs_key", "azure_key")
CLOUD_KEYS = (*CLOUD_SECRETS, "s3_key_id", "s3_endpoint")

CONTENT_TYPES = ("handwriting", "text", "own")


class Settings(BaseModel):
    # --- Provider ---
    # Which hosted service transcribes: gemini | anthropic | openai. Users pick
    # whichever their institution has approved; the pipeline is identical.
    provider: str = "gemini"

    # --- API keys (one per provider; see providers.PROVIDERS) ---
    # ``api_key`` is Gemini's and keeps its original name so existing config
    # files -- written before other providers existed -- keep working untouched.
    api_key: str = ""
    anthropic_api_key: str = ""
    openai_api_key: str = ""
    # Use the ChatGPT plan that the person has signed in with, not the key (see
    # ``chatgpt_plan``). Only they change this: a key costs extra.
    chatgpt_plan: bool = False

    # --- Which model reads, and how (Advanced settings) ---
    # The model a person has chosen, by service. One that isn't in here reads with
    # its best-value model (see ``model`` below and ``pricing.CATALOG``).
    chosen_models: dict[str, str] = {}
    # How long a model may think: low, medium, high ... or "" for as little as it
    # allows. More costs more, and was found to make handwriting worse (Humphries).
    thinking_level: str = ""
    media_resolution: str = "high"  # how closely it looks: highest | high | medium | low
    temperature: float = 0.3  # for the models that still take one
    max_output_tokens: int = 16384  # what it may write about a page, thinking included
    # Read text and positions in one go, or ask twice: for the text by itself, then
    # for the positions. Twice costs about twice as much.
    mode: str = "one_pass"  # one_pass | two_pass

    # Look for newer figures of the published test (see ``figures``).
    update_figures: bool = True

    # --- Pipeline ---
    # What is on the pages, and so who reads them:
    #   handwriting -> the AI service; its transcription is always the final text.
    #   text        -> Tesseract, on this computer; no API call.
    #   own         -> nobody: the person types or pastes the text of each page.
    content_type: str = "handwriting"
    # When True, refine per-word *positions* on the service's transcription using
    # Tesseract's real word boxes -- adopted only where Tesseract's text agrees
    # with it. Tesseract text is never emitted, so this improves word
    # location without ever changing what was transcribed. Off by default (adds
    # local OCR work), and only worth it for print: it can't read enough
    # handwriting to matter there.
    refine_word_boxes: bool = False
    pdf_dpi: int = 300
    # The longest side of the image that is sent, in pixels. The services make a
    # larger one smaller themselves, so it would only take longer to send. 0 = the
    # size it has.
    max_dimension: int = LARGEST_USEFUL_SIDE
    preprocess: bool = True

    # --- Folders, here or in the cloud (see ``cloud``) ---
    scans_from: str = ""  # where the scans usually are, to get them with one button
    # Keys for the cloud, for when nobody is signed in to it on this computer.
    s3_key_id: str = ""
    s3_secret: str = ""
    s3_endpoint: str = ""  # of a service that works like Amazon's, but isn't
    gcs_key: str = ""  # the JSON file of a service account
    azure_key: str = ""  # a key of the storage account, or a SAS token

    # --- Output ---
    outputs: list[str] = []  # of pipeline.OUTPUT_FORMATS; empty = all of them
    results_folder: str = ""  # where finished files go, also in the cloud; empty = Documents/CursBreaker
    word_confidence: int = 95  # x_wconf for words on detected lines
    interpolated_confidence: int = 60  # x_wconf for words on interpolated lines
    # The language of the documents. Screen readers go by it to pronounce the text, and
    # Tesseract to read print. The AI services find it out by themselves.
    language: str = "en"

    @model_validator(mode="before")
    @classmethod
    def _from_two_languages(cls, data):
        """Earlier versions asked for the language of print separately. If only that had
        been chosen, it is the language of the documents."""
        if isinstance(data, dict) and "tesseract_language" in data:
            from .tesseract_client import language_of

            data = dict(data)
            codes = str(data.pop("tesseract_language")).replace(" ", "").split("+")
            chosen = [language_of(code) for code in codes if code != "eng" and language_of(code)]
            if chosen and data.get("language", "en") == "en":
                data["language"] = chosen[0]
        if isinstance(data, dict) and data.get("language") == "zh":  # now one for each script
            data = {**data, "language": "zh-Hant"}
        return data

    @property
    def model(self) -> str:
        """The model that reads the pages."""
        return self.chosen_models.get(self.provider) or default_model_for(self.provider)

    def as_recommended(self) -> Settings:
        """The recommended settings, with the person's keys, the service and kind of
        pages they have chosen, and whether this may ask for newer figures."""
        from .providers import PROVIDERS

        own = {
            "provider", "content_type", "chatgpt_plan", "update_figures", *CLOUD_KEYS,
            *(info.key_field for info in PROVIDERS.values()),
        }
        return Settings(**self.model_dump(include=own))

    def public_dict(self) -> dict:
        """Settings safe to send to the browser (key *presence* only, never a
        key itself). ``keys`` has one entry per provider, so the UI can show which
        services are ready."""
        from .providers import PROVIDERS

        data = self.model_dump(
            exclude={*CLOUD_SECRETS, *(info.key_field for info in PROVIDERS.values())}
        )
        data["cloud_keys"] = {name: bool(getattr(self, name)) for name in CLOUD_SECRETS}
        entry = pricing_for(self.model)
        data["model"] = self.model
        data["model_label"] = entry.label if entry else self.model
        data["keys"] = {
            pid: self._key_state(info) for pid, info in PROVIDERS.items()
        }
        return data

    def _key_state(self, info) -> dict:
        """Presence, masked hint and origin for one provider's key."""
        resolved = self.resolved_api_key(info.id)
        if any(os.environ.get(v) for v in info.env_vars):
            source = "env"
        elif getattr(self, info.key_field, ""):
            source = "config"
        else:
            source = None
        return {
            "set": bool(resolved),
            "hint": (
                f"••••{resolved[-4:]}" if len(resolved) >= 4
                else ("••••" if resolved else "")
            ),
            "source": source,
        }

    def resolved_api_key(self, provider: str | None = None) -> str:
        """The key for ``provider`` (default: the active one), environment
        first. An env var always wins so a site can provision a key centrally
        without touching each user's config file."""
        from .providers import provider_info

        info = provider_info(provider or self.provider)
        for var in info.env_vars:
            value = os.environ.get(var)
            if value:
                return value
        return getattr(self, info.key_field, "") or ""

    def normalized(self) -> Settings:
        """This, with values it can work with: an old name for a kind of content, or
        a service that a newer version knows, must not make every page fail. In
        place; returns ``self``."""
        from .providers import provider_info

        if self.content_type == "mixed":  # "Gemini text plus Tesseract"
            self.content_type = "handwriting"
            self.refine_word_boxes = True
        elif self.content_type not in CONTENT_TYPES:
            self.content_type = "handwriting"
        self.provider = provider_info(self.provider).id
        self.chosen_models = {
            service: model.strip()
            for service, model in self.chosen_models.items() if model.strip()
        }
        return self


def config_path() -> Path:
    override = os.environ.get("CURSBREAKER_CONFIG")
    if override:
        return Path(override)
    return Path(user_config_dir(APP_NAME, appauthor=False)) / "settings.json"


# Files of earlier versions hold every value, whether anyone had set it or not. These
# are what it was when nobody had.
_OLD_DEFAULTS = {
    "temperature": 0.3, "media_resolution": "high", "max_output_tokens": 8192,
    "mode": "two_pass", "pdf_dpi": 300, "max_dimension": 0,
}
_OLD_DEFAULT_MODELS = ("gemini-3.1-pro-preview", "claude-opus-5", "gpt-6-astra")


def _from_old_file(data: dict) -> dict:
    """What a person had set in a file of an earlier version. The model they chose
    stays, or becomes the nearest one there is now."""
    model = data.pop("transcription_model")
    data = {k: v for k, v in data.items() if k not in _OLD_DEFAULTS or v != _OLD_DEFAULTS[k]}
    if model not in _OLD_DEFAULT_MODELS:
        entry = pricing_for(SUCCESSORS.get(model, model))
        if entry:
            data["chosen_models"] = {entry.provider: entry.model}
    return data


def load_settings() -> Settings:
    path = config_path()
    try:
        data = json.loads(path.read_text("utf-8"))
        if "transcription_model" in data:
            data = _from_old_file(data)
        return Settings.model_validate(data).normalized()
    except Exception:
        # No file yet, or a damaged one, which should never brick the app.
        return Settings()


def save_settings(settings: Settings) -> None:
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    changed = settings.model_dump(exclude_defaults=True)
    write_whole(path, json.dumps(changed, indent=2), private=True)


def write_whole(path: Path, text: str, *, private: bool = False) -> None:
    """Write a file completely or not at all, so that a full disk can't destroy what
    it already held. ``private``: for its owner's eyes only, as it holds a key."""
    partial = path.with_name(path.name + ".tmp")
    try:
        partial.unlink(missing_ok=True)  # it might be there, and open to all
        with open(os.open(
            partial, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600 if private else 0o666
        ), "w", encoding="utf-8") as out:
            out.write(text)
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)
