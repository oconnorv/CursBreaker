"""FastAPI app for the local CursBreaker GUI.

Everything runs on the user's machine and binds to localhost. Uploaded files are
copied into the program's own folder; files that are added by their path are read
where they are. The user's original files are never modified. What happens to them is
the business of ``jobs``: this module only connects that to the browser.
"""

from __future__ import annotations

import atexit
import errno
import io
import json
import logging
import os
import re
import shutil
import signal
import sys
import tempfile
import threading
import time
import uuid
import zipfile
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, ValidationError
from starlette.background import BackgroundTask

from . import __version__, accuracy, chatgpt_plan, cloud, figures, jobs, results
from .config import CLOUD_SECRETS, Settings, load_settings, save_settings
from .hocr import read_hocr
from .images import SUPPORTED_EXT, count_content_pages, is_supported, pdf_has_text_layer
from .pipeline import estimate_usage
from .pricing import (
    PRICES_AS_OF,
    catalog_for,
    cost_per_hundred_letters,
    current_rates,
    pricing_for,
)
from .prompts import PROMPT_TRANSCRIBE
from .providers import (
    PROVIDERS,
    Trouble,
    check_api_key,
    is_ready,
    on_plan,
    provider_info,
    provider_of_key,
)
from .review import PageEdit, apply_edits, page_view

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="CursBreaker", version=__version__)


class OnlyThisPage:
    """Refuses changes that another website asks for. Any page that is open in the
    browser can send requests to this address; only ours has a reason to."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["method"] not in ("GET", "HEAD"):
            headers = {name: value.decode("latin-1") for name, value in scope["headers"]}
            origin = headers.get(b"origin")
            if origin and urlsplit(origin).netloc != headers.get(b"host"):
                refusal = JSONResponse({"detail": "Only CursBreaker itself can do that."}, 403)
                return await refusal(scope, receive, send)
        await self.app(scope, receive, send)


app.add_middleware(OnlyThisPage)
atexit.register(jobs.tidy_up)

# The files that have been added and not been read yet, by an id.
STAGED: dict[str, Path] = {}

# Page counts are computed off the upload request (a slow scan of big multi-frame
# TIFFs/PDFs shouldn't hold staging hostage). ``None`` means "still counting";
# the browser polls /api/staged to fill the numbers in. They're a display
# hint only -- processing and estimating recount independently.
STAGED_PAGES: dict[str, int | None] = {}
# Whether each staged PDF already carries a searchable text layer (``None`` while
# still being scanned). Computed in the same background pass as the page counts
# and polled alongside them, so the UI can offer to skip our overlay for a batch
# whose inputs are already searchable. Non-PDFs are always ``False``.
STAGED_HAS_TEXT: dict[str, bool | None] = {}
_STAGED_PAGES_LOCK = threading.Lock()

# Browser heartbeat / auto-shutdown state. Tests don't start the watchdog; it is
# kicked off explicitly from __main__ when the CLI launches the server.
_LAST_PING_AT: float | None = None
_AUTOSHUTDOWN_STARTED = False


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #
def _results_root(settings: Settings) -> str:
    try:
        return str(results.results_root(settings))
    except cloud.CloudTrouble:  # it says why once something is to be saved there
        return settings.results_folder


def _settings_view(settings: Settings) -> dict:
    return {
        **settings.public_dict(),
        "results_root": _results_root(settings),
        "chatgpt": {
            "signed_in": chatgpt_plan.signed_in(),
            "account": chatgpt_plan.account(),
            "problem": _sign_in_problem,
        },
    }


@app.get("/api/settings")
def get_settings():
    return _settings_view(load_settings())


@app.post("/api/settings")
def update_settings(payload: dict):
    """Change the settings that are named, and leave the others as they are."""
    settings = load_settings()
    keys = {info.key_field: info for info in PROVIDERS.values()}
    changed = settings.model_dump()
    for name, value in payload.items():
        if name in keys:
            if value:  # never blank out a saved key on a no-op save
                changed[name] = _checked_key(str(value), keys[name])
                if keys[name].id == "openai":
                    changed["chatgpt_plan"] = False  # they want it to be used
        elif name == "chosen_models" and isinstance(value, dict):
            changed[name].update(value)  # "" puts a service back to its best value
        elif name in CLOUD_SECRETS:
            if value is None:
                changed[name] = ""  # forget it
            elif value:
                changed[name] = _checked_cloud_key(name, str(value))
        elif name in changed:
            if name in ("scans_from", "results_folder"):
                value = _checked_place(str(value), name)
            changed[name] = value
    try:
        settings = Settings.model_validate(changed).normalized()
    except ValidationError as exc:
        what = ", ".join(str(error["loc"][0]) for error in exc.errors())
        raise HTTPException(400, f"This can't be saved: {what}") from exc
    save_settings(settings)
    return _settings_view(settings)


@app.post("/api/settings/recommended")
def recommended_settings():
    """Undo whatever was changed in Advanced settings."""
    settings = load_settings().as_recommended()
    save_settings(settings)
    return _settings_view(settings)


def _checked_key(key: str, info) -> str:
    key = "".join(key.split())  # copied with a line break in it, or a space around it
    whose = provider_of_key(key)
    if whose and whose != info.id:
        whose = provider_info(whose)
        raise HTTPException(
            400,
            f"This is a key for {whose.label}, not for {info.label}. Choose {whose.label} "
            "above if that is the one you want to use.",
        )
    return key


def _checked_place(text: str, name: str) -> str:
    """A folder of this computer, or an address in the cloud."""
    text = text.strip().strip('"').strip()
    try:
        address = cloud.parse(text)
    except cloud.CloudTrouble as trouble:
        raise HTTPException(400, str(trouble)) from trouble
    if address and address.kind == "web" and name == "results_folder":
        raise HTTPException(400, "Files can't be saved to an ordinary web link, only read from it.")
    return str(address) if address else text


def _checked_cloud_key(name: str, key: str) -> str:
    key = key.strip()
    if name == "gcs_key":
        try:
            parts = json.loads(key)
            fits = bool(parts["client_email"] and parts["private_key"])
        except (ValueError, KeyError, TypeError):
            fits = False
        if not fits:
            raise HTTPException(
                400, "This isn't a key for Google Cloud. Open the JSON file that Google gave "
                "you in a text editor, and paste all that is in it.",
            )
    return key


class Place(BaseModel):
    address: str


@app.post("/api/cloud/check")
def check_cloud(place: Place):
    """Whether an address in the cloud can be opened, for when it is entered. It only
    looks: whether files can be saved there shows with the first one."""
    try:
        address = cloud.parse(place.address)
        if address is None:
            raise HTTPException(400, "This isn't an address in the cloud.")
        files = cloud.store(address, load_settings()).files(address.path)
    except cloud.CloudTrouble as trouble:
        raise HTTPException(400, str(trouble)) from trouble
    return {"scans": sum(is_supported(file.name) for file in files)}


@app.delete("/api/settings/api_key")
def clear_api_key(provider: str | None = None):
    """Forget one provider's stored key. Defaults to the active provider; an explicit
    ``?provider=`` lets a user drop a key for a service they've switched away
    from. An env-var key is not ours to clear -- ``public_dict`` keeps
    reporting it, with source 'env'."""
    settings = load_settings()
    info = provider_info(provider or settings.provider)
    setattr(settings, info.key_field, "")
    save_settings(settings)
    return _settings_view(settings)


# Signing in to use a ChatGPT plan, instead of a key. The page goes to OpenAI, which
# sends it back to ``finish_sign_in``, and that to where it was: to "#signed-in", or to
# "#sign-in" if it didn't work.
_sign_in_problem = ""


@app.get("/auth/begin")
def begin_sign_in(request: Request):
    if request.url.hostname not in ("127.0.0.1", "localhost"):
        return _not_signed_in(
            "OpenAI only allows this on the computer that CursBreaker itself runs on. Sign in "
            "there, or use a key."
        )
    try:
        return RedirectResponse(chatgpt_plan.begin(request.url.port or 80), 303)
    except Trouble as exc:
        return _not_signed_in(str(exc))


@app.get(chatgpt_plan.CALLBACK)
def finish_sign_in(request: Request):
    global _sign_in_problem
    heartbeat()  # nobody has pinged since they went there
    try:
        chatgpt_plan.finish(dict(request.query_params))
    except Trouble as exc:
        return _not_signed_in(str(exc))
    _sign_in_problem = ""
    settings = load_settings()
    settings.provider, settings.chatgpt_plan = "openai", True
    settings.content_type = "handwriting"
    save_settings(settings)
    return RedirectResponse("/#signed-in", 303)


def _not_signed_in(why: str) -> RedirectResponse:
    global _sign_in_problem
    _sign_in_problem = why
    return RedirectResponse("/#sign-in", 303)


@app.delete("/api/settings/chatgpt")
def sign_out_of_chatgpt():
    """``ended``: whether OpenAI knows about it, too. A key isn't used instead by itself,
    because that costs extra: the person has to say so."""
    ended = chatgpt_plan.sign_out()
    return {**_settings_view(load_settings()), "ended": ended}


@app.get("/api/tesseract")
def tesseract_status():
    """Whether print can be read on this computer, in which languages, and where
    to put more of them."""
    from . import tesseract_client

    st = tesseract_client.status()
    return {
        "available": st.installed,
        "version": st.version,
        "languages": st.languages,
        "languages_dir": st.languages_dir,
        "error": st.error,
    }


@app.get("/api/key-status")
def key_status():
    """Cheap, generation-free check that the active provider's stored key still
    works, so a mistyped or expired one shows when it is entered and not in the middle
    of a batch. It costs no tokens or quota."""
    st = check_api_key(load_settings())
    return {"state": st.state, "message": st.message, "provider": st.provider}


@app.get("/api/providers")
def list_providers():
    """The services a person can choose between, and how to get a key for each."""
    return {
        "providers": [
            {
                "id": info.id,
                "label": info.label,
                "short_label": info.short_label,
                "company": info.company,
                # Which Settings field POST /api/settings writes this key to,
                # so the browser never has to hardcode the mapping.
                "key_field": info.key_field,
                "console_url": info.console_url,
                "key_steps": info.key_steps,
                "billing_url": info.billing_url,
                "pricing_url": info.pricing_url,
                "env_vars": info.env_vars,
                "in_brief": info.in_brief,
                "cost_note": info.cost_note,
            }
            for info in PROVIDERS.values()
        ],
        "default": load_settings().provider,
    }


@app.get("/api/models")
def list_models():
    """Every model of every service, for a person to compare in Advanced settings: what
    it costs today, how well it did in a published test, and how well on their own pages.
    Each service's best-value model comes first."""
    settings = load_settings()
    own = accuracy.by_model(jobs.workspace())
    published = figures.current(jobs.workspace())
    if settings.update_figures:
        figures.look_for_newer(jobs.workspace())
    on_plan = settings.chatgpt_plan and chatgpt_plan.signed_in()

    def entry(info, model: str, best: bool = False) -> dict:
        m = pricing_for(model)
        # Rates resolved for today: an entry may carry an announced future
        # price, and the UI must quote the one actually in force.
        in_rate, out_rate = current_rates(m) if m else (None, None)
        tested = published.models.get(model)
        return {
            "id": model,
            "label": m.label if m else model,
            "provider": info.id,
            "provider_label": info.label,
            "best_value": best,
            "purpose": m.purpose if m else "",
            "free_possible": bool(m and m.free),
            "on_plan": on_plan and info.id == "openai",
            "per_hundred_letters": round(cost_per_hundred_letters(m), 2) if m else None,
            "input_per_mtok": in_rate,
            "output_per_mtok": out_rate,
            "words_right": tested and tested.words_right,
            "letters_wrong": tested and tested.letters_wrong,
            "cost_in_test": tested and tested.cost,
            "own": own.get(model),
        }

    models = []
    for info in PROVIDERS.values():
        names = [m.model for m in catalog_for(info.id)]
        best = names[0]
        if on_plan and info.id == "openai":
            names = _models_of_plan(names)
        models += [entry(info, name, name == best) for name in names]
    return {
        "models": models,
        # Models that aren't in the list, but have read pages that were checked.
        "own_others": {
            name: found for name, found in own.items() if name not in {m["id"] for m in models}
        },
        "published_test": published.model_dump(mode="json", exclude={"models"}),
        "prices_as_of": PRICES_AS_OF,
        "price_lists": [
            {"company": info.company, "url": info.pricing_url} for info in PROVIDERS.values()
        ],
    }


def _models_of_plan(listed: list[str]) -> list[str]:
    """The models that the person's ChatGPT plan has: those we know, and the others."""
    try:
        offered = chatgpt_plan.offered_models()
    except Trouble:
        return listed  # as good as we know
    known = [m for m in listed if m in offered]
    return known + [m for m in offered if m not in listed] or listed


# --------------------------------------------------------------------------- #
# Adding files
# --------------------------------------------------------------------------- #
def _count_pages_bg(file_ids: list[str]) -> None:
    """Fill in page counts (and the existing-text-layer flag) for just-staged
    files, off the request thread. Recorded one at a time so the browser's poll
    sees them appear incrementally rather than all-or-nothing at the end of a big
    batch."""
    for fid in file_ids:
        path = STAGED.get(fid)
        n = count_content_pages(path) if path is not None else None
        has_text = pdf_has_text_layer(path) if path is not None else False
        with _STAGED_PAGES_LOCK:
            STAGED_PAGES[fid] = n
            STAGED_HAS_TEXT[fid] = has_text


_UPLOAD_CHUNK = 1024 * 1024  # stream uploads to disk a MB at a time


def _save_upload(f: UploadFile, folder: Path) -> Path:
    dest = folder / Path(f.filename).name
    f.file.seek(0)
    try:
        with dest.open("wb") as out:
            shutil.copyfileobj(f.file, out, _UPLOAD_CHUNK)
    except OSError as exc:
        # Roll back the partial write and report cleanly instead of a 500 +
        # traceback. Running out of disk is the common case on a big batch.
        shutil.rmtree(folder, ignore_errors=True)
        if exc.errno == errno.ENOSPC:
            raise HTTPException(
                507,
                "There isn't enough disk space for these files. Delete something you no "
                "longer need, then add them again. (Files that are added by their folder "
                "aren't copied, and need no space.)",
            ) from exc
        raise HTTPException(500, f"Could not save upload: {exc.strerror or exc}") from exc
    return dest


@app.post("/api/upload")
def upload(files: list[UploadFile] = File(...)):
    """Stage uploaded files for transcription.

    Declared **sync** (``def``) on purpose: Starlette runs a sync endpoint in a
    worker thread, so the blocking disk writes for a large batch don't stall the
    event loop — the browser heartbeat and job-status polls keep being served,
    and the auto-shutdown watchdog won't trip mid-upload. Each file is also
    *streamed* to disk in chunks rather than read whole into memory, so a
    multi-GB batch doesn't balloon RAM.

    Page counts are deliberately **not** computed here: scanning a stack of big
    multi-frame TIFFs/PDFs could add seconds per batch, and the count is only a
    display hint. The request returns the moment the bytes are on disk; a
    background worker fills counts in, and the browser polls /api/staged.
    """
    staged = []
    for f in files:
        if not is_supported(f.filename or ""):
            continue
        file_id = uuid.uuid4().hex
        # Stage in a per-upload subdir so the UUID never leaks into output names.
        sub = jobs.uploads() / file_id
        sub.mkdir(parents=True, exist_ok=True)
        STAGED[file_id] = _save_upload(f, sub)
        staged.append({"id": file_id, "name": Path(f.filename).name, "pages": None})
    if not staged:
        raise HTTPException(400, f"No supported files. Allowed: {sorted(SUPPORTED_EXT)}")
    new_ids = [s["id"] for s in staged]
    with _STAGED_PAGES_LOCK:
        for fid in new_ids:
            STAGED_PAGES[fid] = None  # "counting" until the worker records a number
            STAGED_HAS_TEXT[fid] = None
    threading.Thread(target=_count_pages_bg, args=(new_ids,), daemon=True).start()
    return {"files": staged}


@app.get("/api/staged")
def staged_files():
    """The files on the list, for a page that was loaded again, and to fill in what
    takes a while to find out: ``pages``, and ``has_text``, whether a PDF can be searched
    already, so that the page can offer to leave its text alone. Both are ``null`` until
    they are known. Nothing else waits for them: files can be transcribed at once."""
    with _STAGED_PAGES_LOCK:
        return {"files": [
            {"id": id, "name": path.name, "pages": STAGED_PAGES.get(id),
             "has_text": STAGED_HAS_TEXT.get(id)}
            for id, path in list(STAGED.items())
        ]}


@app.delete("/api/staged/{file_id}")
def unstage(file_id: str):
    """Take one file off the list. Its copy is deleted together with the others."""
    STAGED.pop(file_id, None)
    return {"ok": True}


@app.post("/api/clear")
def clear_staged():
    """Take the added files off the list, so that a new batch can begin, and delete
    the copies that no job needs any more. Files that were added by their path are the
    user's own, and stay where they are."""
    FETCHING.stop()
    STAGED.clear()
    with _STAGED_PAGES_LOCK:
        STAGED_PAGES.clear()
        STAGED_HAS_TEXT.clear()
    jobs.drop_uploads()
    return {"ok": True}


class StagePathRequest(BaseModel):
    path: str


@app.post("/api/stage-path")
def stage_path(req: StagePathRequest):
    """Stage files that are already on this machine *by path, without copying
    them*: STAGED points at the originals and the pipeline reads them in place
    (the user's files are never modified). A folder stages the supported files
    directly inside it. This skips both the duplicate disk copy and the HTTP
    upload, so a big local batch is added instantly."""
    raw = (req.path or "").strip().strip('"')
    if not raw:
        raise HTTPException(400, "Choose a folder first.")
    try:
        p = Path(raw).expanduser()
        exists = p.exists()
    except OSError as exc:
        raise HTTPException(400, f"{raw} can't be read: {exc.strerror or exc}")
    if not exists:
        raise HTTPException(404, f"There is nothing at {raw}")

    if p.is_dir():
        candidates = sorted(c for c in p.iterdir() if c.is_file())
    elif p.is_file():
        candidates = [p]
    else:
        raise HTTPException(400, f"{raw} is neither a file nor a folder.")

    staged, skipped = [], 0
    for c in candidates:
        if not is_supported(c.name):
            skipped += 1
            continue
        file_id = uuid.uuid4().hex
        STAGED[file_id] = c  # the original on disk -- read in place, never copied
        staged.append({"id": file_id, "name": c.name, "pages": None})
    if not staged:
        where = "that folder" if p.is_dir() else "that file"
        raise HTTPException(
            400, f"No supported files in {where}. Allowed: {sorted(SUPPORTED_EXT)}"
        )

    new_ids = [s["id"] for s in staged]
    with _STAGED_PAGES_LOCK:
        for fid in new_ids:
            STAGED_PAGES[fid] = None
            STAGED_HAS_TEXT[fid] = None
    threading.Thread(target=_count_pages_bg, args=(new_ids,), daemon=True).start()
    return {"files": staged, "skipped": skipped}


class Fetching:
    """Getting scans from the cloud. They go where uploaded files go, and onto the
    list one by one, so that those that are here can be used if the rest fail."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._from: dict[str, str] = {}  # where each file on the list is from
        self._run = 0  # each one has a number, so that an old one can't go on
        self._state = self._nothing()

    @staticmethod
    def _nothing() -> dict:
        return {"active": False, "done": 0, "files": 0, "bytes": 0, "bytes_done": 0,
                "skipped": 0, "problem": ""}

    def state(self) -> dict:
        with self._lock:
            return dict(self._state)

    def stop(self) -> None:
        with self._lock:
            self._run += 1
            self._state["active"] = False

    def begin(self, address: cloud.Address) -> dict:
        with self._lock:
            if self._state["active"]:
                raise HTTPException(409, "Scans are already on their way.")
            self._run += 1
            run, self._state = self._run, self._nothing() | {"active": True}
        try:
            store = cloud.store(address, load_settings())
            found = store.files(address.path)
            scans = [file for file in found if is_supported(file.name)]
            if not scans:
                raise HTTPException(400, f"There are no scans at {address}")
            here = {self._from.get(id) for id in list(STAGED)}
            new = [file for file in scans if self._name(address, file) not in here]
            size = sum(file.size for file in new)
            if size > shutil.disk_usage(jobs.uploads()).free - 500_000_000:
                raise HTTPException(
                    507, "There isn't enough disk space for these scans. Delete something you "
                    "no longer need, or put fewer of them into one folder.",
                )
        except cloud.CloudTrouble as trouble:
            self.stop()
            raise HTTPException(400, str(trouble)) from trouble
        except BaseException:
            self.stop()
            raise
        with self._lock:
            if run == self._run:
                self._state |= {"files": len(new), "bytes": size, "skipped": len(found) - len(scans)}
        threading.Thread(target=self._work, args=(run, address, store, new), daemon=True).start()
        return self.state()

    @staticmethod
    def _name(address: cloud.Address, file: cloud.Entry) -> str:
        return f"{address.kind} {address.bucket} {file.path}"

    def _work(self, run: int, address, store, files) -> None:
        class Stopped(Exception):
            pass

        before, problem = 0, ""

        def going_on(done: int) -> None:
            with self._lock:
                if run != self._run:
                    raise Stopped
                self._state["bytes_done"] = before + done

        try:
            for file in files:
                file_id = uuid.uuid4().hex
                folder = jobs.uploads() / file_id
                folder.mkdir(parents=True, exist_ok=True)
                name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", file.name)
                try:
                    store.download(file, folder / name, going_on)
                except BaseException:
                    shutil.rmtree(folder, ignore_errors=True)
                    raise
                with self._lock:
                    if run != self._run:
                        shutil.rmtree(folder, ignore_errors=True)
                        return
                    with _STAGED_PAGES_LOCK:
                        STAGED_PAGES[file_id] = STAGED_HAS_TEXT[file_id] = None
                    STAGED[file_id] = folder / name
                    self._from[file_id] = self._name(address, file)
                    self._state["done"] += 1
                before += file.size
                _count_pages_bg([file_id])
        except Stopped:
            return
        except cloud.CloudTrouble as trouble:
            problem = str(trouble)
        except OSError as exc:
            problem = "There is no space left on the disk." if exc.errno == errno.ENOSPC else str(exc)
        except Exception as exc:
            logging.getLogger(__name__).exception("Getting the scans came to an end")
            problem = str(exc) or type(exc).__name__
        with self._lock:
            if run == self._run:
                self._state |= {"active": False, "problem": problem}


FETCHING = Fetching()


@app.post("/api/stage-from")
def stage_from():
    """Add the scans from the place that is set in Advanced settings. Those of this
    computer are on the list at once, and those from the cloud arrive one by one."""
    place = load_settings().scans_from
    try:
        address = cloud.parse(place)
    except cloud.CloudTrouble as trouble:
        raise HTTPException(400, str(trouble)) from trouble
    if address is None:
        return stage_path(StagePathRequest(path=place)) | {"fetching": None}
    return {"files": [], "skipped": 0, "fetching": FETCHING.begin(address)}


@app.get("/api/fetching")
def fetching():
    return FETCHING.state()


@app.delete("/api/fetching")
def stop_fetching():
    FETCHING.stop()
    return FETCHING.state()


def _drive_roots() -> list[dict]:
    """Top-level starting points for the folder browser: existing drive letters
    on Windows (C:\\, D:\\, …), or '/' on POSIX. Lets the picker jump between
    drives, which have no common parent to walk up to."""
    if os.name == "nt":
        roots = []
        for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            d = f"{letter}:\\"
            if os.path.exists(d):
                roots.append({"name": d, "path": d})
        return roots or [{"name": "C:\\", "path": "C:\\"}]
    return [{"name": "/", "path": "/"}]


@app.get("/api/browse")
def browse(path: str | None = None):
    """List the sub-folders of a directory on *this computer* so the UI can offer
    a folder picker (CursBreaker runs locally, so this browses the user's own
    machine -- the same files the 'add from path' flow reads in place).

    Returns the resolved folder, its parent (for an 'up' button), the immediate
    sub-folders, the drive roots to jump to, and a count of supported files in
    the folder so the user can confirm they've found the right one. Defaults to
    the home directory when no path is given; a file path browses its parent."""
    try:
        base = (Path(path).expanduser() if path else Path.home()).resolve()
    except (OSError, RuntimeError, ValueError):
        raise HTTPException(400, f"{path} isn't the name of a folder.")
    if not base.exists():
        raise HTTPException(404, f"There is no folder {path}")
    if not base.is_dir():
        base = base.parent  # a file -> browse the folder that holds it

    try:
        entries = sorted(base.iterdir(), key=lambda p: p.name.lower())
    except PermissionError:
        raise HTTPException(403, "Permission denied for that folder.")
    except OSError as exc:
        raise HTTPException(400, f"Can't read that folder: {exc.strerror or exc}")

    dirs, supported = [], 0
    for e in entries:
        try:
            if e.name.startswith("."):
                continue  # hide dot-folders (.git, .cache, …) to cut clutter
            if e.is_dir():
                dirs.append({"name": e.name, "path": str(e)})
            elif e.is_file() and is_supported(e.name):
                supported += 1
        except OSError:
            pass  # unreadable entry -> skip it, keep listing the rest

    parent = str(base.parent) if base.parent != base else None
    return {
        "path": str(base),
        "parent": parent,
        "dirs": dirs,
        "supported_files": supported,
        "roots": _drive_roots(),
    }


# --------------------------------------------------------------------------- #
# Reading
# --------------------------------------------------------------------------- #
class EstimateRequest(BaseModel):
    file_ids: list[str]


class ProcessRequest(EstimateRequest):
    # Batch-wide: for input PDFs that already carry a searchable text layer, keep
    # the original's layer and skip adding ours (pass the original through). Only
    # affects those files; others still get the overlay.
    skip_existing_text_overlay: bool = False


def _staged(file_ids: list[str]) -> list[Path]:
    paths = [STAGED[i] for i in file_ids if i in STAGED]
    if not paths:
        raise HTTPException(400, "Add some files first.")
    return paths


@app.post("/api/estimate")
def estimate(req: EstimateRequest):
    """Roughly what it will cost to read these files. Worked out on this computer, so
    it needs neither a key nor a connection."""
    return estimate_usage(_staged(req.file_ids), load_settings())


@app.post("/api/process")
def process(req: ProcessRequest):
    paths = _staged(req.file_ids)
    settings = load_settings()
    # Print is read on this computer, and a person's own text not at all.
    if settings.content_type == "handwriting" and not is_ready(settings):
        raise HTTPException(
            400, "Sign in to ChatGPT first, in step 2." if on_plan(settings) else
            f"There is no key for {provider_info(settings.provider).label} yet. Paste one in "
            "step 2.",
        )
    job = jobs.new_job(
        paths, settings, outputs=settings.outputs,
        skip_text_overlay=req.skip_existing_text_overlay,
    )
    return {"job_id": job.id}


@app.post("/api/open")
def open_finished(files: list[UploadFile] = File(...)):
    """Open scans together with the hOCR files made from them, to correct what was
    transcribed earlier. No AI service is involved, so it needs no key and costs
    nothing. A scan and its hOCR file belong together by name; files without their
    other half are left out, and reported."""
    folder = jobs.uploads() / uuid.uuid4().hex
    folder.mkdir(parents=True, exist_ok=True)
    scans: dict[str, Path] = {}
    texts: dict[str, Path] = {}
    for f in files:
        name = Path(f.filename or "")
        if name.suffix.lower() == ".hocr":
            texts[name.stem.lower()] = _save_upload(f, folder)
        elif is_supported(name):
            # Given both a scan and the PDF made from it, the scan is the original.
            if name.stem.lower() not in scans or name.suffix.lower() != ".pdf":
                scans[name.stem.lower()] = _save_upload(f, folder)
    both = sorted(scans.keys() & texts.keys())
    try:
        for stem in both:
            read_hocr(texts[stem].read_bytes())
    except ValueError as exc:
        shutil.rmtree(folder, ignore_errors=True)
        raise HTTPException(400, f"{texts[stem].name} can't be opened: {exc}.") from exc
    if not both:
        shutil.rmtree(folder, ignore_errors=True)
        raise HTTPException(
            400, "Choose each scan together with its .hocr file. The two must have the "
            "same name, like letter.tif and letter.hocr.",
        )
    alone = [{**scans, **texts}[stem].name for stem in sorted(scans.keys() ^ texts.keys())]
    settings = load_settings()
    settings.content_type = "handwriting"  # whatever is set for the next scans
    job = jobs.new_job(
        [scans[stem] for stem in both], settings, outputs=settings.outputs,
        texts={scans[stem]: texts[stem] for stem in both},
    )
    return {"job_id": job.id, "left_out": alone}


# --------------------------------------------------------------------------- #
# Jobs
# --------------------------------------------------------------------------- #
def _job(job_id: str) -> jobs.Job:
    job = jobs.JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "This batch isn't there any more.")
    return job


@app.get("/api/jobs")
def list_jobs():
    """Every batch that is kept, the latest first, so that one can be gone on with."""
    jobs.workspace()
    return {"jobs": [job.summary() for job in reversed(list(jobs.JOBS.values()))]}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    return _job(job_id).public()


@app.post("/api/jobs/{job_id}/stop")
def stop_job(job_id: str):
    """Read no more. An answer that is on its way can't be called off, so it can take
    a moment until the status says ``stopped``. What was read is kept."""
    job = _job(job_id)
    job.stop()
    return job.public()


@app.post("/api/jobs/{job_id}/try-again")
def try_again(job_id: str):
    """Go on with a job that is waiting, with the settings as they are now."""
    job = _job(job_id)
    job.try_again()
    return job.public()


@app.post("/api/jobs/{job_id}/continue")
def continue_job(job_id: str):
    """Read what is left of a job that was stopped or interrupted, and try the pages
    again that couldn't be read."""
    job = _job(job_id)
    job.start()
    return job.public()


@app.post("/api/jobs/{job_id}/save")
def save_job_results(job_id: str):
    """Put what has changed into the person's folder, when they close the correction
    screen or have made room on the disk."""
    job = _job(job_id)
    job.save_results()
    return job.public()


@app.post("/api/jobs/{job_id}/open-folder")
def open_folder(job_id: str):
    job = _job(job_id)
    if "://" in job.results_folder:
        raise HTTPException(400, "This folder is in the cloud. Open it in your browser.")
    folder = Path(job.results_folder or "-")
    if not folder.is_dir():
        raise HTTPException(404, "The folder isn't there any more.")
    try:
        results.show(folder)
    except OSError as exc:
        raise HTTPException(500, f"The folder can't be opened from here. It is {folder}") from exc
    return {"ok": True}


@app.delete("/api/jobs/{job_id}")
def remove_job(job_id: str):
    """Take a batch off the list. The person keeps what is in their own folder."""
    job = _job(job_id)
    if job.busy:
        raise HTTPException(409, "This batch is being read. Stop it first.")
    if job.unsaved:
        job.save_results()
    if job.unsaved:
        raise HTTPException(
            409, f"Your corrections couldn't be put into your folder. {job.results_problem}"
        )
    jobs.forget(job)
    return {"ok": True}


# --------------------------------------------------------------------------- #
# Downloads
# --------------------------------------------------------------------------- #
def _safe_output(job_id: str, name: str) -> Path:
    job = _job(job_id)
    if "/" in name or "\\" in name or ".." in name:
        raise HTTPException(400, "Invalid file name.")
    path = job.folder / name
    if not path.is_file():
        raise HTTPException(404, "File not found.")
    return path


@app.get("/api/download/{job_id}/{name}")
def download(job_id: str, name: str, probe: bool = False):
    """One output file, with any corrections in it. ``?probe=1`` only gets it
    ready, so the page can show a problem instead of navigating to it."""
    path = _safe_output(job_id, name)
    job = _job(job_id)
    for file in job.files:
        _bring_up_to_date(job, file, [k for k, output in file.names.items() if output == name])
    return {"ok": True} if probe else FileResponse(path, filename=name)


def _bring_up_to_date(job: jobs.Job, file: jobs.JobFile, kinds) -> None:
    try:
        job.bring_up_to_date(file, kinds)
    except Exception as exc:
        if getattr(exc, "errno", None) == errno.ENOSPC:
            raise HTTPException(
                507, "There is no space left on the disk to write the corrected file. "
                "Free up space, then try again.",
            ) from exc
        raise HTTPException(500, f"Couldn't write the corrected file: {exc}") from exc


# Friendly download-type names -> the filename suffixes they map to on disk, for
# the type-filtered zip (e.g. ?types=hocr,txt). Lets a user grab just the hOCR of
# a 160-page book instead of the whole archive. Page images aren't here: they're
# internal scaffolding (correction screen + PDF), never part of a download.
_TYPE_SUFFIXES = {
    "hocr": (".hocr",),
    "alto": (".alto.xml",),
    "pdf": (".pdf",),
    "txt": (".txt",),
    "html": (".html",),
}
# Every downloadable document suffix -- the default archive (no ?types) is all of
# these, so a zip never sweeps in the page-image PNGs sitting alongside them.
_DOC_SUFFIXES = tuple(suf for sufs in _TYPE_SUFFIXES.values() for suf in sufs)


def _human_size(num: float) -> str:
    """Bytes as a short human string, for the disk-space messages."""
    for unit in ("B", "KB", "MB", "GB"):
        if num < 1024:
            return f"{num:.0f} {unit}" if unit == "B" else f"{num:.1f} {unit}"
        num /= 1024
    return f"{num:.1f} TB"


@app.get("/api/download/{job_id}.zip")
def download_zip(job_id: str, types: str | None = None, probe: bool = False):
    """Download a job's document outputs as a zip. ``?types=hocr,txt`` restricts
    the archive to those types; omit it for every document type. Page images are
    never included (internal scaffolding, not a deliverable).

    The zip is built to a temp file and streamed -- never held whole in memory --
    but building it needs free disk for the whole archive. A 243-page PDF's zip is
    large, so on a full disk that write used to fail silently (or 500 mid-build),
    which read as a crash. We now check free space first and return a clear 507;
    ``?probe=1`` runs that check (and the file selection) without downloading, so
    the browser can warn before it ever starts. The per-file links stream straight
    from disk and need no extra space, so the message points there as the way out."""
    job = _job(job_id)
    out_dir = job.folder

    selected = None
    suffixes = _DOC_SUFFIXES  # default ("everything") = all document types, no images
    if types is not None and types.strip():
        selected = [t for t in (s.strip().lower() for s in types.split(",")) if t in _TYPE_SUFFIXES]
        if not selected:
            raise HTTPException(400, "Unrecognized download type(s).")
        suffixes = tuple(suf for t in selected for suf in _TYPE_SUFFIXES[t])

    kinds = set(selected or _TYPE_SUFFIXES)
    for file in job.files:
        _bring_up_to_date(job, file, kinds & set(file.names))
    files = [
        f for f in sorted(out_dir.iterdir())
        if f.is_file() and f.name.endswith(suffixes)
    ]
    if not files:
        raise HTTPException(404, "No matching files to download.")

    # Building the zip needs room for the whole archive next to the outputs
    # (already-compressed PDFs/PNGs don't shrink, so ~the summed size). Check up
    # front so a full disk gets a clear message, not a silent or mid-write failure.
    total = sum(f.stat().st_size for f in files)
    needed = int(total * 1.02) + 8 * 1024 * 1024  # +2% zip overhead, +8 MB slack
    try:
        free = shutil.disk_usage(out_dir).free
    except OSError:
        free = needed  # can't measure -> don't block; the build still guards ENOSPC
    if free < needed:
        raise HTTPException(
            507,
            f"Not enough free disk space to build this download (it needs about "
            f"{_human_size(total)}, but only {_human_size(free)} is free). Free up "
            f"space and try again — or use the per-file download links below, which "
            f"stream straight from disk and need no extra space.",
        )
    if probe:
        return {"ok": True}

    tmp_path: Path | None = None
    try:
        tmp = tempfile.NamedTemporaryFile(
            prefix="cursbreaker_zip_", suffix=".zip", dir=str(out_dir), delete=False
        )
        tmp.close()
        tmp_path = Path(tmp.name)
        with zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in files:
                zf.write(f, f.name)
    except OSError as exc:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        if exc.errno == errno.ENOSPC:  # disk filled despite the check (a race)
            raise HTTPException(
                507,
                "Ran out of disk space while building the download. Free up space "
                "and try again, or use the per-file download links below.",
            ) from exc
        raise
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return FileResponse(
        tmp_path,
        media_type="application/zip",
        filename=f"{job.name}.zip",
        background=BackgroundTask(tmp_path.unlink, missing_ok=True),
    )


# --------------------------------------------------------------------------- #
# Corrections
# --------------------------------------------------------------------------- #
def _job_with_page(job_id: str, name: str) -> jobs.Job:
    job = _job(job_id)
    if not job.file_with(name):
        raise HTTPException(404, "Unknown page.")
    return job


@app.get("/api/pages/{job_id}/{name}")
def get_page(job_id: str, name: str):
    """One page's lines, for the correction screen."""
    job = _job_with_page(job_id, name)
    return _page(job, job.page(name))


def _page(job: jobs.Job, page) -> dict:
    return {**page_view(page), "other": job.other_text(page)}


_SCREEN_SIZE = 2400  # longest side, in pixels: sharp when zoomed, quick to load


@app.get("/api/pages/{job_id}/{name}/image")
def get_page_image(job_id: str, name: str):
    """The scan the correction screen shows beside those lines."""
    with Image.open(_job_with_page(job_id, name).folder / name) as im:
        im = im.convert("RGB")
        im.thumbnail((_SCREEN_SIZE, _SCREEN_SIZE))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=88)
    return Response(
        buf.getvalue(), media_type="image/jpeg",
        headers={"Cache-Control": "private, max-age=86400"},
    )


@app.put("/api/pages/{job_id}/{name}")
def save_page_edits(job_id: str, name: str, edit: PageEdit):
    """Save a person's corrections to one page."""
    return _changed(
        job_id, name,
        lambda job: job.change_page(name, lambda page, image: apply_edits(page, image, edit.lines)),
    )


@app.get("/api/pages/{job_id}/{name}/again")
def about_reading_again(job_id: str, name: str):
    """What it takes to read a page once more, with a stronger model."""
    job = _job_with_page(job_id, name)
    settings, models = job.models_to_read_again(name)
    settings.chosen_models = {settings.provider: models[0]}
    others = [pricing_for(model) for model in models[1:]]
    read_by = job.page(name).read_by
    return {
        **estimate_usage([job.folder / name], settings),
        "ready": is_ready(settings),
        "again": bool(read_by),
        "stronger": bool(read_by) and models[0] != read_by,
        # Who reads it if the key is one of Google's free ones, which it can't tell.
        "or_free": next((m.label for m in others if m and m.free), ""),
    }


@app.post("/api/pages/{job_id}/{name}/again")
def read_again(job_id: str, name: str):
    """Read a page once more. Answers when it is done, which can take a minute."""
    try:
        return _changed(job_id, name, lambda job: job.read_again(name))
    except Trouble as exc:
        raise HTTPException(502, str(exc)) from exc


class OwnText(BaseModel):
    text: str


@app.put("/api/pages/{job_id}/{name}/text")
def type_text(job_id: str, name: str, own: OwnText):
    """Give a page a text that the person has typed or pasted."""
    if not own.text.strip():
        raise HTTPException(400, "Type or paste the text of this page first.")
    return _changed(job_id, name, lambda job: job.type_text(name, own.text))


@app.post("/api/pages/{job_id}/{name}/other")
def switch_text(job_id: str, name: str):
    """Go back to the text a page had before, or to the newer one again."""
    return _changed(job_id, name, lambda job: job.switch_text(name))


@app.get("/api/question")
def question():
    """What to ask a chat in the browser, for a person who has it read a page there and
    brings back the answer."""
    return {"text": PROMPT_TRANSCRIBE}


def _changed(job_id: str, name: str, change) -> dict:
    """A page after ``change(job)``, for the correction screen."""
    job = _job_with_page(job_id, name)
    try:
        return _page(job, change(job))
    except jobs.InWork as exc:
        raise HTTPException(409, str(exc)) from exc
    except OSError as exc:
        if exc.errno == errno.ENOSPC:
            raise HTTPException(
                507, "Not saved: there is no space left on the disk. Free up space, then try again."
            ) from exc
        raise HTTPException(500, f"Not saved: {exc.strerror or exc}") from exc


# --------------------------------------------------------------------------- #
# Browser heartbeat / auto-shutdown
# --------------------------------------------------------------------------- #
@app.post("/api/heartbeat")
def heartbeat(bye: bool = False):
    """The page pings every few seconds while it's open. ``bye=true`` is sent
    via ``navigator.sendBeacon`` on tab close, which pulls the last-seen time
    back so the watchdog fires shortly (unless another tab is still pinging)."""
    global _LAST_PING_AT
    now = time.time()
    if bye:
        _LAST_PING_AT = now - max(0.0, _SHUTDOWN_GRACE - _BYE_GRACE)
    else:
        _LAST_PING_AT = now
    return {"ok": True}


# Seconds without a ping before we quit. Closing the tab says "bye", so this only
# matters when that never arrives. It has to be patient: browsers slow a hidden
# tab's timers to one tick a minute, and quitting forgets which files were added.
_SHUTDOWN_GRACE = 180.0
# Seconds after a "bye", in which a page that was only reloaded can ping again.
_BYE_GRACE = 8.0
_SHUTDOWN_POLL = 2.0  # how often the watchdog checks


def _should_shutdown(
    last_ping: float | None,
    grace: float,
    *,
    now: float | None = None,
    jobs_running: bool = False,
) -> bool:
    if jobs_running or last_ping is None:
        return False
    return ((time.time() if now is None else now) - last_ping) > grace


def _quit_process() -> None:
    """Polite shutdown first (uvicorn handles SIGINT gracefully); hard-exit as
    a backstop if uvicorn doesn't pick it up promptly."""
    try:
        signal.raise_signal(signal.SIGINT)
    except Exception:
        pass

    threading.Timer(2.5, lambda: os._exit(0)).start()


def start_autoshutdown(
    grace_seconds: float = _SHUTDOWN_GRACE, poll_seconds: float = _SHUTDOWN_POLL
) -> None:
    """Begin the watchdog thread. Safe to call multiple times (no-op after the
    first call)."""
    global _LAST_PING_AT, _AUTOSHUTDOWN_STARTED, _SHUTDOWN_GRACE, _SHUTDOWN_POLL
    if _AUTOSHUTDOWN_STARTED:
        return
    _AUTOSHUTDOWN_STARTED = True
    _SHUTDOWN_GRACE = grace_seconds
    _SHUTDOWN_POLL = poll_seconds
    # Don't arm the countdown yet -- leave the last-seen time unset until a
    # browser actually pings. Otherwise a failed browser-open (no tab ever
    # connects) would quietly quit the server ~grace seconds after launch, before
    # the user can open the printed URL by hand. _should_shutdown treats None as
    # "stay up", so the server waits indefinitely for the first connection.
    _LAST_PING_AT = None

    def loop():
        global _LAST_PING_AT
        checked_at = time.time()
        while True:
            time.sleep(poll_seconds)
            # If far more time passed than we slept, the computer was asleep, and
            # so was the browser. Don't count that as silence.
            asleep = time.time() - checked_at - poll_seconds
            checked_at = time.time()
            if asleep > 5 and _LAST_PING_AT is not None:
                _LAST_PING_AT += asleep
            if _should_shutdown(
                _LAST_PING_AT, grace_seconds,
                jobs_running=jobs.any_working() or chatgpt_plan.signing_in(),
            ):
                jobs.tidy_up(wait_for_cloud=True)  # it can take a while, so before the clock is ticking
                _quit_process()
                return

    threading.Thread(target=loop, name="cb-autoshutdown", daemon=True).start()


def install_access_log_filter() -> None:
    """Drop heartbeat hits from uvicorn's access log so the CLI stays quiet
    while the browser is just keeping the server alive."""
    import logging

    class _HideHeartbeat(logging.Filter):
        _cursbreaker_heartbeat = True

        def filter(self, record):  # noqa: A003 (logging API name)
            try:
                for arg in (record.args or ()):
                    if isinstance(arg, str) and "/api/heartbeat" in arg:
                        return False
                if "/api/heartbeat" in record.getMessage():
                    return False
            except Exception:
                pass
            return True

    logger = logging.getLogger("uvicorn.access")
    if not any(getattr(f, "_cursbreaker_heartbeat", False) for f in logger.filters):
        logger.addFilter(_HideHeartbeat())


import logging as _logging


class PrettyAccessFormatter(_logging.Formatter):
    """Drop-in replacement for uvicorn's access-log formatter that styles each
    line by HTTP status class, so successful requests don't visually read like
    warnings:

      * 2xx, 3xx -> green, prefixed with ``ok``
      * 4xx       -> yellow, prefixed with ``warn``
      * 5xx       -> red, prefixed with ``err``

    Colors auto-detect a TTY; the standard ``NO_COLOR`` env var disables them.
    Non-access log records (anything that isn't a 5-arg access tuple) fall
    through to the default Formatter so we never break unrelated log lines.
    """

    _RESET = "\x1b[0m"
    _GREEN = "\x1b[32m"
    _YELLOW = "\x1b[33m"
    _RED = "\x1b[31m"

    def __init__(self, *, use_colors=None):
        super().__init__()
        if use_colors is None:
            use_colors = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
        self.use_colors = bool(use_colors)

    def format(self, record):  # noqa: A003 (logging API name)
        args = record.args or ()
        try:
            client_addr, method, full_path, http_version, status_code = args
            status = int(status_code)
        except (ValueError, TypeError):
            return super().format(record)
        if full_path.startswith(chatgpt_plan.CALLBACK):
            full_path = chatgpt_plan.CALLBACK  # the rest is nobody's business

        if 200 <= status < 400:
            color, marker = self._GREEN, " ok "
        elif 400 <= status < 500:
            color, marker = self._YELLOW, "warn"
        else:
            color, marker = self._RED, " err"

        try:
            from http import HTTPStatus

            phrase = HTTPStatus(status).phrase
        except ValueError:
            phrase = ""

        line = (
            f'{marker}     {client_addr} - '
            f'"{method} {full_path} HTTP/{http_version}" '
            f'{status} {phrase}'
        ).rstrip()
        if self.use_colors:
            return f"{color}{line}{self._RESET}"
        return line


# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #
@app.get("/favicon.ico")
def favicon():
    # Drop a favicon.ico into src/cursbreaker/static/ to use a custom one;
    # otherwise reply 204 so browsers stop asking and we don't log a 404.
    f = STATIC_DIR / "favicon.ico"
    if f.is_file():
        return FileResponse(f, media_type="image/x-icon")
    return Response(status_code=204)


@app.get("/", response_class=HTMLResponse)
def index():
    return (STATIC_DIR / "index.html").read_text("utf-8")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
