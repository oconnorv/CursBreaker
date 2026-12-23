"""FastAPI app for the local CursBreaker GUI.

Everything runs on the user's machine and binds to localhost. Uploaded files are
copied into a temp staging area; each processing run writes its outputs to a
per-job temp directory, which is offered back as individual downloads or a zip.
The user's original files are never modified.
"""

from __future__ import annotations

import atexit
import errno
import io
import os
import shutil
import signal
import sys
import tempfile
import threading
import time
import uuid
import zipfile
from pathlib import Path
from typing import Callable
from urllib.parse import quote

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel
from starlette.background import BackgroundTask

from . import __version__
from .config import Settings, load_settings, save_settings
from .providers import PROVIDERS, make_provider, provider_info
from .hocr import read_hocr
from .images import SUPPORTED_EXT, count_content_pages, is_supported, pdf_has_text_layer
from .pipeline import (
    OUTPUT_FORMATS,
    estimate_usage,
    load_page,
    process_batch,
    save_page,
    write_outputs,
    write_whole,
)
from .pricing import (
    CATALOG,
    PRICES_AS_OF,
    PRICING_URL,
    catalog_for,
    cost_for,
    current_rates,
    effective_rates,
    pricing_for,
)
from .review import PageEdit, apply_edits, page_view

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="CursBreaker", version=__version__)

# Staged uploads and per-job outputs live under one temp workspace. Override its
# location with CURSBREAKER_WORK_DIR (e.g. a roomier drive) when the default temp
# dir -- often a small or full C: on Windows -- can't hold a large batch.
_WORK_PARENT = os.environ.get("CURSBREAKER_WORK_DIR") or None  # None -> system temp
if _WORK_PARENT:
    os.makedirs(_WORK_PARENT, exist_ok=True)
_BASE = Path(tempfile.mkdtemp(prefix="cursbreaker_", dir=_WORK_PARENT))
STAGE_DIR = _BASE / "stage"
JOBS_DIR = _BASE / "jobs"
STAGE_DIR.mkdir(parents=True, exist_ok=True)
JOBS_DIR.mkdir(parents=True, exist_ok=True)
# Workspaces of earlier sessions that were brought back at launch.
_RESTORED: list[Path] = []


def _cleanup_workspace() -> None:
    """Remove this session's temp workspace (staged uploads + job outputs). Best
    effort; registered with atexit and run on the hard-exit path, so a normal quit
    doesn't leave gigabytes of copied images behind in temp.

    The exception is corrections nobody has downloaded yet. Those are a person's
    work, so they stay, and the next launch brings them back."""
    for workspace in [_BASE, *_RESTORED]:
        if not any(
            _has_undownloaded_corrections(job) and _is_under(Path(job["out_dir"]), workspace)
            for job in JOBS.values()
        ):
            shutil.rmtree(workspace, ignore_errors=True)


def _oldest_first(paths) -> list[Path]:
    def modified(path: Path) -> float:
        try:
            return path.stat().st_mtime
        except OSError:  # deleted meanwhile
            return 0.0
    return sorted(paths, key=modified)


# In a workspace: where the CursBreaker that uses it answers.
_ADDRESS_FILE = "address"


def _in_use(workspace: Path, is_running: Callable[[str], bool]) -> bool:
    try:
        return is_running((workspace / _ADDRESS_FILE).read_text("utf-8"))
    except OSError:  # left by an older version, which didn't note it
        return False


def sweep_stale_workspaces(
    address: str = "", is_running: Callable[[str], bool] = lambda address: False
) -> None:
    """Delete leftover cursbreaker_* workspaces from earlier runs that exited
    without cleaning up -- e.g. an OS OOM-kill or power loss, where neither atexit
    nor the hard-exit hook gets to run. Best effort and scoped to our own temp
    prefix; the live session's dir is skipped, and so is that of another
    CursBreaker that is still running (on another port). ``address`` is where this
    one answers. A workspace holding corrections that were never downloaded is
    kept, and its jobs are brought back.

    Called once at launch (from __main__), never at import -- so parallel test
    workers, each with their own workspace, never sweep one another."""
    for d in _oldest_first(_BASE.parent.glob("cursbreaker_*")):
        if d == _BASE or not d.is_dir() or _in_use(d, is_running):
            continue
        if _restore_jobs(d):
            _RESTORED.append(d)
            shutil.rmtree(d / "stage", ignore_errors=True)  # the uploads; only jobs matter now
        else:
            shutil.rmtree(d, ignore_errors=True)
    for workspace in [_BASE, *_RESTORED]:
        try:
            (workspace / _ADDRESS_FILE).write_text(address, "utf-8")
        except OSError:
            pass  # a full disk: carry on, the user is told once it matters


atexit.register(_cleanup_workspace)

STAGED: dict[str, Path] = {}
JOBS: dict[str, dict] = {}

# Page counts are computed off the upload request (a slow scan of big multi-frame
# TIFFs/PDFs shouldn't hold staging hostage). ``None`` means "still counting";
# the browser polls /api/staged-pages to fill the numbers in. They're a display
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
@app.get("/api/settings")
def get_settings():
    return load_settings().public_dict()


@app.post("/api/settings")
async def update_settings(payload: dict):
    settings = load_settings()
    fields = type(settings).model_fields
    key_fields = {info.key_field for info in PROVIDERS.values()}
    for key, value in payload.items():
        if key in key_fields:
            if value:  # never blank out a saved key on a no-op save
                setattr(settings, key, value)
        elif key in fields:
            setattr(settings, key, value)
    settings.normalize_content()  # migrate a posted legacy "mixed" value
    settings.sync_models()  # detection (two-pass) always follows the chosen model
    save_settings(settings)
    return settings.public_dict()


@app.delete("/api/settings/api_key")
def clear_api_key(provider: str | None = None):
    """Forget one provider's stored key. Defaults to the active provider, so
    the Settings panel's Clear button needs no argument; an explicit
    ``?provider=`` lets a user drop a key for a service they've switched away
    from. An env-var key is not ours to clear -- ``public_dict`` keeps
    reporting it, with source 'env'."""
    settings = load_settings()
    info = provider_info(provider or settings.provider)
    setattr(settings, info.key_field, "")
    save_settings(settings)
    return settings.public_dict()


@app.get("/api/tesseract")
def tesseract_status():
    """Detailed Tesseract status: which piece (if any) is missing and where we
    looked, so the UI can offer a fix specific to the actual failure."""
    from . import tesseract_client

    st = tesseract_client.status(load_settings(), force=True)
    return {
        "available": st.installed,  # kept for back-compat with older clients
        "languages": st.languages,
        "wrapper_present": st.wrapper_present,
        "binary_found": st.binary_found,
        "cmd_path": st.cmd_path,
        "source": st.source,
        "version": st.version,
        "error": st.error,
        "install_hint": st.install_hint,
        "managed_dir": st.managed_dir,
    }


@app.get("/api/key-status")
def key_status():
    """Cheap, generation-free check that the active provider's stored key still
    works, so a revoked/expired key surfaces in Settings before a transcription
    fails. Every provider's probe uses its free list-models endpoint, so this
    costs no tokens or quota."""
    from .providers import check_api_key

    st = check_api_key(load_settings())
    return {"state": st.state, "message": st.message, "provider": st.provider}


@app.get("/api/providers")
def list_providers():
    """The services a user can choose between, with everything the Settings
    panel needs to render one: where to get a key, which environment variables
    override it, and the caveats that differ by provider (whether a cost
    estimate is possible at all, and whether models come from our price list or
    from the user's own key)."""
    return {
        "providers": [
            {
                "id": info.id,
                "label": info.label,
                "short_label": info.short_label,
                # Which Settings field POST /api/settings writes this key to,
                # so the browser never has to hardcode the mapping.
                "key_field": info.key_field,
                "console_url": info.console_url,
                "pricing_url": info.pricing_url,
                "env_vars": list(info.env_vars),
                "counts_input_tokens": info.counts_input_tokens,
                "notes": info.notes,
            }
            for info in PROVIDERS.values()
        ],
        "default": load_settings().provider,
    }


@app.get("/api/models")
def list_models(provider: str | None = None):
    """The curated model catalog for one provider (default: the active one),
    with published prices, for the dropdown + automatic cost estimate.

    A fixed list per provider (not the key's live models) so the selectable
    models and their prices stay in lockstep."""
    settings = load_settings()
    info = provider_info(provider or settings.provider)
    def _entry(m):
        # Rates resolved for today: an entry may carry an announced future
        # price, and the UI must quote the one actually in force.
        in_rate, out_rate = current_rates(m)
        return {
            "id": m.model,
            "label": m.label,
            "provider": m.provider,
            "input_per_mtok": in_rate,
            "output_per_mtok": out_rate,
            "tier_threshold": m.tier_threshold,
            "input_per_mtok_high": m.input_per_mtok_high,
            "output_per_mtok_high": m.output_per_mtok_high,
        }

    return {
        "provider": info.id,
        "models": [_entry(m) for m in catalog_for(info.id)],
        "prices_as_of": PRICES_AS_OF,
        "pricing_url": info.pricing_url,
    }


# --------------------------------------------------------------------------- #
# Upload / process / status
# --------------------------------------------------------------------------- #
def _page_count(path: Path) -> int:
    return count_content_pages(path)


def _count_pages_bg(file_ids: list[str]) -> None:
    """Fill in page counts (and the existing-text-layer flag) for just-staged
    files, off the request thread. Recorded one at a time so the browser's poll
    sees them appear incrementally rather than all-or-nothing at the end of a big
    batch."""
    for fid in file_ids:
        path = STAGED.get(fid)
        n = _page_count(path) if path is not None else None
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
                "Ran out of disk space while staging uploads. Free up space on "
                "the drive holding the temp folder — or set CURSBREAKER_WORK_DIR "
                "to a drive with more room — then try again.",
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
    background worker fills counts in, and the browser polls /api/staged-pages.
    """
    staged = []
    for f in files:
        if not is_supported(f.filename or ""):
            continue
        file_id = uuid.uuid4().hex
        # Stage in a per-upload subdir so the UUID never leaks into output names.
        sub = STAGE_DIR / file_id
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


@app.get("/api/staged-pages")
def staged_pages():
    """Current page counts for staged files: ``{id: int}`` once known, ``null``
    while a file is still being counted. The browser polls this after an upload
    to fill the staged list's page pills in, without ever blocking the upload (or
    Transcribe/Estimate, which work the moment files are staged) on the scan.

    ``text_layers`` reports, per file, whether it already carries a searchable
    text layer (``null`` while still scanning) so the UI can offer to skip our
    overlay for a batch that's already searchable."""
    with _STAGED_PAGES_LOCK:
        return {"pages": dict(STAGED_PAGES), "text_layers": dict(STAGED_HAS_TEXT)}


def _is_under(path: Path, base: Path) -> bool:
    """True if ``path`` lives inside ``base`` -- used to tell our own staged
    upload *copies* (safe to delete) apart from files staged by path (the user's
    originals, read in place and never ours to remove)."""
    try:
        return Path(path).resolve().is_relative_to(Path(base).resolve())
    except (OSError, ValueError):
        return False


def _tree_bytes(path: Path) -> int:
    """Total size of the files under ``path`` (0 if it's already gone). Best
    effort, only to report how much disk a clear frees."""
    total = 0
    try:
        for p in Path(path).rglob("*"):
            try:
                if p.is_file():
                    total += p.stat().st_size
            except OSError:
                pass
    except OSError:
        pass
    return total


@app.post("/api/clear")
def clear_batch():
    """Clear the current batch so a fresh one can start: drop every staged file
    and finished-job output, and free the disk they held under the workspace.

    Files staged by *path* (the user's own originals, read in place) are only
    unstaged -- never deleted; we remove only copies we made (uploads) and
    outputs we generated. Refuses while a job is still running so we never pull
    the workspace out from under the worker."""
    if any(j.get("status") == "running" for j in JOBS.values()):
        raise HTTPException(409, "A job is still running — cancel it first, then clear.")

    files_cleared = len(STAGED)
    jobs_cleared = len(JOBS)
    freed = 0

    # Staged uploads each live in their own STAGE_DIR/<id>/ subdir; delete those.
    # Path-staged originals sit outside STAGE_DIR and are left on disk untouched.
    for path in list(STAGED.values()):
        if _is_under(Path(path), STAGE_DIR):
            sub = Path(path).parent
            freed += _tree_bytes(sub)
            shutil.rmtree(sub, ignore_errors=True)
    STAGED.clear()
    with _STAGED_PAGES_LOCK:
        STAGED_PAGES.clear()
        STAGED_HAS_TEXT.clear()

    # Generated outputs: one dir per job.
    for job in list(JOBS.values()):
        out = job.get("out_dir")
        if out:
            freed += _tree_bytes(Path(out))
            shutil.rmtree(out, ignore_errors=True)
    JOBS.clear()

    return {
        "files_cleared": files_cleared,
        "jobs_cleared": jobs_cleared,
        "freed_bytes": freed,
    }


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
        raise HTTPException(400, "Enter a file or folder path.")
    try:
        p = Path(raw).expanduser()
        exists = p.exists()
    except OSError as exc:
        raise HTTPException(400, f"That path can't be read: {exc.strerror or exc}")
    if not exists:
        raise HTTPException(404, f"Path not found: {raw}")

    if p.is_dir():
        candidates = sorted(c for c in p.iterdir() if c.is_file())
    elif p.is_file():
        candidates = [p]
    else:
        raise HTTPException(400, "That path is neither a file nor a folder.")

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
        raise HTTPException(400, "That path can't be read.")
    if not base.exists():
        raise HTTPException(404, f"Path not found: {path}")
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


class ProcessRequest(BaseModel):
    file_ids: list[str]
    mode: str | None = None
    # Output kinds to write (subset of pipeline.OUTPUT_FORMATS). Empty/omitted
    # means "create everything", so leaving the picker untouched is unchanged.
    outputs: list[str] | None = None
    # Batch-wide: for input PDFs that already carry a searchable text layer, keep
    # the original's layer and skip adding ours (pass the original through). Only
    # affects those files; others still get the overlay.
    skip_existing_text_overlay: bool = False


class EstimateRequest(BaseModel):
    file_ids: list[str]
    mode: str | None = None


@app.post("/api/estimate")
def estimate(req: EstimateRequest):
    """Free pre-flight estimate of the tokens, and the rough dollars, a run will
    cost -- before any transcription happens. Uses the service's no-charge
    token count for input; output is a labelled assumption, and the cost is
    derived automatically from the selected model's published price."""
    paths = [STAGED[i] for i in req.file_ids if i in STAGED]
    if not paths:
        raise HTTPException(400, "No staged files to estimate.")

    settings = load_settings()
    if req.mode in ("one_pass", "two_pass"):
        settings.mode = req.mode

    content = (settings.content_type or "handwriting").lower()
    # Printed-only runs locally (Tesseract) with no API call -> no token cost.
    if content == "text":
        return {
            "billable": False,
            "reason": "Printed-only mode",
            "files": len(paths),
            "input": 0,
            "output_low": 0,
            "output_high": 0,
            "total_low": 0,
            "total_high": 0,
            "calls": 0,
            "cost_low": None,
            "cost_high": None,
        }

    if not settings.resolved_api_key():
        raise HTTPException(
            400,
            f"No {provider_info(settings.provider).label} API key set. Add one "
            "in Settings to estimate cost.",
        )

    try:
        provider = make_provider(settings)
        data = estimate_usage(paths, provider, settings)
    except Exception as exc:
        raise HTTPException(502, f"Couldn't estimate right now: {exc}")
    data["billable"] = True
    return data


@app.post("/api/process")
def process(req: ProcessRequest):
    paths = [STAGED[i] for i in req.file_ids if i in STAGED]
    if not paths:
        raise HTTPException(400, "No staged files to process.")

    settings = load_settings()
    if req.mode in ("one_pass", "two_pass"):
        settings.mode = req.mode
    # Printed-only pages are read by Tesseract on this computer, without a key.
    if settings.content_type != "text" and not settings.resolved_api_key():
        raise HTTPException(
            400,
            f"No {provider_info(settings.provider).label} API key set. Add one "
            "in Settings.",
        )

    # Keep only recognized output kinds; empty (nothing picked, or all unknown)
    # falls through to "create everything" in the pipeline.
    outputs = [o for o in (req.outputs or []) if o in OUTPUT_FORMATS]
    return _start_job(
        paths, settings, outputs, skip_text_overlay=req.skip_existing_text_overlay
    )


@app.post("/api/open")
def open_finished(files: list[UploadFile] = File(...)):
    """Open scans together with the hOCR files made from them, to correct what was
    transcribed earlier. No AI service is involved, so it needs no key and costs
    nothing. A scan and its hOCR file belong together by name; files without their
    other half are left out, and reported."""
    folder = STAGE_DIR / uuid.uuid4().hex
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
    finished = {}
    try:
        for stem in scans.keys() & texts.keys():
            finished[scans[stem]] = read_hocr(texts[stem].read_bytes())
    except ValueError as exc:
        shutil.rmtree(folder, ignore_errors=True)
        raise HTTPException(400, f"{texts[stem].name} can't be opened: {exc}.") from exc
    if not finished:
        shutil.rmtree(folder, ignore_errors=True)
        raise HTTPException(
            400, "Choose each scan together with its .hocr file. The two must have the "
            "same name, like letter.tif and letter.hocr.",
        )
    alone = [{**scans, **texts}[stem].name for stem in sorted(scans.keys() ^ texts.keys())]
    return {**_start_job(sorted(finished), load_settings(), finished=finished), "left_out": alone}


def _start_job(paths, settings: Settings, outputs=None, **options) -> dict:
    job_id = uuid.uuid4().hex
    out_dir = JOBS_DIR / job_id
    out_dir.mkdir(parents=True, exist_ok=True)
    JOBS[job_id] = _new_job(out_dir, settings, len(paths))
    threading.Thread(
        target=_run_job,
        args=(job_id, paths, settings, out_dir, outputs),
        kwargs=options,
        daemon=True,
    ).start()
    return {"job_id": job_id}


def _new_job(out_dir: Path, settings: Settings, total: int) -> dict:
    # The model is captured at job start so the live cost figure stays anchored
    # to the model actually used, even if the user switches models mid-run.
    model = settings.transcription_model
    return {
        "status": "running",
        "done": 0,                 # legacy file counters (kept for back-compat)
        "total": total,
        "current": "",             # latest step message
        "stage": "",               # latest step's machine tag
        "log": [],                 # append-only activity log (capped)
        "log_total": 0,            # lines ever emitted; lets the UI append past the cap
        "done_units": 0,           # pages completed across the whole job (bar)
        "total_units": 0,          # total pages across the whole job (bar)
        "results": [],
        "out_dir": str(out_dir),
        "error": None,
        "model": model,
        "tokens": _usage_to_dict(None, model),  # zeros until the provider exists
        "paused": False,           # true while the worker is blocked on a full disk
        "pause_reason": None,      # message shown in the disk-full banner
        "_cancel": False,          # private flag flipped by /api/jobs/{id}/cancel
        "_resume": threading.Event(),  # released by /api/jobs/{id}/resume or /end
        "_resume_action": None,    # "resume" | "end" -- read by the worker on wake
        "_settings": settings,     # as they were for this run, to write outputs again
        "_files": [],              # a FinishedFile per file that can be corrected
        "_lock": threading.Lock(),  # one correction or rewrite at a time
    }


_LOG_CAP = 500  # keep the most recent N activity-log lines (bounds memory + JSON)


def _append_log(job: dict, message: str, cap: int = _LOG_CAP) -> None:
    """Append a line to the job's activity log, keeping only the most recent
    ``cap`` entries in memory while tracking ``log_total`` -- the running count of
    every line ever emitted. The browser appends against that total, so the log
    keeps flowing even after old lines are trimmed. (Using the stored list's
    length as the cursor froze the log the moment that length plateaued at the
    cap -- about file 83 of 160 at ~6 lines/file.)"""
    log = job["log"]
    log.append(message)
    if len(log) > cap:
        del log[: len(log) - cap]
    job["log_total"] = job.get("log_total", 0) + 1


def _run_job(
    job_id, paths, settings, out_dir, outputs=None, *, skip_text_overlay=False, finished=None
):
    job = JOBS[job_id]
    try:
        local = finished or settings.content_type == "text"
        provider = None if local else make_provider(settings)
        # Expose the provider so a status poll can read its running token total
        # live (per page, as each call returns), not just at file boundaries.
        job["_provider"] = provider

        # Page count up front (cheap; same function /api/upload uses) so the bar
        # is page-driven and actually fills. count_content_pages already returns
        # 1 on any read error, so the sum is always >= the file count. Keep the
        # per-file counts too: process_batch reconciles the page counter to this
        # budget at each file boundary, so a file that errors or under-renders
        # can't strand the bar below 100% partway through a big batch.
        unit_counts = [count_content_pages(p) for p in paths]
        total_units = sum(unit_counts)
        job["total_units"] = total_units

        # The worker thread writes these scalar keys and appends to job["log"];
        # the request thread reads them in _public_job. Simple int/str writes and
        # list.append are atomic under the GIL, and no keys are added after the
        # job dict is created, so no lock is needed.
        def report(ev):
            job["current"] = ev.message
            job["stage"] = ev.stage
            job["done_units"] = ev.units_done
            job["total_units"] = ev.units_total or job["total_units"]
            job["done"], job["total"] = ev.file_index, ev.file_total
            _append_log(job, ev.message)

        def on_disk_full():
            """Block the worker on a full disk -- no more files, no more API calls --
            until the browser hits /resume (space freed -> retry) or /end (stop and
            keep what's saved). The job stays ``running`` so the page keeps polling
            and shows the banner."""
            ev = job["_resume"]
            ev.clear()
            job["_resume_action"] = None
            job["pause_reason"] = (
                "No space left on the disk. Free up space, then Resume to "
                "continue — or Stop to finish with the files already saved."
            )
            job["paused"] = True  # set last: the banner shows only once we're parked
            # Wake on the event; poll _cancel too so a shutdown/cancel still frees us.
            while not ev.wait(timeout=1.0):
                if job.get("_cancel"):
                    break
            job["paused"] = False
            job["pause_reason"] = None
            return "resume" if job.get("_resume_action") == "resume" else "end"

        try:
            results = process_batch(
                paths, provider, settings, out_dir, report, units_total=total_units,
                unit_counts=unit_counts,
                should_cancel=lambda: bool(job.get("_cancel")),
                on_disk_full=on_disk_full,
                outputs=outputs,
                skip_text_overlay=skip_text_overlay,
                finished=finished,
            )
        finally:
            for scan in finished or ():  # our own copy, and the outputs hold it now
                shutil.rmtree(scan.parent, ignore_errors=True)
        job["results"] = [
            {
                "source_name": r.source_name,
                "n_pages": r.n_pages,
                "n_lines": r.n_lines,
                "txt": _url(job_id, r.txt_name),
                "hocr": _url(job_id, r.hocr_name),
                "alto": _url(job_id, r.alto_name),
                "pdf": _url(job_id, r.pdf_name),
                # Pages open in the correction screen. They have no download URL
                # (derivative images aren't a deliverable).
                "pages": [
                    {"name": n, "url": f"/api/pages/{job_id}/{quote(n)}", **progress}
                    for n, progress in zip(r.image_names, r.progress)
                ],
                "undownloaded": False,  # corrected since it was last downloaded
                "error": r.error,
                "tokens": _usage_to_dict(r.token_usage, _priced_model(job)),
            }
            for r in results
        ]
        job["_files"] = [
            FinishedFile(
                result=i, stem=r.stem, pages=r.image_names, names=r.names,
                ocr_system=r.ocr_system, keeps_own_text=r.keeps_own_text,
            )
            for i, r in enumerate(results) if r.error is None
        ]
        job["tokens"] = _usage_to_dict(getattr(provider, "usage", None), _priced_model(job))
        # Completed files (if any) are kept and downloadable in every stop case.
        # "stopped" (user ended at a disk-full pause) is distinct from a manual
        # "cancelled" so the UI can explain what happened.
        if job.get("stage") == "stopped":
            job["status"] = "stopped"
        elif job.get("_cancel"):
            job["status"] = "cancelled"
        else:
            job["status"] = "done"
    except Exception as exc:
        job["status"] = "error"
        job["error"] = str(exc)


def _usage_to_dict(usage, model=None) -> dict:
    """Serialize a ``TokenUsage`` (or None -> zeros) for the browser. The dollar
    cost is derived automatically from the selected model's published price; it
    is ``None`` when the model isn't in the catalog (so no dollars are implied),
    and the (tier-aware) rates used are echoed back for transparency."""
    if usage is None:
        d = {"input": 0, "output": 0, "thinking": 0, "total": 0, "calls": 0}
    else:
        d = {
            "input": usage.input,
            "output": usage.output,
            "thinking": usage.thinking,
            "total": usage.total,
            "calls": usage.calls,
        }
    pricing = pricing_for(model)
    if pricing:
        if usage is not None:
            in_rate, out_rate = effective_rates(pricing, usage)
            d["cost"] = cost_for(pricing, usage)
        else:
            in_rate, out_rate = current_rates(pricing)
            d["cost"] = 0.0
        d["model"] = pricing.model
        d["model_label"] = pricing.label
        d["price_input_per_mtok"] = in_rate
        d["price_output_per_mtok"] = out_rate
        d["prices_as_of"] = PRICES_AS_OF
        d["pricing_url"] = provider_info(pricing.provider).pricing_url
    else:
        d["price_input_per_mtok"] = 0.0
        d["price_output_per_mtok"] = 0.0
        d["cost"] = None
    return d


def _priced_model(job: dict) -> str | None:
    """Which model the cost figure should be priced at.

    Normally the one the job was started with. But a Gemini job can fall back
    to another model mid-run when the configured one turns out to be retired,
    and the catalog's models are ~3x apart in price, so pricing a fallback run
    at the configured model's rate would report a confidently wrong number.

    When exactly one model actually ran, price that. When a run spanned more
    than one, the usage counters are a single pooled total that can't be split
    between them, so there is no correct dollar figure -- return ``None`` and
    let the UI fall back to reporting tokens only, which is at least true."""
    provider = job.get("_provider")
    used = list(getattr(provider, "models_used", []) or [])
    if len(used) == 1:
        return used[0]
    if len(used) > 1:
        return None
    return job.get("model")


def _public_job(job: dict) -> dict:
    """A copy of a job's state safe to send to the browser: private keys (the
    provider handle) dropped, and the token counter refreshed live from the
    provider so it ticks up while the job runs."""
    out = {k: v for k, v in job.items() if not k.startswith("_")}
    # The log list is shared by reference with the worker thread, which may keep
    # appending after this returns and before Starlette serializes; copy it so a
    # stable snapshot is sent.
    if isinstance(out.get("log"), list):
        out["log"] = list(out["log"])
    provider = job.get("_provider")
    usage = getattr(provider, "usage", None) if provider is not None else None
    if usage is not None:
        out["tokens"] = _usage_to_dict(usage, _priced_model(job))
    return out


def _url(job_id, name):
    return f"/api/download/{job_id}/{quote(name)}" if name else None


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "Unknown job.")
    return _public_job(job)


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    """Request cooperative cancellation of a running job. The worker stops at the
    next page/file boundary (an in-flight API call can't be interrupted), so
    the status flips to ``cancelled`` shortly after; files already finished stay
    downloadable. A no-op on a job that's already finished."""
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "Unknown job.")
    if job["status"] == "running" and not job.get("_cancel"):
        # Acknowledge in the activity log immediately (before the worker reaches
        # a cancel boundary) and explain why it isn't instant. "page" stage means
        # an API or Tesseract call is in flight and can't be interrupted.
        if job.get("stage") == "page":
            msg = ("Cancellation requested — the current page is already being "
                   "transcribed and can't be interrupted, so this will take "
                   "effect once the current step finishes.")
        else:
            msg = "Cancellation requested — stopping after the current step finishes."
        _append_log(job, msg)
        job["current"] = msg
        job["_cancel"] = True  # set last, so the message is logged before the worker stops
    return {"status": job["status"], "cancelling": bool(job.get("_cancel"))}


@app.post("/api/jobs/{job_id}/resume")
def resume_job(job_id: str):
    """Resume a job paused on a full disk -- the user has freed space and wants to
    retry the file that couldn't be saved. No-op unless the job is actually
    paused."""
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "Unknown job.")
    if job.get("paused"):
        _append_log(job, "Resuming — retrying the file that ran out of disk space.")
        job["_resume_action"] = "resume"
        job["_resume"].set()  # set last, after the action is recorded
    return {"status": job["status"], "paused": bool(job.get("paused"))}


@app.post("/api/jobs/{job_id}/end")
def end_job(job_id: str):
    """Stop a job paused on a full disk, keeping every file already saved (the
    user chose to finish rather than free space). No-op unless paused."""
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "Unknown job.")
    if job.get("paused"):
        _append_log(job, "Stopping — keeping the files already finished.")
        job["_resume_action"] = "end"
        job["_resume"].set()
    return {"status": job["status"], "paused": bool(job.get("paused"))}


# --------------------------------------------------------------------------- #
# Downloads
# --------------------------------------------------------------------------- #
def _safe_output(job_id: str, name: str) -> Path:
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "Unknown job.")
    if "/" in name or "\\" in name or ".." in name:
        raise HTTPException(400, "Invalid file name.")
    path = Path(job["out_dir"]) / name
    if not path.is_file():
        raise HTTPException(404, "File not found.")
    return path


@app.get("/api/download/{job_id}/{name}")
def download(job_id: str, name: str, probe: bool = False):
    """One output file, with any corrections in it. ``?probe=1`` only gets it
    ready, so the page can show a problem instead of navigating to it."""
    path = _safe_output(job_id, name)
    job = JOBS[job_id]
    file, kind = next(
        ((f, k) for f in job["_files"] for k, output in f.names.items() if output == name),
        (None, None),
    )
    if file:
        _bring_up_to_date(job, file, {kind})
    if probe:
        return {"ok": True}
    if file:
        _mark_downloaded(job, [file])
    return FileResponse(path, filename=name)


# Friendly download-type names -> the filename suffixes they map to on disk, for
# the type-filtered zip (e.g. ?types=hocr,txt). Lets a user grab just the hOCR of
# a 160-page book instead of the whole archive. Page images aren't here: they're
# internal scaffolding (correction screen + PDF), never part of a download.
_TYPE_SUFFIXES = {
    "hocr": (".hocr",),
    "alto": (".alto.xml",),
    "pdf": (".pdf",),
    "txt": (".txt",),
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
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "Unknown job.")
    out_dir = Path(job["out_dir"])

    selected = None
    suffixes = _DOC_SUFFIXES  # default ("everything") = all document types, no images
    if types is not None and types.strip():
        selected = [t for t in (s.strip().lower() for s in types.split(",")) if t in _TYPE_SUFFIXES]
        if not selected:
            raise HTTPException(400, "Unrecognized download type(s).")
        suffixes = tuple(suf for t in selected for suf in _TYPE_SUFFIXES[t])

    kinds = set(selected or _TYPE_SUFFIXES)
    corrected = [f for f in job["_files"] if kinds & set(f.names)]
    for file in corrected:
        _bring_up_to_date(job, file, kinds)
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

    tag = "_" + "-".join(selected) if selected else ""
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
    _mark_downloaded(job, corrected)
    return FileResponse(
        tmp_path,
        media_type="application/zip",
        filename=f"cursbreaker_{job_id[:8]}{tag}.zip",
        background=BackgroundTask(tmp_path.unlink, missing_ok=True),
    )


# --------------------------------------------------------------------------- #
# Corrections
# --------------------------------------------------------------------------- #
class FinishedFile(BaseModel):
    """A transcribed file, with what it takes to write its outputs again."""

    result: int                      # its place in job["results"]
    stem: str
    pages: list[str]                 # page image names, in order
    names: dict[str, str]            # output file names, by format
    ocr_system: str                  # what hOCR and ALTO say made its text
    keeps_own_text: bool = False     # its PDF never had our text, so stays as it is
    stale: set[str] = set()          # formats that don't have the corrections yet


def _find_page(job_id: str, name: str) -> tuple[dict, FinishedFile]:
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "Unknown job.")
    for file in job["_files"]:
        if name in file.pages:
            return job, file
    raise HTTPException(404, "Unknown page.")


@app.get("/api/pages/{job_id}/{name}")
def get_page(job_id: str, name: str):
    """One page's lines, for the correction screen."""
    job, _ = _find_page(job_id, name)
    return page_view(load_page(Path(job["out_dir"]), name))


_SCREEN_SIZE = 2400  # longest side, in pixels: sharp when zoomed, quick to load


@app.get("/api/pages/{job_id}/{name}/image")
def get_page_image(job_id: str, name: str):
    """The scan the correction screen shows beside those lines."""
    job, _ = _find_page(job_id, name)
    with Image.open(Path(job["out_dir"]) / name) as im:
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
    """Save a person's corrections to one page. Sent as they work, so it only
    records them; the output files are written again when next downloaded."""
    job, file = _find_page(job_id, name)
    out_dir = Path(job["out_dir"])
    try:
        with job["_lock"], Image.open(out_dir / name) as image:
            page = apply_edits(load_page(out_dir, name), image, edit.lines)
            save_page(out_dir, page)
            file.stale = set(file.names) - ({"pdf"} if file.keeps_own_text else set())
            result = job["results"][file.result]
            result["pages"][file.pages.index(name)].update(page.progress())
            result["undownloaded"] = True
            _save_job(job)
    except OSError as exc:
        if exc.errno == errno.ENOSPC:
            raise HTTPException(
                507, "Not saved: there is no space left on the disk. Free up space, then try again."
            ) from exc
        raise HTTPException(500, f"Not saved: {exc.strerror or exc}") from exc
    return page_view(page)


def _bring_up_to_date(job: dict, file: FinishedFile, kinds) -> None:
    """Write again any of the output ``kinds`` that corrections have overtaken."""
    out_dir = Path(job["out_dir"])
    with job["_lock"]:
        todo = [k for k in OUTPUT_FORMATS if k in kinds and k in file.stale]
        pages = [load_page(out_dir, p) for p in file.pages] if todo else []
        for kind in todo:
            try:
                write_outputs(
                    out_dir / f"{file.stem}.pdf", pages, job["_settings"], out_dir,
                    ocr_system=file.ocr_system, outputs={kind}, stem=file.stem,
                )
            except Exception as exc:
                if getattr(exc, "errno", None) == errno.ENOSPC:
                    raise HTTPException(
                        507, "There is no space left on the disk to write the corrected "
                        "file. Free up space, then try again.",
                    ) from exc
                raise HTTPException(500, f"Couldn't write the corrected file: {exc}") from exc
            file.stale.discard(kind)


def _mark_downloaded(job: dict, files: list[FinishedFile]) -> None:
    waiting = [f for f in files if job["results"][f.result]["undownloaded"]]
    for file in waiting:
        job["results"][file.result]["undownloaded"] = False
    if waiting:
        _save_job(job)


# ---- surviving a crash or an early exit ------------------------------------
_JOB_FILE = "job.json"


class _SavedJob(BaseModel):
    """What a finished job needs to be picked up again by a later launch."""

    results: list[dict]
    files: list[FinishedFile]
    settings: dict
    tokens: dict


def _has_undownloaded_corrections(job: dict) -> bool:
    return any(r.get("undownloaded") for r in job.get("results", ()))


def _save_job(job: dict) -> None:
    keys = {info.key_field for info in PROVIDERS.values()}  # never write an API key here
    saved = _SavedJob(
        results=job["results"], files=job["_files"], tokens=job["tokens"],
        settings=job["_settings"].model_dump(exclude=keys),
    )
    write_whole(Path(job["out_dir"]) / _JOB_FILE, saved.model_dump_json())


def _restore_jobs(workspace: Path) -> bool:
    """Bring back the jobs of an earlier session whose corrections were never
    downloaded. True if there were any, so their workspace must be kept."""
    found = False
    for record in _oldest_first(workspace.glob(f"jobs/*/{_JOB_FILE}")):
        try:
            saved = _SavedJob.model_validate_json(record.read_text("utf-8"))
            job = _new_job(record.parent, Settings(**saved.settings), len(saved.results))
        except Exception:
            continue  # unreadable: nothing to bring back
        job.update(
            status="done", results=saved.results, tokens=saved.tokens,
            restored=True, _files=saved.files,
        )
        if _has_undownloaded_corrections(job):
            JOBS[record.parent.name] = job
            found = True
    return found


@app.get("/api/session")
def session():
    """The job to show when the page opens: the latest one, so that reloading the
    page (or a restart that brought corrections back) doesn't lose sight of it."""
    return {"job_id": next(reversed(JOBS), None)}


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
# tab's timers to one tick a minute, and quitting deletes the workspace.
_SHUTDOWN_GRACE = 180.0
# Seconds after a "bye", in which a page that was only reloaded can ping again.
_BYE_GRACE = 8.0
_SHUTDOWN_POLL = 2.0  # how often the watchdog checks


def _any_jobs_running() -> bool:
    return any(j.get("status") == "running" for j in JOBS.values())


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

    def _hard_exit() -> None:
        _cleanup_workspace()  # os._exit skips atexit, so drop the workspace here
        os._exit(0)

    threading.Timer(2.5, _hard_exit).start()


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
                _LAST_PING_AT, grace_seconds, jobs_running=_any_jobs_running()
            ):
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
