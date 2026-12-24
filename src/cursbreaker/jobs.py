"""A batch of scans on its way to finished files.

Each job has a folder of its own. It holds the image and the text of every page (see
``pipeline``), the output files, and a record of the job itself. So a batch can be
picked up again after the program was closed, the power went out, or a person has gone
home for the day, and no page is ever paid for twice. What is finished is also put
into the person's own folder, by itself (see ``results``).

When something is in the way, a job waits: for as long as it takes if it can pass, or
until the person has done something about it.

Nothing here knows about the browser. ``server`` shows it the jobs, and passes on what
the person wants.
"""

from __future__ import annotations

import errno
import logging
import os
import shutil
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Iterable
from urllib.parse import quote

from PIL import Image
from platformdirs import user_data_dir
from pydantic import BaseModel, PrivateAttr

from . import accuracy, cloud, results
from .config import APP_NAME, CLOUD_SECRETS, Settings, load_settings, write_whole
from .hocr import read_hocr
from .images import count_content_pages, page_stems
from .models import PageResult, TokenUsage
from .pipeline import (
    OUTPUT_FORMATS,
    FileResult,
    JobCancelled,
    ProgressEvent,
    load_other,
    load_page,
    number_lines,
    output_stems,
    page_with_text,
    patient,
    process_batch,
    process_page,
    save_other,
    save_page,
    saved_image,
    write_outputs,
)
from .pricing import ON_PLAN, PRICES_AS_OF, cost_of, pricing_for, stronger_models
from .providers import PROVIDERS, Transcriber, Trouble, make_provider, provider_info

log = logging.getLogger(__name__)

# What a job takes from the settings again whenever it goes on: who reads, with which
# key, and how. That is what a person changes when something was in the way. How the
# pages are treated stays as it was, so that a batch is all of one piece.
_WHO_READS = (
    "provider", *(info.key_field for info in PROVIDERS.values()), "chatgpt_plan", "chosen_models",
    "thinking_level", "media_resolution", "temperature", "max_output_tokens",
)

# Seconds to wait after a trouble that can pass by itself: longer each time, for as
# long as nothing gets through.
_WAITS = {
    "offline": (20, 20, 30, 60), "busy": (30, 60, 120, 300), "slow_down": (60, 120, 300),
}
_LOG_LINES = 500  # so many of the latest are kept


class InWork(Exception):
    """A page can't be changed while its file is being read."""


class JobFile(BaseModel):
    """One scan, and what has come of it."""

    path: Path
    text: Path | None = None  # its .hocr file, if it is only opened to be corrected
    stem: str = ""            # what its outputs are called, without the extension
    n_pages: int = 0
    tried: bool = False       # it has been worked on
    n_left: int = 0           # its pages that nobody has tried to read yet
    n_lines: int = 0
    problems: list[tuple[int, str]] = []  # pages that couldn't be read, and why
    error: str = ""
    pages: list[str] = []     # the names of its page images, in order
    progress: list[dict[str, int]] = []  # how far each has been checked
    names: dict[str, str] = {}  # its output files, by format
    ocr_system: str = ""      # what hOCR and ALTO say made its text
    keeps_own_text: bool = False  # its PDF never had our text, so it stays as it is
    usage: dict[str, TokenUsage] = {}
    stale: set[str] = set()   # formats that don't have the latest corrections yet
    unsaved: bool = False     # the person's folder doesn't have it as it is now
    saved: dict[str, results.Known] = {}  # what has been put there, by format

    @property
    def unfinished(self) -> bool:
        """Whether it was left before its end, other than for an error."""
        return not self.tried or self.n_left > 0 and not self.error

    @property
    def n_read(self) -> int:
        """Pages that have been read, or at least tried."""
        return self.n_pages - self.n_left

    @property
    def has_text(self) -> bool:
        return any(page["lines"] for page in self.progress)


class Job(BaseModel):
    """A batch. What is declared here is its record, which is kept on the disk."""

    id: str
    started: float
    files: list[JobFile]
    settings: Settings
    outputs: list[str] = []
    skip_text_overlay: bool = False
    # running; waiting, after a trouble; stopped, by the person or because the program
    # ended; done; or error, if it couldn't work at all
    status: str = "stopped"
    error: str = ""
    usage: dict[str, TokenUsage] = {}  # what has been paid for, by model
    results_folder: str = ""   # the person's folder for it, once there is one
    results_problem: str = ""  # why the latest files couldn't be put there

    _folder: Path = PrivateAttr()
    _activity: list[str] = PrivateAttr(default_factory=list)
    _activity_total: int = PrivateAttr(default=0)
    _current: str = PrivateAttr(default="")
    _stage: str = PrivateAttr(default="")
    _pages_done: int = PrivateAttr(default=0)
    _in_work: list[JobFile] = PrivateAttr(default_factory=list)
    _waiting: dict | None = PrivateAttr(default=None)
    _waited: int = PrivateAttr(default=0)  # how often, since a page was last read
    _stop: bool = PrivateAttr(default=False)
    _wake: threading.Event = PrivateAttr(default_factory=threading.Event)
    _pages_lock: threading.Lock = PrivateAttr(default_factory=threading.Lock)
    _outputs_lock: threading.RLock = PrivateAttr(default_factory=threading.RLock)
    _record_lock: threading.Lock = PrivateAttr(default_factory=threading.Lock)

    # ---- what it is ------------------------------------------------------- #
    @property
    def folder(self) -> Path:
        return self._folder

    @property
    def name(self) -> str:
        first = self.files[0].path.stem
        more = len(self.files) - 1
        return f"{first} and {more} more" if more else first

    @property
    def busy(self) -> bool:
        return self.status in ("running", "waiting")

    @property
    def keeps_program_open(self) -> bool:
        """Whether it goes on by itself, also after the browser has been closed."""
        until = (self._waiting or {}).get("until")
        return self.status == "running" or bool(until) and until - time.time() < 600

    @property
    def unfinished(self) -> bool:
        """Whether there is something left to come back for."""
        if self.settings.content_type == "own":
            return any(not page["lines"] for f in self.files for page in f.progress)
        return any(file.unfinished for file in self.files)

    @property
    def unsaved(self) -> bool:
        return any(file.unsaved and file.has_text for file in self.files)

    def public(self) -> dict:
        """What the browser gets to know."""
        return {
            **self.summary(),
            "error": self.error,
            "current": self._current,
            "stage": self._stage,
            "log": list(self._activity),
            "log_total": self._activity_total,  # so the browser sees which lines are new
            "waiting": self._waiting,
            "results": [self._public_file(f) for f in list(self.files) if f.tried],
            "folder": self.results_folder,
            "folder_in_cloud": "://" in self.results_folder,
            "folder_problem": self.results_problem,
            "tokens": usage_view(self.usage),
        }

    def summary(self) -> dict:
        files = list(self.files)
        progress = [page for f in files for page in f.progress]
        done = self._pages_done if self.busy else sum(f.n_read for f in files)
        return {
            "id": self.id,
            "name": self.name,
            "started": self.started,
            "content_type": self.settings.content_type,
            "status": self.status,
            "files": len(files),
            "total_units": sum(f.n_pages for f in files),
            "done_units": done,
            "checked": sum(p["lines"] > 0 and p["checked"] == p["lines"] for p in progress),
            "with_text": sum(p["lines"] > 0 for p in progress),
            "unfinished": self.unfinished,
            # Pages that weren't read, though it was tried.
            "failed": sum(len(f.problems) or bool(f.error and not f.pages) for f in files),
        }

    def _public_file(self, file: JobFile) -> dict:
        return {
            "source_name": file.path.name,
            "n_pages": file.n_pages,
            "n_left": file.n_left,
            "n_lines": file.n_lines,
            "problems": [{"page": page, "why": why} for page, why in file.problems],
            "error": file.error or None,
            "in_work": file in self._in_work,  # it can't be corrected meanwhile
            **{
                kind: f"/api/download/{self.id}/{quote(file.names[kind])}"
                if kind in file.names else None
                for kind in OUTPUT_FORMATS
            },
            # The correction screen opens these. They have no download address: they
            # are only copies of the person's own scans.
            "pages": [
                {"name": name, "url": f"/api/pages/{self.id}/{quote(name)}", **progress}
                for name, progress in zip(file.pages, file.progress)
            ],
            "unsaved": file.unsaved and file.has_text,
            "tokens": usage_view(file.usage),
        }

    # ---- keeping its record ------------------------------------------------ #
    def save(self) -> None:
        # Never written down here.
        keys = {*CLOUD_SECRETS, *(info.key_field for info in PROVIDERS.values())}
        with self._record_lock:
            write_whole(
                self._folder / _RECORD, self.model_dump_json(exclude={"settings": keys})
            )

    def _say(self, message: str) -> None:
        self._current = message
        self._activity.append(message)
        self._activity_total += 1
        del self._activity[:-_LOG_LINES]

    # ---- reading ------------------------------------------------------------ #
    def start(self) -> None:
        """Read everything that hasn't been read, or couldn't be."""
        with self._record_lock:
            if self.busy:
                return
            self.status = "running"
        self.error, self._stop, self._stage = "", False, "load"
        self._in_work = [f for f in self.files if f.unfinished or f.problems or f.error]
        self._wake.clear()
        self._look_at_settings()
        self.save()
        threading.Thread(target=self._work, daemon=True).start()

    def _look_at_settings(self) -> None:
        now = load_settings()
        for name in _WHO_READS:
            setattr(self.settings, name, getattr(now, name))

    def stop(self) -> None:
        """Read no more, and keep what there is. A page that is being read is still
        waited for: it is paid for already."""
        if self.busy and not self._stop:
            if not self._waiting:
                self._say("Stopping, once the page that is being read has come back.")
            self._stop = True
            self._wake.set()

    def try_again(self) -> None:
        """Don't wait any longer."""
        if self._waiting:
            self._wake.set()

    def _work(self) -> None:
        todo = list(self._in_work)
        try:
            if not self.files[0].stem:
                for file in self.files:
                    file.n_pages = file.n_left = count_content_pages(file.path)
                stems = output_stems([f.path for f in self.files], [f.n_pages for f in self.files])
                for file, stem in zip(self.files, stems):
                    file.stem = stem
                self.save()
            before = sum(f.n_pages for f in self.files if f not in todo)
            finished = {f.path: read_hocr(f.text.read_bytes()) for f in todo if f.text}
            try:
                service = self._connect()
            except Trouble as trouble:
                service = self._wait_out(trouble)
            process_batch(
                [f.path for f in todo], service, self.settings, self._folder,
                lambda event: self._note(event, before),
                units_total=sum(f.n_pages for f in todo),
                unit_counts=[f.n_pages for f in todo],
                should_cancel=lambda: self._stop,
                on_trouble=self._wait_out,
                outputs=self.outputs, skip_text_overlay=self.skip_text_overlay,
                finished=finished, stems=[f.stem for f in todo],
                on_file=lambda i, result: self._take(todo[i], result),
            )
            self.status = "stopped" if any(f.unfinished for f in self.files) else "done"
        except JobCancelled:
            self.status = "stopped"
        except Exception as exc:
            log.exception("The job came to an end")
            self.status, self.error = "error", str(exc) or type(exc).__name__
        finally:
            self._waiting, self._in_work = None, []
            self._save_if_possible()

    def _note(self, event: ProgressEvent, before: int) -> None:
        if event.stage == "page_done":
            self._waited = 0
        self._stage = event.stage
        self._pages_done = before + event.units_done
        self._say(event.message)

    def _take(self, file: JobFile, result: FileResult) -> None:
        """What has come of one file."""
        file.tried, file.error = True, result.error or ""
        for model, used in result.usage_by_model.items():
            file.usage[model] = file.usage.get(model, TokenUsage()) + used
        if result.image_names:  # otherwise it still has what was read of it before
            for name in ("n_pages", "n_left", "n_lines", "keeps_own_text", "ocr_system",
                         "names", "problems", "progress"):
                setattr(file, name, getattr(result, name))
            file.pages, file.stale, file.unsaved = result.image_names, set(), bool(file.names)
        elif not file.pages:
            file.n_left = result.n_left
        self._in_work.remove(file)
        self.save_results()

    def _connect(self) -> Transcriber | None:
        """The service that reads, if one is needed."""
        if self.settings.content_type != "handwriting" or all(f.text for f in self._in_work):
            return None
        service = make_provider(self.settings)
        service.usage_by_model = self.usage  # it goes on counting where the last one stopped
        return service

    def _wait_out(self, trouble: Trouble) -> Transcriber | None:
        """Wait after a trouble: for a while, if it can pass by itself, or until the
        person wants to go on. What they have changed in the settings meanwhile is
        used from then on. Raises ``JobCancelled`` if they want to stop."""
        while True:
            until = self._next_try(trouble)
            self._waiting = {
                "kind": trouble.kind, "message": str(trouble), "link": trouble.link,
                "until": until,
            }
            self.status = "waiting"
            self._say(str(trouble))
            self._save_if_possible()
            # By the clock on the wall, which goes on while a computer sleeps.
            while not self._wake.is_set() and (until is None or time.time() < until):
                self._wake.wait(5 if until is None else min(5, max(0, until - time.time())))
            self._wake.clear()
            self._waiting = None
            self.status = "running"
            if self._stop:
                raise JobCancelled()
            self._say("Trying again…")
            self._look_at_settings()
            try:
                return self._connect()
            except Trouble as still:
                trouble = still

    def _next_try(self, trouble: Trouble) -> float | None:
        """When to try again without being asked, or ``None`` if it needs the person."""
        now = time.time()
        if trouble.kind == "tomorrow":
            # Google's day begins at midnight Pacific time: at 8:00 UTC, or 7:00 in
            # summer. The others don't say when.
            if self.settings.provider != "gemini":
                return now + 3600
            start = datetime.fromtimestamp(now, timezone.utc).replace(
                hour=8, minute=5, second=0, microsecond=0
            )
            return (start if start.timestamp() > now else start + timedelta(days=1)).timestamp()
        waits = _WAITS.get(trouble.kind)
        if not waits:
            return None
        self._waited += 1
        return now + waits[min(self._waited, len(waits)) - 1]

    def _save_if_possible(self) -> None:
        try:
            self.save()
        except OSError:  # a full disk, most likely. The pages are safe, each in its file.
            log.warning("Could not save the record of the job", exc_info=True)

    def count_pages_read(self) -> None:
        """How far it had got with a file when it was interrupted."""
        for file in self.files:
            if file.stem and not file.tried:
                names = page_stems(file.stem, file.n_pages)
                file.n_left = sum(not (self._folder / f"{name}.json").is_file() for name in names)

    # ---- pages ---------------------------------------------------------------- #
    def file_with(self, page: str) -> JobFile | None:
        return next((f for f in self.files if page in f.pages), None)

    def page(self, name: str) -> PageResult:
        return load_page(self._folder, name)

    def change_page(
        self, name: str, change: Callable[[PageResult, Image.Image], PageResult]
    ) -> PageResult:
        """Save a page that a person has changed. This happens as they work, so it only
        records the change. The output files are written again when they are needed."""
        file = self._file_to_change(name)
        with self._pages_lock:
            with Image.open(self._folder / name) as image:
                page = change(load_page(self._folder, name), image)
            save_page(self._folder, page)
            at = file.pages.index(name)
            file.progress[at] = page.progress()
            file.n_lines = sum(p["lines"] for p in file.progress)
            if not page.problem:
                file.problems = [p for p in file.problems if p[0] != at + 1]
            if page.lines:
                file.error = ""
            file.stale = set(file.names) - ({"pdf"} if file.keeps_own_text else set())
            file.unsaved = True
            self.save()
        try:
            accuracy.note(workspace(), self.id, page)
        except OSError:  # the correction itself is safe
            log.warning("Could not note how well a page was read", exc_info=True)
        return page

    def _file_to_change(self, page: str) -> JobFile:
        file = self.file_with(page)
        if file in self._in_work:
            raise InWork(f"{file.path.name} is being read. Please wait until that is done.")
        return file

    # ---- another text for a page --------------------------------------------------- #
    def models_to_read_again(self, name: str) -> tuple[Settings, list[str]]:
        """Which models to ask about a page that came out badly, the first choice
        first, and the settings to ask them with."""
        now = load_settings()
        settings = self.settings.model_copy(
            update={name: getattr(now, name) for name in _WHO_READS}
        )
        settings.content_type = "handwriting"  # also if it was to be read here, or typed
        stronger = stronger_models(settings.provider, self.page(name).read_by)
        return settings, stronger or [settings.model]

    def read_again(self, name: str) -> PageResult:
        """Read one page once more, with a stronger model. It takes a while. Raises
        ``Trouble`` if it can't be done; the page is then as it was."""
        file = self._file_to_change(name)
        image = saved_image(self._folder, name, file.path, file.pages.index(name))
        settings, models = self.models_to_read_again(name)
        for model in models:
            settings.chosen_models = {settings.provider: model}
            service = make_provider(settings)
            try:
                page = process_page(image, patient(service), settings)
                if not page.lines:
                    raise Trouble("page", "It found no writing on this page. The text is as it was.")
                break
            except Trouble as trouble:
                # Not with this key, or no more today: the next one may do.
                if trouble.kind not in ("model", "tomorrow") or model == models[-1]:
                    raise
            finally:
                with self._pages_lock:  # other pages may be on their way as well
                    for usage in (self.usage, file.usage):
                        for used_model, used in service.usage_by_model.items():
                            usage[used_model] = usage.get(used_model, TokenUsage()) + used
                self._save_if_possible()
        with self._pages_lock:
            if page.read_by not in file.ocr_system:
                file.ocr_system += f"; {page.read_by}"
        return self._give_text(name, page)

    def type_text(self, name: str, text: str) -> PageResult:
        """Put a person's own text on a page."""
        file = self._file_to_change(name)
        image = saved_image(self._folder, name, file.path, file.pages.index(name))
        return self._give_text(name, page_with_text(image, text, self.settings))

    def _give_text(self, name: str, new: PageResult) -> PageResult:
        """Put another text on a page. The one that it has is kept."""
        def replace(page: PageResult, _) -> PageResult:
            other = load_other(self._folder, name)
            new.version = max(page.version, other.version if other else 0) + 1
            number_lines(new)
            if page.lines:
                save_other(self._folder, page)
            return new

        return self.change_page(name, replace)

    def switch_text(self, name: str) -> PageResult:
        """Go back to the text that a page had before, or to the newer one again."""
        def switch(page: PageResult, _) -> PageResult:
            other = load_other(self._folder, name)
            if other is None:
                return page
            save_other(self._folder, page)
            return other

        return self.change_page(name, switch)

    def other_text(self, page: PageResult) -> str:
        """Which other text a page has: "earlier", "newer", or none."""
        other = load_other(self._folder, page.image_name)
        return "" if other is None else "earlier" if other.version < page.version else "newer"

    # ---- finished files --------------------------------------------------------- #
    def bring_up_to_date(self, file: JobFile, kinds: Iterable[str]) -> None:
        """Write again those of its output files that corrections have overtaken."""
        with self._outputs_lock:
            with self._pages_lock:
                todo = [k for k in OUTPUT_FORMATS if k in kinds and k in file.stale]
                pages = [load_page(self._folder, name) for name in file.pages] if todo else []
                file.stale -= set(todo)
            try:
                while todo:
                    write_outputs(
                        self._folder / f"{file.stem}.pdf", pages, self.settings, self._folder,
                        ocr_system=file.ocr_system, outputs=todo[:1], stem=file.stem,
                    )
                    del todo[0]
            finally:
                file.stale |= set(todo)

    def save_results(self) -> None:
        """Put finished files into the person's folder. If that can't be done, say why
        in ``results_problem``, and keep them here until it can."""
        problem, settings = "", load_settings()
        with self._outputs_lock:
            for file in self.files:
                if not (file.unsaved and file.has_text):
                    continue
                file.unsaved = False  # unless it changes again while it is being copied
                try:
                    self.bring_up_to_date(file, file.names)
                    if not self.results_folder:
                        day = datetime.fromtimestamp(self.started).strftime("%Y-%m-%d")
                        folder = results.new_folder(settings, f"{day} {self.name}")
                        self.results_folder = str(folder)
                    folder = cloud.parse(self.results_folder) or Path(self.results_folder)
                    for kind, name in file.names.items():
                        file.saved[kind] = results.put(
                            self._folder / name, folder, name, file.saved.get(kind), settings
                        )
                except Exception as exc:
                    log.warning("Could not save the results", exc_info=True)
                    file.unsaved = True
                    problem = _why_not_saved(exc)
                    if isinstance(exc, cloud.CloudTrouble):
                        break  # it would only take as long again with the next file
            self.results_problem = problem
        self._save_if_possible()


def _why_not_saved(exc: Exception) -> str:
    if isinstance(exc, cloud.CloudTrouble):
        return str(exc)
    code = getattr(exc, "errno", None)
    if code == errno.ENOSPC:
        return "There is no space left on the disk."
    if code in (errno.EACCES, errno.EPERM):
        name = Path(getattr(exc, "filename2", None) or getattr(exc, "filename", None) or "").name
        return (
            f"This computer doesn't allow it. If {name.removesuffix('.tmp') or 'a file'} is open "
            "in another program, close it there."
        )
    if code == errno.ENOENT:
        return "The folder for the results isn't there. Is it on a drive that isn't connected?"
    return getattr(exc, "strerror", None) or str(exc) or type(exc).__name__


def usage_view(usage: dict[str, TokenUsage]) -> dict:
    """What has been used and what it costs, for the browser. ``cost`` is ``None`` if
    there is no price for one of the models. ``on_plan`` says how much of it was part of
    a ChatGPT plan: "all", "some", or none."""
    usage = dict(usage)  # it can be growing meanwhile
    total = sum(usage.values(), TokenUsage())
    names = {model: model.removeprefix(ON_PLAN) for model in usage}
    planned = sum(model != name for model, name in names.items())
    entries = [pricing_for(name) for name in names.values()]
    return {
        **total.model_dump(),
        "total": total.total,
        "cost": cost_of(usage),
        "on_plan": "" if not planned else "all" if planned == len(names) else "some",
        "models": list(dict.fromkeys(
            entry.label if entry else name for entry, name in zip(entries, names.values())
        )),
        "free_possible": bool(entries) and all(entry and entry.free for entry in entries),
        "prices_as_of": PRICES_AS_OF,
        "pricing_urls": list(dict.fromkeys(
            provider_info(entry.provider).pricing_url for entry in entries if entry
        )),
    }


# --------------------------------------------------------------------------- #
# Where all of them are
# --------------------------------------------------------------------------- #
_RECORD = "job.json"
_ADDRESS = "address"  # where the CursBreaker that uses a workspace answers
_KEEP = 10            # finished batches, to go on correcting them another day ...
_KEEP_BYTES = 3 * 1024**3  # ... if they don't take up more than this

JOBS: dict[str, Job] = {}  # the oldest first
_WORKSPACE: Path | None = None


def workspace() -> Path:
    """The folder of this program with the jobs, and copies of uploaded files."""
    return _WORKSPACE or open_workspace()


def uploads() -> Path:
    return workspace() / "uploads"


def open_workspace(
    address: str = "", is_running: Callable[[str], bool] = lambda address: False
) -> Path:
    """Find the workspace, and the jobs of earlier sessions in it. ``address`` is where
    this CursBreaker answers. If another one is running, at another address, it is
    left alone, and this one has a workspace of its own.

    It is kept with the data of programs, not with temporary files: those may be gone
    after a power cut. ``CURSBREAKER_WORK_DIR`` puts it somewhere else, for example on
    a drive with more room."""
    global _WORKSPACE
    chosen = os.environ.get("CURSBREAKER_WORK_DIR")
    parent = Path(chosen) if chosen else Path(user_data_dir(APP_NAME, appauthor=False))
    folder, n = parent / "work", 1
    while _in_use(folder, is_running):
        n += 1
        folder = parent / f"work_{n}"
    for part in ("uploads", "jobs"):
        (folder / part).mkdir(parents=True, exist_ok=True)
    try:
        (folder / _ADDRESS).write_text(address, "utf-8")
    except OSError:
        pass  # a full disk: carry on, the person is told once it matters
    _WORKSPACE = folder
    JOBS.clear()
    for record in folder.glob(f"jobs/*/{_RECORD}"):
        try:
            job = Job.model_validate_json(record.read_text("utf-8"))
        except (OSError, ValueError):
            log.warning("Could not read %s", record, exc_info=True)
            continue
        job._folder = record.parent
        if job.busy:  # the program, or the computer, ended in the middle of it
            job.status = "stopped"
            job.count_pages_read()
        JOBS[job.id] = job
    for job in sorted(JOBS.values(), key=lambda job: job.started):
        JOBS[job.id] = JOBS.pop(job.id)
    tidy_up()
    # Nobody should have to wait for the cloud before the program opens.
    if any(job.unsaved and not job.busy for job in JOBS.values()):
        threading.Thread(target=_save_what_waits, args=(list(JOBS.values()),), daemon=True).start()
    return folder


def _save_what_waits(waiting: list[Job]) -> None:
    for job in waiting:
        if job.unsaved and not job.busy:
            job.save_results()


def _goes_to_cloud(job: Job) -> bool:
    where = job.results_folder or load_settings().results_folder
    return "://" in (where or os.environ.get("CURSBREAKER_RESULTS_DIR", ""))


def _in_use(folder: Path, is_running: Callable[[str], bool]) -> bool:
    try:
        address = (folder / _ADDRESS).read_text("utf-8")
    except OSError:
        return False
    return bool(address) and is_running(address)


def tidy_up(wait_for_cloud: bool = False) -> None:
    """When the program begins and when it ends: put corrections into the person's
    folder that aren't there yet, and delete what nobody will come back for. What goes
    to the cloud is left for the next time, unless there is time for it."""
    if _WORKSPACE is None:
        return
    size = kept = 0
    for job in reversed(list(JOBS.values())):
        if job.busy:
            continue
        if job.unsaved and (wait_for_cloud or not _goes_to_cloud(job)):
            job.save_results()
        if job.unsaved or job.unfinished:
            continue
        kept += 1
        size += sum(f.stat().st_size for f in job.folder.rglob("*") if f.is_file())
        if kept > _KEEP or (kept > 1 and size > _KEEP_BYTES) or not any(f.pages for f in job.files):
            forget(job)
    drop_uploads()
    for folder in (_WORKSPACE / "jobs").iterdir():
        if folder.name not in JOBS:  # damaged, or never begun
            shutil.rmtree(folder, ignore_errors=True)


def drop_uploads() -> None:
    """Delete the copies of uploaded files, but for those that are still to be read."""
    needed = {
        path.parent
        for job in list(JOBS.values()) if job.busy or any(f.unfinished for f in job.files)
        for file in job.files for path in (file.path, file.text) if path
    }
    for folder in uploads().iterdir():
        if folder not in needed:
            shutil.rmtree(folder, ignore_errors=True)


def new_job(
    paths: list[Path], settings: Settings, *, texts: dict[Path, Path] | None = None, **options
) -> Job:
    """Begin to read these files. ``texts`` has the .hocr file for each one that was
    transcribed before."""
    texts = texts or {}
    job = Job(
        id=uuid.uuid4().hex, started=time.time(), settings=settings,
        files=[JobFile(path=path, text=texts.get(path)) for path in paths], **options,
    )
    job._folder = workspace() / "jobs" / job.id
    job._folder.mkdir()
    JOBS[job.id] = job
    job.start()
    return job


def forget(job: Job) -> None:
    """Delete a job. What it put into the person's folder stays there."""
    JOBS.pop(job.id, None)
    shutil.rmtree(job.folder, ignore_errors=True)


def any_working() -> bool:
    return any(job.keeps_program_open for job in list(JOBS.values()))
