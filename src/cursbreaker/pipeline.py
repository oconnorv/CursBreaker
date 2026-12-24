"""Batch orchestration: input files -> text, hOCR, ALTO and searchable PDF.

Outputs are written to a dedicated directory (one per job, see ``jobs``) so the
user's source files are never touched or overwritten. Beside them it keeps an image
of every page, at the size that all positions refer to, and the lines on it.

A page that has been read is paid for. So it is saved at once, before the next one
is begun, and never read again: running a batch once more in the same directory
carries on where it stopped. And when the service can't go on, the work waits
(``Patient``) instead of failing.
"""

from __future__ import annotations

import errno
import logging
import shutil
import time
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Callable, Collection, TypeVar

from PIL import Image

from .align import align_lines, align_words, similarity
from .alto import build_alto
from .config import Settings, write_whole
from .crossing import each_way, turned_writing
from .hocr import build_hocr, normalized_to_pixel, split_line_into_words, word_boxes_sane
from .images import (
    PDF_EXT,
    LoadedPage,
    count_content_pages,
    iter_pages,
    load_output_images,
    page_size,
    page_stem,
    page_stems,
    pdf_has_text_layer,
)
from .ink import guess_boxes, settle_on_ink
from .models import (
    FinishedText,
    LineBox,
    OcrWord,
    PageResult,
    PixelBox,
    TokenUsage,
    TranscribedLine,
)
from .pricing import PRICES_AS_OF, cost_for, image_tokens, pricing_for
from .prompts import NOTE_CROSSED, NOTHING_THERE, UPSIDE_DOWN
from .providers import Transcriber, Trouble, on_plan, provider_info, strip_code_fence
from .reading_copy import build_reading_copy
from .searchable_pdf import (
    write_searchable_pdf_from_images,
    write_searchable_pdf_over_source,
)
from . import tesseract_client

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ProgressEvent:
    """One step of work, reported live as a batch runs.

    ``units_done``/``units_total`` are *pages* across the whole batch (the
    progress bar is page-driven). ``stage`` is a machine tag
    ("load" | "page" | "page_done" | "wait" | "write" | "file_done" | "error" |
    "batch_done" | "stopped") and ``message`` is the human line shown in the
    activity log."""

    message: str
    stage: str
    file_index: int
    file_total: int
    file_name: str
    units_done: int
    units_total: int


# Top-level reporter the server supplies; receives one ProgressEvent per step.
Reporter = Callable[["ProgressEvent"], None]
# The per-file line emitter threaded into process_file/process_page: a callable
# ``report(message, *, stage="page", done=0)`` built by process_batch (which injects
# the file context and adds the ``done`` pages to the running counter). Defaults to a
# no-op everywhere so direct callers (e.g. tests) need not pass one.
StepReporter = Callable[..., None]


def _noop(*_args, **_kwargs) -> None:
    pass


# Whether the person wants to stop. Asked before every page and every (billed) call,
# and during waits; an answer that is on its way can't be called off.
CancelCheck = Callable[[], bool]


class JobCancelled(Exception):
    """The person wants to stop. What has been read until now is kept."""


# --------------------------------------------------------------------------- #
# Waiting instead of failing
# --------------------------------------------------------------------------- #
# Told about a ``Trouble`` that stops all work, not just one page. Returns, when it
# makes sense to try again, the service to go on with: the same one, or another if the
# person has changed something. Raises ``JobCancelled`` to stop.
TroubleHandler = Callable[[Trouble], Transcriber | None]

_HICCUPS = (2.0, 4.0, 8.0)  # seconds to wait before anyone is told that something is wrong
_BREAK = 30.0               # what "slow down" means if the service doesn't say how long
_LONGEST_BREAK = 90.0
_BREAKS = 5                 # so many of them for one request aren't normal any more

T = TypeVar("T")


def _is_disk_full(exc: BaseException) -> bool:
    """True if ``exc`` -- or any error it wraps -- is an ENOSPC "no space left on
    device". Output writes (page PNGs, txt/hOCR/ALTO/PDF) can surface it from deep
    inside Pillow or PyMuPDF, so walk the ``__cause__``/``__context__`` chain."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, OSError) and cur.errno == errno.ENOSPC:
            return True
        cur = cur.__cause__ or cur.__context__
    return False


class Patient:
    """A service that is asked again for as long as its trouble can pass.

    It stands in for the service everywhere below, so whatever reads a page only ever
    sees an answer, a page that can't be read, or the wish to stop."""

    def __init__(
        self,
        service: Transcriber | None,
        on_trouble: TroubleHandler | None = None,
        should_cancel: CancelCheck | None = None,
    ):
        self._service = service
        self._on_trouble = on_trouble
        self._should_cancel = should_cancel or (lambda: False)
        self.say: StepReporter = _noop
        self.stopped = False
        self.failed_in_a_row = 0  # pages, one after the other, that couldn't be read

    def __getattr__(self, name: str):
        if name in ("transcribe_text", "detect_lines", "transcribe_with_boxes"):
            return partial(self._ask, name)
        return getattr(self._service, name)

    def _ask(self, what: str, *args, **kwargs):
        hiccups, breaks = iter(_HICCUPS), iter(range(_BREAKS))
        while True:
            self.stop_if_wanted()
            try:
                return getattr(self._service, what)(*args, **kwargs)
            except Trouble as trouble:
                if trouble.kind == "page":
                    raise
                if trouble.kind == "slow_down" and next(breaks, None) is not None:
                    pause = min(trouble.wait or _BREAK, _LONGEST_BREAK)
                    self.say(f"{trouble} Carrying on in {pause:.0f} seconds.", stage="wait")
                    self.sleep(pause)
                    continue
                pause = next(hiccups, None) if trouble.kind in ("offline", "busy") else None
                if pause is not None:
                    self.sleep(pause)
                    continue
                self.tell(trouble)

    def tell(self, trouble: Trouble) -> None:
        """Pass a trouble on, and return once it makes sense to go on."""
        if self._on_trouble is None:
            raise trouble
        try:
            self._service = self._on_trouble(trouble)
        except JobCancelled:
            self.stopped = True
            raise

    def keep(self, write: Callable[[], T]) -> T:
        """``write()``, again once there is room if the disk was full. A page that has
        been read isn't lost for that, nor read a second time."""
        while True:
            try:
                return write()
            except Exception as exc:
                if not _is_disk_full(exc):
                    raise
                self.tell(Trouble(
                    "disk", "There is no space left on the disk. Delete something you no "
                    "longer need, then try again.",
                ))

    def stop_if_wanted(self) -> None:
        if self.stopped or self._should_cancel():
            self.stopped = True
            raise JobCancelled()

    def sleep(self, seconds: float) -> None:
        until = time.monotonic() + seconds
        while (left := until - time.monotonic()) > 0:
            self.stop_if_wanted()
            time.sleep(min(left, 0.5))


def patient(service, on_trouble=None, should_cancel=None) -> Patient:
    return service if isinstance(service, Patient) else Patient(service, on_trouble, should_cancel)


@dataclass
class FileResult:
    source_name: str
    stem: str = ""  # what its outputs are called, without the extension
    ocr_system: str = ""  # what hOCR and ALTO say made its text
    keeps_own_text: bool = False  # its PDF was passed through, without our text
    n_pages: int = 0
    n_lines: int = 0
    n_left: int = 0  # pages that nobody has tried to read yet
    txt_name: str | None = None
    html_name: str | None = None
    hocr_name: str | None = None
    alto_name: str | None = None
    pdf_name: str | None = None
    image_names: list[str] = field(default_factory=list)
    progress: list[dict[str, int]] = field(default_factory=list)  # PageResult.progress, per page
    # Pages that couldn't be read, as (number, why). They are empty in the outputs.
    problems: list[tuple[int, str]] = field(default_factory=list)
    error: str | None = None
    # What this file was billed for, by model (nothing for print).
    usage_by_model: dict[str, TokenUsage] = field(default_factory=dict)

    @property
    def token_usage(self) -> TokenUsage:
        return sum(self.usage_by_model.values(), TokenUsage())

    @property
    def names(self) -> dict[str, str]:
        """The output files that were written, by format."""
        written = {
            "txt": self.txt_name, "html": self.html_name, "hocr": self.hocr_name,
            "alto": self.alto_name, "pdf": self.pdf_name,
        }
        return {kind: name for kind, name in written.items() if name}


def process_page(
    loaded,
    provider: Transcriber,
    settings: Settings,
    *,
    report: StepReporter | None = None,
    page_no: int = 0,
    page_total: int = 0,
) -> PageResult:
    """Read one page, by whatever the settings say reads this kind of page."""
    def tell(message: str) -> None:
        (report or _noop)(f"Page {page_no}/{page_total} · {message}", stage="page")

    if settings.content_type == "text":
        return _process_page_text_only(loaded, settings, tell)
    if settings.content_type == "own":  # the person will write it
        return _blank_page(loaded)
    return _process_page_handwriting(loaded, provider, settings, tell)


# Page images are kept as JPEG: about 2 MB for a letter in color, where PNG takes 20.
# Corrected words were placed on it just as well (98.5% against 98.6% of 4,845 words in
# George Washington's letters).
_PAGE_IMAGE = ".jpg"


def _blank_page(loaded, problem: str = "") -> PageResult:
    """A page without any text yet."""
    return PageResult(
        image_name=f"{loaded.output_stem}{_PAGE_IMAGE}",
        source=loaded.source_path.name,
        width=loaded.image.width,
        height=loaded.image.height,
        lines=[],
        plain_text="",
        problem=problem,
    )


def page_with_text(loaded, text: str, settings: Settings) -> PageResult:
    """A page with text that a person has typed, or copied from somewhere else: one
    line of it for each line on the page. Every word is put in its place."""
    page = _blank_page(loaded)
    page.lines = [
        TranscribedLine(
            text=line.text, box=normalized_to_pixel(line.box_2d, page.width, page.height),
            position_estimated=True, new_paragraph=line.new_paragraph,
        )
        for line in align_lines(strip_code_fence(text).splitlines(), [])
    ]
    _place_on_ink(loaded, page.lines, settings)
    page.plain_text = page.text_from_lines()
    return page


def _process_page_handwriting(
    loaded, provider: Transcriber, settings: Settings, tell: Callable[[str], None]
) -> PageResult:
    """Transcription by the AI service (one-pass, or two-pass with line alignment).
    Its text is always authoritative; when ``refine_word_boxes`` is set and
    Tesseract is available, real per-word boxes are layered on afterwards.

    These services leave out most of what is written at right angles to the rest
    of a page. Where there is such writing (see ``crossing``), they are shown the
    page a second time, turned, and each time asked for the upright lines only."""
    look = partial(_read_upright_lines, loaded, provider, settings, tell=tell)
    page = _blank_page(loaded)
    across = turned_writing(loaded.image)
    if across:
        tell("some writing runs up or down this page, so it is read twice, once turned")
        looks = []
        for way in (0, across):
            reading = look(turned=way, note=NOTE_CROSSED)
            if reading is None:  # upside down
                reading = look(turned=(way + 180) % 360, note=NOTE_CROSSED)
            looks.append(reading[0] if reading else [])
        if not looks[0] and turned_writing(loaded.image.rotate(90, expand=True)):
            looks[0], _ = look()  # nothing upright, it said, but the ink says otherwise
        page.lines = _both_looks(*looks)
        page.plain_text = page.text_from_lines()
    if not page.lines:
        page.lines, page.plain_text = look()
    page.read_by = getattr(provider, "model", "")
    tell("matching words to the page…")
    _place_on_ink(loaded, page.lines, settings)
    # Optional, purely additive: refine word *positions* with Tesseract. The
    # transcription above is already final; this only attaches Tesseract's
    # per-word boxes where it agrees, and can never change the text.
    if settings.refine_word_boxes and tesseract_client.is_available():
        tell("refining word positions (Tesseract)…")
        _refine_word_boxes(loaded.image, page.lines, settings)
    return page


def _read_upright_lines(
    loaded,
    provider: Transcriber,
    settings: Settings,
    *,
    turned: int = 0,
    note: str = "",
    tell: Callable[[str], None],
) -> tuple[list[TranscribedLine], str] | None:
    """What the AI service reads on a page that is first turned clockwise by
    ``turned`` degrees: its lines, placed on the page as it was, and its text.
    ``None`` if it answers, as ``note`` asks it to, that they are upside down."""
    service = provider_info(settings.provider).short_label
    if turned:
        loaded = replace(loaded, image=loaded.image.rotate(-turned, expand=True))
    image = loaded.for_upload(settings.max_dimension), "image/jpeg"
    text, cut_off, detected = "", False, None
    if settings.mode == "one_pass":
        tell(f"reading ({service})…")
        detected = provider.transcribe_with_boxes(*image, note=note)
    # Two passes, also when a crowded page didn't fit in the answer of one: its
    # text by itself takes far less room.
    if detected is None or provider.stopped_early:
        tell(f"transcribing ({service})…")
        text = provider.transcribe_text(*image, note=note)
        cut_off = provider.stopped_early
        if cut_off:
            tell(f"{service} stopped early, so the end of this page may be missing")
    if note:
        answer = text or "\n".join(line.text for line in detected or ())
        if _is_remark(answer.strip().partition("\n")[0], UPSIDE_DOWN):
            return None
        if _is_remark(answer, NOTHING_THERE) or not answer.strip():
            return [], ""
    if detected is None:
        tell(f"locating lines ({service})…")
        detected = provider.detect_lines(*image, note=note)
    if not text.strip():  # one pass, or nothing came of the first of two
        text = "\n".join(line.text for line in detected)
    w, h = loaded.image.size
    if note:
        # A line that runs up the image was to be left out. If its text is here all
        # the same, it gets no place, and ``_both_looks`` knows what to make of it.
        detected = [line for line in detected if not _runs_up_the_image(line, w, h)]
    lines = [
        TranscribedLine(
            text=p.text,
            box=normalized_to_pixel(p.box_2d, w, h).turned(-turned, w, h),
            turned=turned,
            position_estimated=p.is_interpolated,
            second_reading=p.second_reading,
            new_paragraph=p.new_paragraph,
            is_extra=p.is_extra,
        )
        for p in align_lines(text.splitlines(), detected)
    ]
    if cut_off:
        for line in [line for line in lines if not line.is_extra][-1:]:
            line.is_cut_off = True
    return lines, text


def _is_remark(answer: str, remark: str) -> bool:
    return answer.strip(" .\n\"'*[]()").upper() == remark


def _runs_up_the_image(line: LineBox, width: int, height: int) -> bool:
    y0, x0, y1, x1 = line.box_2d if len(line.box_2d) == 4 else (0, 0, 0, 0)
    return len(line.text.strip()) > 2 and abs(y1 - y0) * height > 1.5 * abs(x1 - x0) * width


def _both_looks(
    upright: list[TranscribedLine], across: list[TranscribedLine]
) -> list[TranscribedLine]:
    """The lines from both looks at a crossed page. Each was to leave out what runs
    up or down the image. Where one didn't, it has no place for that line, and the
    other's reading is the better one."""
    def repeated(line: TranscribedLine, others: list[TranscribedLine]) -> bool:
        return line.position_estimated and any(
            similarity(line.text, other.text) > 0.5 for other in others
        )

    across = [line for line in across if not repeated(line, upright)]
    upright = [line for line in upright if not repeated(line, across)]
    for line in across[:1]:
        line.new_paragraph = line.new_block = True
    return upright + across


def _place_on_ink(loaded, lines: list[TranscribedLine], settings: Settings) -> None:
    """Settle lines whose boxes are someone's estimate onto the writing itself,
    word by word. In place, local, and changes positions only."""
    for image, alike in each_way(loaded.image, lines):
        guessed = {i for i, line in enumerate(alike) if line.position_estimated}
        try:
            if len(guessed) == len(alike):  # only the text is known, no position at all
                found = _find_lines(image, alike)
            else:
                found = settle_on_ink(image, alike, estimated=guessed)
        except Exception:
            # Placement is a bonus on top of a paid-for transcription; a surprise in
            # one page image must never lose the text.
            log.exception("Could not match words to the page image for %s", loaded.output_stem)
            found = set()
        for i, line in enumerate(alike):
            line.position_estimated = i in guessed and i not in found
            line.confidence = (
                settings.interpolated_confidence if line.position_estimated
                else settings.word_confidence
            )
            for word in line.words or ():
                word.confidence = line.confidence


def _find_lines(image, lines: list[TranscribedLine]) -> set[int]:
    """Put lines that came without any position on the writing, in place. Returns
    the indexes of those that were found. The others, such as a "Page 2" that only
    the text has, get a place between their neighbours."""
    rough = guess_boxes(image, [line.text for line in lines])
    if not rough:
        return settle_on_ink(image, lines, estimated=range(len(lines)))
    boxes, nowhere = rough
    for line, box in zip(lines, boxes):
        line.box = box
    there = [i for i in range(len(lines)) if i not in nowhere]
    return {there[k] for k in settle_on_ink(image, [lines[i] for i in there])}


def _process_page_text_only(
    loaded, settings: Settings, tell: Callable[[str], None]
) -> PageResult:
    """Print, read by Tesseract on this computer: no AI service is asked."""
    tell("reading print (Tesseract)…")
    tesseract_client.require_available()
    page = _blank_page(loaded)
    page.lines = tesseract_client.transcribe_page(loaded.image, lang=_print_language(settings))
    page.plain_text = page.text_from_lines()
    return page


def _print_language(settings: Settings) -> str:
    """Reading print as if it were English is still better than not at all; the page
    says so (see ``print`` in the server's settings)."""
    return tesseract_client.code_of(settings.language) or "eng"


def _refine_word_boxes(
    page_image, lines: list[TranscribedLine], settings: Settings
) -> None:
    """In place: use Tesseract's word boxes wherever its reading agrees with the
    transcription. Line text is never touched. Words it can't read keep the boxes
    measured from the ink, and any per-line failure leaves that line as it was."""
    lang = _print_language(settings)
    for image, alike in each_way(page_image, lines):
        for line in alike:
            try:
                ocr_words = _tesseract_words_for_line(image, line.box, lang)
            except Exception:
                # Tesseract choking on one region must not lose that line's text.
                continue
            if not ocr_words:
                continue
            words = align_words(
                line.text,
                ocr_words,
                line.box,
                matched_conf=settings.word_confidence,
                fallback_conf=settings.interpolated_confidence,
                fallback=line.words,
            )
            # Tesseract on a hard hand can return nested or empty boxes.
            if line.words is None or word_boxes_sane([word.box for word in words], line.box):
                line.words = words


def _tesseract_words_for_line(
    page_image, line_box: PixelBox, lang: str
) -> list[OcrWord]:
    """OCR a small crop around ``line_box`` and return Tesseract's per-word boxes
    in page coordinates (PSM 7, since Gemini already isolated one line)."""
    # Pad a few pixels so we don't clip characters at the edges of Gemini's box.
    pad = 4
    x0 = max(0, line_box.x0 - pad)
    y0 = max(0, line_box.y0 - pad)
    x1 = min(page_image.width, line_box.x1 + pad)
    y1 = min(page_image.height, line_box.y1 + pad)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return []
    crop = page_image.crop((x0, y0, x1, y1))
    words: list[OcrWord] = []
    for tl in tesseract_client.transcribe_region(
        crop, lang=lang, psm=7, offset=(x0, y0)
    ):
        words.extend(tl.words or [])
    return words


# Document output kinds a run can write. An empty/unknown selection means "all of
# them", so the default (and a malformed request) still produces everything. Page
# images are deliberately not here -- they're internal scaffolding (the correction
# screen shows them and the searchable PDF embeds them), never a download.
OUTPUT_FORMATS = ("txt", "html", "hocr", "alto", "pdf")


def _wanted_outputs(outputs: Collection[str] | None) -> set[str]:
    """Normalize a requested output selection: empty/None -> every format."""
    if not outputs:
        return set(OUTPUT_FORMATS)
    wanted = {o for o in outputs if o in OUTPUT_FORMATS}
    return wanted or set(OUTPUT_FORMATS)


def _ocr_system(settings: Settings, pages: list[PageResult]) -> str:
    """What hOCR and ALTO say made the text: how, and by which models. Whoever
    uses these files years from now will want to know."""
    if settings.content_type != "handwriting":
        return f"CursBreaker ({settings.content_type})"
    refined = "+wordboxes" if settings.refine_word_boxes else ""
    models = dict.fromkeys(page.read_by for page in pages if page.read_by)
    return f"CursBreaker ({'; '.join([f'handwriting/{settings.mode}{refined}', *models])})"


def _finished_page(page: PageResult, loaded, settings: Settings) -> PageResult:
    """A page read from an hOCR file, on the image of the scan opened with it."""
    width, height = loaded.image.size
    if abs(page.width * height / (page.height * width) - 1) > 0.02:
        raise ValueError(
            f"Page {loaded.page_index + 1} has a different shape in the scan than in the "
            ".hocr file. Do they belong together?"
        )
    # Some programs only place whole lines. Our own first versions did too, and
    # split them evenly into words. Such a page is placed properly now.
    only_lines = all(
        not line.words
        or [(w.text, w.box) for w in line.words]
        == split_line_into_words(line.text, line.box, line.turned)
        for line in page.lines
    )
    page = page.resized(width, height)
    page.image_name = loaded.output_stem + _PAGE_IMAGE
    page.source = loaded.source_path.name
    if only_lines and not any(line.checked for line in page.lines):
        _place_on_ink(loaded, page.lines, settings)
    return page


def process_file(
    path: str | Path,
    provider: Transcriber | None,
    settings: Settings,
    out_dir: Path,
    *,
    report: StepReporter | None = None,
    should_cancel: CancelCheck | None = None,
    on_trouble: TroubleHandler | None = None,
    outputs: Collection[str] | None = None,
    skip_text_overlay: bool = False,
    stem: str | None = None,
    finished: FinishedText | None = None,
) -> FileResult:
    """Transcribe one file and write its outputs, named ``stem`` (default: the
    file's own name).

    Every page is saved in ``out_dir`` as soon as it has been read, and one that is
    there already isn't read again. If the person stops, the outputs are written with
    what there is; the rest can be read later, by calling this once more.

    With ``finished``, the text comes from there instead, to be corrected:
    ``provider`` isn't used and can be ``None``."""
    report = report or _noop
    service = patient(provider, on_trouble, should_cancel)
    service.say = report
    path = Path(path)
    stem = stem or path.stem
    # The user can opt (batch-wide) to keep the text layer of PDFs that already
    # carry one, rather than add ours: no second overlay, no size growth.
    skip_text_overlay = (
        skip_text_overlay and path.suffix.lower() in PDF_EXT and pdf_has_text_layer(path)
    )
    if not path.is_file():
        raise FileNotFoundError(
            f"{path.name} isn't where it was. Is it on a drive that isn't connected?"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    used_before = _usage(service)

    # Page count from cheap metadata (no rasterization), so a 48-page PDF doesn't
    # block here for a minute before the first cancel check -- pages are rendered
    # lazily, one per loop, with a cancel check before each.
    total = count_content_pages(path)
    result = FileResult(
        source_name=path.name, stem=stem, keeps_own_text=skip_text_overlay, n_pages=total,
    )
    if finished and len(finished.pages) != total:
        raise ValueError(
            f"The scan has {total} page(s), but its .hocr file has "
            f"{len(finished.pages)}. Do they belong together?"
        )
    if settings.content_type == "text" and not finished:
        tesseract_client.require_available()

    names = [name + _PAGE_IMAGE for name in page_stems(stem, total)]
    todo = [i for i, name in enumerate(names) if not _was_read(out_dir, name)]
    report(f"{total} page(s) to {'open' if finished else 'read'}", stage="load")
    if len(todo) < total:
        report(f"{total - len(todo)} of them read before", stage="load", done=total - len(todo))

    pages = iter_pages(
        path,
        preprocess=settings.preprocess and not finished,  # it helps the AI service, not people
        pdf_dpi=settings.pdf_dpi,
        stem=stem,
        pdf_widths=[p.width for p in finished.pages] if finished else None,
        wanted=todo,
    )
    try:
        while True:
            service.stop_if_wanted()  # before the next page is rendered, in ``next()``
            loaded = next(pages, None)
            if loaded is None:
                break
            number = loaded.page_index + 1
            if finished:
                page = _finished_page(finished.pages[number - 1], loaded, settings)
            else:
                page = _read_or_say_why(loaded, service, settings, report, number, total)
            number_lines(page)
            service.keep(partial(_keep_page, out_dir, loaded, page))
            report(
                f"Page {number}/{total} "
                + (f"couldn't be read: {page.problem}" if page.problem else "done"),
                stage="page_done", done=1,
            )
            if page.problem:
                _give_up_after_three(service, page.problem)
    except JobCancelled:
        pass  # what has been read is kept
    except Exception as exc:
        log.exception("Could not finish %s", path.name)
        result.error = str(exc) or type(exc).__name__
    finally:
        # Close the lazy renderer (releases the open PDF) if we bailed early.
        pages.close()

    kept = [name for name in names if _page_file(out_dir, name).exists()]
    page_results = [load_page(out_dir, name) for name in kept]
    result.n_left = total - len(kept)
    result.usage_by_model = _used_since(used_before, _usage(service))
    result.problems = [
        (i, page.problem) for i, page in enumerate(page_results, start=1) if page.problem
    ]
    if page_results and len(result.problems) == len(page_results) and not result.n_left:
        result.error = result.error or result.problems[0][1]  # nothing came of it
    if not page_results:
        return result

    wanted = _wanted_outputs(outputs)
    _labels = {
        "txt": "text", "html": "web page", "hocr": "hOCR", "alto": "ALTO",
        "pdf": "searchable PDF",
    }
    report(
        f"Writing outputs ({', '.join(_labels[f] for f in OUTPUT_FORMATS if f in wanted)})…",
        stage="write",
    )
    result.ocr_system = (
        finished.ocr_system if finished else _ocr_system(settings, page_results)
    )
    try:
        written = service.keep(partial(
            write_outputs,
            path, page_results, settings, out_dir, ocr_system=result.ocr_system,
            outputs=wanted, skip_text_overlay=skip_text_overlay, stem=stem,
        ))
    except JobCancelled:
        result.error = "Not saved, because the disk was full."
        return result
    result.txt_name = written.get("txt")
    result.html_name = written.get("html")
    result.hocr_name = written.get("hocr")
    result.alto_name = written.get("alto")
    result.pdf_name = written.get("pdf")
    result.n_lines = sum(len(p.lines) for p in page_results)
    result.image_names = kept
    result.progress = [p.progress() for p in page_results]
    if not result.error:
        report(f"Done: {len(kept)} page(s), {result.n_lines} line(s)", stage="file_done")
    return result


def _read_or_say_why(
    loaded, service: Patient, settings: Settings, report: StepReporter, number: int, total: int
) -> PageResult:
    """A page, or an empty one with the reason. One bad page is no reason to lose
    the others of its file."""
    try:
        page = process_page(
            loaded, service, settings, report=report, page_no=number, page_total=total
        )
    except JobCancelled:
        raise
    except Exception as exc:
        if isinstance(exc, Trouble) and exc.kind != "page":
            raise  # nobody is there to wait for (see ``Patient.tell``)
        if not isinstance(exc, Trouble):
            log.exception("Could not read page %d of %s", number, loaded.source_path.name)
        return _blank_page(loaded, problem=str(exc) or type(exc).__name__)
    service.failed_in_a_row = 0
    return page


def _give_up_after_three(service: Patient, why: str) -> None:
    """When page after page fails, the fault isn't with the pages. Ask, instead of
    going through hundreds of them in vain."""
    service.failed_in_a_row += 1
    if service.failed_in_a_row >= 3:
        service.failed_in_a_row = 0
        service.tell(Trouble(
            "stuck", f"Three pages in a row couldn't be read. About the last one: {why}"
        ))


def number_lines(page: PageResult) -> None:
    """Give every line the number that the correction screen knows it by."""
    for number, line in enumerate(page.lines, start=1):
        line.id = number


def _keep_page(out_dir: Path, loaded, page: PageResult) -> None:
    """Save a page: its image, which the correction screen shows (it is never offered
    as a download), and beside it its lines, so that a person can correct them and the
    outputs can be written again without another API call. The lines go last: a page
    counts as read once they are there."""
    loaded.image.save(out_dir / page.image_name, quality=95)
    save_page(out_dir, page)


def _was_read(out_dir: Path, image_name: str) -> bool:
    try:
        return not load_page(out_dir, image_name).problem
    except (OSError, ValueError):  # not there, or damaged
        return False


def _page_file(out_dir: Path, image_name: str) -> Path:
    return out_dir / f"{Path(image_name).stem}.json"


def save_page(out_dir: Path, page: PageResult) -> None:
    """Keep one page's lines beside its image. Internal, like the page images:
    never offered as a download."""
    write_whole(_page_file(out_dir, page.image_name), page.model_dump_json())


def load_page(out_dir: Path, image_name: str) -> PageResult:
    """Read back a page written by ``save_page``."""
    return PageResult.model_validate_json(_page_file(out_dir, image_name).read_text("utf-8"))


# A page that has been given another text keeps the one it had, to go back to.
def _other_file(out_dir: Path, image_name: str) -> Path:
    return out_dir / f"{Path(image_name).stem}.json.other"


def save_other(out_dir: Path, page: PageResult) -> None:
    write_whole(_other_file(out_dir, page.image_name), page.model_dump_json())


def load_other(out_dir: Path, image_name: str) -> PageResult | None:
    """The other text of a page, if there is one."""
    try:
        return PageResult.model_validate_json(_other_file(out_dir, image_name).read_text("utf-8"))
    except (OSError, ValueError):
        return None


def saved_image(out_dir: Path, image_name: str, source: Path, index: int) -> LoadedPage:
    """The image of a page that was read before, ready to be read again."""
    with Image.open(out_dir / image_name) as image:
        image.load()
    return LoadedPage(
        image=image, source_path=source, page_index=index, output_stem=Path(image_name).stem
    )


def write_outputs(
    path: Path,
    page_results: list[PageResult],
    settings: Settings,
    out_dir: Path,
    *,
    ocr_system: str,
    outputs: Collection[str] | None = None,
    skip_text_overlay: bool = False,
    stem: str | None = None,
) -> dict[str, str]:
    """Write the chosen output files for one source file and return their names by
    format. ``skip_text_overlay`` passes a PDF through as it is.

    Makes no API call, so it also serves to write them again after a person has
    corrected the pages. ``path`` can then be the searchable PDF written before,
    whose text is replaced: much quicker than starting from the scan again."""
    wanted = _wanted_outputs(outputs)
    stem = stem or path.stem
    names: dict[str, str] = {}
    described = {"title": stem, "language": settings.language}
    # A line someone has emptied while correcting has nothing to say.
    page_results = [
        p.model_copy(update={"lines": p.lines_without(lambda line: not line.text.strip())})
        for p in page_results
    ]

    if "txt" in wanted:
        names["txt"] = f"{stem}.txt"
        txt = "\n\n".join(p.plain_text.strip() for p in page_results)
        (out_dir / names["txt"]).write_text(txt, "utf-8")

    if "html" in wanted:
        names["html"] = f"{stem}.html"
        (out_dir / names["html"]).write_text(
            build_reading_copy(page_results, ocr_system=ocr_system, **described), "utf-8"
        )

    if "hocr" in wanted:
        names["hocr"] = f"{stem}.hocr"
        (out_dir / names["hocr"]).write_bytes(
            build_hocr(page_results, ocr_system=ocr_system, language=settings.language)
        )

    # ALTO XML carries the same line/word geometry as hOCR in the Library of
    # Congress's preservation format, for ALTO/METS-based repositories.
    if "alto" in wanted:
        names["alto"] = f"{stem}.alto.xml"
        (out_dir / names["alto"]).write_bytes(
            build_alto(page_results, ocr_system=ocr_system, language=settings.language)
        )

    if "pdf" in wanted:
        names["pdf"] = f"{stem}.pdf"
        pdf_out = out_dir / names["pdf"]
        if path.suffix.lower() in PDF_EXT:
            if skip_text_overlay:
                shutil.copyfile(path, pdf_out)
            else:
                # Overlay the text on the *original* PDF -- original image quality,
                # page sizes and orientation preserved, no re-rasterization.
                write_searchable_pdf_over_source(path, page_results, pdf_out, **described)
        else:
            # Embed the original source image(s) untouched (JPEG byte-for-byte;
            # others full-resolution and lossless) -- not the downscaled/enhanced
            # OCR render -- and overlay the text.
            write_searchable_pdf_from_images(
                load_output_images(path), page_results, pdf_out, **described
            )
    return names


def _usage(service: Transcriber) -> dict[str, TokenUsage]:
    """A copy of what a service has been paid for so far, by model."""
    used = getattr(service, "usage_by_model", None) or {}
    return {model: usage.model_copy() for model, usage in used.items()}


def _used_since(before: dict[str, TokenUsage], now: dict[str, TokenUsage]) -> dict[str, TokenUsage]:
    """What was added in between."""
    added = {model: usage - before.get(model, TokenUsage()) for model, usage in now.items()}
    return {model: usage for model, usage in added.items() if usage.calls}


def output_stems(paths: list[str | Path], page_counts: list[int] | None = None) -> list[str]:
    """What to call each file's outputs: its own name, with ``_2``, ``_3``... where
    that is taken, so that one file can't overwrite another. It can be taken by a
    file of the same name from another folder, or by a page of a longer file
    (``ledger_page_0001``)."""
    counts = page_counts or [1] * len(paths)
    stems = [""] * len(paths)
    taken: set[str] = set()
    for i in sorted(range(len(paths)), key=lambda i: counts[i] <= 1):  # longer files first
        name = stem = Path(paths[i]).stem
        n = 1
        while name.lower() in taken:
            n += 1
            name = f"{stem}_{n}"
        stems[i] = name
        taken.add(name.lower())
        if counts[i] > 1:
            taken.update(page_stem(name, k).lower() for k in range(counts[i]))
    return stems


def process_batch(
    paths: list[str | Path],
    provider: Transcriber | None,
    settings: Settings,
    out_dir: Path,
    report: Reporter | None = None,
    units_total: int = 0,
    unit_counts: list[int] | None = None,
    should_cancel: CancelCheck | None = None,
    on_trouble: TroubleHandler | None = None,
    outputs: Collection[str] | None = None,
    skip_text_overlay: bool = False,
    finished: dict[Path, FinishedText] | None = None,
    stems: list[str] | None = None,
    on_file: Callable[[int, FileResult], None] | None = None,
) -> list[FileResult]:
    """Transcribe each file, emitting a ``ProgressEvent`` per step to ``report``.
    The result has an entry for every file, also for those that weren't begun
    because the person stopped.

    ``units_total`` is the total page count across the batch (the bar is
    page-driven); the running "pages done" counter advances on each ``page_done``
    step. ``unit_counts`` is the per-file page budget (the up-front estimate whose
    sum is ``units_total``); when given, the page counter is reconciled to that
    budget at each file boundary so a file that errors -- or renders fewer pages
    than its metadata promised -- can't strand the bar below 100% (the symptom
    being a counter frozen at e.g. 558/830 while the log keeps flowing through the
    remaining files). Messages are prefixed with the filename only when the batch
    has more than one file. ``should_cancel`` (checked between files and pages) and
    ``on_trouble`` can stop the batch (see ``Patient``). ``finished``
    has the text of files that were transcribed before (see ``process_file``).
    ``stems`` are the names for the outputs, if they have been given before.
    ``on_file`` gets each file's place in ``paths`` and its result as soon as there
    is one."""
    results: list[FileResult] = []
    total = len(paths)
    units_done = 0  # pages completed across the whole batch
    budgeted = 0    # cumulative page budget of every file we've started
    stems = stems or output_stems(paths, unit_counts)
    service = patient(provider, on_trouble, should_cancel)

    def tell(message: str, stage: str, index: int = 0) -> None:
        if report:
            report(ProgressEvent(
                message=message, stage=stage, file_index=index, file_total=total,
                file_name=Path(paths[index]).name if paths else "",
                units_done=units_done, units_total=units_total,
            ))

    for idx, path in enumerate(paths):
        name = Path(path).name
        pages = unit_counts[idx] if unit_counts else 0
        try:
            service.stop_if_wanted()
        except JobCancelled:
            pages = pages or count_content_pages(path)
            results.append(
                FileResult(source_name=name, stem=stems[idx], n_pages=pages, n_left=pages)
            )
            continue

        # A per-file line emitter that injects file context + the running page
        # counter, which advances before the event is built, so that ``units_done``
        # reflects the just-finished page.
        def report_line(message, *, stage="page", done=0, _idx=idx, _name=name):
            nonlocal units_done
            units_done += done
            tell((f"{_name} · " if total > 1 else "") + message, stage, _idx)

        budgeted += pages
        try:
            result = process_file(
                path, service, settings, out_dir,
                report=report_line, outputs=outputs, skip_text_overlay=skip_text_overlay,
                stem=stems[idx],
                finished=finished.get(Path(path)) if finished else None,
            )
        except Exception as exc:  # it can't even be opened
            log.exception("Could not process %s", name)
            result = FileResult(
                source_name=name, stem=stems[idx], n_pages=pages, error=str(exc),
            )
        if result.error:
            report_line(f"Failed: {result.error}", stage="error")
        if unit_counts and not service.stopped:
            units_done = max(units_done, budgeted)
        results.append(result)
        if on_file:
            on_file(idx, result)

    if service.stopped:
        tell("Stopped. What has been read is kept.", "stopped", max(0, total - 1))
    elif total > 1:
        tell("All files complete.", "batch_done", total - 1)
    return results


# --------------------------------------------------------------------------- #
# What a run will cost
# --------------------------------------------------------------------------- #
# Tokens that are written about a page. Nothing that could be measured beforehand
# tells how many: it depends on how much is written on it. Old letters came to
# 470-1,100 with positions; a ledger or a newspaper page has several times as much
# text. So the estimate is a range, from a short letter to a crowded page.
_TEXT_TOKENS = {"one_pass": (500, 3000), "two_pass": (800, 4200)}
_THINKING_TOKENS = 2400  # at most, per question, for a model that has to think a little
_PROMPT_TOKENS = 400


def estimate_usage(paths: list[str | Path], settings: Settings) -> dict:
    """What reading these files will cost, before anything is sent. It is worked out
    on this computer, from the size of the pages and the published prices, so it
    needs neither a key nor a connection."""
    questions = 0
    if settings.content_type == "handwriting":
        questions = 2 if settings.mode == "two_pass" else 1
    pages = tokens_in = 0
    for path in paths:
        count = count_content_pages(path)
        pages += count
        if questions:
            try:
                width, height = page_size(path, dpi=settings.pdf_dpi)
            except Exception:  # it will be reported when its turn comes
                width, height = 2000, 2576
            shrink = min(1.0, (settings.max_dimension or 10**6) / max(width, height, 1))
            per_image = image_tokens(
                settings.provider, round(width * shrink), round(height * shrink),
                settings.media_resolution,
            )
            tokens_in += count * questions * (per_image + _PROMPT_TOKENS)

    entry = pricing_for(settings.model)
    low, high = _TEXT_TOKENS.get(settings.mode, _TEXT_TOKENS["one_pass"])
    thinks = settings.thinking_level or (entry.least_thinking if entry else "low")
    if thinks != "minimal":
        high += questions * _THINKING_TOKENS

    def cost(per_page: int) -> float | None:
        if not (entry and questions):
            return None
        return cost_for(entry, TokenUsage(
            input=tokens_in, output=pages * per_page, calls=pages * questions,
        ))

    info = provider_info(settings.provider)
    return {
        "files": len(paths),
        "pages": pages,
        "billable": bool(questions),
        "on_plan": bool(questions) and on_plan(settings),  # nothing to pay for a page
        "provider": info.id,
        "provider_label": info.label,
        "company": info.company,
        "model": settings.model,
        "model_label": entry.label if entry else settings.model,
        "cost_low": cost(low),
        # Nobody can say how long a model will think if it is told to think longer.
        "cost_high": cost(high) if thinks in ("minimal", "low") else None,
        "free_possible": bool(entry and entry.free),
        "free_per_day": entry.free_per_day if entry else 0,  # pages, 0 = nobody knows
        "prices_as_of": PRICES_AS_OF,
        "pricing_url": info.pricing_url,
    }
