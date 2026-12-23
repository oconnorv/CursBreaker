"""Batch orchestration: input files -> .txt + .hocr (+ page PNGs).

Outputs are written to a dedicated directory (the web server uses a per-job temp
dir) so the user's source files are never touched or overwritten. Each page is
re-rendered to PNG at the dimensions the bounding boxes refer to, so the
``.hocr`` and its image always pair correctly and travel together.
"""

from __future__ import annotations

import errno
import logging
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Callable, Collection

from .align import align_lines, align_words, similarity
from .alto import build_alto
from .config import Settings
from .crossing import each_way, turned_writing
from .gemini_client import TranscriptionProvider
from .hocr import build_hocr, normalized_to_pixel, split_line_into_words, word_boxes_sane
from .images import (
    PDF_EXT,
    blank_png,
    count_content_pages,
    iter_pages,
    load_output_images,
    load_pages,
    page_stem,
    pdf_has_text_layer,
)
from .ink import settle_on_ink
from .models import (
    FinishedText,
    LineBox,
    OcrWord,
    PageResult,
    PixelBox,
    TokenUsage,
    TranscribedLine,
)
from .pricing import PRICES_AS_OF, cost_for, effective_rates, pricing_for
from .prompts import NOTE_CROSSED, NOTHING_THERE, UPSIDE_DOWN
from .providers import provider_info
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
    ("load" | "page" | "page_done" | "write" | "file_done" | "error" |
    "batch_done") and ``message`` is the human line shown in the activity log."""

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
# ``report(message, *, stage="page")`` built by process_batch (which injects the
# file context and the running page counter). Defaults to a no-op everywhere so
# direct callers (e.g. tests) need not pass one.
StepReporter = Callable[..., None]


def _noop(*_args, **_kwargs) -> None:
    pass


# Cooperative-cancellation predicate, checked at page/file boundaries (a
# synchronous Gemini call can't be interrupted mid-flight).
CancelCheck = Callable[[], bool]


class JobCancelled(Exception):
    """Raised inside ``process_file`` when ``should_cancel()`` turns true, so the
    partially-processed file is abandoned cleanly (not recorded as an error)."""


# Invoked when a file's output write fails because the disk is full. It BLOCKS
# until the user decides, then returns "resume" (space freed -> retry the file)
# or "end" (stop now, keep the files already saved). A full disk is a whole-job
# condition, not one bad file, so the batch must pause -- not silently skip every
# remaining file (writing nothing, still spending API tokens) as it used to.
DiskFullHandler = Callable[[], str]


def _is_disk_full(exc: BaseException) -> bool:
    """True if ``exc`` -- or any error it wraps -- is an ENOSPC "no space left on
    device". Output writes (page PNGs, txt/hOCR/ALTO/PDF) can surface it from deep
    inside Pillow/pikepdf, so walk the ``__cause__``/``__context__`` chain."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, OSError) and cur.errno == errno.ENOSPC:
            return True
        cur = cur.__cause__ or cur.__context__
    return False

# Pre-flight output-token estimate, per page, as a LOW-HIGH range. Output is
# genuinely unpredictable before a page is read: it scales with how much text is
# on the page (sparse page -> little output -> cheaper; dense page -> lots ->
# pricier), and nothing measurable up front predicts it -- real handwriting docs
# we measured ran ~3,900-8,000 output tokens/page in two-pass at the SAME
# input/page. So rather than a single number that's ~2x off for some documents,
# we estimate a range that brackets the realistic spread; the UI shows it as a
# range and explains that denser pages cost more. One-pass makes a single
# structured call (~0.6x of two-pass, which also emits the plain text on its own
# first call).
_EST_OUTPUT_PER_PAGE_LOW = {"two_pass": 3000, "one_pass": 1800}
_EST_OUTPUT_PER_PAGE_HIGH = {"two_pass": 9000, "one_pass": 5400}


@dataclass
class FileResult:
    source_name: str
    stem: str = ""  # what its outputs are called, without the extension
    ocr_system: str = ""  # what hOCR and ALTO say made its text
    keeps_own_text: bool = False  # its PDF was passed through, without our text
    n_pages: int = 0
    n_lines: int = 0
    txt_name: str | None = None
    hocr_name: str | None = None
    alto_name: str | None = None
    pdf_name: str | None = None
    image_names: list[str] = field(default_factory=list)
    progress: list[dict[str, int]] = field(default_factory=list)  # PageResult.progress, per page
    error: str | None = None
    # Tokens this file was billed for (zero for Printed-only mode).
    token_usage: TokenUsage = field(default_factory=TokenUsage)

    @property
    def names(self) -> dict[str, str]:
        """The output files that were written, by format."""
        written = {
            "txt": self.txt_name, "hocr": self.hocr_name,
            "alto": self.alto_name, "pdf": self.pdf_name,
        }
        return {kind: name for kind, name in written.items() if name}


def process_page(
    loaded,
    provider: TranscriptionProvider,
    settings: Settings,
    *,
    report: StepReporter | None = None,
    page_no: int = 0,
    page_total: int = 0,
    should_cancel: CancelCheck | None = None,
) -> PageResult:
    report = report or _noop
    # A cancel that landed while this page was rendering is caught here, before
    # the expensive transcription call is made.
    if should_cancel and should_cancel():
        raise JobCancelled()
    content = (settings.content_type or "handwriting").lower()
    if content == "text":
        return _process_page_text_only(
            loaded, settings, report=report, page_no=page_no, page_total=page_total
        )
    if content == "mixed":
        # Retired alias: "Gemini text + Tesseract" is now handwriting with word-
        # box refinement. Defensive, in case an un-migrated value reaches here.
        settings = settings.model_copy(
            update={"content_type": "handwriting", "refine_word_boxes": True}
        )
    return _process_page_handwriting(
        loaded, provider, settings,
        report=report, page_no=page_no, page_total=page_total,
        should_cancel=should_cancel,
    )


def _process_page_handwriting(
    loaded,
    provider: TranscriptionProvider,
    settings: Settings,
    *,
    report: StepReporter | None = None,
    page_no: int = 0,
    page_total: int = 0,
    should_cancel: CancelCheck | None = None,
) -> PageResult:
    """Transcription by the AI service (one-pass, or two-pass with line alignment).
    Its text is always authoritative; when ``refine_word_boxes`` is set and
    Tesseract is available, real per-word boxes are layered on afterwards.

    These services leave out most of what is written at right angles to the rest
    of a page. Where there is such writing (see ``crossing``), they are shown the
    page a second time, turned, and each time asked for the upright lines only."""
    report = report or _noop

    def tell(message: str) -> None:
        report(f"Page {page_no}/{page_total} · {message}", stage="page")

    look = partial(
        _read_upright_lines, loaded, provider, settings, tell=tell, should_cancel=should_cancel
    )
    page = PageResult(
        image_name=f"{loaded.output_stem}.png",
        width=loaded.sent_width,
        height=loaded.sent_height,
        lines=[],
        plain_text="",
    )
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
    provider: TranscriptionProvider,
    settings: Settings,
    *,
    turned: int = 0,
    note: str = "",
    tell: Callable[[str], None],
    should_cancel: CancelCheck | None = None,
) -> tuple[list[TranscribedLine], str] | None:
    """What the AI service reads on a page that is first turned clockwise by
    ``turned`` degrees: its lines, placed on the page as it was, and its text.
    ``None`` if it answers, as ``note`` asks it to, that they are upside down."""
    service = provider_info(settings.provider).short_label
    if turned:
        loaded = replace(loaded, image=loaded.image.rotate(-turned, expand=True))
    png = loaded.to_png_bytes()

    # Checked between the (billed) calls, so the user isn't charged for a request
    # they no longer want, and before the local placement work.
    def stop_if_cancelled() -> None:
        if should_cancel and should_cancel():
            raise JobCancelled()

    text, cut_off, detected = "", False, None
    if settings.mode == "one_pass":
        tell(f"transcribing + locating ({service})…")
        detected = provider.transcribe_with_boxes(png, note=note)
        stop_if_cancelled()
    # Two passes, also when a crowded page didn't fit in the answer of one: its
    # text by itself takes far less room.
    if detected is None or provider.stopped_early:
        tell(f"transcribing ({service})…")
        text = provider.transcribe_text(png, note=note)
        cut_off = provider.stopped_early
        if cut_off:
            tell(f"{service} stopped early, so the end of this page may be missing")
        stop_if_cancelled()
    if note:
        answer = text or "\n".join(line.text for line in detected or ())
        if _is_remark(answer.strip().partition("\n")[0], UPSIDE_DOWN):
            return None
        if _is_remark(answer, NOTHING_THERE) or not answer.strip():
            return [], ""
    if detected is None:
        tell(f"locating lines ({service})…")
        detected = provider.detect_lines(png, note=note)
        stop_if_cancelled()
    if not text.strip():  # one pass, or nothing came of the first of two
        text = "\n".join(line.text for line in detected)
    w, h = loaded.sent_width, loaded.sent_height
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


def _process_page_text_only(
    loaded,
    settings: Settings,
    *,
    report: StepReporter | None = None,
    page_no: int = 0,
    page_total: int = 0,
) -> PageResult:
    """Print, read by Tesseract on this computer: no AI service is asked."""
    report = report or _noop
    report(f"Page {page_no}/{page_total} · reading text (Tesseract)…", stage="page")
    tesseract_client.require_available()
    page = PageResult(
        image_name=f"{loaded.output_stem}.png",
        width=loaded.sent_width,
        height=loaded.sent_height,
        lines=tesseract_client.transcribe_page(loaded.image, lang=settings.tesseract_language),
        plain_text="",
    )
    page.plain_text = page.text_from_lines()
    return page


def _refine_word_boxes(
    page_image, lines: list[TranscribedLine], settings: Settings
) -> None:
    """In place: use Tesseract's word boxes wherever its reading agrees with the
    transcription. Line text is never touched. Words it can't read keep the boxes
    measured from the ink, and any per-line failure leaves that line as it was."""
    for image, alike in each_way(page_image, lines):
        for line in alike:
            try:
                ocr_words = _tesseract_words_for_line(image, line.box, settings)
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
    page_image, line_box: PixelBox, settings: Settings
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
        crop, lang=settings.tesseract_language, psm=7, offset=(x0, y0)
    ):
        words.extend(tl.words or [])
    return words


# Document output kinds a run can write. An empty/unknown selection means "all of
# them", so the default (and a malformed request) still produces everything. Page
# images are deliberately not here -- they're internal scaffolding (the correction
# screen shows them and the searchable PDF embeds them), never a download.
OUTPUT_FORMATS = ("txt", "hocr", "alto", "pdf")


def _wanted_outputs(outputs: Collection[str] | None) -> set[str]:
    """Normalize a requested output selection: empty/None -> every format."""
    if not outputs:
        return set(OUTPUT_FORMATS)
    wanted = {o for o in outputs if o in OUTPUT_FORMATS}
    return wanted or set(OUTPUT_FORMATS)


def _ocr_system(settings: Settings) -> str:
    """What hOCR and ALTO say made the text."""
    content = settings.content_type or "handwriting"
    if content == "text":
        return "CursBreaker (text)"
    refined = "+wordboxes" if settings.refine_word_boxes else ""
    return f"CursBreaker ({content}/{settings.mode}{refined})"


def _finished_page(page: PageResult, loaded, settings: Settings) -> PageResult:
    """A page read from an hOCR file, on the image of the scan opened with it."""
    width, height = loaded.sent_width, loaded.sent_height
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
    page.image_name = f"{loaded.output_stem}.png"
    if only_lines and not any(line.checked for line in page.lines):
        _place_on_ink(loaded, page.lines, settings)
    return page


def process_file(
    path: str | Path,
    provider: TranscriptionProvider,
    settings: Settings,
    out_dir: Path,
    *,
    report: StepReporter | None = None,
    should_cancel: CancelCheck | None = None,
    outputs: Collection[str] | None = None,
    skip_text_overlay: bool = False,
    stem: str | None = None,
    finished: FinishedText | None = None,
) -> FileResult:
    """Transcribe one file and write its outputs, named ``stem`` (default: the
    file's own name). With ``finished``, the text comes from there instead, to be
    corrected: ``provider`` isn't used and can be ``None``."""
    report = report or _noop
    path = Path(path)
    stem = stem or path.stem
    # The user can opt (batch-wide) to keep the text layer of PDFs that already
    # carry one, rather than add ours: no second overlay, no size growth.
    skip_text_overlay = (
        skip_text_overlay and path.suffix.lower() in PDF_EXT and pdf_has_text_layer(path)
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    # Which document outputs to write (empty/None -> all).
    wanted = _wanted_outputs(outputs)

    # Snapshot the provider's running token total so we can report exactly what
    # *this* file added (the provider is shared across a batch).
    usage_before = _provider_usage(provider)

    report("Loading…", stage="load")
    # Page count from cheap metadata (no rasterization), so a 48-page PDF doesn't
    # block here for a minute before the first cancel check -- pages are rendered
    # lazily, one per loop, with a cancel check before each.
    total_pages = count_content_pages(path)
    report(f"{total_pages} page(s) to {'open' if finished else 'transcribe'}", stage="load")
    if finished and len(finished.pages) != total_pages:
        raise ValueError(
            f"The scan has {total_pages} page(s), but its .hocr file has "
            f"{len(finished.pages)}. Do they belong together?"
        )

    page_results: list[PageResult] = []
    image_names: list[str] = []  # page PNGs -- internal, for the correction screen
    pages = iter_pages(
        path,
        preprocess=settings.preprocess and not finished,  # it helps the AI service, not people
        max_dimension=settings.max_dimension,
        pdf_dpi=settings.pdf_dpi,
        stem=stem,
        pdf_widths=[p.width for p in finished.pages] if finished else None,
    )
    i = 0
    try:
        while True:
            # Cooperative cancellation, checked BEFORE rendering the next page
            # (the render happens inside next()). A second check inside
            # process_page catches a cancel that lands mid-render, before the
            # expensive transcription. Either abandons this file's partial work.
            if should_cancel and should_cancel():
                raise JobCancelled()
            try:
                loaded = next(pages)
            except StopIteration:
                break
            i += 1
            if finished:
                page = _finished_page(finished.pages[i - 1], loaded, settings)
            else:
                page = process_page(
                    loaded, provider, settings,
                    report=report, page_no=i, page_total=total_pages,
                    should_cancel=should_cancel,
                )
            # Positions in pixels of the user's scan, not of the smaller copy that
            # is sent when a maximum image size is set.
            page = page.resized(loaded.orig_width, loaded.orig_height)
            page_results.append(page)
            # Always write the page PNG: the correction screen shows it. It is
            # never offered as a download (derivative images are out of scope),
            # but it lives in the per-job temp workspace.
            png_name = f"{loaded.output_stem}.png"
            loaded.image.save(out_dir / png_name, compress_level=1)  # temporary: quick, not small
            image_names.append(png_name)
            # Its lines go beside it, so a person can correct them afterwards and
            # the outputs can be written again without another API call.
            for number, line in enumerate(page.lines, start=1):
                line.id = number
            save_page(out_dir, page)
            # A page counts as "done" (advancing the bar) once it's transcribed;
            # process_batch increments the global page counter on this stage.
            report(f"Page {i}/{total_pages} done", stage="page_done")
    finally:
        # Close the lazy renderer (releases the open PDF) if we bailed early.
        pages.close()

    _labels = {"txt": "text", "hocr": "hOCR", "alto": "ALTO", "pdf": "searchable PDF"}
    writing = [_labels[f] for f in OUTPUT_FORMATS if f in wanted]
    report(
        f"Writing outputs ({', '.join(writing)})…" if writing else "Finalizing…",
        stage="write",
    )
    ocr_system = finished.ocr_system if finished else _ocr_system(settings)
    names = write_outputs(
        path, page_results, settings, out_dir, ocr_system=ocr_system,
        outputs=wanted, skip_text_overlay=skip_text_overlay, stem=stem,
    )
    n_pages = len(page_results)
    n_lines = sum(len(p.lines) for p in page_results)
    report(f"Done — {n_pages} page(s), {n_lines} line(s)", stage="file_done")
    return FileResult(
        source_name=path.name,
        stem=stem,
        ocr_system=ocr_system,
        keeps_own_text=skip_text_overlay,
        n_pages=n_pages,
        n_lines=n_lines,
        txt_name=names.get("txt"),
        hocr_name=names.get("hocr"),
        alto_name=names.get("alto"),
        pdf_name=names.get("pdf"),
        image_names=image_names,
        progress=[p.progress() for p in page_results],
        token_usage=_provider_usage(provider) - usage_before,
    )


def _page_file(out_dir: Path, image_name: str) -> Path:
    return out_dir / f"{Path(image_name).stem}.json"


def write_whole(path: Path, text: str) -> None:
    """Write a file completely or not at all, so that a full disk can't destroy
    what it already held."""
    partial = path.with_name(path.name + ".tmp")
    try:
        partial.write_text(text, "utf-8")
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)


def save_page(out_dir: Path, page: PageResult) -> None:
    """Keep one page's lines beside its image. Internal, like the page images:
    never offered as a download."""
    write_whole(_page_file(out_dir, page.image_name), page.model_dump_json())


def load_page(out_dir: Path, image_name: str) -> PageResult:
    """Read back a page written by ``save_page``."""
    return PageResult.model_validate_json(_page_file(out_dir, image_name).read_text("utf-8"))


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
    # A line someone has emptied while correcting has nothing to say.
    page_results = [
        p.model_copy(update={"lines": p.lines_without(lambda line: not line.text.strip())})
        for p in page_results
    ]

    if "txt" in wanted:
        names["txt"] = f"{stem}.txt"
        txt = "\n\n".join(p.plain_text.strip() for p in page_results)
        (out_dir / names["txt"]).write_text(txt, "utf-8")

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
                write_searchable_pdf_over_source(path, page_results, pdf_out)
        else:
            # Embed the original source image(s) untouched (JPEG byte-for-byte;
            # others full-resolution and lossless) -- not the downscaled/enhanced
            # OCR render -- and overlay the text.
            write_searchable_pdf_from_images(
                load_output_images(path, dpi=settings.pdf_dpi), page_results, pdf_out
            )
    return names


def _provider_usage(provider: TranscriptionProvider) -> TokenUsage:
    """A copy of a provider's running token total, or an empty one if the
    provider doesn't track usage (keeps callers defensive)."""
    usage = getattr(provider, "usage", None)
    if isinstance(usage, TokenUsage):
        return usage.model_copy()
    return TokenUsage()


def _output_stems(paths: list[str | Path], page_counts: list[int] | None = None) -> list[str]:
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
    provider: TranscriptionProvider,
    settings: Settings,
    out_dir: Path,
    report: Reporter | None = None,
    units_total: int = 0,
    unit_counts: list[int] | None = None,
    should_cancel: CancelCheck | None = None,
    on_disk_full: DiskFullHandler | None = None,
    outputs: Collection[str] | None = None,
    skip_text_overlay: bool = False,
    finished: dict[Path, FinishedText] | None = None,
) -> list[FileResult]:
    """Transcribe each file, emitting a ``ProgressEvent`` per step to ``report``.

    ``units_total`` is the total page count across the batch (the bar is
    page-driven); the running "pages done" counter advances on each ``page_done``
    step. ``unit_counts`` is the per-file page budget (the up-front estimate whose
    sum is ``units_total``); when given, the page counter is reconciled to that
    budget at each file boundary so a file that errors -- or renders fewer pages
    than its metadata promised -- can't strand the bar below 100% (the symptom
    being a counter frozen at e.g. 558/830 while the log keeps flowing through the
    remaining files). Messages are prefixed with the filename only when the batch
    has more than one file. ``should_cancel`` (checked between files and pages)
    stops the batch cooperatively; files already finished keep their outputs.
    ``on_disk_full`` (if given) is called when a write fails for lack of disk
    space: it blocks until the user resumes (retry the file) or stops, so the
    batch doesn't burn through the rest of the files saving nothing. ``finished``
    has the text of files that were transcribed before (see ``process_file``)."""
    results: list[FileResult] = []
    total = len(paths)
    state = {"done": 0}  # pages completed across the whole batch
    cancelled = False
    ended = False        # user chose "stop" at a disk-full pause: finish early
    budgeted = 0         # cumulative page budget of every file we've started
    stems = _output_stems(paths, unit_counts)

    for idx, path in enumerate(paths):
        name = Path(path).name
        prefix = f"{name} · " if total > 1 else ""

        # A per-file line emitter that injects file context + the running page
        # counter. ``page_done`` advances the global counter before the event is
        # built, so ``units_done`` reflects the just-finished page.
        def report_line(message, *, stage="page", _idx=idx, _name=name, _prefix=prefix):
            if stage == "page_done":
                state["done"] += 1
            if report:
                report(ProgressEvent(
                    message=_prefix + message, stage=stage,
                    file_index=_idx, file_total=total, file_name=_name,
                    units_done=state["done"], units_total=units_total,
                ))

        if should_cancel and should_cancel():  # stop before starting a new file
            cancelled = True
            break
        budgeted += unit_counts[idx] if unit_counts else 0

        while True:  # retry this file if a disk-full pause is resolved by "resume"
            try:
                results.append(
                    process_file(
                        path, provider, settings, out_dir,
                        report=report_line, should_cancel=should_cancel,
                        outputs=outputs, skip_text_overlay=skip_text_overlay,
                        stem=stems[idx],
                        finished=finished.get(Path(path)) if finished else None,
                    )
                )
            except JobCancelled:  # cancelled mid-file: drop the partial file, stop
                cancelled = True
            except Exception as exc:
                # A full disk affects every remaining file. Don't quietly skip and
                # march through the rest of the batch saving nothing (and still
                # spending API tokens): pause, let the user free space and resume,
                # or stop with what's already saved.
                if on_disk_full is not None and _is_disk_full(exc):
                    report_line(
                        "Paused — no space left on the disk. Free up space, then "
                        "Resume, or Stop to keep the files already finished.",
                        stage="paused",
                    )
                    if on_disk_full() == "resume":   # blocks until the user decides
                        report_line(f"Resuming — retrying {name}.", stage="page")
                        continue                     # re-attempt the same file
                    ended = True                     # user chose to stop
                    results.append(
                        FileResult(source_name=name, error="Not saved — the disk was full.")
                    )
                else:
                    # A non-disk error is one bad file: record it and move on. It
                    # emits no "page_done" but was counted in the total, so advance
                    # the counter past its budget (monotonic max) instead of letting
                    # the bar stall on pages that will never report done.
                    results.append(FileResult(source_name=name, error=str(exc)))
                    if unit_counts:
                        state["done"] = max(state["done"], budgeted)
                    report_line(f"Failed: {exc}", stage="error")
            else:
                # Reconcile any drift between the page budget and what actually
                # rendered (metadata can over-count), so the bar tracks real
                # progress across a long batch and still reaches 100% at the end.
                if unit_counts:
                    state["done"] = max(state["done"], budgeted)
            break  # leave the retry loop unless we 'continue'd above

        if cancelled or ended:
            break

    completed = sum(1 for r in results if r.error is None)
    if report and cancelled:
        report(ProgressEvent(
            message="Cancelled.", stage="cancelled",
            file_index=0, file_total=total,
            file_name=Path(paths[0]).name if paths else "",
            units_done=state["done"], units_total=units_total,
        ))
    elif report and ended:
        report(ProgressEvent(
            message=(f"Stopped — out of disk space. {completed} file(s) finished "
                     "and ready to download."),
            stage="stopped",
            file_index=max(0, total - 1), file_total=total,
            file_name=Path(paths[-1]).name if paths else "",
            units_done=state["done"], units_total=units_total,
        ))
    elif report and total > 1:
        report(ProgressEvent(
            message="All files complete.", stage="batch_done",
            file_index=max(0, total - 1), file_total=total,
            file_name=Path(paths[-1]).name if paths else "",
            units_done=state["done"], units_total=units_total,
        ))
    return results


def estimate_usage(
    paths: list[str | Path],
    provider: TranscriptionProvider,
    settings: Settings,
) -> dict:
    """Pre-flight token/cost estimate for a set of files -- before any
    transcription runs, so the user can decide whether to proceed.

    *Input* tokens (dominated by the page image) are measured with the
    provider's free ``count_tokens`` on the first page of each file and scaled by
    the page count -- fast, and exact enough that the user can sanity-check the
    bill. *Output* tokens can't be known until the text is generated, so they use
    a single, surfaced per-call assumption. Two-pass sends the image twice, so it
    counts two calls per page; Printed-only runs make no API call and estimates
    to zero. The returned dict is clearly labelled as an estimate by the UI,
    which also shows the per-million prices used.

    Not every provider can do the input half: OpenAI exposes no free
    token-counting endpoint, so ``input_measured`` comes back False and the
    input figure is 0 rather than a number nobody measured. The UI says so
    instead of presenting a suspiciously cheap total."""
    content = (settings.content_type or "handwriting").lower()
    if content == "text":
        calls_per_page = 0
    else:
        calls_per_page = 1 if settings.mode == "one_pass" else 2

    def _estimate_file(path) -> tuple[int, int]:
        """Return (page_count, input_token_estimate) for one file. Kept fast so a
        batch can run these concurrently."""
        path = Path(path)
        try:
            n_pages = count_content_pages(path)
        except Exception:
            n_pages = 1
        if calls_per_page == 0:
            return n_pages, 0
        try:
            # Render only the first page, and WITHOUT preprocessing: the slow
            # median-filter denoise doesn't change the image's dimensions, and
            # count_tokens depends only on dimensions, so skipping it is free
            # accuracy-wise but much faster.
            first = load_pages(
                path,
                preprocess=False,
                max_dimension=settings.max_dimension,
                pdf_dpi=settings.pdf_dpi,
                max_pages=1,
            )[0]
            # Probe with a blank image of the same size: same (geometric) token
            # count, a few KB to upload instead of a multi-MB scan.
            per_page_input = provider.count_input_tokens(blank_png(first.image.size))
        except Exception:
            per_page_input = 0
        return n_pages, per_page_input * n_pages * calls_per_page

    # Files are independent; overlap their (network-bound) count_tokens calls.
    input_tokens = 0
    total_pages = 0
    if paths:
        with ThreadPoolExecutor(max_workers=min(8, len(paths))) as ex:
            for n_pages, file_input in ex.map(_estimate_file, paths):
                total_pages += n_pages
                input_tokens += file_input

    calls = total_pages * calls_per_page
    # Output is a per-page RANGE (sparse vs dense pages); see the constants above.
    mode = "one_pass" if settings.mode == "one_pass" else "two_pass"
    if calls_per_page == 0:
        per_page_low = per_page_high = 0
    else:
        per_page_low = _EST_OUTPUT_PER_PAGE_LOW[mode]
        per_page_high = _EST_OUTPUT_PER_PAGE_HIGH[mode]
    output_low = total_pages * per_page_low
    output_high = total_pages * per_page_high

    # Price automatically from the selected model's published rate (no manual
    # entry). No catalog entry, or no calls -> tokens only, no dollar figure.
    pricing = pricing_for(settings.transcription_model)
    info = provider_info(settings.provider)

    def _cost(output):
        if not (pricing and calls):
            return None
        return cost_for(pricing, TokenUsage(input=input_tokens, output=output, calls=calls))

    cost_low = _cost(output_low)
    cost_high = _cost(output_high)
    if pricing and calls:
        # Tier (effective rate) is set by the per-call prompt size, identical for
        # both ends, so either gives the rates to display.
        in_rate, out_rate = effective_rates(
            pricing, TokenUsage(input=input_tokens, output=output_high, calls=calls)
        )
    else:
        in_rate = out_rate = 0.0
    return {
        "files": len(paths),
        "provider": info.id,
        "provider_label": info.label,
        # False when the provider can't count image tokens for free, so the UI
        # can say the input side is unmeasured rather than imply it's free.
        "input_measured": info.counts_input_tokens,
        "pages": total_pages,
        "calls": calls,
        "calls_per_page": calls_per_page,
        "input": input_tokens,
        # Output (and thus cost) is a range -- assumed, see per_page_low/high.
        "output_low": output_low,
        "output_high": output_high,
        "total_low": input_tokens + output_low,
        "total_high": input_tokens + output_high,
        "per_page_low": per_page_low,
        "per_page_high": per_page_high,
        "cost_low": cost_low,
        "cost_high": cost_high,
        "model": settings.transcription_model,
        "model_label": pricing.label if pricing else settings.transcription_model,
        "price_input_per_mtok": in_rate,
        "price_output_per_mtok": out_rate,
        "prices_as_of": PRICES_AS_OF,
    }
