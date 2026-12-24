"""Data models shared across the pipeline.

Two families of models live here:

* ``LineBox`` is the *wire* schema handed to Gemini as a ``response_schema``.
  It must contain no default values: the Gemini structured-output API rejects
  JSON schemas that carry ``default`` keywords.
* The remaining models describe results in real pixel space and are used
  internally by the pipeline, hOCR builder and web server.
"""

from __future__ import annotations

from collections.abc import Callable

from pydantic import BaseModel

# Word confidence of a line a person has vouched for. The pipeline itself never
# writes 100, so in hOCR it also tells checked lines from raw ones.
CHECKED_CONFIDENCE = 100
# At or below this, a person should have a look: the position was guessed, or
# Tesseract was unsure of a word.
UNSURE_CONFIDENCE = 60


class LineBox(BaseModel):
    """A single text line as returned by Gemini.

    ``box_2d`` is ``[ymin, xmin, ymax, xmax]`` normalized to a 0-1000 grid with
    the origin at the top-left corner, which is the format Gemini emits for
    spatial/detection tasks. Do not add field defaults here (see module docs).
    """

    text: str
    box_2d: list[int]


class LineBoxes(BaseModel):
    """Envelope around ``list[LineBox]`` for providers whose structured-output
    mode only accepts a JSON *object* at the top level.

    Gemini takes ``list[LineBox]`` directly as a ``response_schema``; Claude's
    ``output_format`` and OpenAI's ``text_format`` both want an object, so those
    clients ask for ``{"lines": [...]}`` and unwrap it here. Same no-defaults
    rule as ``LineBox`` (see module docs)."""

    lines: list[LineBox]


class PlacedLine(BaseModel):
    """A line text placed onto a normalized box, with provenance.

    Used internally between alignment and the pipeline. ``is_interpolated`` is
    ``True`` for boxes the aligner had to estimate (no matching detected box),
    so the hOCR builder can mark them with a lower word confidence.
    The other fields are described on ``TranscribedLine``, which inherits them.
    """

    text: str
    box_2d: list[int]
    is_interpolated: bool = False
    second_reading: str = ""
    new_paragraph: bool = False
    is_extra: bool = False


class PixelBox(BaseModel):
    """An axis-aligned box in real image pixels (origin top-left)."""

    x0: int
    y0: int
    x1: int
    y1: int

    def width(self) -> int:
        return max(0, self.x1 - self.x0)

    def height(self) -> int:
        return max(0, self.y1 - self.y0)

    def scaled(self, sx: float, sy: float) -> PixelBox:
        return PixelBox(
            x0=round(self.x0 * sx), y0=round(self.y0 * sy),
            x1=round(self.x1 * sx), y1=round(self.y1 * sy),
        )

    def turned(self, degrees: int, width: int = 0, height: int = 0) -> PixelBox:
        """Where this box is once its page, ``width`` by ``height``, has been turned
        clockwise by a multiple of 90 degrees."""
        box = self
        for _ in range(degrees % 360 // 90):
            box = PixelBox(x0=height - box.y1, y0=box.x0, x1=height - box.y0, y1=box.x1)
            width, height = height, width
        return box


class OcrWord(BaseModel):
    """A word with a real (engine-provided) bounding box and confidence."""

    text: str
    box: PixelBox
    confidence: int = 95


class TranscribedLine(BaseModel):
    """One transcribed line placed on the page."""

    text: str
    box: PixelBox
    # Word-level confidence written into hOCR (x_wconf). A lower value flags
    # lines whose bounding box was interpolated rather than detected.
    confidence: int = 95
    # When set, a real box for every word: measured from the ink (``ink``) or
    # reported by Tesseract. When None, the output builders fall back to splitting
    # ``box`` in proportion to word length.
    words: list[OcrWord] | None = None

    # How far the page has to be turned clockwise to read this line: 90 or 270
    # degrees for writing at right angles to the rest, 180 if it is upside down.
    turned: int = 0

    # Identifies the line within its page while a person is correcting it.
    id: int = 0
    # What that person needs to know about it:
    # The position is an estimate -- neither detected nor found in the ink.
    position_estimated: bool = False
    # What the locating pass made of the line, kept only when it differs.
    second_reading: str = ""
    # The transcription left a blank line before this one.
    new_paragraph: bool = False
    # The first line of another column of print, or of writing that runs another way.
    new_block: bool = False
    # Only the locating pass saw this line (a letterhead, a page number). It is
    # searchable in hOCR/ALTO/PDF but not part of the plain text.
    is_extra: bool = False
    # The AI service stopped after this line, perhaps before the end of the page.
    is_cut_off: bool = False
    # A person has corrected this line, or looked at it and confirmed it.
    checked: bool = False

    @property
    def doubt(self) -> str:
        """Why a person should look at this line: ``extra`` (only one of the two
        passes saw it), ``cut_off`` (there may be more after it), ``position``
        (its place on the page is a guess) or ``unsure`` (low confidence). Empty
        when nothing stands out or someone has already checked it. Passes that
        read a line differently aren't a reason: measured on real pages, that
        didn't predict mistakes."""
        if self.checked:
            return ""
        if self.is_extra:
            return "extra"
        if self.is_cut_off:
            return "cut_off"
        if self.position_estimated:
            return "position"
        if any(w.confidence <= UNSURE_CONFIDENCE for w in self.words or ()):
            return "unsure"
        return ""


class PageResult(BaseModel):
    """Everything needed to write every output for one page image."""

    image_name: str  # the copy of the page that is kept beside its lines
    source: str = ""  # the person's own file that the page is from
    width: int
    height: int
    lines: list[TranscribedLine]
    plain_text: str
    read_by: str = ""  # the model that read it; empty if no AI service did
    # Its text as the model read it, kept from when a person first changes the page.
    read_text: str | None = None
    version: int = 1  # which text of this page it is, if it was read or typed again
    problem: str = ""  # why it couldn't be read, for the person at the screen

    def resized(self, width: int, height: int) -> PageResult:
        """A copy with every position in pixels of an image of this size."""
        page = self.model_copy(update={"width": width, "height": height}, deep=True)
        if (width, height) != (self.width, self.height):
            sx, sy = width / self.width, height / self.height
            for line in page.lines:
                line.box = line.box.scaled(sx, sy)
                for word in line.words or ():
                    word.box = word.box.scaled(sx, sy)
        return page

    def progress(self) -> dict[str, int]:
        """How far a person has got with checking this page."""
        lines = [line for line in self.lines if line.text.strip()]
        return {
            "lines": len(lines),
            "checked": sum(line.checked for line in lines),
            "doubts": sum(bool(line.doubt) for line in lines),
        }

    def text_from_lines(self) -> str:
        """The page's plain text, rebuilt from its lines after corrections.
        Paragraph breaks are kept. Lines only the locating pass saw stay out, as
        they did before, unless a person has since confirmed them."""
        out: list[str] = []
        for line in self.lines_without(
            lambda line: not line.text.strip() or (line.is_extra and not line.checked)
        ):
            if line.new_paragraph and out:
                out.append("")
            out.append(line.text)
        return "\n".join(out)

    def lines_without(self, left_out: Callable[[TranscribedLine], bool]) -> list[TranscribedLine]:
        """The lines but for some. A paragraph or a column that began with one of
        those begins with the next line instead."""
        kept: list[TranscribedLine] = []
        paragraph = block = False
        for line in self.lines:
            paragraph, block = paragraph or line.new_paragraph, block or line.new_block
            if left_out(line):
                continue
            if (paragraph, block) != (line.new_paragraph, line.new_block):
                line = line.model_copy(update={"new_paragraph": paragraph, "new_block": block})
            kept.append(line)
            paragraph = block = False
        return kept


class FinishedText(BaseModel):
    """The text of a file that was transcribed before, read from its hOCR file."""

    ocr_system: str  # what made it, as that file says
    pages: list[PageResult]


class TokenUsage(BaseModel):
    """Token counts accumulated over one or more API calls, any provider.

    Every supported provider bills two kinds of tokens, at different
    per-million rates (field names below are Gemini's; Claude and OpenAI report
    the same two quantities under ``input_tokens`` / ``output_tokens``):

    * **input** -- ``prompt_token_count``; dominated by the page *image*, whose
      token count depends on how closely the service looks at it.
    * **output** -- ``candidates_token_count`` (the transcription text) plus
      ``thoughts_token_count`` (reasoning), both billed at the output rate. We
      keep ``thinking`` as a *separate* field (it is part of the billed output)
      so the cost of reasoning is visible -- handwriting accuracy is best with a
      small thinking budget, so users tuning it can see what it costs.

    ``calls`` is the number of billed ``generate_content`` responses, so a
    two-pass page (transcribe + locate) shows 2. Adding two usages sums every
    field, which is how per-file totals roll up into a per-job total."""

    input: int = 0
    output: int = 0
    thinking: int = 0
    calls: int = 0

    @property
    def total(self) -> int:
        """Every billed token: input + visible output + thinking."""
        return self.input + self.output + self.thinking

    def add(self, *, input: int = 0, output: int = 0, thinking: int = 0) -> None:
        """Accumulate one billed call from already-extracted counts.

        Providers name these fields differently (Gemini ``prompt_token_count``,
        Claude/OpenAI ``input_tokens``), so each client pulls its own numbers out
        and reports them here; ``add_response`` below stays the Gemini-shaped
        convenience path. Always counts one call, even when a provider omits
        usage entirely, so ``calls`` matches requests actually billed."""
        self.calls += 1
        self.input += max(0, int(input or 0))
        self.output += max(0, int(output or 0))
        self.thinking += max(0, int(thinking or 0))

    def add_response(self, usage_metadata) -> None:
        """Accumulate one response's ``usage_metadata`` (an SDK object or a
        dict). A successful call with no metadata still counts as one call."""
        self.calls += 1
        if usage_metadata is None:
            return

        def _get(name: str) -> int:
            if isinstance(usage_metadata, dict):
                val = usage_metadata.get(name)
            else:
                val = getattr(usage_metadata, name, 0)
            try:
                return int(val or 0)
            except (TypeError, ValueError):
                return 0

        prompt = _get("prompt_token_count")
        thoughts = _get("thoughts_token_count")
        candidates = _get("candidates_token_count")
        # Some SDK/model combinations omit candidates but report a total; derive
        # the visible output from it so the numbers still add up.
        if not candidates:
            total = _get("total_token_count")
            if total:
                candidates = max(0, total - prompt - thoughts)
        self.input += prompt
        self.thinking += thoughts
        self.output += candidates

    def cost(self, price_input_per_mtok: float, price_output_per_mtok: float) -> float:
        """Rough dollar cost from per-million-token prices. Thinking is billed at
        the output rate, so it joins ``output`` here."""
        return (
            self.input / 1_000_000 * price_input_per_mtok
            + (self.output + self.thinking) / 1_000_000 * price_output_per_mtok
        )

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        return TokenUsage(
            input=self.input + other.input,
            output=self.output + other.output,
            thinking=self.thinking + other.thinking,
            calls=self.calls + other.calls,
        )

    def __sub__(self, other: "TokenUsage") -> "TokenUsage":
        """Field-wise difference, clamped at zero -- used to snapshot the usage a
        single file added to a long-lived provider."""
        return TokenUsage(
            input=max(0, self.input - other.input),
            output=max(0, self.output - other.output),
            thinking=max(0, self.thinking - other.thinking),
            calls=max(0, self.calls - other.calls),
        )
