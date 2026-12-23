# CursBreaker

**Turn handwriting into searchable text — and know where every word sits on the page.**

CursBreaker is a small, local desktop application (it runs in your browser) that
sends document images to the AI service of your choice — **Google Gemini**,
**Anthropic Claude** or **OpenAI ChatGPT** — for high-accuracy handwriting
transcription, then produces, for each document:

1. a plain-text transcription (`.txt`);
2. a **searchable PDF** (`.pdf`) — the scan, with the text lying invisibly on top
   of the handwriting it belongs to;
3. a valid **hOCR** file (`.hocr`) that pairs the transcribed words with their
   pixel locations on the image — making the page keyword-searchable and
   findable, the same way Tesseract or ABBYY output works for printed text; and
4. an **ALTO XML** file (`.alto.xml`) — the same word geometry in the Library of
   Congress's preservation format, for ALTO/METS-based repositories.

No transcription is perfect, so there is also a simple screen to **check and
correct** it: every line of the scan with its text right below. Corrections go
into all four files.

You bring your **own** API key for whichever service you use; CursBreaker never
ships or phones home with anyone else's. Pick the service your institution has
approved — the pipeline, the settings and the output files are identical either
way, and each service keeps its own saved key, so switching back and forth
never means pasting a key again.

---

## Why this exists

Recent work (notably Mark Humphries' [*Gemini 3 Solves Handwriting
Recognition*](https://generativehistory.substack.com/p/gemini-3-solves-handwriting-recognition))
showed that a frontier model can transcribe historical cursive at near-human
accuracy. But a transcript alone can't tell you *where* a word is on the page.
CursBreaker adds that missing half: it finds the place of every line and word on
the scan and converts everything into standards-compliant hOCR and ALTO XML.

### How localization works

AI models read handwriting well, but are often vague about where on the page it
is. So CursBreaker takes *what* the page says from the model, and treats *where*
it says so as a hint only:

1. **Ask.** Every provider is asked for the same thing, in the same words (the
   prompts live in one place, `src/cursbreaker/prompts.py`): the text, and a rough
   box for each line as `box_2d = [ymin, xmin, ymax, xmax]`, normalized to a
   0–1000 grid (origin top-left).
2. **Match text and boxes by their wording** (`src/cursbreaker/align.py`). Two
   readings of the same page are never quite the same, so lines are paired by how
   alike they are. A line that one reading missed, split or ran together costs only
   that line; it doesn't shift the ones below it.
3. **Settle lines and words on the ink** (`src/cursbreaker/ink.py`). CursBreaker
   looks for the rows of writing in the image itself, decides which row each line
   belongs to, and fits the words to the gaps in the writing.

Steps 2 and 3 run on your own computer, in about half a second per page. They
make no AI call, cost nothing and never change the wording. Where there is no
writing to go by (a page that is blank or badly damaged), the model's boxes are used
as they are and each line is shared out between its words by their length.

On 24 pages of 18th- and early 19th-century handwriting whose words had been marked
by hand, about 98 in 100 words end up in the right place, even when the model's own
boxes are well off. [`benchmark/README.md`](benchmark/README.md#word-placement) has the
measurements.

---

## Install

Requires Python 3.10+.

```bash
# from source
git clone https://github.com/oconnorv/cursbreaker.git
cd cursbreaker
pip install .

# then run
cursbreaker
```

This starts a local server and opens `http://127.0.0.1:8765/` in your browser.
Use `cursbreaker --no-browser --port 9000` to change the defaults.

> Prefer not to install Python? See **Downloads / packaging** below for
> standalone builds.

### Printed text

**Printed only** reads typeset pages on your own computer, with
[Tesseract](https://github.com/tesseract-ocr/tesseract): no AI service, no key, no
cost. Tesseract is part of CursBreaker, so there is nothing else to install.

- **Newspapers and other pages in columns** are read column by column. CursBreaker
  finds the columns itself; letters, lists and tables are read straight across.
- **Other languages.** English comes with CursBreaker. The standalone downloads also
  have 19 others: European languages, Latin, Hebrew, and German in Fraktur type
  (`deu_latf`). To add one, download its file from
  [tessdata_fast](https://github.com/tesseract-ocr/tessdata_fast) (`fra.traineddata`
  for French) into the folder named under **Settings → Advanced**. Enter the code there
  as the "Tesseract language" to use it; `eng+fra` reads both at once.
- **Older computers.** On a Mac this needs macOS 15 or later, and it isn't available
  for Python on Windows with an ARM processor. Everything else in CursBreaker works
  there. ([How to get it on an older Mac](docs/bundling-tesseract.md#older-macs).)

## Get an API key

**New to this? Don't worry.** CursBreaker uses a hosted AI service to read
handwriting, and that service needs to know the requests are coming from you.
An **API key** is how you do that: think of it as a long password that lets
CursBreaker use the service on your behalf. You create it once, paste it into
CursBreaker, and you're set. You bring your **own** key — CursBreaker never
ships or borrows anyone else's. (**Printed only** mode and correcting finished
files don't use an AI service, so they need no key.)

Pick whichever service you (or your institution) prefer in **Settings → AI
service**, then create a key for it:

| Service | Where to create a key | Environment variable |
| --- | --- | --- |
| Google Gemini | <https://aistudio.google.com/apikey> | `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) |
| Anthropic Claude | <https://console.anthropic.com/settings/keys> | `ANTHROPIC_API_KEY` |
| OpenAI ChatGPT | <https://platform.openai.com/api-keys> | `OPENAI_API_KEY` |

Sign in, create a key, copy it, then open **Settings** in CursBreaker, paste it
into the **API key** box and click **Save key**. The in-app help under that box
walks through the same steps for whichever service you've selected.

Keys are stored locally on your own computer (with owner-only file permissions)
and are sent only to the service you chose, when you transcribe — never to us
or anyone else. Each service has its own slot, so a saved Gemini key survives
switching to Claude and back. Remove one at any time with the **Clear** button,
which clears only the service you're currently on. Prefer not to paste a key
into the app at all? Set the environment variable from the table above before
launching; it overrides anything saved in the app.

### Does it cost money?

Yes — you pay the service directly for what you use, and CursBreaker adds
nothing on top. Google offers a **free tier** you can start with (no credit
card required, with daily limits); Anthropic and OpenAI are paid from the
start, though new accounts often come with trial credit. A ChatGPT subscription
such as Plus doesn't cover this: OpenAI bills it separately.

CursBreaker helps you stay in control: it shows an **estimated cost before
every run** and the **actual token usage afterward**, and the model dropdown
lists each model's published price.

One caveat worth knowing: **ChatGPT can't price the page images in advance.**
Gemini and Claude both expose a free token-counting endpoint, so their
pre-flight estimate measures the real input cost of your pages before anything
runs. ChatGPT has no equivalent, so its estimate covers the output side only and
is shown as a minimum ("at least …"), with the shortfall spelled out — the
image half, usually the larger one, is missing rather than zero. The **actual**
cost reported after a run is complete for every provider, because the response
tells us the real input tokens.

Published rates change, so every in-app figure is an estimate, not a guarantee.
Rates live in `src/cursbreaker/pricing.py`; edit the numbers and bump
`PRICES_AS_OF` to refresh them. Where a rate is introductory and its expiry is
already published — Gemini 3.8 Flash doubles on 2027-01-01 — the catalog holds
both prices and quotes whichever is in force that day, so estimates stay right
across the change with nothing to remember.
Current rates: [Gemini](https://ai.google.dev/gemini-api/docs/pricing) ·
[Claude](https://claude.com/pricing#api) ·
[ChatGPT](https://openai.com/api/pricing/).

> **Keep your key private.** Treat it like a password: anyone who has it can run
> up usage on your account. Don't paste it into emails, chats, or screenshots.
> If a key is ever exposed, delete it in that service's console and create a
> new one.

## Using it

1. **Settings** — choose your AI service, paste that service's API key, pick a
   model, and choose a mode.
2. **Documents** — drag in (or browse for) TIFF / JPEG / PNG / GIF / PDF files.
   Bulk import and multi-page PDFs are supported.
3. **Transcribe** — watch progress, then download a per-file searchable `.pdf`,
   `.txt`, `.hocr`, and `.alto.xml`, or everything as a `.zip`.
4. **Check & correct** — if you want to, go through the text line by line next to
   the scan. The downloads then have your corrections.

### Checking and correcting

**Check & correct** shows the scan on the left and, on the right, a strip of the
scan for every line with its text below it.

- **Type to correct a line.** When it is right, press Enter: that marks the line
  as checked and goes to the next. The arrow keys move up and down between lines
  too. You can stop anywhere; a page opens again at its first unchecked line.
- **Lines worth a look are marked**, with the reason: only one of the model's two
  readings found the line, its place on the page is a guess, some of its words
  were hard to read, or the AI service stopped there. Where the second reading of
  a line differs, it is shown too, and **Use this** puts it in.
- **Click a word on the scan** to go to it in the text.
- **Fix a line's place** with **Redraw box**, or use **Add line below** and
  **Remove line** when one is missing or shouldn't be there. For a note that runs up
  the margin, draw a tall box around it and press **Turn writing** until it is upright.
- Everything can be done with the keyboard alone.

There is no save button: corrections are kept as you type, and every download from
then on has them. If CursBreaker is closed or crashes before you have downloaded
them, they come back the next time you start it. To keep them for good, download
the files.

**Correcting files from earlier.** Under Documents, **Correct finished files…**
opens a scan together with its `.hocr` file (same name, different ending). You can
also drop the two onto the page. It needs no AI service, so it is free, and it
works for files from earlier versions of CursBreaker, whose words are then placed
properly as well, and for hOCR files from other programs.

### Letters written on both ways

To save paper and postage, many people filled a page, gave it a quarter turn and wrote
on, straight across the lines already there, or went on in the margin. Shown such a
page, an AI service mostly leaves those lines out, and doesn't say so.

CursBreaker notices such writing on the scan and has the page read twice: once as it is
and once turned. (A page scanned lying on its side is read properly this way, too.)
There is nothing to set, but a few things to know:

- **In the text file**, what was written across follows the page it was written on,
  after a blank line. On the correction screen every line is shown upright.
- **It costs about twice as much** as an ordinary page, and the estimate before a run
  doesn't include that.
- **Use your service's flagship model for these letters.** In a test, one read 55 of the
  58 words written across correctly. A small, cheap model read 42, and made up words
  where it couldn't.
- **Look them over** with **Check & correct**. A short or faint note in the margin can
  go unnoticed.

### Content type (you choose per batch)

| Content type | What it does | When to use |
|---|---|---|
| **Handwriting** (default) | The AI service transcribes the whole page — printed text included — and its transcription is always the authoritative text. Optionally, **Tesseract refines word *positions***: it gives printed words tighter boxes where its reading agrees with the model's, without ever changing the wording. It makes no difference to handwriting. | Any page with handwriting, including mixed printed + handwritten (typeset letterhead + handwritten body, printed headers + handwritten entries). |
| **Printed only** | Tesseract reads the whole page on your own computer, column by column where it is set in columns. **No API call** (no cost). | Fully typeset documents: newspapers, books, typed letters. |

### Two modes for handwriting (Two-pass / One-pass)

| Mode | What it does | Trade-off |
|------|--------------|-----------|
| **Two-pass** (default) | One call for the most accurate transcription, a second for line boxes; the accurate text is aligned onto the boxes. Lines that only the second call found can be added while correcting. | Best accuracy, ~2× API cost/time. |
| **One-pass** | A single structured call returns text + line boxes together. | ~½ the cost and latency; transcription may be slightly less accurate. |

### Accuracy settings (defaults)

- **Model:** each service starts on its flagship — `gemini-3.1-pro-preview`,
  `claude-opus-5`, `gpt-6-astra` — picked from a short curated dropdown
  (Gemini 3.1 Pro · 3.8 Flash; Claude Opus 5 · Sonnet 5 ·
  Haiku 4.5; GPT-6 Astra · GPT-5.6 Sol · Terra · Luna), with each model's
  published price shown and used to estimate cost automatically. The flagship
  is the default because it reads difficult hands best; for bulk work on
  legible material the lighter models cost a fraction as much, and the
  dropdown shows exactly how much.
- **Temperature:** `0.3`
- **Thinking budget:** `128` tokens — Humphries' finding is that extra
  reasoning *hurts* handwriting accuracy, so the default is deliberately
  minimal. The Advanced panel also exposes a coarser "thinking level"
  (`low` / `medium` / `high`); when that's set it overrides the budget. Claude
  takes no token budget, so the same setting maps onto its reasoning *effort*
  and defaults to `low` for the same reason.
- **Media resolution:** `high`
- **Preprocessing:** gentle orientation/denoise/brightness (toggleable).

## Using the coordinate output (hOCR / ALTO)

For image files, positions are in pixels of your own scan, so the `.hocr` file and
the scan together are consumable by standard tooling. For example, with
[`hocr-tools`](https://github.com/ocropus/hocr-tools):

```bash
hocr-pdf /path/to/output_folder > searchable.pdf
```

(CursBreaker already writes a searchable `.pdf` for you; this is just one example
of what the coordinate layer enables.)

Many viewers, indexers and digital-library platforms ingest these coordinate
formats directly: **hOCR** for IIIF text-layer workflows (e.g. Islandora/Mirador
search-result highlighting), and **ALTO XML** for ALTO/METS-based repositories.

The files also say which lines a person has checked:

| | hOCR | ALTO XML |
|---|---|---|
| Checked line | `x_wconf 100` on each of its words (no other word gets 100) | `CS="true"` on the `TextLine` |
| Line that only the second reading found; the `.txt` leaves it out until it is checked | `x_not_in_text 1` on the `ocr_line` | – |
| Line that runs up the page (90), upside down (180) or down the page (270) | `textangle 90` on the `ocr_line` | `ROTATION="90"` on the `TextBlock` |

## Notes & limitations

- **Word positions are good, not perfect.** Expect about 2 words in 100 to be in the
  wrong place, and about 10 in letters written on both ways. **Redraw box** on the
  correction screen puts a whole line right.
- **Model names change.** If a default model is unavailable to your key, pick a
  current one from the dropdown. (On ChatGPT, a rejected model id comes back
  with the list of models your key can actually see. On Gemini, a retired
  model falls back to another catalogued one so a long batch survives — and
  the cost is then reported at the price of the model that actually ran.)
- **Known failure modes** (from the underlying model): text squeezed between lines
  transcribes poorly; very dense or multi-column pages may drop or merge lines.
- **Very full pages** (a whole newspaper page, say) may not fit in one answer of the
  AI service. The activity log then says that the end may be missing, and the
  correction screen marks where it stopped. Cropping the page into parts helps, and
  for print, **Printed only** has no such limit.
- **Files with the same name** in one batch are numbered: `letter.pdf`,
  `letter_2.pdf`, `letter_3.pdf`.
- **Correcting PDFs that already had text.** If another program made a PDF
  searchable, its text stays in there next to the corrected one. Choose the scan
  itself instead of such a PDF. And hOCR files from earlier versions don't record
  where paragraphs begin, so a `.txt` made from one has no blank lines.
- **Privacy:** your images and key are sent to whichever AI service you select,
  when you transcribe. Nothing is sent anywhere else, and switching service
  changes who receives them — worth checking against your institution's policy
  before a run.
- **Services differ in how well they place lines**, but it matters little, because
  their boxes are only a hint. It is still wise to look at a sample page with
  **Check & correct** before a large batch.

## Downloads / packaging

A GitHub Actions workflow (`.github/workflows/build.yml`) builds standalone
executables for Windows, macOS and Linux with PyInstaller on tagged releases. They
need nothing else, not even Python: Tesseract is in them too, with the data for 20
languages. [`docs/bundling-tesseract.md`](docs/bundling-tesseract.md) has the details.

## Credits & license

- Transcription approach inspired by Mark Humphries' *Generative History* work
  and the [Transcription Pearl](https://github.com/mhumphries2323/Transcription_Pearl)
  GUI.
- Licensed under **AGPL-3.0-or-later** (see `LICENSE`).
