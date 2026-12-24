# Transcription-accuracy benchmark (Track A)

Measures CursBreaker transcription quality (**CER** and **WER**) against a human
ground-truth corpus of 19th–20th-century record types, reported **by stratum**
(type × difficulty × era). Scorer: [`src/cursbreaker/benchmark.py`](../src/cursbreaker/benchmark.py).

This is a **periodic benchmark**, not a per-commit CI gate: generating hypotheses
calls the AI service that is chosen in CursBreaker (which may cost money), but **scoring runs against cached outputs**,
so it's free and deterministic once the cache exists.

## Layout
```
benchmark/corpus/
  manifest.csv          one row per document (schema below)
  gt/<id>.txt           human ground-truth transcription (you write this)
  images/<id>.<ext>     the page image (only needed to (re)generate hypotheses)
  cache/<id>.<tag>.txt  cached model output (so scoring is offline + free)
```

## `manifest.csv` columns
| column | meaning | values |
|---|---|---|
| `id` | unique id (also the gt/cache filename stem) | e.g. `letter_1893_01` |
| `image` | image path relative to `benchmark/corpus/` | `images/letter_1893_01.png` |
| `type` | document type | letter, postcard, newsletter, newspaper, map |
| `subtype` | medium | handwritten, typewriter, printed, microfilm |
| `era` | era bucket | `1850-99`, `1900-49`, `1950-99` |
| `difficulty` | handwriting difficulty / ceiling flag | easy, medium, hard, ceiling |
| `mode` | scoring mode | `sequential` (CER/WER) or `spotting` (maps) |
| `source` | provenance / credit | free text |

- **difficulty** — easy = hand-printing, medium = cursive, hard = marginalia /
  odd angles, **ceiling** = expected-impossible (e.g. cross-written): scored and
  reported, but **excluded from headline averages**.
- **newspapers** — don't score a whole multi-column page. Crop each column /
  article into its own image and add it as a `sequential` doc (within one column,
  reading order is unambiguous, so WER is fair).
- **maps** — use `spotting`: order-free label precision/recall/F1 (a misread place
  name counts against both; word order doesn't).

## Normalization (applied identically to truth and hypothesis)
Unicode NFC; long-s (ſ) → s; case-fold; collapse whitespace; strip punctuation at
token edges (keeping intra-word apostrophes/hyphens). `--strict` keeps all
punctuation. Bracketed markers (`[illegible]`, `[?]`, `[blank]`) are preserved as
single tokens. CER/WER are meaningless without a fixed policy — this is it.

## Adding a document
1. Drop the page image in `images/` and add a `manifest.csv` row.
2. Generate the model hypothesis:
   `python -m cursbreaker.benchmark --refresh` (needs your key, and may cost money;
   caches to `cache/<id>.<tag>.txt`). Or run CursBreaker yourself and copy its
   `.txt` into `cache/<id>.default.txt`.
3. **Correct it into ground truth:** copy the cached hypothesis to `gt/<id>.txt`
   and fix it against the image. Correcting is far faster than transcribing blind
   — but correct *honestly* (don't rubber-stamp the model's errors). Transcribe a
   few docs independently to anchor the set.

## Running
```bash
python -m cursbreaker.benchmark                          # score cached hyps, print report
python -m cursbreaker.benchmark --model-tag gemini-3.1-pro --json report.json
python -m cursbreaker.benchmark --refresh                # (re)run the model first (API cost)
python -m cursbreaker.benchmark --strict                 # keep punctuation
```

## Word placement

The corpus above is about *what* the text says. This part is about *where* it is
put: does a search highlight the right word? Measured in December 2026.

**Pages.** Real handwriting whose words had been marked by hand:

- 20 pages (4,860 words) of George Washington's letterbooks. V. Lavrenko, T. M.
  Rath and R. Manmatha, *Holistic Word Recognition for Handwritten Historical
  Documents*, DIAL 2004, pp. 278–287.
- 4 pages of Jeremy Bentham's papers, in other hands. ICFHR 2014 competition on
  handwritten keyword spotting, Track I. It marks the words but doesn't say what
  they are, so only lines with an equal number of words could be compared.

Both sets are for research only and may not be passed on, so nothing from them is
in this repository. `tests/test_ink.py` uses drawn pages instead.

**Measure.** A word is on target when the centre of its box lies inside the box
marked by hand. *Split by length* shares each line's box out between its words by
their length: what CursBreaker used to do, and still does where it finds no
writing. *On the ink* is what it does now (`align.py`, then `ink.py`).

| Line boxes to start from | Split by length | On the ink |
|---|---|---|
| **George Washington, all 20 pages, boxes made from the marked ones** | | |
| exactly right | 82.6% | 98.6% |
| slightly off | 70.9% | 98.5% |
| well off: some lines missed or run together, more letters misread | 16.9% | 98.2% |
| right at the top, 1.3 lines too low at the bottom | 16.4% | 98.5% |
| **Read by a model** | | |
| George Washington, 4 pages by Haiku or Opus | 69–85% | 99–100% |
| George Washington, 3 of those pages by Sonnet | 23–53% | 98–100% |
| Bentham, 4 pages by Haiku | 76.5% | 99.0% |
| Bentham, 4 pages by Sonnet | 59.6% | 98.4% |
| **George Washington, part of the pages, harder cases** | | |
| two columns, boxes slightly off / well off | 82 / 19% | 98 / 96% |
| text returned without its line breaks | 4.6% | 96.8% |
| one box for each paragraph | 6.2% | 94.8% |
| right at the top, 2 / 3 lines too low at the bottom | 17 / 10% | 99 / 90% |

Ruled paper, pages tilted by up to 2.5°, faded ink, writing that shows through
from the back and scans of only 900 pixels all stay between 96 and 99%. On blank,
black and noisy pages no line is moved. A page scanned lying on its side is read
turned, as described below; on the one tried, 209 of 211 words are on target.

**Refine word positions with Tesseract.** On handwriting it replaces 3% of the
boxes and gains nothing (98.3% on target without it, 98.1% with it). On typeset
pages it replaces 91% of them; just as many words are on target (99%), but the
boxes fit tighter (overlap with the true box 0.76 without it, 0.92 with it).

**After a correction** a line's words are placed again. With one misreading put into
every line of 10 of the pages (words run together, split, left out, added or misread)
and then corrected, 96% of the words are on target; 98% are when the line was read
right from the start.

### Text that someone typed or pasted

Here nothing but the text is known. `guess_boxes` in `ink.py` sets the lengths of its
lines against the rows of writing, and then the words are settled on the ink as above.

| The same 20 Washington pages | On target |
|---|---|
| the full page | 98.2% |
| only the first six lines, the rest of the paper blank | 97.9% |
| one, two or three lines, on blank paper or filling the picture (7 of the pages) | 99–100% |
| the full text without its line breaks | 0% |

On the four Bentham pages it is 97–100%.

### Letters written on both ways

Such pages are noticed in the image (`crossing.py`), read twice, once turned, and
each way of writing is settled on the ink by itself.

- **Noticing.** 37 of 39 scanned pages with writing at right angles to the rest: whole
  letters written across, notes in the margin, addresses. The two missed were a single
  word and a faint, short note. Of 171 pages without any, letters, account books, typed
  pages and newspapers, 4 gave a false alarm, which costs one or two short requests more.
- **Reading.** Two of the Washington pages laid over each other, so that every word is
  known. Shown once with the ordinary prompt, Opus got 23 of the 58 words written
  across right, by guessing its way through, and left out most of the lines. Shown the
  page turned, it got 55, with no line missing; Haiku got 42. The 272 upright words were
  all right either way (Opus).
- **Placing.** On 20 pages made like that, 91% of the upright words and 90% of those
  written across are on target, against 98% for the same pages without the second
  layer. After corrections as above it is 89% and 91%.

### Once or twice

One request for text and places together, or one for the text and then one for the
places. The same handwritten pages, read by Claude models:

| Model | Letters / words wrong, asked twice | Asked once | Words on target, twice / once |
|---|---|---|---|
| small | 0.8 / 3.0% | 1.3 / 5.2% | 99.6 / 98.7% |
| middle | 0.3 / 1.8% | 0.3 / 1.8% | 99.0 / 99.0% |
| flagship | 0.5 / 2.8% | 0.5 / 2.8% | 99.1 / 99.1% |

So CursBreaker asks once, which costs about half as much.

**Limits.** The model readings are by Claude models only, given CursBreaker's own
prompts outside the app. Gemini and ChatGPT weren't measured. Every page is
18th- or early 19th-century English in lines that run straight across. Unusual
layouts, other scripts and forms with a lot of print may do worse. Matching and
settling took about half a second per page on a laptop from 2022 (Core i5-1235U).
