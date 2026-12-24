# CursBreaker

**Turn handwriting into searchable text — and know where every word sits on the page.**

CursBreaker is a small, free program that runs on your own computer, in your browser.
It is made for libraries, archives and historical societies, whatever their budget. An
AI service of your choice, **Google Gemini**, **Anthropic Claude** or **OpenAI
ChatGPT**, reads the handwriting. CursBreaker puts every word in its place on the scan
and makes these files of each document:

| File | What it is for |
|---|---|
| Text (`.txt`) | Just the text, to use in other programs. |
| Web page (`.html`) | For reading. It is easy to enlarge, to have read aloud, and to put on a website. |
| **Searchable PDF** (`.pdf`) | Your scan. You can search it for words and copy them, and screen readers can read it. |
| hOCR (`.hocr`) | For library systems: every word and its place on the page. CursBreaker can open it again to correct the text later. |
| ALTO (`.alto.xml`) | The same in the Library of Congress's format, for repositories that use ALTO/METS. |

No transcription is perfect, so there is also a simple screen to **check and correct**
it: every line of the scan with its text right below. Corrections go into all the files.

**It can cost nothing.** Google reads up to about 500 pages a day for free. If you have a
ChatGPT plan, you can sign in with it instead. Print is read on your own computer, and
you can also type or paste a text yourself. See [What does it cost?](#what-does-it-cost)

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

1. **Ask.** Every service is asked for the same thing, in the same words (the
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
as they are and each line is shared out between its words by their length. For text that
came without any boxes, because a person typed it, step 3 sets the lengths of its lines
against the rows of writing.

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

**This computer reads them** reads typeset pages on your own computer, with
[Tesseract](https://github.com/tesseract-ocr/tesseract): no AI service, no key, no
cost. Tesseract is part of CursBreaker, so there is nothing else to install.

- **Newspapers and other pages in columns** are read column by column. CursBreaker
  finds the columns itself; letters, lists and tables are read straight across.
- **40 languages** are built in, among them Latin, Hebrew, Yiddish, and German in the old
  blackletter type (Fraktur). There is nothing to download. Choose yours once, as
  **Language of the documents** in Advanced settings. For pages that mix several
  languages, an AI service is the better choice.
- **Older computers.** On a Mac this needs macOS 15 or later, and it isn't available
  for Python on Windows with an ARM processor. Everything else in CursBreaker works
  there. ([How to get it on an older Mac](docs/bundling-tesseract.md#older-macs).)

## Choose how your pages are read

The first step on the screen offers these ways. You can change your mind at any time.

| Way | What you need | What it costs |
|---|---|---|
| **Google Gemini** | A Google account, and a key | Free for up to about 500 pages a day |
| **OpenAI ChatGPT** | A ChatGPT plan to sign in with, or a key | Included in the plan, or about 1½ cents a page |
| **Anthropic Claude** | An account with credit, and a key | About 2 cents a page |
| **This computer reads them** | Nothing. Only for printed and typed pages | Free, and needs no internet |
| **I type or paste the text myself** | Nothing | Free, and needs no internet |

### A key

A **key** (API key) is like a password. It lets CursBreaker use the service for you.
You get it once, paste it into CursBreaker, and are done. The screen leads you through
it, step by step.

| Service | Where to get a key | Environment variable |
| --- | --- | --- |
| Google Gemini | <https://aistudio.google.com/apikey> | `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) |
| Anthropic Claude | <https://platform.claude.com/keys/api-keys> | `ANTHROPIC_API_KEY` |
| OpenAI ChatGPT | <https://platform.openai.com/api-keys> | `OPENAI_API_KEY` |

Your keys stay on your computer, in a file that only you can open, and are sent only to
the service they belong to. Each service has its own, so you can switch back and forth.
If you set the environment variable, it is used instead of a key saved in CursBreaker.

> **Keep your key private.** Anyone who has it can use up your credit. Don't put it into
> e-mails, chats or screenshots. If others have seen it, delete it on the service's page
> and make a new one.

### Signing in with a ChatGPT plan

If you pay for ChatGPT already, press **Continue with ChatGPT** and sign in. You need no
key, and there is nothing more to pay. A few things to know:

- Every page counts toward the limits of your plan, which you share with everything else
  you do in ChatGPT. When they are reached, CursBreaker waits, and goes on later.
- OpenAI names Go, Plus, Pro and Business as the plans for this, and calls it a preview,
  so it may change.
- In an organization with a Business plan, an administrator may have to allow it first.
- CursBreaker never sees your password or your conversations. To end the connection, sign
  out in CursBreaker, or remove it in the settings of ChatGPT.

Anthropic and Google don't offer this to programs like CursBreaker.

### What does it cost?

CursBreaker is free and adds nothing to what a service charges. Unless you choose
otherwise, each service reads with the model that gives the best value:

| Service | Model | 100 letter pages |
|---|---|---|
| Google Gemini | Gemini 3.5 Flash-Lite | free with a free key, otherwise about $0.25 |
| OpenAI ChatGPT | GPT-6.2 Sol | about $1.45 |
| Anthropic Claude | Claude Sonnet 5.6 | about $1.80 |

- **Before every batch you see an estimate** of the cost. **Afterwards you see the actual
  cost**, worked out from what the service reports it used and its listed prices.
- **The free key from Google** needs no credit card. Google doesn't publish the daily
  limit; about 500 pages is what users report. If you reach it, CursBreaker waits and goes on
  the next day. In return, Google may keep the pages and use them to improve its
  products. It doesn't once you turn on billing. Think of this before you send letters that
  aren't meant for the public.
- **With a key, Claude and ChatGPT are paid in advance.** The least you can buy from
  Anthropic is $5, enough for about 250 pages. Claude's Max and Team subscriptions come
  with some credit for this; Pro doesn't.
- **Prices change.** The ones in CursBreaker are from December 23, 2026, and are kept in
  `src/cursbreaker/pricing.py`. Current prices:
  [Gemini](https://ai.google.dev/gemini-api/docs/pricing) ·
  [Claude](https://claude.com/pricing#api) ·
  [ChatGPT](https://openai.com/api/pricing/).

## Using it

1. **Add your scans:** TIFF, JPEG, PNG, GIF or PDF files, or a whole folder.
2. **Choose how your pages are read.** You do this once.
3. **Transcribe.** You see an estimate of the cost first.

**Your files are saved as they are finished**, in the folder `CursBreaker` inside your
Documents. Every batch gets a folder of its own there. **Open the folder** takes you to it.

**Nothing is lost when something goes wrong.** Every page is kept as soon as it has been
read. If the internet fails, a daily limit is reached or your credit runs out, CursBreaker
says so, waits, and goes on where it stopped. You can also stop yourself, close
CursBreaker, and carry on another day. Pages that have been read aren't paid for again.

**On a slow connection** it helps that CursBreaker sends each page only once, as a picture
of 1 to 1½ MB, however large your scan is.

**Your earlier work** lists up to ten finished batches, so that you can go on correcting
them. Older ones are taken off this list, but your files stay in the folder.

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

There is no save button: corrections are saved as you type, and the files in your folder
are brought up to date.

**A page that was read badly** can be done over, with **Read it again** below the scan:

- **Read it again** uses a stronger model for this one page, and says first what that
  costs, usually a few cents. You can go on with other pages meanwhile.
- **Type or paste the text** yourself. Start a new line wherever one starts on the page.
  CursBreaker then finds the place of every word.
- **Have a chat read the page for you.** If you use ChatGPT, Gemini or Claude in your
  browser, CursBreaker gives you the picture and the request to put into the chat, and
  you paste the answer. That takes no key.

The text from before is kept, and you can switch back to it.

**Correcting files from long ago or from another computer.** Under **Your earlier work**,
**Open finished files…** opens a scan together with its `.hocr` file. It needs no AI
service, so it is free. It also works for files from earlier versions of CursBreaker,
whose words are then placed properly as well, and for hOCR files from other programs.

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
- **Use a stronger model for these letters:** choose it in **Advanced settings**, or use
  **Read it again** on the page. In a test, a flagship model read 55 of the 58 words
  written across correctly. A small, cheap one read 42, and made up words where it
  couldn't.
- **Look them over** with **Check & correct**. A short or faint note in the margin can
  go unnoticed.

### Advanced settings

You don't have to change anything here. For larger collections, or if your organization
has a budget for it, **Advanced settings** offers more choice. A change counts from the
next batch on, and one button puts everything back as recommended.

- **Model.** The models of Google Gemini, Anthropic Claude and OpenAI ChatGPT stand side by
  side in one table. Choosing one also chooses its service. The table shows for each:
  - **its price** for 100 letter pages, by our estimate (from 7 cents to about $7). The
    estimate leaves out the thinking that some models do first and that is charged for too,
    so what 100 pages cost in the published test stands beside it. For some models that is
    far more.
  - **its accuracy in a published test**, the
    [ranking by Genea Research](https://www.genea.ca/rankings/) (English and German
    handwriting of the 17th to 19th centuries). The table gives the date of the figures.
    When you open these settings, CursBreaker looks for newer ones on its GitHub page, once a
    week at most, and shows them the next time. You can turn that off.
  - **its accuracy on your own pages**, once you have marked every line of a page as
    checked. CursBreaker compares what the model read with what you made of it, and keeps
    only the numbers, on your computer. This stays up to date by itself.

  A stronger model is worth it for difficult hands. For clear writing it often makes no
  difference, so try a few pages first.
- **How often it reads each page.** Once is recommended. Twice, first for the text and
  then for the place of every line, costs about twice as much; in our tests only the
  smallest models read better that way ([measurements](benchmark/README.md#once-or-twice)).
- **How long it thinks, how closely it looks,** the size of the picture that is sent,
  the resolution of PDF pages, and whether photos are turned upright and faint scans made
  easier to read. Also whether to look for printed words on handwritten pages, to mark
  their places more exactly.
- **Language of the documents:** this computer reads print in it, and screen readers need
  it to pronounce the text. The AI services find out the language by themselves.
- **Where your scans are:** a folder of this computer, or an address
  [in the cloud](#scans-and-finished-files-in-the-cloud). Step 1 then has a button that adds
  all scans in it.
- **Finished files:** which kinds to make, the folder for them (here or in the cloud), and
  the word confidence in hOCR and ALTO files.

Two more settings are environment variables: `CURSBREAKER_RESULTS_DIR` is the folder for
finished files if none has been chosen, and `CURSBREAKER_WORK_DIR` is where CursBreaker
keeps its own copy of batches in progress.

### Scans and finished files in the cloud

You don't need this if your files are on your own computer. If your organization keeps them
in cloud storage, paste the address into **Advanced settings**, for the scans, for the
finished files, or for both:

| Storage | Address |
|---|---|
| Amazon S3 | `s3://bucket/folder` |
| Backblaze B2, Wasabi, Cloudflare R2 and others that work like S3 | the same, and the address of the service under **Keys for cloud storage** |
| Google Cloud Storage | `gs://bucket/folder` |
| Azure Blob Storage | `https://account.blob.core.windows.net/container/folder` |
| A single scan on the web | its `https://` link (only to read) |

- **Who is let in:** CursBreaker first uses the sign-in that this computer already has for
  that cloud, for example one that your IT department has set up. Otherwise it uses the key
  that you paste under **Keys for cloud storage**, which stays on this computer. Public
  buckets need neither. Use a key that can only get at this one bucket: it has to list and
  read files, and also write them if finished files go there.
- **Scans** are copied to this computer first, and only those directly in the folder, not in
  folders inside it. The originals aren't changed.
- **Finished files** stay on this computer if they can't be saved to the cloud, for example
  without internet, until it works. As in a folder, a file that someone has changed there is
  not overwritten.
- **The storage may charge you** for keeping files and for getting them out. CursBreaker's
  estimates don't include that.

## Accessibility

CursBreaker is meant to be usable by everyone: with the keyboard alone, with a screen
reader, with text enlarged up to four times, with high contrast, in light or dark. The
files it makes are, too: the PDF is tagged for screen readers, and there is a web page of
every text for reading. [`docs/accessibility.md`](docs/accessibility.md) says what has
been checked, how, and what hasn't. If something doesn't work for you, please
[report it](https://github.com/oconnorv/cursbreaker/issues).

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
- **Model names change.** When a service retires a model, CursBreaker goes on with its
  successor if it knows one, and otherwise says which setting to change.
- **The best-value models are chosen by price and by a published test,** not by a test of
  CursBreaker itself. Your pages may be easier or harder, so try a few of them first.
- **Known failure modes** (from the underlying model): text squeezed between lines
  transcribes poorly; very dense or multi-column pages may drop or merge lines.
- **Very full pages** (a whole newspaper page, say) may not fit in one answer of the
  AI service. CursBreaker then says that the end may be missing, and the
  correction screen marks where it stopped. Cropping the page into parts helps, and
  for print, **This computer reads them** has no such limit.
- **Files with the same name** in one batch are numbered: `letter.pdf`,
  `letter_2.pdf`, `letter_3.pdf`.
- **Correcting PDFs that already had text.** If another program made a PDF
  searchable, its text stays in there next to the corrected one. Choose the scan
  itself instead of such a PDF. And hOCR files from earlier versions don't record
  where paragraphs begin, so a `.txt` made from one has no blank lines.
- **Privacy:** your pages are sent to the AI service you choose, when you transcribe, and
  nowhere else, unless you have finished files saved to the cloud. What it may do with them depends on the service and on whether you pay
  (see [What does it cost?](#what-does-it-cost)), so check it against your institution's
  policy. If your own computer reads them or you
  type the text yourself, no page is sent anywhere. Opening Advanced settings asks GitHub for
  newer accuracy figures, once a week at most. That request says nothing about you or your
  pages, though GitHub sees your internet address, as every website does. You can turn it off there.
- **Text you type or paste needs the line breaks of the page.** From them, CursBreaker
  finds the place of about 98 in 100 words. A text without any can't be placed.
- **PDF/UA:** the PDFs are tagged, but CursBreaker doesn't label them as PDF/UA, because
  that takes a person's judgment, for example on headings and tables. A valid PDF/A-2b
  file stays valid.
- **Services differ in how well they place lines**, but it matters little, because
  their boxes are only a hint. It is still wise to look at a sample page with
  **Check & correct** before a large batch.

## Downloads / packaging

A GitHub Actions workflow (`.github/workflows/build.yml`) builds standalone
executables for Windows, macOS and Linux with PyInstaller on tagged releases. They
need nothing else, not even Python: Tesseract is in them too, with the data for
all languages. [`docs/bundling-tesseract.md`](docs/bundling-tesseract.md) has the details.

## Credits & license

- Transcription approach inspired by Mark Humphries' *Generative History* work
  and the [Transcription Pearl](https://github.com/mhumphries2323/Transcription_Pearl)
  GUI.
- Print is read by [Tesseract](https://github.com/tesseract-ocr/tesseract), with its
  [language data](https://github.com/tesseract-ocr/tessdata_fast) (Apache License 2.0),
  through [tesserocr](https://github.com/sirfz/tesserocr) (MIT) and
  [Leptonica](https://github.com/DanBloomberg/leptonica) (BSD).
- PDF files are read and written by [PyMuPDF and MuPDF](https://github.com/pymupdf/PyMuPDF)
  (AGPL-3.0). The font of their text is [DejaVu Sans](https://dejavu-fonts.github.io/).
- The accuracy figures come from [Genea Research](https://www.genea.ca/rankings/).
- **All the other libraries,** each with its license, are listed in the app: press
  **credits and licenses** at the bottom of the start page.
- CursBreaker itself is licensed under **AGPL-3.0-or-later** (see `LICENSE`).
