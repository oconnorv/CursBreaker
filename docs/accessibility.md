# Accessibility

CursBreaker aims to be usable by everyone. The goal is **WCAG 2.2 level AA in full, and
level AAA wherever this kind of program allows it**. This document says what has been
checked and how, what isn't met, and what nobody has checked yet. Last gone through on
December 23, 2026.

It is the maker's own assessment. No outside body has examined CursBreaker, and it hasn't
been tried by people who depend on assistive technology. If something gets in your way,
please [report it](https://github.com/oconnorv/cursbreaker/issues).

## The program

| What | How |
|---|---|
| **Contrast** (1.4.3, 1.4.6, 1.4.11) | Text has at least 7:1, in the light and the dark colors. Outlines of fields and the focus ring have at least 3:1. High-contrast modes of the system are followed. |
| **Colors and text size** | Light, dark, or the same as the computer. Three text sizes, on top of the size set in the browser. |
| **Enlarging** (1.4.4, 1.4.10) | At 400% zoom, or 320 pixels wide, everything stays usable without scrolling sideways, apart from the scan itself. |
| **Keyboard** (2.1.1, 2.1.3, 2.4.7) | Everything works without a mouse, and the focus can always be seen. When something disappears from the screen, the focus moves to a sensible place. A line's box is drawn with the arrow keys, or with two clicks instead of dragging (2.5.7). |
| **Size of what is pressed** (2.5.5) | At least 44 × 44 pixels, apart from links within a sentence. |
| **Names and structure** (1.3.1, 4.1.2, 2.4.10) | Every field, button and group has a name. Headings and landmarks divide the page. The window's title says how far a batch is. |
| **Messages** (4.1.3) | Screen readers are told when a batch begins, waits, goes on or ends, and not about every single page. |
| **Nothing by color alone** (1.4.1) | Good and bad news also differ in words and symbols. Lines worth a look are dashed on the scan, and the reason is given in words. |
| **No time limits** (2.2.3, 2.2.6) | Corrections are saved as they are typed. After an interruption, work goes on where it stopped. |
| **Motion** (2.3.3) | None if the system asks for less of it. |
| **Words** (3.1.3, 3.1.4) | Abbreviations are spelled out, a glossary explains the special words, and links that open a new tab say so. |
| **Text on the scan** (1.4.5, 1.4.9) | The scan is a picture of text by its nature. All of it is there as text next to it. |

### Not met

- **3.1.5 Reading level (AAA).** The screens are written in plain language, but some
  matters, such as hOCR, take more than nine years of school. The glossary helps; there is
  no separate simple version. WCAG itself doesn't recommend AAA for everything.
- **1.4.8 Visual presentation (AAA), in part.** Text and background can be light, dark or
  whatever the system's high-contrast mode sets, but not any color one likes.

## The files it makes

- **The searchable PDF** is tagged. A screen reader finds the text of each page in the
  order in which it was written, paragraph by paragraph, in the language chosen in
  Advanced settings, and the document has a title. In
  [veraPDF](https://verapdf.org), the PDFs pass every rule of PDF/UA-1 that a machine can
  check but one: they carry no label claiming to be PDF/UA. That is on purpose. Whether the reading order,
  headings and tables are right takes a person to judge, and CursBreaker doesn't
  mark headings or tables.
- **The web page** is the easiest to read. It can be enlarged at will, follows light and
  dark, and works at 320 pixels wide. It has the text of each page under a heading, and
  says whether a person has checked it.
- **What no program can promise** is that the text is right. AI makes mistakes. For
  something that people depend on, check it first.

Public bodies in the United States have to meet WCAG 2.1 level AA for what they put on the
web, from April 26, 2027 or April 26, 2028, depending on their size
([dates](https://titleii.org/deadlines)). These files are meant to help with that. They
don't make a website conform by themselves.

## How it is checked

**With every change, automatically:** `python -m pytest tests/test_accessibility.py`
computes the contrast of all text and marks in both sets of colors. It also checks
that text sizes can be enlarged, that everything pressed is large enough and
has a name, and that abbreviations are explained. `tests/test_tagged_pdf.py` and
`tests/test_reading_copy.py` do the same for the files.

**In a browser, by hand, whenever the screen changes.** This only shows there:

1. **Every view with [axe-core](https://github.com/dequelabs/axe-core)**, rules up to AAA
   and best practices, in light and dark: the start, each way of reading, a batch while it
   runs, waits and is done, both kinds of settings, the folder window, and the correction
   screen with its two dialogs for reading again and typing.
2. **Enlarging:** the same views at 320 pixels wide and with the largest text. Nothing may be
   cut off, overlap, or need scrolling sideways.
3. **Keyboard only:** choose a service, add a file, transcribe, correct a line, redraw its
   box, and close. The focus must always be visible, and never jump to the top.
4. **High contrast:** in the browser's tools, emulate `forced-colors: active`. Outlines,
   the focus and the lines on the scan must still be there.
5. **A finished PDF** with veraPDF (profile PDF/UA-1).

On December 23, 2026, steps 1 and 2 found nothing in 90 combinations of view, colors and
size, and step 5 only the missing label.

**Not checked yet:** a real screen reader (NVDA, JAWS, VoiceOver, Orca), voice
control, and Adobe Acrobat's own accessibility check.
