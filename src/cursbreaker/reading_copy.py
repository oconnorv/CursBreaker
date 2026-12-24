"""A web page with nothing but the text, for people to read.

Of all the outputs, this is the one for those who can't read the scan, or small print.
A screen reader finds its way through it by the headings. However large the text is
made, it stays within the window, and it comes in the colors that the reader's computer
is set to. It can go on a website as it is, because nothing in it is loaded from
elsewhere.
"""

from __future__ import annotations

import re
from html import escape

from .models import PageResult

# The lines are kept the way they were written, but only for the eye: to a screen
# reader each paragraph is one piece, so it needn't stop at the end of every line. What
# doesn't fit into a line goes on below it, set in a little.
_STYLE = """
:root { color-scheme: light dark; background: Canvas; color: CanvasText; }
body { max-width: 40rem; margin: 0 auto; padding: 1.5rem 1rem 4rem;
  font: 1.25rem/1.7 system-ui, sans-serif; overflow-wrap: break-word; }
h1, h2 { line-height: 1.3; }
h1 { font-size: 1.75rem; }
h2 { font-size: 1.4rem; margin-top: 2.5em; }
p { margin: 0 0 1.5em; }
.origin { padding-bottom: 1.5em; border-bottom: 1px solid; }
.written { white-space: pre-wrap; text-indent: 1.5em hanging each-line; }
summary { padding: .5rem 0; cursor: pointer; }
ul { display: flex; flex-wrap: wrap; gap: 0 1.25rem; margin: 0; padding: 0; list-style: none; }
li a { display: inline-block; padding: .4rem 0; }
"""


def build_reading_copy(
    pages: list[PageResult], *, title: str, ocr_system: str = "", language: str = "en"
) -> str:
    several = len(pages) > 1
    parts = [f"<h1>{escape(title)}</h1>"]
    if origin := _origin(pages, ocr_system):
        parts.append(f'<p class="origin" lang="en">{origin}</p>')
    if several:
        links = "\n".join(
            f'<li><a href="#page-{n}">Page {n}</a></li>' for n in range(1, len(pages) + 1)
        )
        parts.append(
            '<nav lang="en" aria-label="Pages"><details><summary>Go to a page</summary>\n'
            f'<ul role="list">\n{links}\n</ul></details></nav>'
        )
    for n, page in enumerate(pages, start=1):
        if several:
            parts.append(f'<h2 id="page-{n}" lang="en">Page {n}</h2>')
        parts += [
            f'<p class="written" dir="auto">{escape(paragraph)}</p>'
            for paragraph in re.split(r"\n\s*\n", page.plain_text.strip()) if paragraph
        ] or ['<p lang="en">There is no transcription of this page.</p>']
    body = "\n".join(parts)
    return f"""<!DOCTYPE html>
<html lang="{escape(language or 'en')}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="generator" content="{escape(ocr_system or 'CursBreaker')}">
<title>{escape(title)}</title>
<style>{_STYLE}</style>
</head>
<body>
<main>
{body}
</main>
</body>
</html>
"""


def _origin(pages: list[PageResult], ocr_system: str) -> str:
    """Whose reading this is, so that nobody takes it for more than that."""
    progress = [page.progress() for page in pages]
    lines, checked = (sum(p[key] for p in progress) for key in ("lines", "checked"))
    if not lines or "(own)" in ocr_system:  # a person has typed it
        return ""
    who = "AI" if "handwriting" in ocr_system else "A computer"
    if checked == lines:
        return f"{who} has read this text from a scan, and a person has checked all of it."
    return f"{who} has read this text from a scan, so there may be mistakes in it. " + (
        f"A person has checked {checked} of its {lines} lines." if checked
        else "No one has checked it yet."
    )
