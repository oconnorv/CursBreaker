"""Guards for the accessibility of the page (WCAG 2.2, up to level AAA).

The contrast checks parse the real colour tokens out of styles.css and compute
the ratios, so a future colour tweak that drops below the AAA 7:1 threshold fails
here rather than shipping. The others lock in what can be seen in the files: names for
everything, target size, text that can be enlarged, abbreviations, landmarks, a
glossary in plain language. What only shows in a browser is listed, with how to check
it, in docs/accessibility.md.
"""
import re

import lxml.html
from fastapi.testclient import TestClient

from cursbreaker.server import app

client = TestClient(app)

AAA_NORMAL = 7.0  # WCAG 1.4.6 Contrast (Enhanced), normal-size text


# --- colour math --------------------------------------------------------- #
def _rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def _over(fg, alpha, bg):
    return tuple(fg[i] * alpha + bg[i] * (1 - alpha) for i in range(3))


def _lum(c):
    def ch(v):
        v /= 255
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    r, g, b = (ch(x) for x in c)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _ratio(fg, bg):
    a, b = _lum(fg), _lum(bg)
    hi, lo = max(a, b), min(a, b)
    return (hi + 0.05) / (lo + 0.05)


def _theme_vars(css, selector):
    """Extract `--name: #hex;` tokens from one rule block."""
    block = css[css.index(selector) + len(selector):]
    block = block[block.index("{") + 1: block.index("}")]
    out = {}
    for name, val in re.findall(r"--([\w-]+):\s*(#[0-9a-fA-F]{6})", block):
        out[name] = _rgb(val)
    return out


def _css():
    r = client.get("/static/styles.css")
    assert r.status_code == 200
    return r.text


def _html():
    return client.get("/").text


def _page():
    return lxml.html.fromstring(_html())


# --- 1.4.6 Contrast (Enhanced), 1.4.11 Non-text Contrast ----------------- #
def test_colors_have_enough_contrast_in_both_themes():
    css = _css()
    for theme in (":root", '[data-theme="light"]'):
        v = _theme_vars(css, theme)
        for behind in ("bg", "panel", "panel-2"):
            for text in ("text", "muted", "link", "ok-ink", "err-ink"):
                r = _ratio(v[text], v[behind])
                assert r >= AAA_NORMAL, f"{theme} {text} on {behind}: {r:.2f}:1"
            # Around fields and buttons, the mark of where the keyboard is, and the
            # filling of a button or of the progress bar.
            for mark in ("line", "focus", "primary"):
                r = _ratio(v[mark], v[behind])
                assert r >= 3, f"{theme} {mark} on {behind}: {r:.2f}:1"
        r = _ratio(v["on-primary"], v["primary"])
        assert r >= AAA_NORMAL, f"{theme} text on the main buttons: {r:.2f}:1"


def test_every_color_is_one_of_those():
    """The check above only helps if nothing brings in a colour of its own. What may:
    the logo, shadows, and the marks on the scan, which are checked below."""
    css = _css()
    rules = css[css.index("html {"):]
    for rule in re.findall(r"[^{}]+\{[^{}]*#[0-9a-f]{3,6}[^{}]*\}", rules):
        assert re.search(r"\.(logo|review-sheet|strip)\b", rule), rule


# --- 1.4.6, applied: links must actually use the AAA --link token -------- #
def test_links_use_the_link_token_not_the_browser_default():
    """A 7:1 --link token only helps if links actually use it. The user-agent default
    (#0000EE, ~1.7:1 on the dark panel -- and #551A8B, ~1.5:1, once visited) is well
    under AAA. So one rule colours every link, wherever it is."""
    css = _css()
    assert re.search(r"^a \{ color: var\(--link\); text-decoration: underline;", css, re.M)
    assert not re.search(r"\ba:visited", css)


# --- 1.4.4 Resize Text --------------------------------------------------- #
def test_text_follows_the_size_that_is_set_in_the_browser():
    """Someone who has set their browser to large letters gets them here too. Sizes in
    pixels would ignore that."""
    css = _css()
    sizes = re.findall(r"(?:font-size: |font: [^;]*?)([\d.]+)(rem|em|px|pt|%)", css)
    assert len(sizes) > 15
    assert not [size for size in sizes if size[1] in ("px", "pt")]
    # ... and can choose larger ones on the page itself.
    for size in ("large", "largest"):
        assert re.search(rf'html\[data-text="{size}"\] {{ font-size: 1[4-9]\d%', css)
        assert _page().xpath(f"//input[@name='text'][@value='{size}']")


# --- 2.5.5 Target Size (Enhanced) ---------------------------------------- #
def test_interactive_targets_are_at_least_44px():
    css = _css()
    for selector in (
        ".skip-link {", ".btn {", "input[type=text], input[type=number], select, textarea {",
        ".choice {", ".checks label {", "summary {", ".rm {", ".back {", ".earlier-list a {",
        ".download-list a {", ".folder-item {", ".line-checked {",
    ):
        start = css.index("\n" + selector)
        assert "min-height: 44px" in css[start: css.index("}", start)], selector


# --- 1.3.1, 4.1.2: names for everything ---------------------------------- #
def test_every_field_and_button_has_a_name():
    page = _page()
    named = set(page.xpath("//label/@for"))
    fields = page.xpath("//input[not(@hidden)] | //select | //textarea")
    assert len(fields) > 25
    for field in fields:
        assert (
            field.get("id") in named or field.get("aria-label") or field.xpath("ancestor::label")
        ), lxml.html.tostring(field)
    # A few get their words from a script, before they are shown.
    filled = {"carry-on", "review-switch-text"}
    for button in page.xpath("//button"):
        assert (
            button.text_content().strip() or button.get("aria-label") or button.get("id") in filled
        ), lxml.html.tostring(button)
    for group in page.xpath("//fieldset"):
        assert group.xpath("./legend"), group.get("id")


def test_what_describes_something_is_there():
    page = _page()
    ids = page.xpath("//@id")
    assert len(ids) == len(set(ids))
    pointers = page.xpath("//@aria-labelledby | //@aria-describedby | //label/@for")
    assert len(pointers) > 25
    for pointer in pointers:
        assert set(pointer.split()) <= set(ids), pointer


def test_every_window_has_a_title():
    dialogs = _page().xpath("//dialog")
    assert len(dialogs) >= 5
    for dialog in dialogs:
        (heading,) = dialog.xpath(f".//h2[@id='{dialog.get('aria-labelledby')}']")
        assert heading is not None


# --- 3.2.5 Change on Request --------------------------------------------- #
def test_links_say_when_they_open_a_new_tab():
    page = _page()
    (footer,) = page.xpath("//footer")
    assert "These links open in a new tab." in footer.text_content()
    filled = {"key-link", "waiting-link"}  # by a script
    links = page.xpath("//a[@target='_blank'][not(ancestor::footer)]")
    for link in links:
        assert link.get("id") in filled or "(in a new tab)" in link.text_content()
    for name in ("app.js", "settings.js"):
        script = client.get(f"/static/{name}").text
        for link in re.findall(r'target="_blank".*', script):
            assert "(in a new tab)" in link, link
        for wanted in filled:
            for text in re.findall(rf'\$\("{wanted}"\)\.textContent = ([^;]*);', script, re.S):
                assert "(in a new tab)" in text


# --- 3.1.4 Abbreviations ------------------------------------------------- #
def test_domain_abbreviations_are_expanded():
    html = _html()
    # First use of each jargon abbreviation carries an expansion mechanism.
    for term in ("hOCR", "OCR", "API", "PDF", "TIFF", "JPEG", "DPI"):
        assert f">{term}</abbr>" in html, f"{term} not wrapped in <abbr>"
    assert '<abbr title="' in html


# --- 1.3.6 Identify Purpose (landmarks) ---------------------------------- #
def test_page_has_explicit_landmark_roles():
    html = _html()
    assert 'role="banner"' in html        # header
    assert 'role="contentinfo"' in html   # footer
    assert "<main" in html                 # main landmark


# --- 3.1.3 / 3.1.5 plain-language support -------------------------------- #
def test_plain_language_glossary_present():
    html = _html()
    assert "Glossary" in html
    (glossary,) = _page().xpath("//*[contains(@class, 'glossary')]")
    # Defines the core terms a newcomer wouldn't know.
    terms = [term.text_content() for term in glossary.xpath(".//dt")]
    for term in ("Handwriting transcription", "AI service", "Bounding box", "API key", "Token"):
        assert term in terms


# --- the correction screen ------------------------------------------------ #
def _review_js():
    return client.get("/static/review.js").text


def test_correction_screen_controls_are_named():
    (dialog,) = lxml.html.fromstring(_html()).xpath("//dialog[@id='review']")
    assert dialog.get("aria-labelledby") == "review-title"
    controls = dialog.xpath(".//button | .//select | .//*[@tabindex]")
    assert len(controls) >= 8
    for control in controls:
        if control.get("id") != "review-switch-text":  # says which text it brings back
            assert control.get("aria-label") or control.text_content().strip(), control.get("id")
    # Each line's text field and its group of buttons say which line they are for.
    assert _review_js().count('setAttribute("aria-label", `Line ${i + 1}`)') == 2


def test_correction_screen_announces_saving_and_trouble():
    html = _html()
    assert 'id="review-status" role="status"' in html
    # "Saving..." comes and goes with every pause in typing: shown, not read out.
    assert 'id="review-saving" aria-hidden="true"' in html


def test_marks_on_the_scan_can_be_told_apart():
    """1.4.11: they show on white and on aged paper, and 1.4.1: lines that need a
    look are dashed and say so in words, not only in another colour."""
    css = _css()
    marks = re.findall(r"\.review-sheet [^{]*\{[^}]*stroke: (#[0-9a-f]{6})", css)
    assert len(marks) == 3
    for paper in ("#ffffff", "#e6d5b0"):
        for mark in marks:
            assert _ratio(_rgb(mark), _rgb(paper)) >= 3, f"{mark} on {paper}"
    assert re.search(r"\.review-sheet \.doubtful \{[^}]*stroke-dasharray", css)
    assert _review_js().count("<b>Needs a look:</b>") == 4


def test_drawing_a_box_does_not_take_a_mouse():
    html, js = _html(), _review_js()
    assert "By keyboard: arrow keys move the box" in html
    assert "drawWithKeys" in js
    # 2.5.7: nor dragging. Two clicks do the same.
    assert "or click two opposite corners" in html
