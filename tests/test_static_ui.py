"""Structural guards for the static UI (layout, not accessibility per se).

The staged-files list must stay a single bounded, scrollable panel. When a large
batch is added (e.g. a whole imaged book, hundreds of pages), it should scroll
inside a fixed-size box instead of growing an unbounded tower of per-file cards
that pushes the next step, the Transcribe button, far below the fold. This mirrors
the list of what has happened under the progress bar.
"""
import re

from fastapi.testclient import TestClient

from cursbreaker.images import SUPPORTED_EXT
from cursbreaker.pipeline import OUTPUT_FORMATS
from cursbreaker.server import app

client = TestClient(app)


def _css():
    r = client.get("/static/styles.css")
    assert r.status_code == 200
    return r.text


def _block(css, selector):
    """Return the rule body for `selector` (from the selector to its closing }), so
    assertions can't leak into adjacent rules."""
    i = css.index(selector)
    return css[i: css.index("}", i) + 1]


def test_staged_list_is_a_single_bounded_scroll_box():
    block = _block(_css(), ".staged {")
    # A capped height with its own scrollbar = one fixed-size box.
    assert "max-height:" in block, ".staged must cap its height"
    assert "overflow-y: auto" in block, ".staged must scroll when it overflows"
    # It reads as one panel (border + background), not N free-floating cards.
    assert "border:" in block and "border-radius:" in block, ".staged should be a panel"


def test_staged_rows_are_flat_not_individual_cards():
    css = _css()
    row = _block(css, ".staged li {")
    # The standalone-card look (each row its own panel background) is gone; rows
    # sit flat inside the shared box, separated by a divider instead.
    assert "background:" not in row, ".staged li should not be a standalone card"
    assert ".staged li + li" in css, "rows should be divided by a hairline"


def test_remove_button_keeps_its_44px_target_inside_the_box():
    # Regression guard: flattening the rows must not shrink the remove control
    # below the 2.5.5 target size.
    block = _block(_css(), "\n.rm {")
    assert "min-width: 44px" in block and "min-height: 44px" in block
    assert "flex: none" in block  # a long file name doesn't squeeze it


def test_results_offer_type_filtered_bulk_download():
    """Copies can be downloaded by kind, all in one go. What each kind is for is said
    right there: five files of the same name are a puzzle otherwise."""
    html, script = client.get("/").text, client.get("/static/app.js").text
    kinds = re.search(r"const KINDS = \{(.*?)\};", script).group(1)
    assert set(re.findall(r"(\w+):", kinds)) == set(OUTPUT_FORMATS)
    for kind in OUTPUT_FORMATS:
        assert re.search(rf'<input type="checkbox" id="dl-{kind}" value="{kind}" checked />', html)
        assert re.search(rf'<li id="about-{kind}">', html)
        # The advanced settings are where to choose which ones are made at all.
        assert f'<label><input type="checkbox" value="{kind}" />' in html
    assert 'id="dl-types-fieldset"' in html and 'id="dl-selected"' in html


def test_disabled_buttons_read_as_inactive():
    """A disabled button must look inactive, not just be inert. Without a general
    ``.btn:disabled`` rule, plain buttons stayed full-opacity with a pointer cursor --
    looking clickable but doing nothing."""
    css = _css()
    block = _block(css, ".btn:disabled {")
    assert "opacity:" in block, "disabled buttons should be dimmed"
    assert "cursor: not-allowed" in block, "disabled buttons should show not-allowed"
    # The hover highlight (a clickable affordance) must not apply while disabled.
    assert ".btn:not(:disabled):hover" in css, "disabled buttons should not get hover styling"


def test_skip_overlay_control_present_and_hidden_by_default():
    """'Leave the text of PDFs that can be searched already' is only offered once there
    are such files on the list, which the server finds out in the background."""
    html = client.get("/").text
    assert '<label id="skip-overlay-wrap" class="choice" hidden>' in html
    assert 'id="skip-overlay"' in html and 'id="skip-overlay-label"' in html
    assert '$("skip-overlay-wrap").hidden = ' in client.get("/static/app.js").text


def test_the_whole_list_can_be_emptied():
    """One button takes everything off the list to make room for something else. It is
    hidden while the list is empty, and says what it does."""
    html = client.get("/").text
    (button,) = re.findall(r'<button id="unstage"[^>]*>[^<]*</button>', html)
    assert " hidden>" in button and "Take all of them off the list" in button


def test_folder_picker_present():
    """'Choose a whole folder...' lets the user pick a folder instead of copy-pasting a
    path; a native OS dialog can't reveal absolute paths to a web page, so the picker
    (and its window) are served by the app itself. Files in it are read in place, not
    copied."""
    html = client.get("/").text
    assert 'id="browse-folder"' in html                 # the button
    assert 'id="folder-modal"' in html                  # the picker dialog
    for el in ('id="folder-list"', 'id="folder-up"', 'id="folder-use"',
               'id="folder-roots"', 'id="folder-path"', 'id="folder-go"'):
        assert el in html, el
    assert ".folder-list {" in _css()


def test_hidden_attribute_is_authoritative():
    """`.btn` sets `display`, which (as an author rule) overrides the UA sheet's
    `[hidden]{display:none}`. Without a global override, hiding a button via
    `el.hidden = true` -- Stop here, Carry on -- would leave it on screen. This
    rule keeps the reset visually correct."""
    assert "[hidden] { display: none !important; }" in _css()


def test_finished_files_can_be_chosen_for_correction():
    """Correcting often happens long after transcribing, and by someone else. All it
    takes is the scan and its .hocr file, chosen together in one go."""
    html = client.get("/").text
    assert 'id="open-finished"' in html
    chooser = re.search(r'<input[^>]*id="finished-input"[^>]*>', html).group(0)
    assert " multiple " in chooser
    accepted = re.search(r'accept="([^"]*)"', chooser).group(1).split(",")
    assert set(accepted) == SUPPORTED_EXT | {".hocr"}


def test_every_element_the_scripts_use_exists():
    """A script that looks for an element that isn't there stops in the middle, and the
    page seems dead."""
    html = client.get("/").text
    scripts = re.findall(r'<script src="(/static/[\w.-]+)\?v=\d+"></script>', html)
    assert len(scripts) == 5
    for name in scripts:
        js = client.get(name).text
        used = set(re.findall(r'\$\("([\w-]+)"\)', js))
        assert len(used) > 10 or name.endswith("common.js"), name
        for element in used:
            assert f'id="{element}"' in html + js, f"{element}, in {name}"


def test_names_in_the_scripts_do_not_get_in_each_others_way():
    """The scripts share one space for their names. A second function by the same name
    would silently take the place of the first."""
    names = []
    for script in ("common", "settings", "files", "review", "app"):
        js = client.get(f"/static/{script}.js").text
        names += re.findall(r"^(?:async )?(?:function|const|let) (\w+)", js, re.M)
    assert len(names) > 100
    assert not {name for name in names if names.count(name) > 1}
