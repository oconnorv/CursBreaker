"""The person's folder for finished files."""

import os
from pathlib import Path

import pytest

from cursbreaker import results
from cursbreaker.config import Settings


@pytest.fixture
def made(tmp_path):
    source = tmp_path / "made.txt"
    source.write_text("first")
    return source


def _files(folder):
    return {path.name: path.read_text() for path in folder.iterdir()}


def test_results_go_to_the_documents_unless_someone_has_chosen(monkeypatch, tmp_path):
    assert results.results_root(Settings()) == tmp_path / "Documents"  # for these tests
    chosen = Settings(results_folder=str(tmp_path / "Archive"))
    assert results.results_root(chosen) == tmp_path / "Archive"
    monkeypatch.delenv("CURSBREAKER_RESULTS_DIR")
    monkeypatch.setattr(results, "user_documents_dir", lambda: "/home/ada/Documents")
    assert results.results_root(Settings()) == Path("/home/ada/Documents/CursBreaker")


def test_every_batch_gets_a_folder_of_its_own():
    first = results.new_folder(Settings(), "2026-12-23 Letter")
    second = results.new_folder(Settings(), "2026-12-23 Letter")
    assert (first.name, second.name) == ("2026-12-23 Letter", "2026-12-23 Letter (2)")


@pytest.mark.parametrize("name, folder", [
    ('Box 3: "Smith/Jones"?', "Box 3 Smith Jones"),
    ("Letter to Mrs. Lee...", "Letter to Mrs. Lee"),
    ("x" * 300, "x" * 80),
    ("???", "CursBreaker"),
])
def test_a_name_that_windows_would_refuse_is_made_to_fit(name, folder):
    assert results.new_folder(Settings(), name).name == folder


def test_a_newer_version_takes_the_place_of_ours(made, tmp_path):
    folder = tmp_path / "out"
    known = results.put(made, folder, "letter.txt")
    made.write_text("second")
    known = results.put(made, folder, "letter.txt", known)
    assert _files(folder) == {"letter.txt": "second"}
    folder.rename(tmp_path / "moved")  # they have filed it away
    results.put(made, folder, "letter.txt", known)
    assert _files(folder) == {"letter.txt": "second"}


def test_what_a_person_has_changed_is_never_overwritten(made, tmp_path):
    folder = tmp_path / "out"
    known = results.put(made, folder, "letter.alto.xml")
    (folder / "letter.alto.xml").write_text("with a note of mine")
    known = results.put(made, folder, "letter.alto.xml", known)
    made.write_text("second")
    known = results.put(made, folder, "letter.alto.xml", known)
    assert _files(folder) == {
        "letter.alto.xml": "with a note of mine", "letter (2).alto.xml": "second",
    }
    # Nor is a file of their own that happens to have the name.
    (folder / "notes.txt").write_text("mine")
    results.put(made, folder, "notes.txt")
    assert _files(folder)["notes.txt"] == "mine" and _files(folder)["notes (2).txt"] == "second"


def test_a_disk_that_keeps_coarse_times_is_no_reason_for_a_second_file(made, tmp_path):
    folder = tmp_path / "out"
    known = results.put(made, folder, "letter.txt")
    os.utime(folder / "letter.txt", ns=(known[1], known[1] - 1_900_000_000))  # as FAT rounds it
    results.put(made, folder, "letter.txt", known)
    assert _files(folder) == {"letter.txt": "first"}


def test_a_copy_that_fails_leaves_the_old_file(made, tmp_path, monkeypatch):
    folder = tmp_path / "out"
    known = results.put(made, folder, "letter.txt")

    def full(source, target):
        Path(target).write_text("ha")
        raise OSError(28, "No space left on device")

    made.write_text("second")
    monkeypatch.setattr(results.shutil, "copyfile", full)
    with pytest.raises(OSError):
        results.put(made, folder, "letter.txt", known)
    assert _files(folder) == {"letter.txt": "first"}
