"""The folder that finished files go to, which belongs to the person.

Files are put there as soon as they are finished, without asking: so nobody has to
look for a download, or loses work by closing a window. From then on they are the
person's. One that they have changed is never overwritten, and nothing is deleted.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from platformdirs import user_documents_dir

from . import cloud
from .config import APP_NAME, Settings

# What is remembered of a file that was put there: its name, when it was last changed
# (in nanoseconds), and its size.
Known = tuple[str, int, int]


def results_root(settings: Settings) -> Path | cloud.Address:
    """The folder that a person has chosen for their results, or else
    Documents/CursBreaker. ``CURSBREAKER_RESULTS_DIR`` can put it somewhere else for
    everybody who uses a computer. Either can be an address in the cloud."""
    chosen = settings.results_folder or os.environ.get("CURSBREAKER_RESULTS_DIR")
    if not chosen:
        return Path(user_documents_dir()) / APP_NAME
    return cloud.parse(chosen) or Path(chosen.strip().strip('"')).expanduser()


def new_folder(settings: Settings, name: str) -> Path | cloud.Address:
    """Make a folder of this name for the results of one batch, or of a name like it
    if there is one already."""
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', " ", name)  # Windows allows none of these
    name = " ".join(name.split())[:80].rstrip(" .") or APP_NAME
    root = results_root(settings)
    if isinstance(root, cloud.Address):
        root = _writable(root)
        store, folder, n = cloud.store(root, settings), root / name.replace("%", " "), 1
        while store.has_folder(folder.path):  # it is made by putting something into it
            n += 1
            folder = root / f"{name} ({n})".replace("%", " ")
        return folder
    root.mkdir(parents=True, exist_ok=True)
    folder, n = root / name, 1
    while True:
        try:
            folder.mkdir()
            return folder
        except FileExistsError:
            n += 1
            folder = root / f"{name} ({n})"


def _writable(address: cloud.Address) -> cloud.Address:
    if address.kind == "web":
        raise cloud.CloudTrouble(
            "address", "Files can't be saved to an ordinary web link, only read from it."
        )
    return address


def put(
    source: Path, folder: Path | cloud.Address, name: str, known: Known | None = None,
    settings: Settings | None = None,
) -> Known:
    """Copy a finished file into the person's folder, in place of the copy that was
    put there before, which ``known`` describes. If they have changed that one, or have
    a file of their own by this name, the new one goes beside it. Returns what to
    remember of it."""
    if isinstance(folder, cloud.Address):
        return _put_in_cloud(source, _writable(folder), name, known, settings or Settings())
    folder.mkdir(parents=True, exist_ok=True)  # they may have moved it away
    target = folder / (known[0] if known else name)
    n = 1
    while target.exists() and not _is_ours(target, known):
        n += 1
        target = folder / _numbered(name, n)
    partial = target.with_name(target.name + ".tmp")
    try:
        shutil.copyfile(source, partial)
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)
    now = target.stat()
    return target.name, now.st_mtime_ns, now.st_size


def _numbered(name: str, n: int) -> str:
    ending = ".alto.xml" if name.endswith(".alto.xml") else Path(name).suffix
    return f"{name.removesuffix(ending)} ({n}){ending}"


def _put_in_cloud(
    source: Path, folder: cloud.Address, name: str, known: Known | None, settings: Settings
) -> Known:
    store = cloud.store(folder, settings)
    target, n = known[0] if known else name, 1
    while stamp := store.stamp((folder / target).path):
        if known and target == known[0] and stamp == tuple(known[1:]):
            break
        n += 1
        target = _numbered(name, n)
    store.upload(source, (folder / target).path)
    changed, size = store.stamp((folder / target).path) or (0, 0)
    return target, changed, size


def _is_ours(target: Path, known: Known | None) -> bool:
    """Whether a file is still the way it was put there. Some disks only keep the time
    of a change to within two seconds."""
    if known is None or target.name != known[0]:
        return False
    now = target.stat()
    return now.st_size == known[2] and abs(now.st_mtime_ns - known[1]) <= 2_000_000_000


def show(folder: Path) -> None:
    """Open a folder in the program this computer has for that."""
    if sys.platform == "win32":
        os.startfile(folder)  # noqa: S606 -- a folder, not a program
    else:
        opener = "open" if sys.platform == "darwin" else "xdg-open"
        subprocess.Popen(
            [opener, str(folder)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
