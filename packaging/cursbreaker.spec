# -*- mode: python ; coding: utf-8 -*-
"""Cross-platform PyInstaller spec. Build with: pyinstaller packaging/cursbreaker.spec

It bundles, besides the code:
  1. the web page, the font for the searchable PDFs' text and Tesseract's data for
     every language, each where the code looks for it;
  2. what PyInstaller's analysis misses of uvicorn, the AI services' libraries and
     tesserocr, which is Tesseract itself.
"""

import sys
from pathlib import Path

from PyInstaller.utils.hooks import (
    collect_all, collect_delvewheel_libs_directory, collect_submodules, copy_metadata,
)

datas = [
    ("../src/cursbreaker/static", "cursbreaker/static"),
    ("../src/cursbreaker/published_test.json", "cursbreaker"),
    ("../src/cursbreaker/fonts", "cursbreaker/fonts"),
    ("../src/cursbreaker/tessdata", "cursbreaker/tessdata"),
    ("../src/cursbreaker/licenses", "cursbreaker/licenses"),
]

binaries = []
hiddenimports = collect_submodules("uvicorn")

# Every provider SDK is bundled, not just the default one: the provider is a
# runtime setting, so a packaged build that shipped only google.genai would
# fail the moment a user switched to Claude or OpenAI.
for pkg in (
    "fastapi", "starlette", "google.genai", "anthropic", "openai",
    "pymupdf", "lxml", "tesserocr",
    "boto3", "botocore", "google.cloud.storage", "azure.storage.blob", "azure.identity",
):
    pkg_datas, pkg_binaries, pkg_hidden = collect_all(pkg)
    datas += pkg_datas
    binaries += pkg_binaries
    hiddenimports += pkg_hidden

# On Windows, Tesseract's own libraries lie in a folder beside the package.
datas, binaries = collect_delvewheel_libs_directory("tesserocr", datas=datas, binaries=binaries)
# The licenses of all the libraries have to come along. The credits page shows them, and
# finds them through what each library says about itself.
sys.path.insert(0, str(Path(SPECPATH).parent / "src"))
from cursbreaker import credits

datas += copy_metadata("cursbreaker")
for dist in [*credits.distributions(), *map(credits.metadata.distribution, credits.BUILT_IN)]:
    datas += copy_metadata(dist.metadata["Name"])
    datas += [(str(dist.locate_file(f)), str(f.parent)) for f in credits.license_files(dist)
              if ".." not in f.parts and Path(dist.locate_file(f)).is_file()]


a = Analysis(
    ["launch.py"],
    pathex=["../src"],  # find the cursbreaker package even without `pip install`
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    # Only for typing commands into Python, which nobody does here.
    excludes=["readline"],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="cursbreaker",
    console=True,
    disable_windowed_traceback=False,
    # UPX is off: compressing shared libraries can corrupt them, and the target
    # users prioritize "it just works" over size.
    upx=False,
    # Only Windows shows an icon on a program that is a single file.
    icon="../src/cursbreaker/static/favicon.ico" if sys.platform == "win32" else None,
)
