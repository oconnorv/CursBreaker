# -*- mode: python ; coding: utf-8 -*-
"""Cross-platform PyInstaller spec. Build with: pyinstaller packaging/cursbreaker.spec

It bundles, besides the code:
  1. the web page, the font for the searchable PDFs' text and Tesseract's English
     data, each where the code looks for it;
  2. what PyInstaller's analysis misses of uvicorn, the AI services' libraries and
     tesserocr, which is Tesseract itself;
  3. the languages that ``packaging/fetch_languages.py`` has downloaded. Without
     them the build works just as well, in English.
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
]
languages = sorted((Path(SPECPATH) / "tessdata").glob("*.traineddata"))
datas += [(str(file), "cursbreaker/tessdata") for file in languages]
print(f"Bundling {len(languages)} more languages for Tesseract: {[file.stem for file in languages]}")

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
# The licences of tesserocr and of the libraries in it have to come along.
datas += copy_metadata("tesserocr") + [("tesseract_licenses.txt", "licenses")]


a = Analysis(
    ["launch.py"],
    pathex=["../src"],  # find the cursbreaker package even without `pip install`
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=[],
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
