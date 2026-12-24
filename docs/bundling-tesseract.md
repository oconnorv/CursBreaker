# Tesseract in CursBreaker

Reading print (**This computer reads them**), and the optional refinement of word positions, use
[Tesseract](https://github.com/tesseract-ocr/tesseract). It is built in: people who use
CursBreaker don't install it, and can't have a version that doesn't fit.

## Where it comes from

- **The engine** is the Python package
  [`tesserocr`](https://pypi.org/project/tesserocr/) (MIT). Its ready-made packages hold
  Tesseract, Leptonica and the image libraries they need, so `pip install .` is enough.
  CursBreaker calls the engine directly; no separate program is started.
- **The languages** are in `src/cursbreaker/tessdata`: 42 files, 126 MB, from version
  `8741641` of [tessdata_fast](https://github.com/tesseract-ocr/tessdata_fast). They come
  with every way to run CursBreaker, so nobody has to find, download or install one. On
  worn newsprint the English file from
  [tessdata_best](https://github.com/tesseract-ocr/tessdata_best) (15 MB instead of 4) read
  93 words in 100 right instead of 91, and took two to three times as long.
- **Columns** are found by CursBreaker's own code, `src/cursbreaker/layout.py`, which hands
  Tesseract one column at a time.

`src/cursbreaker/tesseract_client.py` is the only module that knows about any of this.

## Languages

People choose one language, **Language of the documents** in Advanced settings. German in
Fraktur type is a choice of its own there. Hawaiian and Navajo can be chosen too, but
Tesseract doesn't know them: print in them is read as if it were English, and the first
page says so.

To add a language, put its `.traineddata` file into `src/cursbreaker/tessdata`, and its
name into `_CODES` in `tesseract_client.py` and `DOCUMENT_LANGUAGES` in
`static/settings.js`. The tests notice if one of the three is missing.

## Computers without a ready-made engine

`pyproject.toml` leaves `tesserocr` out where there is no ready-made package, so that
CursBreaker can still be installed there: on macOS before 15, and for Python on Windows
with an ARM processor. CursBreaker then says why it can't read print there. Everything
else works.

### Older Macs

The engine can be built there with [Homebrew](https://brew.sh):

```bash
brew install tesseract leptonica pkg-config
pip install tesserocr
```

## The standalone builds

`packaging/cursbreaker.spec` takes the engine, its libraries and their licences from the
installed `tesserocr` package. The languages come
from the source code.

```bash
pip install . pyinstaller
pyinstaller packaging/cursbreaker.spec
```

## Licences

Tesseract and its language data are under the Apache License 2.0, which may be combined
with CursBreaker's AGPL-3.0-or-later. Its text lies beside that data. The standalone
builds also pass on the image libraries in `tesserocr`; `src/cursbreaker/licenses/tesseract.txt`
has their licences. The page **credits and licenses** in the app shows them, with those of
everything else that is in a build.
