# Tesseract in CursBreaker

Reading print (**This computer reads them**), and the optional refinement of word positions, use
[Tesseract](https://github.com/tesseract-ocr/tesseract). It is built in: people who use
CursBreaker don't install it, and can't have a version that doesn't fit.

## Where it comes from

- **The engine** is the Python package
  [`tesserocr`](https://pypi.org/project/tesserocr/) (MIT). Its ready-made packages hold
  Tesseract, Leptonica and the image libraries they need, so `pip install .` is enough.
  CursBreaker calls the engine directly; no separate program is started.
- **English** is in `src/cursbreaker/tessdata`. It is the file from
  [tessdata_fast](https://github.com/tesseract-ocr/tessdata_fast) (4 MB). On worn newsprint
  the one from [tessdata_best](https://github.com/tesseract-ocr/tessdata_best) (15 MB) read
  93 words in 100 right instead of 91, and took two to three times as long. To use it, put
  it into the user's folder below, which comes first.
- **Columns** are found by CursBreaker's own code, `src/cursbreaker/layout.py`, which hands
  Tesseract one column at a time.

`src/cursbreaker/tesseract_client.py` is the only module that knows about any of this.

## Languages

A language is one `.traineddata` file. They are looked for in this order:

1. The user's own folder, which **Advanced settings** names:
   - Windows: `%LOCALAPPDATA%\CursBreaker\tesseract\tessdata`
   - macOS: `~/Library/Application Support/CursBreaker/tesseract/tessdata`
   - Linux: `~/.local/share/CursBreaker/tesseract/tessdata`
2. The languages that come with CursBreaker.
3. Those of a Tesseract that is installed separately: in `$TESSDATA_PREFIX`, or where its
   installers usually put them.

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
installed `tesserocr` package. The languages in `packaging/bundled_languages.txt` are
downloaded first:

```bash
pip install . pyinstaller
python packaging/fetch_languages.py
pyinstaller packaging/cursbreaker.spec
```

To ship another language, add its code to that list.

## Licences

Tesseract and its language data are under the Apache License 2.0, which may be combined
with CursBreaker's AGPL-3.0-or-later. Its text lies beside the English data. The standalone
builds also pass on the image libraries in `tesserocr`; `packaging/tesseract_licenses.txt`
has their licences and goes into every build.
