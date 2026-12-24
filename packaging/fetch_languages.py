"""Download Tesseract's data for the languages in ``bundled_languages.txt``.

Run it before PyInstaller: ``python packaging/fetch_languages.py``. The files go into
``packaging/tessdata``, where ``cursbreaker.spec`` finds them. A language that can't
be downloaded is left out with a warning, so it never stops a release.
"""

import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = "https://github.com/tesseract-ocr/tessdata_fast/raw/main"


def main() -> None:
    folder = HERE / "tessdata"
    folder.mkdir(exist_ok=True)
    lines = (HERE / "bundled_languages.txt").read_text("utf-8").splitlines()
    for name in filter(None, (line.split("#")[0].strip() for line in lines)):
        file, part = folder / f"{name}.traineddata", folder / f"{name}.part"
        if file.exists():
            continue
        # curl is there on Windows, macOS and Linux, and knows their certificates.
        done = subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", part, f"{SOURCE}/{file.name}"])
        # A language that was renamed leaves a tiny file with its new name.
        if done.returncode == 0 and part.stat().st_size > 10_000:
            part.replace(file)
            print(f"{file.name}: {file.stat().st_size / 1e6:.1f} MB")
        else:
            part.unlink(missing_ok=True)
            print(f"::warning::Couldn't download {file.name}; the build will be without it")


if __name__ == "__main__":
    main()
