"""Unduh arsip resmi dan catat sidik jari data untuk reproduksi."""
import argparse
import base64
import hashlib
import os
import shutil
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

URL = "https://www.kaggle.com/api/v1/datasets/download/andrewmvd/helmet-detection"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--archive", type=Path, default=Path("raw/helmet.zip"))
    p.add_argument("--sha256")
    a = p.parse_args()
    a.archive.parent.mkdir(parents=True, exist_ok=True)
    if not a.archive.exists():
        headers = {}
        if os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY"):
            pair = os.environ["KAGGLE_USERNAME"] + ":" + os.environ["KAGGLE_KEY"]
            headers["Authorization"] = "Basic " + base64.b64encode(pair.encode()).decode()
        temp = a.archive.with_suffix(".part")
        with urlopen(Request(URL, headers=headers), timeout=180) as src, temp.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        with zipfile.ZipFile(temp) as z:
            if z.testzip():
                raise ValueError("Arsip rusak")
        temp.replace(a.archive)
    with a.archive.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if a.sha256 and digest != a.sha256:
        raise ValueError("SHA256 berbeda")
    print("SHA256", digest)
    target = a.archive.parent / "kaggle"
    with zipfile.ZipFile(a.archive) as z:
        for member in z.infolist():
            if not (target / member.filename).resolve().is_relative_to(target.resolve()):
                raise ValueError(member.filename)
            z.extract(member, target)


if __name__ == "__main__":
    main()
