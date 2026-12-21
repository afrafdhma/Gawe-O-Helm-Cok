"""Susun foto asli dan hasil deteksi sejajar, dalam resolusi asli."""
import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--predictions", type=Path, required=True)
    a = p.parse_args()
    out = a.predictions/"comparison"
    out.mkdir(exist_ok=True)
    pages = []
    with (a.predictions/"summary.csv").open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            rel = Path(row["file"])
            src = a.source if a.source.is_file() else a.source/rel
            with Image.open(src) as original, Image.open(a.predictions/"annotated"/rel) as result:
                before = ImageOps.exif_transpose(original).convert("RGB")
                after = result.convert("RGB")
            if before.size != after.size:
                raise ValueError(f"Dimensi berbeda: {rel}")
            w,h = before.size
            page = Image.new("RGB",(2*w+4,h+34),"#18212a")
            page.paste(before,(0,34))
            page.paste(after,(w+4,34))
            pen = ImageDraw.Draw(page)
            pen.text((8,9),f"Sebelum | {rel}", fill="white")
            pen.text((w+12,9),f"Sesudah | Tanpa helm terdeteksi: {row['without_helmet']}",fill="white")
            dest = out/rel.with_name(rel.name+".jpg")
            dest.parent.mkdir(parents=True,exist_ok=True)
            page.save(dest,quality=95)
            pages.append(ImageOps.contain(page,(1200,800)))
    sheet = Image.new("RGB",(max(p.width for p in pages),sum(p.height for p in pages)),"#18212a")
    y = 0
    for page in pages:
        sheet.paste(page,(0,y))
        y += page.height
    sheet.save(out/"before_after.jpg",quality=94)


if __name__ == "__main__":
    main()
