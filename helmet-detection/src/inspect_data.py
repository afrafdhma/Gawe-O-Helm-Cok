import argparse
from collections import Counter
import importlib.metadata as meta
import json
from pathlib import Path
import platform

from PIL import Image, ImageDraw, ImageOps
import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=Path(".."))
    a = p.parse_args()
    rows = []
    preview = Image.new("RGB",(640,440))
    pen = ImageDraw.Draw(preview)
    for f in sorted(a.source.iterdir()):
        if f.suffix.lower() not in {".jpg",".jpeg",".png",".bmp",".tiff",".webp"}:
            continue
        with Image.open(f) as im:
            rows.append(dict(file=f.name,format=im.format,width=im.width,height=im.height))
            i = len(rows)-1
            if i < 4:
                tile = ImageOps.contain(ImageOps.exif_transpose(im),(320,195))
                x, y = (i%2)*320, (i//2)*220
                preview.paste(tile,(x,y))
                pen.text((x,y+198),f.name)
    if not rows:
        raise ValueError("Tidak ada gambar")
    gpu = torch.cuda.is_available()
    report = dict(images=rows,formats=dict(Counter(r["format"] for r in rows)),
                  python=platform.python_version(),system=platform.platform(),cuda=gpu,
                  gpu=torch.cuda.get_device_name(0) if gpu else None,
                  versions={k:meta.version(k) for k in ["ultralytics","torch","torchvision","pillow"]})
    Path("runs").mkdir(exist_ok=True)
    preview.save("runs/samples.jpg")
    Path("runs/inspection.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
