"""Siapkan VOC Kaggle atau ekspor YOLO manual; jalankan dari root proyek."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
import shutil
import tempfile
import xml.etree.ElementTree as ET

from scipy.fft import dctn
from PIL import Image
import numpy as np
import yaml

NAMES = ["with_helmet", "without_helmet"]
MAPPING = {"helmet": 0, "withhelmet": 0, "wearhelmet": 0, "helm": 0,
           "withouthelmet": 1, "nohelmet": 1, "nonhelmet": 1, "kepala": 1}
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ["train", "val", "test"]


def phash(im):
    """Hash DCT 64 bit, dihitung pada luminans yang diperkecil."""
    pixels = np.asarray(im.convert("L").resize((32, 32), Image.Resampling.LANCZOS))
    low = dctn(pixels.astype(float), type=2)[:8, :8]
    return int.from_bytes(np.packbits(low > np.median(low)).tobytes(), "big")


def class_id(name):
    return MAPPING.get(re.sub("[^a-z]", "", str(name).lower()))


def read_boxes(f, voc, names, size):
    if voc:
        root = ET.parse(voc).getroot()
        w, h = size
        if (int(root.findtext("size/width")), int(root.findtext("size/height"))) != size:
            raise ValueError("ukuran XML berbeda")
        for obj in root.findall("object"):
            c = class_id(obj.findtext("name"))
            if c is None:
                continue
            b = obj.find("bndbox")
            x1,y1,x2,y2 = [float(b.findtext(k)) for k in ("xmin","ymin","xmax","ymax")]
            yield c, (x1+x2)/(2*w), (y1+y2)/(2*h), (x2-x1)/w, (y2-y1)/h
    else:
        parts = list(f.parts)
        idx = max(i for i, v in enumerate(parts) if v.lower() == "images")
        parts[idx] = "labels"
        label = Path(*parts).with_suffix(".txt")
        for line in label.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            raw, x, y, w, h = line.split()
            key = int(raw)
            if key < 0:
                raise ValueError("ID negatif")
            c = class_id(names[key])
            if c is not None:
                yield c, float(x), float(y), float(w), float(h)


def valid(row):
    _, x,y,w,h = row
    return (all(math.isfinite(v) for v in row) and w > 0 and h > 0
            and x-w/2 >= -1e-9 and y-h/2 >= -1e-9
            and x+w/2 <= 1+1e-9 and y+h/2 <= 1+1e-9)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--roots", type=Path, nargs="+", default=[Path("raw/kaggle")])
    p.add_argument("--exclude", type=Path, default=Path(".."),
                   help="Foto inferensi di tingkat teratas folder ini")
    p.add_argument("--out", type=Path, default=Path("dataset"))
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError("Gunakan --out baru untuk menjaga split sebelumnya")
    seen, rows, audit = [], [], Counter()
    for f in sorted(a.exclude.glob("*")):
        if f.suffix.lower() in EXT:
            with Image.open(f) as im:
                seen.append(phash(im))
    for index, base in enumerate(a.roots):
        xmls = {f.stem.lower(): f for f in base.rglob("*.xml")}
        cfg = next(iter(sorted(base.rglob("data.yaml"))), None)
        names = yaml.safe_load(cfg.read_text())["names"] if cfg else {}
        if not xmls and not names:
            raise ValueError(f"Anotasi tidak ditemukan di {base}")
        for f in sorted(base.rglob("*")):
            if f.suffix.lower() not in EXT:
                continue
            try:
                with Image.open(f) as im:
                    im.load()
                    boxes = list(read_boxes(f, xmls.get(f.stem.lower()), names, im.size))
                    ph = phash(im)
                # Karantina seluruh gambar agar label yang rusak tidak menjadi negatif palsu.
                if not all(map(valid, boxes)):
                    raise ValueError("box di luar gambar")
            except (OSError, ValueError, TypeError, IndexError, KeyError, AttributeError, ET.ParseError) as exc:
                audit[str(type(exc).__name__)] += 1
                continue
            if any((ph ^ old).bit_count() <= 5 for old in seen):
                audit["duplikat_atau_serupa"] += 1
                continue
            seen.append(ph)
            cls = {r[0] for r in boxes}
            # Varian augmentasi Roboflow dengan stem sama harus masuk satu split.
            group = re.split(r"\.rf\.",f.stem)[0]
            rows.append((f, sorted(set(boxes)), group, int(0 in cls)+2*int(1 in cls)))
    rng = random.Random(42)
    groups = defaultdict(list)
    for row in rows:
        groups[row[2]].append(row)
    grouped = list(groups.values())
    rng.shuffle(grouped)
    grouped.sort(key=len, reverse=True)
    totals = np.bincount([r[3] for r in rows], minlength=4)
    targets = np.outer([.7,.2,.1], totals)
    assigned = np.zeros((3,4))
    partitions = [[] for _ in SPLITS]
    for group in grouped:
        counts = np.bincount([r[3] for r in group], minlength=4)
        # Minimalkan perubahan galat relatif terhadap kuota tiap strata.
        cost = (((assigned+counts-targets)**2-(assigned-targets)**2)
                / np.maximum(targets,1)).sum(axis=1)
        i = int(np.argmin(cost))
        assigned[i] += counts
        partitions[i].extend(group)
    stats = {}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.out.parent) as temp:
        stage = Path(temp)/"dataset"
        manifest, train = [], []
        for split, items in zip(SPLITS, partitions):
            count = Counter(c for _,boxes,_,_ in items for c,*_ in boxes)
            if not count[0] or not count[1]:
                raise ValueError(f"Kelas kurang di {split}: {count}; audit={audit}")
            stats[split] = {"images":len(items),"boxes":{n:count[i] for i,n in enumerate(NAMES)}}
            for folder in ("images","labels"):
                (stage/folder/split).mkdir(parents=True)
            minority = min(range(2),key=count.get)
            for f, boxes, group, _ in items:
                key = hashlib.sha256(f.read_bytes()).hexdigest()
                rel = Path("images")/split/(key+f.suffix.lower())
                shutil.copyfile(f,stage/rel)
                (stage/"labels"/split/(key+".txt")).write_text(
                    "\n".join(" ".join(map(str,row)) for row in boxes), encoding="utf8")
                manifest.append(dict(source=str(f),file=str(rel),group=group,split=split))
                if split == "train":
                    copies = 1
                    if count[1-minority] > 2*count[minority] and any(r[0]==minority for r in boxes):
                        copies = 2
                    train.extend([str((a.out/rel).resolve())]*copies)
        (stage/"train.txt").write_text("\n".join(train),encoding="utf8")
        (stage/"manifest.json").write_text(json.dumps(manifest, indent=2),encoding="utf8")
        stats["audit"] = dict(audit)
        (stage/"stats.json").write_text(json.dumps(stats,indent=2))
        stage.rename(a.out)
    cfg = dict(path=str(a.out.resolve()),train="train.txt",val="images/val",test="images/test",names=NAMES)
    Path("configs/data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(json.dumps(stats,indent=2))


if __name__ == "__main__":
    main()

