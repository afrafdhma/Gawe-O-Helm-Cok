import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw
from ultralytics import YOLO

NAMES = ["with_helmet", "without_helmet"]
EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--weights", required=True)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.7)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--out", type=Path, default=Path("runs/predict"))
    p.add_argument("--pseudo", action="store_true")
    a = p.parse_args()
    model = YOLO(a.weights)
    if model.names != dict(enumerate(NAMES)):
        raise ValueError(f"Kelas checkpoint berbeda: {model.names}")
    # Pilih file sebelum menulis output. Folder proyek bisa berada di dalam source.
    project = Path(__file__).resolve().parents[1]
    files = sorted(f for f in a.source.rglob("*") if f.suffix.lower() in EXT
                   and not f.resolve().is_relative_to(a.out.resolve())
                   and not any(f.resolve().is_relative_to(project / d)
                               for d in ("raw", "dataset", "runs", ".venv")))
    if a.source.is_file() and a.source.suffix.lower() in EXT:
        files = [a.source]
    if not files:
        raise ValueError("Folder gambar kosong")
    a.out.mkdir(parents=True, exist_ok=False)
    with (a.out/"results.csv").open("w", newline="", encoding="utf8") as det, (
            a.out/"summary.csv").open("w", newline="", encoding="utf8") as summary:
        boxes, counts = csv.writer(det), csv.writer(summary)
        boxes.writerow(["file","class","confidence","xmin","ymin","xmax","ymax"])
        counts.writerow(["file","without_helmet"])
        for f in files:
            rel = Path(f.name) if a.source.is_file() else f.relative_to(a.source)
            r = model.predict(str(f), conf=a.conf, iou=a.iou, imgsz=a.imgsz,
                              nms=True, verbose=False)[0]
            im = Image.fromarray(r.orig_img[:, :, ::-1])
            draw = ImageDraw.Draw(im)
            violations = 0
            labels = []
            for box in r.boxes.cpu():
                c, score = int(box.cls.item()), box.conf.item()
                xy = box.xyxy[0].tolist()
                color = "red" if c else "lime"
                draw.rectangle(xy, outline=color, width=3)
                draw.text((xy[0], max(0,xy[1]-13)), f"{NAMES[c]} {score:.3f}", fill=color,
                          stroke_width=1, stroke_fill="black")
                boxes.writerow([str(rel), NAMES[c], score, *xy])
                violations += c
                labels.append(" ".join(map(str, [c, *box.xywhn[0].tolist()])))
            dest = a.out/"annotated"/rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            im.save(dest)
            counts.writerow([str(rel), violations])
            if a.pseudo:
                # Simpan citra orientasi yang sama dengan koordinat hasil inferensi.
                img = a.out/"review/images"/rel.with_name(rel.name + ".png")
                lab = a.out/"review/labels"/rel.with_name(rel.name + ".txt")
                img.parent.mkdir(parents=True, exist_ok=True)
                lab.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(r.orig_img[:, :, ::-1]).save(img)
                lab.write_text("\n".join(labels), encoding="utf8")
        if a.pseudo:
            (a.out/"review/data.yaml").write_text("names: [with_helmet, without_helmet]\n")


if __name__ == "__main__":
    main()
