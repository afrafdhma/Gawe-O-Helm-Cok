import argparse
import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw
from ultralytics import YOLO
import yaml

from predict import NAMES


def overlap(a, b):
    inter = max(0,min(a[2],b[2])-max(a[0],b[0])) * max(0,min(a[3],b[3])-max(a[1],b[1]))
    total = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1])
    return inter/(total-inter) if total > inter else 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.25, help="Ambang contoh FP/FN")
    a = p.parse_args()
    model = YOLO(a.weights)
    if model.names != dict(enumerate(NAMES)):
        raise ValueError("Checkpoint bukan model dua kelas target")
    cfg = Path("configs/data.yaml").resolve()
    data = yaml.safe_load(cfg.read_text())
    m = model.val(data=str(cfg), split="test", imgsz=a.imgsz, batch=2, workers=0,
                  nms=True, conf=0.001, iou=0.7, plots=True,
                  project=str(Path("runs").resolve()), name="evaluation")
    out = Path(m.save_dir)
    keys = ["precision","recall","mAP50","mAP50-95"]
    metrics = {"overall":dict(zip(keys,map(float,m.mean_results()))), "classes":{}}
    for i, cls in enumerate(m.box.ap_class_index):
        metrics["classes"][NAMES[cls]] = dict(zip(keys,map(float,m.class_result(i))))
    (out/"metrics.json").write_text(json.dumps(metrics,indent=2))
    print(json.dumps(metrics,indent=2))
    root = Path(data["path"])
    # Matching satu-ke-satu per kelas dengan IoU 0.5 menurut urutan confidence.
    with (out/"errors.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image","error","class","x1","y1","x2","y2","score"])
        saved = {"FP":0, "FN":0}
        for img in sorted((root/data["test"]).iterdir()):
            pred = model.predict(str(img), imgsz=a.imgsz, conf=a.conf, iou=0.7,
                                 nms=True,verbose=False)[0]
            h,w = pred.orig_shape
            gt = []
            for line in (root/"labels/test"/(img.stem+".txt")).read_text().splitlines():
                c,x,y,bw,bh = map(float,line.split())
                gt.append((int(c),[(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h]))
            errors = []
            for box in sorted(pred.boxes.cpu(), key=lambda b:-b.conf.item()):
                c, xy = int(box.cls.item()), box.xyxy[0].tolist()
                hits = [(overlap(xy,target),i) for i,(cls,target) in enumerate(gt) if cls==c]
                best, idx = max(hits, default=(0,-1))
                if best >= .5:
                    gt.pop(idx)
                else:
                    errors.append(("FP",c,xy,box.conf.item()))
            errors.extend(("FN",c,xy,"") for c,xy in gt)
            canvas = Image.fromarray(pred.orig_img[:,:,::-1])
            draw = ImageDraw.Draw(canvas)
            for kind,c,xy,score in errors:
                writer.writerow([img.name,kind,NAMES[c],*xy,score])
                draw.rectangle(xy,outline="red" if kind=="FN" else "orange",width=3)
                draw.text((xy[0],xy[1]),f"{kind} {NAMES[c]}",stroke_width=1,stroke_fill="black")
            for kind in set(row[0] for row in errors):
                if saved[kind] < 12:
                    dest = out/kind
                    dest.mkdir(exist_ok=True)
                    canvas.save(dest/(img.stem+".jpg"))
                    saved[kind] += 1


if __name__ == "__main__":
    main()
