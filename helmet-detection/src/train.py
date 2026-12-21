import argparse
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from ultralytics import YOLO
import albumentations as A
import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="yolo26s.pt")
    p.add_argument("--resume", type=Path)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=-1)
    p.add_argument("--cache", action="store_true")
    p.add_argument("--name", default="helmet")
    a = p.parse_args()
    if a.resume:
        YOLO(a.resume).train(resume=True)
        return
    gpu = torch.cuda.is_available()
    print(torch.__version__, "CUDA", gpu)
    # Blur dan noise ringan untuk tekstur CCTV jarak jauh.
    YOLO(a.model).train(data="configs/data.yaml", project=str(Path("runs").resolve()),
        name=a.name, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch if gpu else 2,
        device=0 if gpu else "cpu", workers=2, seed=42, deterministic=True,
        patience=30, optimizer="auto", cos_lr=True, amp=gpu, cache=a.cache,
        mosaic=0.8, mixup=0.05, hsv_h=0.015, hsv_s=0.5, hsv_v=0.4,
        fliplr=0.5, scale=0.4, perspective=0.0002, close_mosaic=10,
        augmentations=[A.Blur(blur_limit=3, p=0.04),
                       A.GaussNoise(std_range=(0.01, 0.04), p=0.04)],
        plots=True, save=True)


if __name__ == "__main__":
    main()
