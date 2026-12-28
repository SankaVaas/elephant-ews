from pathlib import Path
import cv2, numpy as np
from ultralytics import YOLO

model = YOLO("runs/detect/train-10/weights/best.pt")
root = Path("data/elephant_data/test")

def blocked(im):
    out = im.copy()
    out[:, : im.shape[1] // 2] = 0
    return out

tests = {
    "clean": lambda im: im,
    "blur": lambda im: cv2.GaussianBlur(im, (11, 11), 0),
    "fog": lambda im: cv2.addWeighted(im, 0.4, np.full_like(im, 180), 0.6, 0),
    "noise": lambda im: np.clip(im + np.random.normal(0, 30, im.shape), 0, 255).astype(np.uint8),
    "half_blocked": blocked,
}

images = [p for p in (root / "images").iterdir()
          if (f := root / "labels" / f"{p.stem}.txt").exists()
          and any(l.split()[0] == "0" for l in f.read_text().splitlines())]

for name, corrupt in tests.items():
    hits = sum(len(model.predict(corrupt(cv2.imread(str(p))), conf=0.25, classes=[0], verbose=False)[0].boxes) > 0 for p in images) # type: ignore
    print(f"{name:13} {hits}/{len(images)} = {hits / len(images):.1%}")