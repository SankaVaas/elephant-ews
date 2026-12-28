from collections import Counter
from pathlib import Path
import cv2, numpy as np
from ultralytics import YOLO

model = YOLO("runs/detect/train-10/weights/best.pt")
data = Path("data/elephant_data")
rng = np.random.default_rng(0)

def metrics(im):
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    sharp = cv2.Laplacian(g, cv2.CV_64F).var()
    noise = cv2.absdiff(g, cv2.medianBlur(g, 3)).mean()
    tiles = [t for r in np.array_split(g, 4) for t in np.array_split(r, 4, axis=1)]
    blocked = np.mean([t.std() < 3 for t in tiles])
    return sharp, noise, blocked

# thresholds come from clean validation images
v = np.array([metrics(cv2.imread(str(p))) for p in (data / "valid/images").iterdir()])
min_sharp = np.percentile(v[:, 0], 1)
max_noise, max_blocked = np.percentile(v[:, 1:], 99, axis=0)

def state(im):
    if len(model.predict(im, conf=0.25, classes=[0], verbose=False)[0].boxes): # type: ignore
        return "ELEPHANT"
    s, n, b = metrics(im)
    bad = s < min_sharp or n > max_noise or b > max_blocked
    return "CANT_SEE" if bad else "CLEAR"

def blocked_half(im):
    out = im.copy()
    out[:, : im.shape[1] // 2] = 0
    return out

tests = {
    "clean": lambda im: im,
    "blur": lambda im: cv2.GaussianBlur(im, (11, 11), 0),
    "noise": lambda im: np.clip(im + rng.normal(0, 30, im.shape), 0, 255).astype(np.uint8),
    "half_blocked": blocked_half,
}

images = [p for p in (data / "test/images").iterdir()
          if (f := data / "test/labels" / f"{p.stem}.txt").exists()
          and any(l.split()[0] == "0" for l in f.read_text().splitlines())]

for name, corrupt in tests.items():
    print(name, dict(Counter(state(corrupt(cv2.imread(str(p)))) for p in images)))

flags = 0
files = list((data / "test/images").iterdir())
for p in files:
    s, n, b = metrics(cv2.imread(str(p)))
    flags += bool(s < min_sharp or n > max_noise or b > max_blocked)
print(f"clean images flagged unhealthy: {flags}/{len(files)}")

for split in ["valid", "test"]:
    m = np.array([metrics(cv2.imread(str(p))) for p in (data / split / "images").iterdir()])
    print(split, "n =", len(m),
          "| blur", int((m[:, 0] < min_sharp).sum()),
          "| noise", int((m[:, 1] > max_noise).sum()),
          "| blocked", int((m[:, 2] > max_blocked).sum()))


import shutil
out = Path("flagged"); out.mkdir(exist_ok=True)
for p in (data / "test/images").iterdir():
    if metrics(cv2.imread(str(p)))[1] > max_noise:
        shutil.copy(p, out / p.name)