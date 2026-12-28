from pathlib import Path
import cv2, numpy as np

data = Path("data/elephant_data")

def dhash(p):
    g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise FileNotFoundError(f"Could not read image: {p}")
    g = cv2.resize(cv2.medianBlur(g, 5), (17, 16), interpolation=cv2.INTER_AREA)
    return (g[:, 1:] > g[:, :-1]).ravel()

train = np.array([dhash(p) for p in (data / "train/images").iterdir()])
test = list((data / "test/images").iterdir())
near = sum((train != dhash(p)).sum(axis=1).min() <= 20 for p in test)
print(f"test images with a near-duplicate in train: {near}/{len(test)}")


from ultralytics import YOLO

model = YOLO("runs/detect/train-10/weights/best.pt")
groups = {"near-dup": [], "unique": []}
for p in test:
    d = (train != dhash(p)).sum(axis=1)
    key = "near-dup" if d.min() <= 20 else "unique"
    f = data / "test/labels" / f"{p.stem}.txt"
    if f.exists() and any(l.split()[0] == "0" for l in f.read_text().splitlines()):
        groups[key].append(p)
    if key == "near-dup":
        match = list((data / "train/images").iterdir())[d.argmin()]
        pair = []
        for x in (p, match):
            image = cv2.imread(str(x))
            if image is None:
                raise FileNotFoundError(f"Could not read image: {x}")
            pair.append(cv2.resize(image, (320, 320)))
        Path("pairs").mkdir(exist_ok=True)
        cv2.imwrite(f"pairs/{p.stem}.jpg", np.hstack(pair))

for name, imgs in groups.items():
    hits = 0
    for p in imgs:
        predictions = model.predict(str(p), conf=0.25, classes=[0], verbose=False)
        result = next(iter(predictions), None)
        boxes = getattr(result, "boxes", None) if result is not None else None
        hits += boxes is not None and len(boxes) > 0
    print(f"{name}: {hits}/{len(imgs)}")