from pathlib import Path
from ultralytics import YOLO

model = YOLO("runs/detect/train-10/weights/best.pt")
files = [p for p in Path("negatives").iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]

for conf in [0.25, 0.4, 0.5, 0.6, 0.7]:
    fp = sum(len(model.predict(str(p), conf=conf, classes=[0], verbose=False)[0].boxes) > 0 for p in files)  # type: ignore
    print(f"conf {conf}: {fp}/{len(files)} false alarms")