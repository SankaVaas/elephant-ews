from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("runs/detect/train-10/weights/best.pt")
    model.val(data="data/data.yaml", split="test", workers=0)