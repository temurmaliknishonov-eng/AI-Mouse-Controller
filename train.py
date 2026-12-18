from ultralytics import YOLO
from pathlib import Path

if __name__ == "__main__":
    model = YOLO("yolo11n.yaml")

    model.train(
        data =str(Path(__file__).resolve().with_name("data.yaml")),
        epochs = 100,
        imgsz = 400,
        batch = 4,
        pretrained = False,
        device = "cpu",
        workers = 0,
        cache = False,
        patience = 20,
        project = "training",
        name = "handface"
    )
