from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("yolo11n.yaml")

    model.train(
        data = "data.yaml",
        epochs = 100,
        imgsz = 320,
        batch = 4,
        pretrained = False,
        device = "cpu",
        workers = 0,
        cache = False,
        project = "training",
        name = "hand_fice"
    )

