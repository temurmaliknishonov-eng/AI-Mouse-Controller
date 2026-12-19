from ultralytics import YOLO

m = YOLO("runs/detect/training/handface-8/weights/best.pt")

m.predict(
    source= 0,
    show = True,
    conf = 0.4,
    imgsz = 416,
    device = "cpu"
)


