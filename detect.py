from ultralytics import YOLO

m = YOLO("runs/detect/training/hand_fice-2/weights/best.pt")

m.predict(
    source= 0,
    show = True,
    conf = 0.15,
    imgsz = 320,
    device = "cpu"
)


