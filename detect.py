from ultralytics import YOLO
import cv2


m = YOLO("runs/detect/training/handface-8/weights/best.pt")
c = cv2.VideoCapture(0)

try:
    while c.isOpened():
        y, frame = c.read()

        if not y:
            break

        frame = cv2.flip(frame, 1)
        re = m.track(
                frame,
                persist= True,
                tracker = "bytetrack.yaml",
                conf = 0.25,
                imgsz = 640,
                iou = 0.7,
                max_det = 20,
                device = "cpu",
                verbose = False
            )

        frame = re[0].plot()
        cv2.imshow("AI Mouse Controller", frame)

        key = cv2.waitKey(1) & 0xff

        if key == 27 or key == ord("q"):
            break
finally:
    c.release()
    cv2.destroyAllWindows


