import cv2
import numpy as np
from ultralytics import YOLO
from collections import deque, Counter, defaultdict

history = defaultdict(lambda: deque(maxlen=5))
m = YOLO("runs/detect/training/handface-8/weights/best.pt")


def ges(roi):
    if roi.size == 0:
        return "Unknown"


    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    low = np.array([0, 30, 60])
    upp = np.array([25, 180, 255])

    mask = cv2.inRange(hsv, low, upp)
    karnel = np.ones((5,5), np.uint8)

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, karnel
    )
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, karnel
    )

    conts, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not conts:
        return "Unknown"

    hand = max(conts, key = cv2.contourArea)

    if cv2.contourArea(hand) < 200:
        return "Unknown"

    hull = cv2.convexHull(hand)
    area = cv2.contourArea(hand)
    harea = cv2.contourArea(hull)

    if harea == 0:
        return "Unkw"

    solid = area / harea

    if solid > 0.92:
        return "Fist"

    if solid < 0.75:
        return "Open palm"

    return"uknown"

def stable(roi, box):
    name = ges(roi)

    if box.id is None:
        return name

    handid = int(box.id.item())
    history[handid].append(name)
    result, count = Counter(
        history[handid]
    ).most_common(1)[0]

    if count >= 3:
        return result

    return "Unknown"

def head(frame, x1, y1, x2, y2):
    h,w = frame.shape[:2]

    fw = x2 - x1
    fh = y2 - y1

    x1 = max(0, x1 - int(fw * 0.25))
    x2 = min(w, x2 + int(fw * 0.25))

    y1 = max(0, y1 - int(fh * 0.5))
    y2 = min(h, y2 + int(fh * 0.15))

    roi = frame[y1:y2, x1:x2]

    if roi.size > 0:
        frame[y1:y2, x1:x2] = cv2.GaussianBlur(
            roi, (0,0), 35
        )

cap = cv2.VideoCapture(0)

try: 
    while cap.isOpened():
        y, frame = cap.read()

        if not y:
            break

        frame = cv2.flip(frame, 1)
        outp = frame.copy()

        res = m.track(
            frame,
            persist=True,
            tracker = "bytetrack.yaml",
            conf = 0.25,
            imgsz = 640,
            iou = 0.7,
            max_det = 20,
            device = "cpu",
            verbose = False
        )[0]

        h,w =frame.shape[:2]

        for box in res.boxes:
            cls = int(box.cls.item())

            x1,y1,x2,y2 = (
                box.xyxy[0].int().tolist()
            )

            x1 = max(0, min(x1, w))
            x2 = max(0, min(x2, w))
            y1 = max(0, min(y1, h))
            y2 = max(0, min(y2, h))

            if x2 <= x1 or y2 <= y1:
                continue

            if cls == 0:
                head(outp, x1, y1, x2, y2)

            elif cls == 1:
                roi = frame[y1:y2, x1:x2]

                name = stable(roi, box)

                cv2.rectangle(
                    outp,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    outp,
                    name,
                    (x1, max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0,255,0),
                    2
                )

        cv2.imshow("Web ai", outp)

        key = cv2.waitKey(1) & 0xff

        if key == 27 or key == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()