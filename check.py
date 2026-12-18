import cv2
import random
from pathlib import Path

images = Path("yolo_dataset_v2/images/train")
labels = Path("yolo_dataset_v2/labels/train")

clases = ["Face", "Hand"]
colors = [(0,0,225), (0,255,0)]

photo1 = list(images.glob("*.jpg"))
random.shuffle(photo1)

for photo in photo1:
    frame = cv2.imread(str(photo))

    if frame is None:
        continue

    h,w = frame.shape[:2]

    label = labels/ (photo.stem + ".text")

    if not label.exists():
        print("Need also:", photo.name)
        continue

    with open(label) as file:
        for line in file:
            c1s, x, y, bw, bh = map(float, line.split())

            c1s = int(c1s)

            x1 = int((x - bw / 2) * w)
            y1 = int((y - bh / 2) * h)
            x2 = int((x + bw / 2) * w)
            y2 = int((y + bh / 2) * h)

            cv2.rectangle(frame, (x1, y1), (x2, y2), colors[c1s], 2)
            cv2.putText(frame, clases[c1s], (x1, max(20, y1 -5)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colors[c1s], 2)

    cv2.imshow(frame)

    if cv2.waitKey(0) == 27:
        break

cv2.destroyAllWindows()
