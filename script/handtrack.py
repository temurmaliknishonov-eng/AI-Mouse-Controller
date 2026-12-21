
from pathlib import Path

import cv2
import numpy as np
import math
import pyautogui
from ultralytics import YOLO

mdpath = Path(__file__).resolve().parent / "runs/detect/training/handface-8/weights/best.pt"
handclss = 1
confd = 0.25
alpha = 0.3

def detecthand(frame, model):
    res = model.predict(
        source = frame,
        conf = confd,
        classes = [handclss],
        imgsz = 640,
        device = "cpu",
        verbose = False
    )[0]

    box = res.boxes

    if box is None or len(box) == 0:
        return None


    ind = int(box.conf.argmax().item())
    x1,y1,x2,y2 = box.xyxy[ind].int().tolist()

    h, w = frame.shape[:2]
    x1 = max(0, min(x1, w))
    x2 = max(0, min(x2, w))
    y1 = max(0, min(y1, h))
    y2 = max(0, min(y2, h))

    padx = int((x2 - x1) * 0.1)
    pady = int((y2 - y1) * 0.1)

    x1 -= padx
    x2 += padx
    y1 -= pady
    y2 += pady

    if x2 <= x1 or y2 <= y1:
        return None
    
    return x1,y1,x2,y2

def maskcreate(frame, box):
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    if box is None:
        return mask

    x1, y1, x2, y2 = box

    h, w= frame.shape[:2]

    x1 = max(0, min(x1, w))
    x2 = max(0, min(x2, w))
    y1 = max(0, min(y1, h))
    y2 = max(0, min(y2, h))

    if x2 <= x1 or y2 <= y1:
        return mask


    roi = frame[y1:y2, x1:x2]

    if roi.size == 0:
        return mask

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    low = np.array([0, 20, 40], dtype= np.uint8)
    upp = np.array([25, 225, 255], dtype=np.uint8)
    roim = cv2.inRange(hsv, low, upp)

    kernelopen = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
    kernelclose = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
    roim = cv2.morphologyEx(roim, cv2.MORPH_OPEN, kernelopen)
    roim = cv2.morphologyEx(roim, cv2.MORPH_CLOSE, kernelclose)

    mask[y1:y2, x1:x2] = roim
    return mask

def handcontour(mask, box):
    if box is None:
        return None

    x1, y1, x2, y2 = box
    minarea = max(150, 0.025 * (x2 - x1) * (y2 -y1))
    conts,_ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hand = [cont for cont in conts if cv2.contourArea(cont) >= minarea]

    if not hand:
        return None

    return max(hand, key= cv2.contourArea)


def center(mask, hand):
    handmask = np.zeros_like(mask)
    cv2.drawContours(handmask, [hand], -1,255,-1)
    
    pad = np.pad(handmask, 1, mode="constant")
    distance = cv2.distanceTransform(pad, cv2.DIST_L2, 5)[1:-1, 1:-1]
    _,radius, _, center = cv2.minMaxLoc(distance)

    return center, radius

def isfingers(hand, cx, cy):
    fingers = []
    eps = 0.008 * cv2.arcLength(hand, True)
    point = cv2.approxPolyDP(hand, eps, True)

    if len(point) < 3:
        return fingers

    hull = cv2.convexHull(point, returnPoints= False)
    if hull is None:
        return fingers

    condidates = []
    _,_,width,_= cv2.boundingRect(hand)

    for ind in hull.flatten():
        a = point[ind -1][0]
        b = point[ind][0]
        c = point[(ind +1) % len(point)][0]

        ab = math.atan2(int(a[1])-int(b[1]), int(a[0]) - int(b[0]))
        cb = math.atan2(int(c[1])-int(b[1]), int(c[0]) - int(b[0]))
        angle = abs(math.degrees(ab - cb))
        angle = min(angle, 360 - angle)

        x,y = map(int, b)

        if angle < 100 and y < cy:
            condidates.append((angle, x,y))

    condidates.sort()

    for angle, x,y in condidates:
        if all(math.dist((x,y), point) > max(8, width * 0.12) for point in fingers):
            fingers.append((x,y))

        if len(fingers) == 5:
            break

    return fingers

def main():
    if not mdpath.is_file():
        raise FileNotFoundError(f"Not found:{mdpath}")

    ym = YOLO(str(mdpath))
    if ym.names.get(handclss) != "hand":
        raise RuntimeError(f"Class {handclss}, there is {ym.names}")

    cap = cv2.VideoCapture(0)
    prex = None
    prey = None
    mouseen = False
    screenw, screenh = pyautogui.size()
    
    pyautogui.PAUSE = 0.01
    pyautogui.FAILSAFE = True  

    try:
        if not cap.isOpened():
            raise RuntimeError("Camera not f")

        while True: 
            y, frame = cap.read()
            if not y:
                break

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            box = detecthand(frame, ym)
            mask = maskcreate(frame, box)
            hand = handcontour(mask, box)

            if box is not None:
                x1, y1, x2, y2 = box
                cv2.rectangle(frame, (x1,y1), (x2 - 1, y2 - 1), (0, 255, 0), 2)
                cv2.putText(frame, "Hand", (x1, max(20, y1 - 7)), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

            if hand is not None:
                cv2.drawContours(frame,[hand], -1, (0, 255, 0), 2)
                cent, r = center(mask, hand)
                rx, ry = cent

                fingers = isfingers(hand, rx, ry)

                if prex is None:
                    prex, prey = float(rx), float(ry)
                else:
                    prex += alpha * (rx - prex)
                    prey += alpha * (ry - prey)

                cx, cy = int(prex), int(prey)

                mx = np.interp(cx, (0, max(1, w -1)), (1, screenw -2))
                my = np.interp(cy, (0, max(1, h - 1)), (1, screenh - 2))

                if mouseen:
                    try:
                        pyautogui.moveTo(int(mx), int(my))
                    except pyautogui.FailSafeException:
                        mouseen = False

                for x,y in fingers:
                    cv2.circle(frame, (x,y), 6, (255,0,0), -1)
                    cv2.line(frame, (rx, ry), (x,y), (255, 0, 0), 2)

                cv2.circle(frame, cent, int(r), (0,255,0), 2)
                cv2.circle(frame, (cx, cy), 5, (0,0,255), -1)
                cv2.putText(frame, f"F:{len(fingers)}", (20,40),cv2.FONT_HERSHEY_SIMPLEX,0.9,(0,255,0),2)

            else:
                prex = None
                prey = None
                cv2.putText(frame, "No hand", (20,40), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,180,255), 2)

            status = "ON" if mouseen else "OFF"
            cv2.putText(frame, f"Mouse: {status}", (20, h-15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

            cv2.imshow("Cam", frame)
            cv2.imshow("Mask", mask)

            key = cv2.waitKey(1) & 0xff
            if key == ord("m"):
                mouseen = not mouseen
            elif key == 27:
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()