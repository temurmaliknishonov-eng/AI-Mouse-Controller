import cv2
import numpy as np
import math
import pyautogui
from ultralytics import YOLO

ym = YOLO("runs/detect/training/handface-8/weights/best.pt")


cap = cv2.VideoCapture(0)
prex =  None
prey = None
alpha = 0.3
screenw, screenh = pyautogui.size()
pyautogui.PAUSE = 0.01
mouseenable = False



def ishand(cont):
    area = cv2.contourArea(cont)

    if area < 2000:
        return False

    hull = cv2.convexHull(cont)
    harea = cv2.contourArea(hull)

    if harea == 0:
        return False

    sol = area / harea
    return sol < 0.85

def isfingers(hand, cx, cy):
    fingers = []

    eps = 0.008 * cv2.arcLength(hand, True)
    p = cv2.approxPolyDP(hand, eps, True)
    hull = cv2.convexHull(p, returnPoints= False)

    if hull is None or len(p) < 3:
        return fingers

    cond = []

    _, _, w, h = cv2.boundingRect(hand)

    for index in hull.flatten():
        a = p[index - 1][0]
        b = p[index][0]
        c = p[(index + 1) % len(p)][0]

        ab = math.atan2(a[1] - b[1], a[0] - b[0])
        cb = math.atan2(c[1] - b[1], c[0] - b[0])

        angle = abs(math.degrees(ab-cb))
        angle = min(angle, 360 - angle)

        x, y = map(int, b)

        if angle < 100 and y < cy:
            cond.append((angle, x, y))

    cond.sort()

    for angle, x, y in cond:
        if all(math.dist((x, y),p) > w * 0.12 for p in fingers):
            fingers.append((x,y))

        if len(fingers) == 5:
            break

    return fingers

def detecthand(frame):
    res = ym(
        frame,
        conf = 0.4,
        classes = [1],
        imgsz = 416,
        verbose = False
    )[0]

    box = res.boxes

    if len(box) == 0:
        return None

    ind = box.conf.argmax().item()
    x1,x2,y1,y2 = box.xyxy[ind].int().tolist()

    return x1,x2,y1,y2



while cap.isOpened():
    yes,frame = cap.read()

    if not yes:
        break


    frame = cv2.flip(frame, 1)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    low = np.array([0, 30, 60])
    upp = np.array([25, 180, 255])

    m = cv2.inRange(hsv, low, upp)
    m = cv2.erode(m, None, iterations = 2)
    m = cv2.dilate(m, None, iterations=2)

    kernel = np.ones((5,5), np.uint8)

    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)
    box = detecthand(frame)
    handm = np.zeros_like(m)

    if box is not None:
        x1,x2,y1,y2 = box
        handm[y1:y2, x1:x2] = m[y1:y2, x1:x2]

        cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)

    m = handm  


    height, width = m.shape


    m[:, width // 2:] = 0

    conts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    hands = []

    for cont in conts:
        if ishand(cont):
            hands.append(cont)


    if hands:
        hand = max(hands, key= cv2.contourArea)
        cv2.drawContours(frame, [hand], -1,(0,255,0), 2)

        handm = np.zeros_like(m)
        cv2.drawContours(handm, [hand], -1, 255, -1)

        distance = cv2.distanceTransform(handm, cv2.DIST_L2, 5)

        _, radius, _, center = cv2.minMaxLoc(distance)

        cx, cy = center

        if prex is not None:
            cx = prex + alpha * (cx - prex)
            cy = prey + alpha * (cy - prey)

        prex = cx
        prey = cy

        cx, cy = int(cx), int(cy)
        height,width = frame.shape[:2]

        mousex = np.interp(cx, (0, width // 2), (1, screenw - 2))
        mousey = np.interp(cy, (0, height), (1, screenh - 2))

        if mouseenable:
            pyautogui.moveTo(int(mousex), int(mousey))



        fingers = isfingers(hand, cx, cy)

        for x, y, in fingers:
            cv2.circle(frame, (x, y), 6, (255, 0, 0), -1)
            cv2.line(frame, (cx, cy), (x, y), (255,0,0), 2)

        cv2.putText(frame, f"F: {len(fingers)}", (20,40), cv2.FONT_HERSHEY_SIMPLEX, 1,(0, 255, 0), 2)

        cv2.circle(frame, center, int(radius), (0, 255,0), 2)
        cv2.circle(frame, (cx, cy), 5, (0,0,255), -1)

    else:
        prex = None
        prey = None

    cv2.rectangle(frame, (0,0), (width // 2, height -1), (0, 255, 0), 2)

    cv2.imshow('Cam', frame)
    cv2.imshow('Mask', m)

    key = cv2.waitKey(1) & 0xff 

    if key == ord("m"):
        mouseenable = not mouseenable

    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()
