import cv2
import numpy as np

cap = cv2.VideoCapture(0)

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

        x, y, w, h = cv2.boundingRect(hand)

        cx = x + w // 2
        cy = y + h // 2 

        cv2.circle(frame, (cx, cy), 5, (0,0,255), -1)


    cv2.rectangle(frame, (0,0), (width // 2, height -1), (0, 255, 0), 2)

    cv2.imshow('Cam', frame)
    cv2.imshow('Mask', m)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
