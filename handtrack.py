import cv2
import numpy as np

cap = cv2.VideoCapture(0)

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


    cont, h = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if cont:
        hand = max(cont, key= cv2.contourArea)
        cv2.drawContours(frame, [hand], -1,(0,255,0), 2)

    cv2.imshow('Cam', frame)
    cv2.imshow('Mask', m)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
