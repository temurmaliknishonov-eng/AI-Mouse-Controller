import cv2
import numpy as np

cap = cv2.VideoCapture(0)

while cap.isOpened():
    yes,frame = cap.read()

    if not yes:
        break
