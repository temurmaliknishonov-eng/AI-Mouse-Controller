import cv2 

cap = cv2.VideoCapture(0)

while cap.isOpened():
    yes,frame = cap.read()

    if not yes:
        break

    frame = cv2.flip(frame, 1)
    cv2.imshow("Hand Tracker", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
