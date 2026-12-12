import cv2

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 2592)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1944)
cap.set(cv2.CAP_PROP_EXPOSURE, -8)
cap.set(cv2.CAP_PROP_BACKLIGHT, 0) # does not work!

result, image = cap.read()
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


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

