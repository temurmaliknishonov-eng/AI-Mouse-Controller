import cv2

cap = cv2.VideoCapture(0, cv2.CAP_MSMF)

if not cap.isOpened():
    raise RuntimeError("Camera not found")


try:
    while True:
        success, frame = cap.read()

        if not success or frame is None:
            break

        frame = cv2.flip(frame, 1)


        cv2.imshow("Hand Tracker", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break
finally:
    cap.release()
    cv2.destroyAllWindows()