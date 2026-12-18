import cv2

cap = cv2.VideoCapture(
    r"data/76_RC_PTZ 1_20260427_210000_20260427_211500_4.mp4"
)

count = 0

while True:
    ret, frame = cap.read()

    if not ret:
        break

    count += 1

print("Decoded frames:", count)

cap.release()