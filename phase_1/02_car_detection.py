import sys
sys.path.append(".")

import cv2
from ultralytics import YOLO
from utils.cars import detect_cars, prefer_model_path

VIDEO_PATH = "videos/vid1.mp4"
DISPLAY_SIZE = (960, 540)  # window size (width, height), so the video fits on the screen
CONFIDENCE = 0.3  # custom overhead model; raise if you see too many false boxes
IMGSZ = 1280       # overhead cars are small — larger input helps

MODEL_PATH = prefer_model_path(
    "models/overhead_car_yolo11n.pt",
    "models/yolo11s.pt",
    "models/yolo11n.pt",
)
model = YOLO(MODEL_PATH)
print(f"Model: {MODEL_PATH}")

cap = cv2.VideoCapture(VIDEO_PATH)

while True:
    ok, frame = cap.read()
    if not ok:
        break  # end of the video

    cars = detect_cars(model, frame, conf=CONFIDENCE, imgsz=IMGSZ)

    # Draw our own boxes — only cars, no COCO junk labels.
    for box in cars:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        confidence = float(box.conf[0])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"car {confidence:.2f}", (x1, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1)

    cv2.imshow("Part 2 - Car detection (press Q to quit)", cv2.resize(frame, DISPLAY_SIZE))
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
