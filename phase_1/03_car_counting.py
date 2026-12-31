import sys
sys.path.append(".")

import cv2
from ultralytics import YOLO
from utils.cars import detect_cars, prefer_model_path

VIDEO_PATH = "videos/SampleVid1.mp4"
DISPLAY_SIZE = (960, 540)
CONFIDENCE = 0.25
IMGSZ = 1280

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
        break

    cars = detect_cars(model, frame, conf=CONFIDENCE, imgsz=IMGSZ)

    for box in cars:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # The count is simply how many car boxes we kept for this frame.
    car_count = len(cars)

    cv2.rectangle(frame, (10, 10), (220, 60), (0, 0, 0), -1)
    cv2.putText(frame, f"Cars: {car_count}", (20, 46),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

    cv2.imshow("Part 3 - Car counting (press Q to quit)", cv2.resize(frame, DISPLAY_SIZE))
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
