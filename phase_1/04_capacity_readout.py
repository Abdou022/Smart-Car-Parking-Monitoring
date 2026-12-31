import sys
sys.path.append(".")

import json

import cv2
from ultralytics import YOLO
from utils.cars import detect_cars, prefer_model_path

VIDEO_PATH = "videos/SampleVid1.mp4"
SLOTS_PATH = "slots.json"
DISPLAY_SIZE = (960, 540)
CONFIDENCE = 0.25
IMGSZ = 1280

with open(SLOTS_PATH) as f:
    TOTAL_SLOTS = len(json.load(f))

MODEL_PATH = prefer_model_path(
    "models/overhead_car_yolo11n.pt",
    "models/yolo11s.pt",
    "models/yolo11n.pt",
)
model = YOLO(MODEL_PATH)
print(f"Model: {MODEL_PATH}  |  Slots: {TOTAL_SLOTS}")

cap = cv2.VideoCapture(VIDEO_PATH)

while True:
    ok, frame = cap.read()
    if not ok:
        break

    cars = detect_cars(model, frame, conf=CONFIDENCE, imgsz=IMGSZ)

    for box in cars:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    car_count = len(cars)

    # Rough fullness from car count vs marked stalls (aisle cars still inflate this).
    percent_full = min(car_count / TOTAL_SLOTS, 1.0) * 100 if TOTAL_SLOTS else 0

    cv2.rectangle(frame, (10, 10), (460, 95), (0, 0, 0), -1)
    cv2.putText(
        frame,
        f"{car_count} cars / {TOTAL_SLOTS} slots, {percent_full:.0f}%",
        (20, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
    )

    bar_x1, bar_y1, bar_x2, bar_y2 = 20, 62, 440, 82
    fill_x2 = bar_x1 + int((bar_x2 - bar_x1) * percent_full / 100)
    cv2.rectangle(frame, (bar_x1, bar_y1), (fill_x2, bar_y2), (0, 200, 0), -1)
    cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x2, bar_y2), (255, 255, 255), 1)

    cv2.imshow("Part 4 - Capacity readout (press Q to quit)", cv2.resize(frame, DISPLAY_SIZE))
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
