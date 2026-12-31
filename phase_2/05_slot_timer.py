import sys
sys.path.append(".")  # so Python can find the utils folder in the project root

import json

import cv2
import numpy as np
from ultralytics import YOLO
from utils.cars import detect_cars, prefer_model_path
from utils.duplicates import remove_duplicates
from utils.slots import cars_in_slot, draw_slot_tops

VIDEO_PATH = "videos/SampleVid1.mp4"
OUTPUT_PATH = "videos/car_parking_output.mp4"  # annotated result video written while we play
SLOTS_PATH = "slots.json"            # area of each stall, made with tools/build_slot_grid.py or utils/select_slot_points.py
SLOT_TOPS_PATH = "slot_tops.json"    # outline used for the red/green tint
DISPLAY_SIZE = (960, 540)  # window size (width, height), so the video fits on the screen
CONFIDENCE = 0.25          # custom overhead model; use ~0.05 only for COCO fallback
IMGSZ = 1280               # larger than default 640 — overhead cars are small on screen
RED = (0, 0, 255)          # occupied. OpenCV writes colours as (blue, green, red)
GREEN = (0, 255, 0)        # free
OCCUPY_SECONDS = 0.7       # a car must sit in the slot this long before it counts as occupied
FREE_SECONDS = 1.0         # the slot must be empty this long before it counts as free again
DRAW_CAR_BOXES = False     # True = also draw a blue box on every detected car (busy on a full lot)
SHOW_WINDOW = True         # False = write the video only (no OpenCV window)

# Prefer a custom overhead car model when training has finished; otherwise use COCO YOLO
# with the overhead remapping in utils/cars.py (COCO calls these cars "cell phone").
MODEL_PATH = prefer_model_path(
    "models/overhead_car_yolo11n.pt",
    "models/yolo11s.pt",
    "models/yolo11n.pt",
)
model = YOLO(MODEL_PATH)

with open(SLOTS_PATH) as f:
    slots = json.load(f)
with open(SLOT_TOPS_PATH) as f:
    slot_tops = json.load(f)

cap = cv2.VideoCapture(VIDEO_PATH)
fps = cap.get(cv2.CAP_PROP_FPS) or 30
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
occupy_frames = OCCUPY_SECONDS * fps
free_frames = FREE_SECONDS * fps

writer = cv2.VideoWriter(
    OUTPUT_PATH,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height),
)

# Two counters for every slot.
present_frames = {name: 0 for name in slots}  # frames with a car centre inside the slot
empty_frames = {name: 0 for name in slots}    # frames in a row with nobody in the slot
occupied_since = {name: None for name in slots}  # frame number when the visit started
frame_number = 0

print(f"Model: {MODEL_PATH}")
print(f"Slots: {len(slots)}  |  Writing {OUTPUT_PATH}")

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame_number += 1

    cars = remove_duplicates(detect_cars(model, frame, conf=CONFIDENCE, imgsz=IMGSZ))

    centers = []
    for box in cars:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        centers.append(((x1 + x2) // 2, (y1 + y2) // 2))
        if DRAW_CAR_BOXES:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 160, 0), 1)

    colors = {}
    occupied_count = 0

    for name, points in slots.items():
        # Aisle cars never sit inside a slot polygon, so they do not flip a stall red.
        car_here = cars_in_slot(points, centers) > 0

        if car_here:
            present_frames[name] += 1
            empty_frames[name] = 0
        else:
            empty_frames[name] += 1
            # A short gap is ignored (YOLO may miss a car for a few frames).
            if empty_frames[name] > free_frames:
                present_frames[name] = 0

        if present_frames[name] >= occupy_frames:
            occupied_count += 1
            colors[name] = RED
            if occupied_since[name] is None:
                occupied_since[name] = frame_number
        else:
            colors[name] = GREEN
            occupied_since[name] = None

    frame = draw_slot_tops(frame, slot_tops, colors)

    # Timer in the middle of each occupied stall (minutes:seconds).
    for name, points in slot_tops.items():
        if occupied_since[name] is None:
            continue
        x, y = np.array(points).mean(axis=0).astype(int)
        seconds = int((frame_number - occupied_since[name]) / fps)
        time_text = f"{seconds // 60}:{seconds % 60:02d}"
        (text_width, text_height), _ = cv2.getTextSize(time_text, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)
        cv2.putText(frame, time_text, (x - text_width // 2, y + text_height // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)

    free_count = len(slots) - occupied_count
    pct = int(100 * occupied_count / len(slots)) if slots else 0

    cv2.rectangle(frame, (10, 10), (420, 100), (0, 0, 0), -1)
    cv2.putText(frame, f"Occupied: {occupied_count} / {len(slots)}  ({pct}%)", (20, 44),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(frame, f"Free: {free_count}   Cars seen: {len(centers)}", (20, 84),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    writer.write(frame)
    if SHOW_WINDOW:
        cv2.imshow("Phase 2 - Slot timer (press Q to quit)", cv2.resize(frame, DISPLAY_SIZE))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
writer.release()
if SHOW_WINDOW:
    cv2.destroyAllWindows()
print(f"Saved {OUTPUT_PATH}")
