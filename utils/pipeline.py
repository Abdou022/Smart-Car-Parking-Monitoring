# This file is the last Phase 2 script (05_slot_timer.py) turned into a function.
# Instead of showing each frame in a window, it hands the frame back to whoever asked for it,
# so a web server (or anything else) can decide what to do with it.

import cv2
import numpy as np
from ultralytics import YOLO
from utils.cars import detect_cars, prefer_model_path
from utils.duplicates import remove_duplicates
from utils.slots import cars_in_slot, load_slots
from utils.tracking import new_tracker, track_cars

TINT = 0.4

DEFAULT_SETTINGS = {
    "confidence": 0.25,      # custom overhead model; use ~0.05 only for COCO fallback
    "imgsz": 1280,           # larger than default 640 — overhead cars are small on screen
    "occupy_seconds": 0.7,   # a car must sit in the slot this long before it counts as occupied
    "free_seconds": 1.0,     # the slot must be empty this long before it counts as free again
    "draw_slots": True,
    "draw_labels": True,
}

MODEL_PATH = prefer_model_path(
    "models/overhead_car_yolo11n.pt",
    "models/yolo11s.pt",
    "models/yolo11n.pt",
)
model = YOLO(MODEL_PATH)


def run_pipeline(video_path, settings=DEFAULT_SETTINGS):
    # Goes through the video frame by frame. For every frame it gives back:
    #   frame = the picture with slots tinted red/green and timers drawn on
    #   info  = the same facts as plain numbers (for the page and the database)
    slots, slot_tops = load_slots(video_path)

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)

    # Where the middle of each slot is, as a fraction of the picture (0 to 1).
    # A web page can use this to place its own label on top of the video.
    positions = {}
    for name, points in slot_tops.items():
        x, y = np.array(points).mean(axis=0)
        positions[name] = [round(x / width, 4), round(y / height, 4)]

    # A map of the picture: 0 = no slot here, 1 = first slot, 2 = second slot...
    # Tells us which slot a car is in without testing every slot.
    slot_mask = np.zeros((int(height), int(width)), np.int32)
    for number, points in enumerate(slots.values(), start=1):
        cv2.fillPoly(slot_mask, [np.array(points, np.int32)], number)

    slot_names = list(slots)
    tracker = new_tracker(fps)
    car_in_slot = {}  # slot name -> ID of the car that was last seen in it
    text_size = max(1, width / 1280)  # larger letters on a larger video

    present_frames = {name: 0 for name in slots}
    empty_frames = {name: 0 for name in slots}
    occupied_since = {name: None for name in slots}
    free_since = {name: 0 for name in slots}
    frame_number = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_number += 1

        occupy_frames = settings["occupy_seconds"] * fps
        free_frames = settings["free_seconds"] * fps

        cars = remove_duplicates(
            detect_cars(model, frame, conf=settings["confidence"], imgsz=settings["imgsz"])
        )
        car_ids = track_cars(tracker, cars, frame)
        centers = []
        outside = []  # cars in no slot: (text, position), written on the picture at the end
        for box, car_id in zip(cars, car_ids):
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            x, y = (x1 + x2) // 2, (y1 + y2) // 2
            centers.append((x, y))
            slot_number = slot_mask[y, x]
            if slot_number == 0:  # a car in no slot gets a blue box, so we can see it was detected
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 160, 0), 2)
                if car_id is not None:
                    outside.append((f"#{car_id}", (x1 + 3, y1 + int(16 * text_size))))
            elif car_id is not None:
                car_in_slot[slot_names[slot_number - 1]] = car_id

        overlay = frame.copy()
        info = {"slots": {}}

        for name, points in slots.items():
            car_here = cars_in_slot(points, centers) > 0

            if car_here:
                present_frames[name] += 1
                empty_frames[name] = 0
            else:
                empty_frames[name] += 1
                if empty_frames[name] > free_frames:
                    present_frames[name] = 0

            if present_frames[name] >= occupy_frames:
                if occupied_since[name] is None:
                    occupied_since[name] = frame_number
                seconds = int((frame_number - occupied_since[name]) / fps)
                info["slots"][name] = {"occupied": True, "cars": 1, "seconds": seconds,
                                       "car_id": car_in_slot.get(name)}
                color = (0, 0, 255)
            else:
                if occupied_since[name] is not None:
                    free_since[name] = frame_number
                occupied_since[name] = None
                seconds = int((frame_number - free_since[name]) / fps)
                info["slots"][name] = {"occupied": False, "cars": 0, "seconds": seconds}
                color = (0, 255, 0)

            info["slots"][name]["position"] = positions[name]

            if settings.get("draw_slots", True):
                slot_top = np.array(slot_tops[name], np.int32)
                cv2.fillPoly(overlay, [slot_top], color)
                cv2.polylines(frame, [slot_top], True, color, 2)

        frame = cv2.addWeighted(overlay, TINT, frame, 1 - TINT, 0)

        if settings.get("draw_labels", True):
            for text, position in outside:
                # Black underneath, white on top, so it can be read on any car.
                cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * text_size, (0, 0, 0), 4)
                cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * text_size, (255, 255, 255), 1)
            for name, points in slot_tops.items():
                slot = info["slots"][name]
                if not slot["occupied"]:
                    continue
                x, y = np.array(points).mean(axis=0).astype(int)
                time_text = f"{slot['seconds'] // 60}:{slot['seconds'] % 60:02d}"
                # The ID of the parked car, and below it how long the slot has been taken.
                lines = [time_text] if slot["car_id"] is None else [f"#{slot['car_id']}", time_text]
                for i, text in enumerate(lines):
                    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.35 * text_size, 1)
                    line_y = y + th // 2 + int((i - (len(lines) - 1) / 2) * th * 1.8)
                    cv2.putText(frame, text, (x - tw // 2, line_y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.35 * text_size, (255, 255, 255), 1)

        info["occupied_slots"] = sum(s["occupied"] for s in info["slots"].values())
        info["total_slots"] = len(slots)
        info["free_slots"] = info["total_slots"] - info["occupied_slots"]
        info["cars"] = len(centers)
        info["fps"] = fps
        info["model"] = MODEL_PATH

        yield frame, info

    cap.release()
