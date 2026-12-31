# How we find cars in a frame.
# SampleVid1 is true bird's-eye. A plain COCO YOLO model almost never says "car"
# from that angle — it labels the same boxes as "cell phone". Until a custom
# overhead model is ready we keep those car-sized boxes and treat them as cars.
# When MODEL_PATH points at a custom .pt trained on this lot, we use that instead.

import os

import cv2
import torch
from ultralytics.engine.results import Boxes
from utils.duplicates import remove_duplicates

# Size range (pixels) for overhead "cell phone" boxes that are really cars on SampleVid1.
MIN_W, MAX_W = 15, 100
MIN_H, MAX_H = 20, 140
OVERHEAD_PROXY_NAMES = ("cell phone", "remote", "keyboard", "car", "truck", "bus", "motorcycle")


def is_custom_car_model(model):
    # A custom one-class car model has a single name. COCO has 80.
    return len(model.names) == 1


def turn_back(boxes, frame_size):
    # Moves boxes found on the frame turned 90 degrees clockwise back to the normal frame.
    height, width = frame_size
    x1, y1, x2, y2 = boxes.xyxy.unbind(1)
    corners = torch.stack([y1, height - x2, y2, height - x1], dim=1)
    return list(Boxes(torch.cat([corners, boxes.data[:, 4:]], dim=1), frame_size))


def detect_cars(model, frame, conf=0.05, imgsz=1280):
    # Returns a list of YOLO boxes for cars in this frame.
    #   model  = a loaded Ultralytics YOLO model
    #   frame  = the BGR picture from OpenCV
    #   conf   = minimum confidence (0 to 1)
    #   imgsz  = YOLO input size; larger finds smaller overhead cars better
    if is_custom_car_model(model):
        # The training pictures had almost no labels on cars parked sideways, so the model misses them.
        # We also show it the frame turned by 90 degrees, where those cars stand upright.
        # shortcut: two looks per frame cost speed; retrain with sideways cars labelled to need only one.
        upright = model(frame, conf=conf, imgsz=imgsz, verbose=False)[0].boxes
        turned_frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        turned = model(turned_frame, conf=conf, imgsz=imgsz, verbose=False)[0].boxes
        return remove_duplicates(list(upright) + turn_back(turned, frame.shape[:2]))

    # COCO fallback for overhead lots: keep car-sized boxes even when the class name is wrong.
    result = model(frame, conf=conf, imgsz=imgsz, verbose=False)[0]
    kept = []
    for box in result.boxes:
        name = result.names[int(box.cls[0])]
        if name not in OVERHEAD_PROXY_NAMES:
            continue
        x1, y1, x2, y2 = map(float, box.xyxy[0])
        w, h = x2 - x1, y2 - y1
        if MIN_W <= w <= MAX_W and MIN_H <= h <= MAX_H:
            kept.append(box)
    return kept


def prefer_model_path(*candidates):
    # Pick the first model file that exists. Used so the script prefers a custom
    # trained weight when it is present, otherwise falls back to COCO YOLO.
    for path in candidates:
        if path and os.path.exists(path):
            return path
    return candidates[-1]


if __name__ == "__main__":
    # Self-check: in a 200x100 picture, a box at (10, 20)-(30, 60) sits at (40, 10)-(80, 30) after turning.
    turned = Boxes(torch.tensor([[40.0, 10.0, 80.0, 30.0, 0.9, 0.0]]), (200, 100))
    assert turn_back(turned, (100, 200))[0].xyxy[0].tolist() == [10, 20, 30, 60]
    print("OK")
