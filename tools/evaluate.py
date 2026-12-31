# Measure how good the system is. Every number in docs/DOCUMENTATION.md section 6 comes from here.
#   venv\Scripts\python tools\evaluate.py detection
#   venv\Scripts\python tools\evaluate.py slots
#   venv\Scripts\python tools\evaluate.py tracking

import sys
sys.path.append(".")  # so Python can find the utils folder in the project root

from pathlib import Path

import cv2
from ultralytics import YOLO
from utils.cars import detect_cars
from utils.duplicates import remove_duplicates
from utils.pipeline import DEFAULT_SETTINGS, model
from utils.slots import cars_in_slot, load_slots
from utils.tracking import new_tracker, track_cars

IMAGES = sorted(Path("dataset/images/val").glob("*.jpg"))
LOOK = {"conf": DEFAULT_SETTINGS["confidence"], "imgsz": DEFAULT_SETTINGS["imgsz"]}
VEHICLES = ("car", "truck", "bus", "motorcycle")


def read_labels(image_path, frame):
    # The labelled cars of a picture as (x1, y1, x2, y2) in pixels.
    height, width = frame.shape[:2]
    boxes = []
    for line in Path(str(image_path).replace("images", "labels")).with_suffix(".txt").read_text().splitlines():
        _, cx, cy, w, h = map(float, line.split())
        boxes.append(((cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height))
    return boxes


def iou(a, b):
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0
    both = width * height
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both)


def count_matches(found, labels):
    # How many found boxes sit on a labelled car (IoU of 0.5 or more). Each label is used once.
    # `found` must start with the most confident box.
    left = list(labels)
    for box in found:
        best = max(left, key=lambda label: iou(box, label), default=None)
        if best is not None and iou(box, best) >= 0.5:
            left.remove(best)
    return len(labels) - len(left)


def corners(boxes):
    return [box.xyxy[0].tolist() for box in boxes]


def detection():
    def ready_made(path):
        # A ready-made COCO model, keeping only what it calls a vehicle.
        coco = YOLO(path)
        classes = [number for number, name in coco.names.items() if name in VEHICLES]
        return lambda frame: corners(coco(frame, classes=classes, verbose=False, **LOOK)[0].boxes)

    methods = {
        "YOLO11n ready-made": ready_made("models/yolo11n.pt"),
        "YOLO11s ready-made": ready_made("models/yolo11s.pt"),
        "Our model, one look": lambda frame: corners(remove_duplicates(model(frame, verbose=False, **LOOK)[0].boxes)),
        "Our model, two looks": lambda frame: corners(remove_duplicates(detect_cars(model, frame, **LOOK))),
    }
    print(f"{len(IMAGES)} validation pictures\n{'method':22}{'video':14}{'labels':>7}{'found':>7}{'precision':>11}{'recall':>8}")
    for method, find in methods.items():
        totals = {}
        for path in IMAGES:
            frame = cv2.imread(str(path))
            labels, found = read_labels(path, frame), find(frame)
            right = count_matches(found, labels)
            for name in (path.name.split("_")[0], "ALL"):
                old = totals.get(name, (0, 0, 0))
                totals[name] = (old[0] + len(labels), old[1] + len(found), old[2] + right)
        for name, (labels, found, right) in sorted(totals.items()):
            print(f"{method:22}{name:14}{labels:7}{found:7}{right / max(found, 1):11.1%}{right / labels:8.1%}")


def slots():
    # Is each slot of SampleVid1 red or green when it should be? Compared with the labelled cars.
    # Single pictures, so the waiting times (0.7 s and 1.0 s) play no part here.
    lot, _ = load_slots("SampleVid1.mp4")
    right = false_red = false_green = 0
    for path in IMAGES:
        if not path.name.startswith("SampleVid1"):
            continue
        frame = cv2.imread(str(path))
        centers = [[((x1 + x2) // 2, (y1 + y2) // 2) for x1, y1, x2, y2 in boxes]
                   for boxes in (read_labels(path, frame), corners(remove_duplicates(detect_cars(model, frame, **LOOK))))]
        for points in lot.values():
            truth, seen = (cars_in_slot(points, c) > 0 for c in centers)
            right += truth == seen
            false_red += seen and not truth
            false_green += truth and not seen
    total = right + false_red + false_green
    print(f"{total} slot checks: {right / total:.1%} right, {false_red} wrongly red, {false_green} wrongly green")


def tracking(first=30, last=120):
    # Of the cars that have an ID at frame 30, how many still have the same ID at frame 120?
    # Cars that drove out of the picture count as lost, so the real result is a little better.
    for video in ("SampleVid1", "TrainingVid1", "TrainingVid2", "TrainingVid3"):
        cap = cv2.VideoCapture(f"videos/{video}.mp4")
        tracker = new_tracker(cap.get(cv2.CAP_PROP_FPS) or 30)
        for number in range(1, last + 1):
            frame = cap.read()[1]
            ids = set(track_cars(tracker, remove_duplicates(detect_cars(model, frame, **LOOK)), frame)) - {None}
            if number == first:
                start = ids
        print(f"{video:14}{len(start & ids)} of {len(start)} IDs kept ({len(start & ids) / len(start):.1%})")


if __name__ == "__main__":
    tests = {"detection": detection, "slots": slots, "tracking": tracking}
    if len(sys.argv) != 2 or sys.argv[1] not in tests:
        raise SystemExit("Say what to measure: detection, slots or tracking")
    tests[sys.argv[1]]()
