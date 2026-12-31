# Build a small YOLO dataset for overhead cars.
# SampleVid1 and matching training clips are bird's-eye: COCO often labels
# parked cars as "cell phone" / "remote" / "keyboard". We keep car-sized boxes
# and remap them to class 0 = car.

import os
import random
import shutil

import cv2
from ultralytics import YOLO

DATASET_DIR = "dataset"
# Current training set only (skip car_parking_output.mp4 — that is a result video).
VIDEOS = [
    ("videos/SampleVid1.mp4", "overhead"),
    ("videos/TrainingVid1.mp4", "overhead"),
    ("videos/TrainingVid2.mp4", "overhead"),
    ("videos/TrainingVid3.mp4", "overhead"),
]
FRAME_STRIDE = 20  # sample every N frames so consecutive pictures are not almost the same
VAL_RATIO = 0.2
CONFIDENCE = 0.05
IMGSZ = 1280
JPEG_QUALITY = 85  # keep Colab zip smaller without wrecking labels

# Overhead "cell phone" boxes that are really cars sit in this size range (pixels).
MIN_W, MAX_W = 15, 100
MIN_H, MAX_H = 20, 140


def car_boxes_overhead(model, frame):
    result = model(frame, conf=CONFIDENCE, imgsz=IMGSZ, verbose=False)[0]
    kept = []
    for box in result.boxes:
        name = result.names[int(box.cls[0])]
        if name not in ("cell phone", "remote", "keyboard", "car", "truck", "bus", "motorcycle"):
            continue
        x1, y1, x2, y2 = map(float, box.xyxy[0])
        w, h = x2 - x1, y2 - y1
        if MIN_W <= w <= MAX_W and MIN_H <= h <= MAX_H:
            kept.append((x1, y1, x2, y2))
    return kept


def to_yolo_line(box, width, height):
    # YOLO label line: class cx cy w h, all as fractions of the picture size.
    x1, y1, x2, y2 = box
    cx = ((x1 + x2) / 2) / width
    cy = ((y1 + y2) / 2) / height
    bw = (x2 - x1) / width
    bh = (y2 - y1) / height
    return f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def main():
    if os.path.isdir(DATASET_DIR):
        shutil.rmtree(DATASET_DIR)
    for split in ("train", "val"):
        os.makedirs(os.path.join(DATASET_DIR, "images", split), exist_ok=True)
        os.makedirs(os.path.join(DATASET_DIR, "labels", split), exist_ok=True)

    model = YOLO("models/yolo11s.pt")
    samples = []

    for video_path, mode in VIDEOS:
        if not os.path.exists(video_path):
            print(f"SKIP missing: {video_path}")
            continue
        cap = cv2.VideoCapture(video_path)
        frame_idx = 0
        kept_here = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % FRAME_STRIDE == 0:
                boxes = car_boxes_overhead(model, frame)
                if len(boxes) >= 3:
                    samples.append((frame.copy(), boxes, os.path.basename(video_path), frame_idx))
                    kept_here += 1
            frame_idx += 1
        cap.release()
        print(f"{video_path}: +{kept_here} frames (total {len(samples)})")

    if not samples:
        raise SystemExit("No labeled frames found — check videos / size filters.")

    random.seed(42)
    random.shuffle(samples)
    val_count = max(1, int(len(samples) * VAL_RATIO))
    splits = [("val", samples[:val_count]), ("train", samples[val_count:])]

    total_boxes = 0
    with open(os.path.join(DATASET_DIR, "data.yaml"), "w") as yaml_file:
        yaml_file.write(
            f"path: {os.path.abspath(DATASET_DIR)}\n"
            "train: images/train\n"
            "val: images/val\n"
            "names:\n"
            "  0: car\n"
        )

    for split, items in splits:
        for i, (frame, boxes, video_name, frame_idx) in enumerate(items):
            stem = f"{os.path.splitext(video_name)[0]}_{frame_idx:04d}_{i:03d}"
            img_path = os.path.join(DATASET_DIR, "images", split, f"{stem}.jpg")
            lbl_path = os.path.join(DATASET_DIR, "labels", split, f"{stem}.txt")
            cv2.imwrite(img_path, frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
            h, w = frame.shape[:2]
            lines = [to_yolo_line(box, w, h) for box in boxes]
            with open(lbl_path, "w") as f:
                f.write("\n".join(lines) + "\n")
            total_boxes += len(boxes)
        print(f"{split}: {len(items)} images")

    print(f"Done. {len(samples)} images, {total_boxes} boxes -> {DATASET_DIR}/")


if __name__ == "__main__":
    main()
