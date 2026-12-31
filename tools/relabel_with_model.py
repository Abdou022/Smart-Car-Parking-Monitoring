# Re-label every dataset image using the custom overhead car model.
# Better teacher than the original COCO "cell phone" auto-labels.
# After this, use tools/review_car_labels.py to click-fix misses.

import shutil
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

sys.path.append(".")
from utils.cars import prefer_model_path
from utils.duplicates import remove_duplicates

DATASET_DIR = Path("dataset")
BACKUP_DIR = Path("dataset/labels_backup_before_relabel")
CONFIDENCE = 0.15  # keep recall high for a first pass you will click-fix
IMGSZ = 1280


def to_yolo_line(box, width, height):
    x1, y1, x2, y2 = map(float, box.xyxy[0])
    cx = ((x1 + x2) / 2) / width
    cy = ((y1 + y2) / 2) / height
    bw = (x2 - x1) / width
    bh = (y2 - y1) / height
    return f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def main():
    model_path = prefer_model_path(
        "models/overhead_car_yolo11n.pt",
        "models/yolo11s.pt",
        "models/yolo11n.pt",
    )
    model = YOLO(model_path)
    print(f"Teacher model: {model_path}")

    # Backup old labels once so you can undo.
    labels_root = DATASET_DIR / "labels"
    if labels_root.exists() and not BACKUP_DIR.exists():
        shutil.copytree(labels_root, BACKUP_DIR)
        print(f"Backed up old labels -> {BACKUP_DIR}")

    images = sorted((DATASET_DIR / "images").rglob("*.jpg"))
    if not images:
        raise SystemExit("No images found under dataset/images/")

    total_boxes = 0
    for img_path in images:
        split = img_path.parent.name  # train or val
        label_path = DATASET_DIR / "labels" / split / f"{img_path.stem}.txt"
        label_path.parent.mkdir(parents=True, exist_ok=True)

        frame = cv2.imread(str(img_path))
        if frame is None:
            print(f"SKIP unreadable: {img_path}")
            continue
        h, w = frame.shape[:2]

        result = model(frame, conf=CONFIDENCE, imgsz=IMGSZ, verbose=False)[0]
        boxes = remove_duplicates(list(result.boxes) if result.boxes is not None else [])
        lines = [to_yolo_line(box, w, h) for box in boxes]
        label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        total_boxes += len(lines)
        print(f"{split}/{img_path.name}: {len(lines)} cars")

    print(f"Done. {len(images)} images, {total_boxes} boxes.")
    print("Next:  venv\\Scripts\\python tools\\review_car_labels.py")


if __name__ == "__main__":
    main()
