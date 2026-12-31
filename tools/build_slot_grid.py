# Build slots.json / slot_tops.json for SampleVid1 without clicking every stall.
# The lot is a near-regular grid from above. Each ROW below is one line of stalls:
#   cy      = middle of the stall row in video pixels
#   x0, x1  = left and right edge of the row
#   pitch   = width of one stall (measured from car centre spacing on frame 100)
#   depth   = height of one stall
# Empty stalls are included automatically because we step by pitch across x0..x1.

import json
import os
import shutil
import time

import cv2
import numpy as np

VIDEO_PATH = "videos/SampleVid1.mp4"
SLOTS_PATH = "slots.json"
SLOT_TOPS_PATH = "slot_tops.json"
PREVIEW_PATH = ".inspect/slot_grid_preview.jpg"
BACKUP_DIR = ".inspect/slot_backups"


def backup_if_exists(path):
    # Copy an existing map aside before we overwrite it, so a grid rebuild cannot
    # wipe hand-tuned stalls with no way back.
    if not os.path.exists(path):
        return None
    os.makedirs(BACKUP_DIR, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    dest = os.path.join(BACKUP_DIR, f"{stamp}_{os.path.basename(path)}")
    shutil.copy2(path, dest)
    return dest


# Measured on SampleVid1 frame 100 (1280x720). Adjust here if a row is off by a few pixels.
ROWS = [
    # (cy, x0, x1, pitch, depth)
    (135, 640, 1020, 24.5, 56),   # top-right short row
    (256, 165, 1030, 24.8, 54),   # upper block, north-facing
    (312, 165, 1250, 24.5, 54),   # upper block, south-facing
    (436, 160, 1150, 24.4, 54),   # middle block, north-facing
    (490, 160, 1170, 24.4, 54),   # middle block, south-facing
    (616, 330, 1170, 25.0, 54),   # bottom block, north-facing
    (672, 330, 1150, 24.6, 52),   # bottom block, south-facing
]

# Left wall: cars parked end-on (wider than tall). One vertical column of stalls.
LEFT_COLUMN = {
    "cx": 95,
    "y0": 200,
    "y1": 680,
    "pitch": 28.0,
    "width": 70,
}


def rect(cx, cy, w, h):
    # Four corners of an axis-aligned stall, clockwise from top-left.
    half_w, half_h = w / 2, h / 2
    return [
        [int(cx - half_w), int(cy - half_h)],
        [int(cx + half_w), int(cy - half_h)],
        [int(cx + half_w), int(cy + half_h)],
        [int(cx - half_w), int(cy + half_h)],
    ]


def main():
    slots = {}
    n = 0

    for cy, x0, x1, pitch, depth in ROWS:
        # Centre of the first stall sits half a pitch in from the left edge.
        x = x0 + pitch / 2
        while x <= x1 - pitch / 2 + 0.1:
            n += 1
            name = f"Slot {n}"
            points = rect(x, cy, pitch * 0.92, depth * 0.92)
            slots[name] = points
            x += pitch

    # Left vertical column (optional demo subset of end-on stalls).
    cy = LEFT_COLUMN["y0"] + LEFT_COLUMN["pitch"] / 2
    while cy <= LEFT_COLUMN["y1"] - LEFT_COLUMN["pitch"] / 2 + 0.1:
        n += 1
        name = f"Slot {n}"
        points = rect(LEFT_COLUMN["cx"], cy, LEFT_COLUMN["width"] * 0.9, LEFT_COLUMN["pitch"] * 0.9)
        slots[name] = points
        cy += LEFT_COLUMN["pitch"]

    # For this overhead demo the occupancy polygon and the tint outline are the same shape.
    for path in (SLOTS_PATH, SLOT_TOPS_PATH):
        saved = backup_if_exists(path)
        if saved:
            print(f"Backed up existing {path} → {saved}")

    with open(SLOTS_PATH, "w") as f:
        json.dump(slots, f, indent=4)
    with open(SLOT_TOPS_PATH, "w") as f:
        json.dump(slots, f, indent=4)

    # Preview: draw every stall on the first video frame.
    os.makedirs(".inspect", exist_ok=True)
    cap = cv2.VideoCapture(VIDEO_PATH)
    ok, frame = cap.read()
    cap.release()
    for name, points in slots.items():
        poly = np.array(points, np.int32)
        cv2.polylines(frame, [poly], True, (0, 255, 0), 1)
    cv2.rectangle(frame, (10, 10), (280, 50), (0, 0, 0), -1)
    cv2.putText(frame, f"Slots: {len(slots)}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    cv2.imwrite(PREVIEW_PATH, frame)
    print(f"Saved {len(slots)} slots to {SLOTS_PATH} and {SLOT_TOPS_PATH}")
    print(f"Preview: {PREVIEW_PATH}")


if __name__ == "__main__":
    main()
