# Trace the parking slots of any video by hand: click the 4 corners of each slot.
#   venv\Scripts\python utils\select_slot_points.py MyVideo.mp4
# The video must be in the videos folder. The dashboard finds the saved slots by itself.

import json
import os
import sys
sys.path.append(".")  # so Python can find the utils folder in the project root

import cv2
import numpy as np
from tools.build_slot_grid import backup_if_exists
from utils.slots import SLOT_TOPS_PATH, SLOTS_PATH, load_slots, slots_path

MAX_WINDOW = (1280, 720)  # the video is shrunk to fit inside this (width, height)
WINDOW = "Click 4 corners = 1 slot  |  U = undo  |  C = clear all  |  S = save  |  Q = quit"

if len(sys.argv) != 2:
    raise SystemExit("Say which video to trace, for example: utils\\select_slot_points.py MyVideo.mp4")
VIDEO_PATH = "videos/" + os.path.basename(sys.argv[1])

# Use the first frame of the video as the picture to click on.
cap = cv2.VideoCapture(VIDEO_PATH)
ok, first_frame = cap.read()
cap.release()
if not ok:
    raise SystemExit(f"Could not read {VIDEO_PATH}. Is the video in the videos folder?")

# The window can be smaller than the video, so a click must be scaled back up to video pixels.
height, width = first_frame.shape[:2]
scale = max(width / MAX_WINDOW[0], height / MAX_WINDOW[1], 1)
small_frame = cv2.resize(first_frame, (int(width / scale), int(height / scale)))

slots, _ = load_slots(VIDEO_PATH)  # start from the slots that are already saved, if there are any
current_points = []  # corners of the slot being drawn right now, in video pixels


def on_mouse(event, x, y, flags, param):
    # Every left click adds one corner. The fourth corner finishes the slot.
    if event == cv2.EVENT_LBUTTONDOWN:
        current_points.append([int(x * scale), int(y * scale)])
        if len(current_points) == 4:
            slots[f"Slot {len(slots) + 1}"] = current_points.copy()
            current_points.clear()


def in_window(points):
    return (np.array(points) / scale).astype(np.int32)


cv2.namedWindow(WINDOW)
cv2.setMouseCallback(WINDOW, on_mouse)

while True:
    frame = small_frame.copy()

    # Finished slots in green.
    for name, points in slots.items():
        corners = in_window(points)
        cv2.polylines(frame, [corners], True, (0, 255, 0), 2)
        cv2.putText(frame, name.replace("Slot ", ""), tuple(map(int, corners.mean(axis=0))),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    # The slot being drawn in yellow.
    if current_points:
        corners = in_window(current_points)
        cv2.polylines(frame, [corners], False, (0, 255, 255), 2)
        for corner in corners:
            cv2.circle(frame, tuple(map(int, corner)), 4, (0, 255, 255), -1)

    cv2.imshow(WINDOW, frame)
    key = cv2.waitKey(20) & 0xFF

    if key == ord("u"):
        # Take back the last corner, or the last finished slot.
        if current_points:
            current_points.pop()
        elif slots:
            slots.popitem()
    elif key == ord("c"):
        slots.clear()
        current_points.clear()
    elif key == ord("s"):
        path = slots_path(VIDEO_PATH)
        # SampleVid1 also has a separate outline file, which must stay the same as its slots.
        for target in [path, SLOT_TOPS_PATH] if path == SLOTS_PATH else [path]:
            backup_if_exists(target)
            os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
            with open(target, "w") as f:
                json.dump(slots, f, indent=4)
        print(f"Saved {len(slots)} slots to {path}")
        print(f"In the dashboard, choose {os.path.basename(VIDEO_PATH)} in Settings. Already playing? Press Restart video.")
        break
    elif key == ord("q") or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
        break  # Q, or the window was closed with its X button

cv2.destroyAllWindows()
