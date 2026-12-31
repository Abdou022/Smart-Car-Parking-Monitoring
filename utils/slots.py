import json
import os

import cv2
import numpy as np

SLOTS_PATH = "slots.json"          # the hand-tuned map of SampleVid1
SLOT_TOPS_PATH = "slot_tops.json"  # the outlines of SampleVid1, used only for highlighting

TINT = 0.4  # how strongly the colour covers a slot, from 0 (not at all) to 1 (fully)


def slots_path(video_path):
    # Every video has its own slots: videos/MyVideo.mp4 -> slots/MyVideo.mp4.json
    video = os.path.basename(video_path)
    return SLOTS_PATH if video == "SampleVid1.mp4" else f"slots/{video}.json"


def load_slots(video_path):
    # Returns (slots, slot_tops) of a video. Both are empty when it has not been traced yet.
    path = slots_path(video_path)
    if not os.path.exists(path):
        return {}, {}
    with open(path) as f:
        slots = json.load(f)
    if path != SLOTS_PATH:
        return slots, slots  # traced slots use one shape for both
    with open(SLOT_TOPS_PATH) as f:
        return slots, json.load(f)


def cars_in_slot(points, centers):
    # How many cars are in one parking slot.
    #   points  = corner points of the slot polygon
    #   centers = one (x, y) point for every car: the centre of its box
    # A car is in the slot when its centre is inside the polygon.
    polygon = np.array(points, np.int32)
    return sum(cv2.pointPolygonTest(polygon, center, False) >= 0 for center in centers)


def draw_slot_tops(frame, slot_tops, colors):
    # Highlights every slot outline in its own colour and returns the new frame.
    #   slot_tops = slot name -> corner points of the painted stall outline
    #   colors    = slot name -> colour as (blue, green, red)
    overlay = frame.copy()
    for name, points in slot_tops.items():
        slot_top = np.array(points, np.int32)
        cv2.fillPoly(overlay, [slot_top], colors[name])
        cv2.polylines(frame, [slot_top], True, colors[name], 2)

    # Blend the filled slots into the frame so they look tinted, not covered.
    return cv2.addWeighted(overlay, TINT, frame, 1 - TINT, 0)
