# Gives every car a number (its ID) and keeps that number while the car moves.
# YOLO finds the cars of one frame. ByteTrack compares them with the cars of the frames
# before (position, size, speed) and decides which one is which.

import torch
from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import YAML, IterableSimpleNamespace
from ultralytics.utils.checks import check_yaml

REMEMBER_SECONDS = 3  # a car that YOLO misses for less than this keeps its ID


def new_tracker(fps):
    # Make a new one every time a video starts, so the IDs start at 1 again.
    options = YAML.load(check_yaml("bytetrack.yaml"))
    options["track_buffer"] = int(REMEMBER_SECONDS * fps)
    return BYTETracker(IterableSimpleNamespace(**options))


def track_cars(tracker, cars, frame):
    # Returns one ID per car, in the same order as `cars`.
    # The ID is None for a car the tracker is not sure about yet (seen for the first time).
    data = torch.cat([box.data for box in cars]) if cars else torch.zeros((0, 6))
    tracks = tracker.update(Boxes(data, frame.shape[:2]).cpu().numpy(), frame)
    ids = [None] * len(cars)
    for track in tracks:  # x1, y1, x2, y2, ID, confidence, class, position in `cars`
        ids[int(track[7])] = int(track[4])
    return ids


if __name__ == "__main__":
    # Self-check: two cars drive past each other, listed in a different order every frame,
    # and one is missed for 10 frames. Both must keep their ID.
    import numpy as np

    tracker, frame, seen = new_tracker(30), np.zeros((400, 800, 3), np.uint8), {"right": set(), "left": set()}
    for i in range(60):
        cars = {"right": [50 + 5 * i, 50, 130 + 5 * i, 90], "left": [600 - 5 * i, 100, 680 - 5 * i, 140]}
        if 20 <= i < 30:
            del cars["left"]
        names = sorted(cars, reverse=i % 2 == 0)
        boxes = [Boxes(torch.tensor([cars[name] + [0.9, 0]], dtype=torch.float32), (400, 800)) for name in names]
        for name, car_id in zip(names, track_cars(tracker, boxes, frame)):
            if car_id is not None:
                seen[name].add(car_id)
    assert sorted(map(len, seen.values())) == [1, 1] and seen["right"] != seen["left"], seen
    assert track_cars(tracker, [], frame) == []
    print("OK")
