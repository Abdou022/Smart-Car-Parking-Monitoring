# Edit parking slot polygons for the fixed SampleVid1 camera.
# Saves both slots.json (occupancy) and slot_tops.json (tint) — same shapes.
#
# Mouse
#   Left-click slot          Select only that slot
#   Ctrl+click slot          Add / remove from multi-select
#   Drag on selection        Move all selected together
#   Alt+drag selection       Duplicate selected, then drag the copies
#   Drag on empty            Rubber-band multi-select
#   Middle-click slot        Delete that slot
#   A then drag              Add a new slot (axis-aligned rectangle)
#   A then click corners     Or click 3–4 corners; Enter finishes (U undoes a corner)
#
# Keys
#   T                        Select all
#   Arrows / I J K L         Nudge 1px / 5px
#   [ ]                      Uniform shrink / grow
#   1 / 2                    Shrink / grow LENGTH (longer side)
#   3 / 4                    Shrink / grow WIDTH (shorter side)
#   R / E                    Rotate +/- 5°
#   - / =                    Split count N down / up (default 2)
#   Enter                    Split the ONE selected slot into N along length
#   U C S Q H                Undo / clear sel / save / quit / help
#
# Lane workflow: A + 4 corners around a whole lane -> select it ->
# set N with -/= (status shows split=N) -> Enter to split uniformly.

import json
import math
import shutil
import sys
import time
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np

sys.path.append(".")

VIDEO_PATH = "videos/SampleVid1.mp4"
SLOTS_PATH = "slots.json"
SLOT_TOPS_PATH = "slot_tops.json"
BACKUP_DIR = Path(".inspect/slot_backups")


def backup_existing_maps():
    # Keep a dated copy of the hand-tuned map before this editor session can change it.
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for path in (SLOTS_PATH, SLOT_TOPS_PATH):
        src = Path(path)
        if src.exists():
            dest = BACKUP_DIR / f"{stamp}_{src.name}"
            shutil.copy2(src, dest)
            print(f"Backup: {dest}")

DISPLAY_SIZE = (1280, 720)
WINDOW = "Review parking slots"

CHEATSHEET = """
SLOT EDITOR
  LMB / Ctrl+LMB     Select one / toggle multi
  Drag selection     Move group
  Alt+drag           COPY group then move copies
  Drag empty         Rubber-band select
  MMB                Delete
  A                  Add slot mode:
                       - drag = rectangle
                       - or click corners one-by-one (Enter finishes, U undoes corner)
  T                  Select all
  Arrows / IJKL      Nudge
  1 2                Length - / +   (longer side)
  3 4                Width  - / +   (shorter side)
  [ ] R E            Uniform scale / rotate
  - / =              Split count N - / +
  Enter              Split selected (or finish corners in add mode)
  U C S Q H          Undo / clear / save / quit / help
""".strip()


def load_frame():
    cap = cv2.VideoCapture(VIDEO_PATH)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"Could not read {VIDEO_PATH}")
    return frame


def load_slots():
    path = Path(SLOTS_PATH)
    if not path.exists():
        return {}
    with open(path) as f:
        data = json.load(f)
    return {k: [list(map(float, p)) for p in v] for k, v in data.items()}


def save_slots(slots):
    out = {k: [[int(round(x)), int(round(y))] for x, y in pts] for k, pts in slots.items()}
    with open(SLOTS_PATH, "w") as f:
        json.dump(out, f, indent=4)
    with open(SLOT_TOPS_PATH, "w") as f:
        json.dump(out, f, indent=4)
    print(f"Saved {len(out)} slots -> {SLOTS_PATH} and {SLOT_TOPS_PATH}")


def slot_center(pts):
    arr = np.array(pts, dtype=np.float32)
    return float(arr[:, 0].mean()), float(arr[:, 1].mean())


def group_center(slots, names):
    pts = []
    for name in names:
        if name in slots:
            pts.extend(slots[name])
    if not pts:
        return 0.0, 0.0
    return slot_center(pts)


def point_in_slot(pts, x, y):
    return cv2.pointPolygonTest(np.array(pts, dtype=np.float32), (float(x), float(y)), False) >= 0


def find_slot_at(slots, x, y):
    hits = []
    for name, pts in slots.items():
        if point_in_slot(pts, x, y):
            area = float(cv2.contourArea(np.array(pts, dtype=np.float32)))
            hits.append((area, name))
    if not hits:
        return None
    hits.sort()
    return hits[0][1]


def slots_in_rect(slots, x0, y0, x1, y1):
    xa, xb = sorted((x0, x1))
    ya, yb = sorted((y0, y1))
    found = []
    for name, pts in slots.items():
        cx, cy = slot_center(pts)
        if xa <= cx <= xb and ya <= cy <= yb:
            found.append(name)
    return found


def translate(pts, dx, dy):
    return [[x + dx, y + dy] for x, y in pts]


def scale_about(pts, cx, cy, factor):
    return [[cx + (x - cx) * factor, cy + (y - cy) * factor] for x, y in pts]


def rotate_about(pts, cx, cy, degrees):
    rad = math.radians(degrees)
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    out = []
    for x, y in pts:
        dx, dy = x - cx, y - cy
        out.append([cx + dx * cos_a - dy * sin_a, cy + dx * sin_a + dy * cos_a])
    return out


def rect_frame(pts):
    """Return origin corner, unit length axis, unit width axis, length, width."""
    arr = np.array(pts, dtype=np.float32)
    rect = cv2.minAreaRect(arr)
    box = cv2.boxPoints(rect)  # 4 corners, order around the rect
    # Edge lengths from box[0]
    e01 = box[1] - box[0]
    e03 = box[3] - box[0]
    len01 = float(np.linalg.norm(e01))
    len03 = float(np.linalg.norm(e03))
    if len01 >= len03:
        length_vec, width_vec = e01, e03
        length, width = len01, len03
    else:
        length_vec, width_vec = e03, e01
        length, width = len03, len01
    if length < 1e-3 or width < 1e-3:
        return None
    u = length_vec / length
    v = width_vec / width
    origin = box[0]
    return origin, u, v, length, width


def resize_axes(pts, length_factor=1.0, width_factor=1.0):
    """Scale longer side and/or shorter side about centre."""
    frame = rect_frame(pts)
    if frame is None:
        return [p[:] for p in pts]
    origin, u, v, length, width = frame
    cx, cy = slot_center(pts)
    new_len = max(4.0, length * length_factor)
    new_wid = max(4.0, width * width_factor)
    # Rebuild rectangle centred on old centre
    hl, hw = new_len / 2, new_wid / 2
    corners = [
        [cx - u[0] * hl - v[0] * hw, cy - u[1] * hl - v[1] * hw],
        [cx + u[0] * hl - v[0] * hw, cy + u[1] * hl - v[1] * hw],
        [cx + u[0] * hl + v[0] * hw, cy + u[1] * hl + v[1] * hw],
        [cx - u[0] * hl + v[0] * hw, cy - u[1] * hl + v[1] * hw],
    ]
    return corners


def split_along_length(pts, count):
    """Split one rectangle into `count` equal stalls along the longer side."""
    count = int(count)
    if count < 2:
        return [[p[:] for p in pts]]
    frame = rect_frame(pts)
    if frame is None:
        print("Split failed: could not read rectangle from points")
        return [[p[:] for p in pts]]
    _origin, u, v, length, width = frame
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    cx, cy = slot_center(pts)
    base = np.array([cx, cy], dtype=np.float64) - u * (length / 2.0) - v * (width / 2.0)
    piece = length / float(count)
    out = []
    for i in range(count):
        p0 = base + u * (i * piece)
        p1 = base + u * ((i + 1) * piece)
        p2 = p1 + v * width
        p3 = p0 + v * width
        out.append([
            [float(p0[0]), float(p0[1])],
            [float(p1[0]), float(p1[1])],
            [float(p2[0]), float(p2[1])],
            [float(p3[0]), float(p3[1])],
        ])
    return out


def next_slot_name(slots):
    n = 1
    while f"Slot {n}" in slots:
        n += 1
    return f"Slot {n}"


def main():
    base = load_frame()
    if Path(SLOTS_PATH).exists() or Path(SLOT_TOPS_PATH).exists():
        backup_existing_maps()
    slots = load_slots()
    if not slots:
        print("No slots.json yet — add with A, or run tools/build_slot_grid.py")

    h, w = base.shape[:2]
    scale_x = w / DISPLAY_SIZE[0]
    scale_y = h / DISPLAY_SIZE[1]

    selected = set()
    history = []
    dragging = False
    rubber = False
    rubber_start = None
    rubber_current = None
    drag_last = None
    add_mode = False
    add_points = []
    add_drag_start = None  # drag-rectangle in add mode
    add_drag_current = None
    show_help = False
    alt_duplicated = False  # already made copies for this Alt-drag
    split_n = 2  # how many pieces Enter will create

    def push():
        history.append(deepcopy(slots))

    def undo():
        nonlocal slots, selected
        if not history:
            return
        slots = history.pop()
        selected = {n for n in selected if n in slots}

    def to_img(x, y):
        return x * scale_x, y * scale_y

    def move_selected(dx, dy):
        for name in list(selected):
            if name in slots:
                slots[name] = translate(slots[name], dx, dy)

    def duplicate_selected():
        """Clone selected slots; return set of new names. Selection switches to copies."""
        nonlocal selected
        names = [n for n in selected if n in slots]
        if not names:
            return set()
        push()
        new_names = set()
        for name in names:
            new_name = next_slot_name(slots)
            # tiny offset so copies aren't invisible under originals before drag
            slots[new_name] = translate(slots[name], 2, 2)
            new_names.add(new_name)
        selected = new_names
        print(f"Duplicated {len(new_names)} slots (Alt-drag)")
        return new_names

    def transform_uniform(scale=None, rotate_deg=None):
        names = [n for n in selected if n in slots]
        if not names:
            return
        cx, cy = group_center(slots, names)
        push()
        for name in names:
            pts = slots[name]
            if scale is not None:
                pts = scale_about(pts, cx, cy, scale)
            if rotate_deg is not None:
                pts = rotate_about(pts, cx, cy, rotate_deg)
            slots[name] = pts

    def resize_selected(length_factor=1.0, width_factor=1.0):
        names = [n for n in selected if n in slots]
        if not names:
            return
        push()
        for name in names:
            slots[name] = resize_axes(slots[name], length_factor, width_factor)

    def finish_add_polygon(points):
        nonlocal add_mode, add_points, add_drag_start, add_drag_current, selected
        if len(points) < 3:
            print("Need at least 3 corners")
            return
        push()
        name = next_slot_name(slots)
        slots[name] = [[float(a), float(b)] for a, b in points]
        selected = {name}
        add_points = []
        add_drag_start = None
        add_drag_current = None
        add_mode = False
        print(f"Added {name} ({len(points)} corners)")

    def finish_add_rect(x0, y0, x1, y1):
        if abs(x1 - x0) < 4 or abs(y1 - y0) < 4:
            return False
        xa, xb = sorted((x0, x1))
        ya, yb = sorted((y0, y1))
        finish_add_polygon([[xa, ya], [xb, ya], [xb, yb], [xa, yb]])
        return True

    def split_selected(count):
        """Split the largest selected slot into `count` pieces along its long side."""
        nonlocal selected
        count = int(count)
        if count < 2:
            print("Split N must be >= 2 (use - / = to change)")
            return
        names = [name for name in selected if name in slots]
        if not names:
            print("Split: select one lane slot first (click it so it turns cyan)")
            return
        # If several are selected, split the largest (the drawn lane)
        def area_of(name):
            return abs(float(cv2.contourArea(np.array(slots[name], dtype=np.float32))))

        target = max(names, key=area_of)
        if len(names) > 1:
            print(f"Multiple selected — splitting largest: {target}")
        push()
        pieces = split_along_length(slots[target], count)
        if len(pieces) < 2:
            print("Split produced < 2 pieces — check the slot shape")
            return
        del slots[target]
        new_sel = set()
        for piece in pieces:
            new_name = next_slot_name(slots)
            slots[new_name] = piece
            new_sel.add(new_name)
        selected = new_sel
        print(f"Split {target} -> {len(pieces)} stalls (requested N={count})")

    def on_mouse(event, x, y, flags, param):
        nonlocal selected, dragging, rubber, rubber_start, rubber_current
        nonlocal drag_last, add_mode, add_points, slots, alt_duplicated
        nonlocal add_drag_start, add_drag_current
        ix, iy = to_img(x, y)
        ctrl = bool(flags & cv2.EVENT_FLAG_CTRLKEY)
        alt = bool(flags & cv2.EVENT_FLAG_ALTKEY)

        if add_mode:
            if event == cv2.EVENT_LBUTTONDOWN:
                add_drag_start = (ix, iy)
                add_drag_current = (ix, iy)
            elif event == cv2.EVENT_MOUSEMOVE and add_drag_start is not None:
                add_drag_current = (ix, iy)
            elif event == cv2.EVENT_LBUTTONUP and add_drag_start is not None:
                x0, y0 = add_drag_start
                x1, y1 = ix, iy
                add_drag_start = None
                add_drag_current = None
                # Dragged a real rectangle?
                if abs(x1 - x0) >= 6 and abs(y1 - y0) >= 6:
                    finish_add_rect(x0, y0, x1, y1)
                else:
                    # Treat as a single corner click
                    add_points.append([x0, y0])
                    print(f"Corner {len(add_points)} — drag a rect, or click more corners, Enter to finish")
                    if len(add_points) >= 4:
                        finish_add_polygon(add_points)
            elif event == cv2.EVENT_RBUTTONDOWN and add_points:
                add_points.pop()
                print(f"Removed last corner ({len(add_points)} left)")
            return

        if event == cv2.EVENT_LBUTTONDOWN:
            hit = find_slot_at(slots, ix, iy)
            alt_duplicated = False
            if hit is not None:
                if ctrl:
                    if hit in selected:
                        selected.discard(hit)
                    else:
                        selected.add(hit)
                else:
                    if hit not in selected:
                        selected = {hit}
                if alt and selected:
                    duplicate_selected()
                    alt_duplicated = True
                else:
                    push()
                dragging = True
                rubber = False
                drag_last = (ix, iy)
            else:
                if not ctrl:
                    selected = set()
                rubber = True
                dragging = False
                rubber_start = (ix, iy)
                rubber_current = (ix, iy)

        elif event == cv2.EVENT_MOUSEMOVE:
            if dragging and selected:
                dx = ix - drag_last[0]
                dy = iy - drag_last[1]
                move_selected(dx, dy)
                drag_last = (ix, iy)
            elif rubber and rubber_start is not None:
                rubber_current = (ix, iy)

        elif event == cv2.EVENT_LBUTTONUP:
            if rubber and rubber_start is not None and rubber_current is not None:
                found = slots_in_rect(slots, *rubber_start, *rubber_current)
                if ctrl:
                    selected.update(found)
                else:
                    selected = set(found)
                print(f"Selected {len(selected)} slots")
            dragging = False
            rubber = False
            rubber_start = None
            rubber_current = None
            drag_last = None
            alt_duplicated = False

        elif event == cv2.EVENT_MBUTTONDOWN:
            hit = find_slot_at(slots, ix, iy)
            if hit is not None:
                push()
                del slots[hit]
                selected.discard(hit)
                print(f"Deleted {hit}")

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, on_mouse)
    print(CHEATSHEET)
    print(f"Loaded {len(slots)} slots from {SLOTS_PATH}")

    while True:
        frame = base.copy()
        for name, pts in slots.items():
            arr = np.array(pts, dtype=np.int32)
            if name in selected:
                color, thickness = (0, 255, 255), 2
            else:
                color, thickness = (0, 255, 0), 1
            cv2.polylines(frame, [arr], True, color, thickness)

        if rubber and rubber_start and rubber_current:
            cv2.rectangle(
                frame,
                (int(rubber_start[0]), int(rubber_start[1])),
                (int(rubber_current[0]), int(rubber_current[1])),
                (255, 200, 0),
                1,
            )

        if add_mode and add_drag_start and add_drag_current:
            cv2.rectangle(
                frame,
                (int(add_drag_start[0]), int(add_drag_start[1])),
                (int(add_drag_current[0]), int(add_drag_current[1])),
                (0, 255, 255),
                2,
            )
        if add_points:
            for p in add_points:
                cv2.circle(frame, (int(p[0]), int(p[1])), 4, (0, 255, 255), -1)
            if len(add_points) > 1:
                cv2.polylines(frame, [np.array(add_points, np.int32)], False, (0, 255, 255), 1)

        status = (
            f"slots={len(slots)}  selected={len(selected)}  split={split_n}  "
        )
        if add_mode:
            status += f"ADD (corners={len(add_points)}) — drag rect OR click corners"
        else:
            status += "EDIT"
        cv2.rectangle(frame, (0, 0), (w, 52), (0, 0, 0), -1)
        cv2.putText(frame, status, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(
            frame,
            "A=add (drag or corners)  Enter/X=split  -/==N  Alt+drag=copy  "
            "1/2=len 3/4=wid  S=save  H=help",
            (10, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            (200, 200, 200),
            1,
        )

        if show_help:
            overlay = frame.copy()
            cv2.rectangle(overlay, (40, 70), (w - 40, min(h - 40, 420)), (0, 0, 0), -1)
            frame = cv2.addWeighted(overlay, 0.8, frame, 0.2, 0)
            y = 100
            for line in CHEATSHEET.splitlines():
                cv2.putText(frame, line, (60, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
                y += 20

        cv2.imshow(WINDOW, cv2.resize(frame, DISPLAY_SIZE))
        key = cv2.waitKeyEx(20)
        key8 = key & 0xFF

        if key8 == ord("h"):
            show_help = not show_help
        elif key8 == ord("a"):
            add_mode = True
            add_points = []
            add_drag_start = None
            add_drag_current = None
            print("ADD mode: drag a rectangle, OR click corners one-by-one then Enter")
        elif key8 == ord("t"):
            selected = set(slots.keys())
            print(f"Selected all {len(selected)}")
        elif key8 == ord("c"):
            selected = set()
            add_mode = False
            add_points = []
            add_drag_start = None
            add_drag_current = None
        elif key8 == ord("u"):
            if add_mode and add_points:
                add_points.pop()
                print(f"Removed last corner ({len(add_points)} left)")
            else:
                undo()
        elif key8 == ord("s"):
            save_slots(slots)
        elif key8 in (ord("q"), 27):
            if add_mode:
                add_mode = False
                add_points = []
                add_drag_start = None
                add_drag_current = None
            else:
                save_slots(slots)
                break
        elif key8 in (ord("-"), ord("_")):
            split_n = max(2, split_n - 1)
            print(f"split N = {split_n}")
        elif key8 in (ord("="), ord("+")):
            split_n = min(60, split_n + 1)
            print(f"split N = {split_n}")
        elif key8 in (10, 13):  # Enter
            if add_mode and len(add_points) >= 3:
                finish_add_polygon(add_points)
            elif add_mode:
                print("ADD mode: need 3+ corners, or drag a rectangle")
            else:
                print(f"Splitting with N={split_n} ...")
                split_selected(split_n)
        elif key8 == ord("x") and not add_mode:
            print(f"Splitting with N={split_n} ...")
            split_selected(split_n)
        elif selected:
            moved = False
            dx = dy = 0
            if key in (2490368, 0x260000):
                dx, dy, moved = 0, -1, True
            elif key in (2621440, 0x280000):
                dx, dy, moved = 0, 1, True
            elif key in (2424832, 0x250000):
                dx, dy, moved = -1, 0, True
            elif key in (2555904, 0x270000):
                dx, dy, moved = 1, 0, True
            elif key8 == ord("i"):
                dx, dy, moved = 0, -5, True
            elif key8 == ord("k"):
                dx, dy, moved = 0, 5, True
            elif key8 == ord("j"):
                dx, dy, moved = -5, 0, True
            elif key8 == ord("l"):
                dx, dy, moved = 5, 0, True
            elif key8 == ord("1"):
                resize_selected(length_factor=0.94)
            elif key8 == ord("2"):
                resize_selected(length_factor=1.06)
            elif key8 == ord("3"):
                resize_selected(width_factor=0.94)
            elif key8 == ord("4"):
                resize_selected(width_factor=1.06)
            elif key8 == ord("["):
                transform_uniform(scale=0.94)
            elif key8 == ord("]"):
                transform_uniform(scale=1.06)
            elif key8 == ord("r"):
                transform_uniform(rotate_deg=5)
            elif key8 == ord("e"):
                transform_uniform(rotate_deg=-5)

            if moved:
                push()
                move_selected(dx, dy)

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
