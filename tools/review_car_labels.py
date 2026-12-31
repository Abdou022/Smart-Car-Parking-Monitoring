# Quick click GUI to fix car labels (static parking lot friendly).
#
# Press H for the on-screen cheatsheet.
#
# Drawn-box tracking:
#   Boxes YOU draw (drag / diagonal) are remembered per frame.
#   P copies ONLY those drawn boxes from the previous frame onto this one
#   (does not replace the whole label set).
#   M marks every box on this frame as drawn (template for P).

import sys
sys.path.append(".")

from pathlib import Path

import cv2
import numpy as np

DATASET_DIR = Path("dataset")
DISPLAY_SIZE = (1280, 720)
WINDOW = "Review car labels"

FILTERS = {
    0: None,
    1: "SampleVid1",
    2: "TrainingVid1",
    3: "TrainingVid2",
    4: "TrainingVid3",
}

CHEATSHEET = """
==================== LABELING CHEATSHEET ====================
MOUSE
  Drag LMB            Add box (tracked as DRAWN — cyan)
  Middle-click box    DELETE that box
  Right-click box     After P/R paste: RESET to pre-paste position
  D then 4 clicks     Diagonal car (tracked as DRAWN)

COPY / SPEED
  P                   Add PREVIOUS frame's DRAWN boxes onto this frame
                      (not all boxes — only ones you drew / marked)
  M                   Mark ALL boxes on this frame as drawn
  G                   Copy ALL boxes to every frame in filter (+ mark drawn)
  V / R               Clipboard copy / paste (all boxes)

EDIT
  U                   Undo
  C                   Clear all boxes on this frame
  X / Esc             Cancel diagonal corners
  Enter               Finish diagonal early (2+ corners)

NAVIGATION
  N / Space           Save + next
  B                   Save + previous
  S                   Save
  Q / Esc             Save + quit

FILTERS
  0 ALL  1 SampleVid1  2 TrainingVid1  3 TrainingVid2  4 TrainingVid3

HELP
  H                   Toggle this cheatsheet
=============================================================
""".strip()


def list_images():
    train = sorted((DATASET_DIR / "images" / "train").glob("*.jpg"))
    val = sorted((DATASET_DIR / "images" / "val").glob("*.jpg"))
    return train + val


def filter_images(all_images, prefix):
    if not prefix:
        return list(all_images)
    return [p for p in all_images if p.name.startswith(prefix)]


def label_path_for(image_path: Path) -> Path:
    split = image_path.parent.name
    return DATASET_DIR / "labels" / split / f"{image_path.stem}.txt"


def load_boxes(image_path: Path, width: int, height: int):
    path = label_path_for(image_path)
    boxes = []
    if not path.exists():
        return boxes
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        _, cx, cy, bw, bh = map(float, parts)
        x1 = (cx - bw / 2) * width
        y1 = (cy - bh / 2) * height
        x2 = (cx + bw / 2) * width
        y2 = (cy + bh / 2) * height
        boxes.append([x1, y1, x2, y2])
    return boxes


def save_boxes(image_path: Path, boxes, width: int, height: int):
    path = label_path_for(image_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for x1, y1, x2, y2 in boxes:
        xa, xb = sorted((max(0.0, min(width, x1)), max(0.0, min(width, x2))))
        ya, yb = sorted((max(0.0, min(height, y1)), max(0.0, min(height, y2))))
        if xb - xa < 2 or yb - ya < 2:
            continue
        cx = ((xa + xb) / 2) / width
        cy = ((ya + yb) / 2) / height
        bw = (xb - xa) / width
        bh = (yb - ya) / height
        lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def scale_boxes(boxes, from_wh, to_wh):
    fw, fh = from_wh
    tw, th = to_wh
    if fw <= 0 or fh <= 0:
        return [b[:] for b in boxes]
    sx, sy = tw / fw, th / fh
    return [[x1 * sx, y1 * sy, x2 * sx, y2 * sy] for x1, y1, x2, y2 in boxes]


def box_at_point(boxes, x, y, pad=4):
    hits = []
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        if x1 - pad <= x <= x2 + pad and y1 - pad <= y <= y2 + pad:
            area = max(1.0, (x2 - x1) * (y2 - y1))
            hits.append((area, i))
    if not hits:
        return None
    hits.sort()
    return hits[0][1]


def box_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
    return inter / (area_a + area_b - inter)


def box_center(b):
    return ((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5)


def find_restore_box(current_box, click_xy, before_boxes, used_indices):
    if not before_boxes:
        return None
    cx, cy = click_xy
    hit = box_at_point(before_boxes, cx, cy, pad=6)
    if hit is not None and hit not in used_indices:
        return hit
    best_i, best_v = None, 0.12
    for i, old in enumerate(before_boxes):
        if i in used_indices:
            continue
        v = box_iou(current_box, old)
        if v > best_v:
            best_v, best_i = v, i
    if best_i is not None:
        return best_i
    pcx, pcy = box_center(current_box)
    best_i, best_d = None, 90.0
    for i, old in enumerate(before_boxes):
        if i in used_indices:
            continue
        ocx, ocy = box_center(old)
        d = ((pcx - ocx) ** 2 + (pcy - ocy) ** 2) ** 0.5
        if d < best_d:
            best_d, best_i = d, i
    return best_i


def points_to_yolo_box(points):
    pts = np.array(points, dtype=np.float32)
    if len(pts) >= 3:
        rect = cv2.minAreaRect(pts)
        corners = cv2.boxPoints(rect)
        xs, ys = corners[:, 0], corners[:, 1]
    else:
        xs, ys = pts[:, 0], pts[:, 1]
    return [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]


def image_size(path: Path):
    im = cv2.imread(str(path))
    if im is None:
        return None
    h, w = im.shape[:2]
    return w, h


def main():
    all_images = list_images()
    if not all_images:
        raise SystemExit("No images in dataset/images/train or val")

    filter_key = 1
    images = filter_images(all_images, FILTERS[filter_key])
    index = 0
    boxes = []
    history = []
    # stem -> list of boxes the user drew / marked on that frame (session memory)
    drawn_by_stem = {}
    clipboard = []
    clipboard_size = None
    before_overwrite = []
    restored_from_before = set()
    drag_start = None
    drag_current = None
    dirty = False
    diagonal_mode = False
    corner_points = []
    show_help = False

    image = None
    scale_x = scale_y = 1.0

    def stem():
        return images[index].stem

    def register_drawn(box):
        drawn_by_stem.setdefault(stem(), []).append([float(v) for v in box])

    def unregister_drawn(box):
        lst = drawn_by_stem.get(stem(), [])
        keep = []
        removed = False
        for d in lst:
            if not removed and box_iou(d, box) >= 0.7:
                removed = True
                continue
            keep.append(d)
        drawn_by_stem[stem()] = keep

    def is_drawn(box):
        for d in drawn_by_stem.get(stem(), []):
            if box_iou(d, box) >= 0.7:
                return True
        return False

    def mark_all_drawn():
        drawn_by_stem[stem()] = [b[:] for b in boxes]
        print(f"Marked {len(boxes)} boxes as drawn on {stem()} — P will copy these")

    def load_index(i):
        nonlocal index, boxes, history, image, scale_x, scale_y, dirty
        nonlocal drag_start, drag_current, corner_points
        nonlocal before_overwrite, restored_from_before
        if not images:
            raise SystemExit("No images in the current filter")
        index = i % len(images)
        image = cv2.imread(str(images[index]))
        if image is None:
            raise SystemExit(f"Could not read {images[index]}")
        h, w = image.shape[:2]
        scale_x = w / DISPLAY_SIZE[0]
        scale_y = h / DISPLAY_SIZE[1]
        boxes = load_boxes(images[index], w, h)
        history = []
        before_overwrite = []
        restored_from_before = set()
        dirty = False
        drag_start = None
        drag_current = None
        corner_points = []

    def save_current():
        nonlocal dirty
        h, w = image.shape[:2]
        save_boxes(images[index], boxes, w, h)
        dirty = False
        print(f"Saved {label_path_for(images[index])} ({len(boxes)} cars, "
              f"drawn={len(drawn_by_stem.get(stem(), []))})")

    def apply_filter(new_key, save_first=True):
        nonlocal filter_key, images
        if save_first and image is not None:
            save_current()
        filter_key = new_key
        prefix = FILTERS[filter_key]
        images = filter_images(all_images, prefix)
        label = prefix or "ALL"
        print(f"Filter -> {label} ({len(images)} frames)")
        if not images:
            print("No frames for that filter — switching back to ALL")
            filter_key = 0
            images = filter_images(all_images, None)
        load_index(0)

    def push_history():
        history.append([b[:] for b in boxes])

    def to_image_xy(x, y):
        return int(x * scale_x), int(y * scale_y)

    def finish_diagonal_car():
        nonlocal boxes, dirty, corner_points
        if len(corner_points) < 2:
            corner_points = []
            return
        push_history()
        box = points_to_yolo_box(corner_points)
        boxes.append(box)
        register_drawn(box)
        dirty = True
        print(f"Added DRAWN diagonal car ({len(corner_points)} corners)")
        corner_points = []

    def merge_boxes(new_boxes, note, mark_as_drawn=True):
        """Add new boxes onto current (skip heavy overlaps). Supports RMB restore."""
        nonlocal boxes, dirty, before_overwrite, restored_from_before
        push_history()
        before_overwrite = [b[:] for b in boxes]
        restored_from_before = set()
        added = 0
        for b in new_boxes:
            if any(box_iou(b, cur) >= 0.5 for cur in boxes):
                continue
            boxes.append(b[:])
            if mark_as_drawn:
                register_drawn(b)
            added += 1
        dirty = True
        print(f"{note}  (+{added} new, skipped {len(new_boxes) - added} overlaps)")
        print("  Tip: RMB restores pre-paste box; MMB deletes")

    def copy_drawn_from_prev():
        if index <= 0:
            print("No previous frame in this filter")
            return
        prev = images[index - 1]
        drawn = drawn_by_stem.get(prev.stem, [])
        if not drawn:
            print(f"No DRAWN boxes on previous ({prev.name}).")
            print("  Draw boxes there, or open it and press M to mark all as drawn.")
            return
        size = image_size(prev)
        if size is None:
            return
        h, w = image.shape[:2]
        scaled = scale_boxes(drawn, size, (w, h))
        merge_boxes(scaled, f"Copied {len(drawn)} DRAWN boxes from {prev.name}")

    def propagate_to_filter():
        if not boxes:
            print("No boxes to propagate — label this frame first")
            return
        save_current()
        # Current frame's boxes become the drawn template for every frame
        src_boxes = [b[:] for b in boxes]
        h0, w0 = image.shape[:2]
        drawn_by_stem[stem()] = [b[:] for b in src_boxes]
        updated = 0
        for path in images:
            size = image_size(path)
            if size is None:
                continue
            tw, th = size
            scaled = scale_boxes(src_boxes, (w0, h0), (tw, th))
            save_boxes(path, scaled, tw, th)
            drawn_by_stem[path.stem] = [b[:] for b in scaled]
            updated += 1
        load_index(index)
        print(f"Propagated {len(src_boxes)} boxes -> {updated} frames "
              f"(all marked drawn for P)")

    def store_clipboard():
        nonlocal clipboard, clipboard_size
        if not boxes:
            print("Nothing to copy")
            return
        h, w = image.shape[:2]
        clipboard = [b[:] for b in boxes]
        clipboard_size = (w, h)
        print(f"Clipboard: {len(clipboard)} boxes")

    def paste_clipboard():
        if not clipboard or clipboard_size is None:
            print("Clipboard empty — press V first")
            return
        h, w = image.shape[:2]
        scaled = scale_boxes(clipboard, clipboard_size, (w, h))
        merge_boxes(scaled, f"Pasted clipboard ({len(scaled)} boxes)", mark_as_drawn=False)

    def delete_box_at(ix, iy):
        nonlocal boxes, dirty
        hit = box_at_point(boxes, ix, iy)
        if hit is None:
            return
        push_history()
        removed = boxes.pop(hit)
        unregister_drawn(removed)
        dirty = True

    def restore_box_at(ix, iy):
        nonlocal boxes, dirty, restored_from_before
        if not before_overwrite:
            print("Nothing to restore — paste with P/R first")
            return
        hit = box_at_point(boxes, ix, iy)
        if hit is None:
            old_i = box_at_point(before_overwrite, ix, iy, pad=6)
            if old_i is None or old_i in restored_from_before:
                return
            push_history()
            boxes.append(before_overwrite[old_i][:])
            restored_from_before.add(old_i)
            dirty = True
            print(f"Restored missing pre-paste box #{old_i + 1}")
            return

        old_i = find_restore_box(boxes[hit], (ix, iy), before_overwrite, restored_from_before)
        if old_i is None:
            print("No matching pre-paste box for this one")
            return
        push_history()
        boxes[hit] = before_overwrite[old_i][:]
        restored_from_before.add(old_i)
        dirty = True
        print(f"Restored box to pre-paste position (old #{old_i + 1})")

    def on_mouse(event, x, y, flags, param):
        nonlocal drag_start, drag_current, boxes, dirty, corner_points
        ix, iy = to_image_xy(x, y)

        if diagonal_mode:
            if event == cv2.EVENT_LBUTTONDOWN:
                corner_points.append((ix, iy))
                if len(corner_points) >= 4:
                    finish_diagonal_car()
            elif event == cv2.EVENT_MBUTTONDOWN:
                if corner_points:
                    corner_points.pop()
                else:
                    delete_box_at(ix, iy)
            elif event == cv2.EVENT_RBUTTONDOWN:
                if corner_points:
                    corner_points.pop()
                else:
                    restore_box_at(ix, iy)
            return

        if event == cv2.EVENT_LBUTTONDOWN:
            drag_start = (ix, iy)
            drag_current = (ix, iy)
        elif event == cv2.EVENT_MOUSEMOVE and drag_start is not None:
            drag_current = (ix, iy)
        elif event == cv2.EVENT_LBUTTONUP and drag_start is not None:
            x1, y1 = drag_start
            x2, y2 = ix, iy
            drag_start = None
            drag_current = None
            if abs(x2 - x1) >= 4 and abs(y2 - y1) >= 4:
                push_history()
                box = [float(min(x1, x2)), float(min(y1, y2)),
                       float(max(x1, x2)), float(max(y1, y2))]
                boxes.append(box)
                register_drawn(box)
                dirty = True
        elif event == cv2.EVENT_MBUTTONDOWN:
            delete_box_at(ix, iy)
        elif event == cv2.EVENT_RBUTTONDOWN:
            restore_box_at(ix, iy)

    load_index(0)
    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, on_mouse)

    print(CHEATSHEET)
    print(f"\nStarting filter: SampleVid1 ({len(images)} frames).")
    print("Cyan = DRAWN (copied by P). Green = other labels. Press H for help.")

    while True:
        frame = image.copy()
        h, w = frame.shape[:2]

        for box in boxes:
            x1, y1, x2, y2 = map(int, box)
            color = (0, 255, 255) if is_drawn(box) else (0, 255, 0)  # cyan vs green
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)

        if drag_start is not None and drag_current is not None:
            cv2.rectangle(frame, drag_start, drag_current, (0, 255, 255), 1)

        if corner_points:
            for pt in corner_points:
                cv2.circle(frame, pt, 4, (0, 255, 255), -1)
            if len(corner_points) >= 2:
                preview = points_to_yolo_box(corner_points)
                x1, y1, x2, y2 = map(int, preview)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 128, 0), 1)
            if len(corner_points) >= 3:
                pts = np.array(corner_points, np.int32)
                rect = cv2.minAreaRect(pts.astype(np.float32))
                box_pts = np.int32(cv2.boxPoints(rect))
                cv2.polylines(frame, [box_pts], True, (0, 255, 255), 2)
            elif len(corner_points) == 2:
                cv2.line(frame, corner_points[0], corner_points[1], (0, 255, 255), 1)

        split = images[index].parent.name
        mode = "DIAGONAL" if diagonal_mode else "DRAG"
        filt = FILTERS[filter_key] or "ALL"
        drawn_n = len(drawn_by_stem.get(stem(), []))
        status = (
            f"[{index + 1}/{len(images)}] {filt}  {images[index].name}  "
            f"cars={len(boxes)} drawn={drawn_n}  mode={mode}"
        )
        if dirty:
            status += " *"

        cv2.rectangle(frame, (0, 0), (w, 52), (0, 0, 0), -1)
        cv2.putText(frame, status, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
        cv2.putText(
            frame,
            "P=add prev DRAWN  M=mark-all-drawn  G=all-frames  "
            "RMB=restore MMB=delete  H=help  N=next Q=quit",
            (10, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            (200, 200, 200),
            1,
        )

        if show_help:
            overlay = frame.copy()
            cv2.rectangle(overlay, (40, 70), (w - 40, h - 40), (0, 0, 0), -1)
            frame = cv2.addWeighted(overlay, 0.82, frame, 0.18, 0)
            y = 100
            for line in CHEATSHEET.splitlines():
                cv2.putText(frame, line, (60, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
                y += 18
                if y > h - 50:
                    break

        cv2.imshow(WINDOW, cv2.resize(frame, DISPLAY_SIZE))
        key = cv2.waitKey(20) & 0xFF

        if key == ord("h"):
            show_help = not show_help
        elif key in (ord("0"), ord("1"), ord("2"), ord("3"), ord("4")):
            apply_filter(int(chr(key)))
        elif key == ord("p"):
            copy_drawn_from_prev()
        elif key == ord("m"):
            mark_all_drawn()
        elif key == ord("g"):
            propagate_to_filter()
        elif key == ord("v"):
            store_clipboard()
        elif key == ord("r"):
            paste_clipboard()
        elif key == ord("d"):
            diagonal_mode = not diagonal_mode
            corner_points = []
            drag_start = None
            drag_current = None
            print("Mode:", "DIAGONAL" if diagonal_mode else "DRAG")
        elif key == ord("x") and corner_points:
            corner_points = []
            print("Cancelled corner clicks")
        elif key == 27:
            if corner_points:
                corner_points = []
            elif show_help:
                show_help = False
            else:
                save_current()
                break
        elif key == ord("q"):
            save_current()
            break
        elif key == ord("s"):
            save_current()
        elif key in (ord("n"), ord(" ")):
            if corner_points:
                finish_diagonal_car()
            save_current()
            load_index(index + 1)
        elif key == ord("b"):
            if corner_points:
                corner_points = []
            save_current()
            load_index(index - 1)
        elif key == ord("u") and history:
            boxes = history.pop()
            dirty = True
        elif key == ord("c"):
            push_history()
            for b in boxes:
                unregister_drawn(b)
            boxes = []
            drawn_by_stem[stem()] = []
            corner_points = []
            dirty = True
        elif key == 13 and corner_points:
            finish_diagonal_car()

    cv2.destroyAllWindows()
    print("Done. Tell me when finished — I will remake the Colab zip for retrain.")


if __name__ == "__main__":
    main()
