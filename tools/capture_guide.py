# Capture every guide picture and number from real runs on SampleVid1.
# Run from the project root:  venv\Scripts\python tools\capture_guide.py

import json
import math
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

sys.path.append(".")
from utils.cars import detect_cars, prefer_model_path
from utils.duplicates import remove_duplicates
from utils.slots import cars_in_slot, draw_slot_tops

VIDEO_PATH = "videos/SampleVid1.mp4"
OUTPUT_VIDEO_PATH = "videos/car_parking_output.mp4"
GUIDE_VIDEO_PATH = "guide/images/car_parking_output.mp4"
OUT_DIR = "guide/images"
METRICS_PATH = "guide/metrics.json"
SHOT_SIZE = (1280, 720)
DISPLAY_SIZE = (960, 540)

CUSTOM_MODEL = "models/overhead_car_yolo11n.pt"
DEFAULT_MODEL = "models/yolo11n.pt"
CONFIDENCE = 0.25
IMGSZ = 1280
OCCUPY_SECONDS = 0.7
FREE_SECONDS = 1.0
RED = (0, 0, 255)
GREEN = (0, 255, 0)

# Mid-clip packed lot; also a labeled SampleVid1 frame lives near here in the dataset.
HERO_FRAME = 300
EARLY_FRAME = 60


def save_shot(name, img, size=SHOT_SIZE):
    if size is not None and (img.shape[1], img.shape[0]) != size:
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA if img.shape[1] > size[0] else cv2.INTER_LINEAR)
    path = os.path.join(OUT_DIR, name)
    cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return path


def read_frame(cap, index):
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError(f"Could not read frame {index} from {VIDEO_PATH}")
    return frame


def draw_count_panel(frame, lines, width=460, height=None):
    height = height or (20 + 36 * len(lines))
    out = frame.copy()
    cv2.rectangle(out, (10, 10), (10 + width, 10 + height), (0, 0, 0), -1)
    for i, text in enumerate(lines):
        cv2.putText(out, text, (20, 44 + i * 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return out


def draw_boxes(frame, boxes, color=(0, 255, 0), with_label=False):
    out = frame.copy()
    for box in boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        if with_label:
            conf = float(box.conf[0])
            cv2.putText(out, f"car {conf:.2f}", (x1, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)
    return out


def centers_of(boxes):
    centers = []
    for box in boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        centers.append(((x1 + x2) // 2, (y1 + y2) // 2))
    return centers


def dataset_stats():
    train_imgs = list(Path("dataset/images/train").glob("*.jpg"))
    val_imgs = list(Path("dataset/images/val").glob("*.jpg"))

    def box_count(folder):
        total = 0
        for f in Path(folder).glob("*.txt"):
            total += sum(1 for line in open(f, encoding="utf-8") if line.strip())
        return total

    return {
        "train_images": len(train_imgs),
        "val_images": len(val_imgs),
        "total_images": len(train_imgs) + len(val_imgs),
        "train_boxes": box_count("dataset/labels/train"),
        "val_boxes": box_count("dataset/labels/val"),
        "total_boxes": box_count("dataset/labels/train") + box_count("dataset/labels/val"),
        "class_names": ["car"],
        "nc": 1,
        "source_videos": ["SampleVid1.mp4", "TrainingVid1.mp4", "TrainingVid2.mp4", "TrainingVid3.mp4"],
    }


def training_stats():
    ck = torch.load(CUSTOM_MODEL, map_location="cpu", weights_only=False)
    args = ck.get("train_args") or {}
    results = ck.get("train_results") or {}
    times = results.get("time") or []
    train_seconds = float(times[-1]) if times else None
    epochs = int(args.get("epochs") or (len(results.get("epoch") or []) or 0))
    batch = int(args.get("batch") or 8)
    train_images = dataset_stats()["train_images"]
    iters_per_epoch = math.ceil(train_images / batch) if batch else 0
    metrics = {
        "base_model": args.get("model", "yolo11n.pt"),
        "imgsz": args.get("imgsz"),
        "batch": batch,
        "epochs": epochs,
        "optimizer": args.get("optimizer"),
        "lr0": args.get("lr0"),
        "patience": args.get("patience"),
        "device": args.get("device") or "Colab GPU (T4)",
        "train_seconds": round(train_seconds, 1) if train_seconds is not None else None,
        "train_minutes": round(train_seconds / 60, 1) if train_seconds is not None else None,
        "iterations_per_epoch": iters_per_epoch,
        "total_iterations": epochs * iters_per_epoch,
        "precision": round(float(results["metrics/precision(B)"][-1]), 3) if results.get("metrics/precision(B)") else None,
        "recall": round(float(results["metrics/recall(B)"][-1]), 3) if results.get("metrics/recall(B)") else None,
        "map50": round(float(results["metrics/mAP50(B)"][-1]), 3) if results.get("metrics/mAP50(B)") else None,
        "map50_95": round(float(results["metrics/mAP50-95(B)"][-1]), 3) if results.get("metrics/mAP50-95(B)") else None,
    }
    return metrics


def save_dataset_samples():
    samples = [
        ("dataset/images/train/SampleVid1_0100_038.jpg", "dataset/labels/train/SampleVid1_0100_038.txt", "p1s2_dataset_1.jpg"),
        ("dataset/images/train/TrainingVid2_0160_042.jpg", "dataset/labels/train/TrainingVid2_0160_042.txt", "p1s2_dataset_2.jpg"),
        ("dataset/images/val/SampleVid1_0300_008.jpg", "dataset/labels/val/SampleVid1_0300_008.txt", "p1s2_dataset_3.jpg"),
    ]
    counts = []
    for img_path, lbl_path, out_name in samples:
        if not os.path.exists(img_path):
            continue
        img = cv2.imread(img_path)
        h_img, w_img = img.shape[:2]
        with open(lbl_path, encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]
        for line in lines:
            _, cx, cy, bw, bh = line.split()[:5]
            cx, cy, bw, bh = map(float, (cx, cy, bw, bh))
            x1 = int((cx - bw / 2) * w_img)
            y1 = int((cy - bh / 2) * h_img)
            x2 = int((cx + bw / 2) * w_img)
            y2 = int((cy + bh / 2) * h_img)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 1)
        cv2.putText(img, f"{len(lines)} labeled cars", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        save_shot(out_name, img, size=(640, 360))
        counts.append({"file": os.path.basename(img_path), "boxes": len(lines)})
    return counts


def load_gt_centers(lbl_path, width, height):
    centers = []
    with open(lbl_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            _, cx, cy, *_ = line.split()
            centers.append((float(cx) * width, float(cy) * height))
    return centers


def run_slot_pipeline(frame, cars, slots, slot_tops, present_frames, empty_frames, occupied_since,
                      frame_number, occupy_frames, free_frames, fps, draw_timers=True):
    centers = centers_of(cars)
    colors = {}
    occupied_count = 0
    info_slots = {}

    for name, points in slots.items():
        car_here = cars_in_slot(points, centers) > 0
        if car_here:
            present_frames[name] += 1
            empty_frames[name] = 0
        else:
            empty_frames[name] += 1
            if empty_frames[name] > free_frames:
                present_frames[name] = 0

        if present_frames[name] >= occupy_frames:
            occupied_count += 1
            colors[name] = RED
            if occupied_since[name] is None:
                occupied_since[name] = frame_number
            seconds = int((frame_number - occupied_since[name]) / fps)
            info_slots[name] = {"occupied": True, "seconds": seconds}
        else:
            colors[name] = GREEN
            occupied_since[name] = None
            info_slots[name] = {"occupied": False, "seconds": 0}

    out = draw_slot_tops(frame.copy(), slot_tops, colors)
    if draw_timers:
        for name, points in slot_tops.items():
            if occupied_since[name] is None:
                continue
            x, y = np.array(points).mean(axis=0).astype(int)
            seconds = int((frame_number - occupied_since[name]) / fps)
            time_text = f"{seconds // 60}:{seconds % 60:02d}"
            (tw, th), _ = cv2.getTextSize(time_text, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)
            cv2.putText(out, time_text, (x - tw // 2, y + th // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)

    free_count = len(slots) - occupied_count
    pct = int(100 * occupied_count / len(slots)) if slots else 0
    out = draw_count_panel(out, [
        f"Occupied: {occupied_count} / {len(slots)}  ({pct}%)",
        f"Free: {free_count}   Cars seen: {len(centers)}",
    ], width=420, height=90)
    return out, occupied_count, free_count, len(centers), info_slots


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    metrics = {
        "video": VIDEO_PATH,
        "hero_frame": HERO_FRAME,
        "dataset": dataset_stats(),
        "training": training_stats(),
        "dataset_samples": save_dataset_samples(),
    }

    with open("slots.json", encoding="utf-8") as f:
        slots = json.load(f)
    with open("slot_tops.json", encoding="utf-8") as f:
        slot_tops = json.load(f)
    metrics["total_slots"] = len(slots)

    model_default = YOLO(DEFAULT_MODEL)
    model_custom = YOLO(prefer_model_path(CUSTOM_MODEL, DEFAULT_MODEL))

    cap = cv2.VideoCapture(VIDEO_PATH)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    occupy_frames = OCCUPY_SECONDS * fps
    free_frames = FREE_SECONDS * fps
    metrics["fps"] = round(fps, 2)
    metrics["total_frames"] = total_frames
    metrics["video_seconds"] = round(total_frames / fps, 1)

    hero = read_frame(cap, HERO_FRAME)
    early = read_frame(cap, EARLY_FRAME)
    save_shot("p1s1_frame.jpg", hero)

    # ---- Phase 1 Step 1: default YOLO ----
    r_def = model_default(hero, verbose=False)[0]
    s1_plot = r_def.plot()
    save_shot("p1s1_detections.jpg", s1_plot)
    s1_hi = cv2.resize(s1_plot, SHOT_SIZE)
    save_shot("p1s1_problem.jpg", s1_hi[80:580, 200:1000], size=(800, 500))
    save_shot("p1s1_closeup.jpg", cv2.resize(hero, SHOT_SIZE)[80:640, 160:760], size=(600, 560))
    class_names = [model_default.names[int(c)] for c in r_def.boxes.cls] if r_def.boxes is not None else []
    metrics["s1"] = {
        "objects": len(r_def.boxes) if r_def.boxes is not None else 0,
        "classes": class_names,
        "unique_classes": sorted(set(class_names)),
        "cars_labeled": sum(1 for n in class_names if n == "car"),
    }

    # ---- Phase 1 Step 2: custom car detection + comparison ----
    cars_custom = detect_cars(model_custom, hero, conf=CONFIDENCE, imgsz=IMGSZ)
    cars_default_proxy = detect_cars(model_default, hero, conf=0.05, imgsz=IMGSZ)
    s2 = draw_boxes(hero, cars_custom, with_label=True)
    save_shot("p1s2_detections.jpg", s2)
    save_shot("p1s2_problem.jpg", cv2.resize(s2, SHOT_SIZE)[60:560, 180:980], size=(800, 500))

    left = cv2.resize(r_def.plot(), (640, 360))
    right = cv2.resize(draw_boxes(hero, cars_custom, with_label=True), (640, 360))
    cv2.putText(left, f"Default yolo11n: {len(r_def.boxes) if r_def.boxes is not None else 0} box(es)",
                (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
    cv2.putText(right, f"Custom overhead_car: {len(cars_custom)} cars",
                (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    save_shot("p1s2_compare_default.jpg", left, size=None)
    save_shot("p1s2_compare_custom.jpg", right, size=None)
    save_shot("p1s2_compare_side.jpg", np.hstack([left, right]), size=None)

    conf_table = {}
    for c_val, tag in [(0.10, "10"), (0.25, "25"), (0.50, "50")]:
        boxes = detect_cars(model_custom, hero, conf=c_val, imgsz=IMGSZ)
        conf_table[tag] = len(boxes)
        save_shot(f"p1s2_conf_{tag}.jpg", draw_boxes(hero, boxes), size=(640, 360))

    metrics["s2"] = {
        "custom_cars": len(cars_custom),
        "default_objects": metrics["s1"]["objects"],
        "default_proxy_cars": len(cars_default_proxy),
        "model_path": prefer_model_path(CUSTOM_MODEL, DEFAULT_MODEL),
        "confidence": CONFIDENCE,
        "imgsz": IMGSZ,
        "conf_table": conf_table,
    }

    # ---- Phase 1 Step 3: counting ----
    s3 = draw_count_panel(draw_boxes(hero, cars_custom), [f"Cars: {len(cars_custom)}"], width=220, height=50)
    save_shot("p1s3_count.jpg", s3)
    save_shot("p1s3_problem.jpg", cv2.resize(s3, SHOT_SIZE)[40:540, 100:900], size=(800, 500))
    metrics["s3"] = {"cars": len(cars_custom)}

    # ---- Phase 1 Step 4: capacity ----
    pct = min(len(cars_custom) / len(slots), 1.0) * 100 if slots else 0
    s4 = draw_boxes(hero, cars_custom)
    cv2.rectangle(s4, (10, 10), (460, 95), (0, 0, 0), -1)
    cv2.putText(s4, f"{len(cars_custom)} cars / {len(slots)} slots, {pct:.0f}%",
                (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    bar_x1, bar_y1, bar_x2, bar_y2 = 20, 62, 440, 82
    fill_x2 = bar_x1 + int((bar_x2 - bar_x1) * pct / 100)
    cv2.rectangle(s4, (bar_x1, bar_y1), (fill_x2, bar_y2), (0, 200, 0), -1)
    cv2.rectangle(s4, (bar_x1, bar_y1), (bar_x2, bar_y2), (255, 255, 255), 1)
    save_shot("p1s4_capacity.jpg", s4)
    # Problem crop: aisle / driving cars inflate the count vs parked stalls.
    save_shot("p1s4_problem.jpg", cv2.resize(s4, SHOT_SIZE)[200:700, 400:1200], size=(800, 500))
    metrics["s4"] = {
        "cars": len(cars_custom),
        "slots": len(slots),
        "percent_full": round(pct, 1),
    }

    # Slot map for the capacity page: every stall outline on a mid-clip frame.
    map_frame = read_frame(cap, 100)
    overlay = map_frame.copy()
    for points in slots.values():
        cv2.polylines(overlay, [np.array(points, np.int32)], True, (0, 255, 255), 1)
    map_frame = cv2.addWeighted(overlay, 0.55, map_frame, 0.45, 0)
    cv2.putText(map_frame, f"{len(slots)} slots mapped", (12, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
    save_shot("p1s4_slots_map.jpg", map_frame)
    save_shot("p1s4_slots_closeup.jpg", cv2.resize(map_frame, SHOT_SIZE)[200:500, 80:880], size=(800, 500))


    # ---- Phase 2: duplicates + occupancy + timer on a short run up to hero ----
    present_frames = {name: 0 for name in slots}
    empty_frames = {name: 0 for name in slots}
    occupied_since = {name: None for name in slots}

    # Warm the occupy/free counters from the start of the clip up to the hero frame,
    # then stop. Re-writing the full result video on CPU is slow; reuse it when present.
    rewrite_video = not os.path.exists(OUTPUT_VIDEO_PATH)
    writer = None
    if rewrite_video:
        writer = cv2.VideoWriter(
            OUTPUT_VIDEO_PATH,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        print(f"Writing full result video to {OUTPUT_VIDEO_PATH} …")
    else:
        print(f"Reusing existing {OUTPUT_VIDEO_PATH}")

    raw_total = 0
    clean_total = 0
    occupied_series = []
    cars_series = []

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    frame_number = 0
    hero_out = None
    early_out = None
    instant_occupied_at_hero = None
    stop_after = total_frames if rewrite_video else (HERO_FRAME + 1)

    while frame_number < stop_after:
        ok, frame = cap.read()
        if not ok:
            break
        frame_number += 1
        if frame_number % 30 == 0 or frame_number - 1 in (EARLY_FRAME, HERO_FRAME):
            print(f"  frame {frame_number}/{stop_after}")

        raw = detect_cars(model_custom, frame, conf=CONFIDENCE, imgsz=IMGSZ)
        clean = remove_duplicates(raw)
        raw_total += len(raw)
        clean_total += len(clean)

        # Instant occupancy (no hysteresis) for problem shot at hero.
        if frame_number - 1 == HERO_FRAME:
            centers_now = centers_of(clean)
            instant_occupied_at_hero = sum(cars_in_slot(points, centers_now) > 0 for points in slots.values())
            # Duplicates visual: raw vs clean
            dup = frame.copy()
            for box in raw:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(dup, (x1, y1), (x2, y2), (0, 0, 255), 1)
            for box in clean:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(dup, (x1, y1), (x2, y2), (0, 255, 0), 2)
            save_shot("p2s1_duplicates.jpg", dup)
            metrics["p2_duplicates"] = {
                "raw": len(raw),
                "clean": len(clean),
                "removed": len(raw) - len(clean),
            }

        out, occupied_count, free_count, cars_seen, info_slots = run_slot_pipeline(
            frame, clean, slots, slot_tops, present_frames, empty_frames, occupied_since,
            frame_number, occupy_frames, free_frames, fps, draw_timers=True,
        )
        if writer is not None:
            writer.write(out)
        occupied_series.append(occupied_count)
        cars_series.append(cars_seen)

        if frame_number - 1 == EARLY_FRAME:
            early_out = out.copy()
        if frame_number - 1 == HERO_FRAME:
            hero_out = out.copy()
            save_shot("p2s2_occupancy.jpg", out)
            save_shot("p2s5_timers.jpg", out)
            save_shot("p2s5_problem.jpg", cv2.resize(out, SHOT_SIZE)[0:500, 0:800], size=(800, 500))
            metrics["p2_hero"] = {
                "occupied": occupied_count,
                "free": free_count,
                "cars": cars_seen,
                "percent": int(100 * occupied_count / len(slots)),
                "instant_occupied": instant_occupied_at_hero,
            }
            if not rewrite_video:
                break

    if writer is not None:
        writer.release()
    cap.release()
    if os.path.exists(OUTPUT_VIDEO_PATH):
        shutil.copyfile(OUTPUT_VIDEO_PATH, GUIDE_VIDEO_PATH)

    if early_out is not None:
        save_shot("p2s5_early.jpg", early_out)
    if hero_out is not None:
        save_shot("p2s5_hero.jpg", hero_out)
        # Browser steps reuse the annotated lot frame.
        save_shot("p3s1_stream.jpg", hero_out)
        save_shot("p3s4_floor.jpg", hero_out)

    metrics["p2_video"] = {
        "frames_processed": frame_number,
        "raw_detections_sum": raw_total,
        "clean_detections_sum": clean_total,
        "duplicates_removed_sum": raw_total - clean_total,
        "max_occupied": max(occupied_series) if occupied_series else 0,
        "min_occupied": min(occupied_series) if occupied_series else 0,
        "max_cars": max(cars_series) if cars_series else 0,
        "output_video": OUTPUT_VIDEO_PATH,
        "rewrote_video": rewrite_video,
    }

    # ---- Accuracy on labeled hero frame (SampleVid1_0300 in val) ----
    gt_lbl = "dataset/labels/val/SampleVid1_0300_008.txt"
    gt_img = "dataset/images/val/SampleVid1_0300_008.jpg"
    if os.path.exists(gt_lbl) and os.path.exists(gt_img):
        gt = cv2.imread(gt_img)
        gh, gw = gt.shape[:2]
        gt_centers = load_gt_centers(gt_lbl, gw, gh)
        # Re-read hero from video for detection on the same moment as labels when possible.
        # Labels were sampled from the video; compare GT box count vs system cars on hero frame.
        gt_box_count = sum(1 for line in open(gt_lbl, encoding="utf-8") if line.strip())
        sys_cars = detect_cars(model_custom, hero, conf=CONFIDENCE, imgsz=IMGSZ)
        sys_clean = remove_duplicates(sys_cars)
        gt_occupied = sum(cars_in_slot(points, gt_centers) > 0 for points in slots.values())
        sys_centers = centers_of(sys_clean)
        sys_occupied = sum(cars_in_slot(points, sys_centers) > 0 for points in slots.values())
        car_miss = max(gt_box_count - len(sys_clean), 0)
        car_extra = max(len(sys_clean) - gt_box_count, 0)
        car_acc = 100 * (1 - abs(len(sys_clean) - gt_box_count) / gt_box_count) if gt_box_count else 0
        slot_miss = max(gt_occupied - sys_occupied, 0)
        slot_extra = max(sys_occupied - gt_occupied, 0)
        slot_acc = 100 * (1 - abs(sys_occupied - gt_occupied) / gt_occupied) if gt_occupied else 0

        # Draw GT vs system side by side on the labeled image.
        left = gt.copy()
        for cx, cy in gt_centers:
            cv2.circle(left, (int(cx), int(cy)), 3, (0, 255, 0), -1)
        cv2.putText(left, f"Ground truth: {gt_box_count} cars", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        right = draw_boxes(gt, sys_clean)
        cv2.putText(right, f"System: {len(sys_clean)} cars", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
        save_shot("p2s5_accuracy.jpg", np.hstack([
            cv2.resize(left, (640, 360)),
            cv2.resize(right, (640, 360)),
        ]), size=None)

        metrics["accuracy"] = {
            "label_file": gt_lbl,
            "gt_cars": gt_box_count,
            "system_cars": len(sys_clean),
            "cars_missed": car_miss,
            "cars_extra": car_extra,
            "cars_accuracy_pct": round(car_acc, 1),
            "gt_occupied_slots": gt_occupied,
            "system_occupied_slots": sys_occupied,
            "slots_missed": slot_miss,
            "slots_extra": slot_extra,
            "slots_accuracy_pct": round(slot_acc, 1),
            "total_slots": len(slots),
        }

    # Phase 3 tile numbers (static from hero).
    metrics["p3"] = {
        "port_step1": 8020,
        "port_dashboard": 8000,
        "pages": ["Live Lot", "Analytics", "History", "Settings"],
        "db_file": "parking.db",
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Wrote {METRICS_PATH}")
    print(f"Images in {OUT_DIR}/")
    print(f"Output video: {OUTPUT_VIDEO_PATH}")
    print(json.dumps({
        "s1_objects": metrics["s1"]["objects"],
        "s2_cars": metrics["s2"]["custom_cars"],
        "p2_occupied": metrics.get("p2_hero", {}),
        "accuracy": metrics.get("accuracy", {}),
        "dataset": metrics["dataset"],
        "training_minutes": metrics["training"]["train_minutes"],
    }, indent=2))


if __name__ == "__main__":
    main()
