import argparse
import csv
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2

from camera import open_camera_from_config
from config_loader import load_config, resolve_path
from gesture_features import CSV_COLUMNS
from overlay import OverlayInfo, draw_overlay
from pipeline import VisionPipeline

CLASS_KEYS = {ord("1"): "OPEN_PALM", ord("2"): "FIST", ord("3"): "V_SIGN", ord("0"): "NONE"}


def main():
    args = parse_arguments()
    config = load_config(profile=args.profile, camera_source=args.source)
    config["vision"]["hand_every_n_frames"] = 1
    output_path = Path(args.output) if args.output else resolve_path(config, "data/gestures.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    session = args.session or datetime.now().strftime("%Y%m%d_%H%M%S")

    counts = load_counts(output_path)
    camera = open_camera_from_config(config)
    vision = VisionPipeline(config)
    distance_m = args.distance
    recording_label, countdown_end, record_end, last_saved_time = None, 0.0, 0.0, 0.0
    last_burst_rows = 0
    print(f"[collect] saving to {output_path}  (session {session})")

    try:
        while True:
            frame, _frame_id, _capture_time = camera.wait_for_new_frame()
            if frame is None:
                if not camera.is_running():
                    break
                continue
            now = time.perf_counter()
            seen = vision.process(frame, now)

            recording_now = recording_label is not None and countdown_end <= now < record_end
            if recording_now and now - last_saved_time >= 1.0 / args.rate:
                rows = [make_row(recording_label, distance_m, hand, session)
                        for hand in seen.hand_results if hand.landmarks_px is not None]
                if rows:
                    append_rows(output_path, rows)
                    last_burst_rows += len(rows)
                    counts[(recording_label, distance_m)] += len(rows)
                    last_saved_time = now
            if recording_label is not None and now >= record_end:
                print(f"[collect] {recording_label} @ {distance_m} m: +{last_burst_rows} samples")
                recording_label = None

            info = OverlayInfo(people=seen.people, focus_person=seen.focus_person, hand_results=seen.hand_results,
                               frame_gesture=seen.frame_gesture, frame_confidence=seen.frame_confidence,
                               stage_ms=dict(vision.stage_times.average))
            draw_overlay(frame, info)
            draw_collection_panel(frame, counts, distance_m, recording_label, countdown_end, record_end, now)
            cv2.imshow("collect gestures", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key in CLASS_KEYS and recording_label is None:
                recording_label = CLASS_KEYS[key]
                countdown_end = now + args.countdown
                record_end = countdown_end + args.burst_seconds
                last_burst_rows = 0
                print(f"[collect] get ready: {recording_label} in {args.countdown:.0f} s")
            elif key in (ord("+"), ord("=")):
                distance_m = round(distance_m + 0.5, 1)
            elif key == ord("-"):
                distance_m = max(0.5, round(distance_m - 0.5, 1))
            elif key == ord("u") and recording_label is None and last_burst_rows:
                removed = remove_last_rows(output_path, last_burst_rows)
                counts = load_counts(output_path)
                print(f"[collect] undo: removed {removed} samples")
                last_burst_rows = 0
    finally:
        camera.release()
        vision.close()
        cv2.destroyAllWindows()
        print_summary(counts)


def make_row(label, distance_m, hand, session):
    row = {"label": label, "distance_m": distance_m, "hand_side": hand.roi.hand_side,
           "session": session, "timestamp": f"{time.time():.3f}"}
    for index, (x, y, z) in enumerate(hand.landmarks_px):
        row[f"x{index}"], row[f"y{index}"], row[f"z{index}"] = f"{x:.2f}", f"{y:.2f}", f"{z:.2f}"
    return row


def append_rows(path, rows):
    is_new_file = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_COLUMNS)
        if is_new_file:
            writer.writeheader()
        writer.writerows(rows)


def remove_last_rows(path, number_of_rows):
    with open(path, newline="", encoding="utf-8") as csv_file:
        lines = csv_file.readlines()
    keep = lines[:max(1, len(lines) - number_of_rows)]
    with open(path, "w", newline="", encoding="utf-8") as csv_file:
        csv_file.writelines(keep)
    return len(lines) - len(keep)


def load_counts(path):
    counts = Counter()
    if path.exists():
        with open(path, newline="", encoding="utf-8") as csv_file:
            for row in csv.DictReader(csv_file):
                counts[(row["label"], float(row["distance_m"]))] += 1
    return counts


def draw_collection_panel(frame, counts, distance_m, recording_label, countdown_end, record_end, now):
    height, width = frame.shape[:2]
    x, top = width - 250, 150
    lines = [f"distance label: {distance_m} m  (+/-)", "key class      here  total"]
    for key_code, label in CLASS_KEYS.items():
        key = chr(key_code)
        here = counts[(label, distance_m)]
        total = sum(count for (name, _d), count in counts.items() if name == label)
        lines.append(f" {key}  {label:<10} {here:4d}  {total:4d}")
    lines.append("U undo last   Q quit")
    bottom = min(height, top + 22 * len(lines) + 10)
    frame[top:bottom, x:width] = (frame[top:bottom, x:width] * 0.4).astype(frame.dtype)
    for row, text in enumerate(lines):
        cv2.putText(frame, text, (x + 6, 170 + 22 * row), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    if recording_label is not None:
        if now < countdown_end:
            message, colour = f"{recording_label} in {countdown_end - now:.0f}", (0, 220, 255)
        else:
            message, colour = f"RECORDING {recording_label} {record_end - now:.1f}s", (40, 40, 230)
        cv2.putText(frame, message, (20, height // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.0, colour, 3, cv2.LINE_AA)


def print_summary(counts):
    print("\n[collect] samples per class and distance:")
    for (label, distance), count in sorted(counts.items()):
        print(f"   {label:<10} {distance:>4} m  {count}")


def parse_arguments():
    parser = argparse.ArgumentParser(description="Record hand-gesture landmark samples")
    parser.add_argument("--distance", type=float, default=1.0, help="distance label in metres (change live with +/-)")
    parser.add_argument("--source", help="camera index / video file (default: config.yaml)")
    parser.add_argument("--profile", help="config profile (default: config.yaml)")
    parser.add_argument("--output", help="CSV file (default: data/gestures.csv)")
    parser.add_argument("--session", help="session name saved with each sample (default: date_time)")
    parser.add_argument("--countdown", type=float, default=3.0, help="seconds before recording starts")
    parser.add_argument("--burst-seconds", type=float, default=4.0, help="seconds recorded per key press")
    parser.add_argument("--rate", type=float, default=10.0, help="max samples per second (avoids near-duplicates)")
    return parser.parse_args()


if __name__ == "__main__":
    main()
