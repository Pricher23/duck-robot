import argparse
import csv
import platform
import statistics
import time
from collections import defaultdict
from datetime import datetime

import cv2
import matplotlib

from camera import open_camera_from_config
from config_loader import load_config, resolve_path
from overlay import OverlayInfo, draw_overlay
from pipeline import VisionPipeline
from smoothing import GestureSmoother

matplotlib.use("Agg")
import matplotlib.pyplot as plt

STAGES = ["capture", "pose", "lock", "hands", "classify", "total"]
ACCURACY_GESTURES = ["OPEN_PALM", "FIST", "V_SIGN", "NONE"]


def main():
    args = parse_arguments()
    config = load_config(profile=args.profile, camera_source=args.source)
    device = args.device or config["profile"]
    reports_dir = resolve_path(config, "reports")
    reports_dir.mkdir(exist_ok=True)
    if args.command == "speed":
        run_speed_benchmark(config, device, args, reports_dir)
    else:
        run_accuracy_test(config, device, args, reports_dir)


def run_speed_benchmark(config, device, args, reports_dir):
    camera = open_camera_from_config(config)
    vision = VisionPipeline(config)
    rows = []
    print(f"[bench] device={device} profile={config['profile']} source={config['camera']['source']!r} "
          f"frames={args.frames} (+{args.warmup} warm-up)")
    try:
        frame_number = 0
        loop_start = None
        while frame_number < args.frames + args.warmup:
            wait_start = time.perf_counter()
            frame, _frame_id, _capture_time = camera.wait_for_new_frame(timeout=2.0)
            if frame is None:
                if not camera.is_running():
                    break
                continue
            capture_ms = (time.perf_counter() - wait_start) * 1000
            process_start = time.perf_counter()
            result = vision.process(frame, process_start)
            total_ms = (time.perf_counter() - process_start) * 1000
            frame_number += 1
            if frame_number == args.warmup:
                loop_start = time.perf_counter()
            if frame_number <= args.warmup:
                continue
            stage = vision.stage_times.current
            rows.append({"frame": frame_number - args.warmup, "capture": capture_ms, "pose": stage["pose"],
                         "lock": stage["lock"], "hands": stage["hands"], "classify": stage["classify"],
                         "total": total_ms, "people": len(result.people), "hand_rois": len(result.hand_results),
                         "hands_ran": int(result.hands_fresh)})
            if args.show:
                draw_overlay(frame, OverlayInfo(people=result.people, focus_person=result.focus_person,
                                                hand_results=result.hand_results,
                                                stage_ms=dict(vision.stage_times.average)))
                cv2.imshow("benchmark", frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
        elapsed = time.perf_counter() - loop_start if loop_start else 0
    finally:
        camera.release()
        vision.close()
        cv2.destroyAllWindows()

    if not rows:
        raise SystemExit("[bench] no frames measured")
    loop_fps = len(rows) / elapsed if elapsed > 0 else 0.0
    save_speed_results(rows, loop_fps, device, config, reports_dir)


def save_speed_results(rows, loop_fps, device, config, reports_dir):
    per_frame_path = reports_dir / f"benchmark_{device}.csv"
    with open(per_frame_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {}
    print(f"\n{'stage':<10}{'mean ms':>10}{'median':>10}{'p95':>10}")
    for stage in STAGES:
        values = sorted(row[stage] for row in rows)
        mean, median = statistics.mean(values), statistics.median(values)
        p95 = values[min(len(values) - 1, int(0.95 * len(values)))]
        summary[stage] = (mean, p95)
        print(f"{stage:<10}{mean:>10.1f}{median:>10.1f}{p95:>10.1f}")
    processing_fps = 1000.0 / summary["total"][0]
    target = config["vision"]["target_fps"]
    print(f"\nend-to-end FPS (camera-limited) : {loop_fps:5.1f}   target {target}")
    print(f"processing-only FPS (1000/total): {processing_fps:5.1f}")
    print(f"frames with people: {sum(r['people'] > 0 for r in rows)}/{len(rows)}, "
          f"hand model ran on {sum(r['hands_ran'] for r in rows)} frames, {sum(r['hand_rois'] for r in rows)} hand crops")
    if loop_fps < target:
        print("!! below target - see the [perf] advice in main.py output, or lower process_width / raise hand_every_n_frames")

    summary_path = reports_dir / "benchmark_summary.csv"
    is_new = not summary_path.exists()
    with open(summary_path, "a", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        if is_new:
            writer.writerow(["date", "device", "machine", "profile", "process_size", "hand_every_n", "num_poses",
                             "frames", "capture_ms", "pose_ms", "lock_ms", "hands_ms", "classify_ms", "total_ms",
                             "total_p95_ms", "end_to_end_fps", "processing_fps"])
        vision = config["vision"]
        writer.writerow([datetime.now().isoformat(timespec="minutes"), device, platform.machine(), config["profile"],
                         f"{vision['process_width']}x{vision['process_height']}", vision["hand_every_n_frames"],
                         vision["num_poses"], len(rows)] +
                        [f"{summary[stage][0]:.2f}" for stage in STAGES] +
                        [f"{summary['total'][1]:.2f}", f"{loop_fps:.1f}", f"{processing_fps:.1f}"])
    print(f"\n[bench] saved {per_frame_path} and appended {summary_path}")


def run_accuracy_test(config, device, args, reports_dir):
    config["vision"]["hand_every_n_frames"] = 1
    camera = open_camera_from_config(config)
    vision = VisionPipeline(config)
    results = []
    try:
        for gesture in ACCURACY_GESTURES:
            smoother = GestureSmoother.from_config(config)
            frames, correct, classic_correct, hand_found, confirmed = 0, 0, 0, 0, False
            countdown_end = time.perf_counter() + args.countdown
            record_end = countdown_end + args.seconds
            print(f"[accuracy] show {gesture} at {args.distance} m ...")
            while True:
                frame, _id, _t = camera.wait_for_new_frame(timeout=2.0)
                if frame is None:
                    if not camera.is_running():
                        raise SystemExit("camera stopped")
                    continue
                now = time.perf_counter()
                if now >= record_end:
                    break
                result = vision.process(frame, now)
                if now >= countdown_end:
                    frames += 1
                    correct += result.frame_gesture == gesture
                    classic_correct += classic_frame_gesture(result.hand_results) == gesture
                    hand_found += any(hand.landmarks_px is not None for hand in result.hand_results)
                    smoothed = smoother.update(result.frame_gesture, result.frame_confidence, now)
                    confirmed = confirmed or (smoothed is not None and smoothed.gesture == gesture)
                if args.show:
                    draw_overlay(frame, OverlayInfo(people=result.people, focus_person=result.focus_person,
                                                    hand_results=result.hand_results, frame_gesture=result.frame_gesture,
                                                    frame_confidence=result.frame_confidence))
                    label = f"SHOW {gesture}: " + (f"in {countdown_end - now:.0f}" if now < countdown_end
                                                    else f"recording {record_end - now:.1f}s")
                    cv2.putText(frame, label, (20, 240), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 220, 255), 3)
                    cv2.imshow("accuracy test", frame)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        raise SystemExit("aborted")
            accuracy = correct / frames if frames else 0.0
            results.append({"date": datetime.now().isoformat(timespec="minutes"), "device": device,
                            "classifier": vision.hand_recognizer.classifier.mode, "distance_m": args.distance,
                            "gesture": gesture, "frames": frames, "correct": correct, "accuracy": f"{accuracy:.4f}",
                            "hand_detection_rate": f"{hand_found / frames if frames else 0:.4f}",
                            "classic_accuracy": f"{classic_correct / frames if frames else 0:.4f}",
                            "confirmed": int(confirmed) if gesture != "NONE" else ""})
            print(f"[accuracy] {gesture}: {accuracy:.1%} of {frames} frames, hand found in "
                  f"{hand_found}/{frames}, confirmed={confirmed}, classical CV: "
                  f"{classic_correct / frames if frames else 0:.1%}")
    finally:
        camera.release()
        vision.close()
        cv2.destroyAllWindows()

    csv_path = reports_dir / "accuracy_vs_distance.csv"
    if csv_path.exists() and csv_path.read_text(encoding="utf-8").split("\n", 1)[0] != ",".join(results[0]):
        csv_path = reports_dir / "accuracy_vs_distance_v2.csv"
    is_new = not csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(results[0]))
        if is_new:
            writer.writeheader()
        writer.writerows(results)
    plot_accuracy_vs_distance(csv_path, reports_dir / "accuracy_vs_distance.png")
    print(f"[accuracy] appended {csv_path} and updated accuracy_vs_distance.png")


def classic_frame_gesture(hand_results):
    answers = [hand.classic for hand in hand_results if hand.classic is not None and hand.classic.mask_clean is not None]
    real = [answer for answer in answers if answer.gesture != "NONE"]
    if not real:
        return "NONE"
    return max(real, key=lambda answer: answer.confidence).gesture


def plot_accuracy_vs_distance(csv_path, png_path):
    latest, latest_classic = {}, {}
    with open(csv_path, newline="", encoding="utf-8") as csv_file:
        for row in csv.DictReader(csv_file):
            latest[(row["gesture"], float(row["distance_m"]))] = float(row["accuracy"])
            if row.get("classic_accuracy"):
                latest_classic[(row["gesture"], float(row["distance_m"]))] = float(row["classic_accuracy"])
    by_gesture = defaultdict(list)
    for (gesture, distance), accuracy in sorted(latest.items(), key=lambda item: item[0][1]):
        by_gesture[gesture].append((distance, accuracy))
    figure, axes = plt.subplots(figsize=(5.5, 3.8))
    for gesture, points in by_gesture.items():
        axes.plot([p[0] for p in points], [p[1] for p in points], marker="o", label=gesture)
    distances = sorted({distance for _gesture, distance in latest})
    means = [statistics.mean(acc for (g, d), acc in latest.items() if d == distance) for distance in distances]
    axes.plot(distances, means, "k--", marker="s", label="mean (robot classifier)")
    classic_distances = sorted({distance for _gesture, distance in latest_classic})
    if classic_distances:
        classic_means = [statistics.mean(acc for (g, d), acc in latest_classic.items() if d == distance)
                         for distance in classic_distances]
        axes.plot(classic_distances, classic_means, "r:", marker="^", label="mean (classical CV)")
    axes.set_xlabel("distance (m)")
    axes.set_ylabel("per-frame accuracy (live)")
    axes.set_ylim(0, 1.05)
    axes.grid(alpha=0.3)
    axes.legend(fontsize=8)
    axes.set_title("Live gesture accuracy vs distance")
    figure.tight_layout()
    figure.savefig(png_path, dpi=130)
    plt.close(figure)


def parse_arguments():
    parser = argparse.ArgumentParser(description="DUCK benchmarks")
    parser.add_argument("command", nargs="?", choices=["speed", "accuracy"], default="speed")
    parser.add_argument("--source", help="camera index / video file / stream URL (default: config.yaml)")
    parser.add_argument("--profile", help="config profile (default: config.yaml)")
    parser.add_argument("--device", help="name used in the report file names (default: the profile name)")
    parser.add_argument("--frames", type=int, default=300, help="speed: frames to measure")
    parser.add_argument("--warmup", type=int, default=30, help="speed: frames ignored at the start")
    parser.add_argument("--distance", type=float, default=1.0, help="accuracy: your distance to the camera (m)")
    parser.add_argument("--seconds", type=float, default=5.0, help="accuracy: seconds recorded per gesture")
    parser.add_argument("--countdown", type=float, default=4.0, help="accuracy: seconds to get ready")
    parser.add_argument("--show", action="store_true", help="show a window (always on for accuracy)")
    args = parser.parse_args()
    if args.command == "accuracy":
        args.show = True
    return args


if __name__ == "__main__":
    main()
