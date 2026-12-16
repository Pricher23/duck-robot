import argparse
import time
from datetime import datetime

import cv2
import numpy as np

from camera import open_camera_from_config
from classic_cv import draw_shape_analysis
from config_loader import load_config, resolve_path
from overlay import OverlayInfo, draw_overlay
from pipeline import VisionPipeline

CANVAS_WIDTH, CANVAS_HEIGHT = 1280, 720
TILE = 213
YELLOW, WHITE, GREEN, GREY = (0, 220, 255), (255, 255, 255), (60, 220, 60), (150, 150, 150)


def main():
    args = parse_arguments()
    config = load_config(profile=args.profile, run_mode="dry_run", camera_source=args.source)
    config["vision"]["hand_every_n_frames"] = 1
    config["classic_cv"]["enabled"] = True
    camera = open_camera_from_config(config)
    vision = VisionPipeline(config)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    use_clahe = False
    writer = start_recording(config) if args.record else None
    snapshot_dir = resolve_path(config, "reports") / "cv_lab"
    last_time = time.perf_counter()
    fps = 0.0
    print("[cv_lab] q = quit, r = record, s = snapshot, c = CLAHE on/off")
    try:
        while True:
            frame, _id, _t = camera.wait_for_new_frame(timeout=2.0)
            if frame is None:
                if not camera.is_running():
                    break
                continue
            if use_clahe:
                frame = equalize_with_clahe(frame, clahe)
            now = time.perf_counter()
            result = vision.process(frame, now)
            fps = 0.9 * fps + 0.1 * (1.0 / max(1e-3, now - last_time))
            last_time = now

            annotated = frame.copy()
            draw_overlay(annotated, OverlayInfo(
                people=result.people, focus_person=result.focus_person, hand_results=result.hand_results,
                frame_gesture=result.frame_gesture, frame_confidence=result.frame_confidence,
                classifier_mode=vision.hand_recognizer.classifier.mode, fps=fps,
                stage_ms=dict(vision.stage_times.average)), draw_skeleton=True)
            canvas = build_lab_canvas(annotated, result, use_clahe, fps)

            cv2.imshow("DUCK - computer vision lab", canvas)
            if writer is not None:
                writer.write(canvas)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("c"):
                use_clahe = not use_clahe
            if key == ord("s"):
                snapshot_dir.mkdir(parents=True, exist_ok=True)
                path = snapshot_dir / f"lab_{datetime.now():%Y%m%d_%H%M%S}.png"
                cv2.imwrite(str(path), canvas)
                print(f"[cv_lab] saved {path}")
            if key == ord("r"):
                if writer is None:
                    writer = start_recording(config)
                else:
                    writer.release()
                    writer = None
                    print("[cv_lab] recording stopped")
    finally:
        if writer is not None:
            writer.release()
        camera.release()
        vision.close()
        cv2.destroyAllWindows()


def build_lab_canvas(annotated_frame, result, use_clahe, fps):
    canvas = np.zeros((CANVAS_HEIGHT, CANVAS_WIDTH, 3), np.uint8)
    canvas[0:480, 0:640] = cv2.resize(annotated_frame, (640, 480))
    _label(canvas, "1. camera + pose + pose-guided hand ROI" + ("  [CLAHE on]" if use_clahe else ""), (6, 468), YELLOW)

    hand = _first_analysed_hand(result.hand_results)
    classic = hand.classic if hand is not None else None
    tiles = _step_tiles(classic)
    for index, (image, title) in enumerate(tiles):
        row, column = divmod(index, 3)
        x, y = 640 + column * TILE, row * 240
        canvas[y:y + TILE, x:x + TILE] = cv2.resize(image, (TILE, TILE), interpolation=cv2.INTER_NEAREST)
        _label(canvas, title, (x + 4, y + TILE + 18), WHITE)

    gray = cv2.cvtColor(classic.crop, cv2.COLOR_BGR2GRAY) if classic is not None and classic.crop is not None else None
    canvas[496:714, 8:308] = histogram_with_otsu(gray, (300, 218))
    _label(canvas, "8. grey histogram + Otsu threshold", (8, 490), WHITE, 0.42)
    canvas[496:714, 316:534] = fft_magnitude(gray, 218)
    _label(canvas, "9. FFT magnitude (log)", (316, 490), WHITE, 0.42)
    _draw_answers(canvas, hand, classic, fps)
    return canvas


def _step_tiles(classic):
    blank = np.zeros((TILE, TILE, 3), np.uint8)
    if classic is None or classic.crop is None:
        cv2.putText(blank, "raise a hand", (40, TILE // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, GREY, 1, cv2.LINE_AA)
        titles = ["2. hand crop", "3. Cr channel (YCrCb)", "4. skin threshold", "5. opening + closing",
                  "6. contour, hull, defects", "7. Canny edges"]
        return [(blank, title) for title in titles]
    crop = classic.crop
    cr_channel = cv2.cvtColor(crop, cv2.COLOR_BGR2YCrCb)[:, :, 1]
    edges = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (5, 5), 0), 50, 150)
    return [
        (crop, "2. hand crop (pose-guided)"),
        (cv2.applyColorMap(cr_channel, cv2.COLORMAP_JET), "3. Cr channel (YCrCb)"),
        (_to_bgr(classic.mask_raw), f"4. skin threshold ({classic.skin_model})"),
        (_to_bgr(classic.mask_clean), "5. opening + closing + blob"),
        (draw_shape_analysis(classic), f"6. hull + defects: {classic.finger_count} fingers"),
        (_to_bgr(edges), "7. Canny edges"),
    ]


def _draw_answers(canvas, hand, classic, fps):
    x = 560
    _label(canvas, f"FPS {fps:4.1f}", (CANVAS_WIDTH - 110, 500), GREY, 0.5)
    _label(canvas, "MY MLP on MediaPipe landmarks:", (x, 512), YELLOW, 0.55)
    if hand is not None and hand.landmarks_px is not None:
        _label(canvas, f"{hand.gesture}  ({hand.confidence:.2f})", (x + 10, 542), GREEN, 0.8, 2)
    else:
        _label(canvas, "no hand", (x + 10, 542), GREY, 0.7)
    _label(canvas, "CLASSICAL pipeline (no neural net):", (x, 584), YELLOW, 0.55)
    if classic is not None and classic.mask_clean is not None:
        _label(canvas, f"{classic.gesture}  ({classic.finger_count} fingers, {classic.milliseconds:.1f} ms)",
               (x + 10, 614), GREEN, 0.8, 2)
        d = classic.descriptors
        if d:
            _label(canvas, f"circularity {d['circularity']:.2f}   solidity {d['solidity']:.2f}   "
                           f"extent {d['extent']:.2f}   aspect {d['aspect_ratio']:.2f}", (x + 10, 648), WHITE, 0.45)
            hu = "  ".join(f"{value:.1f}" for value in d["hu"][:4])
            _label(canvas, f"Hu moments (log) 1-4: {hu}", (x + 10, 672), WHITE, 0.45)
    else:
        _label(canvas, "no hand blob", (x + 10, 614), GREY, 0.7)
    agree = (hand is not None and classic is not None and hand.landmarks_px is not None
             and classic.mask_clean is not None and hand.gesture == classic.gesture)
    if hand is not None and classic is not None and classic.mask_clean is not None:
        _label(canvas, "AGREE" if agree else "DISAGREE", (x + 10, 704), GREEN if agree else (40, 40, 230), 0.55, 2)


def equalize_with_clahe(frame, clahe):
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def histogram_with_otsu(gray, size):
    width, height = size
    plot = np.full((height, width, 3), 25, np.uint8)
    if gray is None:
        return plot
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    hist = hist / (hist.max() + 1e-9)
    for level in range(256):
        x = int(level * (width - 1) / 255)
        cv2.line(plot, (x, height - 1), (x, height - 1 - int(hist[level] * (height - 20))), (200, 200, 200), 1)
    otsu_threshold, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    x = int(otsu_threshold * (width - 1) / 255)
    cv2.line(plot, (x, 0), (x, height - 1), (40, 40, 230), 2)
    cv2.putText(plot, f"Otsu = {int(otsu_threshold)}", (min(x + 4, width - 90), 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 40, 230), 1, cv2.LINE_AA)
    return plot


def fft_magnitude(gray, size):
    if gray is None:
        return np.full((size, size, 3), 25, np.uint8)
    spectrum = np.fft.fftshift(np.fft.fft2(gray.astype(np.float32)))
    magnitude = np.log1p(np.abs(spectrum))
    magnitude = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.applyColorMap(cv2.resize(magnitude, (size, size)), cv2.COLORMAP_INFERNO)


def start_recording(config):
    folder = resolve_path(config, config["display"]["recordings_dir"])
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"cv_lab_{datetime.now():%Y%m%d_%H%M%S}.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 15, (CANVAS_WIDTH, CANVAS_HEIGHT))
    print(f"[cv_lab] recording to {path}")
    return writer


def _first_analysed_hand(hand_results):
    for hand in hand_results:
        if hand.classic is not None and hand.classic.crop is not None:
            return hand
    return None


def _to_bgr(mask):
    if mask is None:
        return np.zeros((TILE, TILE, 3), np.uint8)
    return cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)


def _label(canvas, text, origin, colour, scale=0.5, thickness=1):
    cv2.putText(canvas, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(canvas, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thickness, cv2.LINE_AA)


def parse_arguments():
    parser = argparse.ArgumentParser(description="DUCK - computer vision lab view (every intermediate image)")
    parser.add_argument("--source", help="camera index, video file or stream URL (default: config.yaml)")
    parser.add_argument("--profile", choices=["pc", "laptop", "pi4", "pi5"], default="laptop")
    parser.add_argument("--record", action="store_true", help="start recording immediately")
    return parser.parse_args()


if __name__ == "__main__":
    main()
