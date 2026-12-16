import time
from dataclasses import dataclass

import cv2
import joblib
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision

from classic_cv import ClassicHandAnalyzer
from config_loader import resolve_path
from gesture_features import FEATURE_VERSION, classify_with_rules, hand_features
from person_tracker import LEFT_ELBOW, LEFT_WRIST, RIGHT_ELBOW, RIGHT_WRIST


@dataclass
class HandROI:
    hand_side: str
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def size(self):
        return self.x2 - self.x1


@dataclass
class HandResult:
    roi: HandROI
    landmarks_px: np.ndarray = None
    gesture: str = "NONE"
    confidence: float = 0.0
    classic: object = None
    decided_by_classic: bool = False

    @property
    def found(self):
        return self.landmarks_px is not None or self.decided_by_classic


def compute_hand_rois(person, frame_width, frame_height, settings, min_visibility):
    rois = []
    for hand_side, wrist_index, elbow_index in (("left", LEFT_WRIST, LEFT_ELBOW), ("right", RIGHT_WRIST, RIGHT_ELBOW)):
        if not person.is_visible(wrist_index, min_visibility):
            continue
        wrist = person.point(wrist_index)
        elbow = person.point(elbow_index)
        elbow_seen = person.is_visible(elbow_index, min_visibility)

        if settings["only_raised_hands"] and (not elbow_seen or wrist[1] > elbow[1]):
            continue

        center = wrist.copy()
        if elbow_seen:
            center = wrist + settings["hand_roi_forward_shift"] * (wrist - elbow)

        size = settings["hand_roi_scale"] * person.shoulder_width_px
        size = float(np.clip(size, settings["hand_roi_min_px"], settings["hand_roi_max_px"]))
        roi = square_box_inside_frame(center, size, frame_width, frame_height, hand_side)
        if roi is not None and roi.size >= settings["hand_roi_min_px"] * 0.6:
            rois.append(roi)
    return rois


def square_box_inside_frame(center, size, frame_width, frame_height, hand_side):
    half = size / 2
    x1 = int(max(0, center[0] - half))
    y1 = int(max(0, center[1] - half))
    x2 = int(min(frame_width, center[0] + half))
    y2 = int(min(frame_height, center[1] + half))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return HandROI(hand_side, x1, y1, x2, y2)


class HandLandmarkDetector:

    def __init__(self, config):
        settings = config["hands"]
        self.upscale_px = settings["hand_crop_upscale_px"]
        model_bytes = resolve_path(config, config["vision"]["hand_model"]).read_bytes()
        options = mp_vision.HandLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_buffer=model_bytes),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=settings["hand_min_detection_confidence"],
            min_hand_presence_confidence=settings["hand_min_presence_confidence"],
        )
        self.landmarker = mp_vision.HandLandmarker.create_from_options(options)

    def find_landmarks(self, frame_bgr, roi):
        crop = frame_bgr[roi.y1:roi.y2, roi.x1:roi.x2]
        crop_height, crop_width = crop.shape[:2]
        crop = cv2.resize(crop, (self.upscale_px, self.upscale_px), interpolation=cv2.INTER_LINEAR)
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        result = self.landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(crop_rgb)))
        if not result.hand_landmarks:
            return None

        landmarks_px = np.array([[roi.x1 + lm.x * crop_width,
                                  roi.y1 + lm.y * crop_height,
                                  lm.z * crop_width] for lm in result.hand_landmarks[0]], dtype=np.float32)
        return landmarks_px

    def close(self):
        self.landmarker.close()


class GestureClassifier:

    def __init__(self, config):
        settings = config["gestures"]
        self.extended_ratio = settings["rule_finger_extended_ratio"]
        self.model = None
        self.classes = None
        self.mode = "rules"

        model_path = resolve_path(config, settings["model_path"])
        wanted = settings["classifier"]
        if wanted == "classic":
            self.mode = "classic (no NN)"
        elif wanted in ("auto", "ml") and model_path.exists():
            saved = joblib.load(model_path)
            if saved.get("feature_version") != FEATURE_VERSION:
                print(f"[gestures] {model_path.name} was trained with old features - retrain it. Using rules.")
            else:
                self.model = saved["model"]
                self.classes = list(self.model.classes_)
                self.mode = f"ml ({saved.get('model_name', 'model')})"
        elif wanted == "ml":
            print(f"[gestures] classifier: ml but {model_path} does not exist - using rules. Run train_gestures.py.")
        print(f"[gestures] classifier = {self.mode}")

    def classify(self, landmarks_px, hand_side):
        if self.model is None:
            return classify_with_rules(landmarks_px, hand_side, self.extended_ratio)
        features = hand_features(landmarks_px, hand_side).reshape(1, -1)
        probabilities = self.model.predict_proba(features)[0]
        best = int(np.argmax(probabilities))
        return self.classes[best], float(probabilities[best])


def combine_hands(hand_results, min_confidence, two_hand_gestures_enabled):
    confident = [hand for hand in hand_results if hand.found and hand.confidence >= min_confidence]
    real_gestures = [hand for hand in confident if hand.gesture != "NONE"]
    if not real_gestures:
        best_confidence = max([hand.confidence for hand in confident], default=0.0)
        return "NONE", best_confidence

    if two_hand_gestures_enabled and len(real_gestures) == 2:
        first, second = real_gestures
        if first.gesture == second.gesture and first.gesture in ("OPEN_PALM", "FIST"):
            return f"BOTH_{first.gesture}", min(first.confidence, second.confidence)

    best = max(real_gestures, key=lambda hand: (hand.confidence, hand.gesture == "OPEN_PALM"))
    return best.gesture, best.confidence


class HandGestureRecognizer:

    def __init__(self, config):
        self.settings = config["hands"]
        self.min_visibility = config["vision"]["landmark_min_visibility"]
        self.min_confidence = config["gestures"]["min_confidence"]
        self.two_hand_gestures_enabled = config["gestures"]["two_hand_gestures_enabled"]
        self.classifier = GestureClassifier(config)
        classic_settings = config["classic_cv"]
        self.use_classic_decision = config["gestures"]["classifier"] == "classic"
        self.classic = ClassicHandAnalyzer(config) if (classic_settings["enabled"] or self.use_classic_decision) else None
        need_landmarks = not self.use_classic_decision or classic_settings["use_hand_landmarks"]
        self.detector = HandLandmarkDetector(config) if need_landmarks else None
        self.last_landmarks_ms = 0.0
        self.last_classify_ms = 0.0
        self.last_classic_ms = 0.0

    def find_hands(self, frame_bgr, person):
        self.last_landmarks_ms = 0.0
        self.last_classify_ms = 0.0
        self.last_classic_ms = 0.0
        if person is None:
            return []
        frame_height, frame_width = frame_bgr.shape[:2]
        rois = compute_hand_rois(person, frame_width, frame_height, self.settings, self.min_visibility)
        results = []
        for roi in rois:
            hand = HandResult(roi=roi)
            if self.detector is not None:
                start = time.perf_counter()
                hand.landmarks_px = self.detector.find_landmarks(frame_bgr, roi)
                self.last_landmarks_ms += (time.perf_counter() - start) * 1000
            if self.classic is not None and (self.use_classic_decision or hand.landmarks_px is not None):
                start = time.perf_counter()
                hand.classic = self.classic.analyze(frame_bgr, roi, hand.landmarks_px)
                self.last_classic_ms += (time.perf_counter() - start) * 1000
            start = time.perf_counter()
            if self.use_classic_decision:
                hand.gesture, hand.confidence = hand.classic.gesture, hand.classic.confidence
                hand.decided_by_classic = hand.classic.mask_clean is not None
            elif hand.landmarks_px is not None:
                hand.gesture, hand.confidence = self.classifier.classify(hand.landmarks_px, roi.hand_side)
            self.last_classify_ms += (time.perf_counter() - start) * 1000
            results.append(hand)
        return results

    def frame_gesture(self, hand_results):
        return combine_hands(hand_results, self.min_confidence, self.two_hand_gestures_enabled)

    def close(self):
        if self.detector is not None:
            self.detector.close()
