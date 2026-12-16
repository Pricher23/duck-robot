from dataclasses import dataclass, field

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision

from config_loader import resolve_path

NOSE = 0
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_ELBOW, RIGHT_ELBOW = 13, 14
LEFT_WRIST, RIGHT_WRIST = 15, 16
LEFT_HIP, RIGHT_HIP = 23, 24

POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28),
    (0, 11), (0, 12),
]


@dataclass
class Person:
    landmarks_px: np.ndarray
    visibility: np.ndarray
    center_x_px: float
    center_y_px: float
    offset_x: float
    shoulder_width_px: float
    torso_height_fraction: float
    distance_m: float
    bbox: tuple
    torso_histogram: np.ndarray = field(repr=False, default=None)
    match_score: float = 0.0

    def is_visible(self, landmark_index, min_visibility):
        return self.visibility[landmark_index] >= min_visibility

    def point(self, landmark_index):
        return self.landmarks_px[landmark_index]


class PersonTracker:
    def __init__(self, config):
        vision = config["vision"]
        self.process_size = (vision["process_width"], vision["process_height"])
        self.min_visibility = vision["landmark_min_visibility"]
        self.size_to_distance_k = config["body"]["size_to_distance_k"]
        self.shoulder_to_torso_ratio = config["body"]["shoulder_to_torso_ratio"]
        lock_settings = config["target_lock"]
        self.hist_bins = [lock_settings["hist_bins_hue"], lock_settings["hist_bins_sat"], lock_settings["hist_bins_value"]]

        model_bytes = resolve_path(config, vision["pose_model"]).read_bytes()
        options = mp_vision.PoseLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_buffer=model_bytes),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_poses=vision["num_poses"],
            min_pose_detection_confidence=vision["pose_min_detection_confidence"],
            min_pose_presence_confidence=vision["pose_min_detection_confidence"],
            min_tracking_confidence=vision["pose_min_tracking_confidence"],
            output_segmentation_masks=False,
        )
        self.landmarker = mp_vision.PoseLandmarker.create_from_options(options)
        self._last_timestamp_ms = -1

    def detect(self, frame_bgr, timestamp_s):
        frame_height, frame_width = frame_bgr.shape[:2]
        small_frame = cv2.resize(frame_bgr, self.process_size, interpolation=cv2.INTER_AREA)
        small_rgb = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=small_rgb)

        timestamp_ms = max(int(timestamp_s * 1000), self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms
        result = self.landmarker.detect_for_video(mp_image, timestamp_ms)

        small_hsv = cv2.cvtColor(small_frame, cv2.COLOR_BGR2HSV)
        people = []
        for pose_landmarks in result.pose_landmarks:
            person = self._make_person(pose_landmarks, frame_width, frame_height, small_hsv)
            if person is not None:
                people.append(person)
        return people

    def close(self):
        self.landmarker.close()

    def _make_person(self, pose_landmarks, frame_width, frame_height, small_hsv):
        normalized = np.array([[lm.x, lm.y] for lm in pose_landmarks], dtype=np.float32)
        visibility = np.array([lm.visibility if lm.visibility is not None else 1.0 for lm in pose_landmarks],
                              dtype=np.float32)
        landmarks_px = normalized * np.array([frame_width, frame_height], dtype=np.float32)

        both_shoulders_seen = visibility[LEFT_SHOULDER] >= self.min_visibility and visibility[RIGHT_SHOULDER] >= self.min_visibility
        if not both_shoulders_seen:
            return None

        shoulder_mid = (landmarks_px[LEFT_SHOULDER] + landmarks_px[RIGHT_SHOULDER]) / 2
        shoulder_width_px = float(np.linalg.norm(landmarks_px[LEFT_SHOULDER] - landmarks_px[RIGHT_SHOULDER]))

        hips_seen = visibility[LEFT_HIP] >= self.min_visibility and visibility[RIGHT_HIP] >= self.min_visibility
        if hips_seen:
            hip_mid = (landmarks_px[LEFT_HIP] + landmarks_px[RIGHT_HIP]) / 2
            torso_height_px = float(np.linalg.norm(shoulder_mid - hip_mid))
            torso_center = (shoulder_mid + hip_mid) / 2
        else:
            torso_height_px = shoulder_width_px * self.shoulder_to_torso_ratio
            torso_center = shoulder_mid + np.array([0.0, torso_height_px / 2])

        torso_height_fraction = torso_height_px / frame_height
        distance_m = self.size_to_distance_k / max(torso_height_fraction, 1e-3)

        visible_points = landmarks_px[visibility >= self.min_visibility]
        x1, y1 = visible_points.min(axis=0)
        x2, y2 = visible_points.max(axis=0)

        center_x_px = float(torso_center[0])
        half_width = frame_width / 2
        person = Person(
            landmarks_px=landmarks_px,
            visibility=visibility,
            center_x_px=center_x_px,
            center_y_px=float(torso_center[1]),
            offset_x=(center_x_px - half_width) / half_width,
            shoulder_width_px=shoulder_width_px,
            torso_height_fraction=torso_height_fraction,
            distance_m=distance_m,
            bbox=(int(x1), int(y1), int(x2), int(y2)),
        )
        person.torso_histogram = self._torso_histogram(person, small_hsv, frame_width, frame_height)
        return person

    def _torso_histogram(self, person, small_hsv, frame_width, frame_height):
        scale_x = small_hsv.shape[1] / frame_width
        scale_y = small_hsv.shape[0] / frame_height
        points = [person.point(LEFT_SHOULDER), person.point(RIGHT_SHOULDER)]
        if person.is_visible(LEFT_HIP, self.min_visibility) and person.is_visible(RIGHT_HIP, self.min_visibility):
            points += [person.point(LEFT_HIP), person.point(RIGHT_HIP)]
        else:
            points.append(np.array([person.center_x_px, person.center_y_px + person.shoulder_width_px * 0.5]))
        points = np.array(points)
        x1, y1 = points.min(axis=0)
        x2, y2 = points.max(axis=0)
        shrink_x, shrink_y = (x2 - x1) * 0.2, (y2 - y1) * 0.2
        x1, x2 = int((x1 + shrink_x) * scale_x), int((x2 - shrink_x) * scale_x)
        y1, y2 = int((y1 + shrink_y) * scale_y), int((y2 - shrink_y) * scale_y)
        x1, y1 = max(x1, 0), max(y1, 0)
        x2, y2 = min(x2, small_hsv.shape[1]), min(y2, small_hsv.shape[0])
        if x2 - x1 < 3 or y2 - y1 < 3:
            return None
        torso_pixels = small_hsv[y1:y2, x1:x2]
        histogram = cv2.calcHist([torso_pixels], [0, 1, 2], None, self.hist_bins, [0, 180, 0, 256, 0, 256])
        return cv2.normalize(histogram, histogram).flatten()


def pick_main_person(people):
    if not people:
        return None
    return max(people, key=lambda person: person.torso_height_fraction)


def histogram_similarity(histogram_a, histogram_b):
    if histogram_a is None or histogram_b is None:
        return 0.0
    distance = cv2.compareHist(histogram_a.astype(np.float32), histogram_b.astype(np.float32),
                               cv2.HISTCMP_BHATTACHARYYA)
    return float(1.0 - distance)


class TargetLock:

    def __init__(self, config):
        settings = config["target_lock"]
        self.appearance_weight = settings["appearance_weight"]
        self.min_match_score = settings["min_match_score"]
        self.max_jump_fraction = settings["max_jump_fraction"]
        self.template_update_rate = settings["template_update_rate"]
        self.unlock()

    def lock(self, person, now):
        self.is_locked = True
        self.template_histogram = None if person.torso_histogram is None else person.torso_histogram.copy()
        self.last_center_x = person.center_x_px
        self.last_seen_time = now
        self.last_seen_offset_x = person.offset_x
        print(f"[target] locked on person at offset {person.offset_x:+.2f}, ~{person.distance_m:.1f} m")

    def unlock(self):
        self.is_locked = False
        self.template_histogram = None
        self.last_center_x = None
        self.last_seen_time = None
        self.last_seen_offset_x = 0.0

    def find_target(self, people, frame_width, now):
        if not self.is_locked or not people:
            return None

        for person in people:
            person.match_score = self._match_score(person, frame_width)
        best_person = max(people, key=lambda person: person.match_score)
        if best_person.match_score < self.min_match_score:
            return None

        self._remember(best_person, now)
        return best_person

    def seconds_since_seen(self, now):
        if self.last_seen_time is None:
            return float("inf")
        return now - self.last_seen_time

    def _match_score(self, person, frame_width):
        appearance = histogram_similarity(self.template_histogram, person.torso_histogram)
        jump_px = abs(person.center_x_px - self.last_center_x)
        position = max(0.0, 1.0 - jump_px / (self.max_jump_fraction * frame_width))
        return self.appearance_weight * appearance + (1.0 - self.appearance_weight) * position

    def _remember(self, person, now):
        self.last_center_x = person.center_x_px
        self.last_seen_time = now
        self.last_seen_offset_x = person.offset_x
        if person.torso_histogram is not None and self.template_histogram is not None:
            rate = self.template_update_rate
            self.template_histogram = (1 - rate) * self.template_histogram + rate * person.torso_histogram
