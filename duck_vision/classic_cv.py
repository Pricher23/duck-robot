import time
from dataclasses import dataclass, field

import cv2
import numpy as np

WRIST = 0
PALM_POINTS = [0, 1, 5, 9, 13, 17]
MIDDLE_FINGER_BASE = 9


@dataclass
class ClassicHandResult:
    gesture: str = "NONE"
    confidence: float = 0.0
    finger_count: int = 0
    skin_model: str = "otsu"
    descriptors: dict = field(default_factory=dict)
    crop: np.ndarray = None
    mask_raw: np.ndarray = None
    mask_clean: np.ndarray = None
    contour: np.ndarray = None
    hull_points: np.ndarray = None
    defect_points: list = field(default_factory=list)
    milliseconds: float = 0.0


class ClassicHandAnalyzer:
    def __init__(self, config):
        settings = config["classic_cv"]
        self.work_size = int(settings["work_size_px"])
        self.blur_kernel = int(settings["blur_kernel"]) | 1
        self.seed_k = float(settings["skin_seed_std_factor"])
        self.seed_min_halfwidth = float(settings["skin_seed_min_halfwidth"])
        self.open_kernel = _ellipse(int(settings["open_kernel"]))
        self.close_kernel = _ellipse(int(settings["close_kernel"]))
        self.min_area_fraction = float(settings["min_hand_area_fraction"])
        self.defect_min_depth = float(settings["defect_min_depth_fraction"])
        self.defect_max_angle = float(settings["defect_max_angle_deg"])
        self.fist_min_solidity = float(settings["fist_min_solidity"])
        self.cut_below_wrist = bool(settings["cut_below_wrist"])

    def analyze(self, frame_bgr, roi, landmarks_px=None):
        start = time.perf_counter()
        result = ClassicHandResult()
        crop = frame_bgr[roi.y1:roi.y2, roi.x1:roi.x2]
        if crop.size == 0:
            return result
        scale_x = self.work_size / crop.shape[1]
        scale_y = self.work_size / crop.shape[0]
        crop = cv2.resize(crop, (self.work_size, self.work_size), interpolation=cv2.INTER_LINEAR)
        result.crop = crop

        landmarks_crop = None
        if landmarks_px is not None:
            landmarks_crop = np.column_stack([(landmarks_px[:, 0] - roi.x1) * scale_x,
                                              (landmarks_px[:, 1] - roi.y1) * scale_y])

        blurred = cv2.GaussianBlur(crop, (self.blur_kernel, self.blur_kernel), 0)

        ycrcb = cv2.cvtColor(blurred, cv2.COLOR_BGR2YCrCb)

        mask, result.skin_model = self._skin_mask(ycrcb, landmarks_crop)
        result.mask_raw = mask.copy()

        if self.cut_below_wrist and landmarks_crop is not None:
            mask = _cut_behind_wrist(mask, landmarks_crop)

        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.open_kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.close_kernel)

        mask = self._keep_hand_component(mask, landmarks_crop)
        result.mask_clean = mask
        if mask is None or cv2.countNonZero(mask) < self.min_area_fraction * mask.size:
            result.milliseconds = (time.perf_counter() - start) * 1000
            return result

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        contour = max(contours, key=cv2.contourArea)
        result.contour = contour
        result.descriptors = shape_descriptors(contour)

        hull_indices = cv2.convexHull(contour, returnPoints=False)
        result.hull_points = cv2.convexHull(contour)
        result.defect_points = self._finger_valleys(contour, hull_indices)
        valleys = len(result.defect_points)
        result.finger_count = valleys + 1 if valleys > 0 else (0 if result.descriptors["solidity"] >= self.fist_min_solidity else 1)

        result.gesture, result.confidence = self._decide(valleys, result.descriptors)
        result.milliseconds = (time.perf_counter() - start) * 1000
        return result

    def _skin_mask(self, ycrcb, landmarks_crop):
        cr = ycrcb[:, :, 1]
        cb = ycrcb[:, :, 2]
        if landmarks_crop is not None:
            samples = self._palm_samples(ycrcb, landmarks_crop)
            if len(samples) >= 20:
                mean = samples.mean(axis=0)
                half = np.maximum(self.seed_k * samples.std(axis=0), self.seed_min_halfwidth)
                low = np.clip(mean - half, 0, 255).astype(np.uint8)
                high = np.clip(mean + half, 0, 255).astype(np.uint8)
                mask = cv2.inRange(ycrcb[:, :, 1:3], low, high)
                return mask, "seeded"
        _, mask = cv2.threshold(cr, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        mask = cv2.bitwise_and(mask, cv2.inRange(cb, 77, 135))
        return mask, "otsu"

    @staticmethod
    def _palm_samples(ycrcb, landmarks_crop):
        height, width = ycrcb.shape[:2]
        points = [landmarks_crop[i] for i in PALM_POINTS]
        palm_center = np.mean(points, axis=0)
        points += [(p + palm_center) / 2 for p in points] + [palm_center]
        samples = []
        for x, y in points:
            x, y = int(round(x)), int(round(y))
            x1, x2, y1, y2 = max(0, x - 2), min(width, x + 3), max(0, y - 2), min(height, y + 3)
            if x2 > x1 and y2 > y1:
                samples.append(ycrcb[y1:y2, x1:x2, 1:3].reshape(-1, 2))
        return np.concatenate(samples).astype(np.float32) if samples else np.empty((0, 2), np.float32)

    def _keep_hand_component(self, mask, landmarks_crop):
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if count <= 1:
            return None
        chosen = None
        if landmarks_crop is not None:
            cx, cy = np.mean([landmarks_crop[i] for i in PALM_POINTS], axis=0)
            cx, cy = int(np.clip(cx, 0, mask.shape[1] - 1)), int(np.clip(cy, 0, mask.shape[0] - 1))
            if labels[cy, cx] > 0:
                chosen = labels[cy, cx]
        if chosen is None:
            chosen = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        return np.where(labels == chosen, 255, 0).astype(np.uint8)

    def _finger_valleys(self, contour, hull_indices):
        if hull_indices is None or len(hull_indices) < 4 or len(contour) < 10:
            return []
        try:
            defects = cv2.convexityDefects(contour, hull_indices)
        except cv2.error:
            return []
        if defects is None:
            return []
        x, y, w, h = cv2.boundingRect(contour)
        min_depth = self.defect_min_depth * max(w, h)
        valleys = []
        for start_index, end_index, far_index, depth_fixed in defects.reshape(-1, 4):
            depth = depth_fixed / 256.0
            if depth < min_depth:
                continue
            points = contour.reshape(-1, 2)
            start, end, far = points[start_index], points[end_index], points[far_index]
            angle = _angle_deg(start, far, end)
            if angle <= self.defect_max_angle:
                valleys.append((_int_point(start), _int_point(end), _int_point(far)))
        return valleys

    def _decide(self, valleys, descriptors):
        solidity = descriptors["solidity"]
        if valleys >= 3:
            return "OPEN_PALM", min(1.0, 0.6 + 0.1 * valleys)
        if valleys == 1:
            return "V_SIGN", 0.75
        if valleys == 0 and solidity >= self.fist_min_solidity:
            return "FIST", float(np.clip(0.5 + (solidity - self.fist_min_solidity) * 3, 0.5, 0.95))
        return "NONE", 0.5


def shape_descriptors(contour):
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    hull_area = cv2.contourArea(cv2.convexHull(contour))
    x, y, w, h = cv2.boundingRect(contour)
    hu = cv2.HuMoments(cv2.moments(contour)).flatten()
    hu_log = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)
    return {
        "area_px": float(area),
        "circularity": float(4 * np.pi * area / (perimeter ** 2)) if perimeter > 0 else 0.0,
        "solidity": float(area / hull_area) if hull_area > 0 else 0.0,
        "extent": float(area / (w * h)) if w * h > 0 else 0.0,
        "aspect_ratio": float(w / h) if h > 0 else 0.0,
        "hu": [float(v) for v in hu_log],
    }


def draw_classic_panel(result, tile_px=96, title="classic CV"):
    tiles = []
    labels = ["crop", f"skin ({result.skin_model})", "morphology", f"{result.finger_count} fingers"]
    blank = np.zeros((tile_px, tile_px, 3), np.uint8)
    tiles.append(_tile(result.crop, tile_px) if result.crop is not None else blank.copy())
    tiles.append(_tile(_gray_to_bgr(result.mask_raw), tile_px) if result.mask_raw is not None else blank.copy())
    tiles.append(_tile(_gray_to_bgr(result.mask_clean), tile_px) if result.mask_clean is not None else blank.copy())
    tiles.append(_tile(draw_shape_analysis(result), tile_px) if result.crop is not None else blank.copy())
    for tile, label in zip(tiles, labels):
        cv2.rectangle(tile, (0, 0), (tile_px - 1, 13), (0, 0, 0), -1)
        cv2.putText(tile, label, (2, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 255, 255), 1, cv2.LINE_AA)
    strip = np.hstack(tiles)
    header = np.zeros((16, strip.shape[1], 3), np.uint8)
    text = f"{title}: {result.gesture} ({result.confidence:.2f})  {result.milliseconds:.1f} ms"
    if result.descriptors:
        text += f"  sol {result.descriptors['solidity']:.2f} circ {result.descriptors['circularity']:.2f}"
    cv2.putText(header, text, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 220, 255), 1, cv2.LINE_AA)
    return np.vstack([header, strip])


def draw_shape_analysis(result):
    image = result.crop.copy() if result.crop is not None else None
    if image is None or result.contour is None:
        return image
    cv2.drawContours(image, [result.contour], -1, (0, 255, 0), 1)
    if result.hull_points is not None:
        cv2.drawContours(image, [result.hull_points], -1, (255, 160, 0), 1)
    for start, end, far in result.defect_points:
        cv2.line(image, start, far, (0, 0, 255), 1)
        cv2.line(image, end, far, (0, 0, 255), 1)
        cv2.circle(image, far, 4, (0, 0, 255), -1)
    return image


def _tile(image, size):
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_NEAREST)


def _gray_to_bgr(mask):
    return cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR) if mask is not None else None


def _int_point(point):
    return int(point[0]), int(point[1])


def _ellipse(size):
    size = max(1, size)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def _angle_deg(a, b, c):
    v1 = np.asarray(a, float) - np.asarray(b, float)
    v2 = np.asarray(c, float) - np.asarray(b, float)
    cosine = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def _cut_behind_wrist(mask, landmarks_crop):
    wrist = landmarks_crop[WRIST]
    direction = landmarks_crop[MIDDLE_FINGER_BASE] - wrist
    length = np.linalg.norm(direction)
    if length < 1e-3:
        return mask
    direction = direction / length
    height, width = mask.shape
    ys, xs = np.mgrid[0:height, 0:width]
    along = (xs - wrist[0]) * direction[0] + (ys - wrist[1]) * direction[1]
    keep = along > -0.15 * length
    return np.where(keep, mask, 0).astype(np.uint8)
