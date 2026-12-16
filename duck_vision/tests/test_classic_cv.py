from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from classic_cv import ClassicHandAnalyzer, draw_classic_panel, shape_descriptors

SKIN_BGR = (120, 160, 215)
FINGER_ANGLES = {0: [], 2: [105, 75], 5: [150, 120, 95, 72, 45]}


def drawn_hand(fingers, size=200):
    image = np.full((size, size, 3), (90, 60, 40), np.uint8)
    cv2.circle(image, (100, 130), 45, SKIN_BGR, -1)
    cv2.rectangle(image, (80, 165), (120, 200), SKIN_BGR, -1)
    for angle in FINGER_ANGLES[fingers]:
        radians = np.radians(angle)
        start = (100 + int(40 * np.cos(radians)), 130 - int(40 * np.sin(radians)))
        end = (100 + int(95 * np.cos(radians)), 130 - int(95 * np.sin(radians)))
        cv2.line(image, start, end, SKIN_BGR, 18)
    return image


ROI = SimpleNamespace(x1=0, y1=0, x2=200, y2=200)


@pytest.mark.parametrize("fingers, expected", [(0, "FIST"), (2, "V_SIGN"), (5, "OPEN_PALM")])
def test_classic_pipeline_counts_fingers(config, fingers, expected):
    result = ClassicHandAnalyzer(config).analyze(drawn_hand(fingers), ROI)
    assert result.gesture == expected
    assert result.finger_count == fingers
    assert result.skin_model == "otsu"
    assert result.mask_clean is not None and result.contour is not None


def test_skin_model_is_seeded_from_palm_landmarks(config):
    landmarks = np.zeros((21, 3), np.float32)
    landmarks[:, :2] = (100, 130)
    landmarks[0, :2] = (100, 170)
    landmarks[9, :2] = (100, 100)
    result = ClassicHandAnalyzer(config).analyze(drawn_hand(2), ROI, landmarks)
    assert result.skin_model == "seeded"
    assert result.gesture == "V_SIGN"


def test_empty_crop_gives_no_hand(config):
    background = np.full((200, 200, 3), (90, 60, 40), np.uint8)
    result = ClassicHandAnalyzer(config).analyze(background, ROI)
    assert result.gesture == "NONE"


def test_descriptors_of_a_circle():
    mask = np.zeros((200, 200), np.uint8)
    cv2.circle(mask, (100, 100), 60, 255, -1)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    descriptors = shape_descriptors(contours[0])
    assert descriptors["circularity"] > 0.85
    assert descriptors["solidity"] > 0.97
    assert len(descriptors["hu"]) == 7


def test_panel_draws_without_errors(config):
    result = ClassicHandAnalyzer(config).analyze(drawn_hand(5), ROI)
    panel = draw_classic_panel(result, tile_px=64)
    assert panel.shape[1] == 4 * 64
