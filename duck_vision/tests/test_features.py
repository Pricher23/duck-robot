from collections import Counter

import numpy as np
import pytest

from gesture_features import GESTURE_CLASSES, classify_with_rules, hand_features, make_synthetic_hand
from hand_gestures import HandResult, HandROI, combine_hands, compute_hand_rois
from person_tracker import LEFT_ELBOW, LEFT_SHOULDER, LEFT_WRIST, RIGHT_ELBOW, RIGHT_SHOULDER, RIGHT_WRIST, Person


@pytest.mark.parametrize("gesture", ["OPEN_PALM", "FIST", "V_SIGN"])
def test_rules_recognise_clear_gestures(gesture):
    rng = np.random.default_rng(1)
    predictions = [classify_with_rules(make_synthetic_hand(gesture, rng, hand_side=side), side)[0]
                   for side in ("left", "right") for _ in range(50)]
    assert Counter(predictions)[gesture] >= 95


def test_hand_pointing_down_is_not_a_stop_sign():
    rng = np.random.default_rng(2)
    hand = make_synthetic_hand("OPEN_PALM", rng, roll_deg=180)
    assert classify_with_rules(hand, "right")[0] != "OPEN_PALM"


def test_features_ignore_position_size_and_hand_side():
    rng = np.random.default_rng(3)
    hand = make_synthetic_hand("V_SIGN", rng, roll_deg=0, noise=0.0)
    moved_and_smaller = (hand - hand[0]) * 0.4 + np.array([100.0, 50.0, 0.0])
    mirrored = hand.copy()
    mirrored[:, 0] = -mirrored[:, 0]
    reference = hand_features(hand, "right")
    assert np.allclose(reference, hand_features(moved_and_smaller, "right"), atol=1e-4)
    assert np.allclose(reference, hand_features(mirrored, "left"), atol=1e-4)
    assert reference.shape == (69,)


def test_gesture_classes_contain_background():
    assert "NONE" in GESTURE_CLASSES


def person_with_arms(left_wrist, right_wrist, left_elbow, right_elbow, shoulder_width=100.0):
    landmarks = np.zeros((33, 2), dtype=np.float32)
    visibility = np.ones(33, dtype=np.float32)
    landmarks[LEFT_SHOULDER] = (370, 200)
    landmarks[RIGHT_SHOULDER] = (370 - shoulder_width, 200)
    landmarks[LEFT_WRIST], landmarks[RIGHT_WRIST] = left_wrist, right_wrist
    landmarks[LEFT_ELBOW], landmarks[RIGHT_ELBOW] = left_elbow, right_elbow
    return Person(landmarks, visibility, 320, 250, 0.0, shoulder_width, 0.3, 2.0, (0, 0, 640, 480))


def test_roi_only_for_raised_hands(config):
    settings = config["hands"]
    person = person_with_arms(left_wrist=(400, 120), left_elbow=(400, 200),
                              right_wrist=(250, 320), right_elbow=(250, 260))
    rois = compute_hand_rois(person, 640, 480, settings, 0.5)
    assert [roi.hand_side for roi in rois] == ["left"]
    roi = rois[0]
    assert roi.size == pytest.approx(settings["hand_roi_scale"] * 100, abs=2)
    assert roi.y1 < 120


def test_roi_scales_with_shoulder_width(config):
    settings = config["hands"]
    near = person_with_arms((400, 120), (250, 120), (400, 200), (250, 200), shoulder_width=150)
    far = person_with_arms((400, 120), (250, 120), (400, 200), (250, 200), shoulder_width=60)
    assert compute_hand_rois(near, 640, 480, settings, 0.5)[0].size > compute_hand_rois(far, 640, 480, settings, 0.5)[0].size


def test_combine_hands_prefers_confident_real_gesture():
    roi = HandROI("left", 0, 0, 10, 10)
    landmarks = np.zeros((21, 3))
    hands = [HandResult(roi, landmarks, "NONE", 0.95), HandResult(roi, landmarks, "V_SIGN", 0.8)]
    assert combine_hands(hands, 0.6, False) == ("V_SIGN", 0.8)
    both = [HandResult(roi, landmarks, "FIST", 0.9), HandResult(roi, landmarks, "FIST", 0.8)]
    assert combine_hands(both, 0.6, True) == ("BOTH_FIST", 0.8)
    assert combine_hands(both, 0.6, False)[0] == "FIST"
