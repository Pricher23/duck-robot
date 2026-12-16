import numpy as np

from collect_gestures import append_rows, load_counts, make_row, remove_last_rows
from gesture_features import hand_features, make_synthetic_hand
from hand_gestures import HandResult, HandROI
from train_gestures import row_landmarks


def fake_hand(rng):
    return HandResult(HandROI("left", 0, 0, 100, 100), make_synthetic_hand("FIST", rng, hand_side="left"), "FIST", 0.9)


def test_rows_are_written_counted_and_undone(tmp_path):
    rng = np.random.default_rng(0)
    path = tmp_path / "gestures.csv"
    append_rows(path, [make_row("FIST", 2.0, fake_hand(rng), "s1") for _ in range(5)])
    append_rows(path, [make_row("V_SIGN", 1.0, fake_hand(rng), "s1") for _ in range(3)])
    assert load_counts(path) == {("FIST", 2.0): 5, ("V_SIGN", 1.0): 3}
    assert remove_last_rows(path, 3) == 3
    assert load_counts(path) == {("FIST", 2.0): 5}


def test_saved_landmarks_give_the_same_features(tmp_path):
    import csv
    rng = np.random.default_rng(1)
    hand = fake_hand(rng)
    path = tmp_path / "gestures.csv"
    append_rows(path, [make_row("FIST", 1.0, hand, "s1")])
    with open(path, newline="") as csv_file:
        row = next(csv.DictReader(csv_file))
    restored = row_landmarks(row)
    assert np.allclose(hand_features(restored, "left"), hand_features(hand.landmarks_px, "left"), atol=1e-3)
