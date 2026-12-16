import numpy as np

FEATURE_VERSION = 1

GESTURE_CLASSES = ["NONE", "OPEN_PALM", "FIST", "V_SIGN"]

WRIST = 0
THUMB_MCP, THUMB_TIP = 2, 4
INDEX_MCP, INDEX_PIP, INDEX_TIP = 5, 6, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP = 9, 10, 12
RING_MCP, RING_PIP, RING_TIP = 13, 14, 16
PINKY_MCP, PINKY_PIP, PINKY_TIP = 17, 18, 20

LONG_FINGERS = [
    ("index", INDEX_PIP, INDEX_TIP),
    ("middle", MIDDLE_PIP, MIDDLE_TIP),
    ("ring", RING_PIP, RING_TIP),
    ("pinky", PINKY_PIP, PINKY_TIP),
]

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]

LANDMARK_COLUMNS = [f"{axis}{index}" for index in range(21) for axis in ("x", "y", "z")]
CSV_COLUMNS = ["label", "distance_m", "hand_side", "session", "timestamp"] + LANDMARK_COLUMNS


def normalize_landmarks(landmarks_xyz, hand_side):
    points = np.asarray(landmarks_xyz, dtype=np.float32).reshape(21, 3).copy()
    points -= points[WRIST]
    palm_length = np.linalg.norm(points[MIDDLE_MCP])
    points /= max(palm_length, 1e-6)
    if hand_side == "left":
        points[:, 0] *= -1.0
    return points


def finger_straightness(points):
    ratios = []
    for _name, middle_joint, tip in LONG_FINGERS:
        wrist_to_tip = np.linalg.norm(points[tip] - points[WRIST])
        wrist_to_joint = np.linalg.norm(points[middle_joint] - points[WRIST])
        ratios.append(wrist_to_tip / max(wrist_to_joint, 1e-6))
    return np.array(ratios, dtype=np.float32)


def thumb_straightness(points):
    tip_distance = np.linalg.norm(points[THUMB_TIP] - points[PINKY_MCP])
    knuckle_distance = np.linalg.norm(points[THUMB_MCP] - points[PINKY_MCP])
    return tip_distance / max(knuckle_distance, 1e-6)


def fingertip_gaps(points):
    tips = [THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]
    return np.array([np.linalg.norm(points[a] - points[b]) for a, b in zip(tips[:-1], tips[1:])], dtype=np.float32)


def hand_features(landmarks_xyz, hand_side):
    points = normalize_landmarks(landmarks_xyz, hand_side)
    coordinates = points[1:].flatten()
    straightness = finger_straightness(points)
    thumb = np.array([thumb_straightness(points)], dtype=np.float32)
    gaps = fingertip_gaps(points)
    return np.concatenate([coordinates, straightness, thumb, gaps]).astype(np.float32)


def classify_with_rules(landmarks_xyz, hand_side, extended_ratio=1.15):
    points = normalize_landmarks(landmarks_xyz, hand_side)
    ratios = finger_straightness(points)
    is_straight = ratios > extended_ratio
    certainty = np.clip(np.abs(ratios - extended_ratio) / 0.2, 0.0, 1.0)
    confidence = float(0.5 + 0.5 * certainty.mean())

    hand_points_up = points[MIDDLE_MCP][1] < -0.5

    index_up, middle_up, ring_up, pinky_up = is_straight
    if all(is_straight) and hand_points_up:
        return "OPEN_PALM", confidence
    if index_up and middle_up and not ring_up and not pinky_up and hand_points_up:
        return "V_SIGN", confidence
    if not any(is_straight):
        return "FIST", confidence
    return "NONE", confidence


_FINGER_GEOMETRY = {
    "index": ((0.30, -0.95), (0.45, 0.28, 0.22), 8),
    "middle": ((0.08, -1.00), (0.50, 0.30, 0.24), 0),
    "ring": ((-0.14, -0.93), (0.46, 0.28, 0.22), -6),
    "pinky": ((-0.33, -0.82), (0.36, 0.22, 0.20), -14),
}
_GESTURE_FINGERS = {
    "OPEN_PALM": ((True, True, True, True), True),
    "FIST": ((False, False, False, False), False),
    "V_SIGN": ((True, True, False, False), False),
}
_NONE_SHAPES = [
    ((True, False, False, False), False),
    ((False, False, False, False), True),
    ((True, True, True, False), False),
    ((False, True, False, False), False),
    ((True, False, False, True), True),
]


def _finger_points(knuckle, lengths, fan_deg, straight, rng):
    if straight:
        flex_angles = rng.normal(5, 6, size=3)
    else:
        flex_angles = rng.normal([85, 95, 60], 10)
    fan = np.radians(fan_deg + rng.normal(0, 4))
    position = np.array([knuckle[0], knuckle[1], 0.0])
    points = []
    total_flex = 0.0
    for length, flex in zip(lengths, flex_angles):
        total_flex += np.radians(flex)
        direction = np.array([np.sin(fan) * np.cos(total_flex), -np.cos(fan) * np.cos(total_flex), -np.sin(total_flex)])
        position = position + length * direction
        points.append(position)
    return points


def make_synthetic_hand(gesture, rng, hand_side="right", scale_px=80.0, center_px=(320.0, 200.0),
                        roll_deg=None, noise=0.03):
    if gesture == "NONE":
        long_fingers, thumb_straight = _NONE_SHAPES[rng.integers(len(_NONE_SHAPES))]
    else:
        long_fingers, thumb_straight = _GESTURE_FINGERS[gesture]

    points = np.zeros((21, 3))
    thumb_direction = np.array([0.8, -0.6, -0.1]) if thumb_straight else np.array([-0.6, -0.5, -0.6])
    thumb_direction /= np.linalg.norm(thumb_direction)
    points[1] = [0.25, -0.25, 0.0]
    points[2] = points[1] + np.array([0.20, -0.25, -0.05])
    points[3] = points[2] + 0.30 * thumb_direction
    points[4] = points[3] + 0.27 * thumb_direction
    for finger_number, (name, straight) in enumerate(zip(["index", "middle", "ring", "pinky"], long_fingers)):
        knuckle, lengths, fan = _FINGER_GEOMETRY[name]
        knuckle_index = 5 + 4 * finger_number
        points[knuckle_index] = [knuckle[0], knuckle[1], 0.0]
        points[knuckle_index + 1:knuckle_index + 4] = _finger_points(knuckle, lengths, fan, straight, rng)

    points += rng.normal(0, noise, size=points.shape)
    points[0] = 0.0
    if roll_deg is None:
        roll_deg = rng.normal(0, 12)
    roll = np.radians(roll_deg)
    rotation = np.array([[np.cos(roll), -np.sin(roll), 0], [np.sin(roll), np.cos(roll), 0], [0, 0, 1]])
    points = points @ rotation.T
    if hand_side == "left":
        points[:, 0] *= -1
    points *= scale_px
    points[:, 0] += center_px[0]
    points[:, 1] += center_px[1]
    return points
