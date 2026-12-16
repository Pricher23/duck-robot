from smoothing import GestureSmoother

FRAME = 1 / 30


def make_smoother(**changes):
    settings = dict(hold_seconds=0.4, min_frames=5, agreement_ratio=0.7, cooldown_seconds=1.0,
                    min_confidence=0.6, cooldown_exempt_gestures=["OPEN_PALM"])
    settings.update(changes)
    return GestureSmoother(**settings)


def feed(smoother, gesture, seconds, start_time, confidence=0.9):
    confirmations = []
    time = start_time
    for _ in range(int(round(seconds / FRAME))):
        result = smoother.update(gesture, confidence, time)
        if result is not None:
            confirmations.append(result)
        time += FRAME
    return confirmations, time


def test_gesture_is_confirmed_after_hold_time():
    smoother = make_smoother()
    confirmations, _ = feed(smoother, "V_SIGN", 0.6, start_time=0.0)
    assert [c.gesture for c in confirmations] == ["V_SIGN"]
    assert 0.39 <= confirmations[0].latency_s <= 0.5


def test_short_gesture_is_ignored():
    smoother = make_smoother()
    confirmations, _ = feed(smoother, "V_SIGN", 0.25, start_time=0.0)
    assert confirmations == []


def test_low_confidence_counts_as_none():
    smoother = make_smoother()
    confirmations, _ = feed(smoother, "V_SIGN", 1.0, start_time=0.0, confidence=0.4)
    assert confirmations == []


def test_one_flickering_frame_is_tolerated():
    smoother = make_smoother()
    time, confirmations = 0.0, []
    for frame_number in range(20):
        gesture = "FIST" if frame_number == 6 else "V_SIGN"
        result = smoother.update(gesture, 0.9, time)
        if result:
            confirmations.append(result.gesture)
        time += FRAME
    assert confirmations == ["V_SIGN"]


def test_held_gesture_fires_only_once_until_released():
    smoother = make_smoother(cooldown_seconds=0.0)
    first, time = feed(smoother, "FIST", 2.0, start_time=0.0)
    assert len(first) == 1
    _, time = feed(smoother, "NONE", 0.5, start_time=time)
    second, _ = feed(smoother, "FIST", 0.6, start_time=time)
    assert len(second) == 1


def test_cooldown_blocks_new_gesture_but_not_stop():
    smoother = make_smoother(cooldown_seconds=5.0)
    feed(smoother, "V_SIGN", 0.6, start_time=0.0)
    blocked, time = feed(smoother, "FIST", 0.6, start_time=0.7)
    assert blocked == []
    stop, _ = feed(smoother, "OPEN_PALM", 0.6, start_time=time)
    assert [c.gesture for c in stop] == ["OPEN_PALM"]


def test_slow_device_with_few_frames_still_confirms():
    smoother = make_smoother(hold_seconds=0.3, min_frames=2)
    time, confirmations = 0.0, []
    for _ in range(4):
        result = smoother.update("V_SIGN", 0.9, time)
        if result:
            confirmations.append(result)
        time += 0.375
    assert len(confirmations) == 1
    assert confirmations[0].latency_s < 0.8


def test_progress_bar_goes_from_zero_to_one():
    smoother = make_smoother()
    smoother.update("FIST", 0.9, 0.0)
    assert smoother.progress(0.0) < 0.3
    feed(smoother, "FIST", 0.3, start_time=FRAME)
    assert 0.5 < smoother.progress(0.3) <= 1.0
