import time
from dataclasses import dataclass, field

from hand_gestures import HandGestureRecognizer
from perf import StageTimes
from person_tracker import PersonTracker, TargetLock, pick_main_person


@dataclass
class VisionResult:
    people: list = field(default_factory=list)
    focus_person: object = None
    hand_results: list = field(default_factory=list)
    frame_gesture: str = "NONE"
    frame_confidence: float = 0.0
    hands_fresh: bool = False


class VisionPipeline:
    def __init__(self, config):
        self.hand_every_n_frames = max(1, int(config["vision"]["hand_every_n_frames"]))
        self.person_tracker = PersonTracker(config)
        self.target_lock = TargetLock(config)
        self.hand_recognizer = HandGestureRecognizer(config)
        self.stage_times = StageTimes()
        self.frame_count = 0
        self._last_hands = ([], "NONE", 0.0)

    def process(self, frame, now):
        self.stage_times.start_frame()
        self.frame_count += 1
        result = VisionResult()
        frame_width = frame.shape[1]

        start = time.perf_counter()
        result.people = self.person_tracker.detect(frame, now)
        self.stage_times.set("pose", _ms_since(start))

        start = time.perf_counter()
        if self.target_lock.is_locked:
            result.focus_person = self.target_lock.find_target(result.people, frame_width, now)
        else:
            result.focus_person = pick_main_person(result.people)
        self.stage_times.set("lock", _ms_since(start))

        run_hands_now = (self.frame_count % self.hand_every_n_frames == 0) or result.focus_person is None
        if run_hands_now:
            start = time.perf_counter()
            hand_results = self.hand_recognizer.find_hands(frame, result.focus_person)
            gesture, confidence = self.hand_recognizer.frame_gesture(hand_results)
            self._last_hands = (hand_results, gesture, confidence)
            result.hands_fresh = True
            hands_total_ms = _ms_since(start)
            recognizer = self.hand_recognizer
            self.stage_times.set("hands", hands_total_ms - recognizer.last_classify_ms - recognizer.last_classic_ms)
            self.stage_times.set("classify", recognizer.last_classify_ms)
            self.stage_times.set("classic", recognizer.last_classic_ms)
        else:
            self.stage_times.set("hands", 0.0)
            self.stage_times.set("classify", 0.0)
            self.stage_times.set("classic", 0.0)
        result.hand_results, result.frame_gesture, result.frame_confidence = self._last_hands
        return result

    def lock_on(self, person, now):
        self.target_lock.lock(person, now)

    def unlock(self):
        self.target_lock.unlock()

    def close(self):
        self.person_tracker.close()
        self.hand_recognizer.close()


def _ms_since(start):
    return (time.perf_counter() - start) * 1000.0
