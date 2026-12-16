from collections import Counter, deque
from dataclasses import dataclass


@dataclass
class ConfirmedGesture:
    gesture: str
    confidence: float
    latency_s: float


class GestureSmoother:
    def __init__(self, hold_seconds, min_frames, agreement_ratio, cooldown_seconds, min_confidence,
                 cooldown_exempt_gestures=()):
        self.hold_seconds = hold_seconds
        self.min_frames = min_frames
        self.agreement_ratio = agreement_ratio
        self.cooldown_seconds = cooldown_seconds
        self.min_confidence = min_confidence
        self.cooldown_exempt_gestures = set(cooldown_exempt_gestures)

        self.recent = deque()
        self.candidate = None
        self.candidate_since = 0.0
        self.candidate_frames = 0
        self.candidate_confidence_sum = 0.0
        self.candidate_already_fired = False
        self.last_fire_time = float("-inf")

    @classmethod
    def from_config(cls, config):
        settings = config["gestures"]
        stop_gestures = [gesture for gesture, action in config["gesture_actions"].items() if action == "stop"]
        return cls(settings["hold_seconds"], settings["gesture_min_frames"], settings["agreement_ratio"],
                   settings["cooldown_seconds"], settings["min_confidence"], cooldown_exempt_gestures=stop_gestures)

    def update(self, gesture, confidence, now):
        if confidence < self.min_confidence:
            gesture = "NONE"
        self._add_to_window(gesture, confidence, now)

        winner, share = self._window_winner()
        if winner is None or share < self.agreement_ratio:
            self._reset_candidate()
            return None

        if winner != self.candidate:
            self._start_candidate(winner, now)
        self.candidate_frames += 1 if gesture == winner else 0
        self.candidate_confidence_sum += confidence if gesture == winner else 0.0

        if self._ready_to_fire(now):
            self.candidate_already_fired = True
            self.last_fire_time = now
            return ConfirmedGesture(
                gesture=self.candidate,
                confidence=self.candidate_confidence_sum / max(self.candidate_frames, 1),
                latency_s=now - self.candidate_since,
            )
        return None

    def progress(self, now):
        if self.candidate in (None, "NONE") or self.candidate_already_fired:
            return 0.0
        time_part = (now - self.candidate_since) / max(self.hold_seconds, 1e-6)
        frame_part = self.candidate_frames / max(self.min_frames, 1)
        return max(0.0, min(1.0, time_part, frame_part))

    def reset(self):
        self.recent.clear()
        self._reset_candidate()

    def _add_to_window(self, gesture, confidence, now):
        self.recent.append((now, gesture, confidence))
        while self.recent and self.recent[0][0] < now - self.hold_seconds:
            self.recent.popleft()

    def _window_winner(self):
        if not self.recent:
            return None, 0.0
        counts = Counter(gesture for _time, gesture, _confidence in self.recent)
        winner, count = counts.most_common(1)[0]
        return winner, count / len(self.recent)

    def _start_candidate(self, gesture, now):
        self.candidate = gesture
        first_seen = [time for time, g, _c in self.recent if g == gesture]
        self.candidate_since = first_seen[0] if first_seen else now
        self.candidate_frames = 0
        self.candidate_confidence_sum = 0.0
        self.candidate_already_fired = False

    def _reset_candidate(self):
        self.candidate = None
        self.candidate_frames = 0
        self.candidate_confidence_sum = 0.0
        self.candidate_already_fired = False

    def _ready_to_fire(self, now):
        if self.candidate in (None, "NONE") or self.candidate_already_fired:
            return False
        held_long_enough = now - self.candidate_since >= self.hold_seconds
        enough_frames = self.candidate_frames >= self.min_frames
        cooldown_over = (now - self.last_fire_time >= self.cooldown_seconds
                         or self.candidate in self.cooldown_exempt_gestures)
        return held_long_enough and enough_frames and cooldown_over
