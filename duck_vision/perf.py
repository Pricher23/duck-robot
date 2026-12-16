import time
from collections import deque


class StageTimes:
    def __init__(self, smoothing=0.1):
        self.smoothing = smoothing
        self.current = {}
        self.average = {}

    def set(self, stage, milliseconds):
        self.current[stage] = milliseconds
        previous = self.average.get(stage, milliseconds)
        self.average[stage] = previous + self.smoothing * (milliseconds - previous)

    def start_frame(self):
        self.current = {}


class FpsMonitor:
    def __init__(self, target_fps, warning_interval_seconds=20, window=30):
        self.target_fps = target_fps
        self.warning_interval_seconds = warning_interval_seconds
        self.frame_times = deque(maxlen=window)
        self.slow_since = None
        self.last_warning_time = 0.0

    def tick(self, now=None):
        self.frame_times.append(time.perf_counter() if now is None else now)

    @property
    def fps(self):
        if len(self.frame_times) < 2:
            return 0.0
        elapsed = self.frame_times[-1] - self.frame_times[0]
        return (len(self.frame_times) - 1) / elapsed if elapsed > 0 else 0.0

    def check_and_advise(self, config, now):
        if len(self.frame_times) < self.frame_times.maxlen:
            return
        if self.fps >= self.target_fps:
            self.slow_since = None
            return
        if self.slow_since is None:
            self.slow_since = now
        too_slow_for_a_while = now - self.slow_since > 5.0
        warned_recently = now - self.last_warning_time < self.warning_interval_seconds
        if too_slow_for_a_while and not warned_recently:
            self.last_warning_time = now
            print(slow_fps_advice(config, self.fps, self.target_fps))


def slow_fps_advice(config, fps, target_fps):
    vision = config["vision"]
    tips = [f"[perf] FPS {fps:.1f} is below the target {target_fps} for profile '{config['profile']}'. Try (config.yaml):"]
    if vision["num_poses"] > 1:
        tips.append("   - vision.num_poses: 1               (only one person is searched)")
    if vision["hand_every_n_frames"] < 3:
        tips.append(f"   - vision.hand_every_n_frames: {vision['hand_every_n_frames'] + 1}      (run the hand model less often)")
    if vision["process_width"] > 256:
        tips.append("   - vision.process_width/height: 256 x 192")
    if config["display"]["show_window"]:
        tips.append("   - display.show_window: false        (drawing a window costs time, use the web stream)")
    if config["display"]["stream_max_fps"] > 10:
        tips.append("   - display.stream_max_fps: 8")
    tips.append("   - or use remote mode (the laptop does the vision) - see README")
    return "\n".join(tips)
