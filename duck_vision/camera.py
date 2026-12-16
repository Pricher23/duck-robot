import platform
import threading
import time

import cv2


class Camera:
    def __init__(self, source, width=640, height=480, fps=30, use_mjpg=True,
                 backend="auto", loop_video_file=True, flip_horizontal=False, reconnect_seconds=0):
        self.source = source
        self.width = width
        self.height = height
        self.fps = fps
        self.use_mjpg = use_mjpg
        self.backend = backend
        self.loop_video_file = loop_video_file
        self.flip_horizontal = flip_horizontal
        self.reconnect_seconds = reconnect_seconds

        self.is_video_file = isinstance(source, str) and not source.lower().startswith(("http", "rtsp", "udp", "tcp"))
        self.capture = None

        self._lock = threading.Lock()
        self._latest_frame = None
        self._latest_frame_id = 0
        self._latest_capture_time = 0.0
        self._new_frame_event = threading.Event()

        self.last_read_ms = 0.0
        self.frames_dropped = 0
        self._last_consumed_id = 0
        self._running = False
        self._thread = None

    def start(self):
        self.capture = self._open_capture()
        if not self.capture.isOpened():
            raise RuntimeError(f"Could not open camera source {self.source!r}. "
                               "Check the USB cable / camera index / file path / stream URL.")
        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, name="camera", daemon=True)
        self._thread.start()
        return self

    def release(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self.capture is not None:
            self.capture.release()

    def wait_for_new_frame(self, timeout=1.0):
        if not self._new_frame_event.wait(timeout):
            return None, 0, 0.0
        with self._lock:
            self._new_frame_event.clear()
            frame = self._latest_frame
            frame_id = self._latest_frame_id
            capture_time = self._latest_capture_time
        if self._last_consumed_id and frame_id > self._last_consumed_id + 1:
            self.frames_dropped += frame_id - self._last_consumed_id - 1
        self._last_consumed_id = frame_id
        return frame, frame_id, capture_time

    def is_running(self):
        return self._running and self._thread is not None and self._thread.is_alive()

    def _open_capture(self):
        if isinstance(self.source, int):
            capture = cv2.VideoCapture(self.source, self._backend_id())
            if not capture.isOpened():
                capture = cv2.VideoCapture(self.source)
            if self.use_mjpg:
                capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            capture.set(cv2.CAP_PROP_FPS, self.fps)
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return capture
        return cv2.VideoCapture(self.source)

    def _backend_id(self):
        names = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "v4l2": cv2.CAP_V4L2, "any": cv2.CAP_ANY}
        if self.backend in names:
            return names[self.backend]
        return cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_V4L2

    def _capture_loop(self):
        file_fps = self.capture.get(cv2.CAP_PROP_FPS) if self.is_video_file else 0
        file_frame_period = 1.0 / file_fps if file_fps and file_fps > 0 else 1.0 / 30
        next_file_frame_time = time.perf_counter()
        failures_in_a_row = 0

        while self._running:
            if self.is_video_file:
                sleep_time = next_file_frame_time - time.perf_counter()
                if sleep_time > 0:
                    time.sleep(sleep_time)
                next_file_frame_time += file_frame_period

            read_start = time.perf_counter()
            ok, frame = self.capture.read()
            read_ms = (time.perf_counter() - read_start) * 1000.0

            if not ok or frame is None:
                if self.is_video_file and self.loop_video_file:
                    self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                failures_in_a_row += 1
                if failures_in_a_row > 50 or self.is_video_file:
                    if self._try_to_reconnect():
                        failures_in_a_row = 0
                        continue
                    print("[camera] no more frames - camera disconnected or video ended")
                    self._running = False
                    break
                time.sleep(0.02)
                continue
            failures_in_a_row = 0

            if self.flip_horizontal:
                frame = cv2.flip(frame, 1)
            if frame.shape[1] != self.width or frame.shape[0] != self.height:
                frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)

            with self._lock:
                self._latest_frame = frame
                self._latest_frame_id += 1
                self._latest_capture_time = time.perf_counter()
                self.last_read_ms = read_ms
            self._new_frame_event.set()


    def _try_to_reconnect(self):
        if self.is_video_file or not isinstance(self.source, int) or self.reconnect_seconds <= 0:
            return False
        print(f"[camera] camera lost - trying to reopen it for {self.reconnect_seconds} s ...")
        self.capture.release()
        deadline = time.perf_counter() + self.reconnect_seconds
        while self._running and time.perf_counter() < deadline:
            time.sleep(1.0)
            capture = self._open_capture()
            if capture.isOpened() and capture.read()[0]:
                self.capture = capture
                print("[camera] camera is back")
                return True
            capture.release()
        return False


def open_camera_from_config(config):
    camera_settings = config["camera"]
    camera = Camera(
        source=camera_settings["source"],
        width=camera_settings["capture_width"],
        height=camera_settings["capture_height"],
        fps=camera_settings["capture_fps"],
        use_mjpg=camera_settings["use_mjpg"],
        backend=camera_settings["backend"],
        loop_video_file=camera_settings["loop_video_file"],
        flip_horizontal=camera_settings["flip_horizontal"],
        reconnect_seconds=camera_settings.get("reconnect_seconds", 0),
    )
    return camera.start()
