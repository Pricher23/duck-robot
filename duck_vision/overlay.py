import queue
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from classic_cv import draw_classic_panel
from gesture_features import HAND_CONNECTIONS
from person_tracker import POSE_CONNECTIONS

GREEN = (60, 220, 60)
YELLOW = (0, 220, 255)
RED = (40, 40, 230)
CYAN = (230, 200, 0)
GREY = (150, 150, 150)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
ORANGE = (0, 140, 255)
STATE_COLOURS = {"IDLE": GREY, "FOLLOW": GREEN, "STAY": YELLOW, "STOP": RED, "SEARCH": ORANGE}
SHORTCUTS = "R rec | Space E-STOP | Q/Esc quit | W/S fwd/back  A/D strafe  Z/C rotate"


@dataclass
class OverlayInfo:
    state: str = "IDLE"
    state_reason: str = ""
    people: list = field(default_factory=list)
    focus_person: object = None
    target_locked: bool = False
    hand_results: list = field(default_factory=list)
    frame_gesture: str = "NONE"
    frame_confidence: float = 0.0
    hold_progress: float = 0.0
    hold_candidate: str = None
    last_confirmed: str = ""
    control: object = None
    drive_line: str = ""
    neck_line: str = ""
    robot_connected: bool = False
    robot_name: str = ""
    distance_cm: float = None
    fps: float = 0.0
    stage_ms: dict = field(default_factory=dict)
    frame_latency_ms: float = 0.0
    gesture_latency_s: float = None
    emergency_stop: bool = False
    recording: bool = False
    classifier_mode: str = ""
    manual_drive: bool = False
    speed_scale: float = 1.0
    neck_deadband: float = 0.0
    show_classic_panel: bool = False


def draw_overlay(frame, info, draw_skeleton=True):
    height, width = frame.shape[:2]
    _draw_center_guides(frame, info.neck_deadband)

    for person in info.people:
        is_focus = person is info.focus_person
        colour = (GREEN if info.target_locked else YELLOW) if is_focus else GREY
        if draw_skeleton:
            _draw_skeleton(frame, person, colour)
        if is_focus:
            x1, y1, x2, y2 = person.bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
            label = f"{'TARGET' if info.target_locked else 'closest'} ~{person.distance_m:.1f} m"
            if info.target_locked:
                label += f"  match {person.match_score:.2f}"
            _text(frame, label, (x1, max(15, y1 - 8)), colour, 0.5)
            cv2.circle(frame, (int(person.center_x_px), int(person.center_y_px)), 5, colour, -1)

    for hand in info.hand_results:
        _draw_hand(frame, hand)
    if info.show_classic_panel:
        _draw_classic_panel(frame, info.hand_results, height)

    _draw_status_panel(frame, info)
    _draw_performance_panel(frame, info, width)
    _draw_command_panel(frame, info, height)

    if info.emergency_stop:
        cv2.rectangle(frame, (0, height // 2 - 30), (width, height // 2 + 30), RED, -1)
        _text(frame, "EMERGENCY STOP - press Space to release", (20, height // 2 + 8), WHITE, 0.7, 2)
    if info.recording:
        cv2.circle(frame, (width - 20, 20), 8, RED, -1)
        _text(frame, "REC", (width - 60, 26), RED, 0.5)
    return frame


def _draw_center_guides(frame, deadband):
    height, width = frame.shape[:2]
    center_x = width // 2
    cv2.line(frame, (center_x, 0), (center_x, height), (90, 90, 90), 1)
    band = int(deadband * width / 2)
    for x in (center_x - band, center_x + band):
        cv2.line(frame, (x, height // 2 - 20), (x, height // 2 + 20), (90, 90, 90), 1)


def _draw_skeleton(frame, person, colour):
    for start, end in POSE_CONNECTIONS:
        if person.visibility[start] > 0.5 and person.visibility[end] > 0.5:
            p1 = tuple(int(v) for v in person.landmarks_px[start])
            p2 = tuple(int(v) for v in person.landmarks_px[end])
            cv2.line(frame, p1, p2, colour, 2)


def _draw_hand(frame, hand):
    roi = hand.roi
    found = hand.landmarks_px is not None
    cv2.rectangle(frame, (roi.x1, roi.y1), (roi.x2, roi.y2), CYAN if hand.found else GREY, 1)
    if hand.classic is not None and hand.classic.mask_clean is not None:
        _text(frame, f"classic: {hand.classic.gesture} ({hand.classic.finger_count} fingers)",
              (roi.x1, roi.y2 + 30), YELLOW, 0.4)
    if not found:
        label = f"{hand.gesture} {hand.confidence:.2f}" if hand.decided_by_classic else f"{roi.hand_side}: no hand"
        _text(frame, label, (roi.x1, roi.y2 + 14), GREEN if hand.decided_by_classic else GREY, 0.4)
        return
    points = hand.landmarks_px[:, :2].astype(int)
    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, tuple(points[start]), tuple(points[end]), CYAN, 1)
    for point in points:
        cv2.circle(frame, tuple(point), 2, WHITE, -1)
    colour = GREEN if hand.gesture != "NONE" else GREY
    _text(frame, f"{hand.gesture} {hand.confidence:.2f}", (roi.x1, roi.y2 + 14), colour, 0.45)


def _draw_classic_panel(frame, hand_results, height):
    analysed = [hand.classic for hand in hand_results if hand.classic is not None and hand.classic.crop is not None]
    if not analysed:
        return
    tile = max(48, min(96, frame.shape[1] // 9))
    strip = draw_classic_panel(analysed[0], tile_px=tile)
    strip_height, strip_width = strip.shape[:2]
    y2 = height - 66
    y1 = y2 - strip_height
    if y1 < 120 or strip_width > frame.shape[1]:
        return
    frame[y1:y2, 0:strip_width] = strip


def _draw_status_panel(frame, info):
    _panel(frame, 0, 0, 300, 112)
    colour = STATE_COLOURS.get(info.state, WHITE)
    _text(frame, info.state, (8, 30), colour, 0.9, 2)
    _text(frame, info.state_reason[:34], (110, 28), WHITE, 0.4)
    _text(frame, f"gesture: {info.frame_gesture} ({info.frame_confidence:.2f})", (8, 52), WHITE, 0.45)
    cv2.rectangle(frame, (8, 60), (208, 70), GREY, 1)
    cv2.rectangle(frame, (8, 60), (8 + int(200 * info.hold_progress), 70), GREEN, -1)
    if info.hold_candidate and info.hold_candidate != "NONE":
        _text(frame, info.hold_candidate, (214, 70), GREEN, 0.4)
    latency = f" ({info.gesture_latency_s * 1000:.0f} ms)" if info.gesture_latency_s is not None else ""
    _text(frame, f"last: {info.last_confirmed}{latency}", (8, 88), WHITE, 0.42)
    _text(frame, f"classifier: {info.classifier_mode}  speed x{info.speed_scale:.2f}", (8, 106), GREY, 0.38)


def _draw_performance_panel(frame, info, width):
    lines = [f"FPS {info.fps:4.1f}   latency {info.frame_latency_ms:3.0f} ms"]
    lines += [f"{name:<9}{ms:6.1f} ms" for name, ms in info.stage_ms.items()]
    panel_width = 190
    _panel(frame, width - panel_width, 34, width, 34 + 16 * len(lines) + 6)
    for row, line in enumerate(lines):
        _text(frame, line, (width - panel_width + 6, 50 + 16 * row), WHITE, 0.4)


def _draw_command_panel(frame, info, height):
    width = frame.shape[1]
    _panel(frame, 0, height - 62, width, height)
    link_colour = GREEN if info.robot_connected else RED
    link_text = f"{info.robot_name}: {'connected' if info.robot_connected else 'NOT CONNECTED'}"
    _text(frame, link_text, (8, height - 46), link_colour, 0.42)
    manual = "  [MANUAL]" if info.manual_drive else ""
    _text(frame, f"cmd: {info.drive_line}  {info.neck_line}{manual}", (250, height - 46), WHITE, 0.42)
    control = info.control
    if control is not None:
        distance = f"  ultrasonic {info.distance_cm:.0f} cm" if info.distance_cm is not None else ""
        _text(frame, f"neck {control.neck_pan_deg:+5.1f} deg  bearing {control.bearing_deg:+5.1f} deg  "
                     f"dist err {control.distance_error_m:+.2f} m{distance}  {control.note}",
              (8, height - 28), WHITE, 0.4)
    _text(frame, SHORTCUTS, (8, height - 9), GREY, 0.4)


def _panel(frame, x1, y1, x2, y2):
    region = frame[y1:y2, x1:x2]
    frame[y1:y2, x1:x2] = (region * 0.45).astype(np.uint8)


def _text(frame, text, origin, colour, scale=0.5, thickness=1):
    cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thickness, cv2.LINE_AA)


_PAGE = """<!doctype html><html><head><meta name=viewport content="width=device-width">
<title>{title}</title><style>body{{background:#111;color:#eee;font-family:sans-serif;text-align:center}}
img{{max-width:100%}} button{{font-size:1.2em;margin:6px;padding:10px 18px}}</style></head><body>
<h3>{title}</h3><img src="/stream.mjpg"><br>{buttons}
<script>function k(x){{fetch('/key?k='+x)}}</script></body></html>"""
_BUTTONS = """<button style="background:#c33;color:#fff" onclick="k('space')">E-STOP on/off</button>
<button onclick="k('r')">Record on/off</button><button onclick="k('q')">Quit program</button>"""


class MjpegServer:

    def __init__(self, host="0.0.0.0", port=8080, max_fps=15, jpeg_quality=70, title="DUCK overlay", with_buttons=True):
        self.max_fps = max_fps
        self.jpeg_quality = jpeg_quality
        self.title = title
        self.with_buttons = with_buttons
        self.port = port
        self._frame = None
        self._frame_id = 0
        self._condition = threading.Condition()
        self.remote_keys = queue.Queue()
        self._server = ThreadingHTTPServer((host, port), self._make_handler())
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, name="mjpeg", daemon=True)

    def start(self):
        self._thread.start()
        print(f"[stream] open http://<this-device-ip>:{self.port}/ in a browser")
        return self

    def publish(self, frame):
        with self._condition:
            self._frame = frame
            self._frame_id += 1
            self._condition.notify_all()

    def pop_remote_keys(self):
        keys = []
        while not self.remote_keys.empty():
            keys.append(self.remote_keys.get_nowait())
        return keys

    def stop(self):
        self._server.shutdown()
        self._server.server_close()

    def _next_jpeg(self, last_id):
        with self._condition:
            self._condition.wait_for(lambda: self._frame_id != last_id, timeout=2.0)
            frame, frame_id = self._frame, self._frame_id
        if frame is None:
            return None, last_id
        ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        return (jpeg.tobytes() if ok else None), frame_id

    def _make_handler(self):
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                url = urlparse(self.path)
                if url.path == "/":
                    page = _PAGE.format(title=server.title, buttons=_BUTTONS if server.with_buttons else "")
                    self._send(200, "text/html", page.encode())
                elif url.path == "/stream.mjpg":
                    self._stream()
                elif url.path == "/key" and server.with_buttons:
                    key = parse_qs(url.query).get("k", [""])[0]
                    server.remote_keys.put(key)
                    self._send(200, "text/plain", b"ok")
                else:
                    self._send(404, "text/plain", b"not found")

            def _send(self, code, content_type, body):
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _stream(self):
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                last_id = -1
                min_period = 1.0 / max(server.max_fps, 1)
                try:
                    while True:
                        started = time.perf_counter()
                        jpeg, last_id = server._next_jpeg(last_id)
                        if jpeg is None:
                            continue
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                        time.sleep(max(0.0, min_period - (time.perf_counter() - started)))
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass

        return Handler


class Recorder:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.writer = None
        self.path = None

    @property
    def is_recording(self):
        return self.writer is not None

    def start(self, frame_size, fps):
        self.folder.mkdir(parents=True, exist_ok=True)
        self.path = self.folder / f"duck_{datetime.now():%Y%m%d_%H%M%S}.mp4"
        self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), max(5.0, fps), frame_size)
        print(f"[record] recording to {self.path} at {max(5.0, fps):.0f} fps")

    def write(self, frame):
        if self.writer is not None:
            self.writer.write(frame)

    def stop(self):
        if self.writer is not None:
            self.writer.release()
            print(f"[record] saved {self.path}")
        self.writer = None

    def toggle(self, frame_size, fps):
        if self.is_recording:
            self.stop()
        else:
            self.start(frame_size, fps)
