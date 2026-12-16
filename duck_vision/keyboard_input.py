import sys
import threading

import cv2

TELEOP_KEYS = {"w": "FWD", "s": "BACK", "a": "STRAFE_L", "d": "STRAFE_R", "z": "ROT_CCW", "c": "ROT_CW"}
TERMINAL_KEYS = {"q": "quit", "x": "space", "r": "r", "space": "space"}


class KeyboardInput:
    def __init__(self, use_window):
        self.use_window = use_window
        self._terminal_keys = []
        self._lock = threading.Lock()
        if not use_window and sys.stdin is not None and sys.stdin.isatty():
            threading.Thread(target=self._read_terminal, name="terminal-keys", daemon=True).start()
            print("[keys] headless: type q + Enter = quit, x + Enter = emergency stop, r + Enter = record")

    def read_keys(self, remote_keys=()):
        keys = []
        if self.use_window:
            code = cv2.waitKey(1) & 0xFF
            if code != 255:
                keys.append(_window_key_name(code))
        with self._lock:
            keys += self._terminal_keys
            self._terminal_keys = []
        for key in remote_keys:
            keys.append("quit" if key == "q" else key)
        return [key for key in keys if key]

    def _read_terminal(self):
        for line in sys.stdin:
            name = TERMINAL_KEYS.get(line.strip().lower())
            if name:
                with self._lock:
                    self._terminal_keys.append(name)


def _window_key_name(code):
    if code == 27:
        return "quit"
    if code == 32:
        return "space"
    character = chr(code).lower()
    if character == "q":
        return "quit"
    return character
