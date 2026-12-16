import socket
import threading
import time

from controller import DriveCommand, NeckCommand


def format_drive(drive):
    if drive.pwm1 is not None and drive.pwm2 is not None:
        return f"DRIVE {int(drive.pwm1)} {int(drive.pwm2)} {drive.move}"
    if drive.move == "STOP" or drive.speed <= 0:
        return "MOVE STOP 0"
    return f"MOVE {drive.move} {int(max(0, min(255, drive.speed)))}"


def format_neck(neck):
    if neck.kind == "angle":
        return f"NECK {int(max(0, min(180, neck.value)))}"
    if neck.kind == "speed":
        return f"NECKV {int(max(0, min(180, neck.value)))}"
    return None


class DryRunTransport:
    name = "dry-run"

    def __init__(self):
        self._replies = []

    def open(self):
        print("[robot] DRY RUN - no robot connected, commands are only printed")

    def write_line(self, line):
        self._replies.append("PONG" if line == "PING" else ("DIST 999" if line == "DIST" else "OK"))

    def read_lines(self):
        replies, self._replies = self._replies, []
        return replies

    def close(self):
        pass


class SerialTransport:
    def __init__(self, port, baud, reset_wait_seconds):
        self.port = port
        self.baud = baud
        self.reset_wait_seconds = reset_wait_seconds
        self.serial = None
        self._buffer = b""
        self.name = f"serial {port}"

    def open(self):
        import serial
        port = find_arduino_port() if self.port == "auto" else self.port
        if port is None:
            raise ConnectionError("No Arduino serial port found. Is the USB cable in? CH340 driver installed?")
        self.name = f"serial {port}"
        self.serial = serial.Serial(port, self.baud, timeout=0, write_timeout=0.2)
        time.sleep(self.reset_wait_seconds)
        self.serial.reset_input_buffer()

    def write_line(self, line):
        self.serial.write((line + "\n").encode("ascii"))

    def read_lines(self):
        waiting = self.serial.in_waiting
        if waiting:
            self._buffer += self.serial.read(waiting)
        return _split_lines(self)

    def close(self):
        if self.serial is not None:
            self.serial.close()


class TcpTransport:
    def __init__(self, host, port):
        self.host = host
        self.port = port
        self.sock = None
        self._buffer = b""
        self.name = f"tcp {host}:{port}"

    def open(self):
        self.sock = socket.create_connection((self.host, self.port), timeout=3.0)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock.setblocking(False)

    def write_line(self, line):
        self.sock.sendall((line + "\n").encode("ascii"))

    def read_lines(self):
        try:
            data = self.sock.recv(4096)
            if data == b"":
                raise ConnectionError("bridge closed the connection")
            self._buffer += data
        except BlockingIOError:
            pass
        return _split_lines(self)

    def close(self):
        if self.sock is not None:
            self.sock.close()


def _split_lines(transport):
    lines = []
    while b"\n" in transport._buffer:
        raw_line, transport._buffer = transport._buffer.split(b"\n", 1)
        text = raw_line.decode("ascii", errors="replace").strip()
        if text:
            lines.append(text)
    return lines


def find_arduino_port():
    from serial.tools import list_ports
    ports = list(list_ports.comports())
    keywords = ("CH340", "CH341", "WCH", "ARDUINO", "USB-SERIAL", "USB SERIAL")
    for port in ports:
        text = f"{port.description} {port.manufacturer} {port.hwid}".upper()
        if any(keyword in text for keyword in keywords):
            return port.device
    for port in ports:
        if "ttyUSB" in port.device or "ttyACM" in port.device:
            return port.device
    return None


class RobotLink:
    def __init__(self, transport, command_rate_hz=12, heartbeat_seconds=0.2, reconnect_seconds=2.0,
                 ultrasonic_enabled=False, safety_stop_cm=20, log_commands=True):
        self.transport = transport
        self.period = 1.0 / command_rate_hz
        self.heartbeat_seconds = heartbeat_seconds
        self.reconnect_seconds = reconnect_seconds
        self.ultrasonic_enabled = ultrasonic_enabled
        self.safety_stop_cm = safety_stop_cm
        self.log_commands = log_commands or isinstance(transport, DryRunTransport)

        self._lock = threading.Lock()
        self._wanted_drive_line = "MOVE STOP 0"
        self._wanted_neck_line = None
        self._one_off_lines = []
        self._wake_up = threading.Event()
        self._running = False
        self._thread = None

        self.connected = False
        self.last_drive_line = ""
        self.last_neck_line = ""
        self.last_reply = ""
        self.distance_cm = None
        self.error_count = 0
        self.commands_sent = 0
        self.last_error = ""

    @classmethod
    def from_config(cls, config):
        robot = config["robot"]
        sink = robot["sink"]
        if sink == "serial":
            transport = SerialTransport(robot["serial_port"], robot["serial_baud"], robot["reset_wait_seconds"])
        elif sink == "tcp":
            transport = TcpTransport(robot["tcp_host"], robot["tcp_port"])
        elif sink == "none":
            transport = DryRunTransport()
        else:
            raise ValueError(f"Unknown command_sink '{sink}' (use serial, tcp or none)")
        return cls(transport, robot["command_rate_hz"], robot["heartbeat_seconds"], robot["reconnect_seconds"],
                   robot["ultrasonic_enabled"], robot["safety_stop_cm"], robot["log_commands"])

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._send_loop, name="robot-link", daemon=True)
        self._thread.start()
        return self

    def set_drive(self, drive: DriveCommand):
        with self._lock:
            self._wanted_drive_line = format_drive(drive)

    def set_neck(self, neck: NeckCommand):
        line = format_neck(neck)
        with self._lock:
            self._wanted_neck_line = line

    def send_once(self, line):
        with self._lock:
            self._one_off_lines.append(line)
        self._wake_up.set()

    def stop_now(self):
        with self._lock:
            self._wanted_drive_line = "MOVE STOP 0"
        self._wake_up.set()

    def close(self, neck_stop_line=None):
        with self._lock:
            self._wanted_drive_line = "MOVE STOP 0"
            if neck_stop_line:
                self._one_off_lines.append(neck_stop_line)
        self._running = False
        self._wake_up.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _send_loop(self):
        last_drive_sent_time = 0.0
        last_neck_sent_time = 0.0
        last_distance_request = 0.0
        sent_drive_line = None
        sent_neck_line = None

        while True:
            if not self.connected:
                if not self._running:
                    break
                if not self._try_connect():
                    self._wake_up.wait(self.reconnect_seconds)
                    self._wake_up.clear()
                    continue
                sent_drive_line = sent_neck_line = None

            now = time.monotonic()
            try:
                with self._lock:
                    one_off_lines, self._one_off_lines = self._one_off_lines, []
                    drive_line = self._wanted_drive_line
                    neck_line = self._wanted_neck_line
                for line in one_off_lines:
                    self._write(line)

                if drive_line != sent_drive_line or now - last_drive_sent_time >= self.heartbeat_seconds:
                    self._write(drive_line, log=drive_line != sent_drive_line)
                    sent_drive_line, last_drive_sent_time = drive_line, now
                    self.last_drive_line = drive_line

                if neck_line and (neck_line != sent_neck_line or now - last_neck_sent_time >= self.heartbeat_seconds):
                    self._write(neck_line, log=neck_line != sent_neck_line)
                    sent_neck_line, last_neck_sent_time = neck_line, now
                    self.last_neck_line = neck_line

                if self.ultrasonic_enabled and now - last_distance_request > 0.5:
                    self._write("DIST", log=False)
                    last_distance_request = now

                self._read_replies()
            except (OSError, ConnectionError, ValueError) as error:
                self._lost_connection(error)
                continue

            if not self._running:
                break
            self._wake_up.wait(self.period)
            self._wake_up.clear()

        try:
            self.transport.close()
        except OSError:
            pass

    def _try_connect(self):
        try:
            self.transport.open()
            self._handshake()
            if self.ultrasonic_enabled:
                self._write(f"ULTRA 1 {int(self.safety_stop_cm)}")
            self.connected = True
            print(f"[robot] connected via {self.transport.name}")
            return True
        except (OSError, ConnectionError, ValueError) as error:
            self.last_error = str(error)
            print(f"[robot] connection failed ({self.transport.name}): {error} - retrying in {self.reconnect_seconds:.0f} s")
            try:
                self.transport.close()
            except OSError:
                pass
            return False

    def _handshake(self):
        for _attempt in range(15):
            self.transport.write_line("PING")
            deadline = time.monotonic() + 0.3
            while time.monotonic() < deadline:
                if "PONG" in self.transport.read_lines():
                    return
                time.sleep(0.02)
        raise ConnectionError("no PONG from the robot (wrong port? firmware not uploaded? Bluetooth module on D0/D1?)")

    def _write(self, line, log=True):
        self.transport.write_line(line)
        self.commands_sent += 1
        if log and self.log_commands:
            print(f"[robot] -> {line}")

    def _read_replies(self):
        for reply in self.transport.read_lines():
            self.last_reply = reply
            if reply.startswith("DIST "):
                try:
                    self.distance_cm = float(reply.split()[1])
                except (IndexError, ValueError):
                    pass
            elif reply.startswith("ERR"):
                self.error_count += 1
                print(f"[robot] firmware says: {reply}")

    def _lost_connection(self, error):
        print(f"[robot] CONNECTION LOST: {error}")
        self.last_error = str(error)
        self.connected = False
        try:
            self.transport.close()
        except OSError:
            pass
