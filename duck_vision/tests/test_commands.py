import time

from controller import DriveCommand, NeckCommand
from robot_link import DryRunTransport, RobotLink, format_drive, format_neck


def test_format_move_commands():
    assert format_drive(DriveCommand("FWD", 150)) == "MOVE FWD 150"
    assert format_drive(DriveCommand("ROT_CCW", 120)) == "MOVE ROT_CCW 120"
    assert format_drive(DriveCommand("FWD", 300)) == "MOVE FWD 255"
    assert format_drive(DriveCommand()) == "MOVE STOP 0"
    assert format_drive(DriveCommand("FWD", 0)) == "MOVE STOP 0"


def test_format_raw_drive_for_arc_turns():
    assert format_drive(DriveCommand("FWD", 150, pwm1=170, pwm2=120)) == "DRIVE 170 120 FWD"


def test_format_neck_commands():
    assert format_neck(NeckCommand("angle", 95)) == "NECK 95"
    assert format_neck(NeckCommand("angle", 200)) == "NECK 180"
    assert format_neck(NeckCommand("speed", 100)) == "NECKV 100"
    assert format_neck(NeckCommand(None)) is None


class RecordingTransport(DryRunTransport):
    name = "recording"

    def __init__(self):
        super().__init__()
        self.lines = []
        self.broken = False

    def open(self):
        if self.broken:
            raise ConnectionError("cable unplugged")

    def write_line(self, line):
        if self.broken:
            raise OSError("write failed")
        self.lines.append(line)
        super().write_line(line)


def wait_until(condition, timeout=2.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return False


def test_link_handshakes_sends_latest_command_and_heartbeats():
    transport = RecordingTransport()
    link = RobotLink(transport, command_rate_hz=50, heartbeat_seconds=0.05, log_commands=False).start()
    assert wait_until(lambda: link.connected)
    assert transport.lines[0] == "PING"

    link.set_drive(DriveCommand("FWD", 140))
    link.set_drive(DriveCommand("FWD", 150))
    assert wait_until(lambda: transport.lines.count("MOVE FWD 150") >= 3)
    assert "MOVE FWD 140" not in transport.lines or transport.lines.count("MOVE FWD 140") <= 1

    link.close()
    assert transport.lines[-1] == "MOVE STOP 0"


def test_link_reports_lost_connection():
    transport = RecordingTransport()
    link = RobotLink(transport, command_rate_hz=50, heartbeat_seconds=0.05, reconnect_seconds=0.05,
                     log_commands=False).start()
    assert wait_until(lambda: link.connected)
    transport.broken = True
    assert wait_until(lambda: not link.connected)
    transport.broken = False
    assert wait_until(lambda: link.connected)
    link.close()


def test_set_drive_never_blocks():
    link = RobotLink(RecordingTransport(), command_rate_hz=1, log_commands=False)
    start = time.perf_counter()
    for _ in range(1000):
        link.set_drive(DriveCommand("FWD", 150))
    assert time.perf_counter() - start < 0.1
