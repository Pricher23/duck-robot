from conftest import fake_person

from controller import Controller
from smoothing import GestureSmoother
from state_machine import FOLLOW, IDLE, SEARCH, STOP, StateMachine

FPS = 20
DT = 1 / FPS


class MiniRobot:

    def __init__(self, config):
        self.config = config
        self.smoother = GestureSmoother.from_config(config)
        self.state_machine = StateMachine.from_config(config)
        self.controller = Controller(config)
        self.time = 0.0
        self.last_seen_time = 0.0
        self.last_offset = 0.0

    def frame(self, person, gesture="NONE", confidence=0.9):
        self.time += DT
        if person is not None:
            self.last_seen_time, self.last_offset = self.time, person.offset_x
        confirmed = self.smoother.update(gesture, confidence, self.time)
        action = self.config["gesture_actions"].get(confirmed.gesture) if confirmed else None
        update = self.state_machine.update(action, person is not None, self.time - self.last_seen_time, True, self.time)
        output = self.controller.compute(update.state, person, self.last_offset, DT, self.time)
        return update.state, output

    def run(self, seconds, person, gesture="NONE"):
        results = [self.frame(person, gesture) for _ in range(int(seconds * FPS))]
        return results[-1]


def test_full_follow_story(config):
    robot = MiniRobot(config)
    far_person = fake_person(offset_x=0.0, distance_m=3.0)

    state, output = robot.run(1.0, far_person)
    assert state == IDLE and output.drive.move == "STOP"

    state, output = robot.run(0.6, far_person, gesture="V_SIGN")
    assert state == FOLLOW
    state, output = robot.run(0.5, far_person)
    assert state == FOLLOW and output.drive.move == "FWD"

    walked_right = fake_person(offset_x=0.6, distance_m=1.5)
    _, first = robot.frame(walked_right)
    assert first.neck_pan_deg > 0
    state, output = robot.run(1.0, walked_right)
    assert output.drive.move == "ROT_CW"

    state, output = robot.run(1.0, None)
    assert state == SEARCH
    state, output = robot.run(config["state_machine"]["search_timeout_seconds"] + 0.5, None)
    assert state == STOP and output.drive.move == "STOP"


def test_open_palm_stops_a_following_robot(config):
    robot = MiniRobot(config)
    far_person = fake_person(offset_x=0.0, distance_m=3.0)
    robot.run(0.6, far_person, gesture="V_SIGN")
    robot.run(0.5, far_person)
    state, output = robot.run(0.6, far_person, gesture="OPEN_PALM")
    assert state == STOP and output.drive.move == "STOP"


def test_gesture_to_command_latency_is_below_0_7_s(config):
    robot = MiniRobot(config)
    person = fake_person(offset_x=0.0, distance_m=3.0)
    robot.run(0.5, person)
    for frame_number in range(40):
        state, _ = robot.frame(person, gesture="V_SIGN")
        if state == FOLLOW:
            break
    assert (frame_number + 1) * DT < 0.7
