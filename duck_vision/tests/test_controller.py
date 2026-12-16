import copy

import pytest
from conftest import fake_person

from controller import Controller
from state_machine import FOLLOW, IDLE, SEARCH, STAY, STOP

DT = 0.05


def make_controller(config, **changes):
    config = copy.deepcopy(config)
    for dotted_key, value in changes.items():
        section, key = dotted_key.split("__")
        config[section][key] = value
    return Controller(config)


def run(controller, state, person, seconds=0.0, last_seen_offset=0.0):
    output = controller.compute(state, person, last_seen_offset, DT, 0.0)
    time = 0.0
    while time < seconds:
        time += DT
        output = controller.compute(state, person, last_seen_offset, DT, time)
    return output


def test_neck_turns_toward_a_person_on_the_right(config):
    controller = make_controller(config, neck__direction=1)
    output = run(controller, IDLE, fake_person(offset_x=0.5))
    assert output.neck.kind == "angle"
    assert output.neck_pan_deg > 0
    assert output.neck.value > config["neck"]["center_angle"]


def test_neck_direction_setting_flips_the_servo(config):
    normal = run(make_controller(config, neck__direction=1), IDLE, fake_person(offset_x=0.5))
    flipped = run(make_controller(config, neck__direction=-1), IDLE, fake_person(offset_x=0.5))
    assert normal.neck.value > config["neck"]["center_angle"] > flipped.neck.value


def test_neck_ignores_small_offsets(config):
    controller = make_controller(config)
    output = run(controller, IDLE, fake_person(offset_x=0.02), seconds=1.0)
    assert output.neck_pan_deg == 0.0


def test_neck_speed_is_limited_and_independent_of_fps(config):
    controller = make_controller(config)
    output = run(controller, IDLE, fake_person(offset_x=1.0))
    assert output.neck_pan_deg <= config["neck"]["max_speed_deg_s"] * DT + 1e-6


def test_neck_respects_hard_limits(config):
    controller = make_controller(config)
    output = run(controller, IDLE, fake_person(offset_x=1.0), seconds=10)
    assert config["neck"]["min_angle"] <= output.neck.value <= config["neck"]["max_angle"]


def test_continuous_neck_sends_speed_and_estimates_angle(config):
    controller = make_controller(config, neck__servo_type="continuous", neck__direction=1)
    output = run(controller, IDLE, fake_person(offset_x=0.5), seconds=0.5)
    assert output.neck.kind == "speed"
    assert output.neck.value > 90
    assert output.neck_pan_deg > 0


def test_continuous_neck_stops_at_soft_limit(config):
    controller = make_controller(config, neck__servo_type="continuous")
    output = run(controller, IDLE, fake_person(offset_x=1.0), seconds=30)
    assert output.neck.value == 90


def test_search_sweeps_the_neck(config):
    controller = make_controller(config)
    positions = [run(controller, SEARCH, None, last_seen_offset=0.5).neck_pan_deg for _ in range(80)]
    assert max(positions) > 20 and min(positions) < -20


def test_follow_far_person_drives_forward(config):
    controller = make_controller(config)
    output = run(controller, FOLLOW, fake_person(offset_x=0.0, distance_m=3.0))
    assert output.drive.move == "FWD"
    assert config["body"]["drive_min_speed"] <= output.drive.speed <= config["body"]["drive_max_speed"]


def test_follow_at_right_distance_stops(config):
    controller = make_controller(config)
    output = run(controller, FOLLOW, fake_person(offset_x=0.0, distance_m=config["body"]["follow_distance_m"] + 0.1))
    assert output.drive.move == "STOP"


def test_follow_too_close_backs_off_only_if_allowed(config):
    assert run(make_controller(config, body__allow_backward=True), FOLLOW, fake_person(distance_m=0.6)).drive.move == "BACK"
    no_back = make_controller(config, body__allow_backward=False)
    assert run(no_back, FOLLOW, fake_person(distance_m=0.6)).drive.move == "STOP"


def test_body_rotates_when_neck_passes_threshold(config):
    controller = make_controller(config)
    controller.neck_pan_deg = config["body"]["turn_threshold_deg"] + 15
    output = run(controller, FOLLOW, fake_person(offset_x=0.0, distance_m=3.0))
    assert output.drive.move == "ROT_CW"
    controller.neck_pan_deg = -(config["body"]["turn_threshold_deg"] + 15)
    assert run(controller, FOLLOW, fake_person(offset_x=0.0, distance_m=3.0)).drive.move == "ROT_CCW"


def test_fixed_camera_rotates_body_from_image_offset(config):
    controller = make_controller(config, neck__neck_enabled=False)
    output = run(controller, FOLLOW, fake_person(offset_x=0.8, distance_m=1.5))
    assert output.neck.kind is None
    assert output.drive.move == "ROT_CW"


def test_body_does_not_move_in_stay_stop_idle(config):
    controller = make_controller(config)
    for state in (STAY, STOP, IDLE):
        assert run(controller, state, fake_person(offset_x=0.9, distance_m=4.0)).drive.move == "STOP"


def test_arc_turn_uses_different_pwm_per_side(config):
    controller = make_controller(config, body__arc_turns_enabled=True)
    controller.neck_pan_deg = 40
    output = run(controller, FOLLOW, fake_person(offset_x=0.0, distance_m=3.0))
    assert output.drive.pwm1 is not None and output.drive.pwm1 > output.drive.pwm2


def test_speed_gestures_scale_speed(config):
    controller = make_controller(config)
    normal = run(controller, FOLLOW, fake_person(distance_m=2.5)).drive.speed
    controller.change_speed("speed_down")
    controller.change_speed("speed_down")
    slower = run(controller, FOLLOW, fake_person(distance_m=2.5)).drive.speed
    assert slower < normal or slower == config["body"]["drive_min_speed"]
    assert controller.speed_scale == pytest.approx(0.7)


def test_emergency_stop_freezes_wheels_and_neck(config):
    controller = make_controller(config)
    run(controller, IDLE, fake_person(offset_x=0.5), seconds=0.5)
    pan_before = controller.neck_pan_deg
    output = controller.hold_still()
    assert output.drive.move == "STOP"
    assert output.neck_pan_deg == pan_before
    continuous = make_controller(config, neck__servo_type="continuous")
    assert continuous.hold_still().neck.value == 90


def test_drive_direction_flip_swaps_forward_and_back(config):
    far = fake_person(offset_x=0.0, distance_m=3.0)
    normal = run(make_controller(config, body__drive_direction=1), FOLLOW, far)
    flipped = run(make_controller(config, body__drive_direction=-1), FOLLOW, far)
    assert normal.drive.move == "FWD"
    assert flipped.drive.move == "BACK"
