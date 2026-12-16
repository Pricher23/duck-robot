import pytest

from config_loader import load_config, parse_camera_source

VALID_ACTIONS = {"follow", "stay", "stop", "speed_up", "speed_down", "none"}


@pytest.mark.parametrize("profile", ["pc", "laptop", "pi4", "pi5"])
@pytest.mark.parametrize("run_mode", ["local", "remote", "dry_run"])
def test_every_profile_and_mode_loads(profile, run_mode):
    config = load_config(profile=profile, run_mode=run_mode)
    assert config["vision"]["process_width"] > 0
    assert config["robot"]["sink"] in ("serial", "tcp", "none")


def test_profile_overrides_vision_settings():
    assert load_config(profile="pi4")["vision"]["hand_every_n_frames"] == 3
    assert load_config(profile="pc")["vision"]["hand_every_n_frames"] == 1


def test_gesture_actions_are_valid(config):
    for gesture, action in config["gesture_actions"].items():
        assert action in VALID_ACTIONS, f"{gesture} -> {action}"
    assert "stop" in config["gesture_actions"].values()


def test_camera_source_parsing():
    assert parse_camera_source("0") == 0
    assert parse_camera_source(1) == 1
    assert parse_camera_source("video.mp4") == "video.mp4"
    assert parse_camera_source("http://pi:8081/stream.mjpg").startswith("http")


def test_command_line_source_override():
    assert load_config(camera_source="clip.mp4")["camera"]["source"] == "clip.mp4"
