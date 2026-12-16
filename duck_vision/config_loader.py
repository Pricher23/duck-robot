from pathlib import Path

import yaml

DUCK_VISION_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = DUCK_VISION_DIR / "config.yaml"

PROFILE_TARGET_SECTIONS = ["vision", "gestures", "camera", "display"]


def load_config(config_path=None, profile=None, run_mode=None, camera_source=None):
    config_path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with open(config_path, "r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    if profile:
        config["profile"] = profile
    if run_mode:
        config["run_mode"] = run_mode

    apply_profile(config)
    apply_run_mode(config)

    if camera_source is not None:
        config["camera"]["source"] = parse_camera_source(camera_source)

    config["base_dir"] = str(DUCK_VISION_DIR)
    return config


def apply_profile(config):
    profile_name = config["profile"]
    if profile_name not in config["profiles"]:
        raise ValueError(f"Unknown profile '{profile_name}'. Choose one of: {list(config['profiles'])}")

    for key, value in config["profiles"][profile_name].items():
        owner_section = find_section_owning_key(config, key)
        if owner_section is None:
            raise ValueError(f"Profile '{profile_name}' sets '{key}', but no section in config.yaml has that key")
        config[owner_section][key] = value


def find_section_owning_key(config, key):
    for section in PROFILE_TARGET_SECTIONS:
        if key in config.get(section, {}):
            return section
    return None


def apply_run_mode(config):
    mode_name = config["run_mode"]
    if mode_name not in config["run_modes"]:
        raise ValueError(f"Unknown run_mode '{mode_name}'. Choose one of: {list(config['run_modes'])}")
    mode = config["run_modes"][mode_name]
    config["camera"]["source"] = parse_camera_source(mode["camera_source"])
    config["robot"]["sink"] = mode["command_sink"]


def parse_camera_source(source):
    if isinstance(source, int):
        return source
    text = str(source).strip()
    if text.isdigit():
        return int(text)
    return text


def resolve_path(config, relative_path):
    path = Path(relative_path)
    if path.is_absolute():
        return path
    return Path(config["base_dir"]) / path


def print_settings_summary(config):
    vision = config["vision"]
    camera = config["camera"]
    neck = config["neck"]
    body = config["body"]
    robot = config["robot"]
    display = config["display"]
    lines = [
        "=" * 64,
        " DUCK - active settings",
        "=" * 64,
        f" profile ............ {config['profile']}   (target {vision['target_fps']} FPS)",
        f" run mode ........... {config['run_mode']}   camera={camera['source']!r}   commands->{robot['sink']}",
        f" capture ............ {camera['capture_width']}x{camera['capture_height']} @ {camera['capture_fps']} fps, MJPG={camera['use_mjpg']}",
        f" pose input ......... {vision['process_width']}x{vision['process_height']}, max people={vision['num_poses']}",
        f" hands .............. every {vision['hand_every_n_frames']} frame(s), raised hands only={config['hands']['only_raised_hands']}",
        f" gesture classifier . {config['gestures']['classifier']}, hold {config['gestures']['hold_seconds']} s, "
        f"min conf {config['gestures']['min_confidence']}",
        f" classical CV ....... enabled={config['classic_cv']['enabled']}, panel={config['classic_cv']['show_panel']} "
        f"(classic_cv.py: skin -> morphology -> contour -> finger count)",
        " gesture actions .... " + ", ".join(
            f"{gesture}->{action}" for gesture, action in config["gesture_actions"].items()
            if action != "none" and (config["gestures"]["two_hand_gestures_enabled"] or not gesture.startswith("BOTH_"))),
        f" neck ............... enabled={neck['neck_enabled']}, type={neck['servo_type']}, direction={neck['direction']}",
        f" body ............... follow at {body['follow_distance_m']} m, speed {body['drive_min_speed']}-{body['drive_max_speed']} PWM, "
        f"arc turns={body['arc_turns_enabled']}",
        f" ultrasonic ......... {robot['ultrasonic_enabled']} (stop below {robot['safety_stop_cm']} cm)",
        f" window/stream ...... window={display['show_window']}, stream={display['stream_enabled']} "
        f"(port {display['stream_port']}), record={display['record_on_start']}",
        "=" * 64,
    ]
    print("\n".join(lines))
