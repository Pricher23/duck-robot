import argparse
import signal
import time

import cv2

from camera import open_camera_from_config
from config_loader import load_config, print_settings_summary, resolve_path
from controller import Controller
from keyboard_input import TELEOP_KEYS, KeyboardInput
from overlay import MjpegServer, OverlayInfo, Recorder, draw_overlay
from perf import FpsMonitor
from pipeline import VisionPipeline
from robot_link import RobotLink
from smoothing import GestureSmoother
from state_machine import StateMachine


def main():
    args = parse_arguments()
    config = load_config(args.config, profile=args.profile, run_mode=args.mode, camera_source=args.source)
    if args.headless:
        config["display"]["show_window"] = False
    print_settings_summary(config)
    display = config["display"]

    camera = open_camera_from_config(config)
    vision = VisionPipeline(config)
    smoother = GestureSmoother.from_config(config)
    state_machine = StateMachine.from_config(config)
    controller = Controller(config)
    robot = RobotLink.from_config(config).start()
    stream = MjpegServer(display["stream_host"], display["stream_port"], display["stream_max_fps"],
                         display["stream_jpeg_quality"]).start() if display["stream_enabled"] else None
    recorder = Recorder(resolve_path(config, display["recordings_dir"]))
    keyboard = KeyboardInput(use_window=display["show_window"])
    fps_monitor = FpsMonitor(config["vision"]["target_fps"], display["fps_warning_interval_seconds"])
    stop_on_sigterm()

    emergency_stop = False
    manual_move, manual_until = None, 0.0
    last_seen_offset_x = 0.0
    last_confirmed_text, last_gesture_latency = "", None
    previous_time = time.perf_counter()
    last_status_print = previous_time
    if display["record_on_start"]:
        recorder.start((config["camera"]["capture_width"], config["camera"]["capture_height"]), config["vision"]["target_fps"])

    try:
        while True:
            frame, _frame_id, capture_time = camera.wait_for_new_frame(timeout=1.0)
            if frame is None:
                robot.stop_now()
                if not camera.is_running():
                    print("[main] camera stopped - exiting")
                    break
                continue
            now = time.perf_counter()
            dt, previous_time = now - previous_time, now

            seen = vision.process(frame, now)
            if seen.focus_person is not None:
                last_seen_offset_x = seen.focus_person.offset_x

            confirmed = None
            if seen.hands_fresh:
                confirmed = smoother.update(seen.frame_gesture, seen.frame_confidence, now)
            action = None
            if confirmed is not None:
                action = config["gesture_actions"].get(confirmed.gesture, "none")
                last_gesture_latency = confirmed.latency_s + (time.perf_counter() - capture_time)
                last_confirmed_text = f"{confirmed.gesture} -> {action}"
                print(f"[gesture] {confirmed.gesture} ({confirmed.confidence:.2f}) -> {action}, "
                      f"gesture-to-command latency {last_gesture_latency * 1000:.0f} ms")
                if action in ("speed_up", "speed_down"):
                    controller.change_speed(action)
                if action == "none":
                    action = None

            if vision.target_lock.is_locked:
                seconds_since_seen = vision.target_lock.seconds_since_seen(now)
            else:
                seconds_since_seen = 0.0 if seen.focus_person is not None else float("inf")
            state_machine.set_emergency_stop(emergency_stop)
            update = state_machine.update(action, seen.focus_person is not None, seconds_since_seen,
                                          robot.connected, now)
            if update.lock_target and seen.focus_person is not None:
                vision.lock_on(seen.focus_person, now)
            if update.unlock_target:
                vision.unlock()

            if emergency_stop:
                control = controller.hold_still()
            else:
                control = controller.compute(update.state, seen.focus_person, last_seen_offset_x, dt, now)
            drive = control.drive
            if manual_move is not None and now < manual_until and not emergency_stop:
                drive = controller.manual_drive(manual_move)

            robot.set_drive(drive)
            robot.set_neck(control.neck)

            fps_monitor.tick(now)
            info = OverlayInfo(
                state=update.state, state_reason=state_machine.last_reason,
                people=seen.people, focus_person=seen.focus_person, target_locked=vision.target_lock.is_locked,
                hand_results=seen.hand_results, frame_gesture=seen.frame_gesture,
                frame_confidence=seen.frame_confidence, hold_progress=smoother.progress(now),
                hold_candidate=smoother.candidate, last_confirmed=last_confirmed_text,
                control=control, drive_line=robot.last_drive_line, neck_line=robot.last_neck_line,
                robot_connected=robot.connected, robot_name=robot.transport.name, distance_cm=robot.distance_cm,
                fps=fps_monitor.fps, stage_ms=dict(vision.stage_times.average),
                frame_latency_ms=(time.perf_counter() - capture_time) * 1000,
                gesture_latency_s=last_gesture_latency, emergency_stop=emergency_stop,
                recording=recorder.is_recording, classifier_mode=vision.hand_recognizer.classifier.mode,
                manual_drive=manual_move is not None and now < manual_until, speed_scale=controller.speed_scale,
                neck_deadband=config["neck"]["deadband"],
                show_classic_panel=config["classic_cv"]["enabled"] and config["classic_cv"]["show_panel"],
            )
            draw_overlay(frame, info, display["draw_skeleton"])
            if display["show_window"]:
                cv2.imshow("DUCK", frame)
            if stream is not None:
                stream.publish(frame)
            recorder.write(frame)

            remote_keys = stream.pop_remote_keys() if stream is not None else []
            keys = keyboard.read_keys(remote_keys)
            if "quit" in keys:
                break
            if "space" in keys:
                emergency_stop = not emergency_stop
                print(f"[main] EMERGENCY STOP {'ON' if emergency_stop else 'released'}")
                if emergency_stop:
                    robot.stop_now()
            if "r" in keys:
                recorder.toggle((frame.shape[1], frame.shape[0]), fps_monitor.fps or config["vision"]["target_fps"])
            for key in keys:
                if key in TELEOP_KEYS:
                    manual_move = TELEOP_KEYS[key]
                    manual_until = now + config["body"]["manual_hold_seconds"]

            fps_monitor.check_and_advise(config, now)
            if now - last_status_print >= display["status_print_seconds"] > 0:
                last_status_print = now
                print(f"[status] {update.state:<6} FPS {fps_monitor.fps:4.1f}  people {len(seen.people)}  "
                      f"gesture {seen.frame_gesture:<9}  cmd '{robot.last_drive_line}'  "
                      f"link {'ok' if robot.connected else 'DOWN'}")

    except KeyboardInterrupt:
        print("\n[main] Ctrl+C")
    finally:
        print("[main] stopping the robot and shutting down")
        continuous_neck = config["neck"]["neck_enabled"] and config["neck"]["servo_type"] == "continuous"
        robot.close(neck_stop_line="NECKV 90" if continuous_neck else None)
        recorder.stop()
        camera.release()
        vision.close()
        if stream is not None:
            stream.stop()
        cv2.destroyAllWindows()


def parse_arguments():
    parser = argparse.ArgumentParser(description="DUCK follower robot - vision + control")
    parser.add_argument("--config", help="path to config.yaml (default: next to this file)")
    parser.add_argument("--profile", choices=["pc", "laptop", "pi4", "pi5"], help="override config.yaml profile")
    parser.add_argument("--mode", choices=["local", "remote", "dry_run"], help="override config.yaml run_mode")
    parser.add_argument("--source", help="override the camera: index (0), video file or stream URL")
    parser.add_argument("--headless", action="store_true", help="no window (use the web stream)")
    return parser.parse_args()


def stop_on_sigterm():
    def handler(_signal_number, _frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, handler)


if __name__ == "__main__":
    main()
