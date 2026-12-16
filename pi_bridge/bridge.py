import argparse
import select
import socket
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "duck_vision"))

from camera import Camera
from config_loader import load_config
from overlay import MjpegServer
from config_loader import parse_camera_source
from robot_link import DryRunTransport, SerialTransport


def main():
    args = parse_arguments()
    config = load_config(args.config)
    bridge, robot, camera_settings = config["bridge"], config["robot"], config["camera"]

    if not args.no_camera:
        source = parse_camera_source(args.camera_source) if args.camera_source else bridge["camera_index"]
        camera = Camera(source, camera_settings["capture_width"], camera_settings["capture_height"],
                        camera_settings["capture_fps"], camera_settings["use_mjpg"], camera_settings["backend"]).start()
        stream = MjpegServer("0.0.0.0", bridge["http_port"], bridge["stream_max_fps"], bridge["jpeg_quality"],
                             title="DUCK camera (Pi bridge)", with_buttons=False).start()
        threading.Thread(target=forward_camera_frames, args=(camera, stream), daemon=True).start()
        print(f"[bridge] camera stream: http://<pi-ip>:{bridge['http_port']}/stream.mjpg")

    arduino = DryRunTransport() if args.no_serial else connect_arduino(robot)
    run_command_relay(bridge["tcp_port"], arduino, robot)


def forward_camera_frames(camera, stream):
    while True:
        frame, _frame_id, _capture_time = camera.wait_for_new_frame(timeout=2.0)
        if frame is not None:
            stream.publish(frame)


def connect_arduino(robot):
    while True:
        transport = SerialTransport(robot["serial_port"], robot["serial_baud"], robot["reset_wait_seconds"])
        try:
            transport.open()
            for _attempt in range(10):
                transport.write_line("PING")
                time.sleep(0.3)
                if "PONG" in transport.read_lines():
                    print(f"[bridge] Arduino OK on {transport.name}")
                    return transport
            raise ConnectionError("no PONG (firmware uploaded? Bluetooth module unplugged?)")
        except (OSError, ConnectionError) as error:
            print(f"[bridge] Arduino not ready: {error} - retrying in 3 s")
            transport.close()
            time.sleep(3)


def run_command_relay(tcp_port, arduino, robot):
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("0.0.0.0", tcp_port))
    server.listen(1)
    print(f"[bridge] waiting for the laptop on TCP port {tcp_port}")
    client, buffer = None, b""

    while True:
        sockets = [server] + ([client] if client else [])
        readable, _, _ = select.select(sockets, [], [], 0.01)

        if server in readable:
            new_client, address = server.accept()
            if client:
                safe_stop(arduino, "new laptop connection replaces the old one")
                client.close()
            client, buffer = new_client, b""
            client.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            print(f"[bridge] laptop connected from {address[0]}")

        if client and client in readable:
            data = receive(client)
            if not data:
                safe_stop(arduino, "laptop disconnected")
                client.close()
                client = None
            else:
                buffer += data
                while b"\n" in buffer:
                    line, buffer = buffer.split(b"\n", 1)
                    arduino = forward_to_arduino(arduino, line.decode("ascii", "replace").strip(), robot)

        try:
            replies = arduino.read_lines()
        except OSError as error:
            print(f"[bridge] serial error: {error} - reconnecting")
            replies, arduino = [], connect_arduino(robot)
        for reply in replies:
            if client:
                try:
                    client.sendall((reply + "\n").encode("ascii"))
                except OSError:
                    pass


def receive(client):
    try:
        return client.recv(4096)
    except (ConnectionResetError, OSError):
        return b""


def forward_to_arduino(arduino, line, robot):
    if not line:
        return arduino
    try:
        arduino.write_line(line)
    except OSError as error:
        print(f"[bridge] serial write failed: {error} - reconnecting")
        arduino = connect_arduino(robot)
    return arduino


def safe_stop(arduino, reason):
    print(f"[bridge] STOP: {reason}")
    try:
        arduino.write_line("MOVE STOP 0")
    except OSError:
        pass


def parse_arguments():
    parser = argparse.ArgumentParser(description="DUCK Pi bridge: camera stream + command relay")
    parser.add_argument("--config", help="path to config.yaml (default: duck_vision/config.yaml)")
    parser.add_argument("--no-camera", action="store_true", help="do not stream the camera")
    parser.add_argument("--no-serial", action="store_true", help="fake Arduino (test the network part only)")
    parser.add_argument("--camera-source", help="override the camera (index or video file, for testing)")
    return parser.parse_args()


if __name__ == "__main__":
    main()
