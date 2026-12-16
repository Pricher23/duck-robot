import argparse
import threading
import time

from config_loader import load_config
from robot_link import SerialTransport

HOLDING = threading.Event()


def main():
    parser = argparse.ArgumentParser(description="Send firmware commands by hand")
    parser.add_argument("--port", help="serial port (default: robot.serial_port in config.yaml, 'auto' = detect)")
    args = parser.parse_args()
    robot = load_config()["robot"]

    transport = SerialTransport(args.port or robot["serial_port"], robot["serial_baud"], robot["reset_wait_seconds"])
    print("opening the port (the Arduino resets, wait ~2 s) ...")
    transport.open()
    print(f"connected: {transport.name}. Commands: PING INFO TEST SIDES MOVE <dir> <speed> STOP NECK <a> NECKV <s> DIST")
    print("           hold <command> <seconds>  repeats a command so the watchdog does not stop it. quit = exit")
    lock = threading.Lock()
    threading.Thread(target=print_replies, args=(transport, lock), daemon=True).start()

    try:
        while True:
            line = input("> ").strip()
            if line.lower() in ("quit", "exit", "q"):
                break
            if line.lower().startswith("hold "):
                hold(transport, lock, line[5:])
            elif line:
                with lock:
                    transport.write_line(line)
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        with lock:
            transport.write_line("STOP")
        time.sleep(0.2)
        transport.close()
        print("\nsent STOP, port closed")


def hold(transport, lock, text):
    parts = text.rsplit(" ", 1)
    if len(parts) != 2:
        print("usage: hold <command> <seconds>   e.g.  hold MOVE FWD 120 3")
        return
    command, seconds = parts[0], float(parts[1])
    end = time.time() + seconds
    HOLDING.set()
    while time.time() < end:
        with lock:
            transport.write_line(command)
        time.sleep(0.2)
    with lock:
        transport.write_line("STOP")
    HOLDING.clear()


def print_replies(transport, lock):
    while True:
        with lock:
            replies = transport.read_lines()
        for reply in replies:
            if not (HOLDING.is_set() and reply == "OK"):
                print(f"  < {reply}")
        time.sleep(0.02)


if __name__ == "__main__":
    main()
