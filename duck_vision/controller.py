from dataclasses import dataclass, field

from state_machine import FOLLOW, IDLE, SEARCH, STAY, STOP

MOVE_NAMES = ["STOP", "FWD", "BACK", "STRAFE_L", "STRAFE_R", "ROT_CW", "ROT_CCW",
              "FWD_L", "FWD_R", "BACK_L", "BACK_R"]


@dataclass
class DriveCommand:
    move: str = "STOP"
    speed: int = 0
    pwm1: int = None
    pwm2: int = None


@dataclass
class NeckCommand:
    kind: str = None
    value: int = 90


@dataclass
class ControlOutput:
    drive: DriveCommand = field(default_factory=DriveCommand)
    neck: NeckCommand = field(default_factory=NeckCommand)
    neck_pan_deg: float = 0.0
    bearing_deg: float = 0.0
    distance_error_m: float = 0.0
    note: str = ""


def clamp(value, low, high):
    return max(low, min(high, value))


class Controller:
    def __init__(self, config):
        self.neck = config["neck"]
        self.body = config["body"]
        self.neck_enabled = self.neck["neck_enabled"]
        self.continuous_neck = self.neck["servo_type"] == "continuous"
        center = self.neck["center_angle"]
        self.pan_limit_deg = min(center - self.neck["min_angle"], self.neck["max_angle"] - center)
        if self.continuous_neck:
            self.pan_limit_deg = self.neck["cont_soft_limit_deg"]

        self.neck_pan_deg = 0.0
        self.search_sweep_sign = 1
        self.previous_state = None
        self.speed_scale = 1.0
        self.last_person_time = None

    def compute(self, state, person, last_seen_offset_x, dt, now):
        dt = clamp(dt, 0.0, 0.2)
        output = ControlOutput()
        if person is not None:
            self.last_person_time = now

        search_just_started = state == SEARCH and self.previous_state != SEARCH
        self.previous_state = state
        if state == SEARCH:
            self._search_neck(last_seen_offset_x, search_just_started, dt, output)
        elif person is not None:
            self._track_with_neck(person.offset_x, dt, output)
        else:
            self._hold_or_recenter_neck(now, dt, output)

        offset_deg = person.offset_x * self.neck["camera_hfov_deg"] / 2 if person is not None else 0.0
        output.bearing_deg = (self.neck_pan_deg if self.neck_enabled else 0.0) + offset_deg

        if state == FOLLOW and person is not None:
            output.distance_error_m = person.distance_m - self.body["follow_distance_m"]
            output.drive = self._follow_drive(output.bearing_deg, output.distance_error_m, output)
        elif state == SEARCH:
            output.drive = self._search_drive(last_seen_offset_x, output)
        else:
            output.note = {IDLE: "waiting for a gesture", STAY: "staying (neck tracks)",
                           STOP: "stopped (neck tracks)", FOLLOW: "target not visible"}.get(state, "")
        output.neck_pan_deg = self.neck_pan_deg
        return output

    def hold_still(self):
        output = ControlOutput(note="EMERGENCY STOP")
        if self.neck_enabled and self.continuous_neck:
            output.neck = NeckCommand(kind="speed", value=90)
        elif self.neck_enabled:
            self._positional_neck(self.neck_pan_deg, output)
        output.neck_pan_deg = self.neck_pan_deg
        return output

    def change_speed(self, action):
        step = self.body["speed_scale_step"]
        if action == "speed_up":
            self.speed_scale = min(self.body["speed_scale_max"], self.speed_scale + step)
        elif action == "speed_down":
            self.speed_scale = max(self.body["speed_scale_min"], self.speed_scale - step)
        print(f"[controller] speed scale = {self.speed_scale:.2f}")

    def manual_drive(self, move):
        return DriveCommand(move=self._flip_drive(move), speed=int(self.body["manual_speed"]))

    def _track_with_neck(self, offset_x, dt, output):
        if not self.neck_enabled:
            output.neck = NeckCommand(kind=None)
            return
        if abs(offset_x) < self.neck["deadband"]:
            offset_x = 0.0
        error_deg = offset_x * self.neck["camera_hfov_deg"] / 2

        if self.continuous_neck:
            speed_units = clamp(self.neck["cont_kp"] * offset_x, -self.neck["cont_max_speed"], self.neck["cont_max_speed"])
            self._continuous_neck(speed_units, dt, output)
        else:
            turn_rate = clamp(self.neck["kp_per_second"] * error_deg, -self.neck["max_speed_deg_s"], self.neck["max_speed_deg_s"])
            self._positional_neck(self.neck_pan_deg + turn_rate * dt, output)

    def _search_neck(self, last_seen_offset_x, just_started, dt, output):
        if not self.neck_enabled:
            output.neck = NeckCommand(kind=None)
            return
        sweep_limit = min(self.neck["search_sweep_deg"], self.pan_limit_deg)
        if just_started:
            self.search_sweep_sign = 1 if last_seen_offset_x >= 0 else -1
        if self.neck_pan_deg >= sweep_limit:
            self.search_sweep_sign = -1
        elif self.neck_pan_deg <= -sweep_limit:
            self.search_sweep_sign = 1

        if self.continuous_neck:
            speed_units = self.search_sweep_sign * self.neck["search_speed_deg_s"] / self.neck["cont_deg_per_s_per_unit"]
            speed_units = clamp(speed_units, -self.neck["cont_max_speed"], self.neck["cont_max_speed"])
            self._continuous_neck(speed_units, dt, output)
        else:
            self._positional_neck(self.neck_pan_deg + self.search_sweep_sign * self.neck["search_speed_deg_s"] * dt, output)
        output.note = "searching: sweeping the neck"

    def _hold_or_recenter_neck(self, now, dt, output):
        if not self.neck_enabled:
            output.neck = NeckCommand(kind=None)
            return
        waited = self.last_person_time is None or now - self.last_person_time > self.neck["recenter_after_seconds"]
        if not waited or abs(self.neck_pan_deg) < 2.0:
            if self.continuous_neck:
                self._continuous_neck(0.0, dt, output)
            else:
                self._positional_neck(self.neck_pan_deg, output)
            return
        direction_to_center = -1 if self.neck_pan_deg > 0 else 1
        if self.continuous_neck:
            speed_units = direction_to_center * self.neck["cont_max_speed"] / 2
            self._continuous_neck(speed_units, dt, output)
        else:
            step = direction_to_center * min(self.neck["search_speed_deg_s"] * dt, abs(self.neck_pan_deg))
            self._positional_neck(self.neck_pan_deg + step, output)

    def _positional_neck(self, new_pan_deg, output):
        self.neck_pan_deg = clamp(new_pan_deg, -self.pan_limit_deg, self.pan_limit_deg)
        servo_angle = self.neck["center_angle"] + self.neck["direction"] * self.neck_pan_deg
        output.neck = NeckCommand(kind="angle", value=int(round(servo_angle)))

    def _continuous_neck(self, speed_units, dt, output):
        going_further_out = (speed_units > 0 and self.neck_pan_deg >= self.pan_limit_deg) or \
                            (speed_units < 0 and self.neck_pan_deg <= -self.pan_limit_deg)
        if going_further_out:
            speed_units = 0.0
        self.neck_pan_deg += speed_units * self.neck["cont_deg_per_s_per_unit"] * dt
        servo_speed = 90 + self.neck["direction"] * speed_units
        output.neck = NeckCommand(kind="speed", value=int(round(servo_speed)))

    def _follow_drive(self, bearing_deg, distance_error_m, output):
        body = self.body
        threshold = body["turn_threshold_deg"] if self.neck_enabled else \
            body["turn_offset_threshold"] * self.neck["camera_hfov_deg"] / 2
        turn_excess_deg = abs(bearing_deg) - threshold
        needs_turn = turn_excess_deg > 0
        turn_move = "ROT_CW" if bearing_deg * body["turn_direction"] > 0 else "ROT_CCW"
        turn_speed = int(clamp(body["turn_min_speed"] + body["turn_kp"] * max(turn_excess_deg, 0),
                               body["turn_min_speed"], body["turn_max_speed"]))

        drive_move, drive_speed = self._distance_drive(distance_error_m)

        if needs_turn and body["arc_turns_enabled"] and drive_move == "FWD":
            return self._arc_drive(drive_speed, bearing_deg, turn_excess_deg, output)
        if needs_turn:
            output.note = f"turning toward person ({bearing_deg:+.0f} deg)"
            return DriveCommand(move=turn_move, speed=turn_speed)
        if drive_move != "STOP":
            output.note = f"{'approaching' if drive_move == 'FWD' else 'backing off'} ({distance_error_m:+.2f} m)"
            return DriveCommand(move=self._flip_drive(drive_move), speed=drive_speed)
        output.note = "in position"
        return DriveCommand()

    def _flip_drive(self, move):
        if self.body.get("drive_direction", 1) == -1:
            return {"FWD": "BACK", "BACK": "FWD"}.get(move, move)
        return move

    def _distance_drive(self, distance_error_m):
        body = self.body
        if abs(distance_error_m) < body["distance_deadband_m"]:
            return "STOP", 0
        if distance_error_m < 0 and not body["allow_backward"]:
            return "STOP", 0
        speed = body["drive_kp"] * abs(distance_error_m) * self.speed_scale
        speed = int(clamp(speed, body["drive_min_speed"], body["drive_max_speed"] * self.speed_scale))
        speed = min(speed, 255)
        return ("FWD" if distance_error_m > 0 else "BACK"), speed

    def _arc_drive(self, forward_speed, bearing_deg, turn_excess_deg, output):
        body = self.body
        turn_amount = body["turn_kp"] * turn_excess_deg
        turning_right = bearing_deg * body["turn_direction"] > 0
        left_speed = forward_speed + (turn_amount if turning_right else -turn_amount)
        right_speed = forward_speed - (turn_amount if turning_right else -turn_amount)
        left_speed = int(clamp(left_speed, 0, body["drive_max_speed"]))
        right_speed = int(clamp(right_speed, 0, body["drive_max_speed"]))
        pwm1, pwm2 = (left_speed, right_speed) if body["pwm1_side"] == "left" else (right_speed, left_speed)
        output.note = f"arc turn L{left_speed} R{right_speed}"
        return DriveCommand(move="FWD", speed=forward_speed, pwm1=pwm1, pwm2=pwm2)

    def _search_drive(self, last_seen_offset_x, output):
        body = self.body
        if self.neck_enabled and not body["search_rotate_body"]:
            return DriveCommand()
        last_seen_right = last_seen_offset_x * body["turn_direction"] >= 0
        output.note = "searching: rotating the body"
        return DriveCommand(move="ROT_CW" if last_seen_right else "ROT_CCW", speed=int(body["search_body_speed"]))
