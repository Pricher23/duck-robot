from dataclasses import dataclass

IDLE = "IDLE"
FOLLOW = "FOLLOW"
STAY = "STAY"
STOP = "STOP"
SEARCH = "SEARCH"
ALL_STATES = [IDLE, FOLLOW, STAY, STOP, SEARCH]


@dataclass
class StateUpdate:
    state: str
    changed: bool = False
    lock_target: bool = False
    unlock_target: bool = False
    reason: str = ""


class StateMachine:
    def __init__(self, lost_grace_seconds, search_timeout_seconds, start_state=IDLE):
        self.lost_grace_seconds = lost_grace_seconds
        self.search_timeout_seconds = search_timeout_seconds
        self.state = start_state
        self.state_since = 0.0
        self.emergency_stop_latched = False
        self.last_reason = "start"

    @classmethod
    def from_config(cls, config):
        settings = config["state_machine"]
        return cls(settings["lost_grace_seconds"], settings["search_timeout_seconds"], settings["start_state"])

    def set_emergency_stop(self, latched):
        self.emergency_stop_latched = latched

    def update(self, action, target_visible, seconds_since_target_seen, robot_connected, now):
        if self.emergency_stop_latched:
            return self._go(STOP, now, "EMERGENCY STOP (Space to release)")
        if not robot_connected:
            return self._go(STOP, now, "robot connection lost")
        if action == "stop":
            return self._go(STOP, now, "STOP gesture")

        if action == "follow":
            update = self._go(FOLLOW, now, "FOLLOW gesture")
            update.lock_target = True
            return update
        if action == "stay" and self.state != STAY:
            return self._go(STAY, now, "STAY gesture")

        if self.state == FOLLOW and not target_visible and seconds_since_target_seen > self.lost_grace_seconds:
            return self._go(SEARCH, now, "target lost")
        if self.state == SEARCH:
            if target_visible:
                return self._go(FOLLOW, now, "target found again")
            if now - self.state_since > self.search_timeout_seconds:
                update = self._go(STOP, now, "search timed out")
                update.unlock_target = True
                return update

        return StateUpdate(self.state, changed=False, reason=self.last_reason)

    def _go(self, new_state, now, reason):
        changed = new_state != self.state
        if changed:
            print(f"[state] {self.state} -> {new_state}  ({reason})")
            self.state = new_state
            self.state_since = now
            self.last_reason = reason
        return StateUpdate(new_state, changed=changed, reason=reason)
