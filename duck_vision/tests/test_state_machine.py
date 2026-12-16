from state_machine import FOLLOW, IDLE, SEARCH, STAY, STOP, StateMachine


def make_machine():
    return StateMachine(lost_grace_seconds=0.6, search_timeout_seconds=8.0, start_state=IDLE)


def step(machine, action=None, visible=True, since_seen=0.0, connected=True, now=0.0):
    return machine.update(action, visible, since_seen, connected, now)


def test_starts_idle_and_waits():
    machine = make_machine()
    assert step(machine).state == IDLE


def test_follow_gesture_starts_following_and_locks_target():
    machine = make_machine()
    update = step(machine, action="follow")
    assert update.state == FOLLOW
    assert update.lock_target and update.changed


def test_stay_gesture():
    machine = make_machine()
    step(machine, action="follow")
    assert step(machine, action="stay").state == STAY
    assert step(machine, action="follow").state == FOLLOW


def test_stop_gesture_wins_in_every_state():
    for start_action in ("follow", "stay", None):
        machine = make_machine()
        step(machine, action=start_action)
        assert step(machine, action="stop").state == STOP


def test_short_dropout_does_not_trigger_search():
    machine = make_machine()
    step(machine, action="follow")
    assert step(machine, visible=False, since_seen=0.3, now=0.3).state == FOLLOW


def test_lost_target_search_found_again():
    machine = make_machine()
    step(machine, action="follow", now=0.0)
    assert step(machine, visible=False, since_seen=1.0, now=1.0).state == SEARCH
    assert step(machine, visible=True, now=2.0).state == FOLLOW


def test_search_times_out_to_stop_and_unlocks():
    machine = make_machine()
    step(machine, action="follow", now=0.0)
    step(machine, visible=False, since_seen=1.0, now=1.0)
    assert step(machine, visible=False, since_seen=5, now=5.0).state == SEARCH
    update = step(machine, visible=False, since_seen=10, now=9.5)
    assert update.state == STOP and update.unlock_target


def test_emergency_stop_latches_and_ignores_gestures():
    machine = make_machine()
    step(machine, action="follow")
    machine.set_emergency_stop(True)
    assert step(machine, action="follow").state == STOP
    machine.set_emergency_stop(False)
    assert step(machine).state == STOP
    assert step(machine, action="follow").state == FOLLOW


def test_lost_connection_forces_stop():
    machine = make_machine()
    step(machine, action="follow")
    assert step(machine, connected=False).state == STOP


def test_follow_again_while_following_relocks():
    machine = make_machine()
    step(machine, action="follow")
    update = step(machine, action="follow")
    assert update.state == FOLLOW and update.lock_target and not update.changed
