"""Restarting RTI from the dashboard, and knowing when it should be (2026-11-28).

The user (connecting a second and a third arm, 2026-11-28): "how would we do that from the gui??". Swapping arms needs
RTI restarted: RTI reads each drive's torque constant (Kt) and runs its start-up checks (the firmware, the drive
product, the gains it sent) only when it starts. A reconnect re-sends the settings, brake on idle and asks for the board
ids, but the previous arm's Kt stays — the three arms measured that day differ by up to ~30 % (J4 0.160 / 0.203 /
0.208), and gravity compensation, freedrive and the contact / collision estimates follow it. A drive flashed from the
dashboard's Firmware tab (FLASHING, RTI up) runs its own defaults until RTI restarts and re-sends the robot XML's.

- A request is one line in REQUEST_FILE: "<unix time> RTI <who>". The dashboard writes it (request); the supervisor
  takes it at its next pass (take, every SCRIPT_MONITOR_TIME = 2 s) and restarts RTI the way its OLED menu's "Restart
  RTI" does (supervisor.py _drain_actions: refused while the arm is ENABLED; RTI keeps its core and priority — the
  supervisor runs it inside the service). A request older than MAX_AGE_S is dropped: one written while no supervisor
  ran (a simulated run's dashboard writes under temp_data/sim/, which no supervisor reads).
- arm_changed: RTI publishes the drive boards it started with (rti['start_board_id'], RTI.py at start); the drives
  connected now report theirs (motor['motor_board_id'], asked again at each reconnect). A joint whose board differs =
  another arm (or a replaced drive) than the one RTI loaded.

No NiceGUI here: the supervisor imports this module (the dashboard's part is gui_runtime_restart.py).
"""
import logging
import os
import time

from project_paths import TEMP_DATA_DIR

logger = logging.getLogger("sup.process")

REQUEST_FILE = TEMP_DATA_DIR / "restart_request"
MAX_AGE_S = 30.0
TARGET = "RTI"
# 2026-12-09 (the updater, updater/rcb_update.py): "<unix time> SERVICE <who>" asks for the WHOLE service to restart.
# The supervisor stops every script and exits; systemd starts the service again (Restart=always) and autorun.sh lets
# the updater install a prepared update, or go back, before anything runs. Refused while the arm is ENABLED.
SERVICE = "SERVICE"
TARGETS = (TARGET, SERVICE)


def request(who: str, path=None, now=time.time, target: str = TARGET) -> None:
    """Ask the supervisor to restart RTI, or with target=SERVICE the whole service (written atomically: the supervisor
    never reads half a line)."""
    if target not in TARGETS:
        raise ValueError(f"restart target {target!r}: not one of {TARGETS}")
    path = str(path or REQUEST_FILE)
    who = " ".join(str(who).split()) or "?"
    tmp = f"{path}.tmp"
    with open(tmp, "w") as fh:
        fh.write(f"{float(now()):.3f} {target} {who}\n")
    os.replace(tmp, path)


def take(path=None, now=time.time, max_age_s: float = MAX_AGE_S) -> str | None:
    """Who asked for an RTI restart (the request is removed), or None. A SERVICE request is dropped here (said in the
    log): the supervisor uses take_request, which returns both kinds."""
    got = take_request(path=path, now=now, max_age_s=max_age_s)
    if got is None:
        return None
    if got[0] != TARGET:
        logger.warning("restart request for %s, not %s — dropped", got[0], TARGET)
        return None
    return got[1]


def take_request(path=None, now=time.time, max_age_s: float = MAX_AGE_S) -> tuple[str, str] | None:
    """The supervisor's side: (target, who) of the request (it is removed), or None — no request, or one that is stale
    or not understood (removed too, and said in the log)."""
    path = str(path or REQUEST_FILE)
    try:
        with open(path) as fh:
            text = fh.read()
    except FileNotFoundError:
        return None
    except OSError as exc:
        logger.warning("restart request %s unreadable: %s", path, exc)
        return None
    try:
        os.remove(path)
    except OSError:
        pass
    parts = text.strip().split(" ", 2)
    try:
        when = float(parts[0])
    except (ValueError, IndexError):
        logger.warning("restart request not understood, dropped: %r", text[:80])
        return None
    if len(parts) < 2 or parts[1] not in TARGETS:
        logger.warning("restart request for %r, not one of %s — dropped", parts[1] if len(parts) > 1 else "", TARGETS)
        return None
    age = float(now()) - when
    if age > max_age_s or age < -max_age_s:
        logger.warning("restart request %.0f s old — dropped (written while no supervisor ran?)", age)
        return None
    return parts[1], (parts[2] if len(parts) > 2 else "?")


def _field(seg, key):
    return seg.get(key) if isinstance(seg, dict) else None


def arm_changed(shared_data, joint_num: int) -> str | None:
    """What differs between the drives RTI started with and the ones connected now, or None (the same, or not known:
    an RTI without the field, a drive not answered yet)."""
    start = _field(getattr(shared_data, "rti", None), "start_board_id")
    now = _field(getattr(shared_data, "motor", None), "motor_board_id")
    if start is None or now is None:
        return None
    started = [int(start[j]) & 0xFFFFFFFF for j in range(joint_num)]
    current = [int(now[j]) & 0xFFFFFFFF for j in range(joint_num)]
    if not any(current):
        return None
    if not any(started):
        return ("the drives report board ids now and did not when RTI started (firmware updated since?): restart the "
                "runtime to load them")
    differ = [j for j in range(joint_num) if current[j] and started[j] and current[j] != started[j]]
    if not differ:
        return None
    # 2026-11-28 (the third arm plugged in): J1-J3's board-id requests were lost in the CAN queue that had filled
    # while no arm was connected, and "J4, J5, J6: a different drive" was shown — every drive that HAS answered being
    # another one is another arm; the ones not answered yet are named
    same = [j for j in range(joint_num) if current[j] and current[j] == started[j]]
    if not same and len(differ) >= 2:
        unread = [j for j in range(joint_num) if not current[j]]
        waiting = f" ({', '.join(f'J{j + 1}' for j in unread)} not answered yet)" if unread else ""
        return (f"a different arm is connected than the one RTI started with{waiting}: restart the runtime to load it "
                f"(its torque constants, its start-up checks)")
    return (f"{', '.join(f'J{j + 1}' for j in differ)}: a different drive than when RTI started: restart the runtime "
            f"to load it")
