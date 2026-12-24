"""The Gripper tab's logic: what it shows of the gripper and its drive, and what its buttons send.

No NiceGUI here. Two kinds of function:

- values: `values` reads shared memory and gives every readout of the tab — the status row, the drive's health, its
  error flags, the jaws in SI units, the badges — as text, with what a badge MEANS (gui_page_core.OK / FAULT) or
  which state it names (`state`, `mode`), never a colour.
- actions: one function per control. Each takes the page (gui_page_core.new_page) and the page's gripper state
  (`state`, from `new_gripper`), and sends through `gui_page_core.send`.

The gripper is driven in "firmware mode": RTI sends the gripper pack every tick; a command here is the target
position (0 open - 255 closed), a speed, a current limit and the action flag (1 = move / hold, 0 = released).

The drawing code (nicegui_test.py today) owns the widgets and the colours. The Change-gripper card, the tool-id line
and the jaw view are their own modules. Checked by dummy_test_scripts/test_gui_gripper_motor_core.py against a
recording of the page before the split.
"""
import gui_page_core as page_core
from gui_motor_core import board_text, error_badge, idle_text, kt_source_text
from gui_page_core import FAULT, OK

MODE_CONFIRM_S = 1.0        # after a click on the Mode toggle, the display waits this long before it follows the robot
MODE_NAMES = {1: "motor", 2: "firmware"}       # rti['gripper_ctrl_mode']
MODE_CODES = {"motor": 1, "firmware": 2}
ERROR_FLAGS = (("gripper_timeout_error", "TIMEOUT"), ("gripper_estop_error", "ESTOP"), ("gripper_error", "FAULT"))


def new_gripper() -> dict:
    """One page's gripper state: what its three sliders hold, the action flag and direction of its last command, and
    the Mode toggle's bookkeeping (review G7, 2026-11-19): `syncing` while the display follows the robot (a change
    of the toggle then sends nothing), `clicked_at` the time of the last click."""
    return {"position": 0, "speed": 100, "current": 200,
            "action": 0,
            "last_dir": 0,          # +1 closing, -1 opening (set on each move)
            "syncing": False, "clicked_at": 0.0}


# ── values ─────────────────────────────────────────────────────────────────────────────────────────────────────────

def command_status(shared, state) -> dict:
    """The command status line: its text and which `state` it names — "off" (the firmware path is off: Mode is not
    firmware), "object" (the jaws met an object), "at_position", "moving" or "idle".

    From the gripper's own object-detection code (1 closing on an object, 2 opening on one, 3 at position — the
    firmware's codes since Spectral_BLDC 1.21), its action flag, and the direction of this page's last command."""
    detection = int(shared.gripper["gripper_object_detection"][0])
    action = int(shared.gripper["gripper_action"][0])
    if int(shared.rti["gripper_ctrl_mode"][0]) != 2:
        return {"text": "FIRMWARE PATH OFF", "state": "off"}
    if detection == 1:
        return {"text": "OBJECT DETECTED (closing)", "state": "object"}
    if detection == 2:
        return {"text": "OBJECT DETECTED (opening)", "state": "object"}
    if detection == 3:
        return {"text": "AT POSITION", "state": "at_position"}
    if action:
        direction = state["last_dir"]
        text = "GRIPPER CLOSING" if direction > 0 else "GRIPPER OPENING" if direction < 0 else "GRIPPER MOVING"
        return {"text": text, "state": "moving"}
    return {"text": "IDLE", "state": "idle"}


def values(shared, state, fmt) -> dict:
    """Everything the Gripper tab shows, from shared memory. `state` is this page's `new_gripper()`; `fmt(x,
    decimals=3)` is the page's number format (--- for a value that is not finite).

    `status_row`: the gripper status table's one row; `motor`: the drive's health as texts; `motor_errors_row`: the
    drive's error flags table's one row; `joint`: the jaws in SI units, actual / target / commanded; `tool`: the
    drive's tool id as RTI has it (for the tool-id line); `connection`, `mode` (`mode`: "motor", "firmware" or None;
    `toggle`: what the Mode toggle should show), `command` (`command_status`), `errors` (shown only while connected).
    """
    grip = shared.gripper
    rti = shared.rti
    connected = bool(rti["CAN_gripper_connected"][0])
    ctrl_mode = int(rti["gripper_ctrl_mode"][0])
    mode = MODE_NAMES.get(ctrl_mode)
    errors = {"visible": False}
    if connected:
        errors = {"visible": True, **error_badge([name for key, name in ERROR_FLAGS if grip[key][0]])}
    return {
        "status_row": {
            "pos": int(grip["gripper_position"][0]),
            "cur": int(grip["gripper_current"][0]),
            "act": int(grip["gripper_activated"][0]),
            "action": int(grip["gripper_action"][0]),
            "obj": int(grip["gripper_object_detection"][0]),
            "cal": int(grip["gripper_calibrated"][0]),
            "temp_err": int(grip["gripper_temperature_error"][0]),
            "timeout": int(grip["gripper_timeout_error"][0]),
            "err": int(grip["gripper_error"][0]),
            "estop": int(grip["gripper_estop_error"][0]),
        },
        "motor": {
            "position": str(int(grip["gripper_motor_position"][0])),
            "speed": str(int(grip["gripper_motor_speed"][0])),
            "current": str(int(grip["gripper_motor_current"][0])),
            "temperature": str(int(grip["gripper_motor_temperature"][0])),
            "voltage": str(int(grip["gripper_motor_voltage"][0])),
            "kt": f"{grip['gripper_motor_kt'][0]:.4f} ({kt_source_text(grip['gripper_motor_kt_source'][0])})",
            "hw_version": str(int(grip["gripper_motor_hw_version"][0])),
            "sw_version": str(int(grip["gripper_motor_sw_version"][0])),
            "serial": str(int(grip["gripper_motor_serial"][0])),
            "idle": idle_text(grip.get("gripper_motor_idle_brake")),
            "board": board_text(grip.get("gripper_motor_board_id")),
        },
        "tool": rti.get("gripper_tool"),
        "motor_errors_row": {
            "temp": int(grip["gripper_motor_temp_error"][0]),
            "enc": int(grip["gripper_motor_enc_error"][0]),
            "vbus": int(grip["gripper_motor_vbus_error"][0]),
            "drv": int(grip["gripper_motor_driver_error"][0]),
            "vel": int(grip["gripper_motor_velocity_error"][0]),
            "cur": int(grip["gripper_motor_current_error"][0]),
            "estop": int(grip["gripper_motor_estop_error"][0]),
            "wd": int(grip["gripper_motor_watchdog_error"][0]),
            "cal": int(grip["gripper_motor_calibrated"][0]),
        },
        "joint": {
            "position": fmt(grip["gripper_joint_position"][0], 4),
            "speed": fmt(grip["gripper_joint_speed"][0], 4),
            "force": fmt(grip["gripper_joint_force"][0]),
            "position_target": fmt(grip["gripper_joint_position_target"][0], 4),
            "speed_target": fmt(grip["gripper_joint_speed_target"][0], 4),
            "force_target": fmt(grip["gripper_joint_force_target"][0]),
            "position_commanded": fmt(grip["gripper_joint_position_commanded"][0], 4),
            "speed_commanded": fmt(grip["gripper_joint_speed_commanded"][0], 4),
            "force_commanded": fmt(grip["gripper_joint_force_commanded"][0]),
        },
        "connection": {"text": f"GRIPPER: {'CONNECTED' if connected else 'DISCONNECTED'}",
                       "status": OK if connected else FAULT},
        "mode": {"text": {"motor": "MOTOR MODE", "firmware": "FIRMWARE MODE"}.get(mode or "", "MODE: ---"), "mode": mode,
                 "toggle": "firmware" if ctrl_mode == 2 else "motor"},
        "command": command_status(shared, state),
        "errors": errors,
    }


def mode_sync_due(state, shown, wanted, now) -> bool:
    """The Mode toggle shows `shown` while the robot is in `wanted`: should the display follow the robot now? Not
    within MODE_CONFIRM_S of a click — the robot's answer may not be in shared memory yet, and the click would be
    undone."""
    return shown != wanted and now - state["clicked_at"] > MODE_CONFIRM_S


# ── actions ────────────────────────────────────────────────────────────────────────────────────────────────────────

def _send(page, state, position, label="gripper_set"):
    # The values are taken NOW: the sender runs the call later, and the state changes with the next click.
    pos, speed, current, action = int(position), state["speed"], state["current"], state["action"]
    page_core.send(page, lambda robot: robot.set_gripper(pos, speed, current, action), label)


def move(page, state, shared, position):
    """Move the jaws to `position` (0 open - 255 closed) with the sliders' speed and current. Open and Close pass 0
    and 255 (the full stroke on gripper firmware 110). The slider's position is NOT changed: Goto always sends what
    the slider shows, not the last button's target."""
    target = int(position)
    here = int(shared.gripper["gripper_position"][0])
    state["last_dir"] = 1 if target > here else (-1 if target < here else 0)
    state["action"] = 1
    _send(page, state, target)


def goto(page, state, shared):
    """Move the jaws to the position slider's value."""
    move(page, state, shared, state["position"])


def idle(page, state):
    """RELEASE: no active command. The action flag 0 puts the firmware in its idle branch — speed setpoint 0, and on
    a Spectral BLDC board the output stage is switched off too, so the jaws go limp and can be moved by hand; a
    STEPFOC board settles into a speed-0 hold instead."""
    state["last_dir"] = 0
    state["action"] = 0
    _send(page, state, state["position"], "gripper_stop")


def stop(page, state, shared):
    """HALT IN PLACE: hold the jaws where they are, still gripping.

    The firmware has no graceful stop: its only stop is the E-stop bit, which latches a fault that must be cleared
    before the gripper works again. So the stop is the position the jaws are at NOW as the new target, action flag 1:
    the firmware is already within tolerance of it and holds. Without a trustworthy reading (outside 1-254: an
    uncalibrated gripper reports 0, and commanding 0 would be read as FULLY OPEN and drive the jaws) it releases
    instead (`idle`)."""
    here = int(shared.gripper["gripper_position"][0])
    if not 1 <= here <= 254:
        idle(page, state)
        return
    state["last_dir"] = 0
    state["action"] = 1
    _send(page, state, here, "gripper_stop")


def calibrate(page):
    """Run the gripper mechanism's stroke calibration."""
    page_core.send(page, lambda robot: robot.gripper_calibrate(), "gripper_calibrate")


def set_mode(page, state, name, now) -> bool:
    """The Mode toggle changed to `name` ("motor" or "firmware") at time `now`. Sent only for a click: while the
    display is following the robot (`state["syncing"]`, set by the page around its own set_value) nothing is sent
    and False comes back — setting the toggle from code fires the same handler, and the 10 Hz display sync once sent
    commands nobody clicked (review G7)."""
    if state["syncing"]:
        return False
    state["clicked_at"] = now
    mode = MODE_CODES["firmware"] if name == "firmware" else MODE_CODES["motor"]
    page_core.send(page, lambda robot: robot.set_gripper_ctrl_mode(mode), "gripper_ctrl_mode")
    return True


def set_slider(state, key, value) -> str:
    """A slider moved: `key` is "position" (0-255), "speed" (0-255) or "current" (mA). Kept for the next command,
    nothing is sent. Returns the slider's label text."""
    state[key] = int(value)
    return str(int(value))
