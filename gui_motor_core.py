"""The Motor tab's values: what each joint drive reports and what RTI sent it, as the dashboard shows them.

No NiceGUI here. `values` reads shared memory and gives the tab's four tables as rows, the kind of command pack RTI
sent, and per drive whether it is connected and which error flags it raises — each with what it MEANS
(gui_page_core.OK / FAULT), never a colour. The drawing code (nicegui_test.py today) owns the widgets and the colours.

The three small texts every drive readout shares (`kt_source_text`, `board_text`, `idle_text`) are here too: the
Gripper tab shows the same for the gripper's drive (gui_gripper_core.py).

The tab sends nothing: there are no actions. Checked by dummy_test_scripts/test_gui_gripper_motor_core.py against a
recording of the page before the split.
"""
from gui_page_core import FAULT, OK

# A drive's error flags as the badge names them, in the badge's order: shared-memory key -> short name.
ERROR_FLAGS = (("motor_temperature_error", "TEMP"), ("motor_encoder_error", "ENC"), ("motor_vbus_error", "VBUS"),
               ("motor_driver_error", "DRV"), ("motor_velocity_error", "VEL"), ("motor_current_error", "CUR"),
               ("motor_estop_error", "ESTOP"), ("motor_watchdog_error", "WD"))


# ── texts every drive readout shares ───────────────────────────────────────────────────────────────────────────────

def kt_source_text(value) -> str:
    """Where a Kt value came from: read off the motor over CAN, or the XML fallback (the motor did not answer, or
    kt_source=xml). Resolved once at startup by utility/kt_init.py."""
    return "CAN" if float(value) else "XML"


def board_text(arr, i=0) -> str:
    """A drive's board id (parameter 86) as 8 hex digits; --- when not read (0) or when shared memory has no such
    field yet (`arr` None)."""
    if arr is None or not int(arr[i]):
        return "---"
    return f"{int(arr[i]) & 0xFFFFFFFF:08X}"


def idle_text(arr, i=0) -> str:
    """What a drive does when it is idle, from shared memory (data/update_shared_data.idle_brake_code): brake, coast,
    or --- (not read yet, firmware before 109, or `arr` None: a dashboard started before the field existed)."""
    if arr is None:
        return "---"
    return {2: "brake", 1: "coast"}.get(int(arr[i]), "---")


def sent_text(value) -> str:
    """A value RTI put on the wire, as a whole number; — when the channel was not commanded (NaN), which is
    different from a commanded 0."""
    return "—" if value != value else str(int(value))       # value != value is the NaN test


def error_badge(names) -> dict:
    """A drive's error badge from the names of the flags it raises: its text and what it means."""
    if names:
        return {"text": "ERR: " + ", ".join(names), "status": FAULT}
    return {"text": "NO ERRORS", "status": OK}


# ── the Motor tab ──────────────────────────────────────────────────────────────────────────────────────────────────

def pack_sent(shared) -> dict:
    """Which command pack RTI's dispatch sent this tick: `kind` is "pd" (the firmware's KP / KD impedance), "pid"
    (cascade PID, the current a feedforward) or None (nothing dispatched: homing owns its sends)."""
    pack = shared.rti["motor_pack_mode_sent"][0]
    if pack != pack:        # NaN
        return {"text": "not dispatched", "kind": None}
    if pack >= 0.5:
        return {"text": "data_pack_PD (firmware KP/KD impedance)", "kind": "pd"}
    return {"text": "data_pack_1 (cascade PID, Current = feedforward)", "kind": "pid"}


def drive_status(shared, i) -> dict:
    """Joint drive `i` (0 = J1): connected or not, and its error badge. A drive that is not connected shows no error
    badge (`errors["visible"]` False): its flags are stale."""
    motor = shared.motor
    connected = int(shared.rti["CAN_node_connection_error"][i]) == 0
    badge = {"visible": False}
    if connected:
        badge = {"visible": True, **error_badge([name for key, name in ERROR_FLAGS if motor[key][i]])}
    return {"connected": connected, "text": "CONNECTED" if connected else "DISCONNECTED",
            "status": OK if connected else FAULT, "errors": badge}


def values(shared, joints) -> dict:
    """Everything the Motor tab shows, from shared memory, for `joints` drives.

    `telemetry`, `sent`, `info`, `errors`: the four tables' rows (one dict per joint, keyed by the columns' fields);
    `pack`: `pack_sent`; `drives`: `drive_status` per joint."""
    motor = shared.motor
    idle, board = motor.get("motor_idle_brake"), motor.get("motor_board_id")
    return {
        "telemetry": [{
            "joint": f"J{i+1}",
            "pos": int(motor["motor_position"][i]),
            "spd": int(motor["motor_speed"][i]),
            "cur": int(motor["motor_current"][i]),
            "err": int(motor["global_motor_error"][i]),
            "HW": int(motor["HARDWARE_VERSION"][i]),
            "SW": int(motor["SOFTWARE_VERSION"][i]),
            "SN": int(motor["SERIAL_NUMBER"][i]),
            "idle": idle_text(idle, i),
            "board": board_text(board, i),
        } for i in range(joints)],
        # What was actually sent this tick, in motor space
        "sent": [{
            "joint": f"J{i+1}",
            "spos": sent_text(motor["motor_position_sent"][i]),
            "sspd": sent_text(motor["motor_speed_sent"][i]),
            "scur": sent_text(motor["motor_current_sent"][i]),
        } for i in range(joints)],
        "pack": pack_sent(shared),
        "info": [{
            "joint": f"J{i+1}",
            "temp": int(motor["motor_temperature"][i]),
            "volt": int(motor["motor_voltage"][i]),
            "kt": f"{motor['motor_Kt'][i]:.4f}",
            "kt_src": kt_source_text(motor["motor_Kt_source"][i]),
        } for i in range(joints)],
        "errors": [{
            "joint": f"J{i+1}",
            "temp": int(motor["motor_temperature_error"][i]),
            "enc": int(motor["motor_encoder_error"][i]),
            "vbus": int(motor["motor_vbus_error"][i]),
            "drv": int(motor["motor_driver_error"][i]),
            "vel": int(motor["motor_velocity_error"][i]),
            "cur": int(motor["motor_current_error"][i]),
            "estop": int(motor["motor_estop_error"][i]),
            "wd": int(motor["motor_watchdog_error"][i]),
            "cal": int(motor["motor_calibrated"][i]),
        } for i in range(joints)],
        "drives": [drive_status(shared, i) for i in range(joints)],
    }
