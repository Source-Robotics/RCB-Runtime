"""The PID Config tab's values and actions: the gains every drive runs, and the tuner that sends one joint's gains.

No NiceGUI here. `values` reads shared memory and gives the two tables' rows as the tab shows them. The tuner's fields
are the page's (its widgets' values); what is here is the list of fields with their ranges (`GAINS`), which joint the
fields were loaded for, where a load takes its numbers from (what the drive runs, in shared memory, or the robot XML),
each limit field's ceiling (the joint's robot XML value) and what Apply sends — or why it sends nothing. The drawing
code (nicegui_test.py today) owns the widgets and how a message is shown.

The tuner is for the arm's joints only: `set_pid_gains` refuses the gripper's drive (its gains are on the Drive
parameters tab, saved to its gripper XML).

Checked by dummy_test_scripts/test_gui_settings_tabs_core.py against a recording of the page before the split.
"""
import math

import gui_page_core as page_core
from utility.drive_params import READ

# The tuner's fields: (key = set_pid_gains' argument, label, motor_config's key, min, max, step, number format).
GAINS = (
    ("KPP",    "KPP (Pos P)",     "cfg_KPP",             0.0,   1000.0,    1.0,   "%.1f"),
    ("KPV",    "KPV (Vel P)",     "cfg_KPV",             0.0,      2.0,  0.001,   "%.4f"),
    # 6 decimals: KIV is an integral gain and useful values sit well below the old 0.001 step, which quantised
    # anything finer away (the bound slider shares this step). The Motor tab already displayed KIV to 6 dp, so this
    # also makes the tuner and the table agree.
    ("KIV",    "KIV (Vel I)",     "cfg_KIV",             0.0,      2.0, 0.000001, "%.6f"),
    # Same treatment as KIV above, and for the same reason: the shipped values are 0.012, which step=1.0 could not
    # reach at all and "%.1f" rendered as "0.0" — the field could neither show nor set what the driver was running.
    ("KPIQ",   "KPIQ (Cur P)",    "cfg_KPIQ",            0.0,    500.0, 0.000001, "%.6f"),
    ("KIIQ",   "KIIQ (Cur I)",    "cfg_KIIQ",            0.0,    500.0, 0.000001, "%.6f"),
    ("KP",     "KP (Imp P)",      "cfg_KP",              0.0,    500.0,  0.001,   "%.4f"),
    ("KD",     "KD (Imp D)",      "cfg_KD",              0.0,     10.0, 0.0001,   "%.6f"),
    # The three limits' max is the selected joint's robot XML value (`limit_bounds`, 2026-12-05): the XML is the
    # ceiling nobody exceeds (CLAUDE.md "Limits live in the robot XML"). The fixed 2800 / 12000 here were older than
    # the 18-22 V tunes: a field clamps on blur, so touching J2's 22000 mV made it 12000.
    ("Ilim",   "Ilim (mA)",       "cfg_Ilim",            0.0,   2800.0,  100.0,   "%.0f"),
    ("vel_lim", "Vel Lim (t/s)",  "cfg_velocity_limit",  0.0, 120000.0, 1000.0,   "%.0f"),
    # 0 = use VBUS (a mode, not a limit) — min must be 0 so a VBUS-configured joint displays honestly. Anything
    # between 0 and 6000 is floored to 6000 on apply.
    ("vlim",   "V Lim (mV, 0=VBUS)", "cfg_voltage_limit", 0.0, 24000.0,  100.0,   "%.0f"),
)
LIMIT_XML = {"Ilim": "Ilim", "vel_lim": "velocity_limit", "vlim": "voltage_limit"}   # limit field -> robot XML motor_<name>
ESTIMATE_DEFAULT = (2, 60.0)    # the speed estimate (kind, Hz) shown when neither the drive nor the robot XML gives one
READ_BACK_S = 0.5               # after an estimate was sent, the drive's parameters are read back this much later
NOT_LOADED_TEXT = ("The fields were not this joint's: they are loaded from it now — check them, then Apply "
                   "again.")
NO_LIMIT_TEXT = ("Not sent: the current limit is 0 (the drives had not reported their values when this "
                 "page loaded?) — press Load from Robot.")


# ── the two tables ────────────────────────────────────────────────

def voltage_limit_text(value) -> str:
    """A voltage limit for the tables. 0 is the drive's "use VBUS" mode, not a 0 mV limit: shown as such, never as a
    bare zero."""
    return "VBUS" if float(value) == 0.0 else f"{float(value):.0f}"


def values(shared, joints) -> dict:
    """What the two tables show, from shared memory (what RTI last sent each drive): `joints`, one row per joint
    drive, and `gripper`, one row; each row a dict keyed by the columns' fields."""
    config = shared.motor_config
    return {
        "joints": [{
            "joint": f"J{i+1}",
            "KPP": f"{config['cfg_KPP'][i]:.4f}",
            "KPV": f"{config['cfg_KPV'][i]:.6f}",
            "KIV": f"{config['cfg_KIV'][i]:.6f}",
            "KPIQ": f"{config['cfg_KPIQ'][i]:.6f}",
            "KIIQ": f"{config['cfg_KIIQ'][i]:.6f}",
            "KP": f"{config['cfg_KP'][i]:.4f}",
            "KD": f"{config['cfg_KD'][i]:.6f}",
            "Ilim": f"{config['cfg_Ilim'][i]:.0f}",
            "vel_lim": f"{config['cfg_velocity_limit'][i]:.0f}",
            "vlim": voltage_limit_text(config["cfg_voltage_limit"][i]),
        } for i in range(joints)],
        "gripper": [{
            "joint": "Gripper",
            "KPP": f"{config['cfg_gripper_KPP'][0]:.4f}",
            "KPV": f"{config['cfg_gripper_KPV'][0]:.6f}",
            "KIV": f"{config['cfg_gripper_KIV'][0]:.6f}",
            "KPIQ": f"{config['cfg_gripper_KPIQ'][0]:.6f}",
            "KIIQ": f"{config['cfg_gripper_KIIQ'][0]:.6f}",
            "KP": f"{config['cfg_gripper_KP'][0]:.4f}",
            "KD": f"{config['cfg_gripper_KD'][0]:.6f}",
            "Ilim": f"{config['cfg_gripper_Ilim'][0]:.0f}",
            "vel_lim": f"{config['cfg_gripper_velocity_limit'][0]:.0f}",
            "vlim": voltage_limit_text(config["cfg_gripper_voltage_limit"][0]),
        }],
    }


# ── the tuner ─────────────────────────────────────────────────────

def new_tuner() -> dict:
    """What the tuner's fields were loaded for, one per page: `joint` (0 = J1; None before the first load) and
    `estimate`, the DRIVE's speed estimate (kind, Hz) at that load.

    The fields are loaded FOR a joint and Apply sends them only to that joint (review 2026-11-18 G1, SAFETY: they
    were once loaded for J1 only, and Apply sent J1's gains and current limit to whichever joint was selected). The
    estimate is sent only when the fields differ from the one remembered here: the drive's value comes from RTI's
    parameter read, which can be older than the gains', so an untouched estimate is never re-sent."""
    return {"joint": None, "estimate": None}


def limit_bounds(xml_cfg, joint) -> dict:
    """Each limit field's ceiling for `joint` (0 = J1): its robot XML value, as {field key: max}. A limit the XML does
    not give, or gives as 0 or not a number, is left out: that field keeps the ceiling it has."""
    bounds = {}
    for key, xml_key in LIMIT_XML.items():
        try:
            value = float(xml_cfg[f"motor_{xml_key}"][joint])
        except (KeyError, TypeError, ValueError, IndexError):
            continue
        if math.isfinite(value) and value > 0:
            bounds[key] = value
    return bounds


def xml_estimate(xml_cfg, joint) -> tuple:
    """(kind, Hz) of the joint's speed estimate in the robot XML; None for one the XML does not set."""
    out = []
    for key in ("speed_estimate_kind", "speed_estimate_hz"):
        try:
            value = float(xml_cfg[f"motor_{key}"][joint])
            out.append(None if math.isnan(value) else value)
        except (KeyError, TypeError, ValueError, IndexError):
            out.append(None)
    return tuple(out)


def estimate(shared, xml_cfg, joint, from_drive) -> tuple:
    """The speed estimate to show for `joint`, as (kind, Hz): the robot XML's, and with `from_drive` what the drive
    holds (parameters 50 and 51 in RTI's last parameter read) where that was read. ESTIMATE_DEFAULT fills what
    neither gives."""
    kind, hz = xml_estimate(xml_cfg, joint)
    if from_drive:
        rti = shared.rti
        params = rti["drive_params"]
        states = rti["drive_params_state"]
        if int(states[joint * 256 + 50]) == READ:
            kind = float(params[joint * 256 + 50])
        if int(states[joint * 256 + 51]) == READ:
            hz = float(params[joint * 256 + 51])
    return (int(kind) if kind is not None else ESTIMATE_DEFAULT[0],
            float(hz) if hz is not None else ESTIMATE_DEFAULT[1])


def load_from_robot(shared, xml_cfg, tuner, joint) -> dict:
    """The fields for `joint` from what its drive runs: {"gains": {key: value}, "estimate": (kind, Hz)} for the page
    to put in its fields. The tuner remembers the joint and the estimate."""
    config = shared.motor_config
    loaded = {"gains": {key: float(config[shm_key][joint]) for key, _label, shm_key, *_ in GAINS},
              "estimate": estimate(shared, xml_cfg, joint, from_drive=True)}
    tuner["estimate"] = loaded["estimate"]
    tuner["joint"] = joint
    return loaded


def load_default(shared, xml_cfg, tuner, joint) -> dict:
    """The fields for `joint` from the robot XML, as `load_from_robot` gives them. The estimate shown is the XML's,
    but the tuner remembers the DRIVE's: so Apply sends the XML's estimate when the drive holds another."""
    loaded = {"gains": {key: float(xml_cfg[shm_key.replace("cfg_", "motor_", 1)][joint])
                        for key, _label, shm_key, *_ in GAINS},
              "estimate": estimate(shared, xml_cfg, joint, from_drive=False)}
    tuner["estimate"] = estimate(shared, xml_cfg, joint, from_drive=True)
    tuner["joint"] = joint
    return loaded


def apply(page, tuner, joint, joint_base, gains, estimate_now) -> dict:
    """Send the fields to `joint` (0 = J1; `joint_base` is added for the robot's joint number).

    `gains`: {key: value} for every GAINS key, as the fields hold them; `estimate_now`: the estimate fields as
    (kind, Hz). The estimate is sent, the two values together, only when it differs from the one the tuner
    remembers. Returns {"result", "message", "read_back"}:

    - "sent": `set_pid_gains` went out. `read_back` True: the estimate went too — call `read_back()` after
      READ_BACK_S, so the page shows what the drive holds now.
    - "not_loaded": the fields were loaded for another joint. Nothing is sent; the page loads this joint's values
      and the user checks them first (`message`).
    - "no_limit": every value is 0 or the current limit is 0 (the drives had not reported when the page loaded).
      Nothing is sent: it would zero the joint's gains (`message`)."""
    gains = dict(gains)
    if tuner["estimate"] is not None and estimate_now != tuner["estimate"]:
        gains["speed_est_kind"], gains["speed_est"] = estimate_now     # the two together (set_pid_gains)
    if tuner["joint"] != joint:
        return {"result": "not_loaded", "message": NOT_LOADED_TEXT, "read_back": False}
    if not any(float(value) for value in gains.values()) or float(gains.get("Ilim", 0.0)) <= 0.0:
        return {"result": "no_limit", "message": NO_LIMIT_TEXT, "read_back": False}
    number = joint + joint_base
    page_core.send(page, lambda robot: robot.set_pid_gains(number, **gains), "set_pid_gains")
    if "speed_est" in gains:
        tuner["estimate"] = estimate_now
        return {"result": "sent", "message": "", "read_back": True}
    return {"result": "sent", "message": "", "read_back": False}


def read_back(page, joint, joint_base) -> None:
    """Ask the robot to read the drive parameters of `joint` (0 = J1) again. A background poll, not a person's
    action: it does not restart the page's idle clock."""
    number = joint + joint_base
    page_core.page_sender(page).submit(lambda robot: robot.read_drive_parameters(number),
                                       label="read_drive_parameters")
