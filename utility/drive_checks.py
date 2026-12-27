"""Two checks of the drives at RTI's start (2026-11-17, user; TODO/driver_110_rtb15_plan.md "The 110 re-check").

- Gains: after the start-up parameter read (utility/drive_params.py) every drive should hold the gains and limits RTI
  sent it (parameters 8-17: Kpp, Kpv, Kiv, Kpiq, Kiiq, KP, KD, the velocity, current and voltage limits; and on the
  joints 18, brake on idle — review D12, 2026-11-20 —, 51, the speed estimate, where the robot XML sets one — T8,
  2026-12-01 —, 50, its kind, the same — 2026-12-03 —, and 94, the setpoint run-on time, the same — 2026-12-10; a
  drive whose firmware has no parameter 94 is not judged on it; and 101, the drive's own speed limit in torque and
  PD modes, the same — 2026-12-26, the user: it changes with freedrive, so RTI sends it,
  utility/drive_speed_limit.py). When a homing ran during the read, every value but
  the current limit is judged (2026-12-12, without_homing_limit; before, none was). One that holds another value lost
  a config frame (or was changed by someone else since):
  J<n>:GAINS_MISMATCH_WARNING, with both values in the log. A check only — the tick-50 / 150 / 300 re-send block stays
  exactly as it is; a joint found coasting is sent brake again, one without its speed estimate or current gains is
  sent those again, one without its setpoint run-on time or its speed limit is sent that again (RTI).
- Kept settings (2026-12-15): what a drive keeps in its own flash and RTI never sends: 105, the speed loop's
  anti-windup, 104, the d current that follows the load, and 102, an encoder table in force (drive firmware 112).
  The robot XML says what it expects per joint (<drive_anti_windup>, <drive_load_d_current>, <drive_encoder_table>;
  none = not checked). A new or replaced drive starts without them:
  J<n>:DRIVE_SETTING_WARNING, the log names each value. A check only: nothing is written to a drive.
- Product: the identity reply's product (1 STEPFOC, 2 Spectral Micro) against the robot / gripper XML's <driver_type>.
  A drive that is not the product the XML describes runs other gains in other units: J<n>:DRIVE_PRODUCT_MISMATCH, a
  hard error re-raised every tick — the arm cannot be enabled until the drive or the XML is fixed and RTI restarts.
- Gripper tool id (2026-11-17, user: a mismatch = a stop): the gripper drive's tool id (parameter 1, in its identity
  reply every ~4 s) against the gripper XML's <tool_id> — 1 SSG-48, 11-33 an MSG (tens = rail 100 / 150 / 200 mm,
  units = motor 21.5 / 40 / 60 mm), 200-254 a custom gripper. Another id: GRIPPER:GRIPPER_TOOL_MISMATCH, a hard error
  (the gripper XML's tool length, mass and collision model would be wrong for every move); 0 = not stored yet, a note.
  RTI checks it about once a second (RTI.py _gripper_tool_check), so storing the id clears it at once.
Pure functions; RTI runs the first two once (RTI.py _drive_checks_at_start). The gains are checked again whenever a
drive comes back after a disconnect (utility/reconnect_check.py, 2026-12-16).
"""
from __future__ import annotations

import math

PRODUCT_IDS = {"stepfoc": 1, "spectral-bldc": 2}
PRODUCT_NAMES = {1: "STEPFOC", 2: "Spectral Micro"}
GAIN_NUMBERS = (6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 50, 51, 94, 101)
GAIN_NAMES = {6: "watchdog time (ms)", 8: "Kpp", 9: "Kpv", 10: "Kiv", 11: "Kpiq", 12: "Kiiq", 13: "KP", 14: "KD",
              15: "velocity limit", 16: "current limit", 17: "voltage limit", 18: "brake on idle", 50: "speed estimate's kind",
              51: "speed estimate (Hz)", 94: "setpoint run-on (ms)", 101: "speed limit in torque and PD modes (ticks/s)"}
# Parameter 6, the drive's CAN watchdog time: judged after a reconnect (2026-12-16, utility/reconnect_check.py); the
# start-up check does not ask for it.
WATCHDOG_MS = 6
# Parameter 51, the speed estimate (T8, 2026-12-01), and 50, its kind (2026-12-03): sent to a joint only when its robot
# XML sets them; the speed and current loops are tuned with them. A joint found without them, or without its current
# gains, is sent all of them again (RTI).
SPEED_ESTIMATE = 51
SPEED_ESTIMATE_KIND = 50
SPEED_AND_CURRENT = frozenset({11, 12, SPEED_ESTIMATE_KIND, SPEED_ESTIMATE})
# Parameter 18, brake on idle: 1 = brake (phases shorted), 0 = coast. RTI asserts brake on every JOINT at its start
# and after a reconnect (communication/can_message_handlers.send_brake_on_idle); firmware 110 restores a SAVED coast
# at power-up, so a lost frame would leave J2 / J3 dropping at every idle. Checked with the gains since review D12
# (2026-11-20); the gripper is not sent it, so not judged.
BRAKE_ON_IDLE = 18
BRAKE = 1.0
# Parameter 94, how long the drive's setpoint runs on between two commands, ms (drive firmware 111; 2026-12-10): sent
# to a joint only when its robot XML sets <setpoint_run_on_ms>. The drive keeps it in RAM only, 0 at power-up; a joint
# found with another value is sent it again (RTI). A drive on firmware before 111 has no parameter 94 — it answers the
# read "no such parameter" and ignores the write: not a lost frame, so not judged (without_missing_in_firmware).
SETPOINT_RUN_ON = 94
SINCE_FIRMWARE_111 = frozenset({SETPOINT_RUN_ON})
# Parameter 16, the current limit: the one value a homing changes on a drive (robotics/homing: its own limit for the
# approach and the stall, RTI's back after each joint, sent with RTI's own velocity limit). A gripper's firmware
# calibration pushes with a limit of its own and leaves 16 alone (drive firmware 110, Calibrate_gripper).
CURRENT_LIMIT = 16
VELOCITY_LIMIT = 15


# The settings a drive keeps itself (firmware 112): {parameter: (the robot XML's config key, its name in the log)}
ENCODER_TABLE = 102
KEPT = {105: ("motor_drive_anti_windup", "speed loop anti-windup"),
        104: ("motor_drive_load_d_current", "d current with the load"),
        ENCODER_TABLE: ("motor_drive_encoder_table", "encoder table")}
# 101: the speed above which the drive itself brakes a joint in torque and PD modes (freedrive too), in motor
# ticks/s. Without it only RTI's OVERSPEED check, which disables the arm, limits a soft joint that runs away. A kept
# setting from 2026-12-18 to 2026-12-26; since then RTI sends it (the robot XML's <drive_pd_speed_limit>; in
# freedrive <drive_freedrive_speed_limit>: utility/drive_speed_limit.py), so it is judged with the gains.
PD_SPEED_LIMIT = 101


def held_voltage_limit(sent_mv: float) -> float:
    """What a drive holds after RTI sent `sent_mv` as its voltage limit: 0 = the supply voltage, anything else is
    raised to at least 6000 mV (the firmware's floor)."""
    v = float(sent_mv)
    return 0.0 if v == 0 else max(v, 6000.0)


def sent_values(KPP, KPV, KIV, KPIQ, KIIQ, KP, KD, velocity_limit, Ilim, voltage_limit, brake=None,
                speed_estimate=None, speed_estimate_kind=None, setpoint_run_on=None, pd_speed_limit=None) -> dict:
    """{parameter number: the value the drive should hold} from what RTI sends one drive. `brake`: BRAKE for a joint
    (RTI sends it brake on idle), None for a drive it is not sent to (the gripper) — then parameter 18 is not judged.
    `speed_estimate`: the joint's speed estimate in Hz; None / NaN = not sent — then parameter 51 is not judged.
    `speed_estimate_kind`: its kind (0 / 1 / 2); None / NaN = not sent — then parameter 50 is not judged.
    `setpoint_run_on`: the joint's setpoint run-on time in ms; None / NaN = not sent — then parameter 94 is not
    judged. `pd_speed_limit`: the drive's own speed limit in torque and PD modes IN FORCE, motor ticks/s (the
    freedrive value while the arm is in freedrive); None / NaN = not sent — then parameter 101 is not judged."""
    out = {8: float(KPP), 9: float(KPV), 10: float(KIV), 11: float(KPIQ), 12: float(KIIQ), 13: float(KP),
           14: float(KD), 15: float(velocity_limit), 16: float(Ilim), 17: held_voltage_limit(voltage_limit)}
    if brake is not None:
        out[BRAKE_ON_IDLE] = float(brake)
    if speed_estimate is not None and math.isfinite(float(speed_estimate)):
        out[SPEED_ESTIMATE] = float(int(speed_estimate))
    if speed_estimate_kind is not None and math.isfinite(float(speed_estimate_kind)):
        out[SPEED_ESTIMATE_KIND] = float(int(speed_estimate_kind))
    if setpoint_run_on is not None and math.isfinite(float(setpoint_run_on)):
        out[SETPOINT_RUN_ON] = float(int(setpoint_run_on))
    if pd_speed_limit is not None and math.isfinite(float(pd_speed_limit)):
        out[PD_SPEED_LIMIT] = float(int(pd_speed_limit))
    return out


def without_missing_in_firmware(sent: dict, unknown) -> dict:
    """`sent` without the parameters newer firmware added (SINCE_FIRMWARE_111) that this drive answered "no such
    parameter" for (`unknown`: the numbers it answered so): its firmware is older and ignored their write, which is
    neither a lost frame nor a read that failed. Every other number stays — a drive that does not know a gain or a
    limit is a fault to show."""
    return {n: v for n, v in sent.items() if not (n in SINCE_FIRMWARE_111 and n in unknown)}


def without_homing_limit(sent: dict) -> dict:
    """`sent` without the current limit (CURRENT_LIMIT, parameter 16), for a start-up read taken while a homing ran
    (2026-12-12): the drive may then hold the homing's limit or RTI's, both right. Every other value is judged as
    without a homing. A new dict; `sent` is not changed."""
    return {n: v for n, v in sent.items() if n != CURRENT_LIMIT}


def gains_mismatches(sent: dict, held: dict) -> list:
    """[(number, sent, held)] for each parameter the drive holds with another value (float32 on the drive: compared
    to 1e-5 relative). A parameter not read (held None) is not judged."""
    out = []
    for num in GAIN_NUMBERS:
        h = held.get(num)
        if h is None or num not in sent:
            continue
        s = float(sent[num])
        if not math.isclose(float(h), s, rel_tol=1e-5, abs_tol=1e-9):
            out.append((num, s, float(h)))
    return out


def kept_values(cfg: dict, joint: int) -> dict:
    """{parameter number: the value} the robot XML expects this joint's drive to keep itself (KEPT). Not in it: a
    value the XML does not give, and an encoder table it does not ask for (0) — a drive that has one is fine."""
    out = {}
    for n, (key, _name) in KEPT.items():
        values = cfg.get(key)
        v = float(values[joint]) if values is not None else float("nan")
        if math.isfinite(v) and not (n == ENCODER_TABLE and v == 0):
            out[n] = v
    return out


def kept_mismatches(kept: dict, held: dict) -> list:
    """What this drive holds otherwise, in words, one text per setting; a value not read (not in `held`) is not
    judged. The encoder table counts only as 1, a table in force (0 none, 10-13 the last write was refused)."""
    return [(f"no encoder table in force (reads {held[n]:g})" if n == ENCODER_TABLE else
             f"{KEPT[n][1]} {held[n]:g} (expected {v:g})")
            for n, v in kept.items() if n in held and float(held[n]) != v]


def product_mismatch(driver_type, product_id) -> str | None:
    """Why a drive is not the product its XML declares, or None (also when either is unknown: no declaration, no
    identity reply)."""
    want = PRODUCT_IDS.get(str(driver_type or "").strip().lower())
    if want is None or product_id is None:
        return None
    if int(product_id) == want:
        return None
    return (f"the drive reports {PRODUCT_NAMES.get(int(product_id), f'product {product_id}')}, the XML's "
            f"<driver_type> says {driver_type}")


MSG_RAILS_MM = {1: 100, 2: 150, 3: 200}
MSG_MOTORS_MM = {1: "21.5", 2: "40", 3: "60"}
TOOL_STATES = {"none": 0, "unknown": 1, "unset": 2, "match": 3, "mismatch": 4}


def tool_name(tool_id) -> str:
    """A tool id in words: 'none' (0), 'SSG-48' (1), 'MSG, 150 mm rail, 21.5 mm motor' (21), 'custom 200' (200-254),
    'unknown 7' (anything else)."""
    t = int(tool_id)
    if t == 0:
        return "none"
    if t == 1:
        return "SSG-48"
    if t // 10 in MSG_RAILS_MM and t % 10 in MSG_MOTORS_MM:
        return f"MSG, {MSG_RAILS_MM[t // 10]} mm rail, {MSG_MOTORS_MM[t % 10]} mm motor"
    if 200 <= t <= 254:
        return f"custom {t}"
    return f"unknown {t}"


def tool_check(xml_id, drive_id) -> tuple:
    """(state, text) of the gripper drive's tool id against the gripper XML's: 'none' (the XML declares no id: nothing
    to check), 'unknown' (the drive has not said yet), 'unset' (the drive holds 0: not stored yet), 'match',
    'mismatch'."""
    if xml_id is None:
        return "none", "the gripper XML declares no <tool_id>: not checked"
    if drive_id is None:
        return "unknown", "the gripper drive has not reported its tool id yet"
    xml_id, drive_id = int(xml_id), int(drive_id)
    if drive_id == 0:
        return "unset", (f"the gripper drive has no tool id stored: store {xml_id} ({tool_name(xml_id)}) from the "
                         f"Gripper tab or store_gripper_tool_id()")
    if drive_id == xml_id:
        return "match", f"the gripper drive's tool id {drive_id} ({tool_name(drive_id)}) matches the gripper XML"
    return "mismatch", (f"the gripper drive's tool id is {drive_id} ({tool_name(drive_id)}); the gripper XML says "
                        f"{xml_id} ({tool_name(xml_id)})")
