"""Everything besides the gains that shapes a joint's control loops, one row per value (2026-12-05, the user: "to see
all those other values that affect our PID loops, so like Speed PLL, those filters that are on or off and all other
stuff"). Pure: the drive's parameter values (as RTI's parameter read left them in shared memory, utility/drive_params.py)
and the robot XML in, rows out; the dashboard's PID Config tab shows them (gui_loop_overview.py). Changing a value is
NOT done here (the user's choice): the speed estimate is edited with the gains in that tab's Tune Joint card, the
drive-only values in the Drive parameters tab (the arm disabled).

A row: {"group", "name", "drive", "reference", "what", "flag"} — the drive's value as text (or why there is none), the
value it should hold (the robot XML's for what RTI sends; the expected one for a drive-only value; "" when there is
none), one line on what it does, and why it is flagged ("" when it is not).

What is shown, per joint (firmware 110, parameter numbers of the joint firmware's constants.h):
  the speed the loops use      50 the estimate's kind, 51 its Hz — RTI sends both from the robot XML; flagged when
                               the drive holds another; with the delay the estimate adds at 10 Hz of motion
  setpoint and integral        74 the position input filter (Hz), 75 the speed integral's deadband (ticks), 90 the
                               integrators zeroed at every packet (0 / 1) — drive-only, saved in the drive's flash;
                               the user's decision (2026-12-04): 0 on every drive, flagged otherwise; 94 the setpoint's
                               run-on between commands (ms, firmware 111; RTI sends the robot XML's, flagged when the
                               drive holds another); 105 the speed loop's anti-windup (0 / 1, firmware 112; saved in the
                               drive, flagged when not the robot XML's <drive_anti_windup>)
  current loop                 its bandwidth (Hz) from KPIQ (11) and the motor's R (76) and L (77), as the firmware
                               computes it; 64 the commutation delay compensation (us, the firmware's default 166,
                               flagged otherwise); 58 the d-axis current (mA, 0: it makes heat, no torque); 104 the d
                               current that follows the load (mA per A, firmware 112; saved in the drive, flagged when
                               not the robot XML's <drive_load_d_current>: J5 200, where its grip is lost); 46 the current-sense zero in use (measured switching or not)
  anti-cogging and encoder     37 the anti-cogging mode (0 off, 1 harmonics, 2 table; velocity and position modes
                               only in firmware 110), 38 its scale (%), 45 the identified cogging current; 95 the
                               anti-cogging in PD and torque modes too (firmware 111); 53 the encoder table in use,
                               54 its error peak to peak, 102 a table written by the host (firmware 112: 0 none, 1 in
                               RAM, 10-13 the last write refused — flagged, and 0 where the robot XML's
                               <drive_encoder_table> expects one); plus what 79 says is in RAM / saved
  the drive's own trips        96 the overcurrent error (mA), 101 the speed limit in torque and PD modes, 103 the
                               overspeed cut-off (ticks/s and deg/s at the joint; 0 = off) — firmware 111 / 112, drive-
                               only; 101: flagged when neither the robot XML's <drive_pd_speed_limit> (2026-12-18)
                               nor its <drive_freedrive_speed_limit> (2026-12-26: RTI sends one or the other); 103:
                               the user's decision 2026-12-13, off (0) on every joint, flagged otherwise
  motor and timing             20 Kt (Nm/A), 78 pole pairs; the code's fast paths (71 reading, 72 PWM, 65 sin/cos);
                               the control interrupt's time (66-70, us) of the 160 us loop; 79 decoded (every bit the
                               joint firmware names up to 112, but 16-17: parameter 56's value)
and the host's own switches that add to the drive's loops (RTI's feedforwards, shared memory rti[]): gravity, inertia,
Coriolis, friction feedforward, friction compensation in freedrive.
"""
from __future__ import annotations

import cmath
import math

from utility.drive_params import ASKED, NO_ANSWER, NOT_READ, READ, SPEED_EST_KINDS, UNKNOWN, fmt
from utility.loop_analysis import LOOP_S, current_bandwidth

# The drive-only values the user decided (2026-12-04, TODO/loop_tuning_reevaluation_2026-12-02.md): 0 on every drive.
# 58, the d-axis current: 0 in normal running (a d current makes heat, no torque).
# 103 = 0 on every joint: the user's decision for firmware 112 (2026-12-13, TODO/firmware_112_rollout_plan.md §7). 105,
# 104 and 102 are the robot XML's since 2026-12-15 (utility/drive_checks.KEPT; RTI checks them at its start), 101
# since 2026-12-18 (RTI sends it since 2026-12-26: utility/drive_speed_limit.py).
EXPECTED = {74: 0.0, 75: 0.0, 90: 0.0, 58: 0.0, 103: 0.0}
COMM_DELAY_DEFAULT_US = 166.0       # the joint firmware's COMM_DELAY_DEFAULT_US (constants.h, bench 2026-11-08)
AVERAGE_LOOPS = 20                  # the speed estimate kind 0: the moving average of 20 control loops
DELAY_AT_HZ = 10.0                  # the motion frequency the estimate's delay is quoted at
COGGING_MODES = {0: "off", 1: "harmonics", 2: "table"}

# Parameter 79's bits (the joint firmware's FEAT_*): every one it names up to firmware 112 (the motor driver library
# 1.24's FEATURES), but 16-17, which hold parameter 56's value, not a switch.
FEATURE_BITS = (
    (0, "calibrated"),
    (1, "encoder table measured"),
    (2, "encoder table in use"),
    (3, "anti-cogging set in RAM"),
    (4, "anti-cogging on"),
    (5, "anti-cogging as the table"),
    (6, "anti-cogging set saved"),
    (7, "current-sense zero trim"),
    (8, "current-sense zero measured switching"),
    (9, "commutation delay compensation"),
    (10, "speed estimate is a PLL"),
    (11, "fast reading"),
    (12, "fast PWM"),
    (13, "fast sin/cos"),
    (14, "input filter on"),
    (15, "integral deadband on"),
    (18, "setpoint runs on between commands"),
    (19, "anti-cogging in PD and torque modes"),
    (20, "a calibration is running"),
    (21, "the encoder table is being measured"),
    (22, "the anti-cogging is being identified"),
    (23, "runs after the calibration pending"),
    (24, "a sound is playing"),
    (25, "overcurrent error armed"),
    (26, "the offset check is running"),
    (27, "speed limit in torque and PD modes"),
    (28, "encoder table written by the host"),
    (29, "speed error threshold set"),
    (30, "d current follows the load"),
    (31, "speed loop anti-windup"),
)

# The host's switches (rti[] keys) that add to what the drives' loops do, with what each adds.
HOST_SWITCHES = (
    ("gravity_comp_enabled", "gravity feedforward",
     "the gravity model's torque at the measured pose, as the current feedforward of every packet"),
    ("inertia_comp_enabled", "inertia feedforward",
     "M(q) x the commanded acceleration (EXEC / JOG planned, RTI the stream's)"),
    ("coriolis_comp_enabled", "Coriolis feedforward", "C(q, qd) x the commanded speed"),
    ("friction_ff_enabled", "friction feedforward",
     "the friction model on the commanded speed (EXEC / JOG / RTI) in PID control, off as shipped; in PD it is always on"),
    ("friction_comp_enabled", "friction compensation (freedrive)",
     "the friction model in IDLE freedrive only; off at every start"),
)

_STATE_TEXT = {NOT_READ: "not read", UNKNOWN: "unknown to this firmware", NO_ANSWER: "no answer", ASKED: "asking…"}


def estimate_delay_ms(kind: int, hz: float, at_hz: float = DELAY_AT_HZ) -> float:
    """The delay [ms] the drive's speed estimate adds to a motion at `at_hz` (the phase lag over the angular
    frequency). Kind 2, the direct PLL: (2ws + w^2) / (s^2 + 2ws + w^2); kind 1, the PLL whose speed is its
    integrator: w^2 / (s + w)^2; kind 0, the moving average of 20 loops: 9.5 loops (constant). w = 2 pi hz. NaN for an
    unknown kind or a frequency that is not above 0."""
    if kind == 0:
        return (AVERAGE_LOOPS - 1) / 2.0 * LOOP_S * 1000.0
    if kind not in (1, 2) or not (hz > 0.0 and at_hz > 0.0):
        return float("nan")
    w, s = 2.0 * math.pi * hz, 1j * 2.0 * math.pi * at_hz
    h = (2.0 * w * s + w * w) / (s * s + 2.0 * w * s + w * w) if kind == 2 else w * w / (s + w) ** 2
    return -cmath.phase(h) / (2.0 * math.pi * at_hz) * 1000.0


def features(bits: float) -> list:
    """The names of parameter 79's bits that are set (FEATURE_BITS), in bit order."""
    b = int(bits) & 0xFFFFFFFF
    return [name for bit, name in FEATURE_BITS if b & (1 << bit)]


def _xml(xml_cfg: dict, key: str, joint: int):
    """The robot XML's value of motor_<key> for this joint, or None."""
    try:
        v = float(xml_cfg[f"motor_{key}"][joint])
    except (KeyError, TypeError, ValueError, IndexError):
        return None
    return None if math.isnan(v) else v


def _same(a: float, b: float) -> bool:
    return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-9)


def _reader(values, states, base: int):
    """got(n) / val(n) / text(n, show) over one drive's slots: whether n was read, its value, its text (or why there
    is none)."""
    def got(n):
        return int(states[base + n]) == READ

    def val(n):
        return float(values[base + n])

    def text(n, show=None):
        if not got(n):
            return _STATE_TEXT.get(int(states[base + n]), "not read")
        return show(val(n)) if show else fmt(n, val(n))

    return got, val, text


def _speed_rows(add, got, val, text, joint: int, xml_cfg: dict):
    """The speed the loops use: 50 / 51, which RTI sends from the robot XML."""
    g = "The speed the loops use"
    kind_xml, hz_xml = _xml(xml_cfg, "speed_estimate_kind", joint), _xml(xml_cfg, "speed_estimate_hz", joint)
    flag = ""
    if got(50) and kind_xml is not None and not _same(val(50), kind_xml):
        flag = "the drive holds another kind than the robot XML"
    add(g, "speed estimate kind (50)", text(50, lambda v: f"{int(v)} {SPEED_EST_KINDS.get(int(v), '?')}"),
        "" if kind_xml is None else f"XML {int(kind_xml)} {SPEED_EST_KINDS.get(int(kind_xml), '?')}",
        "the speed the speed loop, PD's D term and the CAN reply use: 0 the average of 20 loops, 1 a PLL (smooth, "
        "lags), 2 the direct PLL (no lag, more of the encoder's noise)", flag)
    flag = ""
    if got(51) and hz_xml is not None and not _same(val(51), hz_xml):
        flag = "the drive holds another Hz than the robot XML"
    delay = ""
    if got(50) and got(51):
        d = estimate_delay_ms(int(val(50)), val(51))
        if math.isfinite(d):
            delay = f" — {d:.2f} ms late at {DELAY_AT_HZ:g} Hz of motion"
    add(g, "speed estimate Hz (51)", text(51, lambda v: f"{v:g} Hz{delay}"),
        "" if hz_xml is None else f"XML {hz_xml:g} Hz",
        "the PLL's natural frequency: lower = less noise and more delay (kind 0 ignores it)", flag)


def _deg_s(xml_cfg: dict, joint: int, ticks_s: float) -> str:
    """' = N deg/s at the joint' for a motor speed in ticks/s (the robot XML's encoder bits and gear ratio), or ''."""
    try:
        bits, ratio = float(xml_cfg["motor_encoder"][joint]), float(xml_cfg["gear_ratio"][joint])
    except (KeyError, TypeError, ValueError, IndexError):
        return ""
    if not (bits > 0.0 and ratio > 0.0):                    # NaN fails too
        return ""
    return f" = {ticks_s / 2.0 ** bits * 360.0 / ratio:.0f} deg/s at the joint"


def _setpoint_rows(add, got, val, text, joint: int, xml_cfg: dict):
    """The setpoint and the integral: 74 / 75 / 90, drive-only (saved in the drive); 94, which RTI sends from the
    robot XML; 105, which the drive keeps itself (the robot XML says what it expects)."""
    g = "Setpoint and integral"
    for n, name, unit, what in (
            (74, "position input filter (74)", " Hz",
             "smooths the position setpoint between RTI's 4 ms packets (position and PD modes); 0 = off. On J1, "
             "20 Hz cut the 250 Hz current 14x but grew its ~28 Hz wobble at speed (2026-12-04)"),
            (75, "speed integral deadband (75)", " ticks",
             "the speed integral ignores this much position error (position mode); 0 = off"),
            (90, "reset integrals every packet (90)", "",
             "1 zeroes the speed and current integrators at every setpoint packet (the integral never builds up); "
             "0 = off")):
        flag = "" if not got(n) or _same(val(n), EXPECTED[n]) else "not 0, the decided value on every drive"
        add(g, name, text(n, lambda v, u=unit: f"{v:g}{u}"), f"expected {EXPECTED[n]:g}{unit}", what, flag)
    run_on = _xml(xml_cfg, "setpoint_run_on_ms", joint)
    flag = ""
    if got(94) and run_on is not None and not _same(val(94), run_on):
        flag = "the drive holds another time than the robot XML"
    add(g, "setpoint run-on (94)", text(94, lambda v: "0 = off" if v == 0 else f"{v:g} ms"),
        "XML not sent (the drive keeps its own)" if run_on is None else f"XML {run_on:g} ms",
        "for how long, at most, the position setpoint runs on at the commanded speed between two of RTI's commands, "
        "so the setpoint is no staircase (its steps were a 250 Hz line in the current); 0 = it stands still "
        "(firmware 111; in RAM only, RTI sends it at every start and reconnect)", flag)
    want = _xml(xml_cfg, "drive_anti_windup", joint)
    flag = "" if not got(105) or want is None or _same(val(105), want) else "not what the robot XML expects"
    add(g, "speed loop anti-windup (105)", text(105, lambda v: {0: "0 off", 1: "1 on"}.get(int(v), f"{v:g}")),
        "" if want is None else f"XML {'1 on' if want else '0 off'}",
        "the speed integral stops growing while the loop's output sits at the current limit, so a joint pushed off "
        "its position (or held at the limit) goes less far past it when let go; what the integral gathered before "
        "the limit stays (firmware 112; saved in the drive)", flag)


def _current_rows(add, got, val, text, joint: int, xml_cfg: dict):
    """The current loop: its bandwidth (11, 76, 77), 64, 58, 104 (the robot XML says what it expects), 46."""
    g = "Current loop"
    if got(11) and got(76) and got(77) and val(76) > 0 and val(77) > 0:
        r_ohm, l_h = val(76) / 1000.0, val(77) / 1e6
        bw = f"{current_bandwidth(val(11), r_ohm, l_h):.0f} Hz (KPIQ {val(11):g}, R {r_ohm:g} ohm, L {l_h * 1000:g} mH)"
    else:
        bw = "not read"
    add(g, "current loop bandwidth (11, 76, 77)", bw, "",
        "what KPIQ stands for with the motor's R and L, as the firmware computes it (parameter 49)")
    flag = ""
    if got(64) and not _same(val(64), COMM_DELAY_DEFAULT_US):
        flag = "not the firmware's default"
    add(g, "commutation delay compensation (64)", text(64, lambda v: f"{v:g} us"),
        f"default {COMM_DELAY_DEFAULT_US:g} us",
        "turns the voltage ahead by the time it takes to reach the motor (matters at speed); 0 = off", flag)
    flag = "" if not got(58) or _same(val(58), EXPECTED[58]) else "not 0: a d-axis current only heats the motor"
    add(g, "d-axis current (58)", text(58, lambda v: f"{v:g} mA"), "expected 0 mA",
        "a current that makes no torque (field weakening / tests only)", flag)
    want = _xml(xml_cfg, "drive_load_d_current", joint)
    flag = "" if not got(104) or want is None or _same(val(104), want) else "not what the robot XML expects"
    add(g, "d current that follows the load (104)",
        text(104, lambda v: "0 = off" if v == 0 else f"{v:g} mA per A of the torque current"),
        "" if want is None else f"XML {want:g}",
        "a d current that grows with the torque current, so the rotor keeps its grip at speed (J5: 200 where it lost "
        "it); 0-500, low-passed 5 ms, taken back near the voltage limit (firmware 112; per joint, saved in the drive)",
        flag)
    add(g, "current-sense zero in use (46)",
        text(46, lambda v: {0: "0 the bridge-off zero", 1: "1 the zero measured switching"}.get(int(v), f"{v:g}")), "",
        "which measured zero the current readings subtract")


def _cogging_rows(add, got, val, text, joint: int, xml_cfg: dict):
    """Anti-cogging and the encoder table: 37 / 38 / 45 / 53 / 54 / 102, with what 79 says."""
    g = "Anti-cogging and encoder"
    feats = set(features(val(79))) if got(79) else set()
    have = (" — a set in RAM" + (", saved" if "anti-cogging set saved" in feats else ", NOT saved")
            if "anti-cogging set in RAM" in feats else (" — no set identified" if got(79) else ""))
    add(g, "anti-cogging mode (37)", text(37, lambda v: f"{int(v)} {COGGING_MODES.get(int(v), '?')}{have}"), "",
        "a current per rotor angle against the motor's cogging; firmware 110 adds it in velocity and position "
        "modes only (not PD, not torque)")
    add(g, "anti-cogging scale (38)", text(38, lambda v: f"{v:g} %"), "", "how much of the identified set is applied")
    add(g, "identified cogging current (45)", text(45, lambda v: f"{v / 10:g} mA rms"), "",
        "what the last identification found (0 = none since power-up)")
    add(g, "anti-cogging in PD and torque modes (95)", text(95, lambda v: {0: "0 off", 1: "1 on"}.get(int(v), f"{v:g}")),
        "", "1 adds the anti-cogging in PD and torque modes too (firmware 111)")
    measured = (" — a table measured" if "encoder table measured" in feats else " — no table measured") if got(79) \
        else ""
    add(g, "encoder table in use (53)", text(53, lambda v: f"{int(v)}{measured}"), "",
        "1 corrects the encoder with its measured table (less speed-estimate noise)")
    add(g, "encoder error peak to peak (54)", text(54, lambda v: f"{v / 100:g} deg of the shaft"), "",
        "what the measured table corrects")
    want = _xml(xml_cfg, "drive_encoder_table", joint)
    flag = ""
    if got(102) and val(102) >= 10:
        flag = "the last table write was refused"
    elif got(102) and want and not _same(val(102), 1.0):
        flag = "no table, the robot XML expects one"
    add(g, "encoder table from the host (102)", text(102, _host_table_text), "XML 1 a table" if want else "",
        "a table the host measured and wrote (the robot's encoder-table tool); taking it switches the anti-cogging "
        "off (firmware 112; saved by a save)", flag)


def _host_table_text(v: float) -> str:
    """102: 0 none, 1 a host's table in RAM, 10-13 the last write refused (the drive's code)."""
    if v == 0:
        return "0 none"
    if v == 1:
        return "1 a host's table in RAM"
    return f"{v:g} the last write refused" if v >= 10 else f"{v:g}"


def _trip_rows(add, got, val, text, joint: int, xml_cfg: dict):
    """The drive's own limits and trips: 96 / 101 / 103 (firmware 111 / 112), drive-only."""
    g = "The drive's own limits and trips"

    def speed(v):
        return "0 = off" if v == 0 else f"{v:g} ticks/s{_deg_s(xml_cfg, joint, v)}"

    add(g, "overcurrent error (96)", text(96, lambda v: "0 = off" if v == 0 else f"{v:g} mA"), "",
        "the drive stops with an error when its current goes over this (firmware 111; in RAM only)")
    want = _xml(xml_cfg, "drive_pd_speed_limit", joint)
    free = _xml(xml_cfg, "drive_freedrive_speed_limit", joint)       # the same parameter in freedrive (2026-12-26)
    held_ok = (not got(101) or want is None or _same(val(101), want)
               or (free is not None and _same(val(101), free)))
    flag = "" if held_ok else "not what the robot XML expects"
    add(g, "speed limit in torque and PD modes (101)", text(101, speed),
        "" if want is None else f"XML {speed(want)}" + ("" if free is None else f"; in freedrive {speed(free)}"),
        "above this speed the drive itself brakes the joint in torque and PD modes, without an error; position "
        "control does not use it (firmware 111). RTI sends the robot XML's value, and its freedrive value while the "
        "arm is in freedrive", flag)
    flag = "" if not got(103) or _same(val(103), EXPECTED[103]) else "not 0, off on every joint (decided)"
    add(g, "overspeed cut-off (103)", text(103, speed), "expected 0 = off",
        "the drive stops driving with an error when its speed stays above this for 1 ms while it drives (not in "
        "idle); it then brakes or coasts and does not hold, so never as a test on J2 / J3 (firmware 112; saved by "
        "a save)", flag)


def _motor_rows(add, got, val, text, angle):
    """The motor and the drive's timing: 20 / 78, the motor angle (61), the interrupt's time (66-70), 79 decoded."""
    g = "Motor and timing"
    add(g, "Kt (20)", text(20, lambda v: f"{v:.4g} Nm/A"), "", "torque per amp of q current (the drive's value)")
    add(g, "pole pairs (78)", text(78), "", "electrical turns per motor turn (cogging and the commutation)")
    add(g, "motor angle offset (61)", text(61, lambda v: f"{v:g} ({v / 10:.1f} deg electrical)"), angle[0],
        "the angle between the encoder and the motor; wrong = a weak, rough motor. Calibrated in the Mastering tab",
        angle[1])
    fast = [(71, "reading"), (72, "PWM"), (65, "sin/cos")]
    if any(got(n) for n, _ in fast):
        shown = ", ".join(f"{name} {'on' if val(n) else 'off'}" if got(n) else f"{name} {text(n)}" for n, name in fast)
    else:
        shown = text(71)
    add(g, "fast paths (71, 72, 65)", shown, "",
        "how the drive's code reaches the hardware: 71 the ADC and the encoder's SPI by register, 72 the PWM registers "
        "written directly (both 1 by default), 65 sin/cos from an integer table (0 by default); on = less interrupt "
        "time")
    parts = (66, 67, 68, 69, 70)
    if all(got(n) for n in parts):
        us = sum(val(n) for n in parts) / 10.0
        loop = f"{us:.1f} us of {LOOP_S * 1e6:.0f} us ({us / (LOOP_S * 1e6) * 100:.0f} %)"
    else:
        loop = "not read"
    add(g, "control interrupt time (66-70)", loop, "",
        "the loops, the transforms, the reads and the capture each loop: the room left for more work")
    add(g, "in force (79)", (", ".join(features(val(79))) or "none") if got(79) else text(79), "",
        "what the drive says is in RAM and running")


def drive_rows(joint: int, values, states, xml_cfg: dict, slots: int = 256, angle=("", "")) -> list:
    """The rows of one joint's drive (joint counted from 0; its CAN node). values / states: rti['drive_params'] /
    rti['drive_params_state'] (index node * slots + number), or stand-ins. `angle`: the motor angle's calibration as
    (what it should be, why it is not) texts (utility/motor_angle.py)."""
    got, val, text = _reader(values, states, joint * slots)
    rows = []

    def add(group, name, drive, reference, what, flag=""):
        rows.append({"group": group, "name": name, "drive": drive, "reference": reference, "what": what,
                     "flag": flag})

    _speed_rows(add, got, val, text, joint, xml_cfg)
    _setpoint_rows(add, got, val, text, joint, xml_cfg)
    _current_rows(add, got, val, text, joint, xml_cfg)
    _cogging_rows(add, got, val, text, joint, xml_cfg)
    _trip_rows(add, got, val, text, joint, xml_cfg)
    _motor_rows(add, got, val, text, angle)
    return rows


def host_rows(rti) -> list:
    """The host's switches (HOST_SWITCHES) as rows: on / off from rti[] (a mapping of name -> array, or stand-ins)."""
    rows = []
    for key, name, what in HOST_SWITCHES:
        try:
            on = float(rti[key][0]) >= 0.5
            drive = "on" if on else "off"
        except (KeyError, IndexError, TypeError, ValueError):
            drive = "?"
        rows.append({"group": "Host (RTI's feedforwards)", "name": name, "drive": drive, "reference": "",
                     "what": what, "flag": ""})
    return rows
