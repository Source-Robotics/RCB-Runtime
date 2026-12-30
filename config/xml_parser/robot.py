"""The robot XML (+ its gripper XML) as one config dict — load_full_robot_config() — with the fallbacks for
fields a robot XML may omit (motion limits, per-mode limits, voltage limit) kept in one place, as
CLAUDE.md asks: consumers read one resolved value.

Split out of the single-file config/xml_parser.py on 2026-10-03 (refactor Phase 4); definitions moved verbatim.
"""

from __future__ import annotations

from collections.abc import Iterable
import logging
logger = logging.getLogger("config")  # docs/logging.md "Logger names"
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from config.xml_parser.xml_access import (
    get_active_gripper, get_all_strings, get_all_values, get_child_float, get_float_value, get_gripper_value,
    get_gripper_values, get_joint_count, get_robot_name, load_gripper_element, parse_robot_config,
)
from config.xml_parser.walls import get_freedrive_walls
from config.xml_parser.homing import parse_homing_sequence


def load_software_joint_limits(xml_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """(negative, positive) software joint limits in rad from a robot XML, NaN where absent.

    For the kinematic model (robots/PAR6.py), which needs the limits but not the rest of the
    config — so the model's qlim is read from the XML instead of being a hand-typed copy of it.
    """
    _, joints = parse_robot_config(xml_path)
    return (get_all_values(joints, 'software_joint_limit_negative'),
            get_all_values(joints, 'software_joint_limit_positive'))


def get_safety_config(root: ET.Element) -> dict:
    """Read the <safety> block from the robot XML with sensible defaults.

    The robot-SPECIFIC safety numbers. The monitor's robot-independent policy (on/off switches,
    windows, margins) is <safety_monitor> in config/system.xml. The keys utility/safety_checks.py
    run_safety_checks() read (joint-velocity/temperature/current-spike/vibration thresholds and the
    check_* flags) were removed with it on 2026-09-30: that function was never called.
    """
    safety = root.find("safety")
    return {
        # TCP translational speed limit, m/s. 0 = disabled. ONE number, two consumers:
        # the RTI handler's Cartesian velocity cap (prevention) and the safety monitor's
        # TCP_OVERSPEED check (detection) — sharing the key is what keeps the preventer and
        # the detector from ever disagreeing about the limit.
        "max_tcp_velocity": get_child_float(safety, "max_tcp_velocity", 0.0),
        # The most a streaming PC may widen the SOFT_RTI command watchdog to, in SECONDS. Hard RTI
        # has no such knob: its 40 ms can only be tightened. SOFT_RTI is position-only, and a
        # stale position target converges and holds — which is what makes any widening safe. The
        # declared rate's own 3 intervals always stay allowed. See motion/rti_handler.py
        # DEFAULT_SOFT_TIMEOUT_CEILING_S. The handler clamps it to [40 ms, 1.0 s].
        "max_soft_rti_timeout": get_child_float(safety, "max_soft_rti_timeout", 0.25),
        # How far past a SOFT limit the MEASURED position may go before the safety monitor trips
        # OUT_OF_RANGE. Smaller than the soft-to-hard margin (5 deg on most PAR6 joints).
        "joint_limit_tolerance_deg": get_child_float(safety, "joint_limit_tolerance_deg", 2.0),
        # How far past a HARD limit (an endstop) the MEASURED position may read before BEYOND_ENDSTOP
        # (homing invalidated). Generous on purpose (user decision 2026-10-01): homing differs between
        # robots and an endstop hit hard reads a few degrees past it (J3 read 2.5 deg past the XML value
        # after a hand pushed through its freedrive wall). Only a reading no real arm reaches means the
        # reference is wrong. Missing in a robot XML -> 10.
        "endstop_tolerance_deg": get_child_float(safety, "endstop_tolerance_deg", 10.0),
        # The heaviest payload set_payload accepts (utility/payload.py). Missing -> 1.0 kg, a placeholder, not a
        # rating: the robot XML should carry the real number.
        "max_payload_kg": get_child_float(safety, "max_payload_kg", 1.0),
    }


# Derivation constants for motion limits absent from a robot XML. Kept here rather than
# inline so the fallback formula has one home and matches what PAR6.xml documents.
_DERIVED_ACCEL_TIME_S = 0.5    # ramp time EXEC (ACCEL_TIME) and JOG already assume


_DERIVED_JERK_FACTOR = 50.0   # accel reaches full scale in ~20 ms; see robots/PAR6.xml joint 0 for why not ruckig's 3x (too slow) or a 500x factor (inert at a 4 ms tick)


_DERIVED_TRQ_RATE_PER_TAU = 11.5   # torque-rate-to-peak-torque ratio; a motion-smoothness limit, well below the electrical ceiling


def _exec_tool_limits(root: ET.Element, max_tcp_velocity: float) -> dict:
    """Read <exec_tool_limits>: what the TOOL may do on EXEC's straight-line (Cartesian) moves.

    The per-mode tier of the tool's limits, as <exec_limits> is of a joint's: <safety><max_tcp_velocity> is the
    ceiling for the whole machine, this block is what EXEC's linear moves ask for within it. Returns

        speed          m/s    the most the tool travels   (<speed>)
        turning_speed  rad/s  the most the tool turns     (<turning_speed>)

    0 = no cap: only the joint limits slow a linear move, as before the block existed. The rules of the per-mode
    tier (_fill_mode_limit_defaults): a missing block or value takes the ceiling when one is set (so a set
    <max_tcp_velocity> also caps the linear moves), a speed above the ceiling is clamped with a warning, and a value
    that is no number or below 0 counts as missing, with a warning. The turning speed has no ceiling key.
    """
    return _tool_limits(root, "exec_tool_limits", max_tcp_velocity)


def _jog_tool_limits(root: ET.Element, max_tcp_velocity: float) -> dict:
    """Read <jog_tool_limits>: the TOOL's top speed in a Cartesian jog (robotics/jog.py set_jog_cartesian).

    The per-mode tier of the tool's limits for JOG, as <exec_tool_limits> is for EXEC's linear moves, with the same
    two values and the same rules (_tool_limits). They are what 100 % of the jog speed means:

        speed          m/s    the tool along a straight line   (<speed>)
        turning_speed  rad/s  the tool turning about its point (<turning_speed>)

    0 (a missing block or value, with no ceiling set) = no Cartesian jog of that kind: the jog handler refuses it by
    name. A robot XML written before the block existed has no Cartesian jog until it says a speed.
    """
    return _tool_limits(root, "jog_tool_limits", max_tcp_velocity)


def _tool_limits(root: ET.Element, name: str, max_tcp_velocity: float) -> dict:
    """One per-mode block of the tool's limits, <`name`>: {"speed": m/s, "turning_speed": rad/s}, 0 = not set.

    The rules of the per-mode tier (_fill_mode_limit_defaults): a missing block or value takes the ceiling
    <safety><max_tcp_velocity> when one is set, a speed above the ceiling is clamped with a warning, and a value that
    is no number or below 0 counts as missing, with a warning. The turning speed has no ceiling key."""
    block = root.find(name)
    out = {}
    for tag in ("speed", "turning_speed"):
        value = get_child_float(block, tag, 0.0)
        if not (math.isfinite(value) and value >= 0.0):
            logger.warning("robot XML <%s><%s> is %r, no number at or above 0 — read as not set.", name, tag, value)
            value = 0.0
        out[tag] = value
    ceiling = float(max_tcp_velocity) if math.isfinite(max_tcp_velocity) and max_tcp_velocity > 0.0 else 0.0
    if ceiling > 0.0:
        if out["speed"] > ceiling:
            logger.warning("robot XML <%s><speed> is %.4g m/s, above the ceiling "
                           "<safety><max_tcp_velocity>=%.4g — clamped. A per-mode block can lower a limit, never "
                           "raise it.", name, out["speed"], ceiling)
        if out["speed"] <= 0.0 or out["speed"] > ceiling:
            out["speed"] = ceiling
    return out


def _fill_motion_limit_defaults(cfg: dict) -> dict:
    """Fill any NaN acceleration / jerk / torque-rate limit with a derived value.

    These three fields are optional so robot XMLs written before them still load. A NaN
    reaching the rate limiter would silently disable it for that joint (every comparison
    against NaN is False), which is the failure mode this exists to prevent.

    Derivations, in order of how much they should be trusted:
      torque rate — from real motor specs (kt, Ilim, gear ratio, efficiency) scaled by a
                    published industrial ratio. Defensible as-is.
      acceleration — from the ramp-time convention already baked into EXEC and JOG. NOT
                    physically derived; the true limit is available-torque / effective-
                    inertia and is pose-dependent.
      jerk        — a multiple of acceleration, so it inherits acceleration's weakness.

    Mutates cfg in place and returns it.
    """
    import numpy as _np

    vel = _np.asarray(cfg['joint_velocity_limit'], dtype=float)
    accel = _np.asarray(cfg['joint_acceleration_limit'], dtype=float)
    jerk = _np.asarray(cfg['joint_jerk_limit'], dtype=float)
    trq_rate = _np.asarray(cfg['torque_rate_limit'], dtype=float)

    # Some robot XMLs (INDIGO, SKAR) only carry the MOTOR-space Velocity_limit in ticks/s
    # and no joint_velocity_limit at all, which would leave the accel fallback with nothing
    # to work from. Convert: ticks/s -> motor rad/s (2*pi / 2^encoder) -> joint rad/s (/gear).
    # Verified against PAR6, which specifies both: 80000 ticks/s, 14-bit, 6.4:1 -> 4.79 rad/s
    # vs its declared 4.8.
    if _np.isnan(vel).any():
        vel = _np.where(
            _np.isnan(vel),
            (_np.asarray(cfg['motor_velocity_limit'], dtype=float)
             * (2.0 * _np.pi / _np.power(2.0, _np.asarray(cfg['motor_encoder'], dtype=float)))
             / _np.asarray(cfg['gear_ratio'], dtype=float)),
            vel)

    derived_accel = vel / _DERIVED_ACCEL_TIME_S
    accel = _np.where(_np.isnan(accel), derived_accel, accel)

    jerk = _np.where(_np.isnan(jerk), accel * _DERIVED_JERK_FACTOR, jerk)

    peak_torque = (_np.asarray(cfg['motor_kt'], dtype=float)
                   * _np.asarray(cfg['motor_Ilim'], dtype=float) / 1000.0
                   * _np.asarray(cfg['gear_ratio'], dtype=float)
                   * _np.asarray(cfg['gear_efficiency'], dtype=float))
    trq_rate = _np.where(_np.isnan(trq_rate), peak_torque * _DERIVED_TRQ_RATE_PER_TAU, trq_rate)

    # Review K6 (2026-11-20): the speed derived above is the ceiling too — it was computed for the acceleration default
    # and then dropped, so INDIGO / SKAR kept a NaN joint_velocity_limit that every clamp passed (and EXEC's / RTI's
    # per-mode speed limits, filled from it below, were NaN as well). validate_robot_config refuses any NaN left.
    cfg['joint_velocity_limit'] = vel
    cfg['joint_acceleration_limit'] = accel
    cfg['joint_jerk_limit'] = jerk
    cfg['torque_rate_limit'] = trq_rate
    return cfg


# Per-mode limit -> (cfg key, which hardware ceiling it may not exceed).
# EXEC has no jerk/torque-rate entry on purpose: nothing outside RTI reads either, so an
# EXEC copy would be a field with no reader.
_MODE_LIMIT_MAP = {
    'exec': [('velocity', 'exec_velocity_limit', 'joint_velocity_limit'),
             ('acceleration', 'exec_acceleration_limit', 'joint_acceleration_limit'),
             ('jerk', 'exec_jerk_limit', 'joint_jerk_limit'),
             # how hard a Stop / a Pause brakes the joint (2026-12-08; motion/exec_handler.py)
             ('stop_acceleration', 'exec_stop_acceleration_limit', 'joint_acceleration_limit')],
    'rti':  [('velocity', 'rti_velocity_limit', 'joint_velocity_limit'),
             ('acceleration', 'rti_acceleration_limit', 'joint_acceleration_limit'),
             ('jerk', 'rti_jerk_limit', 'joint_jerk_limit'),
             ('torque_rate', 'rti_torque_rate_limit', 'torque_rate_limit')],
}


def _fill_mode_limit_defaults(cfg: dict) -> dict:
    """Resolve per-mode <exec_limits> / <rti_limits> against the hardware ceiling.

    The <joint_*_limit> fields are what the ARM survives. A per-mode block says what one
    mode should ask for WITHIN that, so the two are not the same kind of number and must not
    be allowed to merge: a mode may lower a limit, never raise it.

    Two rules, both deliberate:

      MISSING -> the ceiling. A robot XML written before per-mode blocks existed keeps
        behaving exactly as it did, and a half-filled block only overrides what it states.

      ABOVE THE CEILING -> clamped, with a warning. Silently honouring it would let an
        edit to a mode block raise a hardware limit, which is the whole thing this split
        exists to prevent. Silently ignoring it would leave the operator believing a number
        that is not in force. Clamp and say so.

    Mutates cfg in place and returns it.
    """
    import numpy as _np

    for mode, entries in _MODE_LIMIT_MAP.items():
        for _tag, key, ceiling_key in entries:
            ceiling = _np.asarray(cfg[ceiling_key], dtype=float)
            vals = _np.asarray(cfg.get(key, _np.full_like(ceiling, _np.nan)), dtype=float)
            vals = _np.where(_np.isnan(vals), ceiling, vals)

            over = vals > ceiling
            if over.any():
                for i in _np.where(over)[0]:
                    logger.warning(
                        "robot XML %s joint %d is %.4g, above the hardware limit %s=%.4g — "
                        "clamped. A per-mode block can lower a limit, never raise it.",
                        key, int(i), float(vals[i]), ceiling_key, float(ceiling[i]))
                vals = _np.minimum(vals, ceiling)

            cfg[key] = vals

    # A Stop brakes at least as hard as EXEC's own moves (2026-12-08): below that a path's own braking would be harder
    # than the Stop, and a Stop pressed during it could not be followed. Raised, with a warning.
    accel, stop = cfg['exec_acceleration_limit'], cfg['exec_stop_acceleration_limit']
    for i in _np.where(stop < accel)[0]:
        logger.warning("robot XML exec_stop_acceleration_limit joint %d is %.4g, below exec_acceleration_limit=%.4g — "
                       "raised to it. A Stop brakes at least as hard as a move.", int(i), float(stop[i]), float(accel[i]))
    cfg['exec_stop_acceleration_limit'] = _np.maximum(stop, accel)
    return cfg


# How a joint STOPS (2026-12-11, TODO/smooth_stop_plan.md D1): one <stop_limits> block per joint, read by every mode's
# controlled stop. Two kinds: SMOOTH (the normal stop: stop(), pause(), IDLE while moving, RTI's clean stop) and QUICK
# (the shortest distance under control: RTI's link lost / refused command, a program's stop(kind="quick")). Both brake
# along the path with a jerk ramp; neither is instant. Missing values (an XML from before the block):
#   smooth_acceleration <- <exec_limits><stop_acceleration> (itself <- the ceiling)   smooth_jerk <- <exec_limits><jerk>
#   quick_acceleration  <- smooth_acceleration                                       quick_jerk  <- quick_acceleration /
#   QUICK_STOP_RAMP_S (full braking in ~30 ms — a ramp, not a step).
# Above the ceiling -> clamped with a warning (a stop asks for less than the arm survives, never more); an acceleration
# below EXEC's own -> raised with a warning (a stop brakes at least as hard as a move, else a Stop pressed during a
# move's own braking could not be followed).
QUICK_STOP_RAMP_S = 0.030
STOP_LIMIT_KEYS = (('smooth_acceleration', 'stop_smooth_acceleration_limit', 'joint_acceleration_limit'),
                   ('smooth_jerk', 'stop_smooth_jerk_limit', 'joint_jerk_limit'),
                   ('quick_acceleration', 'stop_quick_acceleration_limit', 'joint_acceleration_limit'),
                   ('quick_jerk', 'stop_quick_jerk_limit', 'joint_jerk_limit'))


def _fill_stop_limit_defaults(cfg: dict) -> dict:
    """Resolve the <stop_limits> block per joint: the fallbacks above, clamped to the ceilings, accelerations raised to
    EXEC's. Runs after _fill_mode_limit_defaults (the fallbacks are EXEC's resolved values). Mutates cfg, returns it."""
    import numpy as _np

    def given(key, fallback):
        vals = _np.asarray(cfg.get(key, _np.full_like(fallback, _np.nan)), dtype=float)
        return _np.where(_np.isnan(vals), fallback, vals)

    smooth_a = given('stop_smooth_acceleration_limit', _np.asarray(cfg['exec_stop_acceleration_limit'], dtype=float))
    smooth_j = given('stop_smooth_jerk_limit', _np.asarray(cfg['exec_jerk_limit'], dtype=float))
    quick_a = given('stop_quick_acceleration_limit', smooth_a)
    quick_j = given('stop_quick_jerk_limit', quick_a / QUICK_STOP_RAMP_S)
    resolved = {'stop_smooth_acceleration_limit': smooth_a, 'stop_smooth_jerk_limit': smooth_j,
                'stop_quick_acceleration_limit': quick_a, 'stop_quick_jerk_limit': quick_j}
    exec_a = _np.asarray(cfg['exec_acceleration_limit'], dtype=float)
    for tag, key, ceiling_key in STOP_LIMIT_KEYS:
        vals = resolved[key]
        ceiling = _np.asarray(cfg[ceiling_key], dtype=float)
        for i in _np.where(vals > ceiling)[0]:
            logger.warning("robot XML <stop_limits><%s> joint %d is %.4g, above the hardware limit %s=%.4g — clamped. A "
                           "stop can ask for less than the arm survives, never more.", tag, int(i), float(vals[i]),
                           ceiling_key, float(ceiling[i]))
        vals = _np.minimum(vals, ceiling)
        if tag.endswith('acceleration'):
            for i in _np.where(vals < exec_a)[0]:
                logger.warning("robot XML <stop_limits><%s> joint %d is %.4g, below exec_acceleration_limit=%.4g — "
                               "raised to it. A stop brakes at least as hard as a move.", tag, int(i), float(vals[i]),
                               float(exec_a[i]))
            vals = _np.maximum(vals, exec_a)
        cfg[key] = vals
    for i in _np.where((cfg['stop_quick_acceleration_limit'] < cfg['stop_smooth_acceleration_limit'])
                       | (cfg['stop_quick_jerk_limit'] < cfg['stop_smooth_jerk_limit']))[0]:
        logger.warning("robot XML <stop_limits> joint %d: the quick stop is softer than the smooth one (acceleration "
                       "%.4g < %.4g or jerk %.4g < %.4g) — the 'quick' stop then takes the longer way", int(i),
                       float(cfg['stop_quick_acceleration_limit'][i]), float(cfg['stop_smooth_acceleration_limit'][i]),
                       float(cfg['stop_quick_jerk_limit'][i]), float(cfg['stop_smooth_jerk_limit'][i]))
    return cfg


# Motor/gripper voltage limit in mV, used when an XML predates the <voltage_limit> tag.
# 0 means "use VBUS" on the driver side, so it is a valid value and cannot be the missing marker.
DEFAULT_VOLTAGE_LIMIT_MV = 6000.0


# Hard floor for a REAL voltage limit. 0 is exempt — it is the driver's "use VBUS" sentinel, not
# a low limit. So the rule is: 0, or >= MIN_VOLTAGE_LIMIT_MV. Nothing in between ever reaches a
# driver. Enforced in three places so no path can get under it — XML load, live edits (RTI's
# set_pid_gains), and the CAN send itself. A GUI minimum alone would not be a guarantee: an XML
# value or a robotclient call could still ask for less.
MIN_VOLTAGE_LIMIT_MV = 6000.0

# Ceiling (2026-11-15): drive firmware 109+ takes 0..60000 mV over CAN, and Spectral_BLDC 1.21 raises inside the send on
# more — a set_pid_gains value above it would have ended RTI at the next configuration send (the reconnect reload).
MAX_VOLTAGE_LIMIT_MV = 60000.0


def clamp_voltage_limit(value: float | np.ndarray) -> float | np.ndarray:
    """The single definition of the voltage-limit rule, used by every path that can set one.

    0 passes through untouched — it tells the driver to use VBUS, so it is a mode, not a limit.
    Any other value (including negatives) is clamped UP to MIN_VOLTAGE_LIMIT_MV, because an
    under-limited motor cannot hold or move properly, and DOWN to MAX_VOLTAGE_LIMIT_MV, the most a
    drive accepts. Accepts a scalar or an array.
    """
    arr = np.asarray(value, dtype=float)
    out = np.where(arr == 0.0, 0.0, np.clip(arr, MIN_VOLTAGE_LIMIT_MV, MAX_VOLTAGE_LIMIT_MV))
    return float(out) if out.ndim == 0 else out


def _voltage_limit_or_default(value: float | np.ndarray) -> float | np.ndarray:
    """<voltage_limit> is optional — a missing tag reads as NaN (get_all_values/get_gripper_value).
    Fall back to the default so older XMLs without the tag keep loading, then apply the rule."""
    arr = np.asarray(value, dtype=float)
    filled = np.where(np.isnan(arr), DEFAULT_VOLTAGE_LIMIT_MV, arr)
    clamped = np.asarray(clamp_voltage_limit(filled), dtype=float)
    if np.any(clamped != filled):
        logger.warning("robot XML voltage_limit outside %.0f..%.0f mV (and not the 0 = use-VBUS "
                        "sentinel) — clamped into it.", MIN_VOLTAGE_LIMIT_MV, MAX_VOLTAGE_LIMIT_MV)
    return float(clamped) if clamped.ndim == 0 else clamped


HOLD_OSC_DEFAULT_MA = 100.0      # api_tests/59 on PAR6 J3: buzzing ~230 mA, quiet <= 25 mA (2026-10-06)


def _speed_estimate_hz(values: Iterable[float | None]) -> list[float]:
    """<speed_estimate_hz> per joint (2026-12-01, TODO/gains_tuning_plan.md T8): the bandwidth of the drive's speed
    estimate (its parameter 51), sent by RTI BEFORE the joint's gains at every start and reconnect — a fast current
    loop is tuned together with it (J4 / J5 on PAR6: 500 Hz with 40 Hz; with the drive's own 60 Hz it oscillates).
    Missing -> NaN: not sent, the drive keeps its own (a robot XML from before T8 runs as it did). Not a whole number
    in the firmware's range -> NaN with a warning."""
    from utility.drive_params import SPEED_EST_MAX_HZ, SPEED_EST_MIN_HZ
    out = []
    for i, v in enumerate(values):
        v = float(v) if v is not None else float("nan")
        if not math.isfinite(v):
            out.append(float("nan"))
        elif v == int(v) and SPEED_EST_MIN_HZ <= v <= SPEED_EST_MAX_HZ:
            out.append(v)
        else:
            logger.warning("robot XML joint %d <speed_estimate_hz> = %s is not a whole number %d-%d Hz — not sent (the "
                           "drive keeps its own)", i, v, SPEED_EST_MIN_HZ, SPEED_EST_MAX_HZ)
            out.append(float("nan"))
    return out


def _speed_estimate_kind(values: Iterable[float | None]) -> list[float]:
    """<speed_estimate_kind> per joint (2026-12-03, TODO/loop_tuning_reevaluation_2026-12-02.md 2.1): WHICH speed the
    drive's loops use (its parameter 50, firmware 110: 0 the moving average, 1 the PLL — smooth, lags —, 2 the direct
    PLL — no lag, more noise —; utility/drive_params.SPEED_EST_KINDS), sent by RTI with <speed_estimate_hz> before the
    joint's gains at every start and reconnect: the drive keeps it in RAM only and powers up on 2, and a speed loop is
    tuned with its estimate (J5 on PAR6: plain at 100 Hz lets KPV 0.04 run without the ~300 Hz buzz of the direct
    PLL). Missing -> NaN: not sent, the drive keeps its own (a robot XML from before runs as it did). Not one of the
    kinds -> NaN with a warning."""
    from utility.drive_params import SPEED_EST_KINDS
    out = []
    for i, v in enumerate(values):
        v = float(v) if v is not None else float("nan")
        if not math.isfinite(v):
            out.append(float("nan"))
        elif v == int(v) and int(v) in SPEED_EST_KINDS:
            out.append(v)
        else:
            logger.warning("robot XML joint %d <speed_estimate_kind> = %s is not one of %s — not sent (the drive keeps "
                           "its own)", i, v, ", ".join(f"{k} ({t})" for k, t in SPEED_EST_KINDS.items()))
            out.append(float("nan"))
    return out


def _setpoint_run_on_ms(values: Iterable[float | None]) -> list[float]:
    """<setpoint_run_on_ms> per joint (2026-12-10, TODO/top_speed_accel_plan.md): for how long, at most, the drive
    lets its position setpoint run on at the commanded speed between two of RTI's commands (its parameter 94, drive
    firmware 111; 0 = it stands still until the next command, what a drive does at power-up). About 1.5 x RTI's tick:
    6 with the 4 ms tick. The drive's own loop is far faster than RTI's commands, so a setpoint that stands still
    between them is a staircase — its steps showed as a 250 Hz line in the motor current. The drive keeps the value in
    RAM only (a save does not store it), so RTI sends it at every start and reconnect. Missing -> NaN: not sent, the
    drive keeps its own (a robot XML from before runs as it did). Not a whole number in the firmware's range -> NaN
    with a warning."""
    from utility.drive_params import SETPOINT_RUN_ON_MAX_MS
    out = []
    for i, v in enumerate(values):
        v = float(v) if v is not None else float("nan")
        if not math.isfinite(v):
            out.append(float("nan"))
        elif v == int(v) and 0 <= v <= SETPOINT_RUN_ON_MAX_MS:
            out.append(v)
        else:
            logger.warning("robot XML joint %d <setpoint_run_on_ms> = %s is not a whole number 0-%d ms — not sent "
                           "(the drive keeps its own)", i, v, SETPOINT_RUN_ON_MAX_MS)
            out.append(float("nan"))
    return out


# The highest <drive_pd_speed_limit> / <drive_freedrive_speed_limit> read, motor ticks/s: 61 motor turns a second,
# more than these motors turn
DRIVE_PD_SPEED_LIMIT_MAX = 1_000_000


def _drive_speed_limits(normal: Iterable[float | None], freedrive: Iterable[float | None]) -> tuple:
    """Each joint drive's own speed limit in torque and PD modes (its parameter 101), motor ticks/s: (the robot XML's
    <drive_pd_speed_limit>, its <drive_freedrive_speed_limit>). RTI sends the first at its start, after a reconnect
    and when freedrive ends, the second when freedrive starts (2026-12-26, utility/drive_speed_limit.py). Each a whole
    number 0-DRIVE_PD_SPEED_LIMIT_MAX (0 = the drive holds none); missing -> NaN: not sent, the drive keeps its own;
    anything else -> NaN with a warning. A freedrive value on a joint without <drive_pd_speed_limit> -> NaN with a
    warning: RTI would not know what to send when freedrive ends."""
    out = []
    for tag, values in (("drive_pd_speed_limit", normal), ("drive_freedrive_speed_limit", freedrive)):
        column = []
        for i, v in enumerate(values):
            v = float(v) if v is not None else float("nan")
            if math.isfinite(v) and not (v == int(v) and 0 <= v <= DRIVE_PD_SPEED_LIMIT_MAX):
                logger.warning("robot XML joint %d <%s> = %s is not a whole number 0-%d — not sent (the drive keeps "
                               "its own)", i, tag, v, DRIVE_PD_SPEED_LIMIT_MAX)
                v = float("nan")
            column.append(v if math.isfinite(v) else float("nan"))
        out.append(column)
    for i, v in enumerate(out[1]):
        if math.isfinite(v) and not (i < len(out[0]) and math.isfinite(out[0][i])):
            logger.warning("robot XML joint %d has <drive_freedrive_speed_limit> but no <drive_pd_speed_limit> — not "
                           "used (RTI would not know what to send when freedrive ends)", i)
            out[1][i] = float("nan")
    return out[0], out[1]


def _drive_kept(values: Iterable[float | None], tag: str, highest: int) -> list[float]:
    """A setting each joint's drive keeps in its own flash (2026-12-15): what the robot XML expects to find there.
    RTI never sends it, it compares it with the start-up read (utility/drive_checks.kept_values). A whole number
    0-`highest`; missing -> NaN: not checked; anything else -> NaN with a warning."""
    out = []
    for i, v in enumerate(values):
        v = float(v) if v is not None else float("nan")
        if math.isfinite(v) and not (v == int(v) and 0 <= v <= highest):
            logger.warning("robot XML joint %d <%s> = %s is not a whole number 0-%d — not checked", i, tag, v, highest)
            v = float("nan")
        out.append(v if math.isfinite(v) else float("nan"))
    return out


def _hold_osc_ma(values: Iterable[float | None]) -> list[float]:
    """<hold_oscillation_ma> per joint: missing -> HOLD_OSC_DEFAULT_MA (a robot XML from before the check still gets
    it), 0 -> that joint unchecked, outside [0, 5000] -> the default with a warning."""
    out = []
    for i, v in enumerate(values):
        v = float(v) if v is not None else float("nan")
        if not math.isfinite(v):
            out.append(HOLD_OSC_DEFAULT_MA)
        elif 0.0 <= v <= 5000.0:
            out.append(v)
        else:
            logger.warning("robot XML joint %d <hold_oscillation_ma> = %s is outside [0, 5000] — using %s",
                            i, v, HOLD_OSC_DEFAULT_MA)
            out.append(HOLD_OSC_DEFAULT_MA)
    return out


def _parse_collision_pairs(elem, tag: str, frame_b: int | None = None) -> list[dict]:
    """<pair a="2" b="4" planner_mm=".." monitor_mm=".." check="off"/> entries (a gripper's <pair with="4" .../> has b = the
    tool frame 6). Frames: 0 = base, 1-5 = links after joints 1-5, 6 = the tool. Missing margins = the policy's."""
    out = []
    if elem is None:
        return out
    for i, p in enumerate(elem.findall("pair")):
        try:
            a = int(p.get("a", p.get("with")))
            b = frame_b if frame_b is not None else int(p.get("b"))
        except (TypeError, ValueError):
            logger.warning("robot XML <%s><pair> %d has no valid frames — ignored", tag, i + 1)
            continue
        if not (0 <= a <= 6 and 0 <= b <= 6) or a == b:
            logger.warning("robot XML <%s><pair a=%s b=%s> is not a pair of frames 0-6 — ignored", tag, a, b)
            continue
        def _mm(name):
            v = p.get(name)
            try:
                return None if v is None else max(0.0, float(v))
            except ValueError:
                logger.warning("robot XML <%s><pair> %s=%r is not a number — ignored", tag, name, v)
                return None
        out.append({"a": min(a, b), "b": max(a, b), "planner_mm": _mm("planner_mm"), "monitor_mm": _mm("monitor_mm"),
                    "check": (p.get("check", "on").strip().lower() not in ("off", "0", "false"))})
    return out


def _nonneg(values: Iterable[float | None], tag: str, hi: float) -> list[float]:
    """Per-joint values that must be in [0, hi]: missing (NaN) -> 0, out of range -> 0 with a warning."""
    out = []
    for i, v in enumerate(values):
        v = float(v) if v is not None else float("nan")
        if not math.isfinite(v):
            out.append(0.0)
        elif 0.0 <= v <= hi:
            out.append(v)
        else:
            logger.warning("robot XML joint %d <%s> = %s is outside [0, %s] — using 0", i, tag, v, hi)
            out.append(0.0)
    return out


FRICTION_NM_MAX = 5.0            # Nm (and Nm.s/rad): a friction value above this is a typo
FRICTION_LOAD_MAX = 1.0          # Nm of friction per Nm of gravity: above this is a typo


def _friction_coulomb(coulomb: Iterable[float | None], sliding: Iterable[float | None]) -> list[float]:
    """<friction_coulomb_nm> per joint (utility/friction_model.py, measured by api_tests/77, 2026-10-17); a joint without
    it falls back to the older <friction_sliding_nm> (api_tests/54's lowest sliding friction) — a robot XML from before
    keeps its value; outside [0, FRICTION_NM_MAX] -> 0 with a warning."""
    c = list(coulomb)
    s = _nonneg(sliding, "friction_sliding_nm", 1.0)
    out = []
    for i, v in enumerate(c):
        v = float(v) if v is not None else float("nan")
        if not math.isfinite(v):
            out.append(s[i] if i < len(s) else 0.0)
        elif 0.0 <= v <= FRICTION_NM_MAX:
            out.append(v)
        else:
            logger.warning("robot XML joint %d <friction_coulomb_nm> = %s is outside [0, %s] — using 0", i, v,
                           FRICTION_NM_MAX)
            out.append(0.0)
    return out


COLLISION_NM_MAX = 50.0          # Nm: a contact / collision threshold above this is a typo


def _collision_nm(contact: Iterable[float | None], collision: Iterable[float | None]) -> tuple[list[float], list[float]]:
    """<contact_torque_nm> / <collision_torque_nm> per joint (the safety monitor's thresholds on the external torque
    estimate minus its baseline, Nm; measured by api_tests/76_external_torque.py): missing / 0 -> that threshold
    unchecked, outside [0, COLLISION_NM_MAX] -> 0 with a warning; a contact threshold above the joint's collision
    threshold is lowered to it, with a warning (the stricter number wins)."""
    cn = _nonneg(contact, "contact_torque_nm", COLLISION_NM_MAX)
    co = _nonneg(collision, "collision_torque_nm", COLLISION_NM_MAX)
    for i in range(min(len(cn), len(co))):
        if co[i] > 0.0 and cn[i] > co[i]:
            logger.warning("robot XML joint %d <contact_torque_nm> %s is above its <collision_torque_nm> %s — using %s",
                            i, cn[i], co[i], co[i])
            cn[i] = co[i]
    return cn, co


def _first_run_moves(joints) -> list:
    """Per joint <first_run_move amplitude_deg speed_dps current_ma from_rest/> as {"amplitude_deg", "speed_dps",
    "current_ma", "from_rest"} (floats); None where the element is missing or a value is not a positive number (the check
    then skips that joint's powered move rather than guess a force). from_rest (2026-11-19, the user): the way the joint
    is free to move from the arm's REST pose (folded, as it lies switched off), "+" (the default) or "-" — on an arm not
    homed yet, where nothing else says where it stands, the check moves it only that way: +1.0 / -1.0. friction_deg
    (2026-12-16, optional): how far the joint turns in stage 5's friction move; the key is there only when it is given."""
    out: list = []
    for joint in joints.findall("joint"):
        el = joint.find("first_run_move")
        try:
            d = {k: float(el.get(k)) for k in ("amplitude_deg", "speed_dps", "current_ma")} if el is not None else None
        except (TypeError, ValueError):
            d = None
        if d is not None and all(v == v and v > 0 for v in d.values()):
            d["from_rest"] = -1.0 if (el.get("from_rest") or "+").strip().startswith("-") else 1.0
            try:
                turn = float(el.get("friction_deg") or 0.0)
            except ValueError:
                turn = 0.0
            if 0.0 < turn < float("inf"):
                d["friction_deg"] = turn
            out.append(d)
        else:
            out.append(None)
    return out


_POSE_RESERVED = frozenset({"park", "master"})      # = robotics.named_poses.RESERVED: their sources are elsewhere


def _parse_poses(poses_elem: ET.Element | None, joint_num: int) -> dict[str, list[float]]:
    """<poses><pose name="standby">rad ...</pose></poses> -> {name: [rad, one per joint]} (2026-11-30,
    robotics/named_poses.py). A pose without a lower-case name (letters, digits, "_"), with a reserved name ("park",
    "master"), a repeated name, a value that is not a number or not one per joint is dropped with a warning."""
    out: dict[str, list[float]] = {}
    if poses_elem is None:
        return out
    for el in poses_elem.findall('pose'):
        name = (el.get('name') or '').strip()
        if not name or not (name[0].isalpha() and name.isascii() and name.replace('_', 'a').isalnum()
                            and name == name.lower()):
            logger.warning("robot XML <pose name=%r>: a name is lower-case letters, digits and _ — ignored", name)
            continue
        if name in _POSE_RESERVED:
            logger.warning("robot XML <pose name=%r>: %s comes from %s — ignored", name, name,
                           "<park_pose>" if name == "park" else "the joints' <calibration_screw_rad>")
            continue
        if name in out:
            logger.warning("robot XML <pose name=%r> appears twice — the second is ignored", name)
            continue
        try:
            values = [float(v) for v in (el.text or '').split()]
        except ValueError:
            logger.warning("robot XML <pose name=%r> is not a list of numbers — ignored", name)
            continue
        if len(values) != joint_num:
            logger.warning("robot XML <pose name=%r> has %d values but the robot has %d joints — ignored",
                           name, len(values), joint_num)
            continue
        if not all(math.isfinite(v) for v in values):
            logger.warning("robot XML <pose name=%r> has a value that is not a finite number — ignored", name)
            continue
        out[name] = values
    return out


def _parse_motor_angle_poses(elem: ET.Element | None, joint_num: int) -> dict[int, dict]:
    """<motor_angle_poses><pose joint="3" upper="4.15">rad ...</pose> -> {joint (1-based): {"pose": [rad, one per joint],
    "upper": rad or None}} (2026-12-07, utility/motor_angle.py). A malformed pose is dropped with a warning: it must not
    become a move, and without one that joint's calibration is refused."""
    out: dict[int, dict] = {}
    for el in elem.findall('pose') if elem is not None else ():
        try:
            joint = int(el.get('joint') or '')
            pose = [float(v) for v in (el.text or '').split()]
            upper = None if el.get('upper') is None else float(el.get('upper') or '')
        except ValueError:
            joint, pose, upper = 0, [], None
        if (not 1 <= joint <= joint_num or joint in out or len(pose) != joint_num
                or not all(math.isfinite(v) for v in [*pose, upper or 0.0])):
            logger.warning("robot XML <motor_angle_poses>: the pose for joint %r is not usable — ignored", el.get('joint'))
            continue
        out[joint] = {"pose": pose, "upper": upper}
    return out


def _apply_gripper_home_offsets(cfg: dict, gripper_elem: ET.Element, gripper_name: str) -> None:
    """The active gripper's <arm_joint_home_offsets> replace the robot XML's home offset of the joints flagged
    home_offset_gripper_dependent (and are listed in cfg['gripper_home_offset_joints']); a value that is not a
    number raises (2026-11-19, review K1)."""
    offsets_elem = gripper_elem.find('arm_joint_home_offsets')
    if offsets_elem is not None:
        gripper_joint_offsets = {}
        for jelem in offsets_elem.findall('joint'):
            jid = jelem.get('id')
            if jid is not None and jelem.text:
                try:
                    gripper_joint_offsets[int(jid)] = float(jelem.text.strip())
                except ValueError:
                    # 2026-11-19 (review K1): was skipped silently — "-2,070" homed J5 with the robot XML's fallback
                    raise ValueError(
                        f"gripper '{gripper_name}': <arm_joint_home_offsets> joint {jid!r} is not a number: "
                        f"{jelem.text.strip()!r} (radians, a point as the decimal sign)") from None

        dep_flags = cfg['home_offset_gripper_dependent']
        home_offsets = cfg['home_offset'].copy()
        for j, flag in enumerate(dep_flags):
            if not np.isnan(flag) and int(flag) == 1:
                if j in gripper_joint_offsets:
                    home_offsets[j] = gripper_joint_offsets[j]
                    cfg['gripper_home_offset_joints'].append(j)
                # If flag is set but gripper has no entry, keep the robot XML fallback
        cfg['home_offset'] = home_offsets


MASTERING_BY = ("screw", "face")


def read_tool_mastering(gripper_elem: ET.Element, gripper_name: str, joint_num: int) -> dict:
    """The active gripper's <arm_joint_mastering> (2026-11-29, the Mastering tab, robotics/mastering.references): how an
    arm joint is pinned at a known angle with this tool on — {joint (0-based): {"by": "screw" | "face", "rad": angle
    or None}}. by="screw": the joint's calibration screw, through the tool (the robot XML's angle: "rad" None);
    by="face": the tool's flat face pressed onto the arm surface the gripper-dependent joint (PAR6 J5) homes against,
    the joint then at angle_deg. A bad entry is skipped with a warning (a mastering hint, never a homing value)."""
    out: dict[int, dict] = {}
    elem = gripper_elem.find('arm_joint_mastering')
    if elem is None:
        return out
    for jelem in elem.findall('joint'):
        jid, by, ang = jelem.get('id'), (jelem.get('by') or '').strip().lower(), jelem.get('angle_deg')
        try:
            j = int(str(jid).strip())
            if not 0 <= j < joint_num:
                raise ValueError(f"joint id {jid!r} is not 0..{joint_num - 1}")
            if by not in MASTERING_BY:
                raise ValueError(f"by={jelem.get('by')!r} must be one of {MASTERING_BY}")
            rad = None
            if by == "face":
                deg = float(str(ang).strip())
                if not np.isfinite(deg):
                    raise ValueError(f"angle_deg {ang!r} is not a number")
                rad = float(np.radians(deg))
            out[j] = {"by": by, "rad": rad}
        except (TypeError, ValueError) as exc:
            logger.warning("gripper '%s': <arm_joint_mastering> entry skipped (%s): that joint is not mastered with "
                           "this tool", gripper_name, exc)
    return out


def load_full_robot_config(xml_path: str | Path, grippers_dir: str | Path | None = None,
                           active_gripper: str | None = None) -> dict:
    """
    Parse the robot XML and return a flat dict with all motor and gripper parameters.

    grippers_dir:   path to the grippers/ folder containing individual gripper XML
                    files (e.g. grippers/SSG48.xml).  Pass GRIPPERS_DIR from
                    project_paths for normal usage.  When omitted, falls back to an
                    embedded <grippers> block inside the robot XML (legacy).
    active_gripper: gripper name override (e.g. from system.xml).  When provided
                    this takes precedence over <active_gripper> in the robot XML.

    RTI.py (and any other caller) can do:
        cfg = load_full_robot_config(xml_path, grippers_dir=GRIPPERS_DIR,
                                     active_gripper=_sys['active_gripper'])
        joint_num = cfg['joint_num']
        motor_kt  = cfg['motor_kt']
        ...
    The raw ElementTree objects are included as '_root' and '_joints' for callers
    that still need to call set_single_value / save_robot_config.
    """
    root, joints = parse_robot_config(xml_path)
    gripper_name = active_gripper if active_gripper else get_active_gripper(root)

    if grippers_dir is not None:
        gripper_elem = load_gripper_element(grippers_dir, gripper_name)
        def _gval(tag): return get_gripper_value(gripper_elem, tag)
    else:
        # Legacy fallback: gripper params embedded inside the robot XML
        grippers = root.find("grippers")
        def _gval(tag): return get_gripper_values(grippers, gripper_name, tag)
        gripper_elem = None

    def _tool_id(text, name):
        """<tool_id> of a gripper XML (0-255; what its drive is built into, utility/drive_checks.py): None when missing
        or malformed (with a warning)."""
        if text is None:
            return None
        if text.isdigit() and 0 <= int(text) <= 255:
            return int(text)
        logger.warning("gripper %s: <tool_id> %r is not a whole number 0-255 — not checked", name, text)
        return None

    def _gstr(tag, default=None):
        """Gripper STRING field — _gval coerces to float. None = not declared."""
        if gripper_elem is None:
            return default
        text = gripper_elem.findtext(tag, default="").strip()
        return text.lower() if text else default

    _collision_cn, _collision_co = _collision_nm(get_all_values(joints, 'contact_torque_nm'),
                                                 get_all_values(joints, 'collision_torque_nm'))
    _speed_limit_pd, _speed_limit_free = _drive_speed_limits(get_all_values(joints, 'drive_pd_speed_limit'),
                                                             get_all_values(joints, 'drive_freedrive_speed_limit'))

    cfg = {
        # ---- metadata ----
        'robot_name':   get_robot_name(root),
        'joint_num':    get_joint_count(joints),

        # ---- per-joint motor arrays ----
        # Which firmware product each joint's driver board runs. Values match the
        # ids in tools/firmware_github.py FIRMWARE_PRODUCTS ('stepfoc',
        # 'spectral-bldc') ON PURPOSE — one vocabulary end to end, so no
        # translation table can drift. None = not declared, which the flasher
        # treats as "ask the operator", never as a guess: flashing the wrong
        # product is the mistake a board cannot report and cannot self-correct.
        'motor_driver_type':      get_all_strings(joints, 'driver_type'),
        'motor_kt':               get_all_values(joints, 'kt'),
        'motor_Ilim':             get_all_values(joints, 'Ilim'),
        'motor_voltage_limit':    _voltage_limit_or_default(get_all_values(joints, 'voltage_limit')),
        'motor_velocity_limit':   get_all_values(joints, 'Velocity_limit'),
        'joint_velocity_limit':   get_all_values(joints, 'joint_velocity_limit'),
        # Motion limits used by the RTI-mode command rate limiter (TODO/RTI_mode_plan.md §11b).
        # Optional in the XML — any joint missing one gets a derived value from
        # _fill_motion_limit_defaults() below, so robots predating these fields still load.
        'joint_acceleration_limit': get_all_values(joints, 'joint_acceleration_limit'),
        'joint_jerk_limit':         get_all_values(joints, 'joint_jerk_limit'),
        'torque_rate_limit':        get_all_values(joints, 'torque_rate_limit'),
        # PER-MODE limits (<exec_limits> / <rti_limits> per joint). The three fields above
        # are the HARDWARE CEILING; these say what one mode asks for within it, so that
        # opening acceleration up to tune RTI no longer makes every queued EXEC move
        # punchier as a side effect. Missing -> the ceiling; above it -> clamped with a
        # warning (_fill_mode_limit_defaults). find() takes a path, so the nested tags need
        # no change to get_all_values.
        'exec_velocity_limit':     get_all_values(joints, 'exec_limits/velocity'),
        'exec_acceleration_limit': get_all_values(joints, 'exec_limits/acceleration'),
        'exec_jerk_limit':         get_all_values(joints, 'exec_limits/jerk'),
        'exec_stop_acceleration_limit': get_all_values(joints, 'exec_limits/stop_acceleration'),
        'rti_velocity_limit':      get_all_values(joints, 'rti_limits/velocity'),
        'rti_acceleration_limit':  get_all_values(joints, 'rti_limits/acceleration'),
        'rti_jerk_limit':          get_all_values(joints, 'rti_limits/jerk'),
        'rti_torque_rate_limit':   get_all_values(joints, 'rti_limits/torque_rate'),
        # How the joint STOPS, smooth and quick (<stop_limits>, 2026-12-11; resolved by _fill_stop_limit_defaults)
        'stop_smooth_acceleration_limit': get_all_values(joints, 'stop_limits/smooth_acceleration'),
        'stop_smooth_jerk_limit':         get_all_values(joints, 'stop_limits/smooth_jerk'),
        'stop_quick_acceleration_limit':  get_all_values(joints, 'stop_limits/quick_acceleration'),
        'stop_quick_jerk_limit':          get_all_values(joints, 'stop_limits/quick_jerk'),
        # (no 'motor_watchdog_rate' since 2026-10-13: every drive's watchdog is system.xml <drive_watchdog_ms>)
        'motor_KPP':              get_all_values(joints, 'KPP'),
        'motor_KPV':              get_all_values(joints, 'KPV'),
        'motor_KIV':              get_all_values(joints, 'KIV'),
        'motor_KIIQ':             get_all_values(joints, 'KIIQ'),
        'motor_KPIQ':             get_all_values(joints, 'KPIQ'),
        'motor_KP':               get_all_values(joints, 'KP'),
        'motor_KD':               get_all_values(joints, 'KD'),
        # The drive's speed estimate, Hz (parameter 51; 2026-12-01, T8): sent before the gains; NaN = not sent
        'motor_speed_estimate_hz': _speed_estimate_hz(get_all_values(joints, 'speed_estimate_hz')),
        # ... and its KIND (parameter 50; 2026-12-03): sent with the Hz; NaN = not sent
        'motor_speed_estimate_kind': _speed_estimate_kind(get_all_values(joints, 'speed_estimate_kind')),
        # How long the drive's setpoint runs on between commands, ms (parameter 94; 2026-12-10); NaN = not sent
        'motor_setpoint_run_on_ms': _setpoint_run_on_ms(get_all_values(joints, 'setpoint_run_on_ms')),
        # What each joint's drive keeps itself (parameters 105, 104, 102; firmware 112; 2026-12-15): checked at RTI's
        # start, never sent; NaN = not checked
        'motor_drive_anti_windup': _drive_kept(get_all_values(joints, 'drive_anti_windup'), 'drive_anti_windup', 1),
        'motor_drive_load_d_current': _drive_kept(get_all_values(joints, 'drive_load_d_current'),
                                                  'drive_load_d_current', 500),
        'motor_drive_encoder_table': _drive_kept(get_all_values(joints, 'drive_encoder_table'),
                                                 'drive_encoder_table', 1),
        # The drive's own speed limit in torque and PD modes, motor ticks/s (parameter 101; checked from 2026-12-18,
        # SENT since 2026-12-26: at RTI's start, after a reconnect and when freedrive ends), and the one RTI sends
        # when freedrive starts; NaN = not sent
        'motor_drive_pd_speed_limit': _speed_limit_pd,
        'motor_drive_freedrive_speed_limit': _speed_limit_free,
        'motor_encoder':          get_all_values(joints, 'encoder'),
        'joint_limit_negative':             get_all_values(joints, 'joint_limit_negative'),
        'joint_limit_positive':             get_all_values(joints, 'joint_limit_positive'),
        'software_joint_limit_negative':    get_all_values(joints, 'software_joint_limit_negative'),
        'software_joint_limit_positive':    get_all_values(joints, 'software_joint_limit_positive'),
        'master_position':        get_all_values(joints, 'sector_home_master_position'),
        'gear_ratio':             get_all_values(joints, 'gear_ratio'),
        'gear_efficiency':        get_all_values(joints, 'gear_efficiency'),
        'motor_offset':           get_all_values(joints, 'sector_home_offset'),
        'motor_dir':              get_all_values(joints, 'dir'),
        'home_offset':                    get_all_values(joints, 'home_offset'),
        'calibration_screw_rad':          get_all_values(joints, 'calibration_screw_rad'),  # NaN = no screw
        'home_offset_gripper_dependent':  get_all_values(joints, 'home_offset_gripper_dependent'),
        'homing_speed':           get_all_values(joints, 'homing_speed'),
        'homing_direction':       get_all_values(joints, 'homing_direction'),
        'homing_current_ma':      get_all_values(joints, 'homing_current_ma'),
        'homing_timeout_s':       get_all_values(joints, 'homing_timeout_s'),
        # 2026-11-16: how far a joint's homing search may turn (deg at the joint); missing = NaN = no limit
        'homing_max_travel_deg':  get_all_values(joints, 'homing_max_travel_deg'),
        'homing_backoff_s':       get_all_values(joints, 'homing_backoff_s'),
        'has_hall_sensor':        get_all_values(joints, 'has_hall_sensor'),
        # What + looks like on the arm, in words (2026-10-18; the first-run check's stage 3): None where missing.
        'positive_direction':     get_all_strings(joints, 'positive_direction'),
        # The first-run check's powered test move per joint (2026-10-18; robotics/joint_test.py): None where missing.
        'first_run_move':         _first_run_moves(joints),
        # Safety monitor TRACKING limit per joint, deg. Missing / 0 = that joint unchecked.
        'tracking_limit_deg':     get_all_values(joints, 'tracking_limit_deg'),
        # Safety monitor HOLD_OSCILLATION_WARNING threshold per joint, mA (fast motor-current ripple while
        # commanded still). Missing -> HOLD_OSC_DEFAULT_MA, 0 = that joint unchecked.
        'hold_oscillation_ma':    _hold_osc_ma(get_all_values(joints, 'hold_oscillation_ma')),
        # Safety monitor CONTACT_WARNING / COLLISION thresholds per joint, Nm (2026-10-16). Missing / 0 = unchecked.
        'contact_torque_nm':      _collision_cn,
        'collision_torque_nm':    _collision_co,
        'freedrive_walls':        get_freedrive_walls(joints),
        # Friction compensation (utility/friction_comp.py): MEASURED per joint by api_tests/54 — the breakaway
        # friction and the largest gravity-model error, Nm. Missing / 0 = not measured -> no compensation.
        'friction_static_nm':     _nonneg(get_all_values(joints, 'friction_static_nm'), 'friction_static_nm', 1.0),
        'friction_sliding_nm':    _nonneg(get_all_values(joints, 'friction_sliding_nm'), 'friction_sliding_nm', 1.0),
        # THE friction model (utility/friction_model.py, 2026-10-17; api_tests/77 measures, `--apply` writes): Coulomb
        # (falls back to <friction_sliding_nm>), the speed term, the load term. Missing speed / load = 0.
        'friction_coulomb_nm':    _friction_coulomb(get_all_values(joints, 'friction_coulomb_nm'),
                                                    get_all_values(joints, 'friction_sliding_nm')),
        'friction_viscous_nm_s':  _nonneg(get_all_values(joints, 'friction_viscous_nm_s'), 'friction_viscous_nm_s',
                                          FRICTION_NM_MAX),
        'friction_load_per_nm':   _nonneg(get_all_values(joints, 'friction_load_per_nm'), 'friction_load_per_nm',
                                          FRICTION_LOAD_MAX),
        'gravity_error_nm':       _nonneg(get_all_values(joints, 'gravity_error_nm'), 'gravity_error_nm', 1.0),
        'homing_release_current_ma': get_all_values(joints, 'homing_release_current_ma'),
        'homing_release_duration_s': get_all_values(joints, 'homing_release_duration_s'),
        'homing_release_sample_pct': get_all_values(joints, 'homing_release_sample_pct'),
        'homing_two_pass_max_diff':  get_all_values(joints, 'homing_two_pass_max_diff'),

        # ---- gripper scalars ----
        # Self-collision geometry (TODO/self_collision_plan.md): the arm's convex pieces file + per-pair overrides in the
        # robot XML <self_collision file="..">; the tool's in the gripper XML <collision file=".."> (pairs: <pair with="4"/>).
        'self_collision':         {"file": (root.find("self_collision").get("file") if root.find("self_collision") is not None else None),
                                   "pairs": _parse_collision_pairs(root.find("self_collision"), "self_collision")},
        'gripper_collision':      {"file": (gripper_elem.find("collision").get("file") if gripper_elem is not None and gripper_elem.find("collision") is not None else None),
                                   "pairs": _parse_collision_pairs(gripper_elem.find("collision") if gripper_elem is not None else None, "collision", frame_b=6)},
        'gripper_name':           gripper_name,
        # what the gripper file says was never measured on this gripper (review K4, 2026-11-19): validate warns
        'gripper_not_measured':   ((gripper_elem.findtext('not_measured') or '').split()
                                   if gripper_elem is not None else []),
        'gripper_driver_type':    _gstr('driver_type'),
        'gripper_tool_id':        _tool_id(_gstr('tool_id'), gripper_name),     # None = not declared: not checked
        'gripper_stroke':         _gval('Stroke'),
        'gripper_kt':             _gval('kt'),
        'gripper_gear_r':         _gval('Gear_r'),
        'gripper_Ilim':           _gval('Ilim'),
        'gripper_voltage_limit':  _voltage_limit_or_default(_gval('voltage_limit')),
        'gripper_velocity_limit': _gval('Velocity_limit'),
        'gripper_KPP':            _gval('KPP'),
        'gripper_KPV':            _gval('KPV'),
        'gripper_KIV':            _gval('KIV'),
        'gripper_KIIQ':           _gval('KIIQ'),
        'gripper_KPIQ':           _gval('KPIQ'),
        'gripper_KP':             _gval('KP'),
        'gripper_KD':             _gval('KD'),

        # ---- gripper homing (only present for CAN grippers with homing XML) ----
        'gripper_CAN_gripper':         _gval('CAN_gripper'),
        'gripper_homing_speed':        _gval('homing_speed'),
        'gripper_homing_direction':    _gval('homing_direction'),
        'gripper_homing_current_ma':   _gval('homing_current_ma'),
        'gripper_has_hall_sensor':     _gval('has_hall_sensor'),
        'gripper_home_offset':         _gval('home_offset'),
        'gripper_homing_timeout_s':    _gval('homing_timeout_s'),
        'gripper_homing_calibration_wait_s': _gval('homing_calibration_wait_s'),
        'gripper_homing_two_pass':     _gval('homing_two_pass'),
        'gripper_homing_two_pass_max_diff': _gval('homing_two_pass_max_diff'),
        'gripper_homing_backoff_s':    _gval('homing_backoff_s'),
        'gripper_homing_order':        _gval('homing_order'),
        'gripper_post_home_position':  _gval('post_home_position'),
        'gripper_post_home_speed':     _gval('post_home_speed'),

        # ---- timing ----
        'delta_t':                get_float_value(root, 'RTI_loop_time'),
        'delta_t_RTI_joint':      get_float_value(root, 'RTI_Joint_mode_loop_time'),
        'safety':                 get_safety_config(root),

        # ---- keep raw objects for set/save operations ----
        '_root':         root,
        '_joints':       joints,
        '_gripper_elem': gripper_elem,   # standalone gripper element (or None)
    }

    # ---- optional park pose ----
    # Where the arm is sent before maintenance that drops motor torque. Optional:
    # a robot without one simply has no "Move to park" button, and the operator
    # parks by hand and confirms. Silently dropped if it is malformed or the
    # wrong length — a bad park pose must not become a move command, and it must
    # not stop the runtime from starting either.
    cfg['park_pose'] = None
    park_tag = root.find('park_pose')
    if park_tag is not None and park_tag.text:
        try:
            values = [float(v) for v in park_tag.text.split()]
        except ValueError:
            logger.warning("robot XML <park_pose> is not a list of numbers — ignored")
        else:
            if len(values) == cfg['joint_num']:
                cfg['park_pose'] = values
            else:
                logger.warning(
                    "robot XML <park_pose> has %d values but the robot has %d "
                    "joints — ignored", len(values), cfg['joint_num'])

    # ---- optional named poses (2026-11-30, robotics/named_poses.py) ----
    # <poses><pose name="standby">rad ...</pose></poses>: where the arm can be sent by name (move_to_named_pose). Like
    # the park pose, a malformed one is dropped with a warning: it must not become a move command, nor stop the start.
    # "park" and "master" come from <park_pose> and <calibration_screw_rad>, so a <pose> with either name is ignored.
    cfg['poses'] = _parse_poses(root.find('poses'), cfg['joint_num'])
    cfg['motor_angle_poses'] = _parse_motor_angle_poses(root.find('motor_angle_poses'), cfg['joint_num'])

    # ---- optional homing sequence file ----
    homing_config_tag = root.find('homing_config')
    if homing_config_tag is not None and homing_config_tag.text:
        homing_xml_path = Path(xml_path).parent.parent / homing_config_tag.text.strip()
        cfg['homing_sequence'] = parse_homing_sequence(str(homing_xml_path))

    # ---- gripper-dependent home_offset overrides ----
    # gripper_home_offset_joints (2026-11-18): the arm joints whose home offset the active gripper XML sets — with the
    # Hall joints, the ones a gripper swap moves (J5 homes against the gripper; PAR6's J4 is flagged but no gripper sets
    # it). The swap's homing re-learns those without asking.
    cfg['gripper_home_offset_joints'] = []
    cfg['tool_mastering'] = {}       # <arm_joint_mastering> of the active gripper (read_tool_mastering, 2026-11-29)
    # For joints marked home_offset_gripper_dependent=1, replace the robot XML value
    # with the per-joint offset from the active gripper's <arm_joint_home_offsets> block.
    if gripper_elem is not None:
        _apply_gripper_home_offsets(cfg, gripper_elem, gripper_name)
        cfg['tool_mastering'] = read_tool_mastering(gripper_elem, gripper_name, len(cfg['home_offset']))

        # ---- the tool's homing travel limits (2026-11-16, user: the bare flange's J6 can start anywhere) ----
        # <arm_joint_homing_max_travel_deg><joint id="5">360</joint>: replaces the robot XML's <homing_max_travel_deg>
        # for that joint while this gripper is active; a joint the tool does not list keeps the robot's value.
        travel_elem = gripper_elem.find('arm_joint_homing_max_travel_deg')
        if travel_elem is not None:
            travel = np.array(cfg['homing_max_travel_deg'], dtype=float)
            for jelem in travel_elem.findall('joint'):
                jid = jelem.get('id')
                if jid is not None and jelem.text and 0 <= int(jid) < len(travel):
                    travel[int(jid)] = float(jelem.text.strip())
            cfg['homing_max_travel_deg'] = travel

    _fill_motion_limit_defaults(cfg)
    # Must run AFTER the ceilings are resolved — it clamps against them, and a NaN ceiling
    # would make every comparison False and silently let a mode limit through unclamped.
    _fill_mode_limit_defaults(cfg)
    _fill_stop_limit_defaults(cfg)          # after both: its fallbacks are EXEC's resolved values
    cfg['exec_tool_limits'] = _exec_tool_limits(root, cfg['safety']['max_tcp_velocity'])
    cfg['jog_tool_limits'] = _jog_tool_limits(root, cfg['safety']['max_tcp_velocity'])
    return cfg
