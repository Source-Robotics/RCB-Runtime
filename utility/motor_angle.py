"""The motor angle calibration: each drive's electrical offset (parameter 61) measured and corrected on the assembled arm
(2026-12-07, TODO/motor_angle_calibration_plan.md; the dashboard's card: gui_motor_angle.py).

A drive turns its encoder's angle into the motor's electrical angle with one stored offset. Off by `eps` degrees, part of
the current makes no torque and the rest pushes a little sideways: PAR6's J4 ran -19.8 deg wrong and was rough in one
direction. From firmware 111 the offset can be written to a drive in an arm (0.1 deg electrical, ADDED to the angle: a
negative eps means the value goes UP).

Measuring it (back-EMF): the joint turns steadily one way and back over the same stretch, the drive records the voltages
it applies, RTI's trace the current. The parts that flip with the direction are

    odd(Ud) = we * (psi * sin(eps) - L * Iq_shared)      odd(Uq) = we * psi * cos(eps) + R * Iq_flipping

so eps = atan2(odd(Ud) / we + L * Iq_shared, (odd(Uq) - R * Iq_flipping) / we); no flux linkage is assumed. R and L are the
drive's motor model (parameters 76 / 77). The encoder's own error averages out over whole motor turns. L is not known
well: a current both directions share (gravity) moves the reading (J2: 0.045 deg per mA), so each joint's pose keeps it
small (robot XML <motor_angle_poses>). The reading follows only ~80-92 % of a real change: the search closes on ZERO.

The search (next_value): within OK_DEG: done. Else one step (at most FIRST_STEP_DEG) and a new measurement — the reading
must move with it, or something else is wrong —, then the line through the last two points; at most MAX_RUNS runs.

The record (temp_data/motor_angle.json, machine-specific): which drive was calibrated to which value. The VALUE lives in the
drive's flash (the user, 2026-12-07); the record only tells "calibrated" from "changed since" and "never". Keyed by the
drive's board id (parameter 86), so a replaced drive is never taken for a calibrated one:
    {"version": 1, "drives": {"3FDC4A2E": {"where": "J1", "value": 70, "before": 0, "error_before": -6.4,
                                            "error_left": 0.0, "runs": 3, "utc": "2026-12-07T18:43:00Z"}}}

Pure: no shared memory, no robot, no NiceGUI (RTI's start-up check, the dashboard and the nets use it).
"""
from __future__ import annotations

import json
import logging
import math
import os

import numpy as np

import robotics.homing_arms as ha

logger = logging.getLogger("rti.startup")

MIN_FIRMWARE = 111
OFFSET, R_MOHM, L_UH, ID_SETPOINT, BOARD_ID = 61, 76, 77, 58, 86      # drive parameters
UNITS_PER_DEG = 10             # parameter 61: 0.1 deg electrical
TURN = 3600                    # ... 0-3599, round and round
TICKS, POLE_PAIRS, LOOP_HZ, SAMPLES = 16384, 50, 6250.0, 1024

OK_DEG = 2.0                   # an error this small is done
FIRST_STEP_DEG = 5.0
MAX_RUNS = 5
FOLLOWS = (0.5, 1.3)           # the share of a step the reading must move by (measured 0.80-0.92)
MAX_MOVE_DEG = 29.0            # the drive silently refuses more than 30 deg from its saved value
SHARED_NOTE_MA = 20.0          # more shared current than this: the reading may be a degree or two off

JOINT_SIGNALS = ("velocity_16", "ud_applied", "uq_applied")
REV_S = 1.0                    # the motor's speed while measured, turns a second
TURNS_CAPTURED = 1.25          # the record's length in motor turns: one whole turn after the settle
CRUISE_MARGIN_S = 0.2
TRIGGER_SHARE = 0.9            # the record starts as the motor passes this share of the speed
LIMIT_MARGIN_DEG = 3.0         # room kept from the soft limits
STEADY, STEADY_WIDE, SPAN_MAX = 0.05, 0.15, 0.20
SMOOTH_S = 0.02
MIN_PER_SLICE = 8              # error_by_angle: samples of each leg a slice of the turn needs (~31 at 25 slices)

GRIPPER_SIGNALS_A, GRIPPER_SIGNALS_B = JOINT_SIGNALS, ("velocity_16", "iq", "position")
GRIPPER_DIVIDER = 8
GRIPPER_CLOSED, GRIPPER_OPEN = 250, 5        # 0 open .. 255 closed, short of both ends
GRIPPER_SPEED, GRIPPER_MA = 54, 600
GRIPPER_MIN_STROKE = 8000                    # ticks (parameter 93)
GRIPPER_STEADY = 0.10


# ---- the search --------------------------------------------------------------------------------------------------------
def wrap_units(x) -> int:
    """A difference of two parameter-61 values the short way round: -1800..1799."""
    return (int(round(x)) + TURN // 2) % TURN - TURN // 2


def next_value(points) -> tuple:
    """What to do after the measurements `points` [(parameter 61's value, eps deg), ...], oldest first: ("done", value,
    ""), ("write", the next value, "") or ("fail", None, why)."""
    v, eps = points[-1]
    follows = float("nan")
    if len(points) > 1:
        v0, eps0 = points[-2]
        moved = wrap_units(v - v0) / UNITS_PER_DEG
        follows = (eps - eps0) / moved
        if not FOLLOWS[0] <= follows <= FOLLOWS[1]:
            return "fail", None, (f"the offset moved by {moved:+.1f}° and the measured error by {eps - eps0:+.1f}° "
                                  f"(expected {FOLLOWS[0] * moved:+.1f}..{FOLLOWS[1] * moved:+.1f}°): something other "
                                  "than the offset is wrong")
    if abs(eps) <= OK_DEG:
        return "done", v, ""
    if len(points) >= MAX_RUNS:
        return "fail", None, f"still {eps:+.1f}° off after {MAX_RUNS} runs"
    step = -math.copysign(min(FIRST_STEP_DEG, abs(eps)), eps) if len(points) == 1 else -eps / follows
    total = wrap_units(v - points[0][0]) / UNITS_PER_DEG + step
    if abs(total) > MAX_MOVE_DEG:
        return "fail", None, (f"it needs a correction of about {total:+.0f}°, and a drive takes at most 30° from its saved "
                              "value: calibrate this motor on the bench")
    return "write", int(round(v + step * UNITS_PER_DEG)) % TURN, ""


# ---- a joint's measurement ---------------------------------------------------------------------------------------------
def plan_joint(cfg: dict, joint: int, jog) -> dict:
    """One joint's (1-based) measuring jog, from the robot XML and the jog's settings (ramp time s, jerk factor, S-curve):
    {"start", "end": poses deg, "centre", "v_dps", "pct": the jog's speed %, "go_deg", "ramp_deg", "divider", "total_deg",
    "motor_sign"}. ValueError (for the user) when it cannot run."""
    from utility import loop_tuning as lt      # here: RTI imports this module for the record only
    j = joint - 1
    entry = (cfg.get("motor_angle_poses") or {}).get(joint)
    if entry is None:
        raise ValueError(f"the robot XML gives J{joint} no pose for this test (<motor_angle_poses>)")
    base = [math.degrees(x) for x in entry["pose"]]
    lo = math.degrees(float(cfg["software_joint_limit_negative"][j]))
    hi = math.degrees(float(cfg["software_joint_limit_positive"][j]))
    if entry.get("upper") is not None:
        hi = min(hi, math.degrees(entry["upper"]) + LIMIT_MARGIN_DEG)
    v_lim = math.degrees(float(cfg["joint_velocity_limit"][j]))
    a_lim = float(cfg["joint_acceleration_limit"][j])
    a_lim = math.degrees(a_lim) if math.isfinite(a_lim) and a_lim > 0 else math.inf
    v = REV_S * 360.0 / float(cfg["gear_ratio"][j])
    pct = 100.0 * v / v_lim
    if not 1.0 <= pct <= 60.0:
        raise ValueError(f"the test's speed is {pct:.0f} % of J{joint}'s jog speed: outside 1-60 %")
    divider = int(math.ceil(TURNS_CAPTURED * LOOP_HZ / (REV_S * SAMPLES)))
    ramp, jerk, scurve = jog
    p = lt.speed_plan(v, min(v_lim / ramp, a_lim), jerk, scurve, None,
                      cruise_s=SAMPLES * divider / LOOP_HZ + CRUISE_MARGIN_S)
    centre = base[j]
    start, end = list(base), list(base)
    start[j], end[j] = centre - p["total_deg"] / 2, centre + p["total_deg"] / 2
    if start[j] < lo + LIMIT_MARGIN_DEG - 1e-9 or end[j] > hi - LIMIT_MARGIN_DEG + 1e-9:
        raise ValueError(f"the test turns J{joint} from {start[j]:.1f}° to {end[j]:.1f}°, outside the room it has "
                         f"({lo + LIMIT_MARGIN_DEG:.1f}..{hi - LIMIT_MARGIN_DEG:.1f}°): set the jog's ramp time shorter")
    return {"start": start, "end": end, "centre": centre, "v_dps": v, "pct": pct, "divider": divider,
            "go_deg": p["go_deg"], "ramp_deg": p["ramp_deg"], "total_deg": p["total_deg"],
            "motor_sign": -1.0 if float(cfg["motor_dir"][j]) == 1 else 1.0}


def trigger(sign: float) -> tuple:
    """The record's trigger on velocity_16 for a leg whose motor turns in `sign`."""
    level = int(round(TRIGGER_SHARE * REV_S * TICKS / 16.0))
    return ("rising", level) if sign > 0 else ("falling", -level)


def _whole_turns(vel, dt, what) -> slice:
    """The stretch of one leg's record at a steady speed, cut to whole motor turns. The cruise speed comes from the
    SMOOTHED speed (2026-12-09: the first arm's J6 records speed samples that spike to 2.3 x the cruise; taken from the
    raw samples above half the highest one, the cruise came out 35 % too fast and a steady run was refused)."""
    w = max(1, int(round(SMOOTH_S / dt)))
    sm = np.convolve(vel, np.ones(w) / w, mode="same")
    core = sm[w // 2: len(sm) - w // 2] if len(sm) > w else sm      # without the smoothing's own edges
    vc = float(np.median(core[np.abs(core) > 0.5 * np.abs(core).max()]))
    idx = np.empty(0, dtype=int)
    for band in (STEADY, STEADY_WIDE):
        steady = np.abs(sm - vc) < band * abs(vc)
        steady[: w // 2] = False                     # the smoothing's own edges
        steady[len(steady) - w // 2:] = False
        idx = np.flatnonzero(steady)
        if len(idx) and abs(float(np.sum(vel[idx[0]:idx[-1] + 1]))) * dt >= TICKS:
            break
    if not len(idx):
        raise ValueError(f"{what}: the joint never ran at a steady speed")
    i0, i1 = int(idx[0]), int(idx[-1])
    if float(np.max(np.abs(sm[i0:i1 + 1] - vc))) > SPAN_MAX * abs(vc):
        raise ValueError(f"{what}: the joint's speed was not steady")
    travel = np.abs(np.cumsum(vel[i0:i1 + 1]) * dt)
    turns = int(travel[-1] // TICKS)
    if turns < 1:
        raise ValueError(f"{what}: only {travel[-1] / TICKS:.2f} motor turns at a steady speed, one is needed")
    return slice(i0, i0 + int(np.searchsorted(travel, turns * TICKS)))


def _angle_error(legs, r_ohm, l_h) -> dict:
    """The error from the two directions' means [{"we", "ud", "uq", "iq"}] (rad/s, V, A)."""
    f, b = legs
    dwe = f["we"] - b["we"]
    s = (f["ud"] - b["ud"]) / dwe + l_h * (f["we"] * f["iq"] - b["we"] * b["iq"]) / dwe
    c = ((f["uq"] - b["uq"]) - r_ohm * (f["iq"] - b["iq"])) / dwe
    eps = math.degrees(math.atan2(s, c))
    if not math.isfinite(eps):
        raise ValueError("the measurement gave no number")
    return {"eps": eps, "psi": math.hypot(s, c), "shared_ma": 500.0 * (f["iq"] + b["iq"])}


def analyse_joint(legs, r_ohm: float, l_h: float) -> dict:
    """The offset's error from one joint's two legs, each {"t" s from the trigger, "vel" motor ticks/s, "ud", "uq" mV,
    "motor_sign", "trace": rows [motor current mA, motor position ticks, time s] of RTI's trace, from before the leg}.
    -> {"eps" deg electrical, "psi" Wb, "shared_ma"}. ValueError (for the user) when the run is no good."""
    means = []
    for n, g in enumerate(legs):
        t, vel, sl, tr, t0 = _aligned(g, "the way out" if n == 0 else "the way back")
        sel = (tr[:, 2] >= t0 + t[sl.start]) & (tr[:, 2] <= t0 + t[sl.stop - 1])
        means.append({"we": float(np.mean(vel[sl])) / TICKS * 2 * math.pi * POLE_PAIRS,
                      "ud": float(np.mean(np.asarray(g["ud"], dtype=float)[sl])) / 1e3,
                      "uq": float(np.mean(np.asarray(g["uq"], dtype=float)[sl])) / 1e3,
                      "iq": float(np.mean(tr[sel, 0])) / 1e3})
    return _angle_error(means, r_ohm, l_h)


def _aligned(g, what) -> tuple:
    """One leg's record cut to whole turns, and when it started on RTI's trace's clock: (t, vel, the slice, the trace's
    rows, t0). ValueError (for the user) when the run is no good."""
    t, vel = np.asarray(g["t"], dtype=float), np.asarray(g["vel"], dtype=float)
    sl = _whole_turns(vel, float(np.median(np.diff(t))), what)
    tr = np.asarray(g["trace"], dtype=float)
    # When the motor passed the trigger's speed on RTI's trace: its position's slope CENTRED on a row (over 4 rows =
    # 16 ms), the crossing interpolated between two rows. Until 2026-12-13 the slope over the 5 rows BEFORE a row: that
    # lags ~10 ms, and the day's records (the drive's speed against the trace's position, cross-correlated) put the
    # record 9-20 ms late on the trace with it, within +-5 ms with this. The offset's mean never noticed (whole turns);
    # an error per angle does: 12 ms at a motor turn a second blurs harmonic 8 to ~0.8 of itself, 12 to ~0.6.
    slope = np.full(len(tr), np.nan)
    if len(tr) > 4:
        slope[2:-2] = (tr[4:, 1] - tr[:-4, 1]) / np.maximum(tr[4:, 2] - tr[:-4, 2], 1e-4)
    level, x = TRIGGER_SHARE * REV_S * TICKS, slope * g["motor_sign"]
    hit = np.flatnonzero(x >= level)
    if not len(hit):
        raise ValueError(f"{what}: RTI's trace does not show the motor reaching its speed")
    i = int(hit[0])                                    # >= 2: the first two slopes are not known
    t0 = tr[i, 2]
    if np.isfinite(x[i - 1]) and x[i] > x[i - 1]:
        t0 = tr[i - 1, 2] + (level - x[i - 1]) / (x[i] - x[i - 1]) * (tr[i, 2] - tr[i - 1, 2])
    if not ((tr[:, 2] >= t0 + t[sl.start]) & (tr[:, 2] <= t0 + t[sl.stop - 1])).any():
        raise ValueError(f"{what}: RTI's trace ends before the record")
    return t, vel, sl, tr, t0


def error_by_angle(legs, r_ohm: float, l_h: float, bins: int = 25) -> np.ndarray:
    """The error per slice of the motor's turn, from the same two legs as analyse_joint: `bins` values in deg
    electrical, value k from the samples whose motor position (RTI's trace, modulo a turn) was in k / bins ..
    (k + 1) / bins of the turn; NaN where either leg has fewer than MIN_PER_SLICE samples there. Their mean is the
    offset's error (analyse_joint's eps); how they vary over the turn is the encoder's own error, which a drive's
    encoder table corrects (utility/encoder_table.py). ValueError (for the user) when the run is no good."""
    per = []
    for n, g in enumerate(legs):
        t, vel, sl, tr, t0 = _aligned(g, "the way out" if n == 0 else "the way back")
        at = t0 + t[sl]
        pos = np.interp(at, tr[:, 2], tr[:, 1])
        per.append({"slice": np.minimum((((pos / TICKS) % 1.0) * bins).astype(int), bins - 1),
                    "we": vel[sl] / TICKS * 2 * math.pi * POLE_PAIRS, "ud": np.asarray(g["ud"], dtype=float)[sl] / 1e3,
                    "uq": np.asarray(g["uq"], dtype=float)[sl] / 1e3, "iq": np.interp(at, tr[:, 2], tr[:, 0]) / 1e3})
    eps = np.full(bins, np.nan)
    for k in range(bins):
        sel = [p["slice"] == k for p in per]
        if min(int(s.sum()) for s in sel) >= MIN_PER_SLICE:
            eps[k] = _angle_error([{q: float(np.mean(p[q][s])) for q in ("we", "ud", "uq", "iq")}
                                   for p, s in zip(per, sel)], r_ohm, l_h)["eps"]
    return eps


# ---- the gripper's measurement -------------------------------------------------------------------------------------------
def analyse_gripper(d: dict, r_ohm: float, l_h: float) -> dict:
    """The offset's error from the gripper's four strokes: d["open" | "close"] = {"A": {"t", "velocity_16",
    "ud_applied", "uq_applied"}, "B": {"t", "velocity_16", "iq", "position"}}. The stroke is about one motor turn, so there
    is no whole turn at a steady speed: both directions are compared over the SAME stretch, and the encoder's error does
    not average out (good to a few electrical degrees). -> as analyse_joint."""
    legs, lo, hi = [], -np.inf, np.inf

    def steady(vel, pos):
        vc = np.median(vel[np.abs(vel) > 0.5 * np.abs(vel).max()])
        sm = np.convolve(vel, np.ones(15) / 15, mode="same")
        ok = np.flatnonzero(np.abs(sm - vc) <= GRIPPER_STEADY * abs(vc))
        if not len(ok):
            raise ValueError("the jaws never ran at a steady speed")
        run = max(np.split(ok, np.flatnonzero(np.diff(ok) > 1) + 1), key=len)
        return sorted((pos[run[0]], pos[run[-1]]))

    for k in ("open", "close"):
        a = {n: np.asarray(v, dtype=float) for n, v in d[k]["A"].items()}
        b = {n: np.asarray(v, dtype=float) for n, v in d[k]["B"].items()}
        pos_b = np.unwrap(b["position"], period=65536.0)
        pos_a = pos_b[np.argmin(np.abs(b["t"]))] + np.cumsum(a["velocity_16"] * np.diff(a["t"], prepend=a["t"][0]))
        (a0, a1), (b0, b1) = steady(a["velocity_16"], pos_a), steady(b["velocity_16"], pos_b)
        lo, hi = max(lo, a0, b0), min(hi, a1, b1)
        legs.append((a, b, pos_a, pos_b))
    if hi - lo < 0.25 * TICKS:
        raise ValueError(f"the jaws ran only {max(hi - lo, 0) / TICKS:.2f} motor turns steadily in both directions")
    means = []
    for a, b, pos_a, pos_b in legs:
        m, mi = (pos_a >= lo) & (pos_a < hi), (pos_b >= lo) & (pos_b < hi)
        means.append({"we": float(np.mean(a["velocity_16"][m])) / TICKS * 2 * math.pi * POLE_PAIRS,
                      "ud": float(np.mean(a["ud_applied"][m])) / 1e3, "uq": float(np.mean(a["uq_applied"][m])) / 1e3,
                      "iq": float(np.mean(b["iq"][mi])) / 1e3})
    return _angle_error(means, r_ohm, l_h)


# ---- the record ----------------------------------------------------------------------------------------------------------
def load_store(path) -> dict:
    """The record in `path`; an empty one when there is none or it cannot be read (logged; never raises: RTI's start and
    the dashboard go on without it)."""
    try:
        with open(path) as fh:
            s = json.load(fh)
        if not isinstance(s.get("drives"), dict):
            raise ValueError("no 'drives'")
        s["drives"] = {b: r for b, r in s["drives"].items()
                       if isinstance(r, dict) and isinstance(r.get("value"), int) and isinstance(r.get("where"), str)}
        return s
    except FileNotFoundError:
        pass
    except (OSError, ValueError, AttributeError) as exc:
        logger.warning("the motor angle record %s is not readable (%s): no drive counts as calibrated", path, exc)
    return {"version": 1, "drives": {}}


def record(path, board: str, entry: dict) -> None:
    """Put one drive's calibration into the record. A file that could not be read is kept beside it (.unreadable)."""
    store = load_store(path)
    if not store["drives"] and os.path.exists(path):
        os.replace(path, f"{path}.unreadable")
    store["drives"][str(board)] = dict(entry)
    ha.save_text(path, json.dumps(store, indent=1))


def state_of(store: dict, where: str, board, firmware, value) -> tuple:
    """One drive's calibration state, from the record and what the drive reports (board id text, firmware number,
    parameter 61's value; None = not known): (state, text), state one of "calibrated", "changed", "not calibrated",
    "needs firmware", "unknown"."""
    if not firmware or not board:
        return "unknown", "the drive has not answered yet"
    if int(firmware) < MIN_FIRMWARE:
        return "needs firmware", f"needs drive firmware {MIN_FIRMWARE} (it has {int(firmware)})"
    rec = store["drives"].get(str(board))
    if rec is None:
        return "not calibrated", "not calibrated"
    if rec["where"] != where:
        return "not calibrated", f"not calibrated (this drive was calibrated as {rec['where']})"
    if value is None:
        return "unknown", "its value has not been read yet"
    if wrap_units(value - rec["value"]):
        return "changed", f"CHANGED: calibrated at {rec['value']}, the drive holds {int(value)}"
    return "calibrated", "calibrated"


def changed_at_start(store: dict, where: str, board, value):
    """RTI's start-up check of one drive: why its motor angle is not the calibrated one, or None (also for a drive that
    was never calibrated, or whose value was not read)."""
    if value is None or not board:
        return None
    state, text = state_of(store, where, board, MIN_FIRMWARE, value)
    return text if state == "changed" else None
