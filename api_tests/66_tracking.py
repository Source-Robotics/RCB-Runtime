#!/usr/bin/env python3
"""66: how well each joint TRACKS its commanded motion — and how two control setups compare (2026-10-10).

TODO/dynamics_feedforward_plan.md. The same EXEC moves are run with each SET in turn, recorded tick by tick, and compared
per joint and speed. Three kinds of set:
  gains          "new" (the XML values) / "old" (the tune before 2026-10-09, read from the "Was: KPP ..." comments in
                 robots/PAR6.xml) — inertia / Coriolis feedforward OFF                                  (step T2)
  feedforward    "off" / "inertia" / "coriolis" / "inertia+coriolis" — the XML gains, the two switches as named (F1);
                 "friction" / "inertia+coriolis+friction" — with the friction feedforward (utility/friction_model.py,
                 2026-10-17; every other set runs with it OFF, as shipped)
  control        "pd" — programs in PD control (set_exec_control_mode, 2026-12-20) at the XML's stiffness and damping, all
                 feedforward on (in PD the friction feedforward always is). PD is soft: a joint rests up to ~1.5 deg off
                 its target, J5 of an arm with more friction ~5 deg. The recording is what sim/replay.py compares the
                 drive model's PD law with.
  profile        "trapezoid" (the EXEC default until 2026-10-11) / "ruckig" (jerk-limited, the full
                 <exec_limits><jerk> budget) / "s_curve" / "quintic" / "toppra" — the shipped setup (XML gains,
                 inertia + Coriolis feedforward ON), each move planned with that profile (F4, 2026-10-10: J1 rings
                 at ~6 Hz after the trapezoid's abrupt end of braking; a jerk-limited profile should not pluck it)
The gain and feedforward sets plan every move with profile="trapezoid" — named, not the default: the EXEC default
became ruckig on 2026-10-11, and their runs before it (all trapezoid) stay comparable with --compare.
`--compare` puts two saved runs side by side.

WHAT IS MEASURED, per move and joint (error = commanded - measured position, positive = the joint lags behind):
  rms / peak        tracking error while the command moves
  acc / cru / dec   RMS error while the command accelerates / cruises / decelerates (from the commanded acceleration)
  lag               mean error while cruising, signed along the motion (the steady lag)
  overshoot         how far the joint goes PAST the target after the command stops
  settle            ms after the command stops until |error| stays under 0.05 deg
  post              RMS error in the 0.3 s after the command stops: the size of the ringing
  dur               how long the command moved (ms): the cost of a gentler profile — a jerk-limited move at the same
                    speed % takes longer and may not reach the same peak speed (compare 'vpeak')
  pid               RMS of measured torque - commanded torque while moving: the torque the drive's own loops had to add
                    beyond our feedforward (gravity today) — what a dynamics feedforward would take over
  others            the largest error on the joints that were NOT commanded to move (coupling)
  ff                peak inertia + Coriolis feedforward torque we added (Nm; 0 with the switches off)
  delay             the time shift (0-20 ms) that best lines the measured motion up with the command
  rms_d / peak_d    the error LEFT after that shift — the path error. The plain error is dominated by a constant
                    ~6 ms (first run 2026-10-10: lag / speed = 6.1 ms on every joint, both gain sets): the measured
                    position is ~2.4 ms old CAN data and the command reaches the drive at the end of the tick. A pure
                    delay (and any lag proportional to speed) only shifts the motion in time; what remains — error
                    while accelerating, friction at reversals, ripple, overshoot — is what control changes can improve.
  d_acc / d_dec /   the path error (after the shift) while the command accelerates / decelerates / in the first 40 ms
  d_start           from rest — where a feedforward should show
Each speed's value is the median of its four moves (out, back, out the other way, back).

WHY TELEMETRY. Shared memory sampled from Python pairs values from different ticks (TODO/servo_mode_options.md §15.4);
the robot's UDP state packet is built inside one tick. The script switches the recipe to `tracking` for the run.

MOTION. Around the arm's CURRENT pose — put it somewhere free first. Each joint alone (default J1 +/-20, J2 +/-10,
J3 +/-15, J4 +/-30, J5 +/-30, J6 +/-45 deg, kept 10 deg inside the soft limits): out, back, out the other way, back, at
10 / 30 / 60 / 100 % of its EXEC limits; then all joints together at half those amplitudes at 30 and 60 %. The planner
refuses anything outside the joint limits, zones or the self-collision margin, and a refused or failed move ends the
session. Gains are switched with set_pid_gains (KPP, KPV, KIV, KIIQ, KPIQ — the current and velocity LIMITS stay
the XML's). Every joint whose gains were touched gets the XML's back at the end, whatever happens — also when a write was
refused half way through a set, each joint on its own, up to three times; a joint the robot did not confirm is named
(2026-12-20). Ctrl+C or a failure stops the robot first; the moves recorded until then are saved.
~3 minutes per gain set. The robot must be ENABLED and homed; the script enters EXEC (no motion) and takes control.

    python3 api_tests/66_tracking.py --selftest                 # the analysis on synthetic data with known answers
    python3 api_tests/66_tracking.py                            # dry run: prints the plan and both gain tables
    python3 api_tests/66_tracking.py --go                       # new, old, new (the 2nd new = repeatability)
    python3 api_tests/66_tracking.py --go --sets new --joints 4,5,6 --speeds 30,60
    python3 api_tests/66_tracking.py --go --sets off,inertia,inertia+coriolis,off      # the feedforward A/B
    python3 api_tests/66_tracking.py --go --sets inertia+coriolis,inertia+coriolis+friction,inertia+coriolis  # friction
    python3 api_tests/66_tracking.py --go --sets trapezoid,ruckig,trapezoid           # the profile A/B
    python3 api_tests/66_tracking.py --go --sets ruckig,ruckig_rf,ruckig         # option B A/B (read first, send early)
    python3 api_tests/66_tracking.py --go --sets inertia+coriolis,pd --speeds 10,30,60    # PID, then PD
    python3 api_tests/66_tracking.py --compare temp_data/tracking/A.json temp_data/tracking/B.json
    python3 api_tests/66_tracking.py --reanalyse temp_data/tracking/A.json   # recompute a saved run (no robot)

Results: the RAW packets are saved the moment the moves end (temp_data/tracking/<time>.raw + .json) — before any
parsing, which is heavy for the Pi: the end of a run slowed RTI's loop twice on 2026-10-10 (LOOP_DEGRADED, then a
LOOP_CRITICAL with the full delay fit, and a dropped SSH session lost that run). With the arm still ENABLED the script
stops there and prints the --reanalyse command to run after disabling it; --reanalyse refuses while the arm is enabled.
Run long sessions inside tmux (`tmux`, then the command; Ctrl+B D detaches, `tmux attach` comes back) so a dropped
connection does not kill them.
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
from _tracking_common import (Capture, to_arrays, best_delay, fill_lost_ticks, robot_enabled, TELEMETRY_PORT,  # noqa: E402,F401
                              NEED, OPTIONAL, DELAY_MAX_S, DELAY_STEP_S, DELAY_COARSE_S, run_arrays)

RECIPE = "tracking"
GAIN_KEYS = ("KPP", "KPV", "KIV", "KIIQ", "KPIQ")
DEFAULT_AMP = {1: 20.0, 2: 10.0, 3: 15.0, 4: 30.0, 5: 30.0, 6: 45.0}
DEFAULT_SPEEDS = (10.0, 30.0, 60.0, 100.0)
ALL_JOINT_SPEEDS = (30.0, 60.0)
CLEARANCE_DEG = 10.0
HOLD_S = 0.6                      # recorded after every move: overshoot, settling, final error
MOVING = 1e-3                     # rad/s — a commanded speed above this is "moving"
ACC_FRACTION = 0.1                # |commanded accel| above this x the move's peak counts as accelerating / decelerating
SETTLE_DEG = 0.05
FINAL_S = 0.1
# (inertia, Coriolis, friction) feedforward
COMP_SETS = {"off": (False, False, False), "inertia": (True, False, False), "coriolis": (False, True, False),
             "inertia+coriolis": (True, True, False), "friction": (False, False, True),
             "inertia+coriolis+friction": (True, True, True), "pd": (True, True, True)}
PROFILE_SETS = ("trapezoid", "ruckig", "s_curve", "quintic", "toppra")     # motion/exec_commands.SUPPORTED_PROFILES
POST_S = 0.3                                    # the window after the stop that 'post' measures (J1 rings ~0.3 s)
START_S = 0.04                                  # "from rest": the first 40 ms of a move
METRICS = ("rms", "peak", "acc", "cru", "dec", "lag", "overshoot", "settle_ms", "final", "pid", "others", "vpeak",
           "delay_ms", "rms_d", "peak_d", "d_acc", "d_dec", "d_start", "ff", "post", "dur_ms")


# ----------------------------------------------------------------------------- gains
def read_gain_sets(xml_path, joint_num=6):
    """{"new": [per-joint {KPP..KPIQ}], "old": [...]} — new = the XML values, old = the "Was: KPP a, KPV b, KIV c,
    KIIQ d, KPIQ e" comment written above each joint's gains on 2026-10-09 (the tune before it)."""
    import xml.etree.ElementTree as ET
    text = open(xml_path).read()
    old = [dict(zip(GAIN_KEYS, map(float, m)))
           for m in re.findall(r"Was: KPP ([\d.]+), KPV ([\d.]+), KIV ([\d.]+), KIIQ ([\d.]+), KPIQ ([\d.]+)", text)]
    joints = ET.parse(xml_path).getroot().findall(".//joint")
    new = [{k: float(j.findtext(k)) for k in GAIN_KEYS} for j in joints if j.findtext("KPP") is not None]
    if len(old) < joint_num or len(new) < joint_num:
        raise RuntimeError(f"found {len(old)} old and {len(new)} new gain sets in {xml_path}, need {joint_num}")
    return {"new": new[:joint_num], "old": old[:joint_num]}


def apply_gains(robot, gains, xml, touched):
    """Write one gain set. `touched` (a set of 1-based joints) says which joints may not have the XML's gains: a joint is
    in it BEFORE its write goes out — a refused or unanswered write may have reached the drive — and leaves it only when
    the robot confirmed the XML's values."""
    for j, g in enumerate(gains):
        if g != xml[j]:
            touched.add(j + 1)
        robot.set_pid_gains(j + 1, **g)                  # the API counts joints from 1 (protocol 4)
        if g == xml[j]:
            touched.discard(j + 1)
    time.sleep(0.3)                                       # RTI reloads each joint's config on its tick


def restore_gains(robot, xml, touched, tries=3):
    """Give every touched joint the XML's gains, each on its own: one that fails does not keep the others from theirs, nor
    does a Ctrl+C. Returns {joint: why} of those the robot did not confirm."""
    failed = {}
    for j1 in sorted(touched):
        for attempt in range(tries):
            try:
                robot.set_pid_gains(j1, **xml[j1 - 1])
                touched.discard(j1)
                failed.pop(j1, None)
                break
            except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001 — the next try, then the next joint
                failed[j1] = f"{type(exc).__name__}: {exc}"
                if attempt + 1 < tries:
                    time.sleep(0.3)
    return failed


def set_comp(robot, inertia, coriolis, friction=False):
    robot.set_inertia_comp(bool(inertia))
    robot.set_coriolis_comp(bool(coriolis))
    robot.set_friction_ff(bool(friction))
    time.sleep(0.1)


def set_settings(name_full, gain_sets, rf_used, rf_start):
    """What a set of the order runs with, as the recording keeps it: the gain table's key, the three feedforward switches,
    the control the drives follow programs in, the planner's profile and RTI's tick order. The set's NAME does not say it:
    'old2' is a repeat of 'old'."""
    name, rf = split_rf(name_full)
    inertia, coriolis, friction = (False, False, False) if name in gain_sets else COMP_SETS.get(name, (True, True, False))
    return {"set": name_full, "gains": name if name in gain_sets else "new", "inertia": inertia, "coriolis": coriolis,
            "friction": friction, "control": "pd" if name == "pd" else "pid", "profile": move_options(name, 0.0)["profile"],
            "can_read_first": rf if rf_used else rf_start}


def apply_set(robot, name, gain_sets, touched):
    """A gain set (feedforward OFF), a feedforward set (the XML gains) or a profile set (the XML gains, both
    feedforward switches ON — the shipped setup). `touched`: apply_gains'."""
    use = set_settings(name, gain_sets, False, None)
    apply_gains(robot, gain_sets[use["gains"]], gain_sets["new"], touched)
    set_comp(robot, use["inertia"], use["coriolis"], use["friction"])


def split_rf(name):
    """'ruckig_rf' -> ('ruckig', True): any set with the suffix '_rf' runs with option B ON — RTI reads CAN first and
    sends early (TODO/can_tx_timing_plan.md §9, `set_can_read_first`); without it, the old tick order."""
    return (name[:-3], True) if name.endswith("_rf") else (name, False)


def move_options(set_name, speed):
    """move_joints options for one move of a set: a profile set plans with its profile; the gain / feedforward sets
    with the trapezoid, NAMED — the default they ran on until it became ruckig (2026-10-11), so their runs compare."""
    return {"speed": speed, "profile": set_name if set_name in PROFILE_SETS else "trapezoid"}


# ----------------------------------------------------------------------------- telemetry capture
# ----------------------------------------------------------------------------- analysis (pure)
def segment(d, t0, t1):
    m = (d["tick"] >= t0) & (d["tick"] <= t1)
    return {k: v[m] for k, v in d.items()}


def move_metrics(s, j, direction, dt):
    """Metrics of joint j (0-based) in one move's segment. direction: +1 / -1, the sign of target - start."""
    sc, ac = s["j_sc"][:, j], s["j_ac"][:, j]
    moving = np.abs(sc) > MOVING
    if not moving.any():
        return None
    err = np.degrees(s["j_pc"][:, j] - s["j_p"][:, j])
    along = err * direction                                   # > 0: behind the command
    a_ref = np.abs(ac[moving]).max()
    signed_acc = ac * np.sign(sc)
    acc = moving & (signed_acc > ACC_FRACTION * a_ref)
    dec = moving & (signed_acc < -ACC_FRACTION * a_ref)
    cru = moving & ~acc & ~dec
    rms = lambda m: float(np.sqrt(np.mean(err[m] ** 2))) if m.any() else None
    first, end = int(np.flatnonzero(moving)[0]), int(np.flatnonzero(moving)[-1])
    post = slice(end + 1, None)
    over = float(max(0.0, (-along[post]).max())) if end + 1 < err.size else 0.0
    ring = err[end + 1:end + 1 + max(1, int(round(POST_S / dt)))]
    settle = None
    if end + 1 < err.size:
        inside = np.abs(err[post]) < SETTLE_DEG
        bad = np.flatnonzero(~inside)
        if inside.size and inside[-1]:
            first_ok = 0 if bad.size == 0 else int(bad[-1]) + 1
            settle = 1000.0 * (first_ok + 1) * dt
    nfin = max(1, int(round(FINAL_S / dt)))
    others = [k for k in range(s["j_p"].shape[1]) if k != j and not (np.abs(s["j_sc"][:, k]) > MOVING).any()]
    oth = float(np.degrees(np.abs(s["j_pc"][moving][:, others] - s["j_p"][moving][:, others])).max()) if others else None
    pid = s["j_t"][:, j] - s["j_tc"][:, j]
    delay, res = best_delay(s["tick"] * dt, s["j_pc"][:, j], s["j_p"][:, j], moving)
    rms_r = lambda m: float(np.sqrt(np.mean(res[m] ** 2))) if m.any() else None
    start = np.zeros(int(moving.sum()), dtype=bool)
    start[:max(1, int(round(START_S / dt)))] = True
    ti = s.get("j_t_inertia", np.zeros_like(s["j_t"]))[:, j]
    tco = s.get("j_t_coriolis", np.zeros_like(s["j_t"]))[:, j]
    return {"delay_ms": 1000.0 * delay, "rms_d": float(np.sqrt(np.mean(res ** 2))), "peak_d": float(np.abs(res).max()),
            "d_acc": rms_r(acc[moving]), "d_dec": rms_r(dec[moving]), "d_start": rms_r(start),
            "ff": float(np.abs(ti[moving] + tco[moving]).max()),
            "post": float(np.sqrt(np.mean(ring ** 2))) if ring.size else None,
            "dur_ms": 1000.0 * (end - first + 1) * dt,
            "rms": rms(moving), "peak": float(np.abs(err[moving]).max()), "acc": rms(acc), "cru": rms(cru),
            "dec": rms(dec), "lag": float(along[cru].mean()) if cru.any() else None, "overshoot": over,
            "settle_ms": settle, "final": float(err[-nfin:].mean()), "pid": float(np.sqrt(np.mean(pid[moving] ** 2))),
            "others": oth, "vpeak": float(np.degrees(np.abs(sc).max()))}


def analyse(d, records, dt):
    """records: [{set, joint (1-based) or 'all', speed, t0, t1, start (deg), target (deg)}] -> per-move metrics."""
    out = []
    for r in records:
        s, lost = fill_lost_ticks(segment(d, r["t0"], r["t1"]))
        if s["tick"].size == 0:
            continue
        if lost:
            print(f"  {r['set']}, {r['label']}: {lost} of {s['tick'].size} ticks were lost, filled in by straight lines")
        joints = range(len(r["start"])) if r["joint"] == "all" else [int(r["joint"]) - 1]
        for j in joints:
            dirn = float(np.sign(r["target"][j] - r["start"][j]))
            if dirn == 0:
                continue
            m = move_metrics(s, j, dirn, dt)
            if m is not None:
                out.append({"set": r["set"], "move": r["label"], "group": "all" if r["joint"] == "all" else "alone",
                            "joint": j + 1, "speed": r["speed"], **m})
    return out


def summarise(moves):
    """{set: {"J3": {"alone": {"30": {metric: median}}, "all": {...}}}}"""
    summ = {}
    for m in moves:
        b = summ.setdefault(m["set"], {}).setdefault(f"J{m['joint']}", {}).setdefault(m["group"], {}) \
            .setdefault(f"{m['speed']:g}", [])
        b.append(m)
    for st in summ.values():
        for jt in st.values():
            for grp in jt.values():
                for sp, lst in list(grp.items()):
                    grp[sp] = {k: (float(np.median([x[k] for x in lst if x[k] is not None]))
                                   if any(x[k] is not None for x in lst) else None) for k in METRICS}
                    grp[sp]["n"] = len(lst)
    return summ


# ----------------------------------------------------------------------------- report
def _fmt(v, nd=3):
    return "    -  " if v is None else f"{v:7.{nd}f}"


def print_report(summ, set_names, title=""):
    if title:
        print(title)
    cols = [("rms", 3), ("delay_ms", 1), ("rms_d", 3), ("d_acc", 3), ("d_dec", 3), ("d_start", 3), ("overshoot", 3),
            ("settle_ms", 0), ("post", 3), ("dur_ms", 0), ("pid", 3), ("ff", 3), ("others", 3)]
    head = "  ".join(f"{c[0][:7]:>7s}" for c in cols)
    print("  (degrees, ms, Nm; median of the moves at that speed; error = commanded - measured;"
          " rms_d / peak_d = after the best time shift 'delay')")
    joints = sorted({j for s in set_names for j in summ.get(s, {})}, key=lambda x: int(x[1:]))
    for jn in joints:
        for grp in ("alone", "all"):
            speeds = sorted({sp for s in set_names for sp in summ.get(s, {}).get(jn, {}).get(grp, {})}, key=float)
            if not speeds:
                continue
            print(f"\n  {jn} ({'moving alone' if grp == 'alone' else 'all joints together'})")
            print(f"    {'speed':>6s} {'set':>8s} {'vpeak':>7s}  {head}")
            for sp in speeds:
                for s in set_names:
                    v = summ.get(s, {}).get(jn, {}).get(grp, {}).get(sp)
                    if v is None:
                        continue
                    print(f"    {sp + '%':>6s} {s:>8s} {_fmt(v['vpeak'], 1)}  " + "  ".join(_fmt(v.get(c), nd) for c, nd in cols))
    # one line per joint and metric: the mean over speeds, each set relative to the first
    if len(set_names) > 1:
        for key, what in (("rms", "RMS tracking error"), ("rms_d", "RMS path error after the time shift"),
                          ("pid", "torque the drive's own loops added beyond our feedforward (Nm)"),
                          ("overshoot", "overshoot past the target (deg)"), ("settle_ms", "settling time (ms)"),
                          ("post", "RMS error in the 0.3 s after the stop: the ringing (deg)"),
                          ("dur_ms", "move duration (ms)")):
            print(f"\n  Mean {what} over all speeds (joint moving alone), relative to the first set:")
            for jn in joints:
                vals = []
                for s in set_names:
                    g = summ.get(s, {}).get(jn, {}).get("alone", {})
                    xs = [g[sp][key] for sp in g if g[sp].get(key) is not None]     # .get: runs saved before a metric
                    vals.append(float(np.mean(xs)) if xs else None)
                if vals[0]:
                    print(f"    {jn}: " + "   ".join(f"{s} {v:.3f}" + ("" if i == 0 or v is None else f" ({v / vals[0]:.2f}x)")
                                                     for i, (s, v) in enumerate(zip(set_names, vals)) if v is not None))


def label_sets(names):
    """'new','old','new' -> 'new','old','new2' (each run keeps its own name)."""
    seen, out = {}, []
    for n in names:
        seen[n] = seen.get(n, 0) + 1
        out.append(n if seen[n] == 1 else f"{n}{seen[n]}")
    return out


# ----------------------------------------------------------------------------- self-test
def selftest():
    """Synthetic moves with KNOWN tracking behaviour, through the real packet parser and the analysis."""
    dt = 0.004
    ok_all = True

    def chk(name, cond, detail=""):
        nonlocal ok_all
        ok_all &= bool(cond)
        print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  [{detail}]" if detail and not cond else ""))

    def synth(dist, dec_extra, post):
        """J3 moves `dist` deg (sign = direction) on a trapezoid (100 deg/s^2, 40 deg/s), lagging 0.004 deg per deg/s
        along the motion, `dec_extra` deg MORE while decelerating; then 1 s still with the error sequence `post`
        (deg, along the motion: negative = past the target) and 0 after it. Returns cmd, meas, vel, acc (deg units)."""
        a, v, D = 100.0, 40.0, abs(dist)
        ta = v / a
        tc = (D - a * ta * ta) / v
        T = 2 * ta + tc
        t = np.arange(0, T + 1.0, dt)
        pos = np.where(t < ta, 0.5 * a * t ** 2, np.where(t < ta + tc, 0.5 * a * ta ** 2 + v * (t - ta),
                       np.where(t < T, D - 0.5 * a * (T - t) ** 2, D)))
        vel = np.where(t < ta, a * t, np.where(t < ta + tc, v, np.where(t < T, a * (T - t), 0.0)))
        acc = np.where(t < ta, a, np.where(t < ta + tc, 0.0, np.where(t < T, -a, 0.0)))
        along = 0.004 * vel + np.where((t >= ta + tc) & (t < T), dec_extra, 0.0)
        k0 = int(np.flatnonzero(vel > 0)[-1]) + 1                  # the first still sample
        tail = np.zeros(t.size - k0)
        tail[:len(post)] = post
        along[k0:] = tail
        sg = np.sign(dist)
        return sg * pos, sg * (pos - along), sg * vel, sg * acc

    # move 1: J3 +20 deg, the error decaying past the target (0.08 deg, tau 50 ms); move 2: J3 back -20 deg with
    # 0.05 deg extra lag only while DECELERATING and a RINGING settle: 0.08 x2, 0.03 x5 (inside), 0.07 x5, then 0
    tt = np.arange(0, 1.0, dt)
    c1, m1, v1, a1 = synth(+20.0, 0.0, -0.08 * np.exp(-tt / 0.05))
    c2, m2, v2, a2 = synth(-20.0, 0.05, -np.array([0.08] * 2 + [0.03] * 5 + [0.07] * 5))
    cmd = np.concatenate([c1, 20.0 + c2]); meas = np.concatenate([m1, 20.0 + m2])
    vel = np.concatenate([v1, v2]); acc = np.concatenate([a1, a2])
    n, n1 = cmd.size, c1.size
    jp = np.zeros((n, 6)); jpc = np.zeros((n, 6)); js = np.zeros((n, 6)); jsc = np.zeros((n, 6)); jac = np.zeros((n, 6))
    jp[:, 2], jpc[:, 2] = np.radians(meas), np.radians(cmd)
    jsc[:, 2], js[:, 2], jac[:, 2] = np.radians(vel), np.radians(vel), np.radians(acc)
    jp[:, 3] = np.radians(0.02)                            # J4 not commanded, sits 0.02 deg off: the coupling figure
    jt = np.zeros((n, 6)); jtc = np.zeros((n, 6))
    jtc[:, 2] = 2.0
    jt[:, 2] = 2.0 + 0.3 * np.sign(vel)                    # the drive adds 0.3 Nm along the motion while moving
    jti = np.zeros((n, 6)); jtco = np.zeros((n, 6))
    jti[:, 2] = np.where(acc > 0, 0.2, 0.0)               # the inertia feedforward while accelerating ...
    jtco[:, 2] = np.where(np.abs(vel) > 0, 0.05, 0.0)     # ... and a Coriolis term while moving
    f = lambda arr, k=5: ",".join(f"{x:.{k}f}" for x in arr)
    pkts = [(f"j_p:{f(jp[i])},j_pc:{f(jpc[i])},j_s:{f(js[i], 4)},j_sc:{f(jsc[i], 4)},j_ac:{f(jac[i], 3)},"
             f"j_t:{f(jt[i], 3)},j_tc:{f(jtc[i], 3)},j_t_inertia:{f(jti[i], 3)},j_t_coriolis:{f(jtco[i], 3)},"
             f"tick:{5000 + i},mode:EXEC").encode() for i in range(n)]
    pkts.append(b"j_p:0,0,0,0,0,0,tick:5001,mode:EXEC")    # another recipe's packet: dropped
    d = to_arrays(pkts[::-1])
    chk("packets parsed, ordered, foreign recipe dropped", d["tick"].size == n and d["tick"][0] == 5000, d["tick"].size)
    z = [0.0] * 6
    rec = [{"set": "A", "label": "J3 +", "joint": 3, "speed": 30.0, "t0": 5000, "t1": 5000 + n1 - 1,
            "start": z, "target": [0, 0, 20.0, 0, 0, 0]},
           {"set": "A", "label": "J3 back", "joint": 3, "speed": 30.0, "t0": 5000 + n1, "t1": 5000 + n - 1,
            "start": [0, 0, 20.0, 0, 0, 0], "target": z}]
    m = analyse(d, rec, dt)
    chk("two moves found for J3", len(m) == 2 and all(x["joint"] == 3 for x in m), len(m))
    x, y = m[0], m[1]
    chk("cruise lag = +0.16 deg on the way out (0.004 x 40 deg/s)", abs(x["lag"] - 0.16) < 0.002, x["lag"])
    chk("cruise lag = +0.16 deg on the way BACK too (signed along the motion)", abs(y["lag"] - 0.16) < 0.002, y["lag"])
    chk("peak error = 0.16 deg", abs(x["peak"] - 0.16) < 0.002, x["peak"])
    chk("overshoot = 0.08 deg, both directions", abs(x["overshoot"] - 0.08) < 0.003 and abs(y["overshoot"] - 0.08) < 0.003,
        (x["overshoot"], y["overshoot"]))
    expect = 1000 * 0.05 * np.log(0.08 / SETTLE_DEG)        # exp decay below 0.05 deg: ~23.5 ms
    chk(f"settle ~{expect:.0f} ms (smooth decay)", abs(x["settle_ms"] - expect) <= 1000 * dt + 0.5, x["settle_ms"])
    chk("settle 52 ms for the ringing one (from the LAST sample outside 0.05 deg, not the first inside)",
        abs(y["settle_ms"] - 52.0) < 1e-6, y["settle_ms"])
    chk("accelerating / decelerating RMS < cruising (lag grows with speed)", x["acc"] < x["cru"] and x["dec"] < x["cru"],
        (x["acc"], x["cru"], x["dec"]))
    chk("the extra decelerating lag lands in 'dec', not 'acc' (phases follow the motion's direction)",
        y["dec"] > y["acc"] + 0.02, (y["acc"], y["dec"]))
    chk("final error ~0 (settled)", abs(x["final"]) < 1e-3 and abs(y["final"]) < 1e-3, (x["final"], y["final"]))
    chk("after the time shift the decelerating extra lag is still there: d_dec > d_acc on the way back",
        y["d_dec"] > 1.5 * y["d_acc"], (y["d_acc"], y["d_dec"]))
    chk("feedforward size: the 0.2 Nm inertia term while accelerating (and 0.05 Coriolis) -> ff peak 0.25 Nm",
        abs(x["ff"] - 0.25) < 1e-3, x["ff"])
    chk("drive torque beyond the feedforward = 0.3 Nm", abs(x["pid"] - 0.3) < 1e-3, x["pid"])
    chk("coupling: J4 sat 0.02 deg off", abs(x["others"] - 0.02) < 1e-4, x["others"])
    chk("commanded peak speed 40 deg/s", abs(x["vpeak"] - 40.0) < 0.01, x["vpeak"])
    chk("move duration 896 ms: the 224 samples the command moves (t = 4 .. 896 ms of the 0.9 s trapezoid), both moves",
        abs(x["dur_ms"] - 896.0) < 1e-6 and abs(y["dur_ms"] - 896.0) < 1e-6, (x["dur_ms"], y["dur_ms"]))
    late = analyse(d, [{**rec[1], "t0": 5000 + n1 - 100}], dt)       # the segment starts 0.4 s into the last hold
    chk("...counted from the first MOVING sample: a segment that starts 0.4 s early still gives 896 ms",
        len(late) == 1 and abs(late[0]["dur_ms"] - 896.0) < 1e-6, late and late[0]["dur_ms"])
    n_post = int(round(POST_S / dt))
    want1 = 0.08 * np.sqrt(np.mean(np.exp(-2 * np.arange(n_post) * dt / 0.05)))
    want2 = np.sqrt((2 * 0.08 ** 2 + 5 * 0.03 ** 2 + 5 * 0.07 ** 2) / n_post)
    chk(f"post = RMS of the error over the {POST_S:g} s after the stop: decay {want1:.4f}, ringing {want2:.4f} deg",
        abs(x["post"] - want1) < 0.001 and abs(y["post"] - want2) < 0.001, (x["post"], y["post"]))
    # a pure 6 ms delay plus an error proportional to the ACCELERATION (what inertia does): the shift finds 6 ms, the
    # residual is exactly the acceleration part, the plain error is much larger (the delay x the speed)
    ta_ = np.arange(0, 1.2, dt)
    cm = np.where(ta_ < 0.4, 0.5 * 100 * ta_ ** 2, np.where(ta_ < 0.8, 8 + 40 * (ta_ - 0.4), 24 + 40 * (ta_ - 0.8)
                  - 0.5 * 100 * (ta_ - 0.8) ** 2))
    cm = np.where(ta_ < 1.2, cm, cm[-1])
    vv = np.gradient(cm, dt); aa = np.gradient(vv, dt)
    me = np.interp(ta_ - 0.006, ta_, cm) - 0.0005 * np.interp(ta_ - 0.006, ta_, aa)
    D, r = best_delay(ta_, np.radians(cm), np.radians(me), vv > 0.5)
    want = np.sqrt(np.mean((0.0005 * np.interp(ta_ - 0.006, ta_, aa))[vv > 0.5] ** 2))
    chk("time shift: a pure 6 ms delay is found (0.25 ms steps)", abs(D - 0.006) <= 0.00026, D)
    chk("after the shift only the acceleration-proportional error is left", abs(np.sqrt(np.mean(r ** 2)) - want) < 0.003,
        (np.sqrt(np.mean(r ** 2)), want))
    chk("a lag of 0.004 deg per deg/s IS a 4 ms shift: the first move's delay ~4 ms, almost nothing left after it",
        abs(x["delay_ms"] - 4.0) <= 0.25 + 1e-9 and x["rms_d"] < 0.005, (x["delay_ms"], x["rms_d"]))
    s = summarise([x] * 4)
    chk("summary: median per speed", s["A"]["J3"]["alone"]["30"]["lag"] == x["lag"] and s["A"]["J3"]["alone"]["30"]["n"] == 4,
        s["A"]["J3"]["alone"]["30"])
    pr = room_problems([0, -138.0, 180, 0, 0, 180], [1, 2], [-160, -140, -160, -160, -160, -160], [160, -6.4, 376, 160, 160, 400], {1: 20.0, 2: 10.0})
    chk("room check: J2 2 deg above a -140 limit is refused, J1 in the middle is not",
        len(pr) == 1 and pr[0].startswith("J2"), pr)
    chk("set labels: new, old, new2", label_sets(["new", "old", "new"]) == ["new", "old", "new2"])
    # profile sets (2026-10-10): the planner's own profile names, the move options, and the setup each set applies
    from motion.exec_commands import SUPPORTED_PROFILES
    chk("profile sets = the planner's SUPPORTED_PROFILES", sorted(PROFILE_SETS) == sorted(SUPPORTED_PROFILES),
        (PROFILE_SETS, SUPPORTED_PROFILES))
    chk("a profile set plans with its profile; gain / feedforward sets with the trapezoid, named (their old runs)",
        move_options("ruckig", 60.0) == {"speed": 60.0, "profile": "ruckig"}
        and move_options("inertia", 60.0) == {"speed": 60.0, "profile": "trapezoid"}
        and move_options("old", 60.0) == {"speed": 60.0, "profile": "trapezoid"},
        (move_options("ruckig", 60.0), move_options("inertia", 60.0)))

    class FakeRobot:
        def __init__(self):
            self.gains, self.comp = {}, [None, None, None]

        def set_pid_gains(self, joint, **g):
            self.gains[joint - 1] = g                     # as the robot: joint 1 is index 0

        def set_inertia_comp(self, on):
            self.comp[0] = on

        def set_coriolis_comp(self, on):
            self.comp[1] = on

        def set_friction_ff(self, on):
            self.comp[2] = on
    fake_sets = {"new": [{"KPP": 1.0 + j} for j in range(6)], "old": [{"KPP": 9.0} for _ in range(6)]}
    seen = {}
    for nm in ("ruckig", "trapezoid", "off", "old", "inertia+coriolis+friction", "friction"):
        fr, touched = FakeRobot(), set()
        apply_set(fr, nm, fake_sets, touched)
        seen[nm] = (bool(touched), [fr.gains[j] for j in range(6)] == fake_sets["new"], tuple(fr.comp))
    chk("profile sets: the XML gains, inertia + Coriolis feedforward ON, friction OFF (as shipped), nothing to put back",
        seen["ruckig"] == (False, True, (True, True, False)) and seen["trapezoid"] == (False, True, (True, True, False)),
        seen)
    chk("...the other sets unchanged: 'off' = XML gains + all off; 'old' = other gains (to put back) + all off",
        seen["off"] == (False, True, (False, False, False)) and seen["old"] == (True, False, (False, False, False)), seen)
    chk("...the friction sets: the XML gains, the friction feedforward ON (with inertia + Coriolis, or alone)",
        seen["inertia+coriolis+friction"] == (False, True, (True, True, True))
        and seen["friction"] == (False, True, (False, False, True)), seen)
    chk("what each set ran with is kept, whatever it is called: a repeat and '_rf' keep their gain table",
        set_settings("old_rf", fake_sets, True, False) == {"set": "old_rf", "gains": "old", "inertia": False, "coriolis": False,
                                                           "friction": False, "control": "pid", "profile": "trapezoid",
                                                           "can_read_first": True}
        and set_settings("ruckig", fake_sets, False, True) == {"set": "ruckig", "gains": "new", "inertia": True, "coriolis": True,
                                                               "friction": False, "control": "pid", "profile": "ruckig",
                                                               "can_read_first": True}
        and [set_settings(nm, fake_sets, False, True)["control"] for nm in ("pd", "pd_rf", "new", "friction")]
        == ["pd", "pd", "pid", "pid"],
        (set_settings("old_rf", fake_sets, True, False), set_settings("ruckig", fake_sets, False, True)))
    # every joint gets the XML's gains back, whichever write fails: at each joint, refused (it did not arrive) or with its
    # answer lost (it did), as an error or a Ctrl+C
    slow, time.sleep = time.sleep, lambda s: None
    try:
        for how, exc in (("refused", RuntimeError("refused")), ("unanswered", TimeoutError("no answer")),
                         ("interrupted", KeyboardInterrupt())):
            wrong = []
            for at in range(1, 7):
                fr, touched = FakeRobot(), set()
                apply_set(fr, "new", fake_sets, touched)
                write = fr.set_pid_gains

                def broken(joint, at=at, write=write, how=how, exc=exc, **g):
                    if joint == at and g == fake_sets["old"][joint - 1]:
                        if how != "refused":
                            write(joint, **g)
                        raise exc
                    write(joint, **g)
                fr.set_pid_gains = broken
                try:
                    apply_set(fr, "old", fake_sets, touched)
                except (Exception, KeyboardInterrupt):
                    pass
                left = restore_gains(fr, fake_sets["new"], touched)
                if left or touched or [fr.gains[j] for j in range(6)] != fake_sets["new"]:
                    wrong.append((at, left, fr.gains))
            chk(f"a gain write {how} at any joint: all six joints have the XML's gains again", not wrong, wrong)
        fr, touched = FakeRobot(), set()
        apply_set(fr, "old", fake_sets, touched)
        write, calls = fr.set_pid_gains, []

        def dead_j2(joint, **g):
            calls.append(joint)
            if joint == 2:
                raise RuntimeError("no answer")
            write(joint, **g)
        fr.set_pid_gains = dead_j2
        left = restore_gains(fr, fake_sets["new"], touched)
        chk("a joint that does not confirm its gains is tried 3 times and named; the other five are restored",
            list(left) == [2] and touched == {2} and calls.count(2) == 3
            and [fr.gains[j] for j in (0, 2, 3, 4, 5)] == [fake_sets["new"][j] for j in (0, 2, 3, 4, 5)], (left, calls))
    finally:
        time.sleep = slow
    # the gain tables: the parser on a fixed file, then that today's robot XML can still be read
    import tempfile
    joint = ("<joint><!-- Was: KPP {0}, KPV 0.015, KIV 0.0015, KIIQ 0.9, KPIQ 7 --><KPP>{1}</KPP><KPV>0.07</KPV><KIV>0.001</KIV>"
             "<KIIQ>0.1</KIIQ><KPIQ>1.5</KPIQ></joint>")
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "arm.xml")
        with open(path, "w") as fh:
            fh.write("<robot>" + "".join(joint.format(5 + j, 88 + j) for j in range(6)) + "</robot>")
        g = read_gain_sets(path)
    chk("gain tables: old from the 'Was:' comments, new from the values, per joint",
        [x["KPP"] for x in g["old"]] == [5.0 + j for j in range(6)] and [x["KPP"] for x in g["new"]] == [88.0 + j for j in range(6)]
        and g["old"][0] == {"KPP": 5.0, "KPV": 0.015, "KIV": 0.0015, "KIIQ": 0.9, "KPIQ": 7.0}, g)
    try:
        g = read_gain_sets(os.path.join(_ROOT, "robots", "PAR6.xml"))
        chk("robots/PAR6.xml has both tables for its six joints, every gain above zero",
            all(len(g[k]) == 6 and all(v > 0 for x in g[k] for v in x.values()) for k in ("old", "new")), g)
    except Exception as exc:
        chk("robots/PAR6.xml's gain tables can be read", False, exc)
    print("selftest:", "ALL PASSED" if ok_all else "FAILED")
    return 0 if ok_all else 1


# ----------------------------------------------------------------------------- robot session
def claim_control(robot, seconds=15.0):
    """Take control WITHOUT forcing; wait for the dashboard's 5 s release if it holds it."""
    from robotclient.exceptions import CommandRejected
    end = time.monotonic() + seconds
    told = False
    while True:
        try:
            robot.take_control()
            return
        except CommandRejected as exc:
            if exc.code != "CONTROL_HELD" or time.monotonic() > end:
                raise
            if not told:
                print(f"Control is held by {robot.control_holder()} — waiting up to {seconds:.0f} s...")
                told = True
            time.sleep(1.0)


def room_problems(q0_deg, joints1, lo_deg, hi_deg, amps):
    """Joints whose full +/- amplitude does not fit CLEARANCE_DEG inside the soft limits from where the arm is: the
    moves must be symmetric to compare, so the session refuses rather than shrinking them."""
    out = []
    for j1 in joints1:
        j = j1 - 1
        lo_room = q0_deg[j] - (lo_deg[j] + CLEARANCE_DEG)
        hi_room = (hi_deg[j] - CLEARANCE_DEG) - q0_deg[j]
        if min(lo_room, hi_room) < amps[j1]:
            out.append(f"J{j1} at {q0_deg[j]:.1f} deg has {lo_room:.1f} / {hi_room:.1f} deg of room below / above "
                       f"(soft limits {lo_deg[j]:.1f} .. {hi_deg[j]:.1f}, {CLEARANCE_DEG:g} deg clearance), needs "
                       f"{amps[j1]:g} each way")
    return out


def plan_moves(q0_deg, joints1, lo_deg, hi_deg, amps, speeds):
    """[{label, joint, speed, start, target}] in degrees — each joint alone, then all together."""
    moves = []
    q0 = np.asarray(q0_deg, float)

    def reach(j, a):
        return min(q0[j] + a, hi_deg[j] - CLEARANCE_DEG), max(q0[j] - a, lo_deg[j] + CLEARANCE_DEG)

    for j1 in joints1:
        j = j1 - 1
        up, dn = reach(j, amps[j1])
        for sp in speeds:
            cur = q0.copy()
            for tag, v in (("+", up), ("back", q0[j]), ("-", dn), ("back", q0[j])):
                tgt = cur.copy()
                tgt[j] = v
                moves.append({"label": f"J{j1} {tag} @{sp:g}%", "joint": j1, "speed": sp, "start": cur.tolist(),
                              "target": tgt.tolist()})
                cur = tgt
    if len(joints1) > 1:
        up, dn = q0.copy(), q0.copy()
        for j1 in joints1:
            u, d = reach(j1 - 1, amps[j1] / 2.0)
            up[j1 - 1], dn[j1 - 1] = u, d
        for sp in [s for s in ALL_JOINT_SPEEDS if s <= max(speeds)]:
            cur = q0.copy()
            for tag, tgt in (("+", up), ("back", q0), ("-", dn), ("back", q0)):
                moves.append({"label": f"all {tag} @{sp:g}%", "joint": "all", "speed": sp, "start": cur.tolist(),
                              "target": np.asarray(tgt, float).tolist()})
                cur = np.asarray(tgt, float).copy()
    return moves


def run_session(args, cfg, gain_sets, set_order):
    from robotclient import RobotClient
    lo = np.degrees(np.asarray(cfg["software_joint_limit_negative"], float))
    hi = np.degrees(np.asarray(cfg["software_joint_limit_positive"], float))
    joints1 = [int(x) for x in args.joints.split(",") if x.strip()]
    speeds = [float(x) for x in args.speeds.split(",") if x.strip()]
    amps = {j: DEFAULT_AMP[j] * args.amp_scale for j in joints1}
    robot = RobotClient(sync=False)
    robot.connect(args.host, args.port)
    capture, prev_recipe, claimed = None, None, False
    touched = set()                                   # the joints that may not have the XML's gains (apply_gains)
    rf_used = any(split_rf(n)[1] for n in set_order)
    rf_start = None                                   # RTI's tick order at the start, put back at the end
    comp0, applied = (False, False, False), False
    pd_used = any(split_rf(n)[0] == "pd" for n in set_order)
    records, ok = [], True
    names = label_sets(set_order)
    settings = {}
    try:
        st = robot.status()
        rf_start = bool(st.get("can_read_first", True))   # status() since 2026-10-13; older executor: the default, ON
        q0 = np.asarray(robot.get_joints(), float)
        moves = plan_moves(q0, joints1, lo, hi, amps, speeds)
        print(f"Joints now (deg): {np.round(q0, 2).tolist()}")
        for j1 in joints1:
            j = j1 - 1
            u = max(m["target"][j] for m in moves if m["joint"] == j1)
            dn = min(m["target"][j] for m in moves if m["joint"] == j1)
            print(f"  J{j1}: {dn:7.1f} .. {u:7.1f} deg (around {q0[j]:.1f})")
        print(f"Plan per set: {len(moves)} moves at {speeds} % of the EXEC limits, {HOLD_S} s hold after each; "
              f"sets in order: {names}.")
        print("Sets (the current and velocity LIMITS stay the XML's):")
        for nm_full in dict.fromkeys(set_order):
            nm, rf = split_rf(nm_full)
            if rf:
                print(f"  {nm_full:16s} = '{nm}' with option B ON (RTI reads CAN first, sends early)")
                continue
            if nm in PROFILE_SETS:
                print(f"  {nm:16s} XML gains, inertia + Coriolis feedforward ON, every move planned with profile='{nm}'")
            elif nm in COMP_SETS:
                i_on, c_on, f_on = COMP_SETS[nm]
                print(f"  {nm:16s} {'PD CONTROL at the XML stiffness' if nm == 'pd' else 'XML gains'}, inertia feedforward {'ON' if i_on else 'off'}, Coriolis {'ON' if c_on else 'off'}, "
                      f"friction {'ON' if f_on else 'off'}, profile='trapezoid'")
            else:
                print(f"  {nm:16s} " + "  ".join(f"J{j + 1} " + "/".join(f"{gain_sets[nm][j][k]:g}" for k in GAIN_KEYS)
                                                for j in range(6)) + f"   ({'/'.join(GAIN_KEYS)}), feedforward off, profile='trapezoid'")
        problems = room_problems(q0, joints1, lo, hi, amps)
        if problems:
            print("\nNOT ENOUGH ROOM from this pose:")
            for pr in problems:
                print(f"  {pr}")
            print("Move the arm to a free working pose first — e.g. where homing leaves it, the standby pose (J1 0, J2 -105, "
                  "J3 165, J4 0, J5 -40, J6 180 deg) — or lower --amp-scale. Nothing moved.")
            return 2, None
        if not args.go:
            print("DRY RUN: re-run with --go to execute. Nothing moved.")
            return 0, None
        if "friction_ff" not in st:
            print("The executor does not know the friction feedforward switch yet (2026-10-17) — restart the service "
                  "first. Nothing moved.")
            return 2, None
        comp0 = (bool(st.get("inertia_comp", False)), bool(st.get("coriolis_comp", False)),
                 bool(st.get("friction_ff", False)))
        if st.get("state") != "ENABLED" or st.get("homed") is not True or st.get("mode") not in ("IDLE", "EXEC"):
            print(f"Robot must be ENABLED + homed, in IDLE or EXEC (got mode={st.get('mode')} "
                  f"state={st.get('state')} homed={st.get('homed')}). Nothing moved.")
            return 2, None
        capture = Capture()
        claim_control(robot)
        claimed = True
        if st.get("motion_aborted"):
            robot.clear_errors(wait=True)
        if st.get("mode") != "EXEC":
            print("Entering EXEC (no motion).")
            robot.enter_exec_mode(wait=True)
        prev_recipe = st.get("recipe")
        robot.reload_recipes()
        robot.set_recipe(RECIPE)
        time.sleep(0.5)
        if capture.last_tick() is None:
            print("No telemetry with the tracking fields is arriving on UDP 30003. "
                  "On a PC, call robot.subscribe_telemetry() first: as shipped the robot "
                  "sends its telemetry to itself. Nothing moved.")
            return 2, None
        for set_full, label in zip(set_order, names):
            set_name, rf = split_rf(set_full)
            print(f"\n=== set '{label}' ===")
            applied = True
            if rf_used:
                robot.set_can_read_first(rf)              # this set's order (option B ON at RTI start since 2026-10-12)
            settings[label] = set_settings(set_full, gain_sets, rf_used, rf_start)
            if pd_used:
                robot.set_exec_control_mode(settings[label]["control"])        # nothing moves: at rest since the last set
            apply_set(robot, set_name, gain_sets, touched)
            time.sleep(1.0)                               # let the hold settle on the new setup
            for i, mv in enumerate(moves, 1):
                t0 = capture.last_tick()
                robot.move_joints(*[float(x) for x in mv["target"]], **move_options(set_name, mv["speed"]))
                fails = robot.wait_idle(timeout=60.0, raise_on_error=False)
                time.sleep(HOLD_S)
                t1 = capture.last_tick()
                print(f"  [{i:3d}/{len(moves)}] {mv['label']}")
                if fails:
                    print(f"Move failed: {fails}. Stopping the session.")
                    ok = False
                    break
                records.append({"set": label, **mv, "t0": t0, "t1": t1})
            if not ok:
                break
    except (Exception, KeyboardInterrupt) as exc:
        print("\nInterrupted — stopping the robot." if isinstance(exc, KeyboardInterrupt)
              else f"\n!!! {type(exc).__name__}: {exc} — stopping the robot.")
        ok = False
        try:
            robot.stop(wait=True)                         # at rest before the gains change under it
        except Exception:
            pass
    finally:
        if pd_used and applied:
            try:
                robot.set_exec_control_mode("pid")
            except Exception as exc:
                print(f"!!! could not switch programs back to PID control ({exc}) — the robot does it itself when this test "
                      "gives up control")
        if rf_used and rf_start is not None:
            try:
                robot.set_can_read_first(rf_start)        # the order the robot had before the run
            except Exception as exc:
                print(f"!!! could not restore the tick order ({exc}) — RTI starts in system.xml's at its next start")
        if touched:
            asked = sorted(touched)
            failed = restore_gains(robot, gain_sets["new"], touched)
            print("The XML's gains were put back on " + (", ".join(f"J{j}" for j in asked if j not in failed) or "no joint") + ".")
            if failed:
                ok = False
                print("!!! NOT CONFIRMED on " + "; ".join(f"J{j} ({why})" for j, why in failed.items()) + ": these joints may "
                      "still have another set's gains. Do not use the arm before they are re-applied (the dashboard's Tune "
                      "Joint) or the service is restarted.")
        if applied:                                   # every set sets the three switches (a gain set: all off)
            try:
                set_comp(robot, *comp0)
                print(f"Inertia / Coriolis / friction feedforward back to how they were: {'ON' if comp0[0] else 'off'} / "
                      f"{'ON' if comp0[1] else 'off'} / {'ON' if comp0[2] else 'off'}.")
            except Exception as exc:
                print(f"!!! COULD NOT RESTORE THE FEEDFORWARD SWITCHES ({exc}) — check the dashboard's Inertia / Coriolis "
                      f"/ Friction FF buttons (or restart the service: they start as system.xml <dynamics_feedforward> says).")
        if capture is not None:
            capture.stop()
        try:
            if prev_recipe and prev_recipe != RECIPE:
                robot.set_recipe(prev_recipe)
        except Exception as exc:
            print(f"Could not restore recipe {prev_recipe!r}: {exc}")
        if claimed:
            try:
                robot.release_control()
            except Exception:
                pass
        robot.disconnect()
    if capture is None or not records:
        return (0 if ok else 1), None
    return (0 if ok else 1), (capture.packets, records, names, settings)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=29000)
    ap.add_argument("--go", action="store_true", help="actually move the arm")
    ap.add_argument("--selftest", action="store_true", help="check the analysis on synthetic data and exit")
    ap.add_argument("--sets", default="new,old,new",
                    help="sets in order: gains new / old, feedforward off / inertia / coriolis / inertia+coriolis, pd (PD "
                         "control), or profile trapezoid / ruckig / s_curve / quintic / toppra; any + '_rf': option B ON "
                         "(read first, send early)")
    ap.add_argument("--joints", default="1,2,3,4,5,6", help="1-based joints to move")
    ap.add_argument("--speeds", default=",".join(f"{s:g}" for s in DEFAULT_SPEEDS), help="percent of the EXEC limits")
    ap.add_argument("--amp-scale", type=float, default=1.0, help="scale the default amplitudes (<= 1 to be gentler)")
    ap.add_argument("--compare", nargs=2, metavar=("A.json", "B.json"), help="put two saved runs side by side")
    ap.add_argument("--reanalyse", metavar="RUN.json", help="recompute a saved run's metrics from its .npz (no robot)")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if args.reanalyse:
        if robot_enabled(args.host, args.port):
            print("The arm is ENABLED: the analysis is heavy for the Pi and would slow RTI's loop. Disable it first.")
            return 2
        return analyse_saved(args.reanalyse)
    if args.compare:
        a, b = (json.load(open(p)) for p in args.compare)
        merged, order = {}, []
        for tag, run in (("A", a), ("B", b)):
            for s in run["set_names"]:
                merged[f"{tag}:{s}"] = run["summary"][s]
                order.append(f"{tag}:{s}")
        print_report(merged, order, f"A = {args.compare[0]}\nB = {args.compare[1]}")
        return 0
    if args.amp_scale > 1.0:
        print("--amp-scale above 1 is refused: these moves are meant to stay small.")
        return 2
    set_order = [s.strip() for s in args.sets.split(",") if s.strip()]
    import config.xml_parser as xp
    from project_paths import GRIPPERS_DIR, ROBOTS_DIR, SYSTEM_XML
    sysc = xp.load_system_config(SYSTEM_XML, ROBOTS_DIR)
    cfg = xp.load_full_robot_config(str(sysc["robot_xml_path"]), grippers_dir=GRIPPERS_DIR,
                                    active_gripper=sysc["active_gripper"])
    gain_sets = read_gain_sets(str(sysc["robot_xml_path"]))
    if any(split_rf(s)[0] not in gain_sets and split_rf(s)[0] not in COMP_SETS and split_rf(s)[0] not in PROFILE_SETS
           for s in set_order):
        print(f"Unknown set in {set_order}; known: {list(gain_sets) + list(COMP_SETS) + list(PROFILE_SETS)} (each "
              f"may end in '_rf': option B ON for that set).")
        return 2
    rc, got = run_session(args, cfg, gain_sets, set_order)
    if got is None:
        return rc
    packets, records, names, settings = got
    out_dir = os.path.join(_ROOT, "temp_data", "tracking")
    os.makedirs(out_dir, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    base = os.path.join(out_dir, stamp)
    with open(base + ".raw", "wb") as fh:                 # cheap: no parsing on the Pi while the arm may be enabled
        fh.write(b"\n".join(packets))
    with open(base + ".json", "w") as fh:
        json.dump({"set_names": names, "settings": settings, "records": records, "gains": dict(gain_sets),
                   "pd_gains": [{"KP": float(p), "KD": float(d)} for p, d in zip(cfg["motor_KP"], cfg["motor_KD"])],
                   "args": vars(args),
                   "delta_t": float(cfg.get("delta_t", 0.004)), "analysed": False}, fh, indent=1)
    rel = os.path.relpath(base, _ROOT)
    print(f"\nRaw recording saved: {rel}.raw + .json ({len(packets)} packets).")
    if robot_enabled(args.host, args.port) is not False:
        print("Not analysed yet: the analysis is heavy for the Pi while the arm is enabled. Disable the arm, then:\n"
              f"  cd ~/Desktop/RCB-Runtime && .venv/bin/python api_tests/66_tracking.py --reanalyse {rel}.json")
        return rc
    return analyse_saved(base + ".json") or rc


def analyse_saved(json_path):
    """Parse (.raw -> .npz once), analyse and report a saved run; the metrics go into <run>_reanalysed.json."""
    run = json.load(open(json_path))
    stem = json_path[:-5]
    d = run_arrays(stem)
    moves = analyse(d, run["records"], float(run.get("delta_t", 0.004)))
    summ = summarise(moves)
    names = [n for n in run["set_names"] if n in summ]
    print_report(summ, names, f"=== {json_path} ===")
    run.update({"summary": summ, "moves": moves, "set_names": names, "analysed": True})
    out = stem + "_reanalysed.json"
    with open(out, "w") as fh:
        json.dump(run, fh, indent=1)
    print(f"\nSaved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
