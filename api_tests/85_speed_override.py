#!/usr/bin/env python3
"""85: the runtime speed override on a real move (2026-12-23, TODO/speed_override_plan.md S4).

set_speed_override(percent), 1-100: every queued move, the one in progress included, plays at that share of its planned
speed, on the same path. One EXEC joint move, the main joint (J1) and a second one (J5, a fifth of the travel) together
on a straight joint-space line, as 73 — played five ways:
  full     at 100 %: the REFERENCE. The plan's speed at every point of the path, the tracking error, RTI's tick time.
  steady   the override set to --percent (20) BEFORE the move: the same path; the commanded speed that share of the
           reference's at every point (from the first tick: no ramp down from 100); 100 / percent times the ticks; the
           acceleration (percent / 100)^2 of the reference's; ends on the target; the status says so; RTI's tick time
           next to the reference's (a tick at a rate reads between two samples).
  change   started at 100 %, lowered to --percent once the main joint is --at (0.2) of the way, raised back to 100 %
           --dwell s after the rate has arrived: both changes are ramps — every joint within EXEC's acceleration, the
           jerk a ramp, the rate there within its S-curve's time (+ 40 / 60 %), passing the value by at most 0.02, never
           above 100 %; on the path; ends on the target; the tracking error next to the reference's (A / B).
  pause    at --percent: paused at 0.4 of the way, resumed after --hold s: back to the OVERRIDE, not to 100 %.
  delay    move, delay(1 s), move back, at 100 % and at 50 %: the moves take twice as long, the delay the same time.

The rate is read from the robot's own per-tick telemetry (the `tracking` recipe): the commanded speed over the
reference's at the same point of the path, where the reference moves faster than 15 % of its top speed.

Between cases the joints go back to the start (EXEC, 20 %, override 100 %); the override is 100 % again when the test
ends, however it ends. Before: the arm ENABLED, homed, error-free; the joints free to move --deg from where they are (the
test refuses otherwise). THE SWEEP IS YOURS TO CHECK against the cell: the main joint turns --deg (+ = towards its
positive limit), the second a fifth of that towards the side with more room. Run it in the simulator first:
    .venv/bin/python tools/sim_run.py --tests "01_mode --go,85_speed_override --go"
On the arm, someone at the E-stop:
    cd ~/Desktop/RCB-Runtime && .venv/bin/python api_tests/85_speed_override.py --go
Another joint, slowly (J3 alone, 20 deg towards its negative limit):
    cd ~/Desktop/RCB-Runtime && .venv/bin/python api_tests/85_speed_override.py --go --joint 3 --with-joint 0 --deg -20 --speed 20
Options: --deg (50), --speed (60), --percent (20), --cases full,steady,change,pause,delay, --at (0.2), --dwell (0.4 s),
--hold (1.0 s), --joint (1), --with-joint (5; 0 = none), --selftest (the analysis on synthetic traces; no robot),
--reanalyse temp_data/speed_override/<run> (each case's raw telemetry is saved there). Exit 0 = all passed, 1 = a check
failed, 2 = refused / not run.
"""
import argparse
import contextlib
import io
import json
import math
import os
import struct
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
MAIN, SECOND = 0, 4             # the joints that move (0-based); SECOND None = the main joint alone (--with-joint 0)
DT = 0.004
SECOND_RATIO = 0.2              # the second joint's travel / the main joint's
V_EPS = 2e-4                    # rad/s: a commanded speed above this = moving (the telemetry has 4 decimals)
SLOW = 0.15                     # the rate is read only where the reference moves faster than this x its top speed
RATE_TOL = 0.01                 # the rate read from the telemetry against the one asked for
PASS_TOL = 0.02                 # how far the rate may pass a new value while it settles (the path speeds up meanwhile)
SETTLE = 10                     # valid ticks in a row at a value = the rate has arrived
EVT_SLACK = 6                   # ticks from the newest telemetry packet at the send to RTI's first tick with it
# A ramp, not a step. The handler bounds the rate's share of a joint's jerk (w r''); a change of speed on a path that
# itself accelerates adds 3 x the plan's acceleration x the rate x the rate's speed, and the plan's own jerk is there
# too (dummy_test_scripts/test_speed_override.py D: 1.13 x EXEC's + the plan's). A step is hundreds of times the limit.
# The real handler replayed offline with PAR6's limits (2026-12-23): 1.1-1.7 x at --speed 20 to 60. One reading above
# 2 is the HANDLER's, and this check says so: at --speed 100 the plan's own jerk is EXEC's already and its
# acceleration term reaches 2.7 x for a few ticks (the move is too short there anyway) — TODO/speed_override_plan.md
# §9 "The landing at 100 %" (the one-tick cut that section found at --speed 20, 2.4 x, is gone: the landing looks ahead).
JERK_TOL = 2.0
LINE_TOL_DEG = 0.003            # the telemetry's 5 decimals (0.0006 deg) on two joints, plus margin
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, "temp_data", "speed_override")

fails = []


def check(name, ok, detail=""):
    print(("  PASS  " if ok else "  FAIL  ") + name + ("" if ok or detail == "" else f"   [{detail}]"), flush=True)
    if not ok:
        fails.append(name)


# ------------------------------------------------------------------------------------------------ the analysis
def joints():
    return [MAIN] if SECOND is None else [MAIN, SECOND]


def blocks(d):
    """The stretches of commanded motion, [(first, last)], by the main joint's commanded speed (a pause, or a delay
    between two moves, splits them)."""
    moving = (np.abs(d["j_sc"][:, MAIN]) > V_EPS).astype(np.int8)
    edges = np.diff(np.concatenate(([0], moving, [0])))
    return list(zip(np.nonzero(edges == 1)[0].tolist(), (np.nonzero(edges == -1)[0] - 1).tolist()))


def k_after(d, tick):
    """The first packet after telemetry tick `tick` (a command sent then acts from here on), or None."""
    later = np.nonzero(d["tick"] > tick)[0] if tick is not None else []
    return int(later[0]) if len(later) else None


def crossing_ticks(tick, togo, travel):
    """RTI ticks from 10 % to 90 % of the travel (the ends, where the speed is below what the telemetry resolves, left
    out). Counted on the packets' own tick numbers: a lost packet does not shorten it."""
    start = np.nonzero(togo <= 0.9 * travel)[0]
    end = np.nonzero(togo <= 0.1 * travel)[0]
    return int(tick[end[0]] - tick[start[0]]) if len(start) and len(end) else None


def reference(d, target):
    """The plan as played at 100 %: the main joint's commanded speed against the distance still to go, the top
    acceleration of each moving joint, the ticks from 10 % to 90 % of the travel, the tracking error (deg). None when
    the packets do not hold exactly one move."""
    found = blocks(d)
    if len(found) != 1:
        return None
    a, b = found[0]
    sgn = 1.0 if target[MAIN] >= d["j_pc"][a, MAIN] else -1.0
    togo = sgn * (target[MAIN] - d["j_pc"][a:b + 1, MAIN])
    speed = np.abs(d["j_sc"][a:b + 1, MAIN])
    order = np.argsort(togo, kind="stable")
    travel = float(togo.max())
    return {"sgn": sgn, "togo": togo[order], "speed": speed[order], "peak": float(speed.max()), "travel": travel,
            "acc": np.max(np.abs(d["j_ac"][a:b + 2][:, joints()]), axis=0),
            "ticks": crossing_ticks(d["tick"][a:b + 1], togo, travel),
            "track": track_error(d, a, b)}


def to_go(d, ref, target):
    return ref["sgn"] * (target[MAIN] - d["j_pc"][:, MAIN])


def plan_speed(d, ref, target):
    """The reference's speed of the main joint at each packet's point of the path (rad/s)."""
    return np.interp(to_go(d, ref, target), ref["togo"], ref["speed"])


def rates(d, ref, target):
    """The rate per packet: the commanded speed over the reference's at the same point of the path; NaN where the
    reference is slower than SLOW x its top speed (the ends: a ratio of two small numbers)."""
    planned = plan_speed(d, ref, target)
    rate = np.full(len(planned), np.nan)
    ok = planned >= SLOW * ref["peak"]
    rate[ok] = np.abs(d["j_sc"][ok, MAIN]) / planned[ok]
    return rate


def valid(rate, a, b):
    """The rates read between packets a and b (b not included)."""
    part = rate[max(0, a):max(0, b)]
    return part[~np.isnan(part)]


def arrive(rate, start, value):
    """The first packet >= start from which the rate reads `value` (RATE_TOL) on SETTLE packets in a row; None."""
    run = 0
    for i in range(max(0, start), len(rate)):
        run = run + 1 if not np.isnan(rate[i]) and abs(rate[i] - value) <= RATE_TOL else 0
        if run >= SETTLE:
            return i - SETTLE + 1
    return None


def scurve_ticks(delta, speed, ratio, a_lim, j_lim):
    """Ticks of the rate's S-curve over `delta` where the main joint's planned speed is `speed` (rad/s) and the second
    joint's `ratio` x that: the rate's limits are the smallest a / |w| and j / |w| of the moving joints
    (motion/exec_handler.py _rate_step)."""
    ra, rj = a_lim[MAIN] / speed, j_lim[MAIN] / speed
    if SECOND is not None and ratio > 0.0:
        ra, rj = min(ra, a_lim[SECOND] / (speed * ratio)), min(rj, j_lim[SECOND] / (speed * ratio))
    t = delta / ra + ra / rj if delta >= ra * ra / rj else 2.0 * math.sqrt(delta / rj)
    return t / DT


def track_error(d, a, b):
    """The largest |measured - commanded| position of each moving joint between packets a and b (deg)."""
    return np.degrees(np.max(np.abs(d["j_p"][a:b + 1] - d["j_pc"][a:b + 1])[:, joints()], axis=0))


def path_checks(case, d, target):
    """What every case must show: the commanded points on the start -> target line, the main joint never back, the
    commanded end ON the target and the measured arm within 0.1 deg of it."""
    found = blocks(d)
    a, b = found[0][0], found[-1][1]
    pc = d["j_pc"]
    sgn = 1.0 if target[MAIN] >= pc[a, MAIN] else -1.0
    if SECOND is not None:
        lam = (pc[a:b + 1, MAIN] - pc[a, MAIN]) / (target[MAIN] - pc[a, MAIN])
        off = float(np.max(np.degrees(np.abs(pc[a:b + 1, SECOND] - (pc[a, SECOND] + lam * (target[SECOND] - pc[a, SECOND]))))))
        check(f"{case}: every commanded point on the start -> target line (J{SECOND + 1} off it {off:.4f} deg)",
              off <= LINE_TOL_DEG, f"{off:.4f}")
    back = max(0.0, float(np.degrees(np.max(-sgn * np.diff(pc[a:b + 1, MAIN]))))) if b > a else 0.0
    check(f"{case}: the commanded J{MAIN + 1} never turned back ({back:.4f} deg)", back <= 0.001)
    cmd = float(np.degrees(np.max(np.abs(pc[-1, joints()] - target[joints()]))))
    meas = float(np.degrees(np.max(np.abs(d["j_p"][-1, joints()] - target[joints()]))))
    check(f"{case}: ends ON the target (commanded {cmd:.4f} deg off, measured {meas:.3f})", cmd <= 0.001 and meas <= 0.1)


def judge_full(d, target):
    ref = reference(d, target)
    check("full: one move at 100 % recorded (the reference)", ref is not None and ref["ticks"] is not None,
          f"{len(blocks(d))} stretches of motion")
    if ref is None or ref["ticks"] is None:
        return None
    print(f"    J{MAIN + 1} peaks at {math.degrees(ref['peak']):.1f} deg/s; 10 % -> 90 % of the travel in {ref['ticks']} "
          f"ticks; tracking error {np.round(ref['track'], 3).tolist()} deg")
    path_checks("full", d, target)
    return ref


def judge_steady(d, ref, target, pct, status):
    share = pct / 100.0
    found = blocks(d)
    check(f"steady: one move recorded at {pct:g} %", len(found) == 1, f"{len(found)} stretches of motion")
    if len(found) != 1:
        return
    a, b = found[0]
    rate = valid(rates(d, ref, target), a, b + 1)
    worst = float(np.max(np.abs(rate - share))) if len(rate) else float("nan")
    check(f"steady: the commanded speed is {pct:g} % of the reference's at every point of the path, from the first one "
          f"read (worst {worst:.4f} off the rate {share:g})", len(rate) > 20 and worst <= RATE_TOL, f"{len(rate)} read")
    ticks = crossing_ticks(d["tick"], to_go(d, ref, target), ref["travel"])
    want = ref["ticks"] / share
    check(f"steady: 10 % -> 90 % of the travel in {ticks} ticks = {100.0 / pct:.2f} x the reference's {ref['ticks']} "
          f"(1 %, 2 ticks)", ticks is not None and abs(ticks - want) <= 0.01 * want + 2, f"expected {want:.0f}")
    acc = np.max(np.abs(d["j_ac"][a:b + 2][:, joints()]), axis=0)
    check(f"steady: the commanded acceleration ({pct:g} / 100)^2 of the reference's (at most 1.15 x that)",
          bool(np.all(acc <= 1.15 * share * share * ref["acc"] + 0.005)), f"{np.round(acc / ref['acc'], 4).tolist()}")
    check(f"steady: the status says so while it plays (speed_override {pct:g}, exec_rate {share:g})",
          status is not None and abs(status[0] - pct) <= 1e-6 and abs(status[1] - share) <= 0.005, status)
    path_checks("steady", d, target)


def judge_change(d, ref, target, pct, events, a_lim, j_lim):
    share = pct / 100.0
    found = blocks(d)
    k_lo, k_hi = k_after(d, events.get("low")), k_after(d, events.get("high"))
    in_move = bool(found) and None not in (k_lo, k_hi) and found[0][0] < k_lo < k_hi <= found[-1][1]
    check("change: both changes went out while the move played", in_move, (k_lo, k_hi, found))
    if not in_move:
        return
    a, b = found[0][0], found[-1][1]
    rate = rates(d, ref, target)
    planned = plan_speed(d, ref, target)
    pc = d["j_pc"]
    ratio = 0.0 if SECOND is None else abs((target[SECOND] - pc[a, SECOND]) / (target[MAIN] - pc[a, MAIN]))
    before = valid(rate, a, k_lo)
    check("change: at 100 % until the change (the commanded speed is the reference's)",
          len(before) > 0 and float(np.max(np.abs(before - 1.0))) <= RATE_TOL,
          f"{len(before)} read" if not len(before) else f"{float(np.max(np.abs(before - 1.0))):.4f}")
    # ---- lowered
    # The rate's limits follow the plan's speed at the playhead, and the plan goes on while the rate changes: the time
    # is judged against the S-curve at the FASTEST planned speed of the stretch (the tightest limits).
    land_lo = arrive(rate, k_lo, share)
    allow = int(1.4 * scurve_ticks(1.0 - share, float(np.max(planned[k_lo:k_hi + 1])), ratio, a_lim, j_lim)) + EVT_SLACK + 3
    took = None if land_lo is None else int(d["tick"][land_lo] - d["tick"][k_lo])
    check(f"change: lowered to {pct:g} %: the rate is there {took} ticks after the command (its S-curve + 40 %, "
          f"+ {EVT_SLACK + 3}: <= {allow})", took is not None and took <= allow)
    # (1.4 and, for the raise, 1.6: the rate passes a value slightly and comes back where the path speeds up.)
    low = valid(rate, k_lo, k_hi)
    under = share - float(np.min(low)) if len(low) else float("nan")
    check(f"change: ... passing it by at most {PASS_TOL} on the way (by {max(0.0, under):.4f})",
          len(low) > 0 and under <= PASS_TOL)
    held = valid(rate, land_lo, k_hi) if land_lo is not None else np.zeros(0)
    check(f"change: ... and it stays at {share:g} until the next change",
          len(held) > 0 and float(np.max(np.abs(held - share))) <= RATE_TOL, f"{len(held)} read")
    # ---- raised
    land_hi = arrive(rate, k_hi, 1.0)
    allow = int(1.6 * scurve_ticks(1.0 - share, float(np.max(planned[k_hi:b + 1])), ratio, a_lim, j_lim)) + EVT_SLACK + 3
    took = None if land_hi is None else int(d["tick"][land_hi] - d["tick"][k_hi])
    check(f"change: raised back to 100 %: the rate is there {took} ticks after the command (its S-curve + 60 %, "
          f"+ {EVT_SLACK + 3}: <= {allow})", took is not None and took <= allow,
          "the move ended first: use a longer --deg, or a lower --at / --dwell" if land_hi is None else "")
    whole = valid(rate, a, b + 1)
    check(f"change: never faster than the plan (the rate at most {float(np.max(whole)):.4f})",
          float(np.max(whole)) <= 1.0 + 0.005)
    after = valid(rate, land_hi, b + 1) if land_hi is not None else np.zeros(0)
    check("change: ... and at 100 % from there to the end",
          len(after) > 0 and float(np.max(np.abs(after - 1.0))) <= RATE_TOL, f"{len(after)} read")
    # ---- how the changes were made
    acc = float(np.max(np.abs(d["j_ac"][a:b + 2][:, joints()]) / a_lim[joints()]))
    check(f"change: every joint within EXEC's acceleration throughout — a ramp, never a step (peak {acc:.3f} x)",
          acc <= 1.0 + 2e-3, f"{acc:.4f}")
    worst, where = 0.0, ""
    for name, start, end in (("lowered", k_lo, land_lo if land_lo is not None else k_hi),
                             ("raised", k_hi, land_hi if land_hi is not None else b)):
        first = max(a, start - 1)
        window = d["j_ac"][first:min(b + 2, end + 3)][:, joints()]
        if len(window) > 1:
            ratio = np.max(np.abs(np.diff(window, axis=0)) / DT / j_lim[joints()], axis=1)
            i = int(np.argmax(ratio))
            if float(ratio[i]) > worst:
                worst = float(ratio[i])
                where = (f"while it is {name}, {int(d['tick'][first + i + 1] - d['tick'][start])} ticks after the "
                         f"command; the rate arrives {int(d['tick'][end] - d['tick'][start])} ticks after it")
    check(f"change: the commanded jerk while the rate changes a ramp (peak {worst:.2f} x EXEC's <= {JERK_TOL})",
          worst <= JERK_TOL, f"{worst:.3f} {where}")
    err = track_error(d, k_lo, min(b, (land_hi if land_hi is not None else b) + 50))
    print(f"    tracking error while the rate changed {np.round(err, 3).tolist()} deg; the reference's whole move "
          f"{np.round(ref['track'], 3).tolist()} deg")
    check("change: the arm follows as well as at 100 % (the tracking error at most 1.5 x the reference's + 0.05 deg)",
          bool(np.all(err <= 1.5 * ref["track"] + 0.05)), f"{np.round(err, 3).tolist()}")
    path_checks("change", d, target)


def judge_pause(d, ref, target, pct, events, hold_s):
    share = pct / 100.0
    found = blocks(d)
    k_p = k_after(d, events.get("pause"))
    ok = len(found) >= 2 and k_p is not None and found[0][0] < k_p <= found[0][1] + EVT_SLACK
    check(f"pause: paused during the move at {pct:g} % and resumed (two stretches of motion)", ok, (k_p, found))
    if not ok:
        return
    rate = rates(d, ref, target)
    rest, resumed = found[0][1] + 1, found[1][0]
    before = valid(rate, found[0][0], k_p)
    check(f"pause: at {pct:g} % until the pause", len(before) > 0 and float(np.max(np.abs(before - share))) <= RATE_TOL,
          f"{len(before)} read")
    held = float(d["tick"][resumed] - d["tick"][rest]) * DT
    check(f"pause: braked to rest and held ({held:.2f} s of the {hold_s:g} s asked for)", held >= 0.5 * hold_s)
    after = valid(rate, resumed, found[-1][1] + 1)
    top = float(np.max(after)) if len(after) else float("nan")
    check(f"pause: resume goes back to the OVERRIDE, not to 100 % (the rate afterwards at most {top:.4f}; "
          f"<= {share + PASS_TOL:g})", len(after) > 0 and top <= share + PASS_TOL)
    check(f"pause: ... and arrives at {share:g}", arrive(rate, resumed, share) is not None)
    path_checks("pause", d, target)


def judge_delay(d_full, d_slow, pct, seconds):
    share = pct / 100.0
    gaps, lengths = [], []
    for name, d in (("100 %", d_full), (f"{pct:g} %", d_slow)):
        found = blocks(d)
        if len(found) != 2:
            check(f"delay: move, delay, move back recorded at {name} (two stretches of motion)", False, found)
            return
        gaps.append(float(d["tick"][found[1][0]] - d["tick"][found[0][1]] - 1) * DT)
        lengths.append(int(d["tick"][found[0][1]] - d["tick"][found[0][0]] + 1))
    print(f"    at rest between the moves: {gaps[0]:.3f} s at 100 %, {gaps[1]:.3f} s at {pct:g} %; the first move "
          f"{lengths[0]} / {lengths[1]} ticks")
    check(f"delay: the override was in force (the move at {pct:g} % takes {100.0 / pct:.1f} x the ticks, 5 %, 20 ticks)",
          abs(lengths[1] - lengths[0] / share) <= 0.05 * lengths[0] / share + 20, lengths)
    check(f"delay: at 100 % the arm rests {seconds:g} s between the moves (up to 0.6 s more: the end of one move, the "
          f"start of the next)", seconds - 0.05 <= gaps[0] <= seconds + 0.6, f"{gaps[0]:.3f}")
    check(f"delay: at {pct:g} % it rests the SAME time (0.1 s): a delay counts time, the override does not stretch it",
          abs(gaps[1] - gaps[0]) <= 0.1, f"{gaps[1] - gaps[0]:+.3f} s")


# ------------------------------------------------------------------------------------------------ the selftest
def _smooth(x):
    x = min(1.0, max(0.0, x))
    return x * x * x * (10.0 - 15.0 * x + 6.0 * x * x)


def _plan(deg=50.0, n=417):
    """A plan as the telemetry would show it: n samples from rest to rest, the main joint `deg` (60 deg/s at the top),
    the second a fifth of it. Index 0 = the start."""
    t = (np.arange(n) + 1) * DT
    period, dist = n * DT, math.radians(deg)
    pos, vel = np.zeros((n + 1, 6)), np.zeros((n + 1, 6))
    pos[1:, MAIN] = dist * (t / period - np.sin(2 * np.pi * t / period) / (2 * np.pi))
    vel[1:, MAIN] = (dist / period) * (1.0 - np.cos(2 * np.pi * t / period))
    pos[:, 4], vel[:, 4] = SECOND_RATIO * pos[:, MAIN], SECOND_RATIO * vel[:, MAIN]
    return pos, vel


def _play(pos, vel, rate_at, lead=30, tail=90, off=0.0):
    """The plan played at rate_at(tick, fraction of the plan played) per tick -> the telemetry arrays (to_arrays), the
    measured arm ON the commanded one. off: the second joint that far (rad) off the line in the middle third."""
    n = len(pos) - 1
    rows = [(pos[0].copy(), np.zeros(6), np.zeros(6))] * lead
    p, last, tick = 0.0, np.zeros(6), 0
    while p < n - 1e-9 and tick < 40000:
        rate = rate_at(tick, p / n)
        p = min(p + rate, float(n))
        i = min(int(math.floor(p)), n - 1)
        q = pos[i] + (p - i) * (pos[i + 1] - pos[i])
        v = (vel[i] + (p - i) * (vel[i + 1] - vel[i])) * rate
        if off and n / 3 < p < 2 * n / 3:
            q = q.copy()
            q[4] += off
        rows.append((q, v, (v - last) / DT))
        last, tick = v, tick + 1
    rows += [(pos[-1].copy(), np.zeros(6), -last / DT)] + [(pos[-1].copy(), np.zeros(6), np.zeros(6))] * tail
    q, v, a = (np.array([r[k] for r in rows]) for k in range(3))
    return {"j_pc": q, "j_p": q.copy(), "j_sc": v, "j_s": v.copy(), "j_ac": a, "tick": np.arange(len(rows)),
            "mode": np.array(["EXEC"] * len(rows))}


def _changing(share, events, lead=30, ramp=90, dwell=100, dip=0.0, back_to=1.0, at=0.2):
    """rate_at for `change`: 100 % until `at` of the plan, a smooth ramp to `share` (- dip, then up to it) over `ramp`
    ticks, `dwell` ticks there, a ramp to back_to. The telemetry ticks of the two commands land in `events`."""
    state = {"lo": None, "hi": None}

    def rate_at(tick, frac):
        if state["lo"] is None:
            if frac < at:
                return 1.0
            state["lo"] = tick
            events["low"] = lead + tick - 3                   # sent 2 ticks before RTI's first tick with it
        k = tick - state["lo"]
        if k < ramp:
            return 1.0 + (share - dip - 1.0) * _smooth((k + 1) / ramp)
        if k < ramp + dwell:
            return share - dip * (1.0 - _smooth((k - ramp + 1) / 20.0))
        if state["hi"] is None:
            state["hi"] = tick
            events["high"] = lead + tick - 3
        return share + (back_to - share) * _smooth((tick - state["hi"] + 1) / ramp)
    return rate_at


def _pausing(share, events, lead=30, hold=250, resume_to=None):
    """rate_at for `pause`: `share` until 0.4 of the plan, a ramp to rest over 60 ticks, `hold` ticks, a ramp to
    resume_to (the override) over 80."""
    state = {"at": None}
    resume_to = share if resume_to is None else resume_to

    def rate_at(tick, frac):
        if state["at"] is None:
            if frac < 0.4:
                return share
            state["at"] = tick
            events["pause"] = lead + tick - 3
        k = tick - state["at"]
        if k < 60:
            return share * (1.0 - _smooth((k + 1) / 60.0))
        if k < 60 + hold:
            return 0.0
        return resume_to * _smooth((k - 60 - hold + 1) / 80.0)
    return rate_at


def _there_and_back(pos, vel, rate, rest_ticks):
    """move, `rest_ticks` at rest, move back — played at `rate`."""
    out = _play(pos, vel, lambda tick, frac: rate, tail=0)
    home = _play(pos[::-1].copy(), -vel[::-1], lambda tick, frac: rate, lead=rest_ticks)
    both = {k: np.concatenate([out[k], home[k]]) for k in out}
    both["tick"] = np.arange(len(both["tick"]))
    return both


def selftest():
    """The analysis on synthetic traces whose answers are known: clean runs pass; a wrong rate, a step, a change far
    too slow, a rate that dips below the value, one that never comes back to 100 %, a resume to 100 %, a stretched
    delay and a point off the line are caught."""
    global fails
    print("85 selftest: the analysis on synthetic traces")
    a_lim = np.radians([458.4, 343.8, 458.4, 1145.9, 859.4, 2578.3])          # PAR6's EXEC limits, 2026-12-23
    j_lim = np.radians([1833.5, 2291.8, 3437.7, 11459.2, 8594.4, 25783.1])
    pos, vel = _plan()
    target = pos[-1].copy()
    got = {}

    def failures(judge):
        """The names of the checks `judge` fails; what it prints is kept off the screen (a bad trace's FAIL lines are
        the point of it, and would read as failures of the selftest)."""
        global fails
        kept, fails = fails, []
        with contextlib.redirect_stdout(io.StringIO()):
            judge()
        failed, fails = fails, kept
        return failed

    full_fails = failures(lambda: got.__setitem__("ref", judge_full(_play(pos, vel, lambda tick, frac: 1.0), target)))
    ref = got["ref"]
    clean_full = ref is not None and not full_fails
    if ref is None:
        check("selftest: the reference is read from a clean move", False, full_fails)
        return 1

    def steady(rate, said=None, off=0.0):
        d = _play(pos, vel, lambda tick, frac: rate, off=off)
        return failures(lambda: judge_steady(d, ref, target, 20.0, (20.0, 0.2) if said is None else said))

    def change(**kw):
        events = {}
        d = _play(pos, vel, _changing(0.2, events, **kw))
        return failures(lambda: judge_change(d, ref, target, 20.0, events, a_lim, j_lim))

    def pause(**kw):
        events = {}
        d = _play(pos, vel, _pausing(0.2, events, **kw))
        return failures(lambda: judge_pause(d, ref, target, 20.0, events, 1.0))

    def delay(rest_slow):
        return failures(lambda: judge_delay(_there_and_back(pos, vel, 1.0, 250), _there_and_back(pos, vel, 0.5, rest_slow),
                                            50.0, 1.0))

    clean = [steady(0.2), change(), pause(), delay(250)]
    check("selftest: the reference is read from a clean move", clean_full, full_fails)
    check("selftest: a clean steady run, change, pause and delay pass", not any(clean), [f for c in clean for f in c][:3])
    check("selftest: a move played at 25 % when 20 % was asked for is caught (the speed, and the ticks)",
          any("commanded speed" in f for f in steady(0.25)) and any("x the reference's" in f for f in steady(0.25)))
    check("selftest: a status that still says 100 % is caught", any("status" in f for f in steady(0.2, said=(100.0, 1.0))))
    check("selftest: the second joint 0.05 deg off the line is caught",
          any("line" in f for f in steady(0.2, off=math.radians(0.05))))
    step = change(ramp=1)
    check("selftest: a rate changed in ONE tick is caught (the acceleration, and the jerk)",
          any("acceleration" in f for f in step) and any("jerk" in f for f in step), step[:2])
    check("selftest: a change that takes 2 s is caught (not there in its S-curve's time)",
          any("lowered" in f for f in change(ramp=500, dwell=10)))
    check("selftest: a rate that dips 0.1 below the value is caught", any("passing it" in f for f in change(dip=0.1)))
    check("selftest: a rate that never comes back to 100 % is caught",
          any("raised back" in f for f in change(back_to=0.2)))
    check("selftest: a resume that goes to 100 % instead of the override is caught",
          any("OVERRIDE" in f for f in pause(resume_to=1.0)))
    check("selftest: a delay that takes twice as long at 50 % is caught", any("SAME time" in f for f in delay(500)))
    print(f"\n85 selftest: {'ALL PASS' if not fails else f'{len(fails)} FAILED'}")
    return 1 if fails else 0


# ------------------------------------------------------------------------------------------------ on the robot
def shm_value(name):
    """One of RTI's values from /dev/shm, read as a file (never a live segment); None when it is not there."""
    try:
        with open("/dev/shm/" + os.environ.get("RCB_SHM_PREFIX", "") + name, "rb") as fh:
            return struct.unpack("<d", fh.read(8))[0]
    except (OSError, struct.error):
        return None


def sample_loop(stop, out):
    """~100 Hz: (time, RTI's execution time of the tick, its overrun count)."""
    while not stop.is_set():
        out.append((time.monotonic(), shm_value("loop_execution_time"), shm_value("overrun_count")))
        time.sleep(0.01)


def loop_window(rows, t0, t1):
    part = [r for r in rows if t0 <= r[0] <= t1 and r[1] is not None and r[2] is not None]
    if len(part) < 20:
        return None
    work = [r[1] * 1000.0 for r in part]
    return {"n": len(part), "mean": sum(work) / len(work), "max": max(work), "overruns": part[-1][2] - part[0][2]}


def judge_timing(full, steady, pct):
    if full is None or steady is None:
        print("    RTI's tick time: not measured (its shared memory is not on this machine)")
        return
    print(f"    RTI's tick: {full['mean']:.3f} ms mean / {full['max']:.3f} max at 100 % ({full['n']} samples), "
          f"{steady['mean']:.3f} / {steady['max']:.3f} at {pct:g} % ({steady['n']}); overruns {full['overruns']:.0f} / "
          f"{steady['overruns']:.0f}")
    check(f"steady: a tick at a rate costs RTI at most 0.15 ms more than a plain one, mean "
          f"({steady['mean'] - full['mean']:+.3f} ms)", steady["mean"] - full["mean"] <= 0.15)


def wait_until(test, timeout):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if test():
            return True
        time.sleep(0.01)
    return False


def play(robot, cap, moves, during, idle_timeout):
    """Queue `moves` (callables), run during(mark) while they play, wait for the end. -> the telemetry arrays over it,
    the raw packets, the tick before it, the telemetry ticks marked, the robot's errors, the wall-clock window."""
    from _tracking_common import to_arrays
    tick0 = cap.last_tick()
    n0 = len(cap.packets)
    events = {}
    t0 = time.monotonic()
    for move in moves:
        move()
    during(lambda name: events.__setitem__(name, cap.last_tick()))
    robot.wait_idle(timeout=idle_timeout)
    t1 = time.monotonic()
    time.sleep(0.4)                                          # the measured arm settles on the target
    raw = cap.packets[n0:]
    d = to_arrays(raw)
    if tick0 is not None:
        keep = d["tick"] > tick0
        d = {k: v[keep] for k, v in d.items()}
    st = robot.status()
    errors = [str(e) for e in (st.get("errors") or [])] if st.get("err") else []
    lost = int(d["tick"][-1] - d["tick"][0] + 1 - len(d["tick"])) if len(d["tick"]) else 0
    print(f"    {len(d['tick'])} telemetry packets"
          + (f" ({lost} LOST: an acceleration or jerk read across the gap is too high)" if lost else "")
          + f"; robot errors: {errors}")
    return d, raw, tick0, events, errors, (t0, t1)


def save_raw(stamp, name, raw, tick0, events, extra=None):
    os.makedirs(RAW_DIR, exist_ok=True)
    stem = os.path.join(RAW_DIR, f"{stamp}_{name}")
    with open(stem + ".raw", "wb") as fh:
        fh.write(b"\n".join(raw))
    with open(stem + ".json", "w") as fh:
        json.dump({"tick0": tick0, "events": events, "extra": extra}, fh)
    return stem


def load_raw(stamp, name):
    """A saved case: its arrays and its marks, or (None, None, None) when it was not run."""
    from _tracking_common import read_packets, to_arrays
    stem = os.path.join(RAW_DIR, f"{stamp}_{name}")
    if not os.path.exists(stem + ".raw"):
        return None, None, None
    with open(stem + ".json") as fh:
        meta = json.load(fh)
    d = to_arrays(read_packets(stem + ".raw"))
    if meta["tick0"] is not None:
        keep = d["tick"] > meta["tick0"]
        d = {k: v[keep] for k, v in d.items()}
    return d, meta["events"], meta["extra"]


def judge_all(get, run, cases):
    """Every case judged from get(name) -> (arrays, marks, extra): on the robot right after it was recorded, or from a
    saved run. The reference comes first: the other cases are read against it."""
    target = np.asarray(run["target"], float)
    a_lim, j_lim = np.asarray(run["a_lim"], float), np.asarray(run["j_lim"], float)
    pct = run["percent"]
    d, _, _ = get("full")
    ref = judge_full(d, target) if d is not None else None
    if ref is None:
        check("the reference move at 100 % is there (every other case is read against it)", False)
        return
    for case in cases:
        d, events, extra = get(case) if case != "delay" else (None, None, None)
        if case == "steady" and d is not None:
            judge_steady(d, ref, target, pct, tuple(extra) if extra else None)
        elif case == "change" and d is not None:
            judge_change(d, ref, target, pct, events, a_lim, j_lim)
        elif case == "pause" and d is not None:
            judge_pause(d, ref, target, pct, events, run["hold"])
        elif case == "delay":
            d_full, d_slow = get("delay100")[0], get("delay50")[0]
            if d_full is not None and d_slow is not None:
                judge_delay(d_full, d_slow, 50.0, 1.0)


def reanalyse(path):
    """A saved run judged again (no robot)."""
    global MAIN, SECOND
    stamp = os.path.basename(path).split(".")[0][:15]
    with open(os.path.join(RAW_DIR, f"{stamp}.json")) as fh:
        run = json.load(fh)
    MAIN, SECOND = run["main"], run["second"]
    print(f"85 reanalyse {stamp}: J{MAIN + 1}" + (f" + J{SECOND + 1}" if SECOND is not None else "")
          + f", override {run['percent']:g} %")
    judge_all(lambda name: load_raw(stamp, name), run, run["cases"])
    print(f"\n85: {'ALL PASS' if not fails else f'{len(fails)} FAILED: ' + '; '.join(fails)}")
    return 1 if fails else 0


def main():
    global MAIN, SECOND
    ap = argparse.ArgumentParser(description="85: the runtime speed override on a real move")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=29000)
    ap.add_argument("--go", action="store_true", help="actually move the joints")
    ap.add_argument("--deg", type=float, default=50.0, help="the main joint's travel, + = towards its positive limit")
    ap.add_argument("--speed", type=float, default=60.0, help="the move's speed (percent)")
    ap.add_argument("--percent", type=float, default=20.0, help="the override the cases use (1-99)")
    ap.add_argument("--cases", default="full,steady,change,pause,delay")
    ap.add_argument("--at", type=float, default=0.2, help="change: lowered once the main joint is this far (0-1)")
    ap.add_argument("--dwell", type=float, default=0.4, help="change: seconds at the override before the raise")
    ap.add_argument("--hold", type=float, default=1.0, help="pause: seconds paused before the resume")
    ap.add_argument("--joint", type=int, default=1, help="the main joint (1-6)")
    ap.add_argument("--with-joint", type=int, default=5, help="the second joint, a fifth of the travel (0 = none)")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--reanalyse", metavar="RUN", help="judge a saved run again (temp_data/speed_override/<run>)")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if args.reanalyse:
        return reanalyse(args.reanalyse)
    cases = [c.strip() for c in args.cases.split(",") if c.strip()]
    known = ("full", "steady", "change", "pause", "delay")
    if (not 1.0 <= args.percent < 100.0 or not 1 <= args.joint <= 6 or not 0 <= args.with_joint <= 6
            or args.with_joint == args.joint or not 0.05 <= args.at <= 0.6 or any(c not in known for c in cases)):
        print("REFUSED: --percent 1-99, --joint 1-6, --with-joint 0-6 (another joint), --at 0.05-0.6, --cases from "
              + ",".join(known))
        return 2
    MAIN, SECOND = args.joint - 1, (args.with_joint - 1 if args.with_joint else None)
    if not args.go:
        print(f"Nothing moved: add --go (J{MAIN + 1} moves {args.deg:+g} deg"
              + (f", J{SECOND + 1} a fifth of that" if SECOND is not None else "")
              + "; check the sweep against the cell; someone at the E-stop).")
        return 2
    cases = ["full"] + [c for c in cases if c != "full"]     # the reference first: every other case is read against it
    from robotclient import RobotClient
    from _tracking_common import Capture
    import config.xml_parser as xp
    from project_paths import GRIPPERS_DIR, ROBOTS_DIR, SYSTEM_XML
    sysc = xp.load_system_config(str(SYSTEM_XML), str(ROBOTS_DIR))
    cfg = xp.load_full_robot_config(str(sysc["robot_xml_path"]), grippers_dir=GRIPPERS_DIR,
                                    active_gripper=sysc["active_gripper"])
    a_lim = np.asarray(cfg["exec_acceleration_limit"], float)
    j_lim = np.asarray(cfg["exec_jerk_limit"], float)
    lo = np.degrees(np.asarray(cfg["software_joint_limit_negative"], float))
    hi = np.degrees(np.asarray(cfg["software_joint_limit_positive"], float))
    robot = RobotClient(sync=False)
    robot.connect(args.host, args.port)
    st = robot.get_status()
    if st.get("state") != "ENABLED" or st.get("homed") is not True or st.get("err"):
        print(f"REFUSED: the arm must be ENABLED, homed and error-free (state={st.get('state')} homed={st.get('homed')} "
              f"err={st.get('err')})")
        robot.disconnect()
        return 2
    q0_deg = [float(x) for x in robot.get_joints()]
    target_deg = list(q0_deg)
    target_deg[MAIN] += args.deg
    if SECOND is not None:
        side = 1.0 if hi[SECOND] - q0_deg[SECOND] >= q0_deg[SECOND] - lo[SECOND] else -1.0
        target_deg[SECOND] += side * SECOND_RATIO * abs(args.deg)
    for j in joints():
        if not lo[j] + 5.0 <= target_deg[j] <= hi[j] - 5.0 or abs(target_deg[j] - q0_deg[j]) < 2.0:
            print(f"REFUSED: J{j + 1} would go {q0_deg[j]:.1f} -> {target_deg[j]:.1f} deg: at least 2 deg of travel, and "
                  f"5 deg clear of its soft limits ({lo[j]:.0f} / {hi[j]:.0f})")
            robot.disconnect()
            return 2
    target = np.radians(target_deg)
    sgn = 1.0 if args.deg >= 0 else -1.0
    pct = args.percent
    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    run = {"main": MAIN, "second": SECOND, "percent": pct, "hold": args.hold, "cases": cases,
           "q0": [float(x) for x in np.radians(q0_deg)], "target": [float(x) for x in target],
           "a_lim": [float(x) for x in a_lim], "j_lim": [float(x) for x in j_lim]}
    os.makedirs(RAW_DIR, exist_ok=True)
    with open(os.path.join(RAW_DIR, f"{stamp}.json"), "w") as fh:
        json.dump(run, fh)
    print(f"85: J{MAIN + 1} {q0_deg[MAIN]:.1f} -> {target_deg[MAIN]:.1f} deg"
          + (f", J{SECOND + 1} {q0_deg[SECOND]:.1f} -> {target_deg[SECOND]:.1f} deg" if SECOND is not None else "")
          + f" at speed {args.speed:g}; override {pct:g} %; cases {','.join(cases)}; run {stamp}")
    slow_wait = 60.0 + 30.0 * 100.0 / pct                    # a move at the override takes 100 / percent as long
    recorded, windows, loop_rows = {}, {}, []
    stop_sampling = threading.Event()
    sampler = threading.Thread(target=sample_loop, args=(stop_sampling, loop_rows), daemon=True)
    prev_recipe = robot.status().get("recipe") or "standard"
    cap = Capture()
    robot.set_recipe("tracking")
    sampler.start()

    def out():
        robot.move_joints(target_deg, speed=args.speed)

    def passed(frac):
        """True once the main joint is `frac` of the way (False: not within 60 s)."""
        mark_deg = q0_deg[MAIN] + frac * (target_deg[MAIN] - q0_deg[MAIN])
        return wait_until(lambda: sgn * (robot.get_joints()[MAIN] - mark_deg) >= 0.0, 60.0)

    def record(name, moves, during, extra=None, timeout=slow_wait):
        d, raw, tick0, events, errors, window = play(robot, cap, moves, during, timeout)
        stem = save_raw(stamp, name, raw, tick0, events, extra() if callable(extra) else extra)
        print(f"    saved: {os.path.relpath(stem, ROOT)}.raw (--reanalyse {stamp})")
        check(f"{name}: no error latched", not errors, errors)
        if errors:
            robot.clear_errors(wait=True)
            robot.enable(wait=True)
            robot.enter_exec_mode(wait=True)
        recorded[name], windows[name] = load_raw(stamp, name), window

    def back():
        robot.set_speed_override(100.0)
        robot.move_joints(q0_deg, speed=20)
        robot.wait_idle(timeout=90)

    try:
        if st.get("mode") != "EXEC":
            robot.enter_exec_mode(wait=True)
        for case in cases:
            print(f"\n--- {case}")
            robot.set_speed_override(100.0)                  # every case starts from 100 %, whatever ran before it
            if case == "full":
                record("full", [out], lambda mark: None)
            elif case == "steady":
                said = []

                def mid(mark):
                    if passed(0.5):
                        now = robot.get_status()
                        said[:] = [float(now.get("speed_override", -1.0)), float(now.get("exec_rate", -1.0))]
                robot.set_speed_override(pct)
                record("steady", [out], mid, extra=lambda: said or None)
            elif case == "change":
                def both(mark):
                    if not passed(args.at):
                        return
                    mark("low")
                    robot.set_speed_override(pct)
                    wait_until(lambda: abs(float(robot.get_status().get("exec_rate", 1.0)) - pct / 100.0) <= 0.005, 10.0)
                    time.sleep(args.dwell)
                    mark("high")
                    robot.set_speed_override(100.0)
                record("change", [out], both)
            elif case == "pause":
                def pause_resume(mark):
                    if not passed(0.4):
                        return
                    mark("pause")
                    robot.pause(wait=True)
                    time.sleep(args.hold)
                    robot.resume(wait=True)
                robot.set_speed_override(pct)
                record("pause", [out], pause_resume)
            else:
                for name, percent in (("delay100", 100.0), ("delay50", 50.0)):
                    robot.set_speed_override(percent)
                    record(name, [out, lambda: robot.delay(1.0), lambda: robot.move_joints(q0_deg, speed=args.speed)],
                           lambda mark: None, timeout=120.0)
            if case != "delay":
                back()
        judge_all(lambda name: recorded.get(name, (None, None, None)), run, cases)
        if "steady" in cases:
            judge_timing(loop_window(loop_rows, *windows["full"]), loop_window(loop_rows, *windows["steady"]), pct)
    finally:
        stop_sampling.set()
        try:
            robot.set_speed_override(100.0)
            print("the speed override is back at 100 %")
        except Exception as exc:                             # noqa: BLE001
            print(f"!!! could not put the speed override back to 100 % ({exc}) — set it on the dashboard's SPEED chip")
        try:
            robot.set_recipe(prev_recipe)
        except Exception:                                    # noqa: BLE001
            pass
        cap.stop()
        robot.disconnect()
    print(f"\n85: {'ALL PASS' if not fails else f'{len(fails)} FAILED: ' + '; '.join(fails)}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
