#!/usr/bin/env python3
"""83: one joint's CURRENT LOOP measured on the arm — a d-axis current step recorded inside the drive at 6250 Hz, at
several loop bandwidths (2026-11-30, TODO/gains_tuning_plan.md T2).

Why: the drives' current loops run at 71-76 Hz on this arm (the XML's KPIQ / KIIQ), where the drive's own default is
160 Hz and a faster loop ran smoother on the bench. The current loop is the innermost one: how fast and how well
damped it is bounds the speed loop, the stiffness and the torque's accuracy. This measures it instead of guessing.

How: the arm stays DISABLED the whole time (its joints hold at zero speed; a drive's own parameters are written only
then). For each entry of --bandwidths:
  1. "asfound" changes nothing: the d loop runs on the gains the DRIVE has saved (RTI sends only the q loop's at a
     start; the d loop's cannot be read back) — this is what the arm has been running with. "xml" puts the XML's
     KPIQ / KIIQ on both loops. A number of Hz: the gains for that bandwidth from the drive's stored R and L
     (utility/loop_analysis.current_pi_gains: the firmware's own formula). Gains are set with set_pid_gains: RTI sends
     CHANGED current gains to BOTH current loops (d and q), so the d-axis step measures the loop the torque current
     uses;
  2. the drive's capture is armed (start_drive_capture: the d current, the d voltage applied, the q current; every
     loop; trigger on the d current rising through half the step; 100 samples kept from before it);
  3. the drive's Id setpoint (its parameter 58) is stepped from 0 to --step-ma. A d-axis current makes NO torque: the
     joint does not move (a joint whose encoder offset is off may twitch by a fraction of a degree);
  4. the capture is read back (~4 s) and the Id setpoint goes back to 0;
  5. the numbers: rise time, overshoot, settling, whether it still rings; R and L as the drive really sees them and
     the loop's delay in samples (utility/loop_analysis.fit_rl); the current's noise before the step; the q current's
     disturbance.
At the end the gains go back to the XML's and the Id setpoint is checked to be 0 (also after Ctrl+C or an error).
After a run that changed gains, BOTH loops of that joint run the XML's gains; the d loop's own saved gains come back
when the drive is switched off and on (a run of "asfound" alone leaves everything as it was).

The bandwidths in Hz are tried in RISING order, and the first whose step overshoots more than STOP_OVERSHOOT_PCT, or
whose settled current ripples STOP_RIPPLE_FACTOR times as much as the run's first step, ends the run: nothing faster is
set on the drive. (The d current carries a small steady ripple at every gain — ~6 mA rms on J6 — which is why the
ripple is judged against the first step's, and the overshoot beyond it.) The step is ONE size for the whole run, made
small enough that the fastest gains' first voltage, (Kp + Ki) x step, stays under 80 % of the joint's voltage limit:
a step that hits the limit is slowed by it and says nothing about the loop.

THE HOLD IS WATCHED (2026-11-30, after J5 buzzed ~15 s on the arm): the joint holds at zero speed through its SPEED
loop, whose gains were tuned for the slow current loop. With J5's current loops at 350 Hz and faster that hold
oscillated (~270 Hz, the torque current swinging +-390 mA) while the d-current step itself looked perfect. So right
after new gains go in, and before any step, the joint's MOTOR CURRENT (shared memory, every tick) is watched for
HOLD_CHECK_S: its rms more than HOLD_FACTOR x the run's start AND HOLD_MARGIN_MA above it = the hold oscillates (J5's
and J1's were 220-330 mA rms; the step itself makes a loaded J2 / J3 work by ~10 mA rms, which is not one) — the
XML's gains go back AT ONCE and nothing faster is tried. The same watch runs all the while a capture is read back
(~4 s): J1's hold at 250 Hz passed the first check and its oscillation then grew. This needs the script to run ON the
robot.

Safety: dry run by default (the plan, nothing sent). Robot DISABLED, RTI running; the joint under test should be at
rest. The step is at most half the joint's current limit and at most 1000 mA; the Id setpoint is not limited by the
drive's current limit, which is why this script bounds it. Nothing is saved to a drive or to the XML.

    cd ~/Desktop/RCB-Runtime && .venv/bin/python api_tests/83_current_loop.py --selftest      # the analysis, offline
    .venv/bin/python api_tests/83_current_loop.py --joint 6                                    # dry run: the plan
    .venv/bin/python api_tests/83_current_loop.py --joint 6 --go                     # asfound, xml, 160, 250, 350 Hz
    .venv/bin/python api_tests/83_current_loop.py --joint 6 --go --bandwidths asfound          # changes nothing
    .venv/bin/python api_tests/83_current_loop.py --joint 6 --go --bandwidths xml,120,200      # other bandwidths

Results: temp_data/joint_tune/<UTC>_J<n>_current/ (run_<label>.npz per bandwidth + summary.json).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utility.loop_analysis import (LOOP_S, current_bandwidth, current_pi_gains, fit_rl, step_metrics,  # noqa: E402
                                   step_onset)

P_ID_SETPOINT, P_KPIQ, P_KIIQ, P_R, P_L, P_BANDWIDTH, P_KPV = 58, 11, 12, 76, 77, 49, 9
SIGNALS = ("id", "ud_applied", "iq")
PRETRIGGER = 100
MAX_STEP_MA = 1000
BW_MIN, BW_MAX = 20.0, 500.0           # the firmware takes 10 .. 625 Hz; this stays inside it
STOP_OVERSHOOT_PCT = 35.0              # a step that overshoots more, or rings: faster ones are not tried
STOP_RIPPLE_FACTOR, STOP_RIPPLE_MARGIN_MA = 3.0, 20.0   # "rings" = the settled current's ripple (half its peak-to-peak)
#                                        this many times the run's first one AND this much above it
VOLTAGE_SHARE = 0.8                    # the step's first voltage, (Kp + Ki) x step, stays under this share of the limit
HOLD_CHECK_S = 0.3                     # the joint's torque is watched this long after new gains, before any step
HOLD_GAIN_WAIT_S = 0.15                # ... starting this long after they were sent (both loops have them in ~0.05 s)
HOLD_FACTOR, HOLD_MARGIN_MA = 5.0, 40.0    # "the hold oscillates": the motor current's rms over 5 x the start's AND 40 mA above it
SETTLE_S = 0.4                         # after new gains / after the step is taken away


def simulate_step(r_ohm, l_h, kp, ki, step_ma=500.0, n=1024, pre=PRETRIGGER, noise_ma=1.0, delay=1, seed=0):
    """A drive's d-axis current loop on an R-L winding, AS THE CAPTURE RECORDS IT (the selftest's stand-in): the
    discrete PI of the firmware, the voltage acting `delay` loops later; time 0 is the TRIGGER — the sample where the
    current passes half the step, `pre` samples into the record — so the step itself lies before 0, as on the drive.
    -> (t s, id mA, ud mV)."""
    rng = np.random.default_rng(seed)
    lead = 400                                             # resting samples simulated before the step
    i_a, integ, u_hist, ids, uds = 0.0, 0.0, [0.0] * (delay + 2), [], []
    for k in range(lead + n):
        meas = i_a * 1000.0 + rng.normal(0.0, noise_ma)
        err = (step_ma if k >= lead else 0.0) - meas
        integ += err * ki
        u = kp * err + integ
        u_hist.append(u)
        i_a += LOOP_S / l_h * (u_hist[-1 - delay] / 1000.0 - r_ohm * i_a)
        ids.append(meas)
        uds.append(u)
    ids, uds = np.array(ids), np.array(uds)
    if step_ma:
        hit = np.nonzero(ids[lead:] >= 0.5 * step_ma)[0]
        k_trig = lead + (int(hit[0]) if hit.size else 0)
    else:
        k_trig = lead
    a = k_trig - pre
    return (np.arange(n) - pre) * LOOP_S, ids[a:a + n], uds[a:a + n]


def analyse(t, id_ma, ud_mv, iq_ma):
    """One run's numbers: the d current's step, the fit of R / L / delay, the q current's disturbance, the gain the
    d loop showed. The record's time 0 is the TRIGGER (the current at half the step): the step's real start is found
    first (the voltage's jump, else the current leaving its rest) and every number is taken from there."""
    t, id_ma, ud_mv, iq_ma = (np.asarray(x, dtype=np.float64) for x in (t, id_ma, ud_mv, iq_ma))
    t_on = step_onset(t, ud_mv)
    if t_on is None:
        t_on = step_onset(t, id_ma)
    if t_on is None:
        return {"step": {"error": "no step found in the record"}, "fit": {"error": "no step found in the record"},
                "iq_peak_dev_ma": float("nan"), "ud_peak_mv": float("nan"), "onset_ms": float("nan"),
                "gain_seen_ohm": float("nan")}
    ts = t - t_on
    m = step_metrics(ts, id_ma)
    f = fit_rl(ts, id_ma, ud_mv)
    pre, post = ts <= 0, ts > 0
    iq_dev = float(np.max(np.abs(iq_ma[post] - np.mean(iq_ma[pre])))) if pre.any() and post.any() else float("nan")
    # the voltage's jump in the first loop after the step / the current error then = Kp + Ki of the d loop as it runs
    k1 = int(np.nonzero(post)[0][0])
    d_i = ("error" not in m) and m["delta"] or float("nan")
    gain = (float(ud_mv[k1] - np.mean(ud_mv[pre])) / d_i) if d_i == d_i and abs(d_i) > 1e-9 else float("nan")
    rest = ts < -4 * LOOP_S                                    # before the step: how quiet the torque current holds
    return {"step": m, "fit": f, "iq_peak_dev_ma": iq_dev, "onset_ms": float(t_on * 1e3), "gain_seen_ohm": gain,
            "iq_rest_rms_ma": float(np.std(iq_ma[rest])) if int(rest.sum()) > 10 else float("nan"),
            "ud_peak_mv": float(np.max(np.abs(ud_mv))) if ud_mv.size else float("nan")}


def row(label, kp, ki, a):
    m, f = a["step"], a["fit"]
    gains = f"Kp {kp:6.3f} Ki {ki:6.4f}" if kp == kp else "the drive's own gains"
    if "error" in m:
        return f"  {label:>8s}  {gains}  — {m['error']}"
    fit = (f"R {f['r_ohm']:.2f} ohm, L {f['l_h'] * 1e3:.2f} mH, delay {f['delay_samples']}" if "error" not in f
           else f"fit: {f['error']}")
    return (f"  {label:>8s}  {gains}  rise {m['rise_ms']:5.2f} ms  overshoot {m['overshoot_pct']:4.1f} %  "
            f"settle {m['settle_ms']:5.1f} ms  ripple {m['ripple_rms']:4.1f} mA rms  rest noise {m['noise_rms']:3.1f} mA  "
            f"Iq at rest +-{a.get('iq_rest_rms_ma', float('nan')):5.1f} mA, moved {a['iq_peak_dev_ma']:3.0f}  "
            f"Ud peak {a['ud_peak_mv']:5.0f} mV  Kp+Ki seen {a['gain_seen_ohm']:5.2f}  | {fit}")


def selftest():
    fails = []

    def check(name, cond, detail=""):
        print(("  PASS  " if cond else "  FAIL  ") + name + (f"   [{detail}]" if detail and not cond else ""))
        if not cond:
            fails.append(name)

    kp, ki = current_pi_gains(1.6, 0.003, 160.0)
    check("the gains for 160 Hz on 1.6 ohm / 3.0 mH are the drive's own (3.146, 0.2574)",
          abs(kp - 3.1464) < 1e-3 and abs(ki - 0.25736) < 1e-4, (kp, ki))
    check("... and back: Kp 1.5 on that motor is 76 Hz, as the drive reports",
          abs(current_bandwidth(1.5, 1.6, 0.003) - 76.3) < 0.2)
    t, i, u = simulate_step(2.2, 0.0043, kp, ki)
    a = analyse(t, i, u, np.zeros_like(i))
    check("a simulated step: a rise, a small overshoot, no ringing", "error" not in a["step"]
          and 0.5 < a["step"]["rise_ms"] < 5.0 and a["step"]["overshoot_pct"] < 10.0 and not a["step"]["oscillating"],
          a["step"])
    f = a["fit"]
    check("... R, L and the delay found (2.2 ohm, 4.3 mH, 1 sample)", "error" not in f and abs(f["r_ohm"] - 2.2) < 0.1
          and abs(f["l_h"] - 0.0043) < 0.0004 and f["delay_samples"] == 1, f)
    check("... the step's real start is found before the trigger (the record's time 0 is the current at HALF the step), "
          "and the d loop's Kp + Ki is read from the voltage's jump", a["onset_ms"] < -0.3
          and abs(a["gain_seen_ohm"] - (kp + ki)) < 0.05 * (kp + ki) and a["step"]["noise_rms"] < 3.0
          and abs(a["step"]["baseline"]) < 2.0, (a["onset_ms"], a["gain_seen_ohm"], kp + ki, a["step"]))
    kp2, ki2 = current_pi_gains(1.6, 0.003, 350.0)
    t, i, u = simulate_step(1.6, 0.003, kp2, ki2, delay=2)
    a2 = analyse(t, i, u, np.zeros_like(i))
    check("too fast for its delay: a large overshoot shows", a2["step"].get("overshoot_pct", 0) > 30.0, a2["step"])
    t, i, u = simulate_step(1.6, 0.003, kp, ki, step_ma=0.0)
    check("no step: said so, no numbers invented", "error" in analyse(t, i, u, np.zeros_like(i))["step"])
    check("a bandwidth list is parsed: 'asfound' and 'xml' first, the Hz in rising order; out-of-range refused",
          parse_bandwidths("350,asfound,160,xml,250.5") == ["asfound", "xml", 160.0, 250.5, 350.0]
          and _raises(parse_bandwidths, "xml,5")
          and _raises(parse_bandwidths, "abc") and _raises(parse_bandwidths, ""))
    check("the stop rule: more than 35 % overshoot, or a settled ripple over 3 x the first step's, is too fast; a clean "
          "step, the same ripple at every gain and an error are not",
          too_fast(a2["step"]) and not too_fast(a["step"]) and too_fast({"ripple": 40.0, "overshoot_pct": 0.0}, 6.0)
          and not too_fast({"ripple": 13.0, "overshoot_pct": 0.0}, 4.0)
          and not too_fast({"ripple": 7.0, "overshoot_pct": 0.0, "oscillating": True}, 6.0)
          and too_fast({"oscillating": True, "overshoot_pct": 0.0}) and not too_fast({"error": "x"}, 6.0))
    quiet = [-341.0 + 1.7 * np.sin(i) for i in range(200)]
    buzz = [-341.0 + 390.0 * np.sin(1.3 * i) for i in range(200)]
    tick = [0.0]

    def fake_clock():
        tick[0] += 0.004
        return tick[0]

    class Arr(list):
        def __getitem__(self, k):
            return list.__getitem__(self, int(tick[0] / 0.004) % len(self))

    q_rms = hold_current_rms(5, 0.3, current=Arr(quiet), sleep=lambda s: None, clock=fake_clock)
    b_rms = hold_current_rms(5, 0.3, current=Arr(buzz), sleep=lambda s: None, clock=fake_clock)
    check("the hold is watched in MOTOR CURRENT: a quiet hold (1 mA rms) is not an oscillation, J5's of 2026-11-30 "
          "(+-390 mA) is; the ~10 mA a loaded J2 / J3 shows during the step, and 5 x of almost nothing, are not",
          q_rms < 2.0 and b_rms > 200.0 and hold_oscillates(b_rms, q_rms) and not hold_oscillates(q_rms, q_rms)
          and not hold_oscillates(11.5, 1.4) and not hold_oscillates(30.0, 1.2) and hold_oscillates(220.0, 0.5)
          and not hold_oscillates(float("nan"), 1.0), (q_rms, b_rms))
    check("one step for the run, small enough that the fastest gains' first voltage stays under 80 % of the limit",
          unclipped_step(500, [(2.2, 0.3), (15.09, 1.86)], 6000) == 283 and unclipped_step(500, [(2.2, 0.3)], 6000) == 500
          and unclipped_step(500, [], 6000) == 500 and unclipped_step(500, [(15.09, 1.86)], 0) == 500
          and _raises(unclipped_step, 500, [(60.0, 5.0)], 6000))
    check("the step is bounded: half the current limit, at most 1000 mA",
          bounded_step(800, 1200) == 600 and bounded_step(800, 2800) == 800 and bounded_step(5000, 2800) == 1000
          and _raises(bounded_step, 20, 2800))
    print(f"\n{len(fails)} failed" + (f": {fails}" if fails else " - all passed"))
    return 1 if fails else 0


def reanalyse(folder):
    """The saved recordings of one run, analysed again with today's analysis (offline)."""
    import glob
    files = sorted(glob.glob(os.path.join(folder, "run_*.npz")), key=os.path.getmtime)
    if not files:
        print(f"no run_*.npz in {folder}")
        return 2
    summary = {}
    try:
        with open(os.path.join(folder, "summary.json")) as fh:
            summary = {r.get("label", "").replace(" ", ""): r for r in json.load(fh).get("runs", [])}
    except (OSError, ValueError):
        pass
    for path in files:
        z = np.load(path)
        tag = os.path.basename(path)[4:-4]
        r = summary.get(tag.split("_")[0], {})
        kp = r.get("kp")
        ki = r.get("ki")
        a = analyse(z["t"], z["id_ma"], z["ud_mv"], z["iq_ma"])
        print(row(tag, float("nan") if kp is None else float(kp), float("nan") if ki is None else float(ki), a))
    return 0


def _raises(fn, *a):
    try:
        fn(*a)
    except ValueError:
        return True
    return False


def parse_bandwidths(text):
    out = []
    for part in str(text).split(","):
        part = part.strip()
        if part in ("asfound", "xml"):
            out.append(part)
            continue
        try:
            v = float(part)
        except ValueError:
            raise ValueError(f"bandwidth {part!r}: a number of Hz, 'asfound' or 'xml'") from None
        if not BW_MIN <= v <= BW_MAX:
            raise ValueError(f"bandwidth {v:g} Hz: {BW_MIN:g} to {BW_MAX:g} Hz")
        out.append(v)
    if not out:
        raise ValueError("no bandwidth given")
    # "asfound" / "xml" first, as given; then the bandwidths in rising order (the run stops at the first that is too fast)
    return [x for x in out if isinstance(x, str)] + sorted(x for x in out if not isinstance(x, str))


def too_fast(step: dict, first_ripple: float | None = None) -> bool:
    """A step response that says: do not go faster — it overshoots more than STOP_OVERSHOOT_PCT (beyond its settled
    ripple), or its settled ripple is STOP_RIPPLE_FACTOR times the run's first step's AND STOP_RIPPLE_MARGIN_MA above it
    (`first_ripple`, in mA: both, or 13 mA after 4 would stop a run — J1, 2026-11-30; without one, the response's own
    'oscillating': ripple above 10 % of the step)."""
    if "error" in step:
        return False
    if step.get("overshoot_pct", 0.0) > STOP_OVERSHOOT_PCT:
        return True
    if first_ripple is not None and first_ripple > 0.0:
        ripple = step.get("ripple", 0.0)
        return bool(ripple > STOP_RIPPLE_FACTOR * first_ripple and ripple > first_ripple + STOP_RIPPLE_MARGIN_MA)
    return bool(step.get("oscillating"))


def hold_current_rms(joint, seconds=HOLD_CHECK_S, current=None, sleep=time.sleep, clock=time.monotonic):
    """The rms of one joint's motor current about its mean over `seconds`, mA: RTI's shared memory (the drive's own
    reading in every reply), a reading every tick (4 ms). A hold that oscillates at a few hundred Hz shows here at once
    (sampled at 250 Hz it folds down, its size stays). `current`: the shared array (the live one when None)."""
    if current is None:
        from data import shared_data
        shared_data.setup()
        current = shared_data.motor["motor_current"]
    vals = []
    t_end = clock() + seconds
    while clock() < t_end:
        vals.append(float(current[joint - 1]))
        sleep(0.004)
    return float(np.std(vals)) if len(vals) > 5 else float("nan")


def hold_oscillates(rms_now, rms_start) -> bool:
    """The joint's hold oscillates with the gains just set: its motor current's rms is over HOLD_FACTOR x the run's
    start and HOLD_MARGIN_MA above it (both: a quiet joint's rms is 1-10 mA, where a factor alone means nothing; in
    motor current, not joint torque — through J2's 25:1 a torque margin would be a tenth of the current one)."""
    return bool(rms_now == rms_now and rms_start == rms_start
                and rms_now > HOLD_FACTOR * rms_start and rms_now > rms_start + HOLD_MARGIN_MA)


def unclipped_step(step_ma, gains, vlim_mv):
    """The step in mA for the whole run: `step_ma`, made smaller until the largest (Kp + Ki) of `gains` x the step is
    at most VOLTAGE_SHARE of the voltage limit (mV; 0 = the supply, taken as 24 V). ValueError under 100 mA."""
    limit = float(vlim_mv) if vlim_mv else 24000.0
    top = max([kp + ki for kp, ki in gains] or [0.0])
    out = int(min(float(step_ma), VOLTAGE_SHARE * limit / top)) if top > 0.0 else int(step_ma)
    if out < 100:
        raise ValueError(f"the fastest gains would need a step under 100 mA to stay below the voltage limit "
                         f"({limit:.0f} mV): leave the fastest bandwidth out")
    return out


def bounded_step(step_ma, ilim_ma):
    """The Id step in mA: what was asked, at most half the joint's current limit and MAX_STEP_MA; at least 50."""
    step = int(min(float(step_ma), 0.5 * float(ilim_ma), MAX_STEP_MA))
    if step < 50:
        raise ValueError("the step must be at least 50 mA")
    return step


def drive_value(robot, joint, number):
    """One parameter of the joint's drive, read now (None when it did not answer)."""
    robot.read_drive_parameters(joint, wait=True)
    for p in robot.get_drive_parameters(joint)["drives"][f"J{joint}"]["parameters"]:
        if p["number"] == number:
            return p["value"]
    return None


def main():
    ap = argparse.ArgumentParser(description="83: one joint's current loop, a d-axis step inside the drive")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=29000)
    ap.add_argument("--joint", type=int, default=None, help="the joint, 1..6")
    ap.add_argument("--bandwidths", default="asfound,xml,160,250,350",
                    help="comma list: 'asfound' (nothing changed: the d loop on the drive's own saved gains), 'xml' "
                         "(the XML's gains on both loops), or a current-loop bandwidth in Hz")
    ap.add_argument("--step-ma", type=float, default=500.0, help="the d-axis current step, mA")
    ap.add_argument("--repeats", type=int, default=1, help="steps per bandwidth")
    ap.add_argument("--kpv", type=float, default=None,
                    help="also set the SPEED loop's KPV to this with every 'xml' / Hz entry (at most the value in force: "
                         "a joint whose hold oscillates with a fast current loop may hold quietly with a lower speed "
                         "gain); put back at the end")
    ap.add_argument("--go", action="store_true", help="really send (default: the plan only)")
    ap.add_argument("--selftest", action="store_true", help="the analysis on a simulated loop, offline")
    ap.add_argument("--reanalyse", metavar="RUN", default=None,
                    help="analyse a saved run again (a temp_data/joint_tune/..._current folder); nothing is sent")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if args.reanalyse:
        return reanalyse(args.reanalyse)
    if args.joint is None:
        ap.error("--joint is needed")
    try:
        bandwidths = parse_bandwidths(args.bandwidths)
    except ValueError as e:
        ap.error(str(e))

    from robotclient.client import RobotClient
    robot = RobotClient(sync=True)
    robot.connect(args.host, args.port)
    joint = int(args.joint)
    st = robot.get_status()
    n_joints = len(st.get("joints") or [])
    if not 1 <= joint <= n_joints:
        print(f"--joint {joint}: this robot has joints 1..{n_joints}")
        return 2
    robot.read_drive_parameters(joint, wait=True)
    params = {p["number"]: p["value"] for p in robot.get_drive_parameters(joint)["drives"][f"J{joint}"]["parameters"]}
    need = {P_R: "R", P_L: "L", P_KPIQ: "KPIQ", P_KIIQ: "KIIQ", 16: "the current limit", 17: "the voltage limit",
            P_ID_SETPOINT: "the Id setpoint"}
    missing = [name for num, name in need.items() if params.get(num) is None]
    if missing:
        print(f"J{joint}'s drive did not report {', '.join(missing)} — is it firmware 110 and answering? Nothing sent.")
        return 2
    r_ohm, l_h = params[P_R] / 1000.0, params[P_L] / 1e6
    kp0, ki0, ilim = float(params[P_KPIQ]), float(params[P_KIIQ]), float(params[16])
    kpv0 = params.get(P_KPV)
    if args.kpv is not None:
        if kpv0 is None or not 0.0 < args.kpv <= float(kpv0) * (1.0 + 1e-9):
            print(f"--kpv {args.kpv:g}: above 0 and at most the KPV in force ({kpv0}); this option only lowers it. "
                  "Nothing sent.")
            return 2
    try:
        step = bounded_step(args.step_ma, ilim)
    except ValueError as e:
        print(f"--step-ma: {e}")
        return 2
    plan = []
    for bw in bandwidths:
        if bw == "asfound":
            plan.append(("asfound", None, None, None))
        elif bw == "xml":
            plan.append(("xml", kp0, ki0, current_bandwidth(kp0, r_ohm, l_h)))
        else:
            kp, ki = current_pi_gains(r_ohm, l_h, bw)
            plan.append((f"{bw:g} Hz", kp, ki, bw))
    try:
        asked = step
        step = unclipped_step(step, [(kp, ki) for _l, kp, ki, _b in plan if kp is not None], params[17])
    except ValueError as e:
        print(f"J{joint}: {e}")
        return 2
    print(f"J{joint}: the drive stores R {r_ohm:.2f} ohm, L {l_h * 1e3:.2f} mH; gains in force KPIQ {kp0:g}, KIIQ {ki0:g} "
          f"(= {current_bandwidth(kp0, r_ohm, l_h):.0f} Hz); current limit {ilim:.0f} mA, voltage limit "
          f"{params[17]:.0f} mV; Id setpoint now {params[P_ID_SETPOINT]:.0f} mA."
          + (f"\nThe step is {step} mA, not {asked}: the fastest gains' first voltage must stay under "
             f"{VOLTAGE_SHARE * 100:.0f} % of the voltage limit." if step != asked else ""))
    print(f"Plan: a d-axis step of {step} mA (no torque), {args.repeats} per bandwidth, recorded at 6250 Hz:")
    for label, kp, ki, bw in plan:
        print(f"    {label:>8s}: " + ("nothing changed — the d loop on the gains the drive has saved" if kp is None
                                      else f"KPIQ {kp:.4f}, KIIQ {ki:.5f} on both loops"
                                      + (f", KPV {args.kpv:g} (in force {float(kpv0):g})" if args.kpv is not None else "")))
    print("The arm stays DISABLED; the gains go back to the XML's and Id to 0 at the end.")
    if not args.go:
        print("DRY RUN: nothing was sent. Add --go.")
        return 0
    if st.get("state") != "DISABLED":
        print(f"The robot is {st.get('state')}: disable it first (a drive's parameters are written only while the arm "
              "is disabled; its joints hold meanwhile). Nothing sent.")
        return 2
    if params[P_ID_SETPOINT] != 0:
        print(f"J{joint}'s Id setpoint is {params[P_ID_SETPOINT]:.0f} mA, not 0 — set it to 0 first (the dashboard's "
              "Drive parameters tab, parameter 58). Nothing sent.")
        return 2

    out_dir = os.path.join(_ROOT, "temp_data", "joint_tune", time.strftime("%Y%m%d_%H%M%S", time.gmtime())
                           + f"_J{joint}_current")
    os.makedirs(out_dir, exist_ok=True)
    results = []
    in_force = [kp0, ki0]                # what RTI holds for this joint: it sends both loops only what CHANGES
    changed = [False]

    def set_both(kp, ki, settle=SETTLE_S, kpv=None):
        """These gains on BOTH current loops (and `kpv` on the speed loop, in the same message). RTI writes the d loop
        only when the values change, so the same pair again is first nudged by a millionth (the XML's own pair, right
        after "asfound")."""
        more = {} if kpv is None else {"KPV": float(kpv)}
        if [kp, ki] == in_force:
            robot.set_pid_gains(joint, KPIQ=float(kp) * (1.0 + 1e-6), KIIQ=float(ki), **more)
            time.sleep(0.1)
        robot.set_pid_gains(joint, KPIQ=float(kp), KIIQ=float(ki), **more)
        in_force[0], in_force[1] = kp, ki
        changed[0] = True
        time.sleep(settle)                           # the q loop at once, the d loop paced a few ticks later

    back_kpv = float(kpv0) if args.kpv is not None else None     # the speed gain to put back (only when it was changed)
    hold_start = hold_current_rms(joint)             # the motor current's noise as the joint holds now: the reference
    print(f"J{joint} holds with a motor current noise of {hold_start:.1f} mA rms.")

    print()
    stop = [False]
    first_ripple = [None]                # the settled ripple (mA) of the run's first good step: the others' reference
    try:
        for label, kp, ki, bw in plan:
            if stop[0]:
                print(f"  {label:>8s}  not tried")
                continue
            if kp is not None:
                set_both(kp, ki, settle=HOLD_GAIN_WAIT_S, kpv=args.kpv)
                hold_now = hold_current_rms(joint)
                if hold_oscillates(hold_now, hold_start):
                    set_both(kp0, ki0, kpv=back_kpv)     # back AT ONCE: no step with a hold that oscillates
                    print(f"  {label:>8s}  Kp {kp:6.3f} Ki {ki:6.4f}  THE HOLD OSCILLATES: motor current {hold_now:.0f} mA "
                          f"rms (it was {hold_start:.1f}) — the XML's gains are back; nothing faster is tried. The "
                          "speed loop's gains do not suit a current loop this fast.")
                    results.append({"label": label, "kp": kp, "ki": ki, "bandwidth_hz": bw, "state": "hold oscillates",
                                    "hold_current_rms_ma": hold_now, "hold_start_rms_ma": hold_start})
                    stop[0] = True
                    continue
                time.sleep(max(0.0, SETTLE_S - HOLD_GAIN_WAIT_S - HOLD_CHECK_S))
            else:
                kp = ki = float("nan")
                hold_now = hold_start
            for rep in range(max(1, int(args.repeats))):
                robot.start_drive_capture(joint, SIGNALS, divider=1, trigger="rising", level=step // 2,
                                          pretrigger=PRETRIGGER, timeout=5.0)
                robot.write_drive_parameter(joint, P_ID_SETPOINT, step)
                # The capture is read back for ~4 s: the hold is watched all that time (J1 at 250 Hz, 2026-11-30: its
                # oscillation GREW during the read-out, after the first check had passed). Oscillating = the step is
                # taken away and the XML's gains go back at once; the capture is left to end by itself.
                t_wait = time.monotonic() + 30.0
                grew = None
                while True:
                    cap = robot.get_drive_capture()
                    if cap.get("state") in ("idle", "done", "timeout", "failed") or time.monotonic() > t_wait:
                        break
                    h = hold_current_rms(joint, 0.15)
                    if kp == kp and hold_oscillates(h, hold_start):
                        grew = h
                        break
                robot.write_drive_parameter(joint, P_ID_SETPOINT, 0)
                if grew is not None:
                    set_both(kp0, ki0, kpv=back_kpv)
                    print(f"  {label:>8s}  Kp {kp:6.3f} Ki {ki:6.4f}  THE HOLD OSCILLATES while the step is on: motor "
                          f"current {grew:.0f} mA rms (it was {hold_start:.1f}) — the XML's gains are back; nothing "
                          "faster is tried.")
                    results.append({"label": label, "kp": kp, "ki": ki, "bandwidth_hz": bw, "state": "hold oscillates",
                                    "hold_current_rms_ma": grew, "hold_start_rms_ma": hold_start, "during": "the step"})
                    robot.get_drive_capture(wait=True, timeout=30.0)      # let the capture end before the next one
                    stop[0] = True
                    break
                time.sleep(SETTLE_S)
                if cap.get("state") != "done":
                    print(f"  {label:>8s}  the capture ended as {cap.get('state')!r} — no data (did the d current "
                          f"reach {step // 2} mA?)")
                    results.append({"label": label, "kp": kp, "ki": ki, "bandwidth_hz": bw, "state": cap.get("state")})
                    continue
                t = np.asarray(cap["time_s"])
                idc, udc, iqc = (np.asarray(c) for c in cap["channels"])
                a = analyse(t, idc, udc, iqc)
                print(row(label, kp, ki, a) + f"  hold {hold_now:.1f} mA"
                      + (f"  ({cap['lost']} samples lost)" if cap.get("lost") else ""))
                tag = label.replace(" ", "") + (f"_{rep + 1}" if args.repeats > 1 else "")
                np.savez_compressed(os.path.join(out_dir, f"run_{tag}.npz"), t=t, id_ma=idc, ud_mv=udc, iq_ma=iqc)
                results.append({"label": label, "kp": kp, "ki": ki, "bandwidth_hz": bw, "state": "done", "repeat": rep + 1,
                                "lost": cap.get("lost", 0), "hold_current_rms_ma": hold_now, **a})
                if "error" not in a["step"] and first_ripple[0] is None:
                    first_ripple[0] = max(float(a["step"]["ripple"]), 1.0)
                if bw is not None and too_fast(a["step"], first_ripple[0]):
                    why = (f"overshoot above {STOP_OVERSHOOT_PCT:g} %" if a["step"]["overshoot_pct"] > STOP_OVERSHOOT_PCT
                           else f"its ripple is over {STOP_RIPPLE_FACTOR:g} x the first step's")
                    print(f"            ^ too fast for this drive ({why}): nothing faster is tried")
                    stop[0] = True
                    break
    finally:
        # back to where it started, whatever happened: Id 0, the first gains on both loops
        try:
            robot.write_drive_parameter(joint, P_ID_SETPOINT, 0)
        except Exception as e:                                          # noqa: BLE001
            print(f"!! the Id setpoint could not be set back to 0 ({e}) — set J{joint}'s parameter 58 to 0 by hand")
        try:
            if changed[0]:
                set_both(kp0, ki0, kpv=back_kpv)
        except Exception as e:                                          # noqa: BLE001
            print(f"!! the gains could not be put back ({e}) — set KPIQ {kp0:g}, KIIQ {ki0:g} on J{joint}")
        time.sleep(SETTLE_S)
        try:
            left = drive_value(robot, joint, P_ID_SETPOINT)
            note = (f"both current loops at the XML's KPIQ {kp0:g}, KIIQ {ki0:g} (the d loop's own saved gains come "
                    "back when the drive is switched off and on)"
                    + (f", KPV back at {back_kpv:g}" if back_kpv is not None else "") if changed[0]
                    else "no gain was changed")
            print(f"\nJ{joint}: Id setpoint back at {left:.0f} mA; {note}."
                  if left == 0 else f"\n!! J{joint}'s Id setpoint reads {left} — it must be 0")
        except Exception as e:                                          # noqa: BLE001
            print(f"!! could not read the Id setpoint back ({e})")
        try:
            robot.release_control()
        except Exception:                                               # noqa: BLE001
            pass
    with open(os.path.join(out_dir, "summary.json"), "w") as fh:
        json.dump({"joint": joint, "step_ma": step, "r_ohm_stored": r_ohm, "l_h_stored": l_h, "kp_start": kp0,
                   "ki_start": ki0, "kpv_start": kpv0, "kpv_test": args.kpv, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   "runs": json.loads(json.dumps(results, default=lambda o: None if isinstance(o, float)
                                                 and not math.isfinite(o) else float(o)))}, fh, indent=1)
    print(f"Saved: {os.path.relpath(out_dir, _ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
