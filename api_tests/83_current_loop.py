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

The procedure itself (what is sent, the hold watch, the stop rules, the putting back) is
utility/loop_tuning.py, shared with the loop tuner's page (tools/loop_tuner.py): this file is its command line.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utility.loop_analysis import current_bandwidth, current_pi_gains  # noqa: E402
from utility.loop_tuning import (BW_MAX, BW_MIN, HOLD_CHECK_S, HOLD_FACTOR, HOLD_GAIN_WAIT_S,  # noqa: E402, F401
                                 HOLD_MARGIN_MA, MAX_STEP_MA, P_ID_SETPOINT, P_VLIM, PRETRIGGER, SIGNALS,
                                 STOP_OVERSHOOT_PCT, STOP_RIPPLE_FACTOR, STOP_RIPPLE_MARGIN_MA, VOLTAGE_SHARE,
                                 CurrentLoopSession, analyse_current_step, bounded_step, format_row,
                                 hold_current_rms, hold_oscillates, joint_facts, load_results, parse_bandwidths,
                                 plan_entries, read_joint, run_sweep, save_results, simulate_step, too_fast,
                                 unclipped_step)

analyse = analyse_current_step          # this script's older name for it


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
    rows = load_results(folder)
    if not rows:
        print(f"no run_*.npz in {folder}")
        return 2
    for r in rows:
        print(format_row(r))
    return 0


def _raises(fn, *a):
    try:
        fn(*a)
    except ValueError:
        return True
    return False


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
    params = read_joint(robot, joint)
    try:
        facts = joint_facts(params)
    except ValueError as e:
        print(f"J{joint}: {e} — is it firmware 110 and answering? Nothing sent.")
        return 2
    kpv0 = facts["kpv"]
    if args.kpv is not None and not 0.0 < args.kpv <= kpv0 * (1.0 + 1e-9):
        print(f"--kpv {args.kpv:g}: above 0 and at most the KPV in force ({kpv0:g}); this option only lowers it. "
              "Nothing sent.")
        return 2
    try:
        asked = bounded_step(args.step_ma, facts["ilim_ma"])
    except ValueError as e:
        print(f"--step-ma: {e}")
        return 2
    plan = plan_entries(bandwidths, facts, kpv=args.kpv)
    try:
        step = unclipped_step(asked, [(e["kp"], e["ki"]) for e in plan if e["kp"] is not None], params[P_VLIM])
    except ValueError as e:
        print(f"J{joint}: {e}")
        return 2
    print(f"J{joint}: the drive stores R {facts['r_ohm']:.2f} ohm, L {facts['l_h'] * 1e3:.2f} mH; gains in force KPIQ "
          f"{facts['kpiq']:g}, KIIQ {facts['kiiq']:g} (= {facts['bandwidth_hz']:.0f} Hz); current limit "
          f"{facts['ilim_ma']:.0f} mA, voltage limit {facts['vlim_mv']:.0f} mV; Id setpoint now "
          f"{facts['id_setpoint_ma']:.0f} mA."
          + (f"\nThe step is {step} mA, not {asked}: the fastest gains' first voltage must stay under "
             f"{VOLTAGE_SHARE * 100:.0f} % of the voltage limit." if step != asked else ""))
    print(f"Plan: a d-axis step of {step} mA (no torque), {args.repeats} per bandwidth, recorded at 6250 Hz:")
    for e in plan:
        print(f"    {e['label']:>8s}: " + ("nothing changed — the d loop on the gains the drive has saved"
                                           if e["kp"] is None else f"KPIQ {e['kp']:.4f}, KIIQ {e['ki']:.5f} on both loops"
                                           + (f", KPV {args.kpv:g} (in force {kpv0:g})" if args.kpv is not None else "")))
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

    session = CurrentLoopSession(robot, joint, params=params)
    results: list = []
    print(f"J{joint} holds with a motor current noise of {session.begin():.1f} mA rms.\n")
    try:
        results = run_sweep(session, plan, step, repeats=args.repeats, on_result=lambda r: print(format_row(r)))
    finally:
        # back to where it started, whatever happened: Id 0 (read back), the first gains on both loops
        end = session.close()
        for problem in end["problems"]:
            print(f"!! {problem}")
        if end["id_setpoint"] == 0:
            note = (f"both current loops at the XML's KPIQ {session.kp0:g}, KIIQ {session.ki0:g} (the d loop's own saved "
                    "gains come back when the drive is switched off and on)"
                    + (f", KPV back at {session.kpv0:g}" if session.kpv_changed else "") if end["gains_back"]
                    else "no gain was changed")
            print(f"\nJ{joint}: Id setpoint back at 0 mA; {note}.")
    out_dir = save_results(os.path.join(_ROOT, "temp_data", "joint_tune"), joint, facts, results)
    print(f"Saved: {os.path.relpath(out_dir, _ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
