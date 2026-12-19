#!/usr/bin/env python3
"""The loop tuner's STEP TESTS from the command line (2026-12-02): one control loop at a time, by true steps in RTI
mode with the rate limiter off — the speed loop alone (velocity commands: no position setpoint), or the position loop
alone (position commands with no speed feedforward). The tests themselves are gui_loop_tuner.TunerModel.step_test;
what they do and what protects the arm: docs/loop_tuner.md "Step tests".

    cd ~/Desktop/RCB-Runtime && .venv/bin/python tools/loop_steps.py speed 4 --level 25 --plan    # the plan, nothing moves
    .venv/bin/python tools/loop_steps.py speed 4 --level 25                           # at the gains in force
    .venv/bin/python tools/loop_steps.py speed 4 --level 5 --sweep KPV=0.04:0.12:1.15  # KPV up until it rings
    .venv/bin/python tools/loop_steps.py position 4 --sweep KPP=20:120:1.25            # KPP up until it overshoots

    speed | position   the test
    JOINT              1..6
    --level PCT        the base speed, % of the joint's speed limit (default 0: the step starts from rest; position:
                       the command moves at it while the step is taken, out and back — kinetic friction only)
    --repeats N        each value run N times (each way), judged by the median of its steps (default 1, at most 5)
    --step X           speed: the step, % of the joint's speed limit; position: the step, deg (capped either way so
                       the loop's first current kick stays under a share of the drive's current limit)
    --sweep KEY=...    KEY=a,b,c or KEY=start:stop:factor (speed: KPV / KIV; position: KPP / KPV / KIV)
    --vlim MV          the joint's voltage limit for the test (RAM); the XML's gains go back at the end
    --set KEY=VALUE    any gain for the test (RAM, the tuner's Apply), repeatable; the XML's gains go back at the end
    --plan             print the plan and stop

Its own process (the user's choice, 2026-12-02): hard RTI needs a command every 4 ms, and a stall of 40 ms makes the
robot brake and disable (RTI_LINK_LOST) — in the dashboard's process a page redraw can stall it. Run it ON the robot
while the runtime's service runs; the arm ENABLED, homed, in IDLE.
"""
from __future__ import annotations

import argparse
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)


def _say_new(model, seen) -> int:
    for s, utc, level, text in model.messages():
        if s > seen:
            seen = s
            print(f"  [{utc} {level}] {text}", flush=True)
    return seen


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="The loop tuner's step tests (one loop at a time, RTI mode)")
    ap.add_argument("kind", choices=("speed", "position"))
    ap.add_argument("joint", type=int)
    ap.add_argument("--level", type=float, default=0.0)
    ap.add_argument("--step", type=float, default=None)
    ap.add_argument("--sweep", default=None)
    ap.add_argument("--vlim", type=float, default=None)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--robot-port", type=int, default=29000)
    a = ap.parse_args(argv)
    sets = {}
    for item in a.set:
        key, _sep, val = item.partition("=")
        try:
            sets[key.strip()] = float(val)
        except ValueError:
            ap.error(f"--set {item!r}: KEY=VALUE with a number")
    if a.vlim is not None:
        sets["vlim"] = float(a.vlim)

    import gui_loop_tuner as glt
    from tools.loop_tuner import load_xml_cfg

    model = glt.TunerModel(load_xml_cfg(), joint_num=6, port=a.robot_port, watcher=False)
    seen, applied = 0, False
    try:
        model.select(a.joint)
        f = model.facts
        print(f"J{a.joint}: current loop {f['bandwidth_hz']:.0f} Hz, estimate kind {f.get('est_kind')} at "
              f"{f.get('speed_pll_hz') or 0:g} Hz, KPV {f['kpv']:.4g}, KIV {f.get('kiv') or 0:.4g}, KPP "
              f"{f.get('kpp') or 0:.4g}, voltage limit {f['vlim_mv']:.0f} mV")
        if sets and not a.plan:
            res = model.apply(sets)
            applied = True
            seen = _say_new(model, seen)
            if res == "oscillates":
                print("the hold oscillated with these gains: stopped here")
                return 1
        elif sets:
            print(f"--plan: {sets} would be applied for the test (not now: a plan changes nothing; the step's cap is "
                  "computed with the gains in force)")
        plan = model.step_plan(a.kind, a.level, a.step, a.sweep, repeats=a.repeats)
        if a.kind == "speed":
            print(f"plan: base {plan['v_base']:.1f} deg/s, step {plan['dv']:.2f} deg/s"
                  + (" (capped)" if plan["capped"] else "") + f", {plan['travel_deg']:.0f} deg out and back, "
                  f"{plan['profile']['seconds']:.1f} s a leg")
        else:
            print(f"plan: step {plan['dq']:.3f} deg" + (" (capped)" if plan["capped"] else "")
                  + (f" while moving at {plan['v_base']:.1f} deg/s, {plan['travel_deg']:.0f} deg out and back"
                     if plan.get("v_base") else " from rest") + f", {plan['profile']['seconds']:.1f} s a run")
        if plan["repeats"] > 1:
            print(f"repeats: {plan['repeats']} (each way), judged by the median")
        if plan["key"]:
            print(f"sweep: {plan['key']} " + ", ".join(f"{v:.4g}" for v in plan["values"])
                  + f" (in force {plan['in_force']:.4g})")
        if a.plan:
            print("--plan: nothing moved")
            return 0
        run = model.step_test(a.kind, a.level, a.step, a.sweep, repeats=a.repeats)
        seen = _say_new(model, seen)
        if run is None:
            return 1
        print(f"saved: {os.path.basename(run['folder'])}")
        return 0
    except glt.Refused as e:
        print(f"REFUSED: {e}")
        return 2
    finally:
        try:
            seen = _say_new(model, seen)
            if applied:
                model.back_to_xml(a.joint)
                _say_new(model, seen)
        finally:
            model.close()


if __name__ == "__main__":
    sys.exit(main())
