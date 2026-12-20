#!/usr/bin/env python3
"""71: hard RTI's CONTROLLED STOPS at speed (2026-10-13). Until now they were tested only with the arm at rest
(25 --test-timeout); this is what happens when the streaming PC dies, stops or sends garbage in the middle of a motion.

Each case streams J1 (only J1 moves) in hard RTI, robot-clocked, stamped: accelerate to --speed (60 deg/s), cruise,
then the EVENT:
  silent  the PC stops sending (a crashed / wedged controller): the robot replays on to its 40 ms watchdog, brakes,
          and latches RTI_LINK_LOST once at rest
  stop    the PC sends a stop packet (MotionFinished -> CMD_STOP): the robot brakes to rest, no error — the SMOOTH stop
          (the robot XML's <stop_limits>; the two error cases brake with the QUICK one): longer on purpose
  jump    the PC sends a target 10 deg ahead in one tick: refused (RTI_VELOCITY_LIMIT / ..._ACCELERATION_LIMIT), the
          robot brakes, the error latched once at rest
Measured, per case, from the robot's own telemetry (the `tracking` recipe — commanded and measured position / speed /
acceleration every tick): how far J1 travels after the event at most (vs the expected: the event's latency + the watchdog
for `silent` + the braking its kind of stop asks of J1: braking()), the commanded deceleration's peak (vs the same), that
the MEASURED joint does not turn back and stays where it stopped (commanded rest and measured rest are judged apart), and —
for the two error cases — that the error arrived with the arm commanded to rest. An error ends the robot's stream, so the
standing still is then read from the robot's status for STILL_S.

A case that fails, or that cannot be judged (no event, too few packets), ENDS THE RUN (2026-12-20): the error stays
latched, the arm stays where it stopped, nothing is cleared, enabled or moved; look at the arm first. Every case's trace
is saved (temp_data/rti_brake/).

After a case that passed J1 goes back to where it started (EXEC, 20 %). Before: the arm ENABLED, homed, error-free, IDLE;
J1 free to turn 60 deg to one side from where it is (it turns ~50 at 60 deg/s; the test refuses otherwise). Run it in the
simulator first:
    .venv/bin/python tools/sim_run.py --tests "01_mode --go,71_rti_brake --go"
On the arm, someone at the E-stop:
    cd ~/Desktop/RCB-Runtime && .venv/bin/python api_tests/71_rti_brake.py --go
Options: --speed deg/s (60), --cases silent,stop,jump, --selftest (the analysis on synthetic traces and the run on a mock
client; no robot).
Exit 0 = all passed, 1 = a check failed or a case could not be judged, 2 = refused / not run.
"""
import argparse
import contextlib
import io
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
J = 0                                   # J1
DT = 0.004
ACCEL = 3.0                             # rad/s^2: the stream's own ramp (well inside every check)
CRUISE_S = 0.25
JUMP_DEG = 10.0
REST_DPS = 1.0                          # deg/s: "at rest"
TICK_LATENCY = 1                        # ticks: the event reaches the robot on its next tick
WATCHDOG_S = 0.040                      # hard RTI's command timeout
CASES = ("silent", "stop", "jump")
REVERSE_DEG = 0.2                       # turning back from the furthest point: the arm's J1 does 0.04 (recording 2026-12-14)
SETTLE_S = 0.3                          # after the commanded rest J1 may still swing ...
STEADY_DEG = 0.1                        # ... and from then on moves this much at most, either way (the arm's J1: 0.01)
STILL_S = 1.0                           # how long it is watched after the stop
MIN_STILL_S = 0.3                       # the shortest settled stretch that proves anything
MAX_GAP_S = 0.040                       # a hole in the packets longer than this while braking: the case cannot be judged
# The errors each case provokes: at least one of the first, nothing outside the two. A target 10 deg ahead in one tick
# is too fast (velocity, acceleration, jerk) and, at that speed, also unable to stop before the soft limit (position).
EXPECTED = {"silent": ({"RTI_LINK_LOST"}, set()),
            "stop": (set(), set()),
            "jump": ({"J1:RTI_VELOCITY_LIMIT", "J1:RTI_ACCELERATION_LIMIT"}, {"J1:RTI_JERK_LIMIT", "J1:RTI_POSITION_LIMIT"})}

fails = []


def check(name, ok, detail=""):
    print(("  PASS  " if ok else "  FAIL  ") + name + ("" if ok or not detail else f"   [{detail}]"), flush=True)
    if not ok:
        fails.append(name)


# ------------------------------------------------------------------------------------------------ the analysis
def stop_limits(case, cfg):
    """(acceleration, jerk) J1 brakes with in this case: the smooth stop's for the PC's own stop, the quick stop's for
    an error (motion/rti_handler._begin_stop)."""
    kind = "smooth" if case == "stop" else "quick"
    return float(cfg[f"stop_{kind}_acceleration_limit"][J]), float(cfg[f"stop_{kind}_jerk_limit"][J])


def braking(v, a_lim, j_lim):
    """(peak deceleration, distance) from v at constant speed to rest within a_lim / j_lim. The speed falls
    symmetrically, so the distance is v x time / 2; with a low jerk limit the peak never reaches a_lim."""
    peak = min(a_lim, math.sqrt(v * j_lim))
    return peak, v * (v / peak + peak / j_lim) / 2.0


def expected_travel_deg(case, v, a_lim, j_lim):
    """How far J1 goes after the event: the latency (+ the watchdog for `silent`) at v, then its braking."""
    coast = v * DT * TICK_LATENCY + (v * WATCHDOG_S if case == "silent" else 0.0)
    return math.degrees(coast + braking(v, a_lim, j_lim)[1])


def travel_limit_deg(case, v, a_lim, j_lim):
    return 1.5 * expected_travel_deg(case, v, a_lim, j_lim) + 0.3


def analyse(case, trace, t_event, v, a_lim, j_lim, t_error=None, still=()):
    """trace: [(t, q_meas, q_cmd, v_meas, v_cmd, a_cmd)] in rad / rad/s / rad/s^2 from the robot's packets; t_event the
    event's time on the same clock (None: it never came); t_error when the error reached the PC (None: no error); still:
    [(t, q_meas)] read after the stream ended. Returns a dict; "ok" False with "why" = it cannot be judged."""
    if t_event is None:
        return {"ok": False, "why": "the event never came"}
    before = [r for r in trace if r[0] <= t_event]
    after = [r for r in trace if r[0] > t_event]
    if not before or not after:
        return {"ok": False, "why": "no packets around the event"}
    if not all(math.isfinite(x) for r in before[-1:] + after for x in r) or \
            not all(math.isfinite(x) for r in still for x in r):
        return {"ok": False, "why": "a value that is not a number in the packets after the event"}
    q0, sgn = before[-1][1], (1.0 if before[-1][4] >= 0 else -1.0)
    # COMMANDED rest: from here on the commanded speed is zero — the robot's own decision (it raises an error case's
    # error there and ends the stream, so "from here on" may be one packet).
    rest = None
    for k, r in enumerate(after):
        if all(abs(math.degrees(x[4])) < REST_DPS for x in after[k:]):
            rest = r
            break
    if rest is not None:
        times = [before[-1][0]] + [r[0] for r in after if r[0] <= rest[0]]
        gap = max(t1 - t0 for t0, t1 in zip(times, times[1:]))
        if gap > MAX_GAP_S:
            return {"ok": False, "why": f"{1000 * gap:.0f} ms without packets while braking"}
    # The MEASURED joint, all the way: how far forward at most, how far back from there, and whether it stays put.
    path = [(r[0], math.degrees(sgn * (r[1] - q0))) for r in after] \
        + [(t, math.degrees(sgn * (q - q0))) for t, q in still]
    furthest, reverse = -math.inf, 0.0
    for _, x in path:
        furthest = max(furthest, x)
        reverse = max(reverse, furthest - x)
    settled = [(t, x) for t, x in path if rest is not None and t >= rest[0] + SETTLE_S]
    if rest is not None and (len(settled) < 5 or settled[-1][0] - settled[0][0] < MIN_STILL_S):
        return {"ok": False, "why": f"J1 was not watched for {MIN_STILL_S} s after it settled ({len(settled)} readings)"}
    at_rest_when_error = None
    if t_error is not None:
        last = [r for r in trace if r[0] <= t_error]
        at_rest_when_error = bool(last) and abs(math.degrees(last[-1][4])) < REST_DPS
    xs = [x for _, x in settled]
    return {"ok": True, "travel_deg": furthest, "expected_deg": expected_travel_deg(case, v, a_lim, j_lim),
            "limit_deg": travel_limit_deg(case, v, a_lim, j_lim), "peak_decel": max(-sgn * r[5] for r in after),
            "expected_peak": braking(v, a_lim, j_lim)[0], "rest": rest is not None,
            "rest_s": (rest[0] - t_event) if rest else None, "at_rest_when_error": at_rest_when_error,
            "reverse_deg": reverse, "moved_after_deg": (max(xs) - min(xs)) if xs else None}


def judge(case, res):
    """Every check of one case; False when one failed or the case cannot be judged."""
    n0 = len(fails)
    if not res.get("ok"):
        check(f"{case}: it can be judged", False, "INCONCLUSIVE: " + str(res.get("why")))
        return False
    check(f"{case}: J1 commanded to rest after the event ({res['rest_s'] and round(res['rest_s'], 3)} s)", res["rest"])
    check(f"{case}: travel after the event {res['travel_deg']:.2f} deg <= 1.5 x expected {res['expected_deg']:.2f} + 0.3",
          res["travel_deg"] <= res["limit_deg"], f"{res['travel_deg']:.2f}")
    check(f"{case}: the commanded deceleration stays within this stop's own (+15 %): peak {res['peak_decel']:.1f} of "
          f"{res['expected_peak']:.1f} rad/s^2", res["peak_decel"] <= 1.15 * res["expected_peak"],
          f"{res['peak_decel']:.1f}")
    check(f"{case}: J1 does not turn back from its furthest point ({res['reverse_deg']:.3f} deg <= {REVERSE_DEG})",
          res["reverse_deg"] <= REVERSE_DEG, f"{res['reverse_deg']:.3f}")
    if res["rest"]:
        check(f"{case}: J1 stays where it stopped (moved {res['moved_after_deg']:.3f} deg <= {STEADY_DEG}, from "
              f"{SETTLE_S} s after the commanded rest on)", res["moved_after_deg"] <= STEADY_DEG,
              f"{res['moved_after_deg']:.3f}")
    if case in ("silent", "jump"):
        check(f"{case}: the error arrived with the arm commanded to rest", res["at_rest_when_error"] is True,
              str(res["at_rest_when_error"]))
    return len(fails) == n0


def judge_errors(case, errors):
    """The robot's latched ERRORS (keys, warnings left out; None = the robot did not say) against what the case asks for."""
    n0 = len(fails)
    some, also = EXPECTED[case]
    if errors is None:
        check(f"{case}: the robot says which errors it has", False, "INCONCLUSIVE: no error_details in its status")
        return False
    got = set(errors)
    if some:
        check(f"{case}: {' or '.join(sorted(some))} latched", bool(got & some), sorted(got))
    check(f"{case}: no other error", not (got - some - also), sorted(got - some - also))
    return len(fails) == n0


def latched_errors(status):
    """The keys of the errors (not the warnings) in a status() answer; None when it does not carry the levels."""
    details = status.get("error_details")
    if not isinstance(details, list):
        return None
    return sorted(str(d.get("key")) for d in details if d.get("level", "error") == "error")


def parse_cases(text):
    """The cases in order, or ValueError: a misspelt one would stream, fall silent and look like another case."""
    cases = [c.strip() for c in text.split(",") if c.strip()]
    wrong = [c for c in cases if c not in CASES]
    if wrong or not cases:
        raise ValueError(f"--cases {text!r}: " + (f"{wrong} unknown, " if wrong else "none given, ")
                         + f"choose from {', '.join(CASES)}")
    return cases


def check_speed(speed_dps, limit_dps):
    """ValueError unless the event's speed is a number above REST_DPS and inside J1's RTI speed limit."""
    if not math.isfinite(speed_dps) or speed_dps <= REST_DPS or speed_dps > limit_dps:
        raise ValueError(f"--speed {speed_dps}: J1's speed at the event must be above {REST_DPS:g} and at most its RTI "
                         f"limit, {limit_dps:.0f} deg/s")


def selftest():
    """The analysis on synthetic traces whose answers are known: a clean brake, a brake that runs on too far, one that
    decelerates too hard, an error raised while still moving; a smooth stop, and a quick one in its place; a joint that
    moves after its command stopped; packets missing. Then the run itself on a mock robot (selftest_run)."""
    print("71 selftest: the analysis on synthetic traces")
    v, a, jl = math.radians(60.0), 32.0, 16000.0

    def brake_trace(coast_s, a_used, err_at_rest=True, jerk=None, still_s=1.0):
        # jerk None: a_used at once; else up to a_used and down again, symmetric in time
        ramp = a_used / jerk if jerk else 0.0
        brake_s = v / a_used + ramp
        tr, t, q, vv = [], 0.0, 0.0, v
        for _ in range(100):                         # cruise up to the event at t = 0.4 s
            tr.append((t, q, q, vv, vv, 0.0))
            t, q = t + DT, q + vv * DT
        t_ev = t - DT
        tc = 0.0
        while vv > 0:
            tb = tc - coast_s
            acc = 0.0 if tb < 0.0 else -a_used * (min(1.0, tb / ramp, max(0.02, (brake_s - tb) / ramp)) if jerk else 1.0)
            vv = max(0.0, vv + acc * DT)
            q += vv * DT
            tr.append((t, q, q, vv, vv, acc))
            t, tc = t + DT, tc + DT
        t_rest = t
        for _ in range(int(still_s / DT)):
            tr.append((t, q, q, 0.0, 0.0, 0.0))
            t += DT
        t_err = (t_rest + 0.02) if err_at_rest else (t_ev + coast_s + 0.01)
        return tr, t_ev, t_err

    global fails
    saved, fails = fails, []
    tr, te, terr = brake_trace(WATCHDOG_S, a)
    r = analyse("silent", tr, te, v, a, jl, terr)
    ok_clean = r["ok"] and r["rest"] and r["travel_deg"] <= r["limit_deg"] and r["at_rest_when_error"]
    tr, te, terr = brake_trace(0.3, a)
    r_far = analyse("stop", tr, te, v, a, jl)
    tr, te, terr = brake_trace(0.0, 60.0)
    r_hard = analyse("stop", tr, te, v, a, jl)
    tr, te, terr = brake_trace(WATCHDOG_S, a, err_at_rest=False)
    r_early = analyse("silent", tr, te, v, a, jl, terr)
    soft_a, soft_j = 10.0, 8.0                       # PAR6's smooth stop on J1: 2.9 rad/s^2 at most, 22 deg
    tr, te, terr = brake_trace(0.0, math.sqrt(v * soft_j), jerk=soft_j)
    r_soft = analyse("stop", tr, te, v, soft_a, soft_j)
    tr, te, terr = brake_trace(0.0, soft_a)
    r_quick = analyse("stop", tr, te, v, soft_a, soft_j)

    def moved_after(deg, over_s, start_s=0.1, swing=False):
        """The smooth stop with the MEASURED joint moving `deg` on its own from start_s after the command stopped."""
        tr, te, _ = brake_trace(0.0, math.sqrt(v * soft_j), jerk=soft_j)
        t_rest = next(x[0] for x in tr if x[0] > te and x[4] == 0.0)
        out = []
        for t, qm, qc, vm, vc, ac in tr:
            u = min(1.0, max(0.0, (t - t_rest - start_s) / over_s))
            out.append((t, qm + math.radians(deg) * (math.sin(math.pi * u) if swing else u), qc, vm, vc, ac))
        return tr, out, te

    def passes(case, tr, te, v, a_lim, j_lim, t_err=None, still=()):
        """Whether judge() passes the case — quietly: these are meant to fail."""
        global fails
        keep, fails = fails, []
        with contextlib.redirect_stdout(io.StringIO()):
            ok = judge(case, analyse(case, tr, te, v, a_lim, j_lim, t_err, still))
        why, fails = fails, keep
        return ok, why
    mirror = [tuple([x[0]] + [-y for y in x[1:]]) for x in moved_after(0.0, 1.0)[0]]
    clean, back, te_m = moved_after(-3.0, 0.5, swing=True)         # 3 deg back and forth again (the review's case)
    late_creep = moved_after(0.4, 0.8)[1]                          # 0.4 deg further in the 0.8 s after the stop
    turned = moved_after(-0.3, 0.05, start_s=0.0)[1]               # 0.3 deg back, at once, and stays there
    ended = [x for x in clean if x[0] <= te_m + 0.75]              # an error ends the stream soon after the rest ...
    t_end, q_end = ended[-1][0], ended[-1][1]
    read = [(t_end + 0.02 * k, q_end) for k in range(1, 65)]       # ... and the joint is read from the status
    fell = [(t, q - math.radians(0.5) * (t - t_end)) for t, q in read]
    holed = [x for x in clean if not te_m + 0.1 < x[0] < te_m + 0.2]
    more = {
        "a smooth stop passes every check, in both directions": passes("stop", clean, te_m, v, soft_a, soft_j)[0]
        and passes("stop", mirror, te_m, v, soft_a, soft_j)[0],
        "the joint 3 deg back after its command stopped is caught": not passes("stop", back, te_m, v, soft_a, soft_j)[0],
        "... in the other direction too": not passes(
            "stop", [tuple([x[0]] + [-y for y in x[1:]]) for x in back], te_m, v, soft_a, soft_j)[0],
        "0.3 deg back at once is caught as turning back": any(
            "turn back" in w for w in passes("stop", turned, te_m, v, soft_a, soft_j)[1]),
        "0.4 deg further after the stop is caught as not staying": any(
            "stays where" in w for w in passes("stop", late_creep, te_m, v, soft_a, soft_j)[1]),
        "a stream that ended at rest passes with the joint read afterwards": passes(
            "stop", ended, te_m, v, soft_a, soft_j, still=read)[0],
        "... and the joint sinking in those readings is caught": not passes(
            "stop", ended, te_m, v, soft_a, soft_j, still=fell)[0],
        "... and without them it cannot be judged": "not watched" in str(
            analyse("stop", ended, te_m, v, soft_a, soft_j).get("why")),
        "no event: it cannot be judged": not passes("stop", clean, None, v, soft_a, soft_j)[0],
        "no packets: it cannot be judged": not passes("stop", [], 0.0, v, soft_a, soft_j)[0],
        "100 ms without packets while braking: it cannot be judged": "without packets" in str(
            analyse("stop", holed, te_m, v, soft_a, soft_j).get("why")),
        "a joint value that is not a number: it cannot be judged": not passes(
            "stop", clean[:-1] + [(clean[-1][0], float("nan")) + clean[-1][2:]], te_m, v, soft_a, soft_j)[0]}
    fails = saved
    check("selftest: a clean brake passes (travel within bounds, at rest, the error at rest)", ok_clean, r)
    for name, ok in more.items():
        check(f"selftest: {name}", ok)
    check("selftest: a brake that coasts 0.3 s is caught as too far", r_far["travel_deg"] > r_far["limit_deg"],
          r_far["travel_deg"])
    check("selftest: a 60 rad/s^2 brake is caught as too hard for a 32 limit", r_hard["peak_decel"] > 1.15 * a,
          r_hard["peak_decel"])
    check("selftest: an error raised while still moving is caught", r_early["at_rest_when_error"] is False,
          r_early["at_rest_when_error"])
    check("selftest: a smooth stop with a low jerk limit passes, its travel within 5 % of the expected",
          r_soft["rest"] and abs(r_soft["travel_deg"] / r_soft["expected_deg"] - 1.0) < 0.05
          and r_soft["peak_decel"] <= 1.15 * r_soft["expected_peak"], r_soft)
    check("selftest: a quick stop where the smooth one was asked is caught as too hard",
          r_quick["peak_decel"] > 1.15 * r_quick["expected_peak"], r_quick["peak_decel"])
    selftest_run(clean, te_m, v)
    print(f"\n71 selftest: {'ALL PASS' if not fails else f'{len(fails)} FAILED'}")
    return 1 if fails else 0


def selftest_run(clean, t_event, v):
    """session() on a mock robot: after a case that failed or cannot be judged NOTHING is cleared, enabled or moved, the
    next case does not start, and the recipe and the connection are given back; a case that passed goes on."""
    global fails, run_case
    cfg = {"software_joint_limit_negative": [-3.0] * 6, "software_joint_limit_positive": [3.0] * 6,
           "stop_smooth_acceleration_limit": [10.0] * 6, "stop_smooth_jerk_limit": [8.0] * 6,
           "stop_quick_acceleration_limit": [10.0] * 6, "stop_quick_jerk_limit": [8.0] * 6}

    class MockRobot:
        def __init__(self, broken=()):
            self.calls, self.broken = [], broken

        def get_status(self):
            return {"state": "ENABLED", "homed": True, "mode": "IDLE", "error_active": False}

        def status(self):
            return {"recipe": "standard"}

        def get_joints(self):
            return [0.0] * 6

        def __getattr__(self, name):
            def call(*a, **k):
                self.calls.append((name,) + a)
                if name in self.broken:
                    raise RuntimeError(f"mock: {name} refused")
            return call

    def run(results, cases, broken=()):
        """(exit code, the mock's calls, cases started, checks failed) of a session whose run_case gives `results`."""
        global fails, run_case
        keep, real, started, fails = fails, run_case, [], []

        def fake(robot, case, *_):
            started.append(case)
            got = results[len(started) - 1]
            if isinstance(got, BaseException):
                raise got
            return dict({"trace": clean, "t_event": t_event, "t_error": None, "still": [], "errors": [], "v": v}, **got)
        run_case = fake
        robot = MockRobot(broken)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                try:
                    rc = session(robot, cases, 60.0, cfg, save=False)
                except KeyboardInterrupt:
                    rc = "interrupted"
            return rc, [c[0] for c in robot.calls], started, fails, robot.calls
        finally:
            fails, run_case = keep, real
    moving = {"clear_errors", "enable", "enter_exec_mode", "move_joints", "enter_idle_mode"}
    far = [(t, q * 3.0, qc, vm, vc, ac) for t, q, qc, vm, vc, ac in clean]
    for name, got in (("a failed check (too far)", {"trace": far}), ("no packets", {"trace": []}),
                      ("no event", {"t_event": None}), ("an error nobody asked for", {"errors": ["J3:OVERSPEED"]}),
                      ("a status without error levels", {"errors": None})):
        rc, names, started, bad, calls = run([got, {}], ["stop", "stop"])
        check(f"selftest: after {name} nothing is cleared, enabled or moved, the next case does not start",
              rc == 1 and not moving & set(names) and started == ["stop"] and bool(bad), (rc, names, started))
        check("selftest: ... the recipe is put back and the robot disconnected",
              calls[-2:] == [("set_recipe", "standard"), ("disconnect",)], calls)
    rc, names, started, bad, _ = run([{}, {}], ["stop", "stop"])
    check("selftest: a case that passed goes back to the start and the next one runs",
          rc == 0 and started == ["stop", "stop"] and names.count("move_joints") == 2 and not bad, (rc, names, bad))
    for what, exc in (("an exception in a case", RuntimeError("link")), ("Ctrl+C in a case", KeyboardInterrupt())):
        rc, names, started, bad, calls = run([exc], ["stop", "stop"])
        check(f"selftest: {what}: no motion, the recipe put back, disconnected",
              rc in (1, "interrupted") and not moving & set(names) and started == ["stop"]
              and calls[-2:] == [("set_recipe", "standard"), ("disconnect",)], (rc, calls))
    rc, names, started, bad, _ = run([{}, {}], ["stop", "stop"], broken=("move_joints",))
    check("selftest: the way back refused ends the run too", rc == 1 and started == ["stop"] and bool(bad), (rc, started))
    rc, names, *_ = run([{}], ["stop"], broken=("set_recipe",))
    check("selftest: a refused recipe still disconnects", names[-1] == "disconnect", names)
    with contextlib.redirect_stdout(io.StringIO()):
        keep, fails = fails, []
        wrong = [judge_errors("jump", e) for e in ([], ["RTI_LINK_LOST"], ["J2:RTI_VELOCITY_LIMIT"], ["J1:JOINT_LIMIT"],
                                                   ["J1:RTI_VELOCITY_LIMIT", "J2:RTI_JERK_LIMIT"], ["J1:RTI_JERK_LIMIT"])]
        right = [judge_errors("jump", ["J1:RTI_VELOCITY_LIMIT", "J1:RTI_POSITION_LIMIT", "J1:RTI_ACCELERATION_LIMIT"]),
                 judge_errors("silent", ["RTI_LINK_LOST"]), judge_errors("stop", [])]
        fails = keep
    check("selftest: only the errors a case provokes count (J2's, another limit, or none at all do not)",
          not any(wrong) and all(right), (wrong, right))
    check("selftest: warnings are told from errors by the status", latched_errors({"error_details": [
        {"key": "LOOP_DEGRADED", "level": "warning"}, {"key": "RTI_LINK_LOST", "level": "error"}]}) == ["RTI_LINK_LOST"]
        and latched_errors({}) is None)
    refused = []
    for call in (lambda: parse_cases("silent,stopp"), lambda: parse_cases(" , "), lambda: check_speed(float("nan"), 90.0),
                 lambda: check_speed(0.0, 90.0), lambda: check_speed(-60.0, 90.0), lambda: check_speed(91.0, 90.0)):
        try:
            call()
            refused.append(False)
        except ValueError:
            refused.append(True)
    check("selftest: a misspelt case, no case, a speed that is not a number, zero, negative or past the limit: refused",
          all(refused) and parse_cases("jump, stop") == ["jump", "stop"] and check_speed(60.0, 90.0) is None, refused)


# ------------------------------------------------------------------------------------------------ on the robot
def run_case(robot, case, q_start, speed_dps, direction, a_lim, j_lim):
    """Stream J1 up to the event, let it happen, watch J1 stop. Returns {trace, t_event, t_error, still, errors, v}."""
    from robotclient import RTIClient, JointPositionCommand, MotionFinished, ControlLost
    v = math.radians(speed_dps)
    t_ramp = v / ACCEL
    trace, ev = [], {}
    q_cmd = list(q_start)

    def row(t, state):
        ev["tick"] = state["tick"]
        trace.append((t, state["j_p"][J], state["j_pc"][J], state["j_s"][J], state["j_sc"][J], state["j_ac"][J]))

    def target_at(t):
        if t <= t_ramp:
            return 0.5 * ACCEL * t * t, ACCEL * t
        return 0.5 * ACCEL * t_ramp ** 2 + v * (t - t_ramp), v

    def cb(state):
        t = state.elapsed
        row(t, state)
        if "t" not in ev and t >= t_ramp + CRUISE_S:
            ev["t"] = t
        if "t" in ev:
            if case == "stop":
                return MotionFinished()
            if case == "jump" and not ev.get("sent"):
                ev["sent"] = True
                q = list(q_cmd)
                q[J] += direction * math.radians(JUMP_DEG)
                return JointPositionCommand(q)
            return None                                      # silent; jump after its one bad target
        d, sp = target_at(t)
        q = list(q_start)
        q[J] += direction * d
        q_cmd[:] = q
        ff = [0.0] * len(q)
        ff[J] = direction * sp
        return JointPositionCommand(q, ff)

    err = t_err = None
    still = []
    t0 = time.perf_counter()
    rti = RTIClient(robot, clock="robot")
    try:
        rti.connect()                                        # hard RTI, stamped (the client's default)
        time.sleep(0.3)
        rti.claim()
        # Drain the packets queued since pairing: control() times its callback by the robot's tick from the FIRST packet
        # it reads, so a backlog makes the stream's clock run ahead of real time (found in the simulator: the 'silent'
        # event fired 0.3 s early).
        while rti.read_state() is not None:
            pass
        try:
            rti.control(cb)
        except ControlLost as e:
            err, t_err = e, (trace[-1][0] if trace else None)
            # The stream ended with the error: whether J1 stands still is read from the robot's status instead.
            t_lost, t_last = time.perf_counter(), (trace[-1][0] if trace else 0.0)
            while time.perf_counter() - t_lost < SETTLE_S + STILL_S:
                q1 = math.radians(float(robot.get_joints()[J]))
                still.append((t_last + time.perf_counter() - t_lost, q1))
                time.sleep(0.02)
        if err is None and case == "stop" and trace:         # the stream goes on while the robot holds: watch it stop
            peak = braking(v, a_lim, j_lim)[0]
            t_end = time.perf_counter() + v / peak + peak / j_lim + SETTLE_S + STILL_S
            while time.perf_counter() < t_end:
                try:
                    s = rti.read_once(timeout=0.2)
                except Exception:                            # noqa: BLE001 — the stream ended
                    break
                row(trace[-1][0] + (s["tick"] - ev["tick"]) * DT, s)
    finally:
        # The teardown of api_tests/_rti_session.py: release, close, then leave RTI mode (after a CLEAN stop the robot
        # stays in RTI, holding) — each best-effort, a link that is already gone must not mask the result. After an error
        # the robot has already left RTI (ACTIVE_ERROR): waiting for it to leave again only ran out a 10 s timeout.
        for fn in (rti.release, rti.close, lambda: robot.rti_disconnect(wait=err is None)):
            try:
                fn()
            except Exception:                                # noqa: BLE001 — best effort
                pass
    errors = latched_errors(robot.status())
    print(f"    {len(trace)} packets in {time.perf_counter() - t0:.1f} s; error: {err!s:.120}; robot errors: {errors}")
    return {"trace": trace, "t_event": ev.get("t"), "t_error": t_err, "still": still, "errors": errors, "v": v}


def save_case(case, got, res, speed_dps):
    """The case's trace and verdict, for later (a failed case above all)."""
    from project_paths import TEMP_DATA_DIR
    folder = os.path.join(str(TEMP_DATA_DIR), "rti_brake")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{time.strftime('%Y%m%d_%H%M%S')}_{case}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"case": case, "speed_dps": speed_dps, "columns": ["t", "j_p", "j_pc", "j_s", "j_sc", "j_ac"],
                   "failed": list(fails), "result": res, **got}, fh)
    print(f"    trace saved: {path}")


def session(robot, cases, speed_dps, cfg, save=True):
    """Every case in turn on a connected robot; its recipe and connection are given back whatever happens. The first case
    that fails or cannot be judged ends the run, with the robot left as that case left it."""
    v_event = math.radians(speed_dps)
    lo, hi = math.degrees(float(cfg["software_joint_limit_negative"][J])), math.degrees(float(cfg["software_joint_limit_positive"][J]))
    prev_recipe = None
    try:
        st = robot.get_status()
        if st.get("state") != "ENABLED" or st.get("homed") is not True or st.get("error_active"):
            print(f"REFUSED: the arm must be ENABLED, homed and error-free (state={st.get('state')} "
                  f"homed={st.get('homed')} err={st.get('error_active')})")
            return 2
        if st.get("mode") != "IDLE":
            robot.enter_idle_mode(wait=True)
        q_start = [math.radians(float(x)) for x in robot.get_joints()]
        j1 = math.degrees(q_start[J])
        span = 0.5 * ACCEL * (v_event / ACCEL) ** 2 + v_event * CRUISE_S
        reach = math.degrees(span) + max(travel_limit_deg(c, v_event, *stop_limits(c, cfg))
                                         + (JUMP_DEG if c == "jump" else 0.0) for c in cases)
        room_up, room_down = hi - j1, j1 - lo
        if max(room_up, room_down) < reach:
            print(f"REFUSED: J1 at {j1:.1f} deg needs {reach:.0f} deg of room on one side (soft limits {lo:.0f} / {hi:.0f})")
            return 2
        direction = 1.0 if room_up >= room_down else -1.0
        prev_recipe = (robot.status().get("recipe") or "standard")
        robot.set_recipe("tracking")
        print(f"71: J1 from {j1:.1f} deg, {'+' if direction > 0 else '-'} direction, {speed_dps:.0f} deg/s at the event; "
              "acceleration / jerk limit of its stops (rad/s^2, rad/s^3): smooth "
              + " / ".join(f"{x:g}" for x in stop_limits("stop", cfg)) + ", quick "
              + " / ".join(f"{x:g}" for x in stop_limits("silent", cfg)))
        for case in cases:
            print(f"\n--- {case}")
            limits = stop_limits(case, cfg)
            got = run_case(robot, case, q_start, speed_dps, direction, *limits)
            res = analyse(case, got["trace"], got["t_event"], got["v"], *limits, got["t_error"], got["still"])
            if res.get("ok"):
                print(f"    travel after the event {res['travel_deg']:.2f} deg (expected <= {res['expected_deg']:.2f}), "
                      f"at rest after {res['rest_s']} s, peak deceleration {res['peak_decel']:.1f} rad/s^2")
            passed = judge(case, res)
            passed = judge_errors(case, got["errors"]) and passed
            if save:
                save_case(case, got, res, speed_dps)
            if not passed:
                print(f"\nSTOPPED after '{case}': nothing was cleared, enabled or moved. Look at the arm and at the errors "
                      "above first; then clear them from the dashboard.")
                break
            robot.clear_errors(wait=True)
            robot.enable(wait=True)
            robot.enter_exec_mode(wait=True)
            robot.move_joints(*[math.degrees(x) for x in q_start], speed=20)
            robot.wait_idle(timeout=30)
            robot.enter_idle_mode(wait=True)
    except Exception as exc:                                 # noqa: BLE001 — a failed step ends the run, reported below
        check("the run went on without an exception", False, f"{type(exc).__name__}: {exc}")
    finally:
        for fn in ((lambda: robot.set_recipe(prev_recipe)) if prev_recipe is not None else (lambda: None), robot.disconnect):
            try:
                fn()
            except Exception as exc:                         # noqa: BLE001 — the other one must still happen
                print(f"    giving back the recipe / the connection: {type(exc).__name__}: {exc}")
    print(f"\n71: {'ALL PASS' if not fails else f'{len(fails)} FAILED: ' + '; '.join(fails)}")
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser(description="71: hard RTI's controlled stops at speed")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=29000)
    ap.add_argument("--go", action="store_true", help="actually move J1")
    ap.add_argument("--speed", type=float, default=60.0, help="J1's speed at the event, deg/s")
    ap.add_argument("--cases", default=",".join(CASES))
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    import config.xml_parser as xp
    from project_paths import GRIPPERS_DIR, ROBOTS_DIR, SYSTEM_XML
    sysc = xp.load_system_config(str(SYSTEM_XML), str(ROBOTS_DIR))
    cfg = xp.load_full_robot_config(str(sysc["robot_xml_path"]), grippers_dir=GRIPPERS_DIR,
                                    active_gripper=sysc["active_gripper"])
    try:
        cases = parse_cases(args.cases)
        check_speed(args.speed, math.degrees(float(cfg["rti_velocity_limit"][J])))
    except ValueError as exc:
        print(f"REFUSED: {exc}. Nothing moved.")
        return 2
    if not args.go:
        print("Nothing moved: add --go (J1 turns ~50 deg to one side at --speed 60; someone at the E-stop).")
        return 2
    from robotclient import RobotClient
    robot = RobotClient()
    robot.connect(args.host, args.port)
    return session(robot, cases, args.speed, cfg)


if __name__ == "__main__":
    sys.exit(main())
