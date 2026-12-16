"""S5 — the homed arm (2026-10-27, TODO/first_run_plan.md P3; user: the scale of motion, the gripper + a move-and-stop,
friction + quiet holds — all four; 2026-11-20 the user removed S5.joints, the scale / friction / holding turn of every
joint: "i dont want these steps at all". The gear-ratio question it asked goes to mastering, TODO/mastering_plan.md).

The arm homed and ENABLED; every move is a normal EXEC move (move_joints), so the planner's limit / zone /
self-collision checks guard it.

    S5.gripper  open, close (the user confirms each), the jaws left open.
    S5.stop     J1 starts a slow move, a Stop comes mid-move: it must stop short, stay in EXEC and hold; then back.
    S5.tight    every joint turns a little and back, together, twice (2026-12-16, the user: "a really quick check ... if
                the joints are too tight"): one whose friction is over 1.5 x the robot's standard is named.
"""
from __future__ import annotations

import math

import numpy as np

from first_run import shm_files
from first_run.core import FAIL, PASS, SKIP, WARN, Aborted, Cancelled, claim, result, step
from robotclient import CommandRejected, RobotTimeout

SPEED_PCT = 10.0                 # every move at 10 % of the EXEC speed limits
LEG_TIMEOUT_S = 60.0
NOT_PLANNED = ("JOINT_LIMIT", "SELF_COLLISION", "ZONE_LIMIT", "ZONE_CHECK_UNAVAILABLE")   # refused before it moved
STOP_DEG = 30.0                  # S5.stop's J1 move (2026-11-19, review K8: was 15)
STOP_AT_DEG = 10.0               # the stop comes once J1 has turned this far (a third of the move) ...
STOP_WAIT_S = 20.0               # ... or this long after the move was sent, whichever comes first (2026-11-20, the arm:
#                                  the move at 10 % is planned jerk-limited as ~8.4 s; the old fixed 0.6 s came when J1
#                                  had turned 0.05 deg, so the stop was never tested)
WATCH_S = 0.05
HOLD_DRIFT_DEG = 0.5
STOP_MIN_MOVED_DEG = 0.5     # less when the stop came: J1 had not really started, the stop was not tested
EXEC_SETTLE_S = 0.5          # the stop test's move starts this long after EXEC is entered (2026-11-19: sent 43 ms
#                              after the mode change, J1 had moved 0.04 deg when the stop came 0.6 s later; 2026-11-20:
#                              not the cause — the move's slow jerk-limited start was, see STOP_WAIT_S)
FOLLOW_STOP_DEG = 2.0        # the command moved this much more than the measured J1 at the stop: J1 did not follow
GRIPPER_TIMEOUT_S = 30.0
# S5.tight (TODO/first_run_plan.md, the 2026-12-16 block: the recordings of three arms behind these numbers)
TIGHT_SPEED_PCT = 30.0       # ~6-26 deg/s: at 10 % a healthy J1 read 1.49 x the standard, at 30 % 1.22
TIGHT_ROUNDS = 2             # out and back this often; a joint's friction = the mean of them
TIGHT_RATIO = 1.5            # over this x the standard = too tight (healthy joints 0.8-1.2, the two stiff ones 1.7-2.0)
TIGHT_STEADY = 0.97          # only samples commanded at this share of the leg's top speed: nothing accelerates there
TIGHT_MIN_SAMPLES = 8        # fewer in a leg: no number
TIGHT_MIN_OVERLAP_DEG = 0.3  # the way out and the way back must share this much travel: no number otherwise
TIGHT_SAMPLE_S = 0.005
STANDBY_NEAR_DEG = 0.5       # further than this from the standby pose: the arm goes there first
TIGHT_HINTS = ["the joint's belt too tight: loosen it a little",
               "a cable pulled tight or rubbing when the joint turns",
               "a bearing or gear pressed together too hard, or a screw that rubs on the part next to it",
               "on a cold or brand-new arm: let it move for ten minutes and run this stage again; a joint that stays this "
               "stiff needs a look"]


def _shm(ctx):
    return ctx.get("shm") or shm_files


def _pause(ui, prompt, seconds, interval=0.25):
    """A deliberate hold through the UI's wait (so Ctrl-C still skips): it ends by its own count of polls, never as a
    "timed out"."""
    left = [int(round(seconds / interval))]

    def poll():
        left[0] -= 1
        return True if left[0] < 0 else None
    ui.wait(prompt, poll, seconds + 5.0, interval)


def _joints_deg(robot):
    return [float(v) for v in robot.get_joints()]


def _homed_exec(ctx, ui, st, ask):
    """Common start: homed, IDLE or EXEC, the user's go, control, EXEC. None to go on, else the result to return."""
    robot = ctx["robot"]
    status = robot.get_status() or {}
    if not status.get("homed"):
        return result(st, SKIP, "needs a homed arm (stage 4)")
    if status.get("mode") not in ("IDLE", "EXEC"):
        return result(st, SKIP, f"needs IDLE (the robot is in {status.get('mode')}: clear its errors first)")
    if ui.choose(ask, ["start", "skip"]) != "start":
        return result(st, SKIP, "not started (the user's choice)")
    why = claim(ctx, ui)
    if why:
        return result(st, SKIP, why)
    if status.get("mode") != "EXEC":
        try:
            robot.enter_exec_mode(wait=True)
        except CommandRejected as e:
            return result(st, SKIP, f"the robot refused EXEC mode: {e.message}")
    return None


def _clear_refusal(robot):
    """A planned move the robot refused aborts the program (every later move MOTION_ABORTED until clear_errors, as on
    the real executor): cleared before the other way is tried (2026-11-19: it was not — the other way always failed)."""
    try:
        robot.clear_errors(wait=True)
    except Exception:                  # noqa: BLE001 — the next move then names what is wrong
        pass


def _commanded_j(ctx, j):
    """J(j+1)'s COMMANDED position in degrees (shared memory read as a file, this Pi), or None."""
    v = _shm(ctx).floats("joint_position_commanded", j + 1)
    return None if not v or len(v) <= j else math.degrees(v[j])


def _leave_exec(robot):
    try:
        robot.enter_idle_mode(wait=True)
    except Exception:                  # a stage end must never hide its results
        pass


def check_gripper(ctx, ui):
    st = GRIPPER
    if not (ctx.get("config") or {}).get("can_gripper"):
        return result(st, SKIP, "no gripper on CAN (stage 0's configuration)")
    stop = _homed_exec(ctx, ui, st, "The gripper now closes, then opens. Keep fingers away from the jaws.")
    if stop is not None:
        return stop
    robot, out = ctx["robot"], []
    try:
        for verb, call in (("close", robot.close_gripper), ("open", robot.open_gripper)):
            try:
                call()
                robot.wait_gripper_move_complete(timeout=GRIPPER_TIMEOUT_S)
            except CommandRejected as e:
                out.append(result(st, FAIL, f"the gripper did not {verb} ({e.code}): {e.message}", value=e.code,
                                  hints=["the jaws move freely, nothing between them",
                                         "the gripper's power and CAN cable; its calibration (homing does it)"]))
                break
            except RobotTimeout:
                try:
                    robot.stop(wait=True)     # the jaws held where they are
                except Exception:
                    pass
                out.append(result(st, FAIL, f"the gripper did not finish its {verb} within {GRIPPER_TIMEOUT_S:.0f} s "
                                            "(stopped)", hints=["the jaws move freely, nothing between them",
                                                                "the gripper's power and CAN cable; its calibration "
                                                                "(homing does it)"]))
                break
            try:
                seen = ui.choose(f"Did the jaws {verb} fully?", ["yes", "no"])
            except Aborted as e:              # the run stops here: keep what the gripper showed so far
                e.partial = out
                raise
            if seen == "yes":
                out.append(result(st, PASS, f"the jaws {verb}"))
            else:
                out.append(result(st, FAIL, f"the jaws did not {verb} fully (the robot says the move finished)",
                                  hints=["something between the jaws, or the jaws binding on their rail",
                                         "the gripper XML's open / closed positions for this gripper"]))
    finally:
        _leave_exec(robot)
    return out


def _watch_j1(ui, robot, j1_start):
    """While J1's move runs: "at" once J1 has turned STOP_AT_DEG from j1_start, "done" when the move finished first,
    None after STOP_WAIT_S (the stop comes anyway; the result says how far J1 got). A failure of the move raises its
    CommandRejected after the wait (a poll that raises would leave the dashboard's wait open); a skip, Cancelled."""
    failed: list = []

    def poll():
        try:
            robot.wait_motion_complete(timeout=0.01)
            return "done"
        except RobotTimeout:
            pass
        except CommandRejected as e:
            failed.append(e)
            return "failed"
        return "at" if abs(_joints_deg(robot)[0] - j1_start) >= STOP_AT_DEG else None

    seen = ui.wait(f"J1 turns — the stop comes once it has turned {STOP_AT_DEG:g} deg", poll, STOP_WAIT_S, WATCH_S)
    if failed:
        raise failed[0]
    return seen


def check_stop(ctx, ui):
    st = STOP
    stop = _homed_exec(ctx, ui, st, f"J1 now starts a slow {STOP_DEG:g} deg move and is stopped part-way (as a "
                                    "program's stop() does), then returns. Clear the space around the arm and keep a "
                                    "hand on the E-stop.")
    if stop is not None:
        return stop
    robot = ctx["robot"]
    try:
        _pause(ui, "EXEC settles before the move", EXEC_SETTLE_S)
        q0 = _joints_deg(robot)
        c0 = _commanded_j(ctx, 0)
        for sign in (1, -1):
            target = list(q0)
            target[0] += sign * STOP_DEG
            try:
                robot.move_joints(*target, speed=SPEED_PCT)    # refused at once (MOTION_ABORTED, ...) is caught too
                seen = _watch_j1(ui, robot, q0[0])
            except Cancelled:
                robot.stop(wait=True)
                return result(st, SKIP, "skipped by the user while J1 turned (stopped where it was; not judged)")
            except CommandRejected as e:
                if e.code in NOT_PLANNED and sign > 0:
                    _clear_refusal(robot)
                    continue              # no room the + way: the other way
                return result(st, SKIP, f"J1's move was not possible ({e.code}): {e.message}")
            if seen == "done":
                return result(st, WARN, "J1's move finished before the stop could come — the stop was not tested",
                              hints=[f"J1 finished its {STOP_DEG:g} deg before it had turned {STOP_AT_DEG:g} deg: "
                                     "it moved the other way or stopped short — the dashboard's Activity Log tab"])
            break
        c_stop = _commanded_j(ctx, 0)
        robot.stop(wait=True)
        s = robot.get_status() or {}
        at = _joints_deg(robot)
        moved = abs(at[0] - q0[0])
        commanded = abs(c_stop - c0) if c0 is not None and c_stop is not None else None
        try:
            _pause(ui, "J1 holds after the stop", 1.0)
        except Cancelled:
            return result(st, SKIP, f"J1 stopped after {moved:.1f} of {STOP_DEG:g} deg; the hold after it was skipped by "
                                    "the user (J1 stays where it stopped)", value=round(moved, 2))
        later = _joints_deg(robot)
        drift = abs(later[0] - at[0])
        if s.get("mode") != "EXEC":
            out = result(st, FAIL, f"after the stop the robot is in {s.get('mode')}, not holding in EXEC",
                         value=s.get("mode"), hints=["the dashboard's Errors tab: an error latched with the stop"])
        elif drift > HOLD_DRIFT_DEG:
            out = result(st, FAIL, f"J1 drifted {drift:.2f} deg after the stop", value=round(drift, 3),
                         hints=["a load the joint cannot hold, or a slipping coupling / belt"])
        elif moved >= STOP_DEG - 0.5:
            out = result(st, WARN, f"J1 reached its target ({moved:.1f} deg) — the stop came too late to show",
                         value=round(moved, 2))
        elif commanded is not None and commanded - moved > FOLLOW_STOP_DEG:
            out = result(st, FAIL, f"J1 was commanded {commanded:.1f} deg but moved only {moved:.2f} deg when the stop "
                                   "came — it did not follow its command", value=round(moved, 2),
                         expected=f"within {FOLLOW_STOP_DEG:g} deg of its command",
                         hints=["the dashboard's Errors tab: a drive fault or a tracking error",
                                "J1's coupling / belt slipping, or the joint blocked"])
        elif moved < STOP_MIN_MOVED_DEG:
            told = (f" (its command had moved {commanded:.2f} deg: the move had not started playing)"
                    if commanded is not None else "")
            out = result(st, WARN, f"J1 had moved only {moved:.2f} deg when the stop came — the stop was not "
                                   f"tested{told}",
                         value=round(moved, 2), hints=[f"J1 did not turn within {STOP_WAIT_S:g} s of its move: the "
                                                       "move did not start (refused, an error) or J1 is blocked — the "
                                                       "dashboard's Errors / Activity Log tab"])
        else:
            out = result(st, PASS, f"J1 stopped after {moved:.1f} of {STOP_DEG:g} deg and held (drift "
                                   f"{drift:.2f} deg)", value=round(moved, 2))
        try:
            robot.move_joints(*q0, speed=SPEED_PCT)
            robot.wait_motion_complete(timeout=LEG_TIMEOUT_S)
        except (CommandRejected, RobotTimeout) as e:
            return [out, result(st, WARN, f"J1 did not return to where it started: {e}")]
        return out
    finally:
        _leave_exec(robot)


def _live(ctx, n):
    """(angles rad, commanded speeds rad/s, torques Nm) of the n joints now, or None (not on the robot's Pi)."""
    shm = _shm(ctx)
    now = tuple(shm.floats(name, n) for name in ("joint_position", "joint_speed_commanded", "joint_torque"))
    return None if any(v is None or len(v) < n for v in now) else now


def _leg(ctx, ui, robot, target, n, prompt):
    """One move of every joint to `target`, sampled while it runs -> its samples (_live()). A move the robot refuses or
    ends raises its CommandRejected after the wait, one that never ends a RobotTimeout; a skip, Cancelled."""
    robot.move_joints(*target, speed=TIGHT_SPEED_PCT)
    samples: list = []
    failed: list = []

    def poll():
        try:
            robot.wait_motion_complete(timeout=0)
            return True
        except RobotTimeout:
            now = _live(ctx, n)
            if now is not None:
                samples.append(now)
            return None
        except CommandRejected as e:
            failed.append(e)
            return True

    if ui.wait(prompt, poll, LEG_TIMEOUT_S, TIGHT_SAMPLE_S) is None:
        raise RobotTimeout(f"the move did not finish within {LEG_TIMEOUT_S:.0f} s")
    if failed:
        raise failed[0]
    return samples


def joint_friction(out, back, j):
    """(friction Nm, speed rad/s) of joint j (0-based) from a move out and the same move back (_leg()'s samples), or None.
    Half the difference between the torques of the two ways, angle by angle, at a steady speed: gravity, the payload and
    the model's errors are the same both ways and drop out."""
    ways = []
    for samples in (out, back):
        top = max((abs(v[j]) for _, v, _ in samples), default=0.0)
        rows = sorted((q[j], t[j], v[j]) for q, v, t in samples if top > 0.0 and abs(v[j]) >= TIGHT_STEADY * top)
        if len(rows) < TIGHT_MIN_SAMPLES:
            return None
        ways.append((np.array(rows), math.copysign(top, rows[0][2])))
    (a, va), (b, vb) = ways
    lo, hi = max(a[0, 0], b[0, 0]), min(a[-1, 0], b[-1, 0])
    if hi - lo < math.radians(TIGHT_MIN_OVERLAP_DEG) or va * vb >= 0.0:
        return None
    at = np.linspace(lo, hi, 50)
    apart = np.interp(at, a[:, 0], a[:, 1]) - np.interp(at, b[:, 0], b[:, 1])
    return math.copysign(1.0, va) * float(apart.mean()) / 2.0, abs(va)


def judge_tight(legs, turns, coulomb, viscous):
    """The step's numbers from its legs (out, back, out, back ...): {joint number: {"ratio", "friction_nm",
    "standard_nm", "speed_dps"}, None when it could not be measured} for every joint that turns and has a standard."""
    res: dict = {}
    for j, turn in enumerate(turns):
        if turn <= 0.0 or coulomb[j] <= 0.0:
            continue
        got = [joint_friction(a, b, j) for a, b in zip(legs[0::2], legs[1::2])]
        if not got or None in got:
            res[j + 1] = None
            continue
        friction = sum(f for f, _ in got) / len(got)
        speed = sum(v for _, v in got) / len(got)
        standard = coulomb[j] + viscous[j] * speed
        res[j + 1] = {"ratio": round(friction / standard, 2), "friction_nm": round(friction, 3),
                      "standard_nm": round(standard, 3), "speed_dps": round(math.degrees(speed), 1)}
    return res


def _tight_result(st, res):
    tight = [j for j, r in res.items() if r and r["ratio"] > TIGHT_RATIO]
    missing = [j for j, r in res.items() if r is None]
    fine = ", ".join(f"J{j} {r['ratio']:.1f}" for j, r in res.items() if r and j not in tight)
    value, expected = {f"J{j}": r["ratio"] if r else None for j, r in res.items()}, f"at most {TIGHT_RATIO:g}"
    if not tight and not missing:
        return result(st, PASS, f"every joint turns freely: {fine} times the usual friction", value=value,
                      expected=expected, details={"joints": res})
    said = [f"J{j} is too tight: {res[j]['ratio']:.1f} times the usual friction ({res[j]['friction_nm']:.2f} Nm, "
            f"usually {res[j]['standard_nm']:.2f})" for j in tight]
    said += [f"J{j} could not be measured (it did not turn evenly)" for j in missing]
    if fine:
        said.append(f"the others: {fine}")
    return result(st, WARN, "; ".join(said), value=value, expected=expected, hints=TIGHT_HINTS, details={"joints": res})


def check_tight(ctx, ui):
    st, cfg = TIGHT, ctx.get("config") or {}
    n = int(cfg.get("joint_num") or 0)
    turns = [float((m or {}).get("friction_deg", 0.0)) for m in cfg.get("first_run_move") or []][:n]
    coulomb = [float(c) for c in cfg.get("friction_coulomb_nm") or []][:n]
    viscous = [float(v) for v in cfg.get("friction_viscous_nm_s") or []][:n]
    if not n or not len(turns) == len(coulomb) == len(viscous) == n or not any(
            t > 0.0 and c > 0.0 for t, c in zip(turns, coulomb)):
        return result(st, SKIP, "the robot's XML does not say how far to turn the joints, or their usual friction "
                                "(friction_deg, friction_coulomb_nm)")
    if _live(ctx, n) is None:
        return result(st, SKIP, "the joints' live torques cannot be read here: run the check on the robot itself")
    stop = _homed_exec(ctx, ui, st, "The arm goes to its standby pose; then all joints turn a little together "
                                    f"(up to {max(turns):g} deg) and back, twice. Clear the space around the arm and keep a "
                                    "hand on the E-stop.")
    if stop is not None:
        return stop
    robot, legs = ctx["robot"], []
    q0 = _joints_deg(robot)
    try:
        standby = (robot.get_named_poses() or {}).get("standby")
        if standby and max(abs(a - b) for a, b in zip(q0, standby)) > STANDBY_NEAR_DEG:
            robot.move_to_named_pose("standby", speed=SPEED_PCT)
            robot.wait_motion_complete(timeout=LEG_TIMEOUT_S)
            q0 = _joints_deg(robot)
        _pause(ui, "EXEC settles before the move", EXEC_SETTLE_S)
        for sign in (1, -1):
            away = [q + sign * turn for q, turn in zip(q0, turns)]
            try:
                for k in range(2 * TIGHT_ROUNDS):
                    legs.append(_leg(ctx, ui, robot, q0 if k % 2 else away, n,
                                     f"All joints turn together ({k // 2 + 1} of {TIGHT_ROUNDS}, {'back' if k % 2 else 'out'})"))
                break
            except CommandRejected as e:
                if e.code not in NOT_PLANNED or legs or sign < 0:
                    raise
                _clear_refusal(robot)         # no room the + way: the other way
    except Cancelled:
        robot.stop(wait=True)
        return result(st, SKIP, "skipped by the user (the arm stopped where it was; not judged)")
    except (CommandRejected, RobotTimeout) as e:
        moved = max(abs(a - b) for a, b in zip(_joints_deg(robot), q0))
        if isinstance(e, RobotTimeout):
            robot.stop(wait=True)
        if not legs and moved < STOP_MIN_MOVED_DEG:
            return result(st, SKIP, f"the move was not possible: {e}")
        return result(st, FAIL, f"the move did not finish: {e}", value=getattr(e, "code", None),
                      hints=["the dashboard's Errors tab: what stopped the arm", *TIGHT_HINTS])
    finally:
        _leave_exec(robot)
    return _tight_result(st, judge_tight(legs, turns, coulomb, viscous))


GRIPPER = step("S5.gripper", 5, "The gripper", check_gripper, needs=("robot", "enabled"),
               about="the gripper closes and opens; you say whether it did")
STOP = step("S5.stop", 5, "A stop mid-move", check_stop, needs=("robot", "enabled"),
            about="J1 is stopped part-way through a slow move; it must stop and hold")
TIGHT = step("S5.tight", 5, "Joints too tight", check_tight, needs=("robot", "enabled"),
             about="all joints turn a little together and back, twice; a joint much harder to turn than usual is named")
STEPS = [GRIPPER, STOP, TIGHT]
