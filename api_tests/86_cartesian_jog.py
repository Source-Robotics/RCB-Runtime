#!/usr/bin/env python3
"""86: the continuous Cartesian jog, on the arm or in the simulator (2026-12-30, TODO/continuous_cartesian_jog_plan.md C6).

robot.jog_cartesian(axis, direction, speed, frame) moves the TOOL along a straight line (x / y / z) or turns it about
its centre point (rx / ry / rz), in the base's axes or the tool's own, until jog_stop(). This script jogs a little
around the standby pose and judges what the robot COMMANDED, tick by tick: the commanded joint angles of the robot's
own telemetry (the `tracking` recipe) through the arm's model give the tool's path.

Cases (--cases, run in this order):
  refused  nothing moves: in IDLE the command is REJECTED by name; in JOG an unknown axis and a speed over 100 are
           BAD_ARGS; the commanded joints stay where they are.
  lines    every entry of --axes: jog + for --seconds at --speed, jog_stop, then - for the same time (the tool ends
           near where it began). Per jog: the tool moved; ON ITS LINE (the tool point within 0.1 mm of it and no
           turn; for a turn: the tool point in place and the turn about its axis only); never backwards; no faster
           than --speed percent of the robot XML's <jog_tool_limits>; at rest within 1.5 s of the stop.
  slower   a jog at twice --speed along --slower-axis, lowered to half of --speed while it moves (the same command
           again with the lower speed): the tool comes down onto the new speed within 1 s and stays at it, never
           backwards and never under it.
  end      only with --to-end [FRAME:]AXIS:DIRECTION (z:-1, tool:x:1): held until the tool comes to rest BY ITSELF
           at the end of its checked line: on the line, never backwards, and the robot says why (a joint limit: that
           joint within 0.5 deg of its soft limit). THE WHOLE LINE IS SWEPT: yours to check against the cell.
  deadman  the jog kept alive with jog_alive() every 0.2 s for 1 s, then no more: the robot stops it by itself
           (0.6 s without a keep-alive), with no jog_stop from here.

Before: the arm ENABLED, homed, error-free (the script refuses otherwise; it never homes). It first moves to the
standby pose through EXEC at --start-speed (not with --no-start-pose: then it jogs from where the arm is), enters
JOG, and at the end puts back the mode and the telemetry recipe it found. THE SWEEP IS YOURS TO CHECK against the
cell: with the defaults the tool moves about 18 mm each way along x, y, z and the tool's z, turns about 11 deg each
way about the base's z and the tool's x, and goes up to 50 mm UP (+z) in `slower` and `deadman`, all from the
standby pose. Run it in the simulator first:
    .venv/bin/python tools/sim_run.py --tests "01_mode --go,86_cartesian_jog --go"
On the arm, someone at the E-stop:
    cd ~/Desktop/RCB-Runtime && .venv/bin/python api_tests/86_cartesian_jog.py --go
Options: --speed (10 %), --seconds (0.6), --axes (x,y,z,rz,tool:z,tool:rx), --cases (refused,lines,slower,deadman),
--slower-axis (z:1), --to-end, --no-start-pose, --start-speed (10), --selftest (the judging on jogs made up with the
real line tracker; no robot). Each jog's telemetry is saved in temp_data/cartesian_jog/. Exit 0 = all passed, 1 = a
check failed, 2 = refused / not run.
"""
import argparse
import math
import os
import struct
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import START_POSE_DEG, interrupt_on_hangup          # noqa: E402
from robotics import cart_jog_path as cj                         # noqa: E402

DT = 0.004                      # RTI's tick: one telemetry packet
V_EPS = 2e-4                    # rad/s: a commanded joint speed above this = moving
OFF_M = 1e-4                    # the tool point's distance from its line (a turn: from its place)
OFF_RAD = math.radians(0.02)    # a turn the jog did not ask for
BACK = 5e-6                     # m or rad: a step back along the line larger than the telemetry's rounding
SPEED_NOISE = (2e-4, 5e-4)      # m/s on a line, rad/s on a turn: the rounding in a speed read from two ticks
STOP_S = 1.5                    # at rest this long after jog_stop at the latest (the planned braking: ~0.4-0.9 s)
REST_TICKS = 25                 # ticks at rest in a row = at rest
ALIVE_S, ALIVE_EVERY_S = 1.0, 0.2
DEADMAN_S = (0.5, 2.5)          # from the last keep-alive to rest: 0.6 s + the executor's watch + the braking
RAW_DIR = os.path.join(ROOT, "temp_data", "cartesian_jog")
fails = []


def check(name, ok, detail=""):
    print(("  PASS  " if ok else "  FAIL  ") + name + (f"   [{detail}]" if detail and not ok else ""))
    if not ok:
        fails.append(name)


def report(results):
    for name, ok, detail in results:
        check(name, ok, detail)


# ------------------------------------------------------------------------------------------------ the judging
def model():
    """(forward kinematics, the robot's configuration, its joint count): the arm's own model with the active
    gripper, the one RTI computes with."""
    import config.xml_parser as xp
    from project_paths import GRIPPERS_DIR, ROBOTS_DIR, SYSTEM_XML
    from utility.pinocchio_attach import attach_pinocchio
    from utility.robot_factory import create_robot
    system = xp.load_system_config(str(SYSTEM_XML), str(ROBOTS_DIR))
    cfg = xp.load_full_robot_config(str(system["robot_xml_path"]), grippers_dir=GRIPPERS_DIR,
                                    active_gripper=system["active_gripper"])
    arm = attach_pinocchio(create_robot(system["active_robot"], gripper_name=cfg.get("gripper_name", "")))
    return arm.pinocchio_fkine_and_jacob0, cfg, int(cfg["joint_num"])


def tool_path(fk, joint_rows):
    """The tool's place (n, 3) and rotation (n, 3, 3) at every row of joint angles."""
    n = len(joint_rows)
    place, rotation = np.zeros((n, 3)), np.zeros((n, 3, 3))
    for k in range(n):
        pose, _ = fk(np.ascontiguousarray(joint_rows[k], dtype=np.float64))
        place[k], rotation[k] = pose[:3, 3], pose[:3, :3]
    return place, rotation


def line_direction(axis, sign, frame, rotation0):
    """The jog's direction in base axes (3 numbers, length 1, the sign in it) and whether it is a turn."""
    unit = np.zeros(3)
    unit["xyz".index(axis[-1])] = 1.0 if sign > 0 else -1.0
    return (rotation0 @ unit if frame == "tool" else unit), axis.startswith("r")


def along_line(place, rotation, direction, turn):
    """Per row: how far the tool is along its line (m; a turn: rad about its axis), how far the tool point is from
    the line (m; a turn: from where it began) and how much the tool turned otherwise (rad). A turn's angle is summed
    row by row, so a turn of more than 180 deg reads right."""
    n = len(place)
    s, off, other = np.zeros(n), np.zeros(n), np.zeros(n)
    vector, asked = np.zeros(3), np.zeros((3, 3))
    for k in range(n):
        moved = place[k] - place[0]
        if turn:
            if k:
                cj.rotation_vector(np.ascontiguousarray(rotation[k] @ rotation[k - 1].T), vector)
                s[k] = s[k - 1] + float(vector @ direction)
            cj.rotation_from_vector(s[k] * direction, asked)        # the turn asked for; what is left is the rest
            cj.rotation_vector(np.ascontiguousarray(rotation[k] @ rotation[0].T @ asked.T), vector)
            off[k] = float(np.linalg.norm(moved))
        else:
            cj.rotation_vector(np.ascontiguousarray(rotation[k] @ rotation[0].T), vector)
            s[k] = float(moved @ direction)
            off[k] = float(np.linalg.norm(moved - s[k] * direction))
        other[k] = float(np.linalg.norm(vector))
    return s, off, other


def judge(name, d, fk, axis, sign, frame, top, stop_tick, min_travel):
    """One jog's checks -> ([(name, ok, detail)], its numbers). `d`: the telemetry rows from just before the jog to
    rest; `top`: the fastest the tool may go (m/s; a turn: rad/s); `stop_tick`: the telemetry tick at which the stop
    was sent, None when the robot stopped by itself; `min_travel`: the least it must have moved (m / rad)."""
    tick, joints, speeds = d["tick"], d["j_pc"], d["j_sc"]
    if len(tick) < 2 * REST_TICKS:
        return [(f"{name}: the jog's telemetry was received", False, f"{len(tick)} packets")], None
    place, rotation = tool_path(fk, joints)
    direction, turn = line_direction(axis, sign, frame, rotation[0])
    s, off, other = along_line(place, rotation, direction, turn)
    unit, k = ("deg", math.degrees(1.0)) if turn else ("mm", 1000.0)
    steps = np.diff(s)
    v = steps / (np.diff(tick) * DT)
    out = [(f"{name}: the tool moved along its line ({s[-1] * k:.2f} {unit}; at least {min_travel * k:.2f})",
            s[-1] >= min_travel, "")]
    where = (f"the tool point moved at most {off.max() * 1000:.3f} mm, turned at most "
             f"{math.degrees(other.max()):.4f} deg about another axis" if turn else
             f"at most {off.max() * 1000:.3f} mm from it, turned at most {math.degrees(other.max()):.4f} deg")
    out.append((f"{name}: on its line ({where})", off.max() <= OFF_M and other.max() <= OFF_RAD, ""))
    out.append((f"{name}: never backwards (the largest step back {max(0.0, -steps.min()) * k:.5f} {unit})",
                steps.min() >= -BACK, ""))
    out.append((f"{name}: no faster than asked (top {v.max() * k:.2f} {unit}/s; allowed {top * k:.2f})",
                v.max() <= top * 1.02 + SPEED_NOISE[turn], ""))
    moving = np.nonzero(np.any(np.abs(speeds) > V_EPS, axis=1))[0]
    rest_from = int(moving[-1]) + 1 if len(moving) else 0
    resting = len(tick) - rest_from
    if stop_tick is None:
        out.append((f"{name}: the tool came to rest", resting >= REST_TICKS, f"{resting} ticks at rest"))
    else:
        took = (int(tick[min(rest_from, len(tick) - 1)]) - int(stop_tick)) * DT
        out.append((f"{name}: at rest {took:.2f} s after the stop (at most {STOP_S})",
                    resting >= REST_TICKS and took <= STOP_S, f"{resting} ticks at rest"))
    return out, {"tick": tick, "s": s, "v": v, "k": k, "unit": unit, "turn": turn, "rest_from": rest_from}


def judge_slower(name, num, lower_tick, stop_tick, low_top):
    """The speed lowered while moving -> [(name, ok, detail)]: within 1 s at or under the new top speed, never above
    it afterwards, and never under the speed it settles on (`num`: judge()'s numbers)."""
    tick, v, k, unit = num["tick"][1:], num["v"], num["k"], num["unit"]
    noise = SPEED_NOISE[num["turn"]]
    held = (tick > lower_tick) & (tick <= stop_tick)
    if held.sum() < 2 * REST_TICKS:
        return [(f"{name}: the tool was still moving when the speed was lowered", False, f"{int(held.sum())} ticks")]
    slow = np.nonzero(held & (v <= low_top * 1.02 + noise))[0]
    if not len(slow):
        return [(f"{name}: the tool came down to the new speed ({low_top * k:.2f} {unit}/s)", False,
                 f"the slowest {v[held].min() * k:.2f}")]
    arrived = int(slow[0])
    after = np.arange(len(v)) >= arrived
    settled = float(np.median(v[held][-20:]))
    took = (int(tick[arrived]) - int(lower_tick)) * DT
    return [(f"{name}: down to the new speed in {took:.2f} s (at most 1 s)", took <= 1.0, ""),
            (f"{name}: never above the new speed afterwards (top {v[held & after].max() * k:.2f} {unit}/s; allowed "
             f"{low_top * k:.2f})", v[held & after].max() <= low_top * 1.02 + noise, ""),
            (f"{name}: never under the speed it settles on ({settled * k:.2f} {unit}/s; the slowest "
             f"{v[held & after].min() * k:.2f})", settled > 0.0 and v[held & after].min() >= 0.9 * settled - noise, "")]


# ------------------------------------------------------------------------------------------------ the self-test
def synthetic(fk, n, axis, sign, frame, top, bend=0.0, back=False, fast=1.0, rest=60):
    """(telemetry rows, the stop's tick) of a jog made up with the real line tracker from the standby pose: 0.2 s up
    to `top * fast`, 0.4 s at it, 0.2 s down, `rest` ticks at rest. `bend`: joint 1 pushed off by up to this many
    rad along the way; `back`: one step back in the middle."""
    tracker = cj.LineTracker(fk, n)
    q = np.radians(START_POSE_DEG)[:n].copy()
    tracker.start(q, cj.axis_twist(axis, sign), frame)
    lead, ramp, hold = 10, 50, 100
    speed = np.concatenate([np.zeros(lead), np.linspace(0.0, 1.0, ramp), np.ones(hold), np.linspace(1.0, 0.0, ramp),
                            np.zeros(rest)]) * top * fast
    s, rows, rates = 0.0, [], []
    for i, v in enumerate(speed):
        s = s - 2e-4 if back and i == lead + ramp + hold // 2 else s + v * DT
        before = q.copy()
        tracker.step(q, s, q)
        row = q.copy()
        row[0] += bend * min(1.0, i / (lead + ramp + hold))
        rows.append(row)
        rates.append((q - before) / DT)
    rows = np.array(rows)
    return {"tick": np.arange(1000, 1000 + len(rows)), "j_pc": rows, "j_sc": np.array(rates), "j_p": rows}, \
        1000 + lead + ramp + hold


def selftest():
    fk, cfg, n = model()
    line, turn = 0.025, math.radians(15.0)

    def failed(axis, frame="base", top=line, **kw):
        d, stop = synthetic(fk, n, axis, 1, frame, top, **kw)
        results, _ = judge("jog", d, fk, axis, 1, frame, top, stop, 0.3 * top * 0.6)
        return [name for name, ok, _ in results if not ok]

    print("86 selftest: jogs made up with the real line tracker")
    for axis, frame, top in (("x", "base", line), ("z", "tool", line), ("rz", "base", turn), ("rx", "tool", turn)):
        bad = failed(axis, frame, top)
        check(f"selftest: a clean {frame} {axis} jog passes every check", not bad, bad)
    check("selftest: a line bent by 0.2 deg of joint 1 is caught",
          any("on its line" in f for f in failed("x", bend=math.radians(0.2))))
    check("selftest: a turn whose tool point wanders is caught",
          any("on its line" in f for f in failed("rz", top=turn, bend=math.radians(0.2))))
    check("selftest: one step back is caught", any("never backwards" in f for f in failed("x", back=True)))
    check("selftest: a jog 1.5 times too fast is caught", any("no faster" in f for f in failed("x", fast=1.5)))
    check("selftest: a jog that is not at rest at the end is caught",
          any("at rest" in f for f in failed("x", rest=5)))
    d, stop = synthetic(fk, n, "x", 1, "base", line)
    results, _ = judge("jog", d, fk, "x", 1, "base", line, stop - 400, 0.0)
    check("selftest: a stop that takes too long is caught", any("at rest" in name and not ok for name, ok, _ in results))
    results, _ = judge("jog", d, fk, "y", 1, "base", line, stop, 0.3 * line * 0.6)
    check("selftest: a jog along another axis than asked is caught",
          any("moved along" in name and not ok for name, ok, _ in results))
    long_turn = math.radians(200.0) / 0.6                    # the made-up jog lasts 0.6 s at its top speed
    d, stop = synthetic(fk, n, "rz", 1, "tool", long_turn)
    _, num = judge("jog", d, fk, "rz", 1, "tool", long_turn, stop, 0.0)
    turned = math.degrees(num["s"][-1]) if num is not None else 0.0
    check("selftest: a turn of 200 deg reads as 200 deg (past the half turn)", abs(turned - 200.0) < 0.5,
          f"{turned:.2f} deg")
    print(f"\n86 selftest: {'ALL PASS' if not fails else f'{len(fails)} FAILED'}")
    return 1 if fails else 0


# ------------------------------------------------------------------------------------------------ on the robot
def shm_values(name, count):
    """`count` of RTI's numbers from /dev/shm, read as a file (never a live segment); None when not on this machine."""
    try:
        with open("/dev/shm/" + os.environ.get("RCB_SHM_PREFIX", "") + name, "rb") as fh:
            return struct.unpack(f"<{count}d", fh.read(8 * count))
    except (OSError, struct.error):
        return None


def to_mode(robot, mode):
    """Enter IDLE, JOG or EXEC, through IDLE from another mode."""
    now = robot.get_status().get("mode")
    if now == mode:
        return
    if now != "IDLE":
        robot.enter_idle_mode(wait=True)
    if mode == "JOG":
        robot.enter_jog_mode(wait=True)
    elif mode == "EXEC":
        robot.enter_exec_mode(wait=True)


def go_to(robot, joints_deg, speed):
    """A joint move to `joints_deg` through EXEC, then JOG again."""
    to_mode(robot, "EXEC")
    robot.move_joints([float(x) for x in joints_deg], speed=speed)
    robot.wait_idle(timeout=120)
    to_mode(robot, "JOG")


def moving_now(cap, to_arrays, ticks=75):
    """(the robot commands a joint speed in the newest `ticks` packets, enough of them were received)."""
    d = to_arrays(cap.packets[-ticks:])
    return bool(np.any(np.abs(d["j_sc"]) > V_EPS)), len(d["tick"]) >= ticks * 0.8


def wait_for(test, timeout):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if test():
            return True
        time.sleep(0.05)
    return False


def main():
    ap = argparse.ArgumentParser(description="86: the continuous Cartesian jog")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=29000)
    ap.add_argument("--go", action="store_true", help="actually move the tool")
    ap.add_argument("--speed", type=float, default=10.0, help="the jog speed, percent of <jog_tool_limits> (1-50)")
    ap.add_argument("--seconds", type=float, default=0.6, help="how long each jog of `lines` is held (0.2-3)")
    ap.add_argument("--axes", default="x,y,z,rz,tool:z,tool:rx", help="the jogs of `lines`: [tool:]axis, ...")
    ap.add_argument("--cases", default="refused,lines,slower,deadman")
    ap.add_argument("--slower-axis", default="z:1", help="the jog of `slower` and `deadman`: [tool:]axis:direction")
    ap.add_argument("--to-end", metavar="[FRAME:]AXIS:DIRECTION", help="the case `end`: held to the end of this line")
    ap.add_argument("--no-start-pose", action="store_true", help="jog from where the arm is, not from standby")
    ap.add_argument("--start-speed", type=float, default=10.0, help="the joint moves to the start pose (percent)")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()

    def named(text, with_sign):
        """'[tool:]axis[:direction]' -> (axis, sign, frame); ValueError when it is not one."""
        parts = [p.strip().lower() for p in text.split(":")]
        frame = "base"
        if parts[0] in cj.FRAMES:
            frame, parts = parts[0], parts[1:]
        if len(parts) != (2 if with_sign else 1) or parts[0] not in cj.AXES:
            raise ValueError(text)
        sign = int(parts[1]) if with_sign else 1
        if sign not in (1, -1):
            raise ValueError(text)
        return parts[0], sign, frame

    known = ("refused", "lines", "slower", "end", "deadman")
    cases = [c.strip() for c in args.cases.split(",") if c.strip()]
    try:
        axes = [named(a, False) for a in args.axes.split(",") if a.strip()]
        slower_jog = named(args.slower_axis, True)
        end_jog = named(args.to_end, True) if args.to_end else None
    except ValueError as exc:
        print(f"REFUSED: {exc} is no jog: [tool:]axis[:direction] with an axis of {', '.join(cj.AXES)} and a "
              f"direction of 1 or -1")
        return 2
    if (not 1.0 <= args.speed <= 50.0 or not 0.2 <= args.seconds <= 3.0 or any(c not in known for c in cases)
            or ("end" in cases and end_jog is None)):
        print("REFUSED: --speed 1-50, --seconds 0.2-3, --cases from " + ",".join(known) + " (`end` needs --to-end)")
        return 2
    if end_jog is not None and "end" not in cases:
        cases.append("end")
    cases = [c for c in known if c in cases]                    # always in this order: the dead-man last
    if not args.go:
        print("Nothing moved: add --go. The tool jogs around the standby pose (see this file's first lines for how "
              "far); check the sweep against the cell; someone at the E-stop.")
        return 2

    from robotclient import CommandRejected, RobotClient
    from _tracking_common import Capture, to_arrays
    from robotics.cart_jog_scout import WHY_WORDS
    fk, cfg, n = model()
    limits = cfg.get("jog_tool_limits") or {}
    tops = (float(limits.get("speed", 0.0)), float(limits.get("turning_speed", 0.0)))
    if not (tops[0] > 0.0 and tops[1] > 0.0):
        print(f"REFUSED: the robot XML's <jog_tool_limits> gives no top speed for both kinds of jog ({limits})")
        return 2
    lo = np.degrees(np.asarray(cfg["software_joint_limit_negative"], float))[:n]
    hi = np.degrees(np.asarray(cfg["software_joint_limit_positive"], float))[:n]
    interrupt_on_hangup()
    robot = RobotClient(sync=False)
    robot.connect(args.host, args.port)
    st = robot.get_status()
    if st.get("state") != "ENABLED" or st.get("homed") is not True or st.get("err"):
        print(f"REFUSED: the arm must be ENABLED, homed and error-free (state={st.get('state')} "
              f"homed={st.get('homed')} err={st.get('err')})")
        robot.disconnect()
        return 2
    mode_before = st.get("mode")
    recipe_before = robot.status().get("recipe") or "standard"
    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    os.makedirs(RAW_DIR, exist_ok=True)
    cap = Capture()
    robot.set_recipe("tracking")

    def top_of(axis, percent):
        return tops[axis.startswith("r")] * percent / 100.0

    def errors_now():
        status = robot.status()
        return [str(e) for e in (status.get("errors") or [])] if status.get("err") else []

    def record(name, start, hold):
        """One jog: `start()` sends it, `hold(marks)` runs while the tool moves and returns True when the stop is the
        robot's own (then no jog_stop is sent before the tool rests). -> (the rows from just before the jog to rest,
        the telemetry ticks marked)."""
        time.sleep(0.4)                                      # at rest, and its packets in
        tick0, n0, marks = cap.last_tick(), len(cap.packets), {}
        time.sleep(0.1)                                      # a few ticks at rest in front of the jog
        start()
        own_stop = hold(marks)
        if not own_stop:
            marks["stop"] = cap.last_tick()
        robot.jog_stop()                                     # after the robot's own stop: only tidying up
        rested = wait_for(lambda: moving_now(cap, to_arrays) == (False, True), 8.0)
        d = to_arrays(cap.packets[n0:])
        if tick0 is not None:
            keep = d["tick"] > tick0
            d = {key: value[keep] for key, value in d.items()}
        np.savez(os.path.join(RAW_DIR, f"{stamp}_{name.replace(' ', '_').replace(':', '')}.npz"),
                 **{key: d[key] for key in ("tick", "j_p", "j_pc", "j_s", "j_sc")})
        lost = int(d["tick"][-1] - d["tick"][0] + 1 - len(d["tick"])) if len(d["tick"]) else 0
        follow = np.degrees(np.abs(d["j_p"] - d["j_pc"]).max(axis=0)) if len(d["tick"]) else np.zeros(n)
        print(f"    {name}: {len(d['tick'])} packets" + (f" ({lost} LOST)" if lost else "") + ", the joints within "
              + " ".join(f"{x:.2f}" for x in follow) + " deg of the command" + ("" if rested else "; NOT at rest"))
        errors = errors_now()
        check(f"{name}: no error latched, still in JOG", not errors and robot.get_status().get("mode") == "JOG",
              f"{errors} mode={robot.get_status().get('mode')}")
        return d, marks

    def held_for(seconds):
        def hold(marks):
            time.sleep(seconds)
            return False
        return hold

    try:
        if args.no_start_pose:
            print("86: jogging from where the arm is (--no-start-pose)")
        else:
            print(f"86: to the standby pose {START_POSE_DEG} at {args.start_speed:g} %")
            go_to(robot, START_POSE_DEG, args.start_speed)
        home_deg = [float(x) for x in robot.get_joints()][:n]
        print(f"86: run {stamp}; cases {','.join(cases)}; speed {args.speed:g} % = {top_of('x', args.speed) * 1000:g} "
              f"mm/s, {math.degrees(top_of('rx', args.speed)):g} deg/s")

        if "refused" in cases:
            print("\nrefused")
            to_mode(robot, "IDLE")
            try:
                robot.jog_cartesian("z", 1, args.speed)
                answer = "accepted"
            except CommandRejected as exc:
                answer = f"{exc.code}: {exc.message}"
            check("refused: in IDLE the command is REJECTED and says which mode it needs",
                  answer.startswith("REJECTED") and "mode" in answer, answer)
            to_mode(robot, "JOG")
            n0 = len(cap.packets)
            answers = []
            for bad in (("w", 1, args.speed), ("z", 1, 150.0)):
                try:
                    robot.jog_cartesian(*bad)
                    answers.append("accepted")
                except CommandRejected as exc:
                    answers.append(str(exc.code))
            time.sleep(0.3)
            d = to_arrays(cap.packets[n0:])
            still = len(d["tick"]) > 20 and not np.any(np.abs(d["j_sc"]) > V_EPS)
            check("refused: in JOG an unknown axis and a speed over 100 are BAD_ARGS, and nothing moves",
                  answers == ["BAD_ARGS", "BAD_ARGS"] and still, f"{answers}, still {still}")
        to_mode(robot, "JOG")

        if "lines" in cases:
            print("\nlines")
            for axis, _, frame in axes:
                top = top_of(axis, args.speed)
                for sign in (1, -1):
                    name = f"{frame} {axis}{'+' if sign > 0 else '-'}"
                    d, marks = record(name, lambda a=axis, s=sign, f=frame: robot.jog_cartesian(a, s, args.speed, f),
                                      held_for(args.seconds))
                    results, _ = judge(name, d, fk, axis, sign, frame, top, marks.get("stop"),
                                       0.3 * top * args.seconds)
                    report(results)
            go_to(robot, home_deg, args.start_speed)

        if "slower" in cases:
            axis, sign, frame = slower_jog
            name = f"slower {frame} {axis}{'+' if sign > 0 else '-'}"
            fast, low = min(100.0, 2.0 * args.speed), 0.5 * args.speed
            print(f"\nslower: {fast:g} % lowered to {low:g} % while moving")

            def lowered(marks):
                time.sleep(0.5)
                marks["lower"] = cap.last_tick()
                robot.jog_cartesian(axis, sign, low, frame)
                time.sleep(0.9)
                return False

            d, marks = record(name, lambda: robot.jog_cartesian(axis, sign, fast, frame), lowered)
            results, num = judge(name, d, fk, axis, sign, frame, top_of(axis, fast), marks.get("stop"),
                                 0.3 * top_of(axis, fast) * 0.5)
            report(results)
            if num is not None and marks.get("lower") is not None and marks.get("stop") is not None:
                report(judge_slower(name, num, marks["lower"], marks["stop"], top_of(axis, low)))
            go_to(robot, home_deg, args.start_speed)

        if "end" in cases:
            axis, sign, frame = end_jog
            name = f"end {frame} {axis}{'+' if sign > 0 else '-'}"
            print(f"\nend: held to the end of the line {frame} {axis}{'+' if sign > 0 else '-'}")

            def to_the_end(marks):
                wait_for(lambda: moving_now(cap, to_arrays, 25)[0], 3.0)
                wait_for(lambda: moving_now(cap, to_arrays) == (False, True), 120.0)
                marks["why"] = shm_values("jog_line_setup", 4)
                marks["scout"] = shm_values("sc_line", 5)
                return True

            d, marks = record(name, lambda: robot.jog_cartesian(axis, sign, args.speed, frame), to_the_end)
            results, _ = judge(name, d, fk, axis, sign, frame, top_of(axis, args.speed), None, 0.0)
            report(results)
            if marks.get("why") is None:
                print("    why it stopped: not read (RTI's shared memory is not on this machine)")
            else:
                why = int(marks["why"][3])
                words = WHY_WORDS[why] if 0 < why < len(WHY_WORDS) else f"number {why}"
                check(f"{name}: the robot says why the tool stopped ({words})", 0 < why < len(WHY_WORDS))
                if why == 1 and marks.get("scout") is not None:
                    joint = int(marks["scout"][4])
                    at = [float(x) for x in robot.get_joints()][:n]
                    gap = min(at[joint - 1] - lo[joint - 1], hi[joint - 1] - at[joint - 1]) if 1 <= joint <= n else 99.0
                    check(f"{name}: joint {joint} stands {gap:.2f} deg from its soft limit (at most 0.5)",
                          -0.05 <= gap <= 0.5)
            go_to(robot, home_deg, args.start_speed)

        if "deadman" in cases:
            axis, sign, frame = slower_jog
            name = f"deadman {frame} {axis}{'+' if sign > 0 else '-'}"
            print(f"\ndeadman: kept alive for {ALIVE_S:g} s, then no more")

            def kept_alive(marks):
                end = time.monotonic() + ALIVE_S
                while time.monotonic() < end:
                    time.sleep(ALIVE_EVERY_S)
                    robot.jog_alive()
                marks["last_alive"] = cap.last_tick()
                wait_for(lambda: moving_now(cap, to_arrays) == (False, True), 6.0)
                return True

            def start():
                robot.jog_alive()                           # from the first one this connection's jog is watched
                robot.jog_cartesian(axis, sign, args.speed, frame)

            d, marks = record(name, start, kept_alive)
            results, num = judge(name, d, fk, axis, sign, frame, top_of(axis, args.speed), None,
                                 0.3 * top_of(axis, args.speed) * ALIVE_S)
            report(results)
            if num is not None and marks.get("last_alive") is not None:
                rest_tick = int(num["tick"][min(num["rest_from"], len(num["tick"]) - 1)])
                took = (rest_tick - int(marks["last_alive"])) * DT
                check(f"deadman: the robot stopped the jog by itself, at rest {took:.2f} s after the last keep-alive "
                      f"({DEADMAN_S[0]:g}-{DEADMAN_S[1]:g} s)", DEADMAN_S[0] <= took <= DEADMAN_S[1])
            go_to(robot, home_deg, args.start_speed)
    finally:
        try:
            robot.jog_stop()
        except Exception as exc:                            # noqa: BLE001
            print(f"!!! jog_stop failed at the end: {exc}")
        cap.stop()
        try:
            robot.set_recipe(recipe_before)
            if mode_before in ("IDLE", "JOG", "EXEC") and not errors_now():
                to_mode(robot, mode_before)
        except Exception as exc:                            # noqa: BLE001
            print(f"!!! could not put back the recipe / mode ({exc}): recipe was {recipe_before!r}, mode {mode_before!r}")
        robot.disconnect()
    print(f"\n86: {'ALL PASS' if not fails else f'{len(fails)} FAILED'}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
