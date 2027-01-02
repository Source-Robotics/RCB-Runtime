#!/usr/bin/env python3
"""87: straight-line moves at speed, on the arm or in the simulator (2026-12-31,
TODO/cartesian_step_jog_and_limits_plan.md B5).

A straight-line move keeps the TOOL under the robot XML's <exec_tool_limits> (PAR6: 250 mm/s, 150 deg/s), and the
planner can also hold it to a share of the joint speed limits (motion/trajectory_planner.py
CARTESIAN_MOVE_MAX_SPEED_SCALE: 20 % from the first hardware tests until 2027-01-01, 100 % = no cap since). This is
the arm test for straight-line moves at speed: straight lines and turns in place in several places of the
workspace, on a speed ladder that starts slow, judged on the robot's own telemetry (the `tracking` recipe) through
the arm's model.

Places (--places; each a start in JOINT angles and one relative move, so the test is the same on every run):
  side       300 mm sideways (+y)             reach      160 mm away from the base (+x)
  lift       160 mm up (+z)                   diagonal   277 mm across, away and up
  low_right  160 mm away from the base, low, on the arm's right
  turn_z / turn_x / turn_y   the tool turns in place by 90 / 90 / 40 deg about that base axis
Where the tool is at each start depends on the gripper: --plan prints it for the active one.

The ladder (--rungs, percent of `speed`, default 20,30,40,55,70,85,100): at each place every rung in turn, slowest
first. A rung above the planner's share is not run (it would repeat the rung at the share). Per rung:
  there, back  the move and its reverse. The tool moved what was asked (to the planner's own 0.2 mm / 0.5 deg);
               the COMMANDED tool on its line (the tool point within 0.1 mm, no other turn above 0.02 deg), never
               backwards, no faster than the tool limits, no joint faster than the rung's share of its speed limit;
               every joint within its tracking limit (the robot XML's <tracking_limit_deg>); the REAL tool within
               --max-off-mm / --max-off-deg of the line, no faster than 1.1 x the tool limits, at rest where the
               command ended; no error and no motion warning (tracking, overspeed, contact, collision, command jump,
               swing, hold oscillation).
  stop         the move again, stop() sent half way (not with --no-stop): at rest within 2 s, before the move's end,
               on its line all the way, never backwards, and holding there. The stopping distance and time are
               printed, not judged.
Tool speeds: the commanded one from the commanded joint speeds through the arm's model, the real one from the measured
joint angles over 12 ticks. Printed, not judged: the share of a move's ticks in which the position command stood still
(a slow path is commanded in steps: motion/ik_path.py keeps its last answer within 0.05 mm / 0.125 deg).
Softer ramps (--jerk, percent of the jerk limits, rising, default 100): every rung runs once per value, the softest
first, so the same line can be compared with different ramps (--jerk 10,25,100). 100 = a line as a program sends it.
The ladder ends at a place with the first rung that fails a check (at any ramp: the stiffer ramps of that rung are then
not run either), and the next place begins. The whole RUN ends, with no further move, when a Stop that is not this
script's ends a move, when the planner refuses a move, when a joint move does not run, when a robot error latches or
the arm leaves EXEC. What it found is left for you to read: the script never clears errors and never homes. Ctrl-C stops
the arm along its path and ends the run.

Before: the arm ENABLED, homed, error-free, no aborted program, the speed override at 100 %; nothing changed in the
planner since the executor started (the robot would plan with other code than this test reads); the robot's telemetry
arriving on this computer (refused otherwise, before any motion: as shipped the robot sends it to itself, so run this
on the robot). The script goes to the standby pose, FROM WHEREVER THE ARM IS, and to each start with joint moves at
--start-speed, each checked against the table only (the arm's lowest point at least 50 mm above the surface it stands
on), enters EXEC, and at the end puts back the mode, the telemetry recipe and the payload it found. THE SWEEP IS YOURS
TO CHECK against the cell: --plan prints, with no robot, the tool points of the straight-line moves, the arm's lowest
point and each rung's planned speed (not the joint moves' tool points). With a part in the gripper: --payload KG
(declared with set_payload for the run; put the part in the gripper first).

Without a robot (refused while the robot on the same computer is ENABLED: planning there can slow its control loop,
and with the arm disabled a LOOP_CRITICAL error may still latch and need a clear; a PC plans the same):
    .venv/bin/python api_tests/87_linear_speed.py --plan             # where the tool goes and how fast
    .venv/bin/python api_tests/87_linear_speed.py --plan-cap 1.0     # the same with the share at 100 % (a preview)
    .venv/bin/python api_tests/87_linear_speed.py --selftest         # the judging, on planned moves spoiled on purpose
In the simulator first:
    .venv/bin/python tools/sim_run.py --tests "01_mode --go,87_linear_speed --go"
On the arm, someone at the E-stop:
    cd ~/Desktop/RCB-Runtime && .venv/bin/python api_tests/87_linear_speed.py --go
Options: --places, --rungs, --jerk, --no-stop, --payload KG, --payload-com X,Y,Z (m, tool frame), --max-off-mm (2.5),
--max-off-deg (1), --start-speed (10), --host, --port. Every move's telemetry and a summary are saved in
temp_data/linear_speed/. Exit 0 = all passed, 1 = a check failed, 2 = refused / not run.
"""
import argparse
import importlib.util
import json
import math
import os
import socket
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
from _common import START_POSE_DEG, interrupt_on_hangup          # noqa: E402

# The tool's path from the telemetry (the arm's model, a tool along its line), as the Cartesian jog's test judges it
_spec = importlib.util.spec_from_file_location("cartesian_jog_86", os.path.join(HERE, "86_cartesian_jog.py"))
jog86 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(jog86)

DT = jog86.DT                   # RTI's tick: one telemetry packet
V_EPS = jog86.V_EPS             # rad/s: a commanded joint speed above this = moving
REST_TICKS = 25                 # ticks without a commanded joint speed = the move has ended
OFF_CMD_M = 1e-4                # the COMMANDED tool point's distance from its line (a turn: from its place)
OFF_CMD_RAD = math.radians(0.02)    # a commanded turn the move did not ask for
BACK = 5e-6                     # m or rad: a step back along the line larger than the telemetry's rounding
END_M, END_RAD = 2e-4, math.radians(0.5)        # the commanded tool ends this close to what was asked: the planner's
#                                                 own tolerance on a planned pose (motion/trajectory_planner.py; its
#                                                 plans end 0.02 mm and 0.03-0.08 deg short, 2026-12-31)
ARRIVE_M, ARRIVE_RAD = 5e-4, math.radians(0.15)     # the REAL tool rests this close to where the command ended (a
#                                                 turn: 0.1 deg until the first arm run read 0.12: J5's friction)
NOISE_V, NOISE_W = 2e-4, 5e-4   # m/s, rad/s: the rounding in a speed read from two ticks
CMD_OVER = 1.02                 # the commanded tool may read this much over a tool limit (toppra: about 2 %)
MEAS_OVER = 1.10                # ... and the real tool this much (it catches up after lagging)
SHARE_OVER = 0.02               # a joint's commanded speed may read this far over the rung's share of its limit
SPEED_WINDOW = 12               # ticks: the real tool's speed is read over this many (a whole number of steps of a
                                # position command that moves every 2nd, 3rd, 4th or 6th tick; see tool_twists)
MAX_OFF_MM, MAX_OFF_DEG = 2.5, 1.0   # the REAL tool's distance from its line and its other turn: --max-off-* (2 mm
#                                      until the first arm run read 2.03 and 2.07 in two turns: J5 breaking loose)
STATUS_WAIT_S = 1.0             # the robot's first status and telemetry packets arrive within this, or nothing moves
STOP_REST_S = 2.0               # at rest this long after stop() at the latest
SHORT_M, SHORT_RAD = 1e-3, math.radians(0.5)    # a stop "before the end": this much of the move is left
CLEARANCE_M = 0.050             # the arm's lowest point above the table over everything this test moves through
JOINT_MARGIN_DEG = 10.0         # --plan: every planned pose this far inside the joint limits
START_WAIT_S, MOVE_TIMEOUT_S = 5.0, 90.0
RUNGS = (20.0, 30.0, 40.0, 55.0, 70.0, 85.0, 100.0)
MOTION_WARNINGS = ("TRACKING", "OVERSPEED", "CONTACT", "COLLISION", "COMMAND_JUMP", "JOINT_SWING",
                   "HOLD_OSCILLATION", "SOFT_LIMIT", "OUT_OF_RANGE")
RAW_DIR = os.path.join(ROOT, "temp_data", "linear_speed")
# name, the start (joint angles, deg), "line" + the tool point's move along the base axes (mm) or "turn" + (the base
# axis, deg). Found on the robot's own planner 2026-12-31 (PAR6 with the MSG gripper, the standby pose's orientation):
# every one inside the reach with 40 mm to spare, 15 deg or more from a joint limit, the arm's lowest point 61 mm
# above the table.
PLACES = (
    ("side",      (-40.79, -75.93, 207.27, -33.42, -65.29, 224.43), "line", (0.0, 300.0, 0.0)),
    ("reach",     (0.0, -120.02, 150.64, 0.0, -40.65, 180.0),       "line", (160.0, 0.0, 0.0)),
    ("lift",      (0.0, -99.57, 141.97, 0.0, -11.54, 180.0),        "line", (0.0, 0.0, 160.0)),
    ("diagonal",  (-42.75, -98.61, 149.19, -53.65, -40.21, 256.78), "line", (70.0, 240.0, 110.0)),
    ("low_right", (-60.0, -114.43, 134.67, 0.0, -19.11, 180.0),     "line", (80.0, -138.56, 0.0)),
    ("turn_z",    (19.38, -89.25, 192.06, 44.78, -78.47, 115.61),   "turn", ("rz", 90.0)),
    ("turn_x",    (27.29, -98.49, 172.47, 58.5, -62.3, 159.34),     "turn", ("rx", 90.0)),
    ("turn_y",    (0.0, -114.86, 159.47, 0.0, -24.42, 180.0),       "turn", ("ry", 40.0)),
)
fails = []


def check(name, ok, detail=""):
    print(("  PASS  " if ok else "  FAIL  ") + name + (f"   [{detail}]" if detail and not ok else ""))
    if not ok:
        fails.append(name)
    return bool(ok)


def report(results):
    """Print every check of `results`; True when all passed."""
    passed = [check(name, ok, detail) for name, ok, detail in results]
    return all(passed)


# ------------------------------------------------------------------------------------------------ the moves
def asked_move(kind, what):
    """The six numbers of move_linear_rel_world (m, deg) of a place's move, and of the move back."""
    there = [0.0] * 6
    if kind == "line":
        there[:3] = [float(x) / 1000.0 for x in what]
    else:
        there[3 + "xyz".index(what[0][-1])] = float(what[1])
    return there, [-x for x in there]


def direction_of(kind, what, back=False):
    """A move's direction along the base axes (length 1), how far it goes (m; a turn: rad) and whether it is a turn."""
    sign = -1.0 if back else 1.0
    if kind == "line":
        vector = np.asarray(what, dtype=np.float64) / 1000.0
        length = float(np.linalg.norm(vector))
        return sign * vector / length, length, False
    unit = np.zeros(3)
    unit["xyz".index(what[0][-1])] = sign * (1.0 if what[1] >= 0 else -1.0)
    return unit, math.radians(abs(float(what[1]))), True


def limits_of(cfg, n):
    """What the judging compares with, from the robot's configuration: the tool's limits on straight-line moves
    (m/s, rad/s; 0 = none), each joint's EXEC speed limit (rad/s) and its tracking limit (deg)."""
    tool = cfg.get("exec_tool_limits") or {}
    return {"tool_v": float(tool.get("speed", 0.0)), "tool_w": float(tool.get("turning_speed", 0.0)),
            "joint_v": np.asarray(cfg["exec_velocity_limit"], dtype=np.float64)[:n],
            "track_deg": np.asarray(cfg["tracking_limit_deg"], dtype=np.float64)[:n]}


def planner_share():
    """The share of the joint speed limits the planner holds a straight-line move to (1.0 = none), from its code."""
    from motion.trajectory_planner import TrajectoryPlanner
    return float(TrajectoryPlanner.CARTESIAN_MOVE_MAX_SPEED_SCALE)


# ------------------------------------------------------------------------------------------------ the judging
def tool_twists(fk, joint_rows, speed_rows):
    """The tool point's speed (m/s) and the tool's turning speed (rad/s) per row that the joint SPEEDS give at the
    joint angles, through the arm's Jacobian. For the COMMANDED tool: on a slow path the planner's position command
    stands still for a tick or two and then steps (motion/ik_path.py keeps its last answer while the pose is within a
    quarter of its tolerances: 0.05 mm, 0.125 deg), so position differences read 0 or a multiple of the speed there;
    the commanded joint speeds are smooth."""
    n, joints = len(joint_rows), joint_rows.shape[1]
    lin, ang = np.zeros(n), np.zeros(n)
    for k in range(n):
        _, jacobian = fk(np.ascontiguousarray(joint_rows[k], dtype=np.float64))
        twist = jacobian[:, :joints] @ speed_rows[k]
        lin[k], ang[k] = float(np.linalg.norm(twist[:3])), float(np.linalg.norm(twist[3:]))
    return lin, ang


def steady(x):
    """`x` with every value replaced by the median of it and the four before it. Joint readings that arrive a tick or
    two late (the same angle twice, then a double step: seen in the simulator, a missed reply on the arm) put a spike
    of one or two ticks into the measured tool's place and speed; this removes it. A real excursion lasts longer."""
    out = x.copy()
    if len(x) > 4:
        out[4:] = np.median(np.stack([x[4:], x[3:-1], x[2:-2], x[1:-3], x[:-4]]), axis=0)
    return out


def tool_speeds(place, rotation, t, window):
    """The tool point's speed (m/s) and the tool's turning speed (rad/s) per row, each from the rows `window` apart."""
    n = len(t)
    lin, ang, vector = np.zeros(n), np.zeros(n), np.zeros(3)
    for k in range(window, n):
        dt = t[k] - t[k - window]
        if dt <= 0.0:
            continue
        lin[k] = float(np.linalg.norm(place[k] - place[k - window])) / dt
        jog86.cj.rotation_vector(np.ascontiguousarray(rotation[k] @ rotation[k - window].T), vector)
        ang[k] = float(np.linalg.norm(vector)) / dt
    return lin, ang


def path_numbers(d, fk, direction, turn):
    """What the tool did, row by row, from the robot's telemetry through the arm's model.

    -> t (s); s_c / off_c / other_c: the COMMANDED tool along its line, off it, and turned otherwise (m or rad, as
    86's along_line gives them); s_m / off_m / other_m: the MEASURED tool against the commanded start (off_m and
    other_m through steady()); v_c / w_c: the commanded tool point's speed (m/s) and turning speed (rad/s), from the
    commanded joint speeds; v_m / w_m: the measured ones, from the measured angles over SPEED_WINDOW ticks, through
    steady(); first / rest: the rows where the commanded motion begins and where it has ended; still: the share of the
    ticks in between whose position command did not change."""
    place_c, rot_c = jog86.tool_path(fk, d["j_pc"])
    place_m, rot_m = jog86.tool_path(fk, d["j_p"])
    s_c, off_c, other_c = jog86.along_line(place_c, rot_c, direction, turn)
    s_m, off_m, other_m = (x[1:] for x in jog86.along_line(np.vstack([place_c[:1], place_m]),
                                                            np.concatenate([rot_c[:1], rot_m]), direction, turn))
    off_m, other_m = steady(off_m), steady(other_m)
    t = (d["tick"] - d["tick"][0]) * DT
    v_c, w_c = tool_twists(fk, d["j_pc"], d["j_sc"])
    v_m, w_m = (steady(x) for x in tool_speeds(place_m, rot_m, t, SPEED_WINDOW))
    moving = np.nonzero(np.any(np.abs(d["j_sc"]) > V_EPS, axis=1))[0]
    first, rest = (int(moving[0]), int(moving[-1]) + 1) if len(moving) else (0, 0)
    step = np.abs(np.diff(d["j_pc"], axis=0)).max(axis=1)[first:max(rest - 1, first)]
    still = float(np.mean(step < 1e-12)) if len(step) else 0.0
    return {"t": t, "s_c": s_c, "off_c": off_c, "other_c": other_c, "s_m": s_m, "off_m": off_m, "other_m": other_m,
            "v_c": v_c, "w_c": w_c, "v_m": v_m, "w_m": w_m, "first": first, "rest": rest, "still": still}


def line_checks(name, d, num, turn, limits, max_off):
    """The checks every recorded move has, finished or stopped: the commanded tool on its line and never backwards,
    the joints within their tracking limits, the real tool within `max_off` (m, rad) of the line."""
    track = np.degrees(np.abs(d["j_p"] - d["j_pc"]).max(axis=0))
    what = "the tool point in place, the turn about its axis only" if turn else "the tool point on it, no other turn"
    return [
        (f"{name}: commanded on its line ({what}: within {OFF_CMD_M * 1e3:g} mm, {math.degrees(OFF_CMD_RAD):g} deg)",
         float(num["off_c"].max()) <= OFF_CMD_M and float(num["other_c"].max()) <= OFF_CMD_RAD,
         f"{num['off_c'].max() * 1e3:.3f} mm, {math.degrees(num['other_c'].max()):.3f} deg"),
        (f"{name}: never backwards", float(np.min(np.diff(num["s_c"]))) >= -BACK,
         f"a step of {np.min(np.diff(num['s_c'])):.2e}"),
        (f"{name}: every joint within its tracking limit ({' '.join(f'{x:g}' for x in limits['track_deg'])} deg)",
         bool(np.all(track < limits["track_deg"])), " ".join(f"{x:.2f}" for x in track) + " deg"),
        (f"{name}: the real tool on its line (within {max_off[0] * 1e3:g} mm, {math.degrees(max_off[1]):g} deg)",
         float(num["off_m"].max()) <= max_off[0] and float(num["other_m"].max()) <= max_off[1],
         f"{num['off_m'].max() * 1e3:.2f} mm, {math.degrees(num['other_m'].max()):.2f} deg"),
    ], track


def judge_move(name, d, fk, direction, length, turn, limits, rung, max_off):
    """A finished move's checks -> ([(name, passed, detail)], its numbers; None with too little telemetry).
    `rung`: the share of the joint speed limits the move was planned with, percent."""
    if len(d["tick"]) < 2 * REST_TICKS:
        return [(f"{name}: telemetry received", False, f"{len(d['tick'])} packets")], None
    num = path_numbers(d, fk, direction, turn)
    unit, show = ("deg", math.degrees) if turn else ("mm", lambda x: x * 1000.0)
    results, track = line_checks(name, d, num, turn, limits, max_off)
    top_v, top_w = float(num["v_c"].max()), float(num["w_c"].max())
    real_v, real_w = float(num["v_m"].max()), float(num["w_m"].max())
    tool_v, tool_w = limits["tool_v"], limits["tool_w"]

    def within(lin, ang, over):
        """The tool's speed and turning speed are within `over` x the tool limits (a limit of 0 = none)."""
        return (tool_v <= 0.0 or lin <= tool_v * over + NOISE_V) and (tool_w <= 0.0 or ang <= tool_w * over + NOISE_W)

    share = np.abs(d["j_sc"]).max(axis=0) / limits["joint_v"]
    end_m = float(np.mean(num["s_m"][-10:])) - float(num["s_c"][-1])
    results += [
        (f"{name}: the tool moved the asked {show(length):.1f} {unit} in the command (within "
         f"{show(END_RAD if turn else END_M):g} {unit})",
         abs(float(num["s_c"][-1]) - length) <= (END_RAD if turn else END_M), f"{show(num['s_c'][-1]):.3f} {unit}"),
        (f"{name}: commanded tool speed within the tool limits", within(top_v, top_w, CMD_OVER),
         f"{top_v * 1e3:.1f} mm/s, {math.degrees(top_w):.1f} deg/s"),
        (f"{name}: no joint commanded faster than {rung:g} % of its speed limit",
         float(share.max()) <= rung / 100.0 + SHARE_OVER,
         f"J{int(np.argmax(share)) + 1} at {share.max() * 100:.1f} %"),
        (f"{name}: real tool speed within {MEAS_OVER:g} x the tool limits", within(real_v, real_w, MEAS_OVER),
         f"{real_v * 1e3:.1f} mm/s, {math.degrees(real_w):.1f} deg/s"),
        (f"{name}: the real tool at rest where the command ended (within {show(ARRIVE_RAD if turn else ARRIVE_M):g} "
         f"{unit})",
         abs(end_m) <= (ARRIVE_RAD if turn else ARRIVE_M) and float(np.mean(num["off_m"][-10:])) <= ARRIVE_M,
         f"{show(end_m):.3f} {unit} from it, {np.mean(num['off_m'][-10:]) * 1e3:.3f} mm off the line"),
    ]
    span = d["tick"][max(num["rest"] - 1, 0)] - d["tick"][num["first"]]
    numbers = {"time_s": float(span * DT), "tool_mm_s": top_v * 1e3, "tool_deg_s": math.degrees(top_w),
               "real_mm_s": real_v * 1e3, "real_deg_s": math.degrees(real_w),
               "busiest_joint": int(np.argmax(share)) + 1, "joint_share_pct": float(share.max() * 100.0),
               "still_pct": 100.0 * num["still"],
               "tracking_deg": [float(x) for x in track], "off_mm": float(num["off_m"].max() * 1e3),
               "other_deg": float(math.degrees(num["other_m"].max())),
               "torque_nm": [float(x) for x in np.abs(d["j_t"]).max(axis=0)]}
    return results, numbers


def judge_stop(name, d, fk, direction, length, turn, limits, stop_tick, max_off):
    """A move stopped half way -> ([(name, passed, detail)], its numbers; None with too little telemetry).
    `stop_tick`: the newest telemetry tick when stop() was sent (the braking starts after it)."""
    if len(d["tick"]) < 2 * REST_TICKS or stop_tick is None:
        return [(f"{name}: telemetry received and the stop sent", False,
                 f"{len(d['tick'])} packets, stop at {stop_tick}")], None
    num = path_numbers(d, fk, direction, turn)
    unit, show = ("deg", math.degrees) if turn else ("mm", lambda x: x * 1000.0)
    results, track = line_checks(name, d, num, turn, limits, max_off)
    rest = min(num["rest"], len(d["tick"]) - 1)
    at_stop = min(int(np.searchsorted(d["tick"], stop_tick, side="right")), len(d["tick"]) - 1)
    took = float((d["tick"][rest] - stop_tick) * DT)
    resting = num["rest"] <= len(d["tick"]) - REST_TICKS
    left = length - float(num["s_c"][rest])
    speed = float((num["w_c"] if turn else num["v_c"])[at_stop])
    travel = float(num["s_c"][rest] - num["s_c"][at_stop])
    held = abs(float(np.mean(num["s_m"][-10:])) - float(num["s_c"][-1]))
    results += [
        (f"{name}: at rest within {STOP_REST_S:g} s of the stop", resting and 0.0 <= took <= STOP_REST_S,
         f"{took:.2f} s, at rest {resting}"),
        (f"{name}: stopped before the move's end", left >= (SHORT_RAD if turn else SHORT_M),
         f"{show(left):.2f} {unit} left"),
        (f"{name}: the real tool holds where the command stopped", held <= (ARRIVE_RAD if turn else ARRIVE_M),
         f"{show(held):.3f} {unit} away"),
    ]
    numbers = {"speed_at_stop": show(speed), "stop_distance": show(travel), "stop_time_s": took, "unit": unit,
               "tracking_deg": [float(x) for x in track], "off_mm": float(num["off_m"].max() * 1e3)}
    return results, numbers


# ------------------------------------------------------------------------------------------------ offline: the plan
def ramp_options(jerk):
    """The per-move setting for ramps of `jerk` percent: none at 100, where a line is sent as a program sends it."""
    return {} if jerk == 100.0 else {"jerk": jerk}


def plan_place(start_deg, kind, what, speeds, jerks=(100.0,)):
    """A place's moves on the robot's own planner, offline: from the standby pose a joint move to the start, then per
    entry of `speeds`, and per entry of `jerks` at it, the move there and back -> the plan
    (robotclient.DryRunRobotClient.plan_summary())."""
    from robotclient import DryRunRobotClient
    robot = DryRunRobotClient(START_POSE_DEG)
    robot.move_joints(*start_deg, speed=20)
    there, back = asked_move(kind, what)
    for speed in speeds:
        for jerk in jerks:
            robot.move_linear_rel_world(*there, angle_unit="deg", speed=speed, **ramp_options(jerk))
            robot.move_linear_rel_world(*back, angle_unit="deg", speed=speed, **ramp_options(jerk))
    return robot.plan_summary()


def planned_speed(segment, joint_v):
    """A planned move's time (s), the tool's top speed (m/s) and turning speed (rad/s), the busiest joint (1-based)
    and its share of its speed limit."""
    twist = np.asarray(segment.tcp_velocity, dtype=np.float64)
    share = np.abs(np.asarray(segment.joint_velocity_rad_s, dtype=np.float64)).max(axis=0) / joint_v
    return (float(segment.time_s[-1] - segment.time_s[0]), float(np.linalg.norm(twist[:, :3], axis=1).max()),
            float(np.linalg.norm(twist[:, 3:6], axis=1).max()), int(np.argmax(share)) + 1, float(share.max()))


def show_place(place, speeds, jerks, table, cfg, n, box):
    """--plan for one place: its tool points, clearances and each rung's planned speed; True when every check
    passed. `box` collects the tool points of the whole test."""
    from utility import table_check
    name, start, kind, what = place
    plan = plan_place(start, kind, what, speeds, jerks)
    if plan.errors:
        err = plan.errors[0]
        return check(f"{name}: the planner accepts the place", False, f"move {err.sequence}: {err.code}: {err.message}")
    lo = np.degrees(np.asarray(cfg["software_joint_limit_negative"], dtype=np.float64))[:n]
    hi = np.degrees(np.asarray(cfg["software_joint_limit_positive"], dtype=np.float64))[:n]
    joints = np.vstack([np.degrees(np.asarray(seg.joint_position_rad)) for seg in plan.segments])
    clear, _, link = table_check.sweep_clearance(table, joints[::3])
    room = np.minimum(joints - lo, hi - joints).min(axis=0)
    first = plan.segments[1]
    a, b = np.asarray(first.tcp_pose)[0, :3] * 1e3, np.asarray(first.tcp_pose)[-1, :3] * 1e3
    box.append(np.vstack([np.asarray(seg.tcp_pose)[:, :3] for seg in plan.segments[1:]]) * 1e3)
    _, length, turn = direction_of(kind, what)
    size = f"{math.degrees(length):g} deg about the base's {what[0][-1]}" if turn else f"{length * 1e3:.0f} mm"
    print(f"\n{name}: start joints {[float(x) for x in start]} deg")
    print(f"    the tool point from ({a[0]:.0f}, {a[1]:.0f}, {a[2]:.0f}) to ({b[0]:.0f}, {b[1]:.0f}, {b[2]:.0f}) mm: "
          f"{size}")
    joint_v = np.asarray(cfg["exec_velocity_limit"], dtype=np.float64)[:n]
    for k, (speed, jerk) in enumerate((speed, jerk) for speed in speeds for jerk in jerks):
        seconds, lin, ang, joint, share = planned_speed(plan.segments[1 + 2 * k], joint_v)
        print(f"    speed {speed:3g} %: {seconds:5.2f} s, the tool {lin * 1e3:4.0f} mm/s {math.degrees(ang):4.0f} "
              f"deg/s, J{joint} at {share * 100:3.0f} % of its speed limit"
              + (f", ramps of {jerk:g} % jerk" if jerk != 100.0 else ""))
    ok = check(f"{name}: the planner accepts every move", True)
    ok &= check(f"{name}: the arm's lowest point stays {CLEARANCE_M * 1e3:g} mm above the table "
                f"({clear * 1e3:.0f} mm, the {link})", clear >= CLEARANCE_M)
    ok &= check(f"{name}: every joint stays {JOINT_MARGIN_DEG:g} deg inside its limits (the nearest: J"
                f"{int(np.argmin(room)) + 1}, {room.min():.0f} deg)", float(room.min()) >= JOINT_MARGIN_DEG)
    return ok


def show_plan(places, rungs, jerks, share):
    """--plan: every place planned offline with the robot's own planner. Exit code 0 / 1."""
    from utility import table_check
    _, cfg, n = jog86.model()
    table = table_check.load_model()
    speeds = sorted({min(float(r), share * 100.0) for r in rungs})
    skipped = [r for r in rungs if r > share * 100.0 + 1e-9]
    print(f"87 --plan: the planner holds a straight-line move to {share * 100:g} % of the joint speed limits; the "
          f"tool limits are {cfg['exec_tool_limits']['speed'] * 1e3:g} mm/s and "
          f"{math.degrees(cfg['exec_tool_limits']['turning_speed']):g} deg/s; gripper {table['gripper']!r}.")
    if skipped:
        print(f"    The rungs {', '.join(f'{r:g}' for r in skipped)} % would run as {share * 100:g} %: not planned, "
              f"not run.")
    box = []
    for place in places:
        show_place(place, speeds, jerks, table, cfg, n, box)
    if box:
        points = np.vstack(box)
        low, high = points.min(axis=0), points.max(axis=0)
        print(f"\nThe straight-line moves keep the tool point inside x {low[0]:.0f}..{high[0]:.0f}, y {low[1]:.0f}.."
              f"{high[1]:.0f}, z {low[2]:.0f}..{high[2]:.0f} mm (the base's axes; the table is z = 0). The joint "
              f"moves, to the standby pose from wherever the arm is and between the places, are not in it.")
    print(f"\n87 --plan: {'ALL PASS' if not fails else f'{len(fails)} FAILED'}")
    return 1 if fails else 0


# ------------------------------------------------------------------------------------------------ offline: selftest
def rows_of(joints, speeds, lag=2, before=10, after=60):
    """Planned rows (joint angles and speeds per tick) as the telemetry would show them: at rest in front and behind,
    the measured joints `lag` ticks behind the commanded ones."""
    q = np.vstack([np.repeat(joints[:1], before, axis=0), joints, np.repeat(joints[-1:], after, axis=0)])
    v = np.vstack([np.zeros((before, joints.shape[1])), speeds, np.zeros((after, joints.shape[1]))])
    behind = np.clip(np.arange(len(q)) - lag, 0, None)
    return {"tick": np.arange(len(q), dtype=np.int64) + 1000, "j_pc": q, "j_p": q[behind].copy(), "j_sc": v,
            "j_s": v[behind].copy(), "j_t": np.zeros_like(q), "j_tc": np.zeros_like(q)}


def stopped_rows(joints, at, brake_ticks=60):
    """The planned rows up to `at`, then braked along the same path to rest in `brake_ticks` ticks (the playback
    slowing evenly), as rows_of's inputs: (joint angles, joint speeds)."""
    index, where = float(at), [float(k) for k in range(at + 1)]
    for k in range(brake_ticks):
        index += 1.0 - (k + 1) / brake_ticks
        where.append(min(index, len(joints) - 1.0))
    where = np.asarray(where)
    low = np.floor(where).astype(int)
    high = np.minimum(low + 1, len(joints) - 1)
    q = joints[low] + (where - low)[:, None] * (joints[high] - joints[low])
    v = np.vstack([np.zeros((1, q.shape[1])), np.diff(q, axis=0) / DT])
    v[-1] = 0.0
    return q, v


def expect(label, results, *phrases):
    """One self-test line: with no phrase every check of `results` passed; else each phrase names a failed check."""
    failed = {name.split(": ", 1)[1]: detail for name, ok, detail in results if not ok}
    ok = (not failed) if not phrases else all(any(p in f for f in failed) for p in phrases)
    check(f"selftest: {label}", ok,
          "failed: " + ("; ".join(f"{name} ({detail})" for name, detail in sorted(failed.items())) or "nothing"))


def selftest():
    """The judging on moves planned by the robot's own planner, as they are and spoiled on purpose; no robot."""
    fk, cfg, n = jog86.model()
    limits = limits_of(cfg, n)
    rung = 100.0 * planner_share()
    max_off = (MAX_OFF_MM / 1000.0, math.radians(MAX_OFF_DEG))
    made = {}
    for name in ("side", "turn_x"):
        _, start, kind, what = next(p for p in PLACES if p[0] == name)
        plan = plan_place(start, kind, what, [100.0])
        seg = plan.segments[1] if not plan.errors else None
        check(f"selftest: the planner accepts the place {name}", seg is not None,
              "" if seg is not None else plan.errors[0].message)
        if seg is None:
            return 1
        made[name] = (np.asarray(seg.joint_position_rad, dtype=np.float64),
                      np.asarray(seg.joint_velocity_rad_s, dtype=np.float64), direction_of(kind, what))
    q, v, (direction, length, turn) = made["side"]

    def judged(d, **change):
        args = {"limits": limits, "rung": rung}
        args.update(change)
        return judge_move("side", d, fk, direction, length, turn, args["limits"], args["rung"], max_off)[0]

    good = rows_of(q, v)
    expect("a planned line passes every check", judged(good))
    _, start, kind, what = next(p for p in PLACES if p[0] == "side")
    plan = plan_place(start, kind, what, [100.0], [10.0, 100.0])
    check("selftest: the planner accepts softer ramps", not plan.errors,
          "" if not plan.errors else plan.errors[0].message)
    if plan.errors:
        return 1
    soft, full = (rows_of(*(np.asarray(part, dtype=np.float64) for part in
                            (seg.joint_position_rad, seg.joint_velocity_rad_s)))
                  for seg in (plan.segments[1], plan.segments[3]))
    expect("a line with softer ramps passes every check", judged(soft))
    peak = [float(np.abs(np.diff(d["j_sc"], axis=0)).max()) for d in (soft, full)]
    check("selftest: --jerk 10 softens the ramps (less acceleration, a longer move), --jerk 100 is the plain line",
          peak[0] < 0.7 * peak[1] and len(soft["tick"]) > len(full["tick"])
          and abs(len(full["tick"]) - len(good["tick"])) <= 2,
          f"{peak[0] / DT:.2f} / {peak[1] / DT:.2f} rad/s2, {len(soft['tick'])} / {len(full['tick'])} rows")
    tq, tv, (t_dir, t_len, t_turn) = made["turn_x"]
    expect("a planned turn passes every check",
           judge_move("turn_x", rows_of(tq, tv), fk, t_dir, t_len, t_turn, limits, rung, max_off)[0])
    plain = judge_move("turn_x", rows_of(tq, tv), fk, t_dir, t_len, t_turn, limits, rung, max_off)[1]
    held = np.repeat(tq[::2], 2, axis=0)[:len(tq)]              # the position command moves every 2nd tick only
    held[-1] = tq[-1]
    results, stepped = judge_move("turn_x", rows_of(held, tv), fk, t_dir, t_len, t_turn, limits, rung, max_off)
    expect("a position command that moves every 2nd tick passes every check", results)
    check("selftest: its speeds read as the smooth command's, and the standing ticks are counted",
          abs(stepped["tool_deg_s"] - plain["tool_deg_s"]) <= 0.02 * plain["tool_deg_s"]
          and stepped["real_deg_s"] <= 1.05 * plain["tool_deg_s"] and 40.0 <= stepped["still_pct"] <= 60.0,
          f"{stepped['tool_deg_s']:.1f} / {stepped['real_deg_s']:.1f} deg/s against {plain['tool_deg_s']:.1f}, "
          f"{stepped['still_pct']:.0f} % standing")
    late, k = dict(good, j_p=good["j_p"].copy()), len(good["j_p"]) // 2
    late["j_p"][k, 1:3] = good["j_p"][k - 1, 1:3]               # J2 and J3 read a tick late,
    late["j_p"][k + 1, 2] = good["j_p"][k, 2]                   # J3 for one tick more (as the simulator showed)
    results, once = judge_move("side", late, fk, direction, length, turn, limits, rung, max_off)
    expect("joint readings a tick or two late pass every check", results)
    check("selftest: they do not show in the real tool's speed or its distance from the line",
          once["real_mm_s"] <= 1.03 * once["tool_mm_s"] and once["off_mm"] <= 0.1,
          f"{once['real_mm_s']:.1f} mm/s real, {once['tool_mm_s']:.1f} commanded, {once['off_mm']:.3f} mm off")
    bump = np.zeros(len(good["tick"]))
    middle = slice(len(bump) // 3, 2 * len(bump) // 3)
    bump[middle] = np.hanning(middle.stop - middle.start)
    bent = dict(good, j_p=good["j_p"] + np.outer(bump, [0, 0, math.radians(1.0), 0, 0, 0]))   # J3: across the line
    expect("the real tool pushed off its line is caught", judged(bent), "the real tool on its line")
    behind = dict(good, j_p=good["j_p"] + np.outer(bump, [0, math.radians(2.5), 0, 0, 0, 0]))
    expect("a joint further behind than its tracking limit is caught", judged(behind), "tracking limit")
    slow_tool = dict(limits, tool_v=0.5 * limits["tool_v"] * planner_share())
    expect("a tool faster than its limit is caught", judged(good, limits=slow_tool), "commanded tool speed")
    expect("a joint faster than the rung's share is caught", judged(good, rung=rung / 4.0), "no joint commanded faster")
    cut = 10 + (2 * len(q)) // 3
    short = {key: np.vstack([value[:cut], np.repeat(value[cut - 1:cut], 60, axis=0)]) if value.ndim == 2 else value
             for key, value in good.items()}
    short["tick"] = np.arange(len(short["j_pc"]), dtype=np.int64) + 1000
    short["j_sc"][cut:] = 0.0
    expect("a move that ends short is caught", judged(short), "the tool moved the asked")
    back = dict(good, j_pc=good["j_pc"].copy())
    half = 10 + len(q) // 2
    back["j_pc"][half:half + 5] = back["j_pc"][half - 5:half][::-1]
    expect("a step backwards is caught", judged(back), "never backwards")
    expect("too little telemetry is caught", judged({key: value[:20] for key, value in good.items()}),
           "telemetry received")

    sq, sv = stopped_rows(q, len(q) // 2)
    stopped = rows_of(sq, sv)
    stop_tick = int(stopped["tick"][10 + len(q) // 2])
    results, numbers = judge_stop("side stop", stopped, fk, direction, length, turn, limits, stop_tick, max_off)
    expect("a stop half way passes every check", results)
    check("selftest: the stop's distance and time are measured",
          numbers is not None and numbers["stop_distance"] > 0.0 and 0.0 < numbers["stop_time_s"] < 1.0,
          str(numbers))
    after = judge_stop("side stop", good, fk, direction, length, turn, limits, int(good["tick"][-70]), max_off)[0]
    expect("a stop sent after the move's end is caught", after, "stopped before the move's end")
    never = judge_stop("side stop", stopped, fk, direction, length, turn, limits, int(stopped["tick"][0]) - 2000,
                       max_off)[0]
    expect("a stop that takes too long is caught", never, "at rest within")
    print(f"\n87 selftest: {'ALL PASS' if not fails else f'{len(fails)} FAILED'}")
    return 1 if fails else 0


# ------------------------------------------------------------------------------------------------ on the robot
def planner_changed_since_start(host):
    """A refusal when the planner's files changed after the executor on this machine started (the robot plans with the
    code it loaded, this test reads the files), else None. Not checked for a robot on another host."""
    if host not in ("127.0.0.1", "localhost"):
        return None
    import psutil
    started = [p.info["create_time"] for p in psutil.process_iter(["cmdline", "create_time"])
               if any("command_executor.py" in part for part in (p.info["cmdline"] or []))]
    for name in ("trajectory_planner.py", "cartesian_paths.py", "ik_path.py"):
        if started and os.path.getmtime(os.path.join(ROOT, "motion", name)) > min(started):
            return (f"REFUSED: motion/{name} changed after the executor started: restart the executor "
                    "(tools/restart_gui_and_executor.sh) so the robot plans with the code this test reads")
    return None


def new_keys(robot, known):
    """The robot's error and warning keys that were not there when the run began."""
    return {str(e) for e in (robot.status().get("errors") or [])} - known


def progress(run, origin, direction, turn):
    """How far along its move the COMMANDED tool is now (m; a turn: rad), from the newest telemetry packet; None
    when that packet cannot be read."""
    from robotclient.rti_client import parse_state_packet
    try:
        row = parse_state_packet(run["cap"].packets[-1])
        q = np.ascontiguousarray(np.resize(np.asarray(row["j_pc"], dtype=np.float64), run["n"]))
    except Exception:                                           # noqa: BLE001
        return None
    pose, _ = run["fk"](q)
    if turn:
        jog86.cj.rotation_vector(np.ascontiguousarray(pose[:3, :3] @ origin[:3, :3].T), run["vector"])
        return float(run["vector"] @ direction)
    return float((pose[:3, 3] - origin[:3, 3]) @ direction)


def record(run, name, send, half_way=None):
    """One move, from just before it to rest: `send()` queues it; with `half_way` (a test called while the tool
    moves) stop() is sent the first time it is true. -> (the telemetry rows, the new error / warning keys seen, the
    newest telemetry tick when stop() was sent or None, the failures the robot reported)."""
    robot, cap = run["robot"], run["cap"]
    time.sleep(0.4)                                             # at rest, and its packets in
    tick0, n0 = cap.last_tick(), len(cap.packets)
    time.sleep(0.1)                                             # a few ticks at rest in front of the move
    seen, stop_tick, started = set(), None, False
    send()
    sent = time.monotonic()
    while time.monotonic() - sent < MOVE_TIMEOUT_S:
        seen |= new_keys(robot, run["known"])
        moving, enough = jog86.moving_now(cap, run["to_arrays"], REST_TICKS)
        started = started or moving
        if started and half_way is not None and stop_tick is None and half_way():
            stop_tick = cap.last_tick()
            robot.stop(wait=True)                               # brakes along the path, holds in EXEC
        if (started and not moving and enough) or (not started and time.monotonic() - sent > START_WAIT_S):
            break
        time.sleep(0.02)
    failures = [f for f in robot.wait_idle(timeout=30, raise_on_error=False)
                if not (half_way is not None and str(f.get("code")) == "STOPPED")]
    time.sleep(0.3)                                             # the arm settles; its packets in
    seen |= new_keys(robot, run["known"])
    d = run["to_arrays"](cap.packets[n0:])
    if tick0 is not None:
        keep = d["tick"] > tick0
        d = {key: value[keep] for key, value in d.items()}
    np.savez(os.path.join(RAW_DIR, f"{run['stamp']}_{name.replace(' ', '_').replace('%', 'pct')}.npz"),
             **{key: d[key] for key in ("tick", "j_p", "j_pc", "j_s", "j_sc", "j_t", "j_tc")})
    return d, seen, stop_tick, failures


def robot_checks(run, name, seen, failures):
    """The checks on what the robot itself said about a move: it ran, no error latched, still in EXEC, no motion
    warning. Other new warnings are printed, not judged."""
    status = run["robot"].status()                              # the pushed one: get_status() has no err / errors
    motion = sorted(k for k in seen if any(word in k for word in MOTION_WARNINGS))
    other = sorted(seen - set(motion))
    if other:
        print(f"    {name}: other new warnings, not judged: {', '.join(other)}")
    return [
        (f"{name}: the robot ran the move", not failures,
         "; ".join(f"{f.get('code')}: {str(f.get('message'))[:120]}" for f in failures)),
        (f"{name}: no error latched, still in EXEC", not status.get("err") and status.get("mode") == "EXEC",
         f"err={status.get('err')} mode={status.get('mode')} {status.get('errors')}"),
        (f"{name}: no motion warning", not motion, ", ".join(motion)),
    ]


def clear_of_table(run, target_deg, what):
    """True when the joint move from where the arm is to `target_deg` keeps the arm's lowest point CLEARANCE_M above
    the table; else a FAIL line (the move is then not made)."""
    from utility import table_check
    here = [float(x) for x in run["robot"].get_joints()][:run["n"]]
    clear, _, link = table_check.sweep_clearance(run["table"], table_check.line_sweep(here, list(target_deg)))
    return check(f"{what}: the joint move there keeps the arm {CLEARANCE_M * 1e3:g} mm above the table "
                 f"({clear * 1e3:.0f} mm, the {link})", clear >= CLEARANCE_M)


def joint_move(run, target_deg, what):
    """A joint move at --start-speed after the table check; False when it was refused or failed."""
    if not clear_of_table(run, target_deg, what):
        return False
    run["robot"].move_joints(*[float(x) for x in target_deg], speed=run["args"].start_speed)
    failures = run["robot"].wait_idle(timeout=120, raise_on_error=False)
    return check(f"{what}: the joint move there ran", not failures,
                 "; ".join(f"{f.get('code')}: {str(f.get('message'))[:120]}" for f in failures))


def run_rung(run, place, rung, jerk):
    """One rung at one place with ramps of `jerk` percent: there, back and (unless --no-stop) the stop -> (every check
    passed, its numbers)."""
    name, start, kind, what = place
    robot, limits, max_off = run["robot"], run["limits"], run["max_off"]
    there, back = asked_move(kind, what)
    numbers, passed = {}, True
    rung_name = f"{name} {rung:g}%" + (f" jerk {jerk:g}" if jerk != 100.0 else "")
    for label, move, reverse in (("there", there, False), ("back", back, True)):
        direction, length, turn = direction_of(kind, what, back=reverse)
        tag = f"{rung_name} {label}"
        d, seen, _, failures = record(run, tag, lambda m=move: robot.move_linear_rel_world(
            *m, angle_unit="deg", speed=rung, **ramp_options(jerk)))
        note_stop(run, failures)
        results, num = judge_move(tag, d, run["fk"], direction, length, turn, limits, rung, max_off)
        passed &= report(results + robot_checks(run, tag, seen, failures))
        numbers[label] = num
        if num is not None:
            print(f"    {tag}: {num['time_s']:.2f} s, the tool {num['tool_mm_s']:.0f} mm/s {num['tool_deg_s']:.0f} "
                  f"deg/s (real {num['real_mm_s']:.0f} / {num['real_deg_s']:.0f}), the joints within "
                  + " ".join(f"{x:.2f}" for x in num["tracking_deg"]) + f" deg, the real tool {num['off_mm']:.2f} mm "
                  f"off its line" + (f"; the position command stood still in {num['still_pct']:.0f} % of the ticks"
                                     if num["still_pct"] >= 5.0 else ""))
        if not passed:
            return False, numbers
    if run["args"].no_stop:
        return passed, numbers
    direction, length, turn = direction_of(kind, what)
    origin, _ = run["fk"](np.radians(np.asarray(robot.get_joints(), dtype=np.float64)[:run["n"]]))
    tag = f"{rung_name} stop"

    def half_way():
        s = progress(run, origin, direction, turn)
        return s is not None and s >= 0.5 * length

    d, seen, stop_tick, failures = record(run, tag, lambda: robot.move_linear_rel_world(
        *there, angle_unit="deg", speed=rung, **ramp_options(jerk)), half_way)
    note_stop(run, failures, half_way=True, stop_tick=stop_tick)
    results, num = judge_stop(tag, d, run["fk"], direction, length, turn, limits, stop_tick, max_off)
    passed &= report(results + robot_checks(run, tag, seen, failures))
    numbers["stop"] = num
    if num is not None:
        print(f"    {tag}: from {num['speed_at_stop']:.0f} {num['unit']}/s at rest in {num['stop_distance']:.1f} "
              f"{num['unit']} and {num['stop_time_s']:.2f} s")
    return to_start(run, start, f"{name}: back to its start") and passed, numbers


def run_place(run, place, rungs):
    """One place's ladder. run["summary"] gets every rung's numbers, run["best"] the highest rung that passed (0 =
    none)."""
    name, start = place[0], place[1]
    run["best"][name] = 0.0
    print(f"\n{name}")
    if not to_start(run, start, f"{name}: to its start"):
        return
    for rung in rungs:
        for jerk in run["args"].jerk:
            passed, numbers = run_rung(run, place, rung, jerk)
            key = f"{rung:g}" + (f" jerk {jerk:g}" if jerk != 100.0 else "")
            run["summary"].setdefault(name, {})[key] = dict(numbers, passed=bool(passed))
            if not passed:
                print(f"    {name}: the ladder ends here at this place ({rung:g} %"
                      + (f" with ramps of {jerk:g} % jerk" if run["args"].jerk != [100.0] else "")
                      + " failed a check)")
                return
        run["best"][name] = rung


def start_refusal(robot, share, rungs, host):
    """Why the run cannot start (a text), or None."""
    until = time.monotonic() + STATUS_WAIT_S
    while not robot.status().get("mode") and time.monotonic() < until:      # empty until the first status is in
        time.sleep(0.05)
    status = robot.status()
    if status.get("err"):
        return f"REFUSED: the robot reports an error: {status.get('errors')}"
    if status.get("motion_aborted"):
        return f"REFUSED: the last program was aborted ({status['motion_aborted'].get('message')}): clear errors first"
    if status.get("state") != "ENABLED" or status.get("homed") is not True:
        return (f"REFUSED: the arm must be ENABLED, homed and error-free (state={status.get('state')} "
                f"homed={status.get('homed')})")
    override = status.get("speed_override")
    if override is not None and abs(float(override) - 100.0) > 1e-6:
        return f"REFUSED: the speed override is {override} %: set it to 100 first (set_speed_override(100))"
    if not rungs:
        return f"REFUSED: no rung of --rungs is at or under the planner's share ({share * 100:g} %)"
    return planner_changed_since_start(host)


def telemetry_arrives(cap):
    """True as soon as a packet of the tracking recipe is in; after STATUS_WAIT_S without one the refusal is printed
    and it is False."""
    until = time.monotonic() + STATUS_WAIT_S
    while time.monotonic() < until:
        if cap.last_tick() is not None:
            return True
        time.sleep(0.05)
    print("REFUSED: no telemetry with the tracking fields arrives on this computer's UDP port 30003. As shipped the "
          "robot sends it to itself: run this on the robot, with no other program subscribed to it. Nothing moved.")
    return False


def note_stop(run, failures, half_way=False, stop_tick=None):
    """After a recorded move: a Stop that is not this script's ends the run (it latches nothing: only the failed move
    tells). `half_way`: the move this script stops itself, at `stop_tick` (None: it ended before that)."""
    if half_way and stop_tick is None:
        run["ended"] = "a move ended before this script's stop half way was sent (somebody else's Stop?)"
    elif not half_way and any(str(f.get("code")) == "STOPPED" for f in failures):
        run["ended"] = "a Stop that is not this script's ended a move"


def must_end(run):
    """True when no further move may be sent; the reason is printed and kept in run["ended"]."""
    if run["ended"] is None:
        status = run["robot"].status()
        aborted = status.get("motion_aborted")
        if status.get("err"):
            run["ended"] = f"the robot reports an error: {status.get('errors')}"
        elif aborted:
            run["ended"] = f"the robot refused or aborted a move: {aborted.get('code')}: {aborted.get('message')}"
        elif status.get("mode") != "EXEC":
            run["ended"] = f"the robot left EXEC (it is in {status.get('mode')})"
    if run["ended"] is not None and not run["told"]:
        run["told"] = True
        print(f"\n{run['test']}: the run ends here, nothing more is moved: {run['ended']}")
    return run["ended"] is not None


def to_start(run, target_deg, what):
    """joint_move, when the run may go on; when it does not run (refused, failed, somebody's Stop) the run ends."""
    if must_end(run):
        return False
    if joint_move(run, target_deg, what):
        return True
    run["ended"] = f"a joint move did not run to its end ({what})"
    return False


def put_back(run, moving, mode, recipe, payload=None):
    """The end of a run: with `moving` the arm is stopped first (along its path, holding; a plain mode change would
    abort the program instead), then the recipe, the payload (mass, centre of mass; None: this run declared none) and
    the mode as they were. Nothing is cleared."""
    robot = run["robot"]

    def attempt(what, action):
        try:
            action()
        except Exception as exc:                                # noqa: BLE001
            print(f"!!! could not {what} ({exc})")

    err = bool(robot.status().get("err"))
    if moving and not err:
        attempt("stop the arm: use the E-stop if it still moves", lambda: robot.stop(wait=True))
    run["cap"].stop()
    attempt(f"put back the telemetry recipe {recipe!r}", lambda: robot.set_recipe(recipe))
    if payload is not None:
        attempt(f"put back the payload {payload!r}", lambda: robot.set_payload(*payload))
    if mode in ("IDLE", "JOG", "EXEC") and not err:
        attempt(f"put back the mode {mode!r}", lambda: jog86.to_mode(robot, mode))
    attempt("disconnect", robot.disconnect)


def run_live(args, places, rungs):
    """--go: the ladder on the robot. Exit code 0 / 1 / 2."""
    from robotclient import RobotClient
    from robotclient.exceptions import RobotError
    from _tracking_common import Capture, to_arrays
    from utility import table_check
    fk, cfg, n = jog86.model()
    share = planner_share()
    run_rungs = [r for r in rungs if r <= share * 100.0 + 1e-9]
    interrupt_on_hangup()
    robot = RobotClient(sync=False)
    robot.connect(args.host, args.port)
    refusal = start_refusal(robot, share, run_rungs, args.host)
    if refusal or n != len(START_POSE_DEG):
        print(refusal or f"REFUSED: this test's places are for a {len(START_POSE_DEG)}-joint arm (this one has {n})")
        robot.disconnect()
        return 2
    before = robot.status()
    mode_before, recipe_before = before.get("mode"), before.get("recipe") or "standard"
    declared = before.get("payload") or {}
    payload_before = (float(declared.get("mass", 0.0)), tuple(declared.get("com") or (0, 0, 0)))
    os.makedirs(RAW_DIR, exist_ok=True)
    run = {"robot": robot, "cap": Capture(), "to_arrays": to_arrays, "fk": fk, "n": n, "args": args,
           "limits": limits_of(cfg, n), "max_off": (args.max_off_mm / 1000.0, math.radians(args.max_off_deg)),
           "table": table_check.load_model(), "vector": np.zeros(3), "summary": {}, "best": {},
           "test": "87", "ended": None, "told": False, "stamp": time.strftime("%Y%m%d_%H%M%S", time.gmtime()),
           "known": {str(e) for e in (before.get("errors") or [])}}
    robot.set_recipe("tracking")
    if not telemetry_arrives(run["cap"]):
        put_back(run, False, None, recipe_before)
        return 2
    skipped = [r for r in rungs if r not in run_rungs]
    print(f"87: run {run['stamp']}; places {', '.join(p[0] for p in places)}; rungs "
          f"{', '.join(f'{r:g}' for r in run_rungs)} %; the tool limits {run['limits']['tool_v'] * 1e3:g} mm/s, "
          f"{math.degrees(run['limits']['tool_w']):g} deg/s; payload "
          f"{args.payload if args.payload is not None else payload_before[0]} kg"
          + (f"; each rung with ramps of {', '.join(f'{j:g}' for j in args.jerk)} % jerk"
             if args.jerk != [100.0] else ""))
    if skipped:
        print(f"    NOT RUN: the rungs {', '.join(f'{r:g}' for r in skipped)} %: the planner holds a straight-line "
              f"move to {share * 100:g} % of the joint speed limits, so they would repeat that rung")
    moving = True
    try:
        if args.payload is not None:
            robot.set_payload(args.payload, args.payload_com)
        jog86.to_mode(robot, "EXEC")
        to_start(run, START_POSE_DEG, "the standby pose")
        for place in places:
            if must_end(run):
                break
            run_place(run, place, run_rungs)
        to_start(run, START_POSE_DEG, "the standby pose, at the end")
        moving = False
    except KeyboardInterrupt:
        run["ended"] = "interrupted"
    except RobotError as exc:
        run["ended"] = f"{type(exc).__name__}: {exc}"
    finally:
        put_back(run, moving, mode_before, recipe_before, payload_before if args.payload is not None else None)
    if run["ended"] is not None:
        must_end(run)                                           # says why, if it was not said yet
    check("the run went through to its end", run["ended"] is None, run["ended"] or "")
    with open(os.path.join(RAW_DIR, f"{run['stamp']}_summary.json"), "w", encoding="utf-8") as fh:
        json.dump({"run": run["stamp"], "planner_share": share, "rungs": run_rungs, "jerk": args.jerk,
                   "payload_kg": args.payload,
                   "highest_rung_passed": run["best"], "ended": run["ended"], "places": run["summary"],
                   "failed": fails}, fh, indent=1)
    print("\nThe highest rung that passed"
          + (f" with every ramp asked for ({', '.join(f'{j:g}' for j in args.jerk)} % jerk)"
             if args.jerk != [100.0] else "") + ", per place: "
          + ", ".join(f"{name} {rung:g} %" for name, rung in run["best"].items()))
    print(f"87: {'ALL PASS' if not fails else f'{len(fails)} FAILED'} (temp_data/linear_speed/{run['stamp']}_*)")
    return 1 if fails else 0


def parse_args():
    ap = argparse.ArgumentParser(description="87: straight-line moves at speed")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=29000)
    ap.add_argument("--go", action="store_true", help="actually move the arm")
    ap.add_argument("--plan", action="store_true", help="no robot: where the tool goes, the clearances, the speeds")
    ap.add_argument("--plan-cap", type=float, metavar="SHARE",
                    help="--plan with the planner's share set to this (0-1) in this process only: a preview")
    ap.add_argument("--selftest", action="store_true", help="no robot: the judging on planned moves")
    ap.add_argument("--places", default=",".join(p[0] for p in PLACES))
    ap.add_argument("--rungs", default=",".join(f"{r:g}" for r in RUNGS), help="percent of `speed`, rising")
    ap.add_argument("--jerk", default="100", help="ramps to run every rung with, percent of the jerk limits, rising")
    ap.add_argument("--no-stop", action="store_true", help="leave out each rung's stop half way")
    ap.add_argument("--payload", type=float, metavar="KG", help="declare this part for the run (set_payload)")
    ap.add_argument("--payload-com", default="0,0,0", metavar="X,Y,Z", help="the part's centre of mass, m, tool frame")
    ap.add_argument("--max-off-mm", type=float, default=MAX_OFF_MM, help="the real tool's distance from its line")
    ap.add_argument("--max-off-deg", type=float, default=MAX_OFF_DEG, help="the real tool's turn the move did not ask")
    ap.add_argument("--start-speed", type=float, default=10.0, help="the joint moves between the places (percent)")
    return ap.parse_args()


def local_robot_state(timeout=1.0):
    """'ENABLED' / 'DISABLED' from an executor on THIS computer, or None when none answers (a PC: no robot to slow)."""
    try:
        with socket.create_connection(("127.0.0.1", 29000), timeout=timeout) as link:
            link.settimeout(timeout)
            link.sendall((json.dumps({"id": "87", "cmd": "get_status"}) + "\n").encode())
            buf = b""
            while b"\n" not in buf:
                chunk = link.recv(65536)
                if not chunk:
                    break
                buf += chunk
            reply = json.loads(buf.partition(b"\n")[0].decode())
            data = reply.get("data", reply)
            return data.get("state") or data.get("robot_state")
    except (OSError, ValueError):
        return None


def run_offline(args, places, rungs):
    """--selftest / --plan / --plan-cap: no robot is commanded, but planning is work. On the robot's own computer it
    can slow the control loop (planning is memory traffic, as a test run is), so it is refused
    while that robot is ENABLED, and it runs niced."""
    state = local_robot_state()
    if state == "ENABLED":
        print("REFUSED: the robot on this computer is ENABLED. Planning here can slow its control loop: disable it "
              "first, or run this on a PC.")
        return 2
    if state is not None:
        print(f"NOTE: a robot runs on this computer ({state}). Planning here can slow its control loop; a "
              f"LOOP_CRITICAL error would need a clear. A PC with this repository plans the same.")
    if hasattr(os, "nice"):
        os.nice(10)                                             # leave the robot's programs first
    if args.selftest:
        return selftest()
    if args.plan_cap is not None:
        from motion.trajectory_planner import TrajectoryPlanner
        TrajectoryPlanner.CARTESIAN_MOVE_MAX_SPEED_SCALE = float(args.plan_cap)
        print(f"PREVIEW: the planner's share set to {args.plan_cap:g} in this process only; the robot plans "
              f"with what its executor loaded.")
    return show_plan(places, rungs, args.jerk, planner_share())


def main():
    args = parse_args()
    known = {p[0]: p for p in PLACES}
    try:
        names = [x.strip() for x in args.places.split(",") if x.strip()]
        rungs = [float(x) for x in args.rungs.split(",") if x.strip()]
        args.jerk = [float(x) for x in args.jerk.split(",") if x.strip()]
        args.payload_com = tuple(float(x) for x in args.payload_com.split(","))
    except ValueError as exc:
        print(f"REFUSED: {exc}")
        return 2
    if (not names or any(x not in known for x in names) or len(set(names)) != len(names)
            or not rungs or rungs != sorted(set(rungs))
            or not all(1.0 <= r <= 100.0 for r in rungs) or len(args.payload_com) != 3
            or not args.jerk or args.jerk != sorted(set(args.jerk))
            or not all(1.0 <= j <= 100.0 for j in args.jerk)
            or not 1.0 <= args.start_speed <= 30.0 or not (args.max_off_mm > 0.0 and args.max_off_deg > 0.0)
            or (args.plan_cap is not None and not 0.0 < args.plan_cap <= 1.0)):
        print("REFUSED: --places from " + ",".join(known) + ", each once; --rungs and --jerk rising, "
              "each 1-100; --payload-com X,Y,Z; --start-speed 1-30; --max-off-mm and --max-off-deg above 0; "
              "--plan-cap above 0, at most 1")
        return 2
    places = [known[x] for x in names]
    if args.selftest or args.plan or args.plan_cap is not None:
        return run_offline(args, places, rungs)
    if not args.go:
        print("Nothing moved: add --go. --plan prints, with no robot, where the tool goes and how fast; check the "
              "sweep against the cell; someone at the E-stop.")
        return 2
    return run_live(args, places, rungs)


if __name__ == "__main__":
    sys.exit(main())
