#!/usr/bin/env python3
"""88: arcs, circles and splines at speed, on the arm or in the simulator (2027-01-01,
TODO/cartesian_step_jog_and_limits_plan.md 6f).

The planner holds a curve to a share of the joint speed limits (motion/trajectory_planner.py
CARTESIAN_CURVE_MAX_SPEED_SCALE, 20 %) until curves have run faster on the arm. This is that test: curves of several
sizes on a speed ladder that starts slow, judged on the robot's own telemetry (the `tracking` recipe) through the
arm's model. It judges what the curve timing promises: the tool on the true curve, no jolt in the joints, no speed
above what was asked.

Curves (--curves), all from one start pose, each run forwards and then back:
  circle_30, circle_10, circle_5, circle_2   flat circles of that radius in mm, one turn
  upright_30    a 30 mm circle standing upright (the tool goes 30 mm up and 30 mm down)
  arc_turn      half a 20 mm circle while the tool turns by 40 deg about the base's z
  spline_tilt   a 60 mm spline, 12 mm high in the middle, where the tool tilts by 10 deg; it comes back level

The ladder (--rungs, percent of `speed`, default 5,10,20,30,40,55,70,85,100): at each curve every rung in turn, slowest
first. A rung above the planner's share is NOT run (it would repeat the rung at the share). So with the share at 20 %
this runs 5, 10 and 20 %; the faster rungs need the share raised and the executor restarted. Small curves are held by
their bend, not by `speed`: their faster rungs are the same move again. Per rung:
  there, back  the COMMANDED tool on the true curve (within 0.1 mm and 0.15 deg), never backwards, to its end, no
               faster than the tool limits; no joint faster than the rung's share of its speed limit; no jolt: no
               joint's commanded acceleration above its EXEC limit, nor changing by more than 15 % of it from one
               tick to the next; every joint within its tracking limit (the robot XML's <tracking_limit_deg>); the
               REAL tool within --max-off-mm / --max-off-deg of the curve, a real circle 70 to 130 % as wide as
               asked, no faster than 1.1 x the tool limits, at rest where the command ended (0.5 mm, 0.3 deg); no
               error and no motion warning.
  stop         the move again, stop() sent half way (not with --no-stop, not for a move under 1.5 s): at rest within
               2 s and before the curve's end, on the curve all the way, never backwards, no jolt, the real tool
               resting where the command stopped. The stopping distance, and the time within those 2 s, are printed.
The ladder ends at a curve with the first rung that fails a check, and the next curve begins. The whole RUN ends, with
no further move, when a Stop that is not this script's ends a move, when the planner refuses a move, when a joint move
does not run, when a robot error latches or the arm leaves EXEC. What it found is left for you to read: the script
never clears errors and never homes. Ctrl-C stops the arm along its path and ends the run.

Before: the arm ENABLED, homed, error-free, no aborted program, the speed override at 100 %; nothing changed in the
planner since the executor started; the robot's telemetry arriving on this computer (refused otherwise, before any
motion: as shipped the robot sends it to itself, so run this on the robot). The script first goes to the start pose
with a joint move at --start-speed, FROM WHEREVER THE ARM IS, checked against the table only (the arm's lowest point at
least 50 mm above the surface it stands on), enters EXEC, and at the end puts back the mode and the telemetry recipe it
found. THE SWEEP IS YOURS TO CHECK against the cell: --plan prints, with no robot, the range of each curve's tool
points, the arm's lowest point and each rung's planned time and speed (not that first joint move).

Without a robot (refused while the robot on the same computer is ENABLED: planning there can slow its control loop,
and with the arm disabled a LOOP_CRITICAL error may still latch and need a clear; a PC plans the same):
    .venv/bin/python api_tests/88_curve_speed.py --plan              # where the tool goes and how fast
    .venv/bin/python api_tests/88_curve_speed.py --plan-cap 1.0      # the same with the share at 100 % (a preview)
    .venv/bin/python api_tests/88_curve_speed.py --selftest          # the judging, on planned moves spoiled on purpose
In the simulator first:
    .venv/bin/python tools/sim_run.py --tests "01_mode --go,88_curve_speed --go"
On the arm, someone at the E-stop:
    cd ~/Desktop/RCB-Runtime && .venv/bin/python api_tests/88_curve_speed.py --go
Options: --curves, --rungs, --no-stop, --max-off-mm (2), --max-off-deg (1), --start-speed (10), --host, --port. Every
move's telemetry and a summary are saved in temp_data/linear_speed/ (beside 87's). Exit 0 = all passed, 1 = a check
failed, 2 = refused / not run.
"""
import argparse
import importlib.util
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
from _common import START_POSE_DEG, interrupt_on_hangup          # noqa: E402

# The recording, the tool's speeds, the joint moves and the checks on the robot itself, as the straight lines' test
_spec = importlib.util.spec_from_file_location("linear_speed_87", os.path.join(HERE, "87_linear_speed.py"))
lin87 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lin87)
jog86, check, fails = lin87.jog86, lin87.check, lin87.fails

DT = lin87.DT
OFF_CMD_M, OFF_CMD_RAD = 1e-4, math.radians(0.15)   # the COMMANDED tool's distance from the true curve, its other turn
#                                                     (a spline's turn is rounded beside a waypoint, under 0.1 deg)
BACK = 2e-5                     # m: a step back along the curve larger than the telemetry's rounding
ACCEL_OVER = 1.05               # a joint's commanded acceleration may read this much of its EXEC limit,
ACCEL_JUMP = 0.15               # ... and change by this much of it from one tick to the next. Planned offline: 9 % at
#                                 most; led along 2 mm chords, as before 2027-01-01, 20-88 % at speed 20
ROUND = (0.7, 1.3)              # a real circle's width, both ways across, as a share of the asked one (a first guess:
#                                 no curve had been measured on the arm; off the curve by 2 mm is a whole 2 mm circle)
REST_RAD = math.radians(0.3)    # the real tool's other turn where it rests
STOP_MIN_S = 1.5                # a shorter move has no stop half way: the smooth stop takes about as long
REF_POSES = 1000                # samples of the true curve it is judged against
TELEMETRY_WAIT_S = 1.0          # the robot's packets arrive within this, or nothing moves
SEARCH_AHEAD_M, SEARCH_BACK_M = 5e-3, 1e-3      # how far along the curve from the last row the next one is looked for
RUNGS = (5.0, 10.0, 20.0, 30.0, 40.0, 55.0, 70.0, 85.0, 100.0)
# name, kind, and the move from its own start along the BASE axes, in mm and deg: a circle's centre and its plane's
# normal; an arc's via and end; a spline's waypoints (x, y, z, rx, ry, rz; one rotation axis per curve, so that the
# way back is the plain difference)
CURVES = (
    ("circle_30",   "circle", ((30.0, 0.0, 0.0), (0.0, 0.0, 1.0))),
    ("upright_30",  "circle", ((30.0, 0.0, 0.0), (0.0, 1.0, 0.0))),
    ("circle_10",   "circle", ((10.0, 0.0, 0.0), (0.0, 0.0, 1.0))),
    ("circle_5",    "circle", ((5.0, 0.0, 0.0), (0.0, 0.0, 1.0))),
    ("circle_2",    "circle", ((2.0, 0.0, 0.0), (0.0, 0.0, 1.0))),
    ("arc_turn",    "points", ((20.0, 20.0, 0.0, 0.0, 0.0, 0.0), (40.0, 0.0, 0.0, 0.0, 0.0, 40.0))),
    ("spline_tilt", "spline", ((30.0, 0.0, 12.0, 0.0, 10.0, 0.0), (60.0, 0.0, 0.0, 0.0, 0.0, 0.0))),
)


# ------------------------------------------------------------------------------------------------ the curves
def moves_of(curve):
    """A curve's two moves, there and back, each as (kind, points) from its own start: a circle turns the other way, an
    arc and a spline run through their points in reverse."""
    _, kind, points = curve
    if kind == "circle":
        return (kind, (*points, 1.0)), (kind, (*points, -1.0))
    end = np.asarray(points[-1], dtype=np.float64)
    back = [np.asarray(p, dtype=np.float64) - end for p in points[-2::-1]] + [-end]
    return (kind, points), (kind, tuple(tuple(float(x) for x in p) for p in back))


def send(robot, move, speed):
    """Queue one move of moves_of."""
    kind, points = move
    if kind == "circle":
        centre, normal, turns = points
        robot.move_circle_rel_world([x / 1000.0 for x in centre], list(normal), turns=turns, speed=speed)
        return
    poses = [[x / 1000.0 for x in p[:3]] + list(p[3:]) for p in points]
    if kind == "points":
        robot.move_arc_rel_world(*poses, angle_unit="deg", speed=speed)
    else:
        robot.move_spline_rel_world(poses, angle_unit="deg", speed=speed)


def true_curve(move, place0, rotation0):
    """The curve a move asks for, from the tool's place and rotation where it starts: {"p": places, "R": rotations,
    "s": how far along, m}, REF_POSES samples of the formula itself (the circle, the spline through the waypoints with
    the turn spread evenly between them), not of the planner's path between its poses."""
    from spatialmath import SE3
    from motion.cartesian_paths import cartesian_arc_3point, cartesian_circle, cartesian_spline, pose_from_xyz_rpy
    A = np.eye(4)
    A[:3, :3], A[:3, 3] = rotation0, place0
    start = SE3(A, check=False)
    kind, points = move
    if kind == "circle":
        centre, normal, turns = points
        path = cartesian_circle(start, place0 + np.asarray(centre) / 1000.0, normal, turns=turns, samples=REF_POSES)
    else:
        targets = []
        for p in points:
            offset = pose_from_xyz_rpy([x / 1000.0 for x in p[:3]] + [math.radians(x) for x in p[3:]])
            B = np.eye(4)
            B[:3, :3], B[:3, 3] = offset.A[:3, :3] @ rotation0, place0 + offset.t
            targets.append(SE3(B, check=False))
        path = (cartesian_arc_3point(start, *targets, samples=REF_POSES) if kind == "points"
                else cartesian_spline(start, targets, samples=REF_POSES))
    places = np.array([pose.t for pose in path.poses], dtype=np.float64)
    along = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(places, axis=0), axis=1))))
    return {"p": places, "R": np.array([pose.A[:3, :3] for pose in path.poses]), "s": along}


def along_curve(place, rotation, curve):
    """Per row: how far the tool is along the curve (m), how far the tool point is from it (m) and how far its
    orientation is from the curve's there (rad). Each row is looked for beside the one before it, so a circle's end is
    not taken for its start."""
    p, s = curve["p"], curve["s"]
    step = s[-1] / (len(s) - 1)
    ahead = max(2, int(min(SEARCH_AHEAD_M, s[-1] / 4.0) / step))
    behind = max(1, int(min(SEARCH_BACK_M, s[-1] / 20.0) / step))
    piece = np.diff(p, axis=0)
    length2 = np.maximum(np.einsum("ij,ij->i", piece, piece), 1e-18)
    n, at = len(place), 0
    out, off, other, vector = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(3)
    for k in range(n):
        lo, hi = max(0, at - behind), min(len(piece), at + ahead)
        rel = place[k] - p[lo:hi]
        f = np.clip(np.einsum("ij,ij->i", rel, piece[lo:hi]) / length2[lo:hi], 0.0, 1.0)
        gap = np.linalg.norm(rel - f[:, None] * piece[lo:hi], axis=1)
        best = int(np.argmin(gap))
        at = lo + best
        out[k], off[k] = s[at] + f[best] * (s[at + 1] - s[at]), gap[best]
        nearest = curve["R"][at + int(f[best] >= 0.5)]
        jog86.cj.rotation_vector(np.ascontiguousarray(rotation[k] @ nearest.T), vector)
        other[k] = float(np.linalg.norm(vector))
    return out, off, other


def planner_share():
    """The share of the joint speed limits the planner holds a curve to (1.0 = none), from its code."""
    from motion.trajectory_planner import TrajectoryPlanner
    return float(TrajectoryPlanner.CARTESIAN_CURVE_MAX_SPEED_SCALE)


def limits_of(cfg, n):
    """What the judging compares with: 87's limits and each joint's EXEC acceleration limit (rad/s^2)."""
    return dict(lin87.limits_of(cfg, n), joint_a=np.asarray(cfg["exec_acceleration_limit"], dtype=np.float64)[:n])


# ------------------------------------------------------------------------------------------------ the judging
def circle_width(place, move):
    """How wide the circle through `place` is, both ways across its plane, as a share of the asked one (the smaller
    first); None for a move that is no circle. `place` starts at the move's start."""
    kind, points = move
    if kind != "circle":
        return None
    centre, normal = np.asarray(points[0], dtype=np.float64) / 1000.0, np.asarray(points[1], dtype=np.float64)
    radius = float(np.linalg.norm(centre))
    along = centre / radius
    rel = place - place[0]
    return tuple(sorted(float(np.ptp(rel @ axis)) / (2.0 * radius) for axis in (along, np.cross(normal, along))))


def path_numbers(d, fk, move):
    """What the tool did, row by row, from the robot's telemetry through the arm's model: 87's path_numbers for a
    curve. s / off / other: along_curve's, of the commanded tool (_c) and the measured one (_m); v_c / w_c and v_m /
    w_m: the tool's speed and turning speed; accel / jump: each joint's largest commanded acceleration (rad/s^2) and its
    largest change from one tick to the next; first / rest: the rows where the commanded motion begins and where it has
    ended; length: the curve's, m; width: circle_width of the real tool; held / turned: how far the real tool rests from
    where the command ended (m, rad)."""
    place_c, rot_c = jog86.tool_path(fk, d["j_pc"])
    place_m, rot_m = jog86.tool_path(fk, d["j_p"])
    curve = true_curve(move, place_c[0], rot_c[0])
    s_c, off_c, other_c = along_curve(place_c, rot_c, curve)
    s_m, off_m, other_m = along_curve(place_m, rot_m, curve)
    t = (d["tick"] - d["tick"][0]) * DT
    v_c, w_c = lin87.tool_twists(fk, d["j_pc"], d["j_sc"])
    v_m, w_m = (lin87.steady(x) for x in lin87.tool_speeds(place_m, rot_m, t, lin87.SPEED_WINDOW))
    moving = np.nonzero(np.any(np.abs(d["j_sc"]) > lin87.V_EPS, axis=1))[0]
    first, rest = (int(moving[0]), int(moving[-1]) + 1) if len(moving) else (0, 0)
    accel = np.diff(d["j_sc"], axis=0) / np.maximum(np.diff(t), DT)[:, None]
    ticks = np.diff(d["tick"])
    whole = (ticks[1:] == 1) & (ticks[:-1] == 1)                # no packet lost: a change over ONE tick
    jump = np.abs(np.diff(accel, axis=0))[whole]
    held = math.hypot(float(np.mean(s_m[-10:])) - float(s_c[-1]), float(np.mean(off_m[-10:])))
    return {"held": held, "turned": float(np.mean(other_m[-10:])), "width": circle_width(place_m, move),
            "jump": jump.max(axis=0) if len(jump) else np.zeros(accel.shape[1]),
            "t": t, "s_c": s_c, "off_c": off_c, "other_c": other_c, "s_m": s_m, "off_m": lin87.steady(off_m),
            "other_m": lin87.steady(other_m), "v_c": v_c, "w_c": w_c, "v_m": v_m, "w_m": w_m,
            "accel": np.abs(accel).max(axis=0), "first": first, "rest": rest, "length": float(curve["s"][-1])}


def curve_checks(name, d, num, limits, max_off):
    """The checks every recorded move has, finished or stopped."""
    track = np.degrees(np.abs(d["j_p"] - d["j_pc"]).max(axis=0))
    jolt, jump = num["accel"] / limits["joint_a"], num["jump"] / limits["joint_a"]
    return [
        (f"{name}: commanded on the true curve (within {OFF_CMD_M * 1e3:g} mm, {math.degrees(OFF_CMD_RAD):g} deg)",
         float(num["off_c"].max()) <= OFF_CMD_M and float(num["other_c"].max()) <= OFF_CMD_RAD,
         f"{num['off_c'].max() * 1e3:.3f} mm, {math.degrees(num['other_c'].max()):.3f} deg"),
        (f"{name}: never backwards", float(np.min(np.diff(num["s_c"]))) >= -BACK,
         f"a step of {np.min(np.diff(num['s_c'])) * 1e3:.3f} mm"),
        (f"{name}: every joint's commanded acceleration inside its limit", float(jolt.max()) <= ACCEL_OVER,
         f"J{int(np.argmax(jolt)) + 1} at {jolt.max() * 100:.0f} %"),
        (f"{name}: no jolt (no joint's acceleration changes by over {ACCEL_JUMP * 100:g} % of its limit in a tick)",
         float(jump.max()) <= ACCEL_JUMP, f"J{int(np.argmax(jump)) + 1} by {jump.max() * 100:.1f} %"),
        (f"{name}: every joint within its tracking limit ({' '.join(f'{x:g}' for x in limits['track_deg'])} deg)",
         bool(np.all(track < limits["track_deg"])), " ".join(f"{x:.2f}" for x in track) + " deg"),
        (f"{name}: the real tool on the curve (within {max_off[0] * 1e3:g} mm, {math.degrees(max_off[1]):g} deg)",
         float(num["off_m"].max()) <= max_off[0] and float(num["other_m"].max()) <= max_off[1],
         f"{num['off_m'].max() * 1e3:.2f} mm, {math.degrees(num['other_m'].max()):.2f} deg"),
        (f"{name}: the real tool rests where the command ended (within {lin87.ARRIVE_M * 1e3:g} mm, "
         f"{math.degrees(REST_RAD):g} deg)", num["held"] <= lin87.ARRIVE_M and num["turned"] <= REST_RAD,
         f"{num['held'] * 1e3:.3f} mm, {math.degrees(num['turned']):.3f} deg from it"),
    ], track, jolt


def judge_move(name, d, fk, move, limits, rung, max_off):
    """A finished move's checks -> ([(name, passed, detail)], its numbers; None with too little telemetry)."""
    if len(d["tick"]) < 2 * lin87.REST_TICKS:
        return [(f"{name}: telemetry received", False, f"{len(d['tick'])} packets")], None
    num = path_numbers(d, fk, move)
    results, track, jolt = curve_checks(name, d, num, limits, max_off)
    top = {key: float(num[key].max()) for key in ("v_c", "w_c", "v_m", "w_m")}
    tool_v, tool_w = limits["tool_v"], limits["tool_w"]

    def within(lin, ang, over):
        """The tool's speed and turning speed are within `over` x the tool limits (a limit of 0 = none)."""
        return ((tool_v <= 0.0 or lin <= tool_v * over + lin87.NOISE_V)
                and (tool_w <= 0.0 or ang <= tool_w * over + lin87.NOISE_W))

    share = np.abs(d["j_sc"]).max(axis=0) / limits["joint_v"]
    results += [
        (f"{name}: the tool went round to the end in the command (within {lin87.END_M * 1e3:g} mm)",
         num["length"] - float(num["s_c"][-1]) <= lin87.END_M,
         f"{num['s_c'][-1] * 1e3:.3f} of {num['length'] * 1e3:.3f} mm"),
        (f"{name}: commanded tool speed within the tool limits", within(top["v_c"], top["w_c"], lin87.CMD_OVER),
         f"{top['v_c'] * 1e3:.1f} mm/s, {math.degrees(top['w_c']):.1f} deg/s"),
        (f"{name}: no joint commanded faster than {rung:g} % of its speed limit",
         float(share.max()) <= rung / 100.0 + lin87.SHARE_OVER,
         f"J{int(np.argmax(share)) + 1} at {share.max() * 100:.1f} %"),
        (f"{name}: real tool speed within {lin87.MEAS_OVER:g} x the tool limits",
         within(top["v_m"], top["w_m"], lin87.MEAS_OVER),
         f"{top['v_m'] * 1e3:.1f} mm/s, {math.degrees(top['w_m']):.1f} deg/s"),
    ]
    if num["width"] is not None:
        results.append((f"{name}: the real circle {ROUND[0] * 100:g} to {ROUND[1] * 100:g} % as wide as asked",
                        ROUND[0] <= num["width"][0] and num["width"][1] <= ROUND[1],
                        f"{num['width'][0] * 100:.0f} and {num['width'][1] * 100:.0f} %"))
    span = d["tick"][max(num["rest"] - 1, 0)] - d["tick"][num["first"]]
    return results, {
        "time_s": float(span * DT), "tool_mm_s": top["v_c"] * 1e3, "tool_deg_s": math.degrees(top["w_c"]),
        "real_mm_s": top["v_m"] * 1e3, "busiest_joint": int(np.argmax(share)) + 1,
        "joint_share_pct": float(share.max() * 100.0), "accel_pct": float(jolt.max() * 100.0),
        "jump_pct": float((num["jump"] / limits["joint_a"]).max() * 100.0), "width": num["width"],
        "tracking_deg": [float(x) for x in track], "off_mm": float(num["off_m"].max() * 1e3),
        "other_deg": float(math.degrees(num["other_m"].max())),
        "torque_nm": [float(x) for x in np.abs(d["j_t"]).max(axis=0)]}


def judge_stop(name, d, fk, move, limits, stop_tick, max_off):
    """A move stopped half way -> ([(name, passed, detail)], its numbers; None with too little telemetry)."""
    if len(d["tick"]) < 2 * lin87.REST_TICKS or stop_tick is None:
        return [(f"{name}: telemetry received and the stop sent", False,
                 f"{len(d['tick'])} packets, stop at {stop_tick}")], None
    num = path_numbers(d, fk, move)
    results, track, _ = curve_checks(name, d, num, limits, max_off)
    rest = min(num["rest"], len(d["tick"]) - 1)
    at_stop = min(int(np.searchsorted(d["tick"], stop_tick, side="right")), len(d["tick"]) - 1)
    took = float((d["tick"][rest] - stop_tick) * DT)
    resting = num["rest"] <= len(d["tick"]) - lin87.REST_TICKS
    results += [
        (f"{name}: at rest within {lin87.STOP_REST_S:g} s of the stop", resting and 0.0 <= took <= lin87.STOP_REST_S,
         f"{took:.2f} s, at rest {resting}"),
        (f"{name}: stopped before the curve's end", num["length"] - float(num["s_c"][rest]) >= lin87.SHORT_M,
         f"{(num['length'] - num['s_c'][rest]) * 1e3:.2f} mm left"),
    ]
    return results, {"speed_at_stop_mm_s": float(num["v_c"][at_stop]) * 1e3, "stop_time_s": took,
                     "stop_distance_mm": float(num["s_c"][rest] - num["s_c"][at_stop]) * 1e3,
                     "tracking_deg": [float(x) for x in track], "off_mm": float(num["off_m"].max() * 1e3)}


# ------------------------------------------------------------------------------------------------ offline
def plan_curve(curve, speeds):
    """A curve's moves on the robot's own planner, offline: per entry of `speeds` there and back, from the start pose
    -> the plan (robotclient.DryRunRobotClient.plan_summary())."""
    from robotclient import DryRunRobotClient
    robot = DryRunRobotClient(START_POSE_DEG)
    for speed in speeds:
        for move in moves_of(curve):
            send(robot, move, speed)
    return robot.plan_summary()


def show_curve(curve, speeds, table, cfg, n, box):
    """--plan for one curve: its tool points, clearances and each rung's planned time and speed."""
    from utility import table_check
    name = curve[0]
    plan = plan_curve(curve, speeds)
    if plan.errors:
        err = plan.errors[0]
        check(f"{name}: the planner accepts the curve", False, f"move {err.sequence}: {err.code}: {err.message}")
        return
    lo = np.degrees(np.asarray(cfg["software_joint_limit_negative"], dtype=np.float64))[:n]
    hi = np.degrees(np.asarray(cfg["software_joint_limit_positive"], dtype=np.float64))[:n]
    joints = np.vstack([np.degrees(np.asarray(seg.joint_position_rad)) for seg in plan.segments[:2]])
    clear, _, link = table_check.sweep_clearance(table, joints[::5])
    room = np.minimum(joints - lo, hi - joints).min(axis=0)
    points = np.vstack([np.asarray(seg.tcp_pose)[:, :3] for seg in plan.segments[:2]]) * 1e3
    box.append(points)
    low, high = points.min(axis=0), points.max(axis=0)
    print(f"\n{name}: the tool point inside x {low[0]:.0f}..{high[0]:.0f}, y {low[1]:.0f}..{high[1]:.0f}, "
          f"z {low[2]:.0f}..{high[2]:.0f} mm")
    joint_v, joint_a = (np.asarray(cfg[key], dtype=np.float64)[:n] for key in ("exec_velocity_limit",
                                                                               "exec_acceleration_limit"))
    for k, speed in enumerate(speeds):
        seg = plan.segments[2 * k]
        seconds, lin, ang, joint, share = lin87.planned_speed(seg, joint_v)
        rate = np.diff(np.asarray(seg.joint_velocity_rad_s, dtype=np.float64), axis=0) / DT
        print(f"    speed {speed:3g} %: {seconds:5.2f} s, the tool {lin * 1e3:4.0f} mm/s {math.degrees(ang):4.0f} "
              f"deg/s, J{joint} at {share * 100:3.0f} % of its speed limit, the joints within "
              f"{np.abs(rate / joint_a).max() * 100:3.0f} % of their acceleration limits")
    check(f"{name}: the planner accepts every move", True)
    check(f"{name}: the arm's lowest point stays {lin87.CLEARANCE_M * 1e3:g} mm above the table ({clear * 1e3:.0f} mm, "
          f"the {link})", clear >= lin87.CLEARANCE_M)
    check(f"{name}: every joint stays {lin87.JOINT_MARGIN_DEG:g} deg inside its limits (the nearest: "
          f"J{int(np.argmin(room)) + 1}, {room.min():.0f} deg)", float(room.min()) >= lin87.JOINT_MARGIN_DEG)


def show_plan(curves, rungs, share):
    """--plan: every curve planned offline with the robot's own planner. Exit code 0 / 1."""
    from utility import table_check
    _, cfg, n = jog86.model()
    table, box = table_check.load_model(), []
    speeds = [r for r in rungs if r <= share * 100.0 + 1e-9]
    skipped = [r for r in rungs if r not in speeds]
    print(f"88 --plan: the planner holds a curve to {share * 100:g} % of the joint speed limits; the start pose "
          f"{START_POSE_DEG} deg; gripper {table['gripper']!r}.")
    if skipped:
        print(f"    The rungs {', '.join(f'{r:g}' for r in skipped)} % would run as {share * 100:g} %: not planned, "
              f"not run.")
    if not speeds:
        print("REFUSED: no rung of --rungs is at or under the planner's share; --plan-cap SHARE previews faster ones")
        return 2
    for curve in curves:
        show_curve(curve, speeds, table, cfg, n, box)
    if box:
        points = np.vstack(box)
        low, high = points.min(axis=0), points.max(axis=0)
        print(f"\nFrom the start pose on, the test keeps the tool point inside x {low[0]:.0f}..{high[0]:.0f}, "
              f"y {low[1]:.0f}..{high[1]:.0f}, z {low[2]:.0f}..{high[2]:.0f} mm (the base's axes; the table is z = 0). "
              f"The joint move TO the start pose, from wherever the arm is, is not in it.")
    print(f"\n88 --plan: {'ALL PASS' if not fails else f'{len(fails)} FAILED'}")
    return 1 if fails else 0


def chords_plan(curve, rung):
    """plan_curve with the tool led along the straight pieces between the curve's poses, as the planner did before
    2027-01-01: the fault the jolt check is for."""
    from motion import trajectory_planner
    smooth = trajectory_planner.curve_poses
    trajectory_planner.curve_poses = lambda *args, **kwargs: None
    try:
        return plan_curve(curve, [rung])
    finally:
        trajectory_planner.curve_poses = smooth


def selftest():
    """The judging on moves planned by the robot's own planner, as they are and spoiled on purpose; no robot."""
    fk, cfg, n = jog86.model()
    limits, rung, made = limits_of(cfg, n), 100.0 * planner_share(), {}
    max_off = (lin87.MAX_OFF_MM / 1000.0, math.radians(lin87.MAX_OFF_DEG))
    known = {c[0]: c for c in CURVES}
    for name in ("circle_10", "circle_2", "arc_turn", "spline_tilt", "chords"):
        curve = known["circle_10" if name == "chords" else name]
        plan = chords_plan(curve, rung) if name == "chords" else plan_curve(curve, [rung])
        if not check(f"selftest: the planner accepts {name}", not plan.errors, str(plan.errors[:1])):
            return 1
        for move, seg, way in zip(moves_of(curve), plan.segments, ("there", "back")):
            made[name, way] = (move, np.asarray(seg.joint_position_rad, dtype=np.float64),
                               np.asarray(seg.joint_velocity_rad_s, dtype=np.float64))
    for (name, way), (move, q, v) in made.items():
        if name == "chords":
            continue
        lin87.expect(f"a planned {name} ({way}) passes every check",
                     judge_move(name, lin87.rows_of(q, v), fk, move, limits, rung, max_off)[0])
    move, q, v = made["circle_10", "there"]
    good = lin87.rows_of(q, v)

    def judged(d, move=move, limits=limits, rung=rung):
        return judge_move("circle", d, fk, move, limits, rung, max_off)[0]

    wrong = ("circle", ((10.3, 0.0, 0.0), (0.0, 0.0, 1.0), 1.0))
    lin87.expect("a circle of another radius is caught", judged(good, move=wrong), "commanded on the true curve")
    other_way = made["circle_10", "back"][0]
    lin87.expect("a circle run the wrong way round is caught", judged(good, move=other_way),
                 "commanded on the true curve")
    jolts = dict(good, j_sc=good["j_sc"].copy())
    jolts["j_sc"][len(q) // 2, 1] += 1.5 * limits["joint_a"][1] * DT
    lin87.expect("a jolt in one joint is caught", judged(jolts), "no jolt", "acceleration inside its limit")
    _, cq, cv = made["chords", "there"]
    lin87.expect("a circle led along short straight pieces is caught", judged(lin87.rows_of(cq, cv)), "no jolt")
    gap = {key: np.delete(value, slice(len(q) // 2, len(q) // 2 + 3), axis=0) for key, value in good.items()}
    lin87.expect("three lost packets pass every check", judged(gap))
    small_move, sq, sv = made["circle_2", "there"]
    small = lin87.rows_of(sq, sv)
    small["j_p"] = small["j_p"][0] + 0.5 * (small["j_p"] - small["j_p"][0])
    lin87.expect("a real circle half as wide as asked is caught", judged(small, move=small_move), "as wide as asked")
    bump = np.zeros(len(good["tick"]))
    middle = slice(len(bump) // 3, 2 * len(bump) // 3)
    bump[middle] = np.hanning(middle.stop - middle.start)
    pushed = dict(good, j_p=good["j_p"] + np.outer(bump, [0, math.radians(0.8), 0, 0, 0, 0]))
    lin87.expect("the real tool pushed off the curve is caught", judged(pushed), "the real tool on the curve")
    behind = dict(good, j_p=good["j_p"] + np.outer(bump, [0, math.radians(2.5), 0, 0, 0, 0]))
    lin87.expect("a joint further behind than its tracking limit is caught", judged(behind), "tracking limit")
    t_move, tq, tv = made["arc_turn", "there"]
    short_turn = lin87.rows_of(tq, tv)
    short_turn["j_p"][-40:, 5] += math.radians(0.9)
    lin87.expect("a real tool that rests turned is caught",
                 judge_move("arc", short_turn, fk, t_move, limits, rung, max_off)[0], "rests where the command ended")
    level = lin87.rows_of(tq, tv)
    level["j_pc"] = level["j_pc"].copy()
    level["j_pc"][:, 5] += math.radians(0.5) * np.linspace(0.0, 1.0, len(level["tick"]))
    lin87.expect("a turn other than the curve's is caught",
                 judge_move("arc", level, fk, t_move, limits, rung, max_off)[0], "commanded on the true curve")
    lin87.expect("a joint faster than the rung's share is caught", judged(good, rung=rung / 8.0),
                 "no joint commanded faster")
    lin87.expect("a tool faster than its limit is caught", judged(good, limits=dict(limits, tool_v=0.01)),
                 "commanded tool speed")
    cut = 10 + (2 * len(q)) // 3
    short = {key: np.vstack([value[:cut], np.repeat(value[cut - 1:cut], 60, axis=0)]) if value.ndim == 2 else value
             for key, value in good.items()}
    short["tick"] = np.arange(len(short["j_pc"]), dtype=np.int64) + 1000
    lin87.expect("a curve that ends short is caught", judged(short), "the tool went round to the end")
    back = dict(good, j_pc=good["j_pc"].copy())
    half = 10 + len(q) // 2
    back["j_pc"][half:half + 5] = back["j_pc"][half - 5:half][::-1]
    lin87.expect("a step backwards is caught", judged(back), "never backwards")
    lin87.expect("too little telemetry is caught", judged({key: value[:20] for key, value in good.items()}),
                 "telemetry received")
    stopped = lin87.rows_of(*lin87.stopped_rows(q, len(q) // 2))
    stop_tick = int(stopped["tick"][10 + len(q) // 2])
    roomy = dict(limits, joint_a=limits["joint_a"] * 10.0)      # stopped_rows brakes evenly, not as the robot does
    results, numbers = judge_stop("stop", stopped, fk, move, roomy, stop_tick, max_off)
    lin87.expect("a stop half way passes every check", results)
    check("selftest: the stop's distance and time are measured",
          numbers is not None and numbers["stop_distance_mm"] > 0.0 and 0.0 < numbers["stop_time_s"] < 1.0,
          str(numbers))
    slid = dict(stopped, j_p=stopped["j_p"].copy())
    slid["j_p"][-40:, 0] += math.radians(0.5)
    lin87.expect("a joint that rests beside where the command stopped is caught",
                 judge_stop("stop", slid, fk, move, roomy, stop_tick, max_off)[0], "rests where the command ended")
    after = judge_stop("stop", good, fk, move, limits, int(good["tick"][-70]), max_off)[0]
    lin87.expect("a stop sent after the curve's end is caught", after, "stopped before the curve's end")
    print(f"\n88 selftest: {'ALL PASS' if not fails else f'{len(fails)} FAILED'}")
    return 1 if fails else 0


# ------------------------------------------------------------------------------------------------ on the robot
def start_refusal(robot, share, rungs, host):
    """Why the run cannot start (a text), or None."""
    until = time.monotonic() + TELEMETRY_WAIT_S
    while not robot.status().get("mode") and time.monotonic() < until:      # empty until the first status is in
        time.sleep(0.05)
    status = robot.status()
    if status.get("err"):
        return f"REFUSED: the robot reports an error: {status.get('errors')}"
    if status.get("motion_aborted"):
        return f"REFUSED: the last program was aborted ({status['motion_aborted'].get('message')}): clear errors first"
    return lin87.start_refusal(robot, share, rungs, host) or planner_changed_since_start(host)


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
        print(f"\n88: the run ends here, nothing more is moved: {run['ended']}")
    return run["ended"] is not None


def to_start(run, what):
    """The joint move to the start pose; when it does not run (refused, failed, somebody's Stop) the run ends."""
    if must_end(run):
        return False
    if lin87.joint_move(run, START_POSE_DEG, what):
        return True
    run["ended"] = "a joint move to the start pose did not run to its end"
    return False


def telemetry_arrives(cap):
    """True as soon as a packet of the tracking recipe is in, False after TELEMETRY_WAIT_S."""
    until = time.monotonic() + TELEMETRY_WAIT_S
    while time.monotonic() < until:
        if cap.last_tick() is not None:
            return True
        time.sleep(0.05)
    return False


def planner_changed_since_start(host):
    """A refusal when the planner's files changed after the executor on this machine started, else None."""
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


def run_rung(run, curve, rung):
    """One rung of one curve: there, back and (unless --no-stop, or too short) the stop -> (every check passed, its
    numbers)."""
    name = curve[0]
    robot, limits, max_off = run["robot"], run["limits"], run["max_off"]
    there, back = moves_of(curve)
    numbers = {}
    for label, move in (("there", there), ("back", back)):
        tag = f"{name} {rung:g}% {label}"
        d, seen, _, failures = lin87.record(run, tag, lambda m=move: send(robot, m, rung))
        if any(str(f.get("code")) == "STOPPED" for f in failures):
            run["ended"] = "a Stop that is not this script's ended a move"
        results, num = judge_move(tag, d, run["fk"], move, limits, rung, max_off)
        passed = lin87.report(results + lin87.robot_checks(run, tag, seen, failures))
        numbers[label] = num
        if num is not None:
            print(f"    {tag}: {num['time_s']:.2f} s, the tool {num['tool_mm_s']:.0f} mm/s (real "
                  f"{num['real_mm_s']:.0f}), "
                  f"the joints at most {num['accel_pct']:.0f} % of their acceleration limits and "
                  + " ".join(f"{x:.2f}" for x in num["tracking_deg"]) + f" deg behind, the real tool "
                  f"{num['off_mm']:.2f} mm off the curve"
                  + ("" if num["width"] is None else f", its circle {num['width'][0] * 100:.0f} to "
                     f"{num['width'][1] * 100:.0f} % as wide as asked"))
        if not passed:
            return False, numbers
    half = 0.5 * numbers["there"]["time_s"]
    if run["args"].no_stop or 2.0 * half < STOP_MIN_S:
        return True, numbers
    begun = []

    def half_way():
        """Half the move's own time has passed since it began to move."""
        begun.append(time.monotonic())
        return begun[-1] - begun[0] >= half

    tag = f"{name} {rung:g}% stop"
    d, seen, stop_tick, failures = lin87.record(run, tag, lambda: send(robot, there, rung), half_way)
    if stop_tick is None:
        run["ended"] = "a move ended before this script's stop half way was sent (somebody else's Stop?)"
    results, num = judge_stop(tag, d, run["fk"], there, limits, stop_tick, max_off)
    passed = lin87.report(results + lin87.robot_checks(run, tag, seen, failures))
    numbers["stop"] = num
    if num is not None:
        print(f"    {tag}: from {num['speed_at_stop_mm_s']:.0f} mm/s at rest in {num['stop_distance_mm']:.1f} mm and "
              f"{num['stop_time_s']:.2f} s")
    return to_start(run, f"{name}: back to the start") and passed, numbers


def run_curve(run, curve, rungs):
    """One curve's ladder. run["summary"] gets every rung's numbers, run["best"] the highest rung that passed (0 =
    none)."""
    name = curve[0]
    run["best"][name] = 0.0
    print(f"\n{name}")
    if not to_start(run, f"{name}: to the start"):
        return
    for rung in rungs:
        passed, numbers = run_rung(run, curve, rung)
        run["summary"].setdefault(name, {})[f"{rung:g}"] = dict(numbers, passed=bool(passed))
        if not passed:
            print(f"    {name}: the ladder ends here for this curve ({rung:g} % failed a check)")
            return
        run["best"][name] = rung


def put_back(run, moving, mode, recipe):
    """The end of a run: with `moving` the arm is stopped first (along its path, holding; a plain mode change would
    abort the program instead), then the recipe and the mode as they were. Nothing is cleared."""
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
    if mode in ("IDLE", "JOG", "EXEC") and not err:
        attempt(f"put back the mode {mode!r}", lambda: jog86.to_mode(robot, mode))
    attempt("disconnect", robot.disconnect)


def run_live(args, curves, rungs):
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
        print(refusal or f"REFUSED: this test's start pose is for a {len(START_POSE_DEG)}-joint arm (this one has {n})")
        robot.disconnect()
        return 2
    before = robot.status()
    mode_before, recipe_before = before.get("mode"), before.get("recipe") or "standard"
    os.makedirs(lin87.RAW_DIR, exist_ok=True)
    run = {"robot": robot, "cap": Capture(), "to_arrays": to_arrays, "fk": fk, "n": n, "args": args,
           "limits": limits_of(cfg, n), "max_off": (args.max_off_mm / 1000.0, math.radians(args.max_off_deg)),
           "table": table_check.load_model(), "vector": np.zeros(3), "summary": {}, "best": {},
           "ended": None, "told": False, "stamp": "curve_" + time.strftime("%Y%m%d_%H%M%S", time.gmtime()),
           "known": {str(e) for e in (before.get("errors") or [])}}
    robot.set_recipe("tracking")
    if not telemetry_arrives(run["cap"]):
        print("REFUSED: no telemetry with the tracking fields arrives on this computer's UDP port 30003. As shipped "
              "the robot sends it to itself: run this on the robot, with no other program subscribed to it. Nothing "
              "moved.")
        put_back(run, False, None, recipe_before)
        return 2
    skipped = [r for r in rungs if r not in run_rungs]
    print(f"88: run {run['stamp']}; curves {', '.join(c[0] for c in curves)}; rungs "
          f"{', '.join(f'{r:g}' for r in run_rungs)} %")
    if skipped:
        print(f"    NOT RUN: the rungs {', '.join(f'{r:g}' for r in skipped)} %: the planner holds a curve to "
              f"{share * 100:g} % of the joint speed limits, so they would repeat that rung")
    moving = True
    try:
        jog86.to_mode(robot, "EXEC")
        for curve in curves:
            run_curve(run, curve, run_rungs)
            if must_end(run):
                break
        else:
            to_start(run, "the start pose, at the end")
        moving = False
    except KeyboardInterrupt:
        run["ended"] = "interrupted"
    except RobotError as exc:
        run["ended"] = f"{type(exc).__name__}: {exc}"
    finally:
        put_back(run, moving, mode_before, recipe_before)
    if run["ended"] is not None:
        must_end(run)                                           # says why, if it was not said yet
    check("the run went through to its end", run["ended"] is None, run["ended"] or "")
    with open(os.path.join(lin87.RAW_DIR, f"{run['stamp']}_summary.json"), "w", encoding="utf-8") as fh:
        json.dump({"run": run["stamp"], "planner_share": share, "rungs": run_rungs, "highest_rung_passed": run["best"],
                   "ended": run["ended"], "curves": run["summary"], "failed": fails}, fh, indent=1)
    print("\nThe highest rung that passed, per curve: "
          + ", ".join(f"{name} {rung:g} %" for name, rung in run["best"].items()))
    print(f"88: {'ALL PASS' if not fails else f'{len(fails)} FAILED'} (temp_data/linear_speed/{run['stamp']}_*)")
    return 1 if fails else 0


def run_offline(args, curves, rungs):
    """--selftest / --plan / --plan-cap: no robot is commanded, but planning is work (as 87's run_offline)."""
    state = lin87.local_robot_state()
    if state == "ENABLED":
        print("REFUSED: the robot on this computer is ENABLED. Planning here can slow its control loop: disable it "
              "first, or run this on a PC.")
        return 2
    if state is not None:
        print(f"NOTE: a robot runs on this computer ({state}). Planning here can slow its control loop; a "
              f"LOOP_CRITICAL error would need a clear. A PC with this repository plans the same.")
    if hasattr(os, "nice"):
        os.nice(10)                                             # leave the robot's programs first
    if args.plan_cap is not None:
        from motion.trajectory_planner import TrajectoryPlanner
        TrajectoryPlanner.CARTESIAN_CURVE_MAX_SPEED_SCALE = float(args.plan_cap)
        print(f"PREVIEW: the planner's share set to {args.plan_cap:g} in this process only; the robot plans "
              f"with what its executor loaded.")
    return selftest() if args.selftest else show_plan(curves, rungs, planner_share())


def parse_args():
    ap = argparse.ArgumentParser(description="88: arcs, circles and splines at speed")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=29000)
    ap.add_argument("--go", action="store_true", help="actually move the arm")
    ap.add_argument("--plan", action="store_true", help="no robot: where the tool goes, the clearances, the speeds")
    ap.add_argument("--plan-cap", type=float, metavar="SHARE",
                    help="--plan (or --selftest) with the planner's share set to this (0-1) in this process only")
    ap.add_argument("--selftest", action="store_true", help="no robot: the judging on planned moves")
    ap.add_argument("--curves", default=",".join(c[0] for c in CURVES))
    ap.add_argument("--rungs", default=",".join(f"{r:g}" for r in RUNGS), help="percent of `speed`, rising")
    ap.add_argument("--no-stop", action="store_true", help="leave out each rung's stop half way")
    ap.add_argument("--max-off-mm", type=float, default=lin87.MAX_OFF_MM, help="the real tool's distance from it")
    ap.add_argument("--max-off-deg", type=float, default=lin87.MAX_OFF_DEG, help="the real tool's other turn")
    ap.add_argument("--start-speed", type=float, default=10.0, help="the joint moves to the start pose (percent)")
    return ap.parse_args()


def main():
    args = parse_args()
    known = {c[0]: c for c in CURVES}
    try:
        names = [x.strip() for x in args.curves.split(",") if x.strip()]
        rungs = [float(x) for x in args.rungs.split(",") if x.strip()]
    except ValueError as exc:
        print(f"REFUSED: {exc}")
        return 2
    if (not names or any(x not in known for x in names) or len(set(names)) != len(names)
            or not rungs or rungs != sorted(set(rungs))
            or not all(1.0 <= r <= 100.0 for r in rungs) or not 1.0 <= args.start_speed <= 30.0
            or not (args.max_off_mm > 0.0 and args.max_off_deg > 0.0)
            or (args.plan_cap is not None and not 0.0 < args.plan_cap <= 1.0)):
        print("REFUSED: --curves from " + ",".join(known) + ", each once; --rungs rising, each 1-100; "
              "--start-speed 1-30; --max-off-mm and --max-off-deg above 0; --plan-cap above 0, at most 1")
        return 2
    curves = [known[x] for x in names]
    if args.selftest or args.plan or args.plan_cap is not None:
        return run_offline(args, curves, rungs)
    if not args.go:
        print("Nothing moved: add --go. --plan prints, with no robot, where the tool goes and how fast; check the "
              "sweep against the cell; someone at the E-stop.")
        return 2
    return run_live(args, curves, rungs)


if __name__ == "__main__":
    sys.exit(main())
