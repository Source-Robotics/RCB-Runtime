#!/usr/bin/env python3
"""What tool speed and acceleration the JOINT limits allow, over the arm's workspace (a study, not runtime code).

The arm has joint limits (robot XML) and no Cartesian ones. This tool answers "how fast can the tool go in a straight
line, how fast can it turn, how hard can it accelerate and brake — and where": it samples poses inside the soft joint
limits and, at each one, works out what the joint limits allow in 26 directions. A person then chooses the Cartesian
caps from its report (TODO/cartesian_step_jog_and_limits_plan.md, steps B1 / B2). Nothing here moves the arm, sends a
command or changes a file of the runtime.

The maths, at one pose with Jacobian J (tool point, base axes; rows: 3 linear, 3 angular):

  * a unit twist t (a straight line along d: [d; 0] — a turn about w with the tool point still: [0; w]) needs the joint
    speeds g = J^+ t per unit of tool speed. The joint speed limits allow min_i (limit_i / |g_i|) of it: the SPEED.
    A direction the arm cannot move in at that pose (a singularity: J g != t) gets 0.
  * the same with the joint acceleration limits is the acceleration FROM REST (the J' qd term is zero at rest).
  * at the top speed along a straight line the joints must also supply the path's own curvature in joint space:
    J qdd + J' qd = s t, so qdd = s g - h with h = J^+ (J' qd). The joint acceleration limits give an interval of s:
    its lower end is the BRAKING available along the line, and the line can be HELD at that speed only when s = 0 is
    inside the interval.

The limits are EXEC's (`exec_velocity_limit`, `exec_acceleration_limit`: what a queued linear move may use), read
through the XML parser — never recomputed here. The model is the planner's own (utility/robot_factory.create_robot
with the active gripper, Pinocchio attached), so the tool point is the one linear moves move. Self-colliding poses
are skipped (the planner's margin). Poses the planner would warn about as near-singular (motion/ik_config.IKConfig)
are flagged, and every result is given with and without them. NOT considered: the table / the cell's zones (see the
height slices), the payload, motor torque (the joint acceleration limits stand for it), jerk.

What it reports, per quantity: the value reached in at least 50 / 75 / 90 / 95 % of the workspace — "of the poses"
(every sampled pose counts once: uniform in joint space) and "of the volume" (every occupied cube of `--voxel-mm`
counts once, by the median of its poses) —, the minimum, the median and the maximum; slices by radius (distance from
J1's axis) and height. "Worst direction" = the slowest of the 26 at a pose: a cap chosen from it holds in ANY
direction there.

Run it with the arm DISABLED (it stops by itself when the arm is enabled or the control loop logs a slow tick;
`--slow-ticks` lets it wait and go on after a slow-tick WARNING, never after LOOP_CRITICAL),
memory-capped below what `free -m` shows as available, and one at a time:

    cd ~/Desktop/RCB-Runtime && systemd-run --user --scope -q -p MemoryMax=600M \\
        .venv/bin/python tools/cartesian_limits_map.py

Options:
    --samples N     poses to evaluate, self-colliding ones not counted (default 60000; about 5 minutes on the Pi)
    --seed N        the random sequence (default 1: the same poses at every run)
    --chunk N       poses between two guard checks and pauses (default 500)
    --pause S       seconds slept after each chunk, to leave the processor to the runtime (default 0.2)
    --voxel-mm MM   the cube size for "of the volume" (default 50)
    --out DIR       where the two files go (default temp_data/cartesian_limits/)
    --no-guard      do not watch the arm's state and the control loop's log (for a PC without the runtime)
    --rti-log PATH  the control loop's log the guard watches (default logs/RTI.log)
    --slow-ticks N  slow-tick warnings (LOOP_DEGRADED) the run rides through: after each it waits BACKOFF_S (30 s)
                    and goes on; one more than N stops it. LOOP_CRITICAL always stops it. Default 0: the first
                    slow tick stops the run (a stopped run keeps the poses done, and cannot be continued)

Output: `<robot>_<gripper>_<UTC time>.json` (every number) and `.md` (a one-page report) in --out. The process sets
its own priority to the lowest (nice 19). Its largest array is the result table (poses x 10 numbers: 2.4 MB at
the default), made once; nothing else is above ~0.5 MB.

Net: dummy_test_scripts/test_cartesian_limits_map.py (a planar two-link arm in closed form).
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time

import numpy as np

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _root not in sys.path:
    sys.path.insert(0, _root)

SHARES = (50, 75, 90, 95)                 # "reached in at least this share of the workspace"
SLICE_MM = 100.0                          # the radius / height slices
REACHED_TOL = 1e-6                        # J g must equal the twist this well, or the direction counts as blocked
BACKOFF_S = 30.0                          # the wait after a slow-tick warning the run rides through (--slow-ticks)
STATE_PATH = "/dev/shm/robot_state"       # the runtime's shared ENABLED / DISABLED text (the guard reads it)
# One column per pose (float32). Linear: mm/s, mm/s^2; turning: deg/s, deg/s^2; holds: share of the 26 directions.
COLUMNS = ("speed_worst", "speed_best", "turn_worst", "turn_best", "acc_rest_worst", "acc_rest_best",
           "turn_acc_rest_worst", "turn_acc_rest_best", "brake_at_speed_worst", "line_holds_share")
UNITS = {"speed_worst": "mm/s", "speed_best": "mm/s", "turn_worst": "deg/s", "turn_best": "deg/s",
         "acc_rest_worst": "mm/s^2", "acc_rest_best": "mm/s^2", "turn_acc_rest_worst": "deg/s^2",
         "turn_acc_rest_best": "deg/s^2", "brake_at_speed_worst": "mm/s^2", "line_holds_share": "share of directions"}
WORDS = {"speed_worst": "Tool speed, straight line, worst direction",
         "speed_best": "Tool speed, straight line, best direction",
         "turn_worst": "Tool turning speed, worst axis",
         "turn_best": "Tool turning speed, best axis",
         "acc_rest_worst": "Tool acceleration from rest, worst direction",
         "acc_rest_best": "Tool acceleration from rest, best direction",
         "turn_acc_rest_worst": "Tool turning acceleration from rest, worst axis",
         "turn_acc_rest_best": "Tool turning acceleration from rest, best axis",
         "brake_at_speed_worst": "Braking along the line at its top speed, worst of the directions that hold it",
         "line_holds_share": "Directions whose top speed can be held on the straight line"}


# ====================================================================== the maths (no model)
def directions():
    """The 26 unit directions of a 3 x 3 x 3 grid without its centre: the 6 axes, 12 edge and 8 corner diagonals."""
    grid = [(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) != (0, 0, 0)]
    out = np.asarray(grid, dtype=np.float64)
    return out / np.linalg.norm(out, axis=1)[:, None]


def reach(per_unit, limits):
    """How much of a motion the limits allow, when one unit of it needs `per_unit` of each joint:
    min_i (limits_i / |per_unit_i|). inf when it needs no joint at all."""
    need = np.abs(np.asarray(per_unit, dtype=np.float64))
    limits = np.asarray(limits, dtype=np.float64)
    moving = need > 1e-12
    if not np.any(moving):
        return float("inf")
    return float(np.min(limits[moving] / need[moving]))


def span(per_unit, offset, limits):
    """The interval (low, high) of s with |s * per_unit_i - offset_i| <= limits_i for every joint, or None when no s
    fits (a joint whose `per_unit` is 0 and whose `offset` alone is over its limit, or two joints that disagree)."""
    low, high = -np.inf, np.inf
    for g, h, lim in zip(np.asarray(per_unit, dtype=np.float64), np.asarray(offset, dtype=np.float64),
                         np.asarray(limits, dtype=np.float64)):
        if abs(g) <= 1e-12:
            if abs(h) > lim:
                return None
            continue
        a, b = (h - lim) / g, (h + lim) / g
        low, high = max(low, min(a, b)), min(high, max(a, b))
    if low > high:
        return None
    return float(low), float(high)


def twist_limits(jacobian, twists, vel_limits, acc_limits, jdot_qd=None):
    """What the joint limits allow along each unit twist at one pose (the module docstring's maths).

    jacobian: (m, n); twists: (k, m) unit task vectors; vel_limits / acc_limits: (n,) joint limits;
    jdot_qd(qd) -> (m,) = J' qd at this pose for joint speeds qd, or None to skip the at-speed part.

    Returns a dict of (k,) arrays: "speed" (0 for a twist the arm cannot make at this pose), "acc_rest", and with
    jdot_qd also "brake" (the deceleration available along the twist at its top speed; 0 when the line cannot be
    held there) and "holds" (1.0 when the top speed can be held on the line, else 0.0)."""
    jacobian = np.asarray(jacobian, dtype=np.float64)
    twists = np.asarray(twists, dtype=np.float64)
    inverse = np.linalg.pinv(jacobian)
    count = twists.shape[0]
    out = {"speed": np.zeros(count), "acc_rest": np.zeros(count)}
    if jdot_qd is not None:
        out["brake"], out["holds"] = np.zeros(count), np.zeros(count)
    for k in range(count):
        per_unit = inverse @ twists[k]
        if np.linalg.norm(jacobian @ per_unit - twists[k]) > REACHED_TOL:
            continue                                    # a blocked direction: everything stays 0
        out["speed"][k] = reach(per_unit, vel_limits)
        out["acc_rest"][k] = reach(per_unit, acc_limits)
        if jdot_qd is None or not np.isfinite(out["speed"][k]):
            continue
        bend = np.asarray(jdot_qd(out["speed"][k] * per_unit), dtype=np.float64)        # J' qd at the top speed
        offset = inverse @ bend
        if np.linalg.norm(jacobian @ offset - bend) > REACHED_TOL * max(1.0, float(np.linalg.norm(bend))):
            continue                                    # the joints cannot supply the line's bend at all: not held
        interval = span(per_unit, offset, acc_limits)
        if interval is not None and interval[0] <= 0.0 <= interval[1]:
            out["holds"][k] = 1.0
            out["brake"][k] = -interval[0]
    return out


def reached_in(values, share):
    """The value reached in at least `share` % of `values` (each counts once): their (100 - share)th percentile."""
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return None
    return float(np.percentile(values, 100.0 - share))


def voxel_medians(values, voxels):
    """One number per occupied cube: the median of the values of the poses in it (`voxels`: each pose's cube id)."""
    values = np.asarray(values, dtype=np.float64)
    voxels = np.asarray(voxels)
    order = np.argsort(voxels, kind="stable")
    ids, starts = np.unique(voxels[order], return_index=True)
    ends = np.append(starts[1:], order.size)
    out = np.empty(ids.size)
    for i in range(ids.size):
        out[i] = np.median(values[order[starts[i]:ends[i]]])
    return out


def voxel_id(position_m, size_m):
    """The id of the cube of side `size_m` a point (m, base frame) is in: one integer, the same for every point of
    a cube (up to 512 cubes each way from the origin)."""
    ix, iy, iz = (int(np.floor(c / size_m)) + 512 for c in position_m)
    return (ix * 1024 + iy) * 1024 + iz


def summary(values, voxels):
    """The report's numbers for one quantity over a set of poses: the value reached in each of SHARES of the poses
    and of the volume, the minimum, median and maximum, and how many poses and cubes it is from."""
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {"poses": 0, "voxels": 0}
    cubes = voxel_medians(values, voxels)
    return {"poses": int(values.size), "voxels": int(cubes.size),
            "of_poses": {str(s): reached_in(values, s) for s in SHARES},
            "of_volume": {str(s): reached_in(cubes, s) for s in SHARES},
            "min": float(np.min(values)), "median": float(np.median(values)), "max": float(np.max(values))}


def slices(coordinate_mm, values, size_mm=SLICE_MM):
    """The quantity by slices of a coordinate (mm): for each slice with poses, its bounds, how many poses, their
    median and the value reached in 90 % of them."""
    coordinate_mm = np.asarray(coordinate_mm, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    index = np.floor(coordinate_mm / size_mm).astype(np.int64)
    out = []
    for i in np.unique(index):
        chosen = values[index == i]
        out.append({"from_mm": float(i * size_mm), "to_mm": float((i + 1) * size_mm), "poses": int(chosen.size),
                    "median": float(np.median(chosen)), "reached_in_90": reached_in(chosen, 90)})
    return out


# ====================================================================== the guard (the robot's Pi)
def arm_enabled(state_path=None):
    """True when the runtime's shared state (STATE_PATH) says ENABLED; False when it says anything else or does not
    exist."""
    try:
        with open(state_path or STATE_PATH, "rb") as f:
            return f.read(64).replace(b"\x00", b"").strip() == b"ENABLED"
    except OSError:
        return False


def log_size(path):
    """The log's size in bytes (0 when it does not exist): where the guard starts reading."""
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


def slow_ticks(path, offset):
    """(warnings, critical, new offset): how many slow-loop lines the control loop's log gained after byte `offset`
    — LOOP_CRITICAL ones apart from the others (LOOP_DEGRADED warnings). Only the added bytes are read; a log that
    got shorter (rotated) is read from its start."""
    size = log_size(path)
    if size < offset:
        offset = 0
    if size == offset:
        return 0, 0, offset
    try:
        with open(path, "rb") as f:
            f.seek(offset)
            added = f.read(size - offset)
    except OSError:
        return 0, 0, offset
    critical = added.count(b"LOOP_CRITICAL")
    return added.count(b"LOOP_") - critical, critical, size


# ====================================================================== the model
def load_arm():
    """The planner's own model of the active arm + gripper, and what the map needs from the configuration:
    {robot (Pinocchio attached), collision (the self-collision model or None when switched off), lo / hi (soft joint
    limits, rad), vel / acc (EXEC's joint limits, rad/s and rad/s^2), near_singular(jacobian) -> bool, names}."""
    import config.xml_parser as read_xml
    from motion.ik_config import IKConfig
    from project_paths import GRIPPERS_DIR, ROBOTS_DIR, SYSTEM_XML
    from utility.pinocchio_attach import attach_pinocchio
    from utility.robot_factory import create_robot

    system = read_xml.load_system_config(SYSTEM_XML, ROBOTS_DIR)
    cfg = read_xml.load_full_robot_config(str(system["robot_xml_path"]), grippers_dir=GRIPPERS_DIR,
                                          active_gripper=system["active_gripper"])
    joints = int(cfg["joint_num"])
    robot = attach_pinocchio(create_robot(system["active_robot"], gripper_name=cfg.get("gripper_name", "")))
    collision = None
    if system["self_collision"]["enabled"]:
        from utility.self_collision import SelfCollisionModel, load_geometry
        robot_geo, tool_geo = load_geometry(ROBOTS_DIR, GRIPPERS_DIR, cfg)
        collision = SelfCollisionModel(robot, robot_geo, tool_geo, system["self_collision"],
                                       cfg["self_collision"]["pairs"] + cfg["gripper_collision"]["pairs"])
    ik = IKConfig()

    def near_singular(jacobian):
        values = np.linalg.svd(jacobian, compute_uv=False)
        low, high = float(np.min(values)), float(np.max(values))
        return bool(ik.is_singularity_warning(float("inf") if low <= 1e-12 else high / low, low))

    def limit(key):
        return np.asarray(cfg[key], dtype=np.float64)[:joints]

    return {"robot": robot, "collision": collision, "near_singular": near_singular,
            "lo": limit("software_joint_limit_negative"), "hi": limit("software_joint_limit_positive"),
            "vel": limit("exec_velocity_limit"), "acc": limit("exec_acceleration_limit"),
            "names": {"robot": str(system["active_robot"]), "gripper": str(system["active_gripper"] or "none")}}


def pose_row(arm, q, lin_twists, turn_twists):
    """One pose's numbers: (tool position in m, near-singular flag, the COLUMNS' values in their report units)."""
    robot = arm["robot"]
    pose, jacobian = robot.pinocchio_fkine_and_jacob0(q)

    def jdot_qd(qd):
        return robot.pinocchio_fkine_jacob0_jdot(q, qd)[2] @ qd

    lin = twist_limits(jacobian, lin_twists, arm["vel"], arm["acc"], jdot_qd)
    turn = twist_limits(jacobian, turn_twists, arm["vel"], arm["acc"])
    deg = 180.0 / np.pi
    held = lin["holds"] > 0.0                 # braking is rated over the directions whose top speed can be held
    row = (lin["speed"].min() * 1e3, lin["speed"].max() * 1e3, turn["speed"].min() * deg, turn["speed"].max() * deg,
           lin["acc_rest"].min() * 1e3, lin["acc_rest"].max() * 1e3,
           turn["acc_rest"].min() * deg, turn["acc_rest"].max() * deg,
           (lin["brake"][held].min() if held.any() else 0.0) * 1e3, lin["holds"].mean())
    return np.asarray(pose)[:3, 3].copy(), arm["near_singular"](jacobian), row


# ====================================================================== the run
def run(arm, samples, seed, chunk, pause_s, voxel_m, guard, rti_log, say=print, slow_allowed=0, backoff_s=BACKOFF_S):
    """Evaluate `samples` poses (uniform inside the soft joint limits, self-colliding ones skipped and not counted).
    Returns {values (poses x COLUMNS, float32), xyz (m), singular, voxels, done, skipped, stopped (a reason, or ""),
    slow_ticks (slow-tick warnings logged during the run)}.
    With `guard` it stops when the arm is ENABLED, when the control loop's log gains a LOOP_CRITICAL line, or at
    slow-tick warning number `slow_allowed` + 1; after a warning it rides through it waits `backoff_s`."""
    rng = np.random.default_rng(seed)
    dirs = directions()
    zeros = np.zeros_like(dirs)
    lin_twists, turn_twists = np.hstack([dirs, zeros]), np.hstack([zeros, dirs])
    values = np.zeros((samples, len(COLUMNS)), dtype=np.float32)
    xyz = np.zeros((samples, 3), dtype=np.float32)
    singular = np.zeros(samples, dtype=bool)
    voxels = np.zeros(samples, dtype=np.int64)
    done, skipped, stopped, slow = 0, 0, "", 0
    offset = log_size(rti_log)
    started = time.monotonic()
    while done < samples and not stopped:
        target = min(samples, done + chunk)
        while done < target:
            q = rng.uniform(arm["lo"], arm["hi"])
            if arm["collision"] is not None and arm["collision"].check(q, "planner"):
                skipped += 1
                continue
            position, flag, row = pose_row(arm, q, lin_twists, turn_twists)
            values[done], xyz[done], singular[done] = row, position, flag
            voxels[done] = voxel_id(position, voxel_m)
            done += 1
        if guard:
            if arm_enabled():
                stopped = "the arm was ENABLED"
            warnings, critical, offset = slow_ticks(rti_log, offset)
            slow += warnings
            if critical:
                stopped = "the control loop logged LOOP_CRITICAL"
            elif slow > slow_allowed:
                stopped = "the control loop logged a slow tick (LOOP_)"
            elif warnings and not stopped and done < samples:
                say(f"{done} / {samples} poses: slow tick {slow} of {slow_allowed} allowed, waiting {backoff_s:g} s")
                time.sleep(backoff_s)
        if done % (chunk * 10) == 0 or done == samples or stopped:
            say(f"{done} / {samples} poses, {skipped} self-colliding skipped, {time.monotonic() - started:.0f} s")
        if pause_s > 0 and done < samples and not stopped:
            time.sleep(pause_s)
    return {"values": values[:done], "xyz": xyz[:done], "singular": singular[:done], "voxels": voxels[:done],
            "done": done, "skipped": skipped, "stopped": stopped, "slow_ticks": slow}


def build_report(arm, result, settings):
    """Every number of the study as one JSON-friendly dict (see the module docstring's "What it reports")."""
    values, xyz, singular, voxels = result["values"], result["xyz"], result["singular"], result["voxels"]
    clear = ~singular
    radius_mm = np.hypot(xyz[:, 0], xyz[:, 1]) * 1e3
    height_mm = xyz[:, 2] * 1e3
    quantities = {}
    for i, name in enumerate(COLUMNS):
        quantities[name] = {"what": WORDS[name], "unit": UNITS[name],
                            "all_poses": summary(values[:, i], voxels),
                            "without_near_singular": summary(values[clear, i], voxels[clear])}
    speed = values[:, COLUMNS.index("speed_worst")]
    deg = 180.0 / np.pi
    return {"made_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "robot": arm["names"]["robot"], "gripper": arm["names"]["gripper"], "settings": settings,
            "poses": int(result["done"]), "self_colliding_skipped": int(result["skipped"]),
            "near_singular": int(np.count_nonzero(singular)), "stopped_early": result["stopped"],
            "slow_ticks": int(result.get("slow_ticks", 0)),
            "limits": {"soft_low_deg": (arm["lo"] * deg).round(3).tolist(),
                       "soft_high_deg": (arm["hi"] * deg).round(3).tolist(),
                       "exec_velocity_deg_s": (arm["vel"] * deg).round(3).tolist(),
                       "exec_acceleration_deg_s2": (arm["acc"] * deg).round(3).tolist()},
            "shares": list(SHARES), "quantities": quantities,
            "speed_worst_by_radius": slices(radius_mm, speed), "speed_worst_by_height": slices(height_mm, speed)}


def report_text(report):
    """The one-page report (Markdown) of build_report's dict."""
    lines = [f"# Cartesian limits map: {report['robot']} + {report['gripper']}", "",
             f"Made {report['made_utc']} by tools/cartesian_limits_map.py. {report['poses']} poses inside the soft "
             f"joint limits ({report['self_colliding_skipped']} self-colliding ones skipped), "
             f"{report['near_singular']} of them near a singularity (the planner's warning threshold)."]
    if report["stopped_early"]:
        lines.append(f"**STOPPED EARLY: {report['stopped_early']}.** The numbers are from the poses done.")
    lines += ["", "Joint limits used (EXEC's): speed "
              + ", ".join(f"{v:g}" for v in report["limits"]["exec_velocity_deg_s"]) + " deg/s; acceleration "
              + ", ".join(f"{v:g}" for v in report["limits"]["exec_acceleration_deg_s2"]) + " deg/s^2.", "",
              "Each cell: the value reached in AT LEAST that share of the workspace. \"Volume\": every occupied "
              f"{report['settings']['voxel_mm']:g} mm cube counts once; \"poses\": every sampled pose counts once.", ""]
    for title, key in (("All poses", "all_poses"), ("Without the near-singular poses", "without_near_singular")):
        lines += [f"## {title}", "",
                  "| Quantity | Unit | " + " | ".join(f"{s} % volume" for s in report["shares"]) + " | "
                  + " | ".join(f"{s} % poses" for s in report["shares"]) + " | min | median | max |",
                  "|---|---|" + "---|" * (2 * len(report["shares"]) + 3)]
        for name in COLUMNS:
            q = report["quantities"][name]
            s = q[key]
            if not s.get("poses"):
                continue
            cells = [f"{s['of_volume'][str(x)]:.3g}" for x in report["shares"]]
            cells += [f"{s['of_poses'][str(x)]:.3g}" for x in report["shares"]]
            cells += [f"{s['min']:.3g}", f"{s['median']:.3g}", f"{s['max']:.3g}"]
            lines.append(f"| {q['what']} | {q['unit']} | " + " | ".join(cells) + " |")
        lines.append("")
    for title, key in (("Tool speed (worst direction, mm/s) by radius from J1's axis", "speed_worst_by_radius"),
                       ("Tool speed (worst direction, mm/s) by height above the base", "speed_worst_by_height")):
        lines += [f"## {title}", "", "| From (mm) | To (mm) | Poses | Median | Reached in 90 % |", "|---|---|---|---|---|"]
        lines += [f"| {r['from_mm']:g} | {r['to_mm']:g} | {r['poses']} | {r['median']:.3g} | {r['reached_in_90']:.3g} |"
                  for r in report[key]]
        lines.append("")
    lines += ["Not considered: the table and the cell's zones (see the height slices), the payload, motor torque "
              "(the joint acceleration limits stand for it), jerk.", ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="What tool speed and acceleration the joint limits allow, over the "
                                                 "workspace (a study; nothing moves).")
    parser.add_argument("--samples", type=int, default=60000, help="poses to evaluate (default 60000)")
    parser.add_argument("--seed", type=int, default=1, help="the random sequence (default 1)")
    parser.add_argument("--chunk", type=int, default=500, help="poses between two guard checks (default 500)")
    parser.add_argument("--pause", type=float, default=0.2, help="seconds slept after each chunk (default 0.2)")
    parser.add_argument("--voxel-mm", type=float, default=50.0, help="cube size for 'of the volume' (default 50)")
    parser.add_argument("--out", default=os.path.join(_root, "temp_data", "cartesian_limits"),
                        help="output folder (default temp_data/cartesian_limits/)")
    parser.add_argument("--no-guard", action="store_true", help="do not watch the arm's state and the loop's log")
    parser.add_argument("--rti-log", default=os.path.join(_root, "logs", "RTI.log"),
                        help="the control loop's log the guard watches (default logs/RTI.log)")
    parser.add_argument("--slow-ticks", type=int, default=0,
                        help="slow-tick warnings to ride through, 30 s wait after each (default 0: the first stops)")
    args = parser.parse_args(argv)
    if args.samples < 1 or args.chunk < 1 or args.voxel_mm <= 0 or args.pause < 0 or args.slow_ticks < 0:
        parser.error("--samples and --chunk must be at least 1, --voxel-mm above 0, --pause and --slow-ticks not "
                     "negative")
    if not args.no_guard and arm_enabled():
        print("REFUSED: the arm is ENABLED. Disable it first (or --no-guard on a PC without the runtime).")
        return 2
    try:
        os.nice(19)
    except OSError:
        pass
    arm = load_arm()
    settings = {"samples": args.samples, "seed": args.seed, "voxel_mm": args.voxel_mm, "directions": 26}
    result = run(arm, args.samples, args.seed, args.chunk, args.pause, args.voxel_mm / 1e3, not args.no_guard,
                 args.rti_log, slow_allowed=args.slow_ticks)
    if result["done"] == 0:
        print(f"Nothing evaluated: {result['stopped']}.")
        return 1
    report = build_report(arm, result, settings)
    os.makedirs(args.out, exist_ok=True)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S")
    base = os.path.join(args.out, f"{report['robot']}_{report['gripper']}_{stamp}")
    with open(base + ".json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    with open(base + ".md", "w", encoding="utf-8") as f:
        f.write(report_text(report))
    print(f"Wrote {base}.json and {base}.md" + (f"  (STOPPED EARLY: {result['stopped']})" if result["stopped"] else ""))
    return 0 if not result["stopped"] else 3


if __name__ == "__main__":
    sys.exit(main())
