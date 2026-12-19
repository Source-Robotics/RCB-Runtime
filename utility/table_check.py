"""The loop tuner's table check (2026-12-02): how far above the table the arm's lowest point stays over every pose a
tuner test will pass through. Written after J2's speed test drove the gripper into the table (2026-12-01,
TODO/gains_tuning_plan.md, T3): the test checked the soft limits and, through the jog, self-collision — never the cell.

The table: the plane the arm's base stands on — the lowest point of the base's own collision pieces (z = 0 on PAR6) —
taken as infinite (the floor, and anything past the table's edge, are below it anyway). A test's sweep must keep
CLEARANCE_M above it (the user, 2026-12-02: 20 mm). Only the tuner uses this: normal operation is not checked here —
the cell's zones (config/cells/, docs/safety_zones.md) do that once a cell is configured (the user: later).

The arm: the self-collision model's convex pieces (robots/<robot>_collision.json and the active gripper's file, the
jaws swept over their whole stroke), placed exactly as utility/self_collision places them, on RTI's Pinocchio FK model.
The lowest point of a convex piece is its lowest vertex, and the pieces contain the links' surfaces (proven against the
CAD meshes): never optimistic. Checked against the crash: from standby the model puts the gripper on the table at J2
-55 deg; the real contact came at about -47 deg, and runs to -51 deg did not touch (the model ~2 cm on the safe side).

Poses are joint angles in DEGREES, as the robot reports them (get_joints).
"""
from __future__ import annotations

import math

import numpy as np

CLEARANCE_M = 0.020        # the user, 2026-12-02
SWEEP_STEP_DEG = 0.5       # poses checked along a sweep: 0.5 deg is ~5 mm at the arm's reach
OVERRUN_DEG = 3.0          # a test's joint may run this far past its planned ends (the jog's stop lands within a poll's
                           # travel; a joint overshoots its target a little before it settles)


def load_model(system_xml=None, robots_dir=None, grippers_dir=None, gripper=None) -> dict:
    """The table check's model for the robot and the ACTIVE gripper of config/system.xml (`gripper`: another one, by
    its file name without .xml). Raises when the robot or the gripper has no collision pieces: a tool the check
    cannot see is never assumed clear."""
    import config.xml_parser as xp
    from project_paths import GRIPPERS_DIR, ROBOTS_DIR, SYSTEM_XML
    from utility.pinocchio_attach import _build_pinocchio_model, _link_transform
    from utility.robot_factory import create_robot
    from utility.self_collision import FRAME_NAMES, N_FRAMES, PAR6_NAMES, load_geometry
    system_xml, robots_dir, grippers_dir = system_xml or SYSTEM_XML, robots_dir or ROBOTS_DIR, grippers_dir or GRIPPERS_DIR
    sysc = xp.load_system_config(system_xml, robots_dir)
    gripper = gripper or sysc.get("active_gripper")
    cfg = xp.load_full_robot_config(str(sysc["robot_xml_path"]), grippers_dir=grippers_dir, active_gripper=gripper)
    robot_geo, tool_geo = load_geometry(robots_dir, grippers_dir, cfg)
    if tool_geo is None:
        raise FileNotFoundError(f"the gripper XML ({cfg.get('gripper_name') or gripper}) names no <collision file=...>: "
                                "the table check cannot see the tool")
    robot = create_robot(sysc["active_robot"], gripper_name=cfg.get("gripper_name", ""))
    model, data, _ = _build_pinocchio_model(robot)
    placements = [np.eye(4)] + [_link_transform(link.d, link.a, link.alpha) for link in robot.links[:5]] + [np.eye(4)]
    verts = []                                       # per frame: every piece's hull vertices, stacked (lowest = lowest)
    for k in range(N_FRAMES):
        pieces = tool_geo.get("pieces", []) if k == 6 else robot_geo["links"][str(k)]["pieces"]
        verts.append(np.vstack([np.asarray(pc["verts"], dtype=np.float64) for pc in pieces]) if pieces
                     else np.zeros((0, 3)))
    tm = {"model": model, "data": data, "placements": placements, "verts": verts, "gripper": gripper,
          "names": PAR6_NAMES if str(sysc["active_robot"]).upper().startswith("PAR6") else FRAME_NAMES,
          "nq": int(model.nq)}
    tm["table_z"] = float((placements[0][2, :3] @ verts[0].T + placements[0][2, 3]).min()) if len(verts[0]) else 0.0
    return tm


def lowest(tm: dict, q_deg) -> tuple[float, int]:
    """(height of the arm's lowest point above the table, m; the frame it is on: 1 = link 1 ... 6 = the tool) at
    joint angles q_deg. The base (frame 0) is not counted: it stands on the table."""
    import pinocchio as pin
    q = np.radians(np.asarray(q_deg, dtype=np.float64)[:tm["nq"]])
    pin.forwardKinematics(tm["model"], tm["data"], q)
    best, which = math.inf, -1
    for k in range(1, len(tm["verts"])):
        v = tm["verts"][k]
        if not len(v):
            continue
        T = tm["data"].oMi[k].homogeneous @ tm["placements"][k]
        z = float((T[2, :3] @ v.T).min() + T[2, 3])
        if z < best:
            best, which = z, k
    return best - tm["table_z"], which


def sweep_clearance(tm: dict, poses) -> tuple[float, int, str]:
    """The smallest height above the table over a list of poses (deg): (metres, the pose's index, the link's name)."""
    best, at, frame = math.inf, -1, -1
    for i, q in enumerate(poses):
        h, k = lowest(tm, q)
        if h < best:
            best, at, frame = h, i, k
    return best, at, (tm["names"][frame] if frame >= 0 else "?")


def joint_sweep(start_deg, joint, a_deg, b_deg, overrun_deg=OVERRUN_DEG, step_deg=SWEEP_STEP_DEG) -> list:
    """The poses of a test that moves only `joint` (1-based) between a_deg and b_deg, the others where start_deg has
    them: from the lower end - overrun_deg to the upper end + overrun_deg, every step_deg (both ends included)."""
    i = int(joint) - 1
    lo, hi = min(a_deg, b_deg) - overrun_deg, max(a_deg, b_deg) + overrun_deg
    n = max(1, int(math.ceil((hi - lo) / step_deg)))
    out = []
    for s in range(n + 1):
        q = [float(x) for x in start_deg]
        q[i] = lo + (hi - lo) * s / n
        out.append(q)
    return out


def line_sweep(a_deg, b_deg, step_deg=SWEEP_STEP_DEG) -> list:
    """The poses along the straight line in joint space from a_deg to b_deg (a synchronised joint move), no joint
    more than step_deg between two (both ends included)."""
    a, b = np.asarray(a_deg, dtype=np.float64), np.asarray(b_deg, dtype=np.float64)
    n = max(1, int(math.ceil(float(np.max(np.abs(b - a))) / step_deg)))
    return [list(a + (b - a) * s / n) for s in range(n + 1)]
