"""The robot's named poses (2026-11-30, TODO/named_poses_plan.md): the joint angles the arm can be sent to by name.

One place turns the robot XML into the name -> joint angles table that the executor serves (`get_named_poses`), the
dashboard's Go to and the dry-run client use. Each pose has ONE source in the robot XML:

    <poses><pose name="...">   standby, dh_reference and any other name (robot.py parses it into cfg["poses"])
    <park_pose>                park: kept where it always was, so an older runtime still finds it
    <calibration_screw_rad>    master: each joint's calibration screw, the mechanical reference (none when a joint
                               has no screw)

PAR6 (the user, on the arm, 2026-11-30): standby [0, -105, 165, 0, -40, 180] (the forearm level, J2 clear of its
gravity balance point, where homing ends), park [0, -134, 116, 0, -30, 180] (folded 2 deg inside J2 / J3's soft
limits: with the motors off they sink onto their stops), dh_reference [0, -90, 180, 0, 0, 180] (the maths and the
figures), master [90, -90, 180, 0, 0, 180] (the calibration screws).
"""
from __future__ import annotations

import math

# The order the poses are listed in (the rest follow, by name).
ORDER = ("standby", "park", "dh_reference", "master")

# Names whose source is another element: a <pose> with one of these names is ignored by the parser.
RESERVED = frozenset({"park", "master"})


def named_poses_rad(cfg: dict) -> dict[str, list[float]]:
    """Every named pose of a loaded robot config (config.xml_parser.load_full_robot_config), in radians, in ORDER."""
    n = int(cfg["joint_num"])
    out: dict[str, list[float]] = {}
    for name, q in (cfg.get("poses") or {}).items():
        out[name] = [float(v) for v in q]
    park = cfg.get("park_pose")
    if park:
        out["park"] = [float(v) for v in park]
    screws = cfg.get("calibration_screw_rad")
    if screws is not None and len(screws) >= n:
        q = [float(v) for v in list(screws)[:n]]
        if all(math.isfinite(v) for v in q):
            out["master"] = q
    return {k: out[k] for k in sorted(out, key=lambda k: (ORDER.index(k) if k in ORDER else len(ORDER), k))}


def named_poses_deg(cfg: dict) -> dict[str, list[float]]:
    """named_poses_rad in degrees, rounded to 1e-4 deg: the XML stores radians to 7 decimals (5e-8 rad = 3e-6 deg), so
    -105 deg reads -105.0 and not -104.999999; 1e-4 deg is far below anything a joint can position to."""
    return {k: [round(math.degrees(v), 4) for v in q] for k, q in named_poses_rad(cfg).items()}
