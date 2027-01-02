#!/usr/bin/env python3
"""robots/<robot>_actuators.json — the joints' actuator values for simulators — from the robot XML
(TODO/actuator_model_plan.md, docs/actuator_model.md; the model: sim/actuator_model.py).

    .venv/bin/python tools/make_actuator_file.py            # write the file for the active robot
    .venv/bin/python tools/make_actuator_file.py --check    # exit 1 if the file is missing or not what the XML gives
    .venv/bin/python tools/make_actuator_file.py --print    # the table, readable; writes nothing

The file is GENERATED: change the robot XML (gains, limits, friction, gear ratios), the robot .py (rotor inertias) or
MOTORS / TRANSMISSIONS below, then run this again — never edit the file. A simulator on another computer needs only the file and
sim/actuator_model.py (numpy), not the XML parser or the robot class.

It reads the robot XML and builds the robot object once (a few seconds, ~200 MB): no arm, no shared memory.
"""
from __future__ import annotations

import argparse
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

from sim import actuator_model as am  # noqa: E402

# The joints' names in the robot's description package (URDF and MJCF alike), in the robot's joint order: how a
# simulator finds each joint. A robot without an entry gets a file without them.
MODEL_JOINT_NAMES = {
    "PAR6": ["base_joint", "shoulder_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"],
}

# Each joint's motor: phase resistance (ohm), phase inductance (H), pole pairs — its datasheet (2026-12-19). Only
# simulators use them, so they are here and not in the robot XML; J2-J6's current-loop gains in the XML (KPIQ / KIIQ)
# were computed from the same values (checked 2026-12-19). A robot without an entry gets a file without a voltage limit.
MOTORS = {
    "PAR6": [(1.6, 0.0030, 50)] * 3 + [(1.1, 0.0026, 50)] * 2 + [(3.7, 0.0045, 50)],
}

# Each joint's GIVE between its motor and its link: (stiffness Nm/rad, damping Nm s/rad) at the joint; 0, 0 = rigid
# (sim/actuator_model.py's module docstring). Measured 2026-12-28 on one arm with small sines on the speed and torque
# commands in hard RTI, at two poses: the frequencies at which the motor's response dips (the links swinging on their
# springs) give the stiffness, how sharp the dips are the damping. Small-motion values: moves of a few hundredths of a
# degree under the arm's own weight. Only simulators use them, so they are here and not in the robot XML. A robot
# without an entry gets a file of rigid joints.
TRANSMISSIONS = {
    "PAR6": [(0.0, 0.0), (320.0, 1.0), (120.0, 1.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)],
}


def table_from_config() -> dict:
    """The actuator table of the active robot (config/system.xml), from its XML and its robot class."""
    from config import xml_parser as xp
    from project_paths import GRIPPERS_DIR, ROBOTS_DIR, SYSTEM_XML
    from utility.robot_factory import create_robot

    system = xp.load_system_config(SYSTEM_XML, ROBOTS_DIR)
    cfg = xp.load_full_robot_config(str(system["robot_xml_path"]), grippers_dir=GRIPPERS_DIR,
                                    active_gripper=system["active_gripper"])
    robot = create_robot(cfg["robot_name"], "Flange")       # the rotor inertias do not depend on the tool
    n = int(cfg["joint_num"])
    table = am.build_table(cfg, [float(link.Jm) for link in robot.links[:n]], motors=MOTORS.get(cfg["robot_name"]),
                           transmissions=TRANSMISSIONS.get(cfg["robot_name"]))
    names = MODEL_JOINT_NAMES.get(table["robot"])
    if names is not None:
        if len(names) != n:
            raise ValueError(f"MODEL_JOINT_NAMES['{table['robot']}'] has {len(names)} names for {n} joints")
        table["model_joint_names"] = list(names)
    return table


def file_path(table: dict) -> str:
    return os.path.join(_ROOT, "robots", f"{table['robot']}_actuators.json")


def describe(table: dict) -> str:
    """The table as text: one row per value, one column per joint."""
    n = table["joint_count"]
    lines = [f"{table['robot']}: {n} joints, drive loop {table['loop_hz']:.0f} Hz",
             f"{'':28s}" + "".join(f"{'J' + str(i + 1):>12s}" for i in range(n))]
    for key in am.PER_JOINT + tuple(k for k in am.OPTIONAL_PER_JOINT if k in table["joints"]):
        lines.append(f"{key:28s}" + "".join(f"{v:12.5g}" for v in table["joints"][key]))
    lines.append("as plain MuJoCo values (the reduced law):")
    for key, values in am.mujoco_values(table).items():
        lines.append(f"  {key:26s}" + "".join(f"{v:12.5g}" for v in values))
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Write robots/<robot>_actuators.json from the robot XML.")
    parser.add_argument("--check", action="store_true", help="compare the file with the XML; write nothing")
    parser.add_argument("--print", dest="show", action="store_true", help="print the table; write nothing")
    args = parser.parse_args()
    table = table_from_config()
    path = file_path(table)
    if args.show:
        print(describe(table))
        return 0
    if args.check:
        if not os.path.exists(path):
            print(f"MISSING: {path} — run tools/make_actuator_file.py")
            return 1
        if not am.same_table(am.load_table(path), table):
            print(f"STALE: {path} is not what the robot XML gives — run tools/make_actuator_file.py")
            return 1
        print(f"OK: {path} matches the robot XML")
        return 0
    am.save_table(table, path)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
