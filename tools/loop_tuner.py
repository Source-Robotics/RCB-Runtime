#!/usr/bin/env python3
"""The loop tuner as a page of its own (2026-11-30, TODO/gains_tuning_plan.md): one joint's control loops seen and
tuned on the arm, with the runtime UP. The page itself is gui_loop_tuner.py — the dashboard's "Loop tuner" tab is the
same page.

    cd ~/Desktop/RCB-Runtime && .venv/bin/python tools/loop_tuner.py          # then open http://<the robot>:8083

Run it ON the robot (it watches each joint's motor current in RTI's shared memory) while the runtime's service runs:
it talks to the runtime as a client (port 29000), like a program of yours; it never touches the CAN bus. The bench
tool for a free motor with the runtime DOWN is tools/tune_motor_gui.py (port 8082).

Like the dashboard, the page has no login: use it on an isolated network.

    --port N          the page's port (8083)
    --robot-port N    the runtime's command port (29000)
"""
from __future__ import annotations

import argparse
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

DEFAULT_PORT = 8083


def load_xml_cfg():
    """The active robot's configuration, as the dashboard loads it (the XML's gains per joint)."""
    from config.xml_parser import load_full_robot_config, load_system_config
    from project_paths import GRIPPERS_DIR, ROBOTS_DIR, SYSTEM_XML
    sys_cfg = load_system_config(SYSTEM_XML, ROBOTS_DIR)
    return load_full_robot_config(str(sys_cfg["robot_xml_path"]), grippers_dir=GRIPPERS_DIR,
                                  active_gripper=sys_cfg["active_gripper"])


def main():
    ap = argparse.ArgumentParser(description="The loop tuner's page (the runtime up)")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT, help="the page's port")
    ap.add_argument("--robot-port", type=int, default=29000, help="the runtime's command port")
    args = ap.parse_args()

    from nicegui import app, ui

    import gui_loop_tuner
    xml_cfg = load_xml_cfg()
    kpp = xml_cfg.get("motor_KPP")
    joint_num = len(kpp) if kpp is not None else 6
    model = gui_loop_tuner.get_model(xml_cfg, joint_num=joint_num)
    model.port = args.robot_port
    app.on_shutdown(model.close)

    @ui.page("/")
    def page():
        with ui.column().classes("w-full p-3 gap-2"):
            gui_loop_tuner.add_loop_tuner(model)

    # Every interface, like the dashboard (no login either): for an isolated network.
    ui.run(host="0.0.0.0", port=args.port, title="Loop tuner", reload=False, show=False)  # nosec B104


if __name__ in {"__main__", "__mp_main__"}:
    main()
