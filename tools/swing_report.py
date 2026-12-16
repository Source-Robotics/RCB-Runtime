#!/usr/bin/env python3
"""Do the joints swing when the arm stops, or when a pushed joint is let go? Read from a telemetry capture
(2026-12-15, TODO/pd_mode_plan.md). It only reads files: the arm is not touched. The method: utility/swing.py.

    cd ~/Desktop/RCB-Runtime && .venv/bin/python tools/swing_report.py                  # the newest capture
    cd ~/Desktop/RCB-Runtime && .venv/bin/python tools/swing_report.py FILE.npz         # a capture or an incident
    cd ~/Desktop/RCB-Runtime && .venv/bin/python tools/swing_report.py --all            # every joint, also the quiet ones
    cd ~/Desktop/RCB-Runtime && .venv/bin/python tools/swing_report.py --inertia        # + the inertia a PD swing shows
                                                                                        #   against the robot model's

Recording: robot.capture_telemetry(20, "pd_j3"), then move and stop, or push a joint a few degrees and let go at once;
leave it alone until it is at rest before the next push. Each event prints the joints that moved or swung: where they
came to rest, how far they went past it, how often they turned around, the frequency and the damping (friction
included). More than one turn is marked; a swing that does not shrink says so.

--inertia loads the robot model (~10 s, ~300 MB): not while the arm moves. --payload KG: the mass it carried.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

from utility import swing  # noqa: E402

NEED = ("j_p", "j_pc", "j_sc", "m_pc", "tick", "timestamp")


def newest_capture(directory) -> Path | None:
    files = [p for p in Path(directory).glob("*.npz") if not p.name.endswith(".tmp.npz")]
    return max(files, key=lambda p: p.stat().st_mtime) if files else None


def load(path) -> dict:
    """The channels this report uses. ValueError when the file lacks one."""
    with np.load(path, allow_pickle=False) as z:
        missing = [k for k in NEED if k not in z.files]
        if missing:
            raise ValueError(f"{path}: no channel {', '.join(missing)} (a telemetry capture or an incident is needed)")
        return {k: z[k] for k in NEED + ("m_pd", "m_KP", "m_KD") if k in z.files}


def tick_s(rec) -> float:
    """Seconds per control tick, from the stamps (a dropped row does not matter)."""
    span = float(rec["tick"][-1] - rec["tick"][0])
    return float(rec["timestamp"][-1] - rec["timestamp"][0]) / span if span > 0 else 0.004


def joint_gain_factor() -> np.ndarray:
    """Nm/rad per (mA per encoder tick), per joint: a drive's KP -> the joint's stiffness, KD -> its damping."""
    from tools.make_actuator_file import table_from_config
    joints = table_from_config()["joints"]
    return np.asarray(joints["ticks_per_rad"]) * np.asarray(joints["nm_per_ma"])


def model_inertia(q_rad, payload_kg=0.0) -> np.ndarray:
    """The robot model's inertia at each joint (kg m^2, rotors included), the others held still."""
    import pinocchio as pin

    from config import xml_parser as xp
    from project_paths import GRIPPERS_DIR, ROBOTS_DIR, SYSTEM_XML
    from tools.make_actuator_file import table_from_config
    from utility.payload import PayloadModel
    from utility.pinocchio_attach import build_pinocchio_dynamics
    from utility.robot_factory import create_robot
    system = xp.load_system_config(SYSTEM_XML, ROBOTS_DIR)
    cfg = xp.load_full_robot_config(str(system["robot_xml_path"]), grippers_dir=GRIPPERS_DIR,
                                    active_gripper=system["active_gripper"])
    robot = create_robot(cfg["robot_name"], system["active_gripper"])
    if payload_kg > 0.0:
        PayloadModel(robot).apply(payload_kg, (0.0, 0.0, 0.0))
    model, _tool = build_pinocchio_dynamics(robot)
    mass = pin.crba(model, model.createData(), np.asarray(q_rad, dtype=np.float64))
    return np.diag(mass) + np.asarray(table_from_config()["joints"]["armature_kgm2"])


def format_event(e, rec, show_all=False) -> list[str]:
    """The event's lines: what happened, then one row per joint that moved, was pushed or swung."""
    law = {None: "PID or PD: not in this file", True: "PD", False: "PID"}[e["pd"]]
    names = "+".join(f"J{j + 1}" for j in e["joints"]) or "-"
    what = f"stopped (up to {e['speed_dps']:.0f} deg/s)" if e["kind"] == "stop" else "let go"
    lines = [f"tick {int(rec['tick'][e['at']])}: {names} {what}, {law}",
             "        rest off    past by   turns   frequency   damping"]
    for j, m in enumerate(e["per_joint"]):
        if not (show_all or j in e["joints"] or m["turns"]):
            continue
        f = f"{m['freq_hz']:6.1f} Hz" if math.isfinite(m["freq_hz"]) else "        -"
        z = f"{m['damping']:7.2f}" if math.isfinite(m["damping"]) else "      -"
        note = ("   <-- DOES NOT SHRINK: put the old gains back" if m["keeps"] else
                "   <-- swings" if m["turns"] > 1 else "")
        lines.append(f"   J{j + 1}  {m['rest_deg']:+7.2f}°  {m['past_deg']:7.2f}°  {m['turns']:6d}  {f}  {z}{note}")
    together = swing.shared_swing(e)
    if together:
        f_mid = float(np.median([e["per_joint"][j]["freq_hz"] for j in together]))
        lines.append(f"   {', '.join(f'J{j + 1}' for j in together)} swing together at {f_mid:.1f} Hz: the whole arm, "
                     "not one joint")
    return lines


def inertia_lines(events, rec, payload_kg) -> list[str]:
    """Per let-go in PD with a swing: the inertia its frequency shows, and the model's."""
    if "m_KP" not in rec:
        return ["no drive gains in this file: no inertia"]
    factor = joint_gain_factor()
    lines = []
    for e in events:
        for j in e["joints"]:
            m = e["per_joint"][j]
            if e["kind"] != "let go" or not e["pd"] or not math.isfinite(m["freq_hz"]):
                continue
            k = float(rec["m_KP"][e["at"], j]) * factor[j]
            got = swing.inertia_from_swing(k, m["freq_hz"], m["damping"])
            model = model_inertia(rec["j_p"][e["at"], :6], payload_kg)[j]
            lines.append(f"   tick {int(rec['tick'][e['at']])} J{j + 1}: stiffness {k:.1f} Nm/rad, inertia {got:.4f} "
                         f"kg m² from the swing, {model:.4f} in the model: {got / model:.1f} x")
    return lines or ["no pushed joint swung in PD: the inertia cannot be read (it is damped well enough to hide it)"]


def main() -> int:
    ap = argparse.ArgumentParser(description="How the joints swing after a stop or a let-go, from a telemetry capture")
    ap.add_argument("file", nargs="?", help="a capture or incident .npz (default: the newest capture)")
    ap.add_argument("--all", action="store_true", help="list every joint of every event")
    ap.add_argument("--inertia", action="store_true", help="the inertia each PD swing shows, against the model's")
    ap.add_argument("--payload", type=float, default=0.0, metavar="KG", help="with --inertia: the mass it carried")
    args = ap.parse_args()
    path = Path(args.file) if args.file else newest_capture(Path(_ROOT) / "temp_data" / "captures")
    if path is None:
        print("no capture in temp_data/captures: record one with robot.capture_telemetry(20, 'pd_j3')")
        return 2
    try:
        rec = load(path)
    except (OSError, ValueError) as e:
        print(e)
        return 2
    events = swing.analyse(rec, tick_s(rec))
    print(path)
    if not events:
        print("no stop and no let-go in it (the arm must be held by a position command: JOG, EXEC or RTI)")
        return 0
    for e in events:
        print("\n" + "\n".join(format_event(e, rec, args.all)))
    if args.inertia:
        print("\nInertia\n" + "\n".join(inertia_lines(events, rec, args.payload)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
