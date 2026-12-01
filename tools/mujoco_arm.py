#!/usr/bin/env python3
"""The arm in MuJoCo with OUR actuator values (TODO/actuator_model_plan.md phase 1, docs/actuator_model.md).

FOR A PC, not for the robot's Pi (no simulator is installed there). It needs numpy and mujoco, the robot's
description package, and from this repository only this file, sim/actuator_model.py and
robots/<robot>_actuators.json.

    python tools/mujoco_arm.py check --scene "<description package>/mujoco/par6/scene_msg.xml"
    python tools/mujoco_arm.py check --scene ... --view      # the same in the viewer, about real time

WRITTEN 2026-12-01 AND NOT RUN YET (the Pi has no MuJoCo): the first run on a PC is its test.

What load_arm() does to the model — in memory, the description package's files are not touched:
  - each arm joint gets the actuator file's armature, damping (viscous friction) and frictionloss (Coulomb friction)
  - each arm joint's actuator becomes a plain torque motor, limited to the joint's torque limit
  - the physics steps at the drive's loop rate (1 / 6250 s), contacts off unless asked for
step() is then one loop of the drives (sim.actuator_model.DriveLoops: position P -> speed PI -> torque, on the
drive's own speed estimate and the encoder's ticks) and one physics step, with the friction budget (coulomb +
load x |gravity torque|) written into the model for that step.

Joint values here are the MODEL's (the description package's zero), not the robot's own.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

from sim import actuator_model as am  # noqa: E402

# check's pose, MODEL joint values in degrees: PAR6's standby (the robot's own [0, -105, 165, 0, -40, 180])
CHECK_POSE_DEG = {"PAR6": [0.0, -15.0, -15.0, 0.0, -40.0, 0.0]}
MOVE_RAD, MOVE_S, SETTLE_S = 0.2, 0.4, 0.3


def load_arm(scene: str, actuator_file: str, contacts: bool = False) -> dict:
    """The scene compiled, with the actuator file's values written into it. Returns the handles step() needs:
    model, data, table, dof / qadr / act (each arm joint's velocity index, position index and actuator), loops."""
    import mujoco

    table = am.load_table(actuator_file)
    names = table.get("model_joint_names")
    if not names:
        raise ValueError(f"{actuator_file} names no model joints: this robot has no entry in "
                         "tools/make_actuator_file.py's MODEL_JOINT_NAMES")
    model = mujoco.MjModel.from_xml_path(str(scene))
    n = int(table["joint_count"])
    dof, qadr, act = np.zeros(n, dtype=int), np.zeros(n, dtype=int), np.zeros(n, dtype=int)
    for i, name in enumerate(names):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            raise ValueError(f"{scene} has no joint '{name}'")
        dof[i], qadr[i] = model.jnt_dofadr[jid], model.jnt_qposadr[jid]
        mine = [a for a in range(model.nu) if int(model.actuator_trntype[a]) == int(mujoco.mjtTrn.mjTRN_JOINT)
                and int(model.actuator_trnid[a, 0]) == jid]
        if len(mine) != 1:
            raise ValueError(f"joint '{name}' has {len(mine)} actuators in {scene}; one is expected")
        act[i] = mine[0]
    values = am.mujoco_values(table)
    model.dof_armature[dof] = values["armature"]
    model.dof_damping[dof] = values["damping"]
    model.dof_frictionloss[dof] = values["frictionloss"]
    for i, a in enumerate(act):                                   # a plain torque motor: force = ctrl, limited
        model.actuator_gaintype[a] = int(mujoco.mjtGain.mjGAIN_FIXED)
        model.actuator_biastype[a] = int(mujoco.mjtBias.mjBIAS_NONE)
        model.actuator_dyntype[a] = int(mujoco.mjtDyn.mjDYN_NONE)
        model.actuator_gainprm[a, :] = 0.0
        model.actuator_gainprm[a, 0] = 1.0
        model.actuator_biasprm[a, :] = 0.0
        model.actuator_ctrllimited[a] = 0
        model.actuator_forcelimited[a] = 1
        model.actuator_forcerange[a, 0] = -values["forcerange"][i]
        model.actuator_forcerange[a, 1] = values["forcerange"][i]
    model.opt.timestep = 1.0 / float(table["loop_hz"])
    if not contacts:
        model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    data = mujoco.MjData(model)
    mujoco.mj_setConst(model, data)                               # the armature changed the inertias
    mujoco.mj_forward(model, data)
    return {"model": model, "data": data, "table": table, "dof": dof, "qadr": qadr, "act": act,
            "loops": am.DriveLoops(table)}


def set_pose(arm: dict, q) -> None:
    """Put the arm joints at q (rad, model values) at rest and start the drives from there."""
    import mujoco

    arm["data"].qpos[arm["qadr"]] = q
    arm["data"].qvel[arm["dof"]] = 0.0
    mujoco.mj_forward(arm["model"], arm["data"])
    arm["loops"].reset(np.asarray(q, dtype=float))


def step(arm: dict, q_target, speed_ff=0.0, gravity_ff: bool = True) -> np.ndarray:
    """One drive loop in position mode + one physics step. q_target, speed_ff: rad, rad/s per arm joint.
    gravity_ff: feed forward what holds the arm at its pose (the model's own bias torque: gravity + Coriolis), as the
    runtime feeds forward its gravity model. Returns the torques commanded, Nm (the loops' buffer)."""
    import mujoco

    model, data = arm["model"], arm["data"]
    bias = data.qfrc_bias[arm["dof"]]                 # as the last forward pass left it: one step old
    tau = arm["loops"].position(np.asarray(q_target, dtype=float), data.qpos[arm["qadr"]], model.opt.timestep,
                                speed_ff=speed_ff, torque_ff=bias if gravity_ff else 0.0)
    data.ctrl[arm["act"]] = tau
    model.dof_frictionloss[arm["dof"]] = am.friction_budget(arm["table"], bias)
    mujoco.mj_step(model, data)
    return tau


def _run(arm, seconds, target_fn, viewer=None, gravity_ff=True):
    """Step for `seconds`; target_fn(t) -> (q_target, speed_ff). Returns the error (target - position, rad) and the
    torque per step, arrays [steps, joints]."""
    dt = arm["model"].opt.timestep
    steps = int(round(seconds / dt))
    n = len(arm["dof"])
    err, tau = np.zeros((steps, n)), np.zeros((steps, n))
    started = time.perf_counter()
    for k in range(steps):
        target, speed_ff = target_fn(k * dt)
        tau[k] = step(arm, target, speed_ff, gravity_ff)
        err[k] = target - arm["data"].qpos[arm["qadr"]]
        if viewer is not None and k % 100 == 0:
            viewer.sync()
            ahead = k * dt - (time.perf_counter() - started)
            if ahead > 0.0:
                time.sleep(ahead)
    return err, tau


def check(scene: str, actuator_file: str, view: bool = False) -> int:
    """The self-check: values read back, holding a pose with and without the gravity feedforward, one move per
    joint. Prints PASS / FAIL lines; returns the number of failures."""
    import mujoco

    arm = load_arm(scene, actuator_file)
    model, table = arm["model"], arm["table"]
    values, n = am.mujoco_values(table), int(table["joint_count"])
    limit = np.asarray(values["forcerange"])
    fails = 0

    def report(name, ok, detail=""):
        nonlocal fails
        fails += 0 if ok else 1
        print(("  PASS  " if ok else "  FAIL  ") + name + (f"   [{detail}]" if detail else ""))

    def deg(a):
        return " ".join(f"{math.degrees(v):7.3f}" for v in np.atleast_1d(a))

    print(f"{table['robot']}: {n} joints, mujoco {mujoco.__version__}, step {model.opt.timestep * 1e3:.3f} ms")
    report("the model holds the file's armature, damping, friction and torque limits",
           np.allclose(model.dof_armature[arm["dof"]], values["armature"])
           and np.allclose(model.dof_damping[arm["dof"]], values["damping"])
           and np.allclose(model.dof_frictionloss[arm["dof"]], values["frictionloss"])
           and np.allclose(model.actuator_forcerange[arm["act"], 1], limit))
    pose_deg = CHECK_POSE_DEG.get(table["robot"], [0.0] * n)
    pose = np.radians(np.asarray(pose_deg[:n], dtype=float))
    viewer = None
    if view:
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(model, arm["data"])
    try:
        set_pose(arm, pose)
        err, tau = _run(arm, 1.0, lambda t: (pose, 0.0), viewer)
        worst = np.max(np.abs(err), axis=0)
        report("holding the pose 1 s with the gravity feedforward: no joint moves more than 0.05 deg",
               bool(np.all(worst < math.radians(0.05))), f"deg: {deg(worst)}")
        report("... and the torques stay inside the limits", bool(np.all(np.max(np.abs(tau), axis=0) < limit)),
               f"Nm: {' '.join(f'{v:.3f}' for v in np.max(np.abs(tau), axis=0))}")
        set_pose(arm, pose)
        err, tau = _run(arm, 1.5, lambda t: (pose, 0.0), viewer, gravity_ff=False)
        report("holding it WITHOUT the feedforward: the drives' integrals carry gravity, within 0.05 deg after 1.5 s",
               bool(np.all(np.abs(err[-1]) < math.radians(0.05))),
               f"end deg: {deg(err[-1])}; largest sag: {deg(np.max(np.abs(err), axis=0))}")
        for j in range(n):
            set_pose(arm, pose)

            def target_fn(t, j=j):
                s = min(t / MOVE_S, 1.0)
                q, v = pose.copy(), np.zeros(n)
                q[j] += MOVE_RAD * 0.5 * (1.0 - math.cos(math.pi * s))
                v[j] = MOVE_RAD * 0.5 * math.pi / MOVE_S * math.sin(math.pi * s) if t < MOVE_S else 0.0
                return q, v

            err, tau = _run(arm, MOVE_S + SETTLE_S, target_fn, viewer)
            moving = int(round(MOVE_S / model.opt.timestep))
            peak, end = float(np.max(np.abs(err[:moving, j]))), float(abs(err[-1, j]))
            others = float(np.max(np.abs(np.delete(err, j, axis=1))))
            report(f"J{j + 1}: a {MOVE_RAD} rad move in {MOVE_S} s tracks within 0.5 deg, ends within 0.02 deg, "
                   "inside its torque limit",
                   peak < math.radians(0.5) and end < math.radians(0.02)
                   and float(np.max(np.abs(tau[:, j]))) < limit[j],
                   f"peak {math.degrees(peak):.3f} deg, end {math.degrees(end):.4f} deg, torque "
                   f"{float(np.max(np.abs(tau[:, j]))):.3f} of {limit[j]:.3f} Nm, the other joints moved "
                   f"{math.degrees(others):.3f} deg")
    finally:
        if viewer is not None:
            viewer.close()
    print(f"\n{fails} failed" if fails else "\nall passed")
    return fails


def main() -> int:
    parser = argparse.ArgumentParser(description="The arm in MuJoCo with the actuator file's values (a PC tool).")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("check", help="load the scene, apply the file, hold and move: PASS / FAIL lines")
    p.add_argument("--scene", required=True, help="the description package's scene file, e.g. .../par6/scene_msg.xml")
    p.add_argument("--actuators", default=os.path.join(_ROOT, "robots", "PAR6_actuators.json"),
                   help="the actuator file (default: robots/PAR6_actuators.json of this repository)")
    p.add_argument("--view", action="store_true", help="show it in the viewer, paced to about real time")
    args = parser.parse_args()
    return 1 if check(args.scene, args.actuators, args.view) else 0


if __name__ == "__main__":
    sys.exit(main())
