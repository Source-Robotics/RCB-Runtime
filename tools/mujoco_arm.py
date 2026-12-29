#!/usr/bin/env python3
"""The arm in MuJoCo with OUR actuator values (TODO/actuator_model_plan.md phase 1, docs/actuator_model.md).

FOR A PC, not for the robot's Pi (no simulator is installed there). It needs numpy and mujoco, the robot's
description package, and from this repository only this file, sim/actuator_model.py and
robots/<robot>_actuators.json.

    python tools/mujoco_arm.py check --scene "<description package>/mujoco/par6/scene_msg.xml"
    python tools/mujoco_arm.py check --scene ... --view      # the same in the viewer, about real time
    python tools/mujoco_arm.py replay-check --scene ...      # the replay tested on a recording the simulator makes
    python tools/mujoco_arm.py replay --scene ... --run <run>.json    # a recording of the arm against the simulator
                                                             # (sim/replay.py; a run of api_tests/66_tracking.py)

First run 2026-12-01 on a PC (mujoco 4.1.0, the description package's release 2.19.1): every check passed.
Use the package's current release — an old copy has other link masses and centres of mass.

What load_arm() does to the model — in memory, the description package's files are not touched:
  - each arm joint gets the actuator file's armature, damping (viscous friction) and frictionloss (Coulomb friction)
  - a joint with a GIVE in the actuator file (the spring between motor and link, 2026-12-28) gets a second hinge on the
    same axis, with the give's stiffness and damping: the joint the package names is then the MOTOR (the armature, the
    friction, the actuator, what the drive's encoder reads), the link turns by the sum of the two. load_arm(give=False)
    leaves every joint rigid
  - that friction is held STIFF, so a joint sticks (2026-12-19, FRICTION_IMPEDANCE below)
  - a model's own gravity compensation is switched off: the drives' feedforward carries the arm
  - each arm joint's actuator becomes a plain torque motor, limited to the joint's torque limit
  - the physics steps at the drive's loop rate (1 / 6250 s), contacts off unless asked for
step() is then one loop of the drives (sim.actuator_model.DriveLoops: position P -> speed PI -> torque, on the
drive's own speed estimate and the encoder's ticks) and one physics step, with the friction budget (coulomb +
load x |gravity torque|) written into the model for that step.

Joint values here are the MODEL's (the description package's zero), not the robot's own. A joint's value is its
MOTOR's: a link with a give hangs a little below it (gravity / stiffness).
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
# model joint value = the robot's own joint value + this, degrees (every sign +1): the description package's zero
# against the robot's. The same numbers as tools/self_collision_capsules.py's URDF_OFFSET_DEG (a net compares them).
ROBOT_TO_MODEL_DEG = {"PAR6": [0.0, 90.0, -180.0, 0.0, 0.0, -180.0]}
MOVE_RAD, MOVE_S, SETTLE_S = 0.2, 0.4, 0.3
# MuJoCo's dry friction is a SOFT constraint: below some speed it is viscous, and a joint creeps where it should stick.
# With MuJoCo's own settings that speed is 3.7 deg/s on PAR6's J5 and 11 on J6: J5 ran past its target after every stop.
# The stiffest MuJoCo takes: a time constant of 2 physics steps, an impedance of 0.9999.
FRICTION_TIME_STEPS, FRICTION_IMPEDANCE = 2.0, 0.9999
PUSH_S = 0.2
GIVE_SUFFIX = "_give"            # the second hinge of a joint with a give: <the joint's name>_give
# check's stretched-out pose, MODEL values in degrees: the robot's own [0, -60, 225, 0, -40, 180]. The links are at their
# heaviest for J2's motor here: with rigid joints its speed loop does not hold (the real arm is calm)
STRETCHED_POSE_DEG = {"PAR6": [0.0, 30.0, 45.0, 0.0, -40.0, 0.0]}
NUDGE_RAD, NUDGE_S = math.radians(0.2), 2.0


def load_arm(scene: str, actuator_file: str, contacts: bool = False, give: bool = True) -> dict:
    """The scene compiled, with the actuator file's values written into it. Returns the handles step() needs:
    model, data, table, dof / qadr / act (each arm joint's velocity index, position index and actuator), loops, and
    give: the joints with a give (0-based, `joint`), their second hinge's indices (`dof`, `qadr`) and `stiffness`.
    give=False: every joint rigid, whatever the actuator file says."""
    import mujoco

    table = am.load_table(actuator_file)
    names = table.get("model_joint_names")
    if not names:
        raise ValueError(f"{actuator_file} names no model joints: this robot has no entry in "
                         "tools/make_actuator_file.py's MODEL_JOINT_NAMES")
    n = int(table["joint_count"])
    stiffness, damping = am.give_of(table)
    soft = [i for i in range(n) if give and stiffness[i] > 0.0]
    spec = mujoco.MjSpec.from_file(str(scene))
    for i in soft:                                                # the second hinge: the link against its motor
        motor = spec.joint(names[i])
        if motor is None:
            raise ValueError(f"{scene} has no joint '{names[i]}'")
        motor.parent.add_joint(name=names[i] + GIVE_SUFFIX, type=motor.type, pos=motor.pos, axis=motor.axis)
    model = spec.compile()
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
    give_dof, give_qadr = np.zeros(len(soft), dtype=int), np.zeros(len(soft), dtype=int)
    for k, i in enumerate(soft):                                  # nothing but the spring and its damper on it
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, names[i] + GIVE_SUFFIX)
        give_dof[k], give_qadr[k] = model.jnt_dofadr[jid], model.jnt_qposadr[jid]
        model.jnt_stiffness[jid], model.qpos_spring[give_qadr[k]] = stiffness[i], 0.0
        model.dof_damping[give_dof[k]] = damping[i]
        model.dof_armature[give_dof[k]] = model.dof_frictionloss[give_dof[k]] = 0.0
        model.jnt_limited[jid] = model.jnt_actfrclimited[jid] = 0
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
    # The runtime feeds the arm's weight forward itself: a model that carries it too (the description package after 3.1.0)
    # would carry it twice.
    model.body_gravcomp[:] = 0.0
    model.jnt_actgravcomp[:] = 0
    model.jnt_actfrclimited[:] = 0
    model.opt.timestep = 1.0 / float(table["loop_hz"])
    model.dof_solref[dof] = (FRICTION_TIME_STEPS * model.opt.timestep, 1.0)      # these two: the dry friction's alone
    model.dof_solimp[dof, :2] = FRICTION_IMPEDANCE
    if not contacts:
        model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    data = mujoco.MjData(model)
    mujoco.mj_setConst(model, data)                               # the armature changed the inertias
    mujoco.mj_forward(model, data)
    return {"model": model, "data": data, "table": table, "dof": dof, "qadr": qadr, "act": act,
            "loops": am.DriveLoops(table),
            "give": {"joint": np.asarray(soft, dtype=int), "dof": give_dof, "qadr": give_qadr,
                     "stiffness": stiffness[soft]}}


def settle_give(arm: dict) -> None:
    """Each link with a give where it hangs at rest with its motor where it is: the spring carrying what gravity (and
    the present motion's velocity terms) puts on the joint. Ends with a forward pass."""
    import mujoco

    model, data, soft = arm["model"], arm["data"], arm["give"]
    data.qpos[soft["qadr"]] = 0.0
    data.qvel[soft["dof"]] = 0.0
    for _ in range(6 if len(soft["dof"]) else 0):                 # the weight changes a little with the sag: repeat
        mujoco.mj_forward(model, data)
        data.qpos[soft["qadr"]] = -data.qfrc_bias[soft["dof"]] / soft["stiffness"]
    mujoco.mj_forward(model, data)


def set_pose(arm: dict, q) -> None:
    """Put the arm joints at q (rad, model values) at rest and start the drives from there."""
    arm["data"].qpos[arm["qadr"]] = q
    arm["data"].qvel[arm["dof"]] = 0.0
    settle_give(arm)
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


def _pushed(arm: dict, pose, joint: int, share: float) -> float:
    """How far joint (0-based) moves from rest in PUSH_S, rad, with the drives off: every joint gets the torque that
    holds it, this one also `share` of its friction budget."""
    import mujoco

    model, data, dof = arm["model"], arm["data"], arm["dof"]
    set_pose(arm, pose)
    push = np.zeros(len(dof))
    push[joint] = share * am.friction_budget(arm["table"], data.qfrc_bias[dof])[joint]
    for _ in range(int(round(PUSH_S / model.opt.timestep))):
        bias = data.qfrc_bias[dof]
        data.ctrl[arm["act"]] = bias + push
        model.dof_frictionloss[dof] = am.friction_budget(arm["table"], bias)
        mujoco.mj_step(model, data)
    return abs(float(data.qpos[arm["qadr"][joint]] - pose[joint]))


def _nudged(arm: dict, pose, joint: int, viewer=None) -> np.ndarray:
    """From rest at `pose`, joint's (0-based) target stepped by NUDGE_RAD and held for NUDGE_S: target - position per
    step, rad [steps, joints]."""
    set_pose(arm, pose)
    target = np.array(pose, dtype=float)
    target[joint] += NUDGE_RAD
    return _run(arm, NUDGE_S, lambda t: (target, 0.0), viewer)[0]


def _check_give(arm: dict, scene: str, actuator_file: str, report, deg, viewer=None) -> None:
    """check()'s lines for the joints with a give: the model's values, the links' hang, and what the give is for — the
    arm stretched out stays calm with it and does not without."""
    model, data, table, soft = arm["model"], arm["data"], arm["table"], arm["give"]
    n = int(table["joint_count"])
    stiffness, damping = am.give_of(table)
    expected = np.flatnonzero(stiffness > 0.0)                    # the joints the FILE gives a give
    if not len(expected):
        return
    names = ", ".join(f"J{i + 1}" for i in expected)
    hinge = model.dof_jntid[soft["dof"]]
    built = np.array_equal(soft["joint"], expected)
    report(f"the give: {names} have a second hinge with the file's stiffness and damping, and nothing else on it",
           built and np.allclose(model.jnt_stiffness[hinge], stiffness[expected])
           and np.allclose(model.dof_damping[soft["dof"]], damping[expected])
           and not np.any(model.dof_armature[soft["dof"]]) and not np.any(model.dof_frictionloss[soft["dof"]])
           and not np.any(model.jnt_limited[hinge]),
           f"the arm has one on: {', '.join(f'J{i + 1}' for i in soft['joint']) or 'no joint'}")
    stretched = STRETCHED_POSE_DEG.get(table["robot"])
    if not built or stretched is None:
        return
    pose = np.radians(np.asarray(stretched[:n], dtype=float))
    set_pose(arm, pose)
    hang, weight = data.qpos[soft["qadr"]].copy(), data.qfrc_bias[arm["dof"]][soft["joint"]].copy()
    err, _ = _run(arm, 0.5, lambda t: (pose, 0.0), viewer)
    report("stretched out, each of their links hangs its weight / stiffness below its motor, and the arm rests there "
           "(no motor moves 0.01 deg in 0.5 s)",
           np.allclose(hang, -weight / soft["stiffness"], rtol=1e-6, atol=1e-9) and bool(np.all(np.abs(hang) > 1e-4))
           and float(np.max(np.abs(err))) < math.radians(0.01),
           f"hang deg: {deg(hang)}; weight Nm: {' '.join(f'{v:.2f}' for v in weight)}")
    joint = int(soft["joint"][0])
    tail = int(round(1.0 / model.opt.timestep))
    err = _nudged(arm, pose, joint, viewer)
    swing = np.ptp(err[-tail:], axis=0)
    report(f"... J{joint + 1}'s target stepped {math.degrees(NUDGE_RAD):.1f} deg: {NUDGE_S:g} s later every motor is still "
           "(swing under 0.01 deg) and on target (within 0.02 deg)",
           bool(np.all(swing < math.radians(0.01))) and bool(np.all(np.abs(err[-1]) < math.radians(0.02))),
           f"swing deg: {deg(swing)}; end deg: {deg(err[-1])}")
    err = _nudged(load_arm(scene, actuator_file, give=False), pose, joint)
    swing = float(np.ptp(err[-tail:, joint]))
    report(f"... the same arm with RIGID joints does not hold it (J{joint + 1} swings more than 0.5 deg): the give is "
           "what keeps the simulated arm calm here, as the real one is", swing > math.radians(0.5),
           f"{math.degrees(swing):.3f} deg")


def check(scene: str, actuator_file: str, view: bool = False) -> int:
    """The self-check: values read back, holding a pose with and without the gravity feedforward, the friction holding
    a pushed joint, one move per joint, the give. Prints PASS / FAIL lines; returns the number of failures."""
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
        under, over = (np.array([_pushed(arm, pose, j, share) for j in range(n)]) for share in (0.9, 1.5))
        report(f"pushed with 0.9 x its friction for {PUSH_S} s, every joint sticks: within 0.001 deg",
               bool(np.all(under < math.radians(0.001))), f"deg: {deg(under)}")
        report("... and pushed with 1.5 x its friction every joint slides: more than 0.1 deg",
               bool(np.all(over > math.radians(0.1))), f"deg: {deg(over)}")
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
        _check_give(arm, scene, actuator_file, report, deg, viewer)
    finally:
        if viewer is not None:
            viewer.close()
    print(f"\n{fails} failed" if fails else "\nall passed")
    return fails


class MujocoPlant:
    """The loaded arm as a PLANT for sim.replay: joint values in and out are the ROBOT's (model value = robot value
    + ROBOT_TO_MODEL_DEG). friction_scale (a number or one per joint) multiplies the file's friction — for a
    stand-in 'arm' whose friction is not the model's. A joint with a give: its position and speed are its MOTOR's, as the
    drive's encoder reads them, and the torque goes to the motor."""

    def __init__(self, arm: dict, friction_scale=1.0):
        import mujoco

        self._mujoco, self.arm = mujoco, arm
        n = len(arm["dof"])
        robot = arm["table"]["robot"]
        if robot not in ROBOT_TO_MODEL_DEG:
            raise ValueError(f"no robot-to-model joint offsets for '{robot}' (ROBOT_TO_MODEL_DEG)")
        self.offset = np.radians(np.asarray(ROBOT_TO_MODEL_DEG[robot][:n], dtype=float))
        self.scale = np.broadcast_to(np.asarray(friction_scale, dtype=float), (n,)).copy()
        arm["model"].dof_damping[arm["dof"]] = np.asarray(am.mujoco_values(arm["table"])["damping"]) * self.scale

    def set_state(self, q, v) -> None:
        model, data = self.arm["model"], self.arm["data"]
        self._mujoco.mj_resetData(model, data)
        data.qpos[self.arm["qadr"]] = np.asarray(q, dtype=float) + self.offset
        data.qvel[self.arm["dof"]] = np.asarray(v, dtype=float)
        settle_give(self.arm)                                 # the links move with their motors, hanging in their springs

    def position(self) -> np.ndarray:
        return self.arm["data"].qpos[self.arm["qadr"]] - self.offset

    def speed(self) -> np.ndarray:
        return self.arm["data"].qvel[self.arm["dof"]]

    def bias(self) -> np.ndarray:
        return self.arm["data"].qfrc_bias[self.arm["dof"]]

    def step(self, torque, dt: float) -> None:
        model, data = self.arm["model"], self.arm["data"]
        if abs(model.opt.timestep - dt) > 1e-12:
            model.opt.timestep = dt
        data.ctrl[self.arm["act"]] = torque
        model.dof_frictionloss[self.arm["dof"]] = am.friction_budget(self.arm["table"], self.bias()) * self.scale
        self._mujoco.mj_step(model, data)


def _fingerprint(path: str) -> dict:
    """A file's name and the start of its SHA-256: says later whether a result came from this very file."""
    import hashlib

    with open(path, "rb") as fh:
        return {"file": os.path.basename(path), "sha256": hashlib.sha256(fh.read()).hexdigest()[:16]}


def replay_run_file(scene: str, actuator_file: str, run_json: str, set_name=None, joint=None,
                    feedforward: str = "model", delay_ms: float = 0.0, current_loop_hz=None, gains: str = "saved",
                    anti_windup: bool = False, out=None) -> int:
    """Replay a saved tracking run (api_tests/66_tracking.py: <run>.json + .npz) in the simulator and print, set by set,
    how far apart the simulated and the measured arm are (sim/replay.py says what each column is). The result goes to
    `out`, by default <run>_replay_<date>_<time>.json — never over an earlier one —, with the options and the
    fingerprints of the files it was made from."""
    import json

    from sim import replay as rp

    if out is not None and os.path.exists(out):
        print(f"{out} exists already: give another --out")
        return 2
    run = rp.load_run(run_json)
    plant = MujocoPlant(load_arm(scene, actuator_file))
    started = time.perf_counter()
    rows = rp.replay_run(run, plant.arm["table"], plant, set_name=set_name, joint=joint, feedforward=feedforward,
                         delay_s=delay_ms / 1000.0, current_loop_hz=current_loop_hz, gains=gains, anti_windup=anti_windup)
    if not rows:
        print("no move of the run matches (--set / --joint)")
        return 1
    print(f"{len(rows)} joint move(s) replayed in {time.perf_counter() - started:.0f} s, feedforward '{feedforward}', "
          f"command delay {delay_ms:g} ms")
    summary = {}
    for name in dict.fromkeys(row["set"] for row in rows):
        mine = [row for row in rows if row["set"] == name]
        summary[name] = rp.summarise(mine)
        print(f"\n=== set '{name}' (drive gains: {mine[0]['gains']}, {mine[0]['control'].upper()} control)")
        print(rp.format_report(summary[name]))
    out = out or run_json[:-5] + time.strftime("_replay_%Y%m%d_%H%M%S.json")
    with open(out, "x", encoding="utf-8") as fh:
        json.dump({"made_from": {"run": _fingerprint(run_json), "arrays": _fingerprint(run_json[:-5] + ".npz"),
                                 "actuators": _fingerprint(actuator_file), "scene": _fingerprint(scene)},
                   "options": {"set": set_name, "joint": joint, "feedforward": feedforward, "delay_ms": delay_ms,
                               "current_loop_hz": current_loop_hz, "gains": gains, "anti_windup": anti_windup},
                   "summary": {name: {str(k): v for k, v in s.items()} for name, s in summary.items()}, "rows": rows},
                  fh, indent=1)
    print(f"saved {out}")
    return 0


def replay_check(scene: str, actuator_file: str, joint: int = 5, scale: float = 2.0) -> int:
    """The replay tested on itself, no recording needed: a stand-in 'arm' (this simulator with ONE joint's friction x
    scale) makes a recording, the replay plays it against the file's own values, and the report must show the gap
    on that joint and nowhere else. PASS / FAIL lines; returns the number of failures."""
    from sim import replay as rp

    arm = load_arm(scene, actuator_file)
    table, n = arm["table"], len(arm["dof"])
    start = np.radians(np.asarray(CHECK_POSE_DEG.get(table["robot"], [0.0] * n)[:n], dtype=float)
                       - np.asarray(ROBOT_TO_MODEL_DEG.get(table["robot"], [0.0] * n)[:n], dtype=float))
    scales = np.ones(n)
    scales[joint - 1] = scale
    fails = 0

    def report(name, ok, detail=""):
        nonlocal fails
        fails += 0 if ok else 1
        print(("  PASS  " if ok else "  FAIL  ") + name + (f"   [{detail}]" if detail else ""))

    same = rp.synthetic_run(table, MujocoPlant(arm), start)
    summary = rp.summarise(rp.replay_run(same, table, MujocoPlant(load_arm(scene, actuator_file))))
    worst = max(entry["all"]["gap_deg"] for entry in summary.values())
    report("a recording made with the file's own values replays onto itself (gap under 0.0005 deg on every joint)",
           worst < 5e-4, f"largest gap {worst:.6f} deg")
    other = rp.synthetic_run(table, MujocoPlant(load_arm(scene, actuator_file), friction_scale=scales), start,
                             lost_every=40)
    summary = rp.summarise(rp.replay_run(other, table, MujocoPlant(load_arm(scene, actuator_file))))
    print(rp.format_report(summary))
    coulomb = table["joints"]["friction_coulomb_nm"]
    mine = summary[joint]["all"]["torque_gap_nm"]
    rest = max(summary[k]["all"]["torque_gap_nm"] / coulomb[k - 1] for k in summary if k != joint)
    report(f"J{joint}'s friction x {scale:g} in the stand-in arm: the torque gap on J{joint} is between 0.3 and 3 x "
           f"the extra Coulomb friction ({(scale - 1.0) * coulomb[joint - 1]:.3f} Nm)",
           0.3 < mine / ((scale - 1.0) * coulomb[joint - 1]) < 3.0, f"{mine:.4f} Nm")
    report("... and on every other joint under a fifth of that joint's own Coulomb friction", rest < 0.2,
           f"largest share {rest:.3f}")
    print(f"\n{fails} failed" if fails else "\nall passed")
    return fails


def main() -> int:
    parser = argparse.ArgumentParser(description="The arm in MuJoCo with the actuator file's values (a PC tool).")
    sub = parser.add_subparsers(dest="command", required=True)
    actuators = os.path.join(_ROOT, "robots", "PAR6_actuators.json")
    for name, text in (("check", "load the scene, apply the file, hold and move: PASS / FAIL lines"),
                       ("replay", "replay a saved tracking run and report simulated against measured"),
                       ("replay-check", "test the replay on a recording the simulator makes itself: PASS / FAIL")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--scene", required=True,
                       help="the description package's scene file, e.g. .../par6/scene_msg.xml")
        p.add_argument("--actuators", default=actuators,
                       help="the actuator file (default: robots/PAR6_actuators.json of this repository)")
        if name == "check":
            p.add_argument("--view", action="store_true", help="show it in the viewer, paced to about real time")
        if name == "replay":
            p.add_argument("--run", required=True, help="the run's .json (its .npz next to it)")
            p.add_argument("--set", dest="set_name", help="only the moves of this set")
            p.add_argument("--joint", type=int, help="only this joint's moves (1-based)")
            p.add_argument("--feedforward", choices=("model", "recorded"), default="model",
                           help="what the simulated drives are fed forward (sim/replay.py)")
            p.add_argument("--delay-ms", type=float, default=0.0, help="the commands reach the drives this late")
            p.add_argument("--current-loop-hz", type=float, help="a current-loop bandwidth for every joint")
            p.add_argument("--gains", choices=("saved", "table"), default="saved",
                           help="the drive gains each set was recorded with (default), or the actuator file's for all")
            p.add_argument("--anti-windup", action="store_true",
                           help="the drives stop their integral at the current limit (firmware 112 and later)")
            p.add_argument("--out", help="the result's file (default: <run>_replay_<date>_<time>.json next to the run)")
    args = parser.parse_args()
    if args.command == "check":
        return 1 if check(args.scene, args.actuators, args.view) else 0
    if args.command == "replay":
        return replay_run_file(args.scene, args.actuators, args.run, args.set_name, args.joint, args.feedforward,
                               args.delay_ms, args.current_loop_hz, args.gains, args.anti_windup, args.out)
    return 1 if replay_check(args.scene, args.actuators) else 0


if __name__ == "__main__":
    sys.exit(main())
