"""The simulated arm's joints moved by PHYSICS instead of ideally (2026-12-19, TODO/runtime_mujoco_plan.md step 2): the
real runtime drives a MuJoCo arm. sim/drive_sim.SimDrive keeps the CAN side (frames, watchdog, errors, Hall pin); this
moves the joints: gravity, inertia, friction and endstops from the arm in MuJoCo (tools/mujoco_arm.py), and between
the two the drives' own loops (sim/actuator_model.DriveLoops.each), one loop of every drive and one physics step each
1 / 6250 s. For a PC, never the robot's Pi; started by tools/sim_run.py --physics mujoco.

  - THE GAINS AND LIMITS ARE THE ONES RTI SENDS over CAN (SimDrive.settings): what the dashboard changes, changes here as
    on the arm. Until they arrive a drive runs on the actuator file's, as a real one on its flash.
  - Each joint is in its own drive's mode. The speed loop's integral starts at zero when a position or speed command
    finds the drive in any other mode (firmware 112, communication_CAN.cpp); a tripped or faulted drive is idle.
  - Idle brakes (the phases shorted: the arm sinks slowly) or coasts, as RTI set the drive.
  - A motor powers up at its encoder's count within one turn, which follows from the arm's pose: only homing can tell the
    runtime where the arm is. Each endstop stands where the robot XML's <home_offset> says, J6's magnet too — and at the
    same spot of the motor's turn as the ideal joints' (sim/drives.py), so the runtime, which recognises an arm by those
    spots (robotics/homing_arms.py), sees ONE simulated arm whatever moves the joints and wherever the arm starts.
  - Time is the simulated drives' own (sim/drives.SimClock).
  - A joint with a GIVE in the actuator file (2026-12-28; PAR6's J2 and J3) is a motor and a link with a spring between
    them: its drive reads and turns the motor, as on the arm, and the link hangs a little below it. Its endstop stops the
    MOTOR; the link swings on against its spring.

The physics is behind sim/replay.py's PLANT interface, in the ROBOT's joint values, so the net runs without MuJoCo.

NOT MODELLED: contacts (the arm passes through itself and the table), a gripper that moves in the physics (its drive
stays the ideal one), the drive's speed limit in torque and PD modes (parameter 101), the disturbances of
sim/drive_sim.py (push, runaway, lag, buzz, block), and the time a frame takes on a real bus.
"""
from __future__ import annotations

import math
import os
from collections.abc import Sequence

import numpy as np

from sim import actuator_model as am
from sim import drive_sim as ds

SCENES = {"MSG_": "scene_msg.xml", "SSG48": "scene_ssg48.xml", "Flange": "scene_flange.xml",    # the gripper's name starts so
          "MHZ2": "scene_pneumatic.xml"}
SUPPLY_V = 23.5                  # SimDrive's supply: the voltage limit's ceiling, and what a limit of 0 means
ENDSTOP_SOLREF, ENDSTOP_SOLIMP = (0.002, 1.0), (0.99, 0.999, 0.001, 0.5, 2.0)    # a hard stop: MuJoCo's joint limit, 2 ms
COMMANDS = (ds.IN_DATA_PACK_1, ds.IN_DATA_PACK_PD, ds.IN_HALL)
CASCADE = (ds.POSITION, ds.SPEED)


class JointPhysics:
    """The joints of `drives` (one SimDrive per joint, in order) in `plant` (sim/replay.py's interface). signs: +1 / -1
    per joint, the motor's direction against the joint's; start: the joint values at power-up, rad; zero: each motor's
    count at joint value 0 (power_up_zero)."""

    def __init__(self, drives: Sequence[ds.SimDrive], table: dict, plant, signs, start, zero):
        n = int(table["joint_count"])
        if len(drives) != n:
            raise ValueError(f"JointPhysics: {len(drives)} drives for {n} joints")
        self.drives, self.plant = list(drives), plant
        self.loops = am.DriveLoops(table)
        if self.loops.voltage_limit is None:
            raise ValueError("JointPhysics: the actuator file has no motor circuit values (a drive that is off brakes)")
        self.range = (-np.inf, np.inf)                        # what the joints can reach, rad (arm_physics: the endstops)
        self.notes: list = []                                 # for the simulator's log (sim/drives.py prints and empties it)
        self.poses: dict = {}                                 # the named poses place() is asked for (sim/drives.py)
        self.loop_hz = float(table["loop_hz"])
        self.dt = 1.0 / self.loop_hz
        self.sign = np.asarray(signs, dtype=np.float64)
        self.ticks_per_rad = self.loops.ticks_per_rad
        self.nm_per_ma = np.asarray(table["joints"]["nm_per_ma"], dtype=np.float64)
        both = self.ticks_per_rad * self.nm_per_ma
        # into the drives' flash: the actuator file's gains and limits in the drive's own units
        for i, d in enumerate(self.drives):
            d.flash.update(KPP=float(self.loops.position_gain[i]), KPV=float(self.loops.speed_gain[i] / both[i]),
                           KIV=float(self.loops.speed_integral[i] * self.dt / both[i]),
                           KP=float(self.loops.pd_stiffness[i] / both[i]), KD=float(self.loops.pd_damping[i] / both[i]),
                           voltage_limit_mv=float(self.loops.voltage_limit[i] * 1000.0))
        self.flash_torque, self.flash_speed = self.loops.torque_limit.copy(), self.loops.speed_limit.copy()
        start = np.asarray(start, dtype=np.float64)
        self.zero = np.array(zero, dtype=np.float64)
        self.time, self.loops_run = 0.0, 0
        self.controller = [ds.IDLE] * n                                       # the firmware's Controller_mode
        self.mode = np.full(n, am.BRAKE)                                      # ... as DriveLoops.each() takes it
        self.q_target, self.speed_target, self.torque, self.age = (np.zeros(n) for _ in range(4))
        for i in range(n):
            self._apply_settings(i)
        plant.set_state(start, np.zeros(n))
        self.loops.reset(start)
        self._report()

    def ticks(self, i: int, q: float) -> float:
        """Joint i's value in motor ticks."""
        return float(self.zero[i] + self.sign[i] * round(q * self.ticks_per_rad[i]))

    # ------------------------------------------------------------------------------------------------ what RTI sends
    def command(self, i: int, cmd: int) -> None:
        """After SimDrive.handle took a frame for joint i: what it changed."""
        d = self.drives[i]
        if cmd in COMMANDS:
            if d.mode in CASCADE and self.controller[i] not in CASCADE:
                self.loops.integral[i] = 0.0                  # stale after any other mode
            self.controller[i] = d.mode
            if d.mode != ds.HALL:                             # its mode changes with the pin: _loop
                self.mode[i] = d.mode                         # POSITION ... PD: the same numbers
            self.age[i] = 0.0
            self.q_target[i] = self.sign[i] * (d.target - self.zero[i]) / self.ticks_per_rad[i]
            self.speed_target[i] = self.sign[i] * d.target_speed / self.ticks_per_rad[i]
            self.torque[i] = self.sign[i] * self.nm_per_ma[i] * (d.iq_setpoint if d.mode == ds.CURRENT else d.ff_current)
        elif d.mode == ds.IDLE and self.controller[i] != ds.IDLE:
            self._idle(i)
        if cmd in ds.CONFIG or cmd in (ds.IN_LIMITS, ds.IN_PARAMETER, ds.IN_SETTINGS):
            self._apply_settings(i)

    def reboot(self, i: int) -> None:
        """Joint i's drive lost its power, or has it back (SimDrive.power_off, reboot): its flash, no command."""
        self._apply_settings(i)
        self._idle(i)

    def place(self, q) -> None:
        """A hand puts the arm there, at rest. Not while a drive holds a position: it would pull the joint back."""
        holding = [f"J{i + 1}" for i, mode in enumerate(self.controller) if mode in (ds.POSITION, ds.PD, ds.HALL)]
        if holding:
            raise ValueError(f"{', '.join(holding)} hold a position: the arm cannot be put anywhere")
        q = np.clip(q, *self.range)
        self.plant.set_state(q, np.zeros(q.size))
        self.loops.reset(q)
        self._report()

    def _idle(self, i: int) -> None:
        self.drives[i].mode = self.controller[i] = ds.IDLE
        self.mode[i] = am.BRAKE if self.drives[i].powered and self._setting(i, "brake") else am.COAST

    def _setting(self, i: int, name: str) -> float:
        return float(self.drives[i].setting(name))

    def _apply_settings(self, i: int) -> None:
        lp, d = self.loops, self.drives[i]
        both = self.ticks_per_rad[i] * self.nm_per_ma[i]
        lp.position_gain[i] = self._setting(i, "KPP")
        lp.speed_gain[i] = self._setting(i, "KPV") * both
        lp.speed_integral[i] = self._setting(i, "KIV") / self.dt * both
        lp.pd_stiffness[i] = self._setting(i, "KP") * both
        lp.pd_damping[i] = self._setting(i, "KD") * both
        sent = d.limit_writes > 0
        lp.torque_limit[i] = abs(d.current_limit) * self.nm_per_ma[i] if sent else self.flash_torque[i]
        lp.speed_limit[i] = abs(d.velocity_limit) / self.ticks_per_rad[i] if sent else self.flash_speed[i]
        volts = self._setting(i, "voltage_limit_mv") / 1000.0
        assert lp.voltage_limit is not None                   # __init__ refuses an actuator file without it
        lp.voltage_limit[i] = min(volts, SUPPLY_V) if volts > 0.0 else SUPPLY_V
        kind = int(self._setting(i, "speed_estimate_kind"))
        if kind not in am.KIND_ESTIMATORS:
            self.notes.append(f"J{i + 1}: speed estimate kind {kind} is not modelled, the direct one runs")
        lp.direct[i] = am.KIND_ESTIMATORS.get(kind, am.ESTIMATOR_DIRECT) == am.ESTIMATOR_DIRECT
        lp.estimate_w[i] = 2.0 * math.pi * self._setting(i, "speed_estimate_hz")
        lp.run_on_s[i] = math.floor(self._setting(i, "setpoint_run_on_ms") * self.loop_hz / 1000.0) * self.dt   # whole loops
        lp.anti_windup[i] = self._setting(i, "anti_windup") > 0
        if self.controller[i] == ds.IDLE:
            self._idle(i)                                     # brake or coast may have changed

    # ------------------------------------------------------------------------------------------------ time
    def advance(self, now: float, ms: int) -> None:
        """The joints up to `now` (s, the simulated drives' clock); their watchdogs at ms."""
        for i, d in enumerate(self.drives):
            d._watchdog(ms)
            if d.error and self.controller[i] != ds.IDLE:
                self._idle(i)
        steps = int((now - self.time) / self.dt)
        if steps <= 0:
            return
        for _ in range(steps):
            self._loop()
        self.time += steps * self.dt
        self.loops_run += steps
        self._report()

    def _loop(self) -> None:
        q = self.plant.position()
        for i, mode in enumerate(self.controller):
            if mode == ds.HALL:
                self._hall(i, float(q[i]))
        torque = self.loops.each(self.mode, self.q_target, self.speed_target, self.torque, q, self.dt, self.plant.speed(),
                                 self.age)
        self.age += self.dt
        self.plant.step(torque, self.dt)

    def _hall(self, i: int, q: float) -> None:
        """Hall mode: the pin read in this loop decides whether the joint turns on or holds where it latched."""
        d = self.drives[i]
        d.position = self.ticks(i, q)
        self.mode[i] = d._hall_mode()
        holds = self.mode[i] == am.POSITION
        self.q_target[i] = self.sign[i] * (d.target - self.zero[i]) / self.ticks_per_rad[i]
        self.speed_target[i] = 0.0 if holds else self.sign[i] * d.target_speed / self.ticks_per_rad[i]

    def _report(self) -> None:
        """What each drive measures, in its own units: whole ticks, its own speed estimate, the current that flows."""
        position = self.zero + self.sign * np.round(self.plant.position() * self.ticks_per_rad)
        speed = self.sign * self.loops.speed * self.ticks_per_rad
        current = self.sign * self.loops.out / self.nm_per_ma
        for d, p, s, c in zip(self.drives, position.tolist(), speed.tolist(), current.tolist()):
            d.position, d.speed, d.current = p, s, c


def set_endstops(arm: dict, low, high) -> None:
    """The arm joints' mechanical range in the loaded MuJoCo model (rad, MODEL values), as hard stops."""
    model = arm["model"]
    for i, dof in enumerate(arm["dof"]):
        j = int(model.dof_jntid[dof])
        model.jnt_limited[j] = 1
        model.jnt_range[j] = (low[i], high[i])
        model.jnt_solref[j] = ENDSTOP_SOLREF
        model.jnt_solimp[j] = ENDSTOP_SOLIMP


def endstops(cfg: dict, n: int):
    """(low, high) per joint, the ROBOT's joint values: on the homing side the endstop homing finds (<home_offset>), on
    the other the XML's hard limit. A joint with a Hall sensor has no endstop: its hard limits both sides.
    NOT every one of them is a stop on the arm: J3's + side and both of J6's are only where the usable range ends (J6: the
    cable wind-up), so the real joint turns on past them where this one stands still. The runtime stops before either."""
    low = np.array(cfg["joint_limit_negative"][:n], dtype=np.float64)
    high = np.array(cfg["joint_limit_positive"][:n], dtype=np.float64)
    for i in range(n):
        if int(cfg["has_hall_sensor"][i] or 0) == 1:
            continue
        (high if homing_side(cfg, i) > 0 else low)[i] = float(cfg["home_offset"][i])
    return low, high


def motor_signs(cfg: dict, n: int) -> np.ndarray:
    return 1.0 - 2.0 * np.asarray(cfg["motor_dir"][:n], dtype=np.float64)


def homing_side(cfg: dict, i: int) -> float:
    """+1 / -1: the way joint i turns to its endstop or magnet, as a JOINT value."""
    return float(motor_signs(cfg, i + 1)[i]) * (1.0 if int(cfg["homing_direction"][i]) == 0 else -1.0)


def power_up_zero(home, home_count, start, signs, ticks_per_rad, turn) -> np.ndarray:
    """Each motor's count at joint value 0. The encoder knows its place within one turn (`turn` ticks) only, and reads
    home_count (+ whole turns) with the joint at `home`: so a motor powers up at a count of 0 ... turn that says where
    the joint is within a motor turn, not in which one."""
    start_ticks, home_ticks = (signs * np.round(q * ticks_per_rad) for q in (start, home))
    return (home_count + start_ticks - home_ticks) % turn - start_ticks


def arm_physics(drives: dict, cfg: dict, gripper: str, actuator_file: str, package: str | None, start,
                scene=None) -> JointPhysics:
    """The physics for the active robot's drives ({node: SimDrive}): the description package's scene for its gripper (or
    `scene`; package: its folder, None = not installed), the actuator file, the XML's endstops and J6's magnet, the arm
    at rest at `start` (rad)."""
    from tools import mujoco_arm as ma

    if scene is None:
        name = next((f for start_of, f in SCENES.items() if gripper.startswith(start_of)), None)
        if name is None:
            raise ValueError(f"no MuJoCo scene known for the gripper {gripper} — give one with --scene")
        if package is None:
            raise ValueError("the robot models are not installed — python -m pip install -r requirements.txt, or give a "
                             "scene with --scene")
        scene = os.path.join(package, "mujoco", "par6", name)
    if not os.path.exists(scene):
        raise ValueError(f"{scene} does not exist — give a scene with --scene")
    arm = ma.load_arm(scene, actuator_file)
    plant = ma.MujocoPlant(arm)
    n = int(arm["table"]["joint_count"])
    low, high = endstops(cfg, n)
    set_endstops(arm, low + plant.offset, high + plant.offset)
    start, signs, joints = np.clip(start, low, high), motor_signs(cfg, n), [drives[i] for i in range(n)]
    home = np.array(cfg["home_offset"][:n], dtype=np.float64)
    side = [1.0 if int(cfg["homing_direction"][i]) == 0 else -1.0 for i in range(n)]
    # where homing ends on the ideal joints: the endstop, or the edge of the magnet's field
    home_count = [d.stop if d.hall is None else d.hall - s * ds.HALL_HALF_WIDTH for d, s in zip(joints, side)]
    ticks_per_rad = np.asarray(arm["table"]["joints"]["ticks_per_rad"])
    zero = power_up_zero(home, home_count, start, signs, ticks_per_rad, np.exp2(np.asarray(cfg["motor_encoder"][:n], float)))
    physics = JointPhysics(joints, arm["table"], plant, signs, start, zero)
    physics.range = (low, high)
    for i, d in enumerate(joints):
        d.stop = None                                         # the physics has the endstops
        if d.hall is not None:                                # the pin drops as homing arrives at <home_offset>
            d.hall = physics.ticks(i, home[i]) + side[i] * ds.HALL_HALF_WIDTH
    return physics
