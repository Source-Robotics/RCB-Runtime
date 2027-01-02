"""The arm's ACTUATOR MODEL: one description per joint, for simulators (2026-12-01, TODO/actuator_model_plan.md,
docs/actuator_model.md). Pure numpy — no robot, no shared memory, no simulator import — so the same file runs on the
Pi (the generator, the nets) and on a PC next to a physics simulator.

THE SOURCE is the robot XML (+ the rotor inertias of the robot's .py): build_table() turns the drive's own numbers
(motor ticks, ticks/s, mA) into joint units (rad, rad/s, Nm). tools/make_actuator_file.py saves it as
robots/<robot>_actuators.json; a simulator reads only that file (load_table).

    ticks_per_rad  = 2^encoder_bits * gear / (2 pi)        nm_per_ma = kt * gear * efficiency / 1000
    position gain  = KPP                                1/s      (a speed per position error)
    speed gain     = KPV * ticks_per_rad * nm_per_ma    Nm.s/rad
    speed integral = KIV * loop_hz * ticks_per_rad * nm_per_ma   Nm/rad   (the drive sums KIV once per loop)
    PD stiffness   = KP * ticks_per_rad * nm_per_ma     Nm/rad   PD damping = KD * ticks_per_rad * nm_per_ma  Nm.s/rad
    torque limit   = Ilim * nm_per_ma                   Nm       speed limit = Velocity_limit / ticks_per_rad  rad/s
    armature       = rotor inertia * gear^2             kg.m^2
    circuit        = phase resistance + DRIVE_RESISTANCE_OHM   ohm    voltage limit = Voltage_limit / 1000   V
    reactance      = phase inductance * pole pairs * gear      ohm per rad/s of the joint
    back-EMF       = kt * gear                                 V per rad/s of the joint

THREE LEVELS of the same model:
  exact    DriveLoops — the drive's cascade as its firmware runs it, once per loop (6250 Hz): position P -> speed PI ->
           torque, both clamped, on the drive's own speed estimate and the encoder's whole ticks. The physics must
           step at the drive's rate (the speed estimate is unstable at long steps: DriveLoops refuses them).
           Between two commands the position setpoint RUNS ON at the commanded speed, as the drive's does (2026-12-19,
           the robot XML's <setpoint_run_on_ms>): a caller that holds a command for several loops says how long ago it
           came (since_command).
  reduced  DriveLoops(estimator=ESTIMATOR_NONE, encoder_steps=False) — the same cascade and clamps on the simulator's
           TRUE speed, one state per joint (the integral), at the simulator's own step: for simulators that step in
           milliseconds.
  static   mujoco_values() — what a model file can hold without code: a position actuator's kp / kv. With the speed
           feedforward equal to the target's own speed the cascade is a PID on the position error,
               torque = (speed gain x KPP + speed integral) x e + speed gain x (feedforward speed - speed)
                        + speed integral x KPP x integral of e
           — the speed loop's integral adds POSITION STIFFNESS (on PAR6's J2 more than the proportional path), so
           kp = speed gain x KPP + speed integral, kv = speed gain. The static values drop the last term (an offset
           under load stays) and a position actuator has no feedforward speed (it lags by kv x speed / kp in a move).

FRICTION in a simulator is a BUDGET — the largest torque friction can resist with, friction_budget() — so a joint can
STICK; utility/friction_model.py is the same numbers written as a torque for a MOVING joint (the runtime's use).

THE VOLTAGE LIMIT (2026-12-19): the faster a joint turns, the more of the drive's voltage the motor's back-EMF and
inductance take; past the limit the motor gets less torque than asked for (DriveLoops._voltage_limited). The static
level has only the torque limit, at every speed.

EACH JOINT IN ITS OWN MODE (2026-12-19): DriveLoops.each() — for the simulated drives behind the real runtime
(sim/mujoco_drives.py), where one joint homes while another holds. It also has what a drive does when it is off (the
phases shorted or open).

THE TRANSMISSION'S GIVE (2026-12-28): between a joint's motor and its link the gears and belts twist. The table's
transmission_stiffness_nm_per_rad and transmission_damping_nm_s_per_rad are that spring and its damper, at the joint
(0 = a rigid joint; a table without them: every joint rigid). The drive's encoder is on the MOTOR: with a give, the
position a drive is given and the torque it returns are the motor's (in joint units, as always), and the PLANT has the
rest — the motor's inertia (the armature) on one side of the spring, the link on the other. The loops do not change.
tools/mujoco_arm.py builds it into the MuJoCo arm; OneJointSim(give=...) is the same for one joint. Without it a
simulated J2 shakes with the arm stretched out, where the real one is calm: the link is then too heavy for the speed
loop, and on the arm the spring keeps most of it off the motor. The values are small-motion ones (measured with moves
of a few hundredths of a degree, under the arm's own weight).

THE INTEGRAL'S STOP at the current limit (parameter 105, firmware 112): `anti_windup`, one switch per joint, in every call
with a speed loop. Off here (the recordings of 2026-12-14 ran on drives without it); the simulated drives switch it on.

NOT MODELLED: the current loop's own lag unless current_loop_hz is given, the few ms the current takes to settle at the
voltage limit, the drive's speed limit in torque and PD modes (parameter 101), and its optional position input filter,
integral deadband and anti-cogging (off as shipped).
"""
from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

FORMAT = 1
LOOP_HZ = 6250.0                 # the joint drive's control loop
DRIVE_RESISTANCE_OHM = 0.425     # the drive's own part of the motor's circuit: two transistors + the sense resistor
ESTIMATOR_DIRECT = "direct"      # speed = the loop's integrator + 2 w x error (the drive's default: almost no lag)
ESTIMATOR_PLAIN = "plain"        # speed = the integrator alone (a smooth second-order low-pass, about 2 / w late)
ESTIMATOR_NONE = "none"          # no estimate: the caller gives the true speed each step (the reduced model)
ESTIMATOR_TABLE = "table"        # each joint's own kind, the table's speed_estimate_kind (2026-12-03; the default)
ESTIMATORS = (ESTIMATOR_TABLE, ESTIMATOR_DIRECT, ESTIMATOR_PLAIN, ESTIMATOR_NONE)
MAX_ESTIMATOR_STEP = 0.5         # w x dt above which the speed estimate is refused (it is unstable from 0.83)
# The drive's parameter 50 (the robot XML's <speed_estimate_kind>) -> the estimator modelled here. 0, the average of 20
# loops, is not modelled. A joint whose XML sets no kind runs the drive's power-up kind, 2.
KIND_ESTIMATORS = {1: ESTIMATOR_PLAIN, 2: ESTIMATOR_DIRECT}
KIND_DEFAULT = 2

PER_JOINT = ("ticks_per_rad", "nm_per_ma", "torque_limit_nm", "speed_limit_rad_s", "armature_kgm2",
             "friction_coulomb_nm", "friction_viscous_nm_s", "friction_load_per_nm",
             "position_gain_per_s", "speed_gain_nm_s_per_rad", "speed_integral_nm_per_rad",
             "pd_stiffness_nm_per_rad", "pd_damping_nm_s_per_rad", "speed_estimate_hz")
# Per joint too, but OPTIONAL: a table written before speed_estimate_kind (2026-12-03) is read as every joint on
# KIND_DEFAULT, one written before setpoint_run_on_ms (2026-12-19) as 0 — the setpoint stands still between commands.
# The VOLTAGE keys (2026-12-19) come together or not at all; a table without them has no voltage limit.
VOLTAGE_PER_JOINT = ("voltage_limit_v", "circuit_resistance_ohm", "reactance_ohm_s_per_rad", "back_emf_v_s_per_rad")
# The GIVE keys (2026-12-28) come together or not at all too; a table without them has rigid joints.
GIVE_PER_JOINT = ("transmission_stiffness_nm_per_rad", "transmission_damping_nm_s_per_rad")
OPTIONAL_PER_JOINT = ("speed_estimate_kind", "setpoint_run_on_ms") + VOLTAGE_PER_JOINT + GIVE_PER_JOINT
RUN_ON_MAX_MS = 100              # the longest setpoint run-on the drive takes (its parameter 94)
# DriveLoops.each()'s mode per joint: the drive's own numbers (Controller_mode; 0 = idle, which brakes), and -1 = idle
# with the drive set to coast
COAST, BRAKE, POSITION, SPEED, TORQUE, PD = -1, 0, 1, 2, 3, 4


def _positive(cfg: dict, key: str, n: int) -> np.ndarray:
    """cfg[key]'s first n values as floats; every one must be finite and above zero (a table built on a missing
    gear ratio or torque constant would be wrong without a sign of it)."""
    a = np.asarray(list(cfg[key])[:n], dtype=np.float64)
    if a.shape != (n,) or not np.all(np.isfinite(a)) or not np.all(a > 0.0):
        raise ValueError(f"actuator table: '{key}' needs {n} finite values above zero, got {a.tolist()}")
    return a


def _nonnegative(cfg: dict, key: str, n: int) -> np.ndarray:
    """cfg[key]'s first n values as floats, a missing or non-finite one as 0; none below zero."""
    a = np.zeros(n)
    raw = cfg.get(key)
    for j, v in enumerate([] if raw is None else list(raw)[:n]):
        v = float(v) if v is not None else 0.0
        a[j] = v if np.isfinite(v) else 0.0
    if np.any(a < 0.0):
        raise ValueError(f"actuator table: '{key}' has a value below zero: {a.tolist()}")
    return a


def _kinds(cfg: dict, n: int) -> np.ndarray:
    """The speed estimate's kind per joint (motor_speed_estimate_kind): a missing or non-finite one is KIND_DEFAULT,
    what the drive runs when RTI sends it no kind."""
    a = np.full(n, float(KIND_DEFAULT))
    raw = cfg.get("motor_speed_estimate_kind")
    for j, v in enumerate([] if raw is None else list(raw)[:n]):
        if v is not None and np.isfinite(float(v)):
            a[j] = float(v)
    return a


def _voltage_values(cfg: dict, motors: Sequence[Sequence[float]], gear: np.ndarray) -> dict:
    """The VOLTAGE_PER_JOINT values from the XML's voltage limits (mV) and kt, and `motors` (build_table)."""
    n = gear.size
    data = np.asarray([list(m) for m in motors][:n], dtype=np.float64)
    if data.shape != (n, 3) or not np.all(np.isfinite(data)) or not np.all(data > 0.0):
        raise ValueError(f"actuator table: motors needs {n} x (phase resistance, phase inductance, pole pairs), all "
                         "above zero")
    # a limit of 0 (the drive then uses its supply, which no file here holds) is refused by _positive
    return {"voltage_limit_v": _positive(cfg, "motor_voltage_limit", n) / 1000.0,
            "circuit_resistance_ohm": data[:, 0] + DRIVE_RESISTANCE_OHM,
            "reactance_ohm_s_per_rad": data[:, 1] * data[:, 2] * gear,
            "back_emf_v_s_per_rad": _positive(cfg, "motor_kt", n) * gear}


def _give_values(transmissions: Sequence[Sequence[float]], n: int) -> dict:
    """The GIVE_PER_JOINT values from `transmissions` (build_table)."""
    data = np.asarray([list(t) for t in transmissions][:n], dtype=np.float64)
    if data.shape != (n, 2) or not np.all(np.isfinite(data)) or np.any(data < 0.0) \
            or np.any((data[:, 0] == 0.0) & (data[:, 1] > 0.0)):
        raise ValueError(f"actuator table: transmissions needs {n} x (stiffness Nm/rad, damping Nm s/rad), none below "
                         "zero, and no damping on a joint without stiffness (0 = rigid)")
    return {"transmission_stiffness_nm_per_rad": data[:, 0], "transmission_damping_nm_s_per_rad": data[:, 1]}


def build_table(cfg: dict, rotor_inertia: Sequence[float], loop_hz: float = LOOP_HZ,
                motors: Sequence[Sequence[float]] | None = None,
                transmissions: Sequence[Sequence[float]] | None = None) -> dict:
    """The actuator table from load_full_robot_config's dict and the rotor inertias (kg.m^2 at the MOTOR, one per
    joint: the robot .py's Jm). motors: per joint the motor's (phase resistance ohm, phase inductance H, pole pairs);
    None = a table without a voltage limit. transmissions: per joint the give between motor and link (stiffness Nm/rad,
    damping Nm s/rad at the joint; 0, 0 = rigid); None = a table of rigid joints. Joint units throughout; see the
    module docstring for each formula."""
    n = int(cfg["joint_num"])
    gear = np.abs(np.asarray(list(cfg["gear_ratio"])[:n], dtype=np.float64))
    if gear.shape != (n,) or not np.all(np.isfinite(gear)) or not np.all(gear > 0.0):
        raise ValueError(f"actuator table: 'gear_ratio' needs {n} finite non-zero values, got {gear.tolist()}")
    rotor = np.asarray(list(rotor_inertia)[:n], dtype=np.float64)
    if rotor.shape != (n,) or not np.all(np.isfinite(rotor)) or np.any(rotor < 0.0):
        raise ValueError(f"actuator table: rotor_inertia needs {n} finite values, none below zero")
    ticks_per_rad = np.exp2(_positive(cfg, "motor_encoder", n)) * gear / (2.0 * math.pi)
    nm_per_ma = _positive(cfg, "motor_kt", n) * gear * _positive(cfg, "gear_efficiency", n) / 1000.0
    both = ticks_per_rad * nm_per_ma                        # Nm per (mA per tick): a drive gain into joint units
    joints = {
        "ticks_per_rad": ticks_per_rad,
        "nm_per_ma": nm_per_ma,
        "torque_limit_nm": _positive(cfg, "motor_Ilim", n) * nm_per_ma,
        "speed_limit_rad_s": _positive(cfg, "motor_velocity_limit", n) / ticks_per_rad,
        "armature_kgm2": rotor * gear * gear,
        "friction_coulomb_nm": _nonnegative(cfg, "friction_coulomb_nm", n),
        "friction_viscous_nm_s": _nonnegative(cfg, "friction_viscous_nm_s", n),
        "friction_load_per_nm": _nonnegative(cfg, "friction_load_per_nm", n),
        "position_gain_per_s": _nonnegative(cfg, "motor_KPP", n),
        "speed_gain_nm_s_per_rad": _nonnegative(cfg, "motor_KPV", n) * both,
        "speed_integral_nm_per_rad": _nonnegative(cfg, "motor_KIV", n) * float(loop_hz) * both,
        "pd_stiffness_nm_per_rad": _nonnegative(cfg, "motor_KP", n) * both,
        "pd_damping_nm_s_per_rad": _nonnegative(cfg, "motor_KD", n) * both,
        "speed_estimate_hz": _positive(cfg, "motor_speed_estimate_hz", n),
        "speed_estimate_kind": _kinds(cfg, n),
        "setpoint_run_on_ms": _nonnegative(cfg, "motor_setpoint_run_on_ms", n),   # not sent = 0, the drive's power-up
    }
    if motors is not None:
        joints.update(_voltage_values(cfg, motors, gear))
    if transmissions is not None:
        joints.update(_give_values(transmissions, n))
    return {"format": FORMAT, "robot": str(cfg.get("robot_name", "")), "joint_count": n, "loop_hz": float(loop_hz),
            "joints": {k: [float(v) for v in joints[k]] for k in PER_JOINT + OPTIONAL_PER_JOINT if k in joints}}


def check_table(table: dict) -> dict:
    """The table if it is one this module reads (format, every per-joint list present and of the joint count), else
    a ValueError that says what is wrong."""
    if not isinstance(table, dict) or table.get("format") != FORMAT:
        raise ValueError(f"actuator table: format {table.get('format') if isinstance(table, dict) else None!r}, "
                         f"this module reads {FORMAT}")
    n = int(table["joint_count"])
    for key in PER_JOINT:
        values = table["joints"].get(key)
        if not isinstance(values, list) or len(values) != n or not all(math.isfinite(float(v)) for v in values):
            raise ValueError(f"actuator table: '{key}' is not {n} finite numbers")
    kinds = table["joints"].get("speed_estimate_kind")
    if kinds is not None and (not isinstance(kinds, list) or len(kinds) != n
                              or not all(float(v) in (0.0, 1.0, 2.0) for v in kinds)):
        raise ValueError(f"actuator table: 'speed_estimate_kind' is not {n} values of 0, 1 or 2")
    run_on = table["joints"].get("setpoint_run_on_ms")
    if run_on is not None and (not isinstance(run_on, list) or len(run_on) != n
                               or not all(float(v) in range(RUN_ON_MAX_MS + 1) for v in run_on)):
        raise ValueError(f"actuator table: 'setpoint_run_on_ms' is not {n} whole numbers of 0-{RUN_ON_MAX_MS} ms")
    voltage = [table["joints"].get(key) for key in VOLTAGE_PER_JOINT]
    if any(v is not None for v in voltage) and not all(
            isinstance(v, list) and len(v) == n and all(math.isfinite(float(x)) and float(x) > 0.0 for x in v)
            for v in voltage):
        raise ValueError(f"actuator table: {', '.join(VOLTAGE_PER_JOINT)} go together, {n} numbers above zero each")
    give = [table["joints"].get(key) for key in GIVE_PER_JOINT]
    if any(v is not None for v in give) and not (
            all(isinstance(v, list) and len(v) == n and all(math.isfinite(float(x)) and float(x) >= 0.0 for x in v)
                for v in give)
            and all(float(k) > 0.0 or float(c) == 0.0 for k, c in zip(*give))):
        raise ValueError(f"actuator table: {', '.join(GIVE_PER_JOINT)} go together, {n} numbers each, none below zero, "
                         "and no damping on a joint without stiffness (0 = rigid)")
    return table


def give_of(table: dict) -> tuple:
    """(stiffness Nm/rad, damping Nm s/rad) of each joint's give, arrays; zeros for a rigid joint and for a table
    without the GIVE_PER_JOINT keys."""
    j, n = table["joints"], int(table["joint_count"])
    return tuple(np.asarray(j.get(key, [0.0] * n), dtype=np.float64) for key in GIVE_PER_JOINT)


def _present(table: dict) -> tuple:
    """The per-joint keys this table holds: PER_JOINT and those of OPTIONAL_PER_JOINT it has."""
    return PER_JOINT + tuple(k for k in OPTIONAL_PER_JOINT if k in table["joints"])


def estimators_of(table: dict) -> list:
    """Each joint's estimator from the table's speed_estimate_kind (KIND_DEFAULT where the table has none); a ValueError
    for a kind this module does not model (0, the average)."""
    n = int(table["joint_count"])
    kinds = table["joints"].get("speed_estimate_kind", [float(KIND_DEFAULT)] * n)
    out = []
    for j, k in enumerate(kinds):
        if int(k) not in KIND_ESTIMATORS:
            raise ValueError(f"actuator table: joint {j + 1}'s speed estimate is kind {int(k)} (the average of 20 "
                             "loops), which is not modelled — pass estimator=ESTIMATOR_DIRECT or ESTIMATOR_PLAIN")
        out.append(KIND_ESTIMATORS[int(k)])
    return out


def save_table(table: dict, path: str | Path) -> None:
    """Write the table as JSON (sorted keys, 12 significant digits: the same XML always gives the same bytes)."""
    check_table(table)
    out = dict(table)
    out["joints"] = {k: [float(f"{float(v):.12g}") for v in table["joints"][k]] for k in _present(table)}
    Path(path).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def load_table(path: str | Path) -> dict:
    """Read a table written by save_table (checked)."""
    return check_table(json.loads(Path(path).read_text(encoding="utf-8")))


def same_table(a: dict, b: dict, rel: float = 1e-9) -> bool:
    """Do two tables hold the same numbers (to the file's rounding)?"""
    if (a.get("format"), a.get("robot"), a.get("joint_count"), a.get("loop_hz"), a.get("model_joint_names")) != \
            (b.get("format"), b.get("robot"), b.get("joint_count"), b.get("loop_hz"), b.get("model_joint_names")):
        return False
    if _present(a) != _present(b):
        return False
    return all(np.allclose(a["joints"][k], b["joints"][k], rtol=rel, atol=0.0) for k in _present(a))


def mujoco_values(table: dict) -> dict:
    """The table as the per-joint values of a MuJoCo model: armature, damping (the viscous friction), frictionloss
    (the Coulomb friction: the budget without its load part — friction_budget() adds that per step), forcerange (the
    torque limit, +-), and the STATIC control law as a position actuator's kp / kv: kp = speed gain x KPP + speed
    integral, kv = speed gain (the module docstring says what that leaves out). Lists, one value per joint."""
    j = check_table(table)["joints"]
    kv = np.asarray(j["speed_gain_nm_s_per_rad"])
    kp = kv * np.asarray(j["position_gain_per_s"]) + np.asarray(j["speed_integral_nm_per_rad"])
    return {"armature": list(j["armature_kgm2"]), "damping": list(j["friction_viscous_nm_s"]),
            "frictionloss": list(j["friction_coulomb_nm"]), "forcerange": list(j["torque_limit_nm"]),
            "kp": [float(v) for v in kp], "kv": [float(v) for v in kv]}


def friction_budget(table: dict, gravity_torque, out=None):
    """The friction budget per joint, Nm: coulomb + load x |gravity torque on the joint|. A simulator applies friction
    as whatever stops the joint, up to this (plus viscous x |speed|). Above the runtime friction model's smoothing
    speed the two are the same torque."""
    j = table["joints"]
    f = np.zeros(int(table["joint_count"])) if out is None else out
    np.abs(gravity_torque, out=f)
    np.multiply(f, j["friction_load_per_nm"], out=f)
    np.add(f, j["friction_coulomb_nm"], out=f)
    return f


class DriveLoops:
    """The joint drives' control loops in joint units, every joint at once (arrays of the joint count). One call of
    position() / velocity() / pd() / torque() is ONE loop of the drive: call exactly one of them per physics step, in
    time order, with dt = the step (the drive's own is 1 / loop_hz).

    estimator         ESTIMATOR_TABLE (the default, 2026-12-03): each joint's own kind, as the robot XML sets it for
                      the drive (the table's speed_estimate_kind; the direct PLL where it has none); ESTIMATOR_DIRECT
                      or ESTIMATOR_PLAIN: that one for every joint — the drive's own speed estimate from the position;
                      ESTIMATOR_NONE: no estimate — every call is given the true speed (speed=...), and any step length
                      is taken (the reduced model; use it with encoder_steps off)
    current_loop_hz   None = the torque is the command at once; a value (or one per joint) = a first-order lag at
                      that bandwidth, the current loop's
    encoder_steps     True = the drive sees the position in whole encoder ticks, as on the arm
    The voltage limit holds in every mode when the table has the VOLTAGE_PER_JOINT keys.

    The setpoint's run-on (position() and pd(); the drive's Setpoint_forward, firmware 111+): since_command = seconds
    since the command came, 0 in the loop it comes in. The position setpoint is then the command + its speed x that
    time, for at most the table's setpoint_run_on_ms, and stands after it. The default 0 is a new command every loop:
    nothing runs on.
    """

    def __init__(self, table: dict, estimator: str = ESTIMATOR_TABLE, current_loop_hz=None,
                 encoder_steps: bool = True):
        if estimator not in ESTIMATORS:
            raise ValueError(f"DriveLoops: estimator {estimator!r} is not one of {ESTIMATORS}")
        j = check_table(table)["joints"]
        self.n = int(table["joint_count"])
        self.estimator = estimator
        per_joint = estimators_of(table) if estimator == ESTIMATOR_TABLE else [estimator] * self.n
        self.direct = np.array([e == ESTIMATOR_DIRECT for e in per_joint])   # per joint: the direct PLL, else plain
        self.encoder_steps = bool(encoder_steps)
        self.ticks_per_rad = np.asarray(j["ticks_per_rad"], dtype=np.float64)
        self.torque_limit = np.asarray(j["torque_limit_nm"], dtype=np.float64)
        self.speed_limit = np.asarray(j["speed_limit_rad_s"], dtype=np.float64)
        self.position_gain = np.asarray(j["position_gain_per_s"], dtype=np.float64)
        self.speed_gain = np.asarray(j["speed_gain_nm_s_per_rad"], dtype=np.float64)
        self.speed_integral = np.asarray(j["speed_integral_nm_per_rad"], dtype=np.float64)
        self.pd_stiffness = np.asarray(j["pd_stiffness_nm_per_rad"], dtype=np.float64)
        self.pd_damping = np.asarray(j["pd_damping_nm_s_per_rad"], dtype=np.float64)
        self.estimate_w = 2.0 * math.pi * np.asarray(j["speed_estimate_hz"], dtype=np.float64)
        # the longest run-on, s: the drive counts it in whole loops, rounded down (6 ms = 37 loops = 5.92 ms)
        loop_hz = float(table["loop_hz"])
        self.run_on_s = np.floor(np.asarray(j.get("setpoint_run_on_ms", [0.0] * self.n), dtype=np.float64)
                                 * loop_hz / 1000.0) / loop_hz
        # the voltage limit, V (None: the table has none), and the motor's circuit at the joint
        self.voltage_limit = np.asarray(j["voltage_limit_v"], dtype=np.float64) if "voltage_limit_v" in j else None
        if self.voltage_limit is not None:
            self.resistance = np.asarray(j["circuit_resistance_ohm"], dtype=np.float64)
            self.reactance = np.asarray(j["reactance_ohm_s_per_rad"], dtype=np.float64)
            self.back_emf = np.asarray(j["back_emf_v_s_per_rad"], dtype=np.float64)
            self.nm_per_a = np.asarray(j["nm_per_ma"], dtype=np.float64) * 1000.0
        self.current_w = None if current_loop_hz is None else \
            2.0 * math.pi * np.broadcast_to(np.asarray(current_loop_hz, dtype=np.float64), (self.n,)).copy()
        self.anti_windup = np.zeros(self.n, dtype=bool)   # parameter 105: the speed loop's integral stops at the limit
        self.integral = np.zeros(self.n)        # the speed loop's integral, Nm
        self.speed = np.zeros(self.n)           # the speed estimate the loops use, rad/s
        self.speed_setpoint = np.zeros(self.n)  # the speed loop's setpoint of the last call, rad/s
        self.out = np.zeros(self.n)             # the torque of the last call, Nm (this buffer is returned)
        self._pll_err = np.zeros(self.n)
        self._pll_int = np.zeros(self.n)
        self._q_seen = np.zeros(self.n)
        self._ready = False

    def encoder(self, q) -> np.ndarray:
        """The position as the drive reads it: whole encoder ticks, in rad (unchanged with encoder_steps off)."""
        q = np.asarray(q, dtype=np.float64)
        return np.round(q * self.ticks_per_rad) / self.ticks_per_rad if self.encoder_steps else q.copy()

    def reset(self, q, speed=0.0) -> None:
        """Start again from this state: the integral empty, the speed estimate at `speed`, no torque."""
        self._q_seen[:] = self.encoder(q)
        self._pll_int[:] = speed
        self._pll_err[:] = 0.0
        self.speed[:] = speed
        self.speed_setpoint[:] = 0.0
        self.integral[:] = 0.0
        self.out[:] = 0.0
        self._ready = True

    def _measure(self, q, dt: float, speed) -> np.ndarray:
        """One loop of the speed estimate from the encoder position (or the given true speed with ESTIMATOR_NONE);
        returns the position the drive sees (rad)."""
        if not dt > 0.0:
            raise ValueError("DriveLoops: dt must be above zero")
        if self.estimator == ESTIMATOR_NONE:
            if speed is None:
                raise ValueError("DriveLoops: with ESTIMATOR_NONE every call needs speed= (the joint's true speed)")
            if not self._ready:
                self.reset(q, speed)
            self.speed[:] = speed
            return self.encoder(q)
        if speed is not None:
            raise ValueError("DriveLoops: speed= is only for ESTIMATOR_NONE — this drive estimates its own speed")
        if float(np.max(self.estimate_w)) * dt > MAX_ESTIMATOR_STEP:
            raise ValueError(f"DriveLoops: a step of {dt * 1e3:.3f} ms is too long for a "
                             f"{float(np.max(self.estimate_w)) / (2.0 * math.pi):.0f} Hz speed estimate — step the "
                             "physics at the drive's rate, or use the reduced model (ESTIMATOR_NONE)")
        if not self._ready:
            self.reset(q)
        seen = self.encoder(q)
        delta = self._pll_err + (seen - self._q_seen) - self.speed * dt
        self._q_seen[:] = seen
        self._pll_int += self.estimate_w * self.estimate_w * dt * delta
        d = self.direct
        # the direct PLL: speed = integrator + 2 w x error; the plain one: the integrator alone, the error carried
        # less the part the proportional path would have taken, and the drive's snap to zero at standstill
        self._pll_err[:] = np.where(d, delta, delta * (1.0 - 2.0 * self.estimate_w * dt))
        snap = 0.5 * self.estimate_w * self.estimate_w * dt / self.ticks_per_rad
        self._pll_int[~d & (np.abs(self._pll_int) < snap)] = 0.0
        self.speed[:] = np.where(d, self._pll_int + 2.0 * self.estimate_w * delta, self._pll_int)
        return seen

    def _voltage_limited(self, torque, limit) -> np.ndarray:
        """The torque the motor settles at when the drive asks for `torque` at the present speed, with the voltage
        `limit` V: `torque` itself while the voltage it takes is below V.

        The drive's two current loops (d: 0 asked, q: the torque current) have their integrals, and then their outputs,
        scaled back together to the length V (its limit_norm). They come to rest where the current error is parallel to
        the voltage: asked - i = a U with |U| = V, a >= 0. With the motor's U = (R + jX) i + jE (X = reactance x speed,
        E = back-EMF x speed) and 1 / (R + jX) = g - jb that is
            U (a + g - jb) = S = asked + jE (g - jb)      so      a = sqrt(|S|^2 / V^2 - b^2) - g
        and a <= 0 means V is enough. The drive does not weaken the field: past the limit this is less than the best
        the motor could do at V. A joint driven above its speed range can brake a little harder than asked."""
        x, emf = self.reactance * self.speed, self.back_emf * self.speed
        z2 = self.resistance * self.resistance + x * x
        g, b = self.resistance / z2, x / z2
        s_d, s_q = emf * b, torque / self.nm_per_a + emf * g
        over = (s_d * s_d + s_q * s_q) / (limit * limit) - b * b
        a = np.maximum(np.sqrt(np.maximum(over, 0.0)) - g, 0.0)
        u_q = (s_q * (a + g) + s_d * b) / ((a + g) * (a + g) + b * b)
        return torque - a * u_q * self.nm_per_a

    def _deliver(self, command, dt: float) -> np.ndarray:
        """The commanded torque clamped to the torque limit, then what the voltage limit leaves of it, through the
        current loop's lag when one is set."""
        np.clip(command, -self.torque_limit, self.torque_limit, out=command)
        if self.voltage_limit is not None:
            command = self._voltage_limited(command, self.voltage_limit)
        if self.current_w is None:
            self.out[:] = command
        else:
            self.out += (1.0 - np.exp(-self.current_w * dt)) * (command - self.out)
        return self.out

    def _speed_loop(self, setpoint, torque_ff, dt: float) -> np.ndarray:
        """The speed PI: the setpoint clamped to the speed limit; the integral summed (with `anti_windup` not further into
        the torque limit) and clamped at it; proportional + integral + feedforward clamped again."""
        np.clip(setpoint, -self.speed_limit, self.speed_limit, out=self.speed_setpoint)
        error = self.speed_setpoint - self.speed
        full = self.speed_gain * error + torque_ff + self.integral
        held = self.anti_windup & (((full >= self.torque_limit) & (error > 0.0))
                                   | ((full <= -self.torque_limit) & (error < 0.0)))
        self.integral += np.where(held, 0.0, error * self.speed_integral * dt)
        np.clip(self.integral, -self.torque_limit, self.torque_limit, out=self.integral)
        return self._deliver(self.speed_gain * error + self.integral + torque_ff, dt)

    def _run_on(self, q_target, speed, since_command: float) -> np.ndarray:
        """The position setpoint now, rad: the command's + how far it has run on at the command's speed."""
        if not since_command >= 0.0:
            raise ValueError("DriveLoops: since_command (s since the command came) cannot be below zero")
        return np.asarray(q_target, dtype=np.float64) + speed * np.minimum(since_command, self.run_on_s)

    def position(self, q_target, q, dt: float, speed_ff=0.0, torque_ff=0.0, speed=None,
                 since_command: float = 0.0) -> np.ndarray:
        """Position mode: speed setpoint = position gain x (target - position) + speed feedforward, then the speed
        loop. The target runs on at speed_ff. Returns the joint torque, Nm."""
        target = self._run_on(q_target, speed_ff, since_command)
        seen = self._measure(q, dt, speed)
        return self._speed_loop(self.position_gain * (target - seen) + speed_ff, torque_ff, dt)

    def velocity(self, speed_target, q, dt: float, torque_ff=0.0, speed=None) -> np.ndarray:
        """Velocity mode: the speed loop on the given setpoint."""
        self._measure(q, dt, speed)
        return self._speed_loop(np.zeros(self.n) + speed_target, torque_ff, dt)

    def pd(self, q_target, q, dt: float, speed_target=0.0, torque_ff=0.0, speed=None,
           since_command: float = 0.0) -> np.ndarray:
        """PD mode: stiffness x position error + damping x speed error + feedforward, clamped. No integral, no speed
        limit (as in the drive). The target runs on at speed_target."""
        target = self._run_on(q_target, speed_target, since_command)
        seen = self._measure(q, dt, speed)
        return self._deliver(self.pd_stiffness * (target - seen)
                             + self.pd_damping * (speed_target - self.speed) + torque_ff, dt)

    def torque(self, torque, q, dt: float, speed=None) -> np.ndarray:
        """Current mode: the commanded torque, clamped. The speed estimate still runs (the drive reports it)."""
        self._measure(q, dt, speed)
        return self._deliver(np.zeros(self.n) + torque, dt)

    def each(self, mode, q_target, speed_target, torque, q, dt: float, true_speed, since_command) -> np.ndarray:
        """One loop with every joint in its OWN mode (COAST ... PD, an integer array). q_target, speed_target and torque
        are each joint's command as its mode takes it: position mode the target, the speed feedforward and the torque
        feedforward; speed mode the speed and the torque feedforward; PD mode all three; torque mode the torque. A joint
        in position, speed, PD or torque mode gets what position() ... torque() give it. true_speed: the joints' real
        speed, for the brake of a drive that is off: its shorted phases act on the motor, not on the drive's estimate.

        The integral moves in position and speed mode only. When it is dropped is the caller's (the drive does it when a
        position or speed command finds it in any other mode).

        Every argument but dt is an array. Joint by joint in plain numbers and not as arrays: for six joints that takes a
        third of the time, and the simulated drives have to keep up with the real clock."""
        if self.estimator == ESTIMATOR_NONE or self.voltage_limit is None or self.current_w is not None:
            raise ValueError("DriveLoops.each: needs the drive's own speed estimate and the motor's circuit values, and has "
                             "no current-loop lag")
        if not dt > 0.0 or float(since_command.min()) < 0.0:
            raise ValueError("DriveLoops.each: dt must be above zero, since_command not below")
        if max(self.estimate_w.tolist()) * dt > MAX_ESTIMATOR_STEP:
            raise ValueError(f"DriveLoops.each: a step of {dt * 1e3:.3f} ms is too long for this speed estimate")
        if not self._ready:
            self.reset(q)
        columns = (mode, q_target, speed_target, torque, q, true_speed, since_command, self.ticks_per_rad, self.run_on_s,
                   self.estimate_w, self.direct, self.position_gain, self.speed_gain, self.speed_integral, self.pd_stiffness,
                   self.pd_damping, self.speed_limit, self.torque_limit, self.anti_windup, self.voltage_limit,
                   self.resistance, self.reactance, self.back_emf, self.nm_per_a, self._q_seen, self._pll_err,
                   self._pll_int, self.speed, self.integral, self.speed_setpoint)
        rows = []
        for (m, target, want, push, at, turning, age, ticks, run_on, w, direct, kpp, kpv, kiv, kp, kd, top_speed, limit,
             hold, volts, r, reactance, emf, nm_per_a, last, err, integ, v, total, setpoint) in zip(
                *[c.tolist() for c in columns]):
            # the speed estimate (_measure)
            seen = round(at * ticks) / ticks if self.encoder_steps else at
            delta = err + (seen - last) - v * dt
            integ += w * w * dt * delta
            if direct:
                err, v = delta, integ + 2.0 * w * delta
            else:
                err = delta * (1.0 - 2.0 * w * dt)
                if abs(integ) < 0.5 * w * w * dt / ticks:
                    integ = 0.0
                v = integ
            if m <= BRAKE:
                out = 0.0
                if m == BRAKE:       # phases shorted: the back-EMF drives a current through the motor's own circuit
                    x = reactance * turning
                    out = -nm_per_a * emf * turning * r / (r * r + x * x)
                rows.append((seen, err, integ, v, total, setpoint, out))
                continue
            if m == POSITION or m == SPEED:
                setpoint = want
                if m == POSITION:
                    setpoint += kpp * (target + want * min(age, run_on) - seen)
                setpoint = min(max(setpoint, -top_speed), top_speed)
                error = setpoint - v
                push += kpv * error                                                     # proportional + feedforward
                full = push + total
                if not (hold and ((full >= limit and error > 0.0) or (full <= -limit and error < 0.0))):
                    total += error * kiv * dt
                total = min(max(total, -limit), limit)      # also while it is held: the limit may have come down
                push += total
            elif m == PD:
                push += kp * (target + want * min(age, run_on) - seen) + kd * (want - v)
            out = min(max(push, -limit), limit)
            # the voltage the motor would need for it at this speed; only past the limit is there less (_voltage_limited)
            amps, x, back = out / nm_per_a, reactance * v, emf * v
            if (r * amps + back) ** 2 + (x * amps) ** 2 > volts * volts:
                z2 = r * r + x * x
                g, b = r / z2, x / z2
                s_d, s_q = back * b, amps + back * g
                a = math.sqrt(max((s_d * s_d + s_q * s_q) / (volts * volts) - b * b, 0.0)) - g
                if a > 0.0:
                    out -= a * (s_q * (a + g) + s_d * b) / ((a + g) * (a + g) + b * b) * nm_per_a
            rows.append((seen, err, integ, v, total, setpoint, out))
        (self._q_seen[:], self._pll_err[:], self._pll_int[:], self.speed[:], self.integral[:], self.speed_setpoint[:],
         self.out[:]) = np.array(rows).T
        return self.out


class OneJointSim:
    """ONE joint stepped the way a physics simulator steps it, for the nets and for checks without a simulator:
    inertia (link + armature, kg.m^2), an optional gravity torque gravity(q) (Nm on the joint), and friction as a
    budget — the torque that would stop the joint within the step, clipped to coulomb + load x |gravity| + viscous x
    |speed| — so the joint sticks when the other torques are inside the budget.

    give: None = a rigid joint. (rotor inertia kg.m^2 at the joint, stiffness Nm/rad, damping Nm s/rad) = a motor and a
    link with a spring and a damper between them (the module docstring): `inertia` is then the LINK's alone, q and speed
    are the MOTOR's (what the drive's encoder reads), link_q and link_speed the link's; the motor torque and the
    friction act on the motor, gravity on the link (at link_q). The spring's own force is taken at the step's start and
    its damper's at the step's end, as MuJoCo does: the step must be short against the motor on its spring
    (sqrt(stiffness / rotor inertia) x dt well under 1; at the drive's 1 / 6250 s up to some 10 000 Nm/rad on PAR6)."""

    def __init__(self, inertia: float, coulomb: float = 0.0, viscous: float = 0.0, load: float = 0.0,
                 gravity: Callable[[float], float] | None = None, q: float = 0.0, speed: float = 0.0,
                 give: Sequence[float] | None = None):
        if not inertia > 0.0:
            raise ValueError("OneJointSim: inertia must be above zero")
        self.inertia, self.coulomb, self.viscous, self.load = float(inertia), float(coulomb), float(viscous), float(load)
        self.gravity = gravity
        self.q, self.speed, self.t = float(q), float(speed), 0.0
        self.friction = 0.0                      # the friction torque of the last step, Nm
        self.give = None if give is None else tuple(float(v) for v in give)
        if self.give is not None and not (len(self.give) == 3 and self.give[0] > 0.0 and self.give[1] > 0.0
                                          and self.give[2] >= 0.0):
            raise ValueError("OneJointSim: give is (rotor inertia, stiffness, damping), the first two above zero")
        self.link_q, self.link_speed = self.q, self.speed
        if self.give is not None:                # at rest the link hangs in the spring: gravity / stiffness below the motor
            for _ in range(20):
                self.link_q = self.q + (float(gravity(self.link_q)) if gravity is not None else 0.0) / self.give[1]

    def step(self, motor_torque: float, dt: float) -> None:
        """One step of dt seconds under this motor torque (Nm at the joint)."""
        if self.give is not None:
            self._step_give(self.give, float(motor_torque), dt)
            return
        g = float(self.gravity(self.q)) if self.gravity is not None else 0.0
        net = float(motor_torque) + g
        budget = self.coulomb + self.load * abs(g) + self.viscous * abs(self.speed)
        stop = self.inertia / dt * self.speed + net          # what the other torques + the motion amount to
        if abs(stop) <= budget:                              # friction can stop it within the step: it stands
            self.friction = -stop
            self.speed = 0.0
        else:
            self.friction = -math.copysign(budget, stop)
            self.speed += (net + self.friction) / self.inertia * dt
        self.q += self.speed * dt
        self.link_q, self.link_speed = self.q, self.speed
        self.t += dt

    def _step_give(self, give: tuple, motor_torque: float, dt: float) -> None:
        """step() for a joint with this give: the motor (q, speed) and the link (link_q, link_speed)."""
        rotor, stiffness, damping = give
        g = float(self.gravity(self.link_q)) if self.gravity is not None else 0.0
        spring = stiffness * (self.q - self.link_q)          # on the link; the motor feels the opposite
        on_motor = rotor / dt * self.speed + motor_torque - spring
        on_link = self.inertia / dt * self.link_speed + g + spring
        budget = self.coulomb + self.load * abs(g) + self.viscous * abs(self.speed)
        link_alone = on_link / (self.inertia / dt + damping)   # the link's new speed if the motor stands
        stop = on_motor + damping * link_alone               # what friction has to take for the motor to stand
        if abs(stop) <= budget:
            self.friction = -stop
            self.speed, self.link_speed = 0.0, link_alone
        else:
            self.friction = -math.copysign(budget, stop)
            a, b = rotor / dt + damping, self.inertia / dt + damping
            det = a * b - damping * damping
            on_motor += self.friction
            self.speed, self.link_speed = (b * on_motor + damping * on_link) / det, (damping * on_motor + a * on_link) / det
        self.q += self.speed * dt
        self.link_q += self.link_speed * dt
        self.t += dt
