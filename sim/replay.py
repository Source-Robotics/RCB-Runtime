"""Replay a recording of the arm in a simulator and say how far apart the two are (2026-12-01,
TODO/actuator_model_plan.md phase 2, docs/actuator_model.md). Pure numpy: the simulator is handed in as a PLANT.

A RECORDING is what api_tests/66_tracking.py saves: <run>.npz — per tick (4 ms) the measured position / speed /
torque (j_p, j_s, j_t), what the robot commanded (j_pc, j_sc, j_tc), its commanded acceleration (j_ac) and, when
recorded, the inertia part of the commanded torque (j_t_inertia), ordered by `tick` — and <run>.json: the moves
(records: set, label, joint, t0, t1 in ticks), the gain sets, what each set ran with (settings; before 2026-12-20 worked
out from the run's arguments, set_settings()), the tick length.

replay_segment() plays ONE move's commanded stream into the plant through the drive loops
(sim.actuator_model.DriveLoops): each tick's command stays in force for the drive loops of that tick (25 at 6250 Hz),
its position running on at its speed as the table's setpoint_run_on_ms says (2026-12-19); the plant starts from the
measured state at the move's first tick. A table without the run-on holds the position still for the tick: the torque
is then a sawtooth at speed and the value read at the tick's end its lowest point, not what the joint needs to move.

  feedforward "model"     the drives get what holds THIS plant (its own gravity and velocity terms) + the recording's
                          inertia part + the friction model's torque in a set that ran with the friction feedforward —
                          the simulated arm is then in the real arm's situation even where the two gravity models
                          differ (the default)
              "recorded"  the drives get the recording's commanded torque as it is
  delay_s                 the commands reach the drives this much later (the fieldbus, the tick's send time)
  control                 "pid" the drives' position and speed loops, "pd" their PD law (a run's set 'pd', 2026-12-20: the
                          gains KP / KD it ran with, the friction feedforward always on, as the runtime has it there). The
                          drives' own speed limit in PD (parameter 101, 1.1 x the joint's) is not in the model

compare_segment() then lines the two up (the best time shift: the measured values are a few ms old when they are
stamped) and gives, per joint and per PHASE of the commanded motion — still, slow (starts, ends, reversals: under
20 % of the move's top speed), accelerating, cruising, after_stop (0.3 s) —
  gap_deg         RMS of simulated - measured position
  raw_gap_deg     the same without lining them up: the timing is in it
  real_err_deg    RMS of commanded - measured        sim_err_deg   RMS of commanded - simulated
  torque_gap_nm   RMS of the difference in the torque the loops ADDED beyond their feedforward (measured - commanded
                  on the arm; drive torque - feedforward in the simulator): friction and model error, without the
                  gravity both sides fed forward
  real_added_nm   RMS of that added torque on the arm, for scale
A torque is read when the NEXT command already goes out, and on the arm the reading is the time shift older still: the
added torque is therefore taken against the feedforward that was IN FORCE, one tick and the shift before (2026-12-20;
until then against the command of the same tick, which read every quick change of the feedforward as added torque: up to
0.8 Nm on J2 in a replay of a plant against itself).
Where the gap sits says what the model lacks: slow / still = friction near standstill; accelerating = inertia or
the torque scale; cruising = viscous friction or the speed limits; after_stop = compliance, ringing.

A PLANT is any object with: set_state(q, v), position() -> q, speed() -> v, bias() -> the torque that holds it at
its state, step(torque, dt) — arrays of the joint count in the ROBOT's joint values (rad, rad/s, Nm). It applies its
own friction. IndependentJoints is one (rigid joints that do not act on each other); tools/mujoco_arm.py has the
MuJoCo one. A joint with a give between motor and link (sim/actuator_model.py, 2026-12-28): its position and speed are
its MOTOR's, as the drive's encoder reads them, and the torque goes to the motor. The MuJoCo plant has the give of the
actuator table; IndependentJoints' joints are rigid whatever the table says.
"""
from __future__ import annotations

import json
import math
import re
import warnings
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from sim import actuator_model as am
from utility.friction_model import V_SMOOTH

SERIES = ("j_p", "j_pc", "j_s", "j_sc", "j_ac", "j_t", "j_tc")
OPTIONAL = ("j_t_inertia",)
PHASES = ("still", "slow", "accelerating", "cruising", "after_stop")
METRICS = ("gap_deg", "raw_gap_deg", "real_err_deg", "sim_err_deg", "torque_gap_nm", "real_added_nm")
MOVING_SHARE, SLOW_SHARE, ACCEL_SHARE = 0.02, 0.2, 0.2      # of the move's top commanded speed / acceleration
AFTER_STOP_S = 0.3
SHIFT_MAX_S, SHIFT_STEP_S = 0.012, 0.0005


def load_run(json_path: str | Path) -> dict:
    """A saved run: its .json as a dict, with the arrays of its .npz under 'arrays'."""
    json_path = str(json_path)
    run = json.loads(Path(json_path).read_text(encoding="utf-8"))
    npz = Path(json_path[:-5] + ".npz")
    if not npz.exists():
        raise FileNotFoundError(f"{npz} is missing — on the robot, with the arm disabled: "
                                f"api_tests/66_tracking.py --reanalyse <the run's .json> writes it")
    raw = np.load(npz, allow_pickle=False)
    run["arrays"] = {k: raw[k] for k in raw.files}
    return run


def segment(run: dict, record: dict) -> dict:
    """One move (a record's ticks t0..t1) on a FULL tick grid: ticks the recording lost are filled in by straight
    lines and marked in 'recorded' (False), so the replay sees every command the drives saw, near enough."""
    arrays = run["arrays"]
    tick = np.asarray(arrays["tick"], dtype=np.int64)
    keep = (tick >= int(record["t0"])) & (tick <= int(record["t1"]))
    if int(np.count_nonzero(keep)) < 2:
        raise ValueError(f"the recording has fewer than 2 ticks in {record.get('label', record)}")
    have = tick[keep]
    grid = np.arange(int(have[0]), int(have[-1]) + 1)
    out: dict = {"tick": grid, "recorded": np.isin(grid, have), "dt": float(run.get("delta_t", 0.004))}
    n = np.asarray(arrays["j_p"]).shape[1]
    for key in SERIES + OPTIONAL:
        if key in arrays:
            src = np.asarray(arrays[key], dtype=np.float64)[keep]
            out[key] = np.column_stack([np.interp(grid, have, src[:, j]) for j in range(n)])
        elif key in OPTIONAL:
            out[key] = np.zeros((grid.size, n))
        else:
            raise KeyError(f"the recording has no '{key}'")
    return out


def with_drive_gains(table: dict, gains: Sequence[dict]) -> dict:
    """The table with another set of drive gains: one {KPP, KPV, KIV} per joint in the DRIVE's units (a run's
    'gains' entry), with KP and KD too where the run saved them ('pd_gains'), converted as
    sim.actuator_model.build_table converts the XML's."""
    joints = table["joints"]
    n = int(table["joint_count"])
    if len(gains) < n:
        raise ValueError(f"with_drive_gains: {len(gains)} gain sets for {n} joints")
    both = np.asarray(joints["ticks_per_rad"]) * np.asarray(joints["nm_per_ma"])
    new = {key: list(values) for key, values in joints.items()}
    new["position_gain_per_s"] = [float(gains[i]["KPP"]) for i in range(n)]
    new["speed_gain_nm_s_per_rad"] = [float(gains[i]["KPV"]) * float(both[i]) for i in range(n)]
    new["speed_integral_nm_per_rad"] = [float(gains[i]["KIV"]) * float(table["loop_hz"]) * float(both[i])
                                        for i in range(n)]
    for name, key in (("KP", "pd_stiffness_nm_per_rad"), ("KD", "pd_damping_nm_s_per_rad")):
        if all(name in gains[i] for i in range(n)):
            new[key] = [float(gains[i][name]) * float(both[i]) for i in range(n)]
    return am.check_table(dict(table, joints=new))


# api_tests/66_tracking.py's set names that are no gain set: (inertia, Coriolis, friction) fed forward. A profile's name
# (how the move was planned) runs with the first two. Both ran on the gains 'new'.
FEEDFORWARD_SETS = {"off": (False, False, False), "inertia": (True, False, False), "coriolis": (False, True, False),
                    "inertia+coriolis": (True, True, False), "friction": (False, False, True),
                    "inertia+coriolis+friction": (True, True, True), "pd": (True, True, True)}
PROFILE_SETS = ("trapezoid", "ruckig", "s_curve", "quintic", "toppra")


def set_settings(run: dict, label) -> dict | None:
    """What the run's set `label` ran with: {"gains": the key in run['gains'], "friction": bool, "control": "pid" | "pd" (missing:
    "pid"), ...}. Saved with the run
    since 2026-12-20; before that from the set's own name, which the label carries with '_rf' (the tick order) and the
    number of a repeat behind it: 'old_rf2' is the second 'old_rf', on the gains 'old'. None: it cannot be told."""
    saved = (run.get("settings") or {}).get(label)
    if saved is not None:
        return saved
    gains = run.get("gains") or {}
    name = str(label)
    if name not in gains:
        name = re.sub(r"\d+$", "", name)
        name = name[:-3] if name.endswith("_rf") else name
    if name in gains:
        return {"gains": name, "friction": False}
    if (name in FEEDFORWARD_SETS or name in PROFILE_SETS) and "new" in gains:
        return {"gains": "new", "friction": name in FEEDFORWARD_SETS and FEEDFORWARD_SETS[name][2]}
    return None


class IndependentJoints:
    """A plant of rigid joints that do not act on each other: one sim.actuator_model.OneJointSim per joint, with the
    table's friction (x friction_scale, a number or one per joint). inertia: kg.m^2 per joint (link + armature).
    gravity: None, or one function q -> torque on the joint (Nm) per joint (None for a joint without)."""

    def __init__(self, table: dict, inertia: Sequence[float], gravity=None, friction_scale=1.0):
        joints = table["joints"]
        self.n = int(table["joint_count"])
        scale = np.broadcast_to(np.asarray(friction_scale, dtype=np.float64), (self.n,))
        self.joints = [am.OneJointSim(float(inertia[i]), coulomb=joints["friction_coulomb_nm"][i] * scale[i],
                                      viscous=joints["friction_viscous_nm_s"][i] * scale[i],
                                      load=joints["friction_load_per_nm"][i] * scale[i],
                                      gravity=None if gravity is None else gravity[i]) for i in range(self.n)]

    def set_state(self, q, v) -> None:
        for i, joint in enumerate(self.joints):
            joint.q, joint.speed = float(q[i]), float(v[i])

    def position(self) -> np.ndarray:
        return np.array([joint.q for joint in self.joints])

    def speed(self) -> np.ndarray:
        return np.array([joint.speed for joint in self.joints])

    def bias(self) -> np.ndarray:
        return np.array([-float(joint.gravity(joint.q)) if joint.gravity is not None else 0.0
                         for joint in self.joints])

    def step(self, torque, dt: float) -> None:
        for i, joint in enumerate(self.joints):
            joint.step(float(torque[i]), dt)


def replay_segment(seg: dict, table: dict, plant, feedforward: str = "model", delay_s: float = 0.0,
                   estimator: str = am.ESTIMATOR_TABLE, current_loop_hz=None, friction_ff: bool = False,
                   anti_windup: bool = False, control: str = "pid") -> dict:
    """Play one segment's commands into the plant (the module docstring). Returns per tick, at the START of the
    tick: q, v (the plant's), torque (the drives' last torque, from the loops of the tick before) and torque_ff (the
    feedforward in force FROM this tick on) — [ticks, joints] — and delay_s. friction_ff: "model" also feeds the table's
    friction forward on the commanded speed, as the robot does when that switch is on. anti_windup: the drives hold the
    speed loop's integral at the current limit (parameter 105; firmware 112 and later, off in the recordings before).
    control: the module docstring."""
    if control not in ("pid", "pd"):
        raise ValueError(f"replay: control {control!r} is not 'pid' or 'pd'")
    if feedforward not in ("model", "recorded"):
        raise ValueError(f"replay: feedforward {feedforward!r} is not 'model' or 'recorded'")
    if estimator == am.ESTIMATOR_NONE:
        raise ValueError("replay: the drives estimate their own speed here (ESTIMATOR_TABLE, ESTIMATOR_DIRECT or "
                         "ESTIMATOR_PLAIN)")
    if delay_s < 0.0:
        raise ValueError("replay: delay_s cannot be below zero")
    ticks, n = seg["j_pc"].shape
    dt_loop = 1.0 / float(table["loop_hz"])
    per_tick = int(round(seg["dt"] / dt_loop))
    if per_tick < 1 or abs(per_tick * dt_loop - seg["dt"]) > 1e-9:
        raise ValueError(f"replay: a tick of {seg['dt'] * 1e3:.3f} ms is not a whole number of drive loops")
    t = np.arange(ticks) * seg["dt"]

    def late(x):
        return x if delay_s == 0.0 else np.column_stack([np.interp(t - delay_s, t, x[:, j]) for j in range(n)])

    q_c, v_c, tq_c, inertia_ff = late(seg["j_pc"]), late(seg["j_sc"]), late(seg["j_tc"]), late(seg["j_t_inertia"])
    loops = am.DriveLoops(table, estimator=estimator, current_loop_hz=current_loop_hz)
    loops.anti_windup[:] = anti_windup
    joints = table["joints"]
    turning = np.tanh(v_c / V_SMOOTH)                        # utility/friction_model.py's friction, as a torque
    viscous = v_c * np.asarray(joints["friction_viscous_nm_s"])
    plant.set_state(seg["j_p"][0], seg["j_s"][0])
    loops.reset(seg["j_p"][0], seg["j_s"][0])
    out: dict = {key: np.zeros((ticks, n)) for key in ("q", "v", "torque", "torque_ff")}
    out["delay_s"] = delay_s
    torque = np.array(plant.bias(), dtype=np.float64)        # before the first loop: what holds it
    for k in range(ticks):
        # this tick's feedforward, worked out ONCE at the tick's start and held for its loops — as the robot does
        ff = plant.bias() + inertia_ff[k] if feedforward == "model" else tq_c[k]
        if friction_ff and feedforward == "model":
            ff = ff + turning[k] * am.friction_budget(table, plant.bias()) + viscous[k]
        out["q"][k], out["v"][k], out["torque"][k], out["torque_ff"][k] = plant.position(), plant.speed(), torque, ff
        for loop in range(per_tick):
            now, since = plant.position(), loop * dt_loop
            torque = (loops.pd(q_c[k], now, dt_loop, speed_target=v_c[k], torque_ff=ff, since_command=since) if control == "pd"
                      else loops.position(q_c[k], now, dt_loop, speed_ff=v_c[k], torque_ff=ff, since_command=since)).copy()
            plant.step(torque, dt_loop)
    return out


def phases(speed_c, accel_c, dt: float) -> dict:
    """The commanded motion of ONE joint split into PHASES: boolean masks per tick (every tick is in exactly one)."""
    speed, accel = np.abs(np.asarray(speed_c, dtype=np.float64)), np.abs(np.asarray(accel_c, dtype=np.float64))
    n = speed.size
    masks = {name: np.zeros(n, dtype=bool) for name in PHASES}
    top = float(speed.max()) if n else 0.0
    if top < 1e-6:
        masks["still"][:] = True
        return masks
    moving = speed > MOVING_SHARE * top
    slow = moving & (speed < SLOW_SHARE * top)
    top_a = float(accel.max())
    accelerating = moving & ~slow & (accel > ACCEL_SHARE * top_a) if top_a > 0.0 else np.zeros(n, dtype=bool)
    since = np.full(n, math.inf)                              # seconds since the last moving tick
    last = -math.inf
    for k in range(n):
        if moving[k]:
            last = k
        since[k] = (k - last) * dt
    after = ~moving & (since <= AFTER_STOP_S)
    masks["slow"], masks["accelerating"] = slow, accelerating
    masks["cruising"] = moving & ~slow & ~accelerating
    masks["after_stop"], masks["still"] = after, ~moving & ~after
    return masks


def best_shift(sim, measured, t, mask) -> float:
    """The shift D (s, -SHIFT_MAX_S..SHIFT_MAX_S) for which sim(t - D) is closest to measured(t) over `mask`."""
    best_e, best_d = math.inf, 0.0
    tm, mm = t[mask], measured[mask]
    if tm.size == 0:
        return 0.0
    steps = int(round(SHIFT_MAX_S / SHIFT_STEP_S))
    for i in sorted(range(-steps, steps + 1), key=abs):       # from no shift outwards: a tie keeps the smaller shift
        d = i * SHIFT_STEP_S                                  # i = 0 is exactly 0.0
        e = float(np.mean((np.interp(tm - d, t, sim) - mm) ** 2))
        if e < best_e:
            best_e, best_d = e, d
    return best_d


def _rms(x) -> float:
    return float(np.sqrt(np.mean(np.square(x)))) if np.size(x) else float("nan")


def compare_segment(seg: dict, sim: dict, joints: Sequence[int]) -> list:
    """Simulated against measured for the given joints (0-based) of one segment: one row per joint with shift_ms and,
    under 'all' and each phase, n (ticks) and the METRICS of the module docstring. Lost ticks are left out."""
    t = np.arange(seg["tick"].size) * seg["dt"]
    tick, sent = seg["dt"], sim.get("delay_s", 0.0)
    valid = np.asarray(seg["recorded"], dtype=bool)
    rows = []
    for j in joints:
        d = best_shift(sim["q"][:, j], seg["j_p"][:, j], t, valid)
        q_sim = np.interp(t - d, t, sim["q"][:, j])
        values = {
            "gap_deg": np.degrees(q_sim - seg["j_p"][:, j]),
            "raw_gap_deg": np.degrees(sim["q"][:, j] - seg["j_p"][:, j]),
            "real_err_deg": np.degrees(seg["j_pc"][:, j] - seg["j_p"][:, j]),
            "sim_err_deg": np.degrees(seg["j_pc"][:, j] - q_sim),
            # each torque against the feedforward in force when it was read (the module docstring)
            "real_added_nm": seg["j_t"][:, j] - np.interp(t - d - tick - sent, t, seg["j_tc"][:, j]),
        }
        values["torque_gap_nm"] = np.interp(t - d, t, sim["torque"][:, j]) \
            - np.interp(t - d - tick, t, sim["torque_ff"][:, j]) - values["real_added_nm"]
        row: dict = {"joint": j + 1, "shift_ms": d * 1e3}
        masks = dict(phases(seg["j_sc"][:, j], seg["j_ac"][:, j], seg["dt"]), all=np.ones(t.size, dtype=bool))
        for name, mask in masks.items():
            m = mask & valid
            row[name] = dict({key: _rms(values[key][m]) for key in METRICS}, n=int(np.count_nonzero(m)))
        rows.append(row)
    return rows


def replay_run(run: dict, table: dict, plant, set_name: str | None = None, joint: int | None = None,
               gains: str = "saved", **replay_options) -> list:
    """Replay every move of a run (or those of one set / one 1-based joint) and compare: compare_segment's rows,
    each with its record's 'set' and 'label', the 'gains' and the 'control' it was replayed with. gains "saved": the
    drive gains the set ran with, as saved in the run (set_settings(); a warning and the table's where they cannot be told); "table": the
    table's for every move, to compare today's tune."""
    if gains not in ("saved", "table"):
        raise ValueError(f"replay: gains {gains!r} is not 'saved' or 'table'")
    tables: dict = {}
    for record in run["records"]:
        label = record.get("set")
        if label in tables or (set_name is not None and label != set_name):
            continue
        ran = set_settings(run, label)
        key = ran["gains"] if ran is not None and gains == "saved" else None
        if ran is None and run.get("gains"):
            warnings.warn(f"replay: what the set {label!r} ran with cannot be told from the run: the table's own gains, no "
                          "friction feedforward", stacklevel=2)
        if key is None:
            drives = table
        else:
            pd_gains = run.get("pd_gains") or [{}] * len(run["gains"][key])
            drives = with_drive_gains(table, [dict(pid, **pd) for pid, pd in zip(run["gains"][key], pd_gains)])
        tables[label] = (drives, key or "table",
                         {"friction_ff": bool(ran and ran.get("friction")), "control": (ran or {}).get("control", "pid")})
    rows = []
    for record in run["records"]:
        if set_name is not None and record.get("set") != set_name:
            continue
        if joint is not None and record.get("joint") not in (joint, "all"):
            continue
        seg = segment(run, record)
        n = seg["j_pc"].shape[1]
        drives, used, how = tables[record.get("set")]
        options = {**how, **replay_options}
        sim = replay_segment(seg, drives, plant, **options)
        wanted = range(n) if record.get("joint") == "all" else [int(record["joint"]) - 1]
        moved = [j for j in wanted if (joint is None or j == joint - 1) and float(np.ptp(seg["j_pc"][:, j])) > 1e-4]
        for row in compare_segment(seg, sim, moved):
            rows.append(dict(row, set=record.get("set"), label=record.get("label"), gains=used, control=options["control"]))
    return rows


def synthetic_run(table: dict, plant, start, joints: Sequence[int] | None = None, move: float = 0.2,
                  move_s: float = 0.4, settle_s: float = 0.3, dt: float = 0.004, lost_every: int = 0,
                  measured_late_ticks: int = 0, **replay_options) -> dict:
    """A recording MADE with a plant playing the arm, in a saved run's layout — to test the replay with no arm: per
    joint (0-based; all by default) one cosine move of `move` rad from `start` (rad, robot values) with speed
    feedforward and a settle, the other joints holding. 'Measured' = what the plant did, 'commanded torque' = the
    feedforward its drives got, so measured - commanded is the torque its loops added.
    lost_every: drop every such tick (as lost telemetry packets); measured_late_ticks: stamp the MEASURED values that
    many ticks late (as old measurements are); the commanded torque keeps its own tick, as in the robot's packet.
    replay_options: how its drives ran (replay_segment: control, friction_ff ...)."""
    n = int(table["joint_count"])
    start = np.asarray(start, dtype=np.float64)
    n_move, n_all = int(round(move_s / dt)), int(round((move_s + settle_s) / dt))
    s = np.minimum(np.arange(n_all) / n_move, 1.0)
    arrays: dict = {key: [] for key in ("tick",) + SERIES + OPTIONAL}
    records: list = []
    tick0 = 1000
    for j in (range(n) if joints is None else joints):
        seg: dict = {"dt": dt, "tick": np.arange(tick0, tick0 + n_all), "recorded": np.ones(n_all, dtype=bool)}
        for key in SERIES + OPTIONAL:
            seg[key] = np.zeros((n_all, n))
        seg["j_pc"][:] = start
        seg["j_pc"][:, j] += move * 0.5 * (1.0 - np.cos(math.pi * s))
        seg["j_sc"][:, j] = np.where(s < 1.0, move * 0.5 * math.pi / move_s * np.sin(math.pi * s), 0.0)
        seg["j_ac"][:, j] = np.where(s < 1.0, move * 0.5 * (math.pi / move_s) ** 2 * np.cos(math.pi * s), 0.0)
        seg["j_p"][0] = start
        did = replay_segment(seg, table, plant, feedforward="model", **replay_options)
        late = np.maximum(np.arange(n_all) - int(measured_late_ticks), 0)
        seg["j_p"], seg["j_s"], seg["j_t"], seg["j_tc"] = did["q"][late], did["v"][late], did["torque"][late], \
            did["torque_ff"]
        keep = np.ones(n_all, dtype=bool)
        if lost_every > 1:
            keep[lost_every - 1:-1:lost_every] = False              # never the first or the last tick of a move
        for key in SERIES + OPTIONAL:
            arrays[key].append(seg[key][keep])
        arrays["tick"].append(seg["tick"][keep])
        records.append({"set": "synthetic", "label": f"J{j + 1} +", "joint": j + 1, "speed": 0.0, "t0": tick0,
                        "t1": tick0 + n_all - 1, "start": np.degrees(start).tolist(),
                        "target": np.degrees(seg["j_pc"][-1]).tolist()})
        tick0 += n_all + 50
    return {"set_names": ["synthetic"], "records": records, "gains": {}, "delta_t": dt,
            "arrays": {key: np.concatenate(parts) for key, parts in arrays.items()}}


def summarise(rows: list) -> dict:
    """Rows -> {joint: {'moves', 'shift_ms' (mean), phase or 'all': {metric: RMS over the moves, weighted by ticks,
    'n'}}}."""
    out: dict = {}
    for joint in sorted({row["joint"] for row in rows}):
        mine = [row for row in rows if row["joint"] == joint]
        entry: dict = {"moves": len(mine), "shift_ms": float(np.mean([row["shift_ms"] for row in mine]))}
        for name in ("all",) + PHASES:
            n = sum(row[name]["n"] for row in mine)
            entry[name] = {"n": n}
            for key in METRICS:
                parts = [(row[name]["n"], row[name][key]) for row in mine if row[name]["n"] > 0]
                entry[name][key] = math.sqrt(sum(c * v * v for c, v in parts) / n) if n > 0 else float("nan")
        out[joint] = entry
    return out


def format_report(summary: dict) -> str:
    """The summary as text: per joint one line per phase."""
    lines = ["joint  phase          ticks   gap deg  unshifted  real err  sim err   torque gap Nm  real added Nm"]
    for joint, entry in summary.items():
        lines.append(f"J{joint}: {entry['moves']} move(s), simulated - measured best lined up at "
                     f"{entry['shift_ms']:+.1f} ms")
        for name in ("all",) + PHASES:
            p = entry[name]
            if p["n"] == 0:
                continue
            lines.append(f"       {name:13s} {p['n']:6d}  {p['gap_deg']:8.4f}   {p['raw_gap_deg']:8.4f}  {p['real_err_deg']:8.4f} "
                         f"{p['sim_err_deg']:8.4f}   {p['torque_gap_nm']:13.4f}  {p['real_added_nm']:13.4f}")
    return "\n".join(lines)
