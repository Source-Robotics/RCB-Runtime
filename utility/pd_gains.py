"""A joint's PD gains in the joint's own units (2026-12-16; from gui_pd_tab.py, for set_joint_stiffness too).

In PD the drive computes current = KP x (target - position) + KD x (target speed - speed): the joint is a spring (the
stiffness, Nm/rad) with a damper (Nm s/rad). The robot XML and the drives hold KP and KD in the motor's units. The damping
follows the stiffness with its square root, so the joint swings the same, and never goes above what the drive's speed loop
was tuned for (KPV): more makes a joint buzz. How the robot XML's values were chosen: docs/pd_gains.md.

A current becomes a torque through the motor's torque constant, and each motor has its own: its drive measures it when the
motor is calibrated, and RTI converts every torque with that value (utility/kt_init.py, shared memory's motor_Kt). So the
same KP is another stiffness on each arm; facts() takes the constants RTI uses, and a stiffness is then that arm's.
"""
from __future__ import annotations

import math

import numpy as np

from robotics.dynamics import build_torque_to_ma_factor

K_RANGE = (0.1, 2.0)            # a joint's stiffness, times the robot XML's value (2 x felt on the arm 2026-12-16)
D_LOW = 0.3                     # an own damping goes down to this share of the one that follows


def facts(cfg: dict, joint_num: int, motor_kt=None) -> dict:
    """Per joint: "unit" (Nm/rad per mA/tick, and Nm s/rad per mA/(tick/s): the same number), the default stiffness "k"
    and damping "d", "d_max" (the damping at KD = KPV), "friction" and "full" (the drive's whole torque), both Nm. The
    gains, the gear and the encoder are the robot XML's (cfg).

    motor_kt: the torque constants RTI converts with, one per joint (shared memory's motor["motor_Kt"]). A joint that has
    none there (0, below 0, not a number: RTI has not started) takes the robot XML's <kt>, and so does every joint with
    motor_kt None (no arm: a dry run). Until 2026-12-27 always the XML's: on an arm whose J5 drive measured 0.213 where the
    XML says 0.183, a program that asked for 5 Nm/rad got 5.8 and was told 5.

    ValueError when a joint has no KP, KD or KPV above 0."""
    n = int(joint_num)

    def column(key):
        return np.array([math.nan if v is None else float(v) for v in list(cfg.get(key) if cfg.get(key) is not None
                                                                          else [])[:n]], dtype=float)

    kp, kd, kpv = column("motor_KP"), column("motor_KD"), column("motor_KPV")
    for name, v in (("KP", kp), ("KD", kd), ("KPV", kpv)):
        bad = [f"J{j + 1}" for j in range(n) if j >= len(v) or not v[j] > 0]
        if bad:
            raise ValueError(f"The robot XML gives {', '.join(bad)} no <{name}> above 0: no PD gains to start from.")
    gear, kt = column("gear_ratio"), column("motor_kt")
    if motor_kt is not None:
        own = np.array([float(v) for v in list(motor_kt)[:n]], dtype=float)
        in_use = np.isfinite(own) & (own > 0.0)
        kt[:own.size][in_use] = own[in_use]
    ma_per_nm = np.abs(build_torque_to_ma_factor(gear, column("gear_efficiency"), kt, np.ones(n)))
    unit = 2.0 ** column("motor_encoder") * gear / (2.0 * math.pi) / ma_per_nm
    d_max = kpv * unit
    return {"unit": unit, "k": kp * unit, "d": np.minimum(kd * unit, d_max), "d_max": d_max,
            "friction": np.nan_to_num(column("friction_coulomb_nm")) if cfg.get("friction_coulomb_nm") is not None
            else np.zeros(n), "full": column("motor_Ilim") / ma_per_nm}


def following_damping(f: dict, i: int, k: float) -> float:
    """The damping (Nm s/rad) that goes with a stiffness: the default's, times the square root of how much stiffer."""
    return float(min(f["d"][i] * math.sqrt(k / f["k"][i]), f["d_max"][i]))


def drive_gains(f: dict, i: int, k: float, d: float) -> tuple[float, float]:
    """(KP, KD) of joint i (from 0) as the drive takes them, for a stiffness and a damping."""
    return round(float(k / f["unit"][i]), 5), round(float(d / f["unit"][i]), 6)


def checked(f: dict, i: int, k: float, d: float | None = None) -> tuple[float, float]:
    """The stiffness and damping joint i (from 0) may have: (k, d), `d` following when None. Outside the range a
    ValueError that says what was expected."""
    lo, hi = K_RANGE[0] * f["k"][i], K_RANGE[1] * f["k"][i]
    if not lo * (1 - 1e-6) <= k <= hi * (1 + 1e-6):                            # (NaN: refused)
        raise ValueError(f"a stiffness from {lo:.3g} to {hi:.3g} Nm/rad for J{i + 1} ({K_RANGE[0]:g} to {K_RANGE[1]:g} "
                         f"times its default, {f['k'][i]:.3g})")
    follow = following_damping(f, i, k)
    if d is None:
        return k, follow
    if not D_LOW * follow * (1 - 1e-6) <= d <= f["d_max"][i] * (1 + 1e-6):
        raise ValueError(f"a damping from {D_LOW * follow:.3g} to {f['d_max'][i]:.3g} Nm s/rad for J{i + 1} at "
                         f"{k:g} Nm/rad ({follow:.3g} when none is given)")
    return k, d
