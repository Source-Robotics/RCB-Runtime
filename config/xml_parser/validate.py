"""validate_robot_config(): checks the dict load_full_robot_config() returns, one validator per rule.

Split out of the single-file config/xml_parser.py on 2026-10-03 (refactor Phase 4); definitions moved verbatim.
"""

from __future__ import annotations

import logging

import numpy as np


_val_logger = logging.getLogger("config")  # docs/logging.md "Logger names"


# Required per-joint XML tags — must exist and be a finite positive number
_REQUIRED_JOINT_TAGS = ["kt", "Ilim", "gear_ratio", "encoder",
                        "joint_limit_negative", "joint_limit_positive"]


# Valid encoder resolutions in bits
_VALID_ENCODER_BITS = set(range(8, 21))   # 8 – 20 bit


def _cfg_array(cfg: dict, name: str) -> np.ndarray | None:
    """A config field as a float array, or None when the field is absent."""
    a = cfg.get(name)
    return np.asarray(a, dtype=float) if a is not None else None


def _check_joint_count(cfg: dict, issues: list[str]) -> int | None:
    """joint_num must be a positive integer — nothing per joint can be checked without it. Returns it, or None."""
    jn = cfg.get("joint_num", 0)
    if not isinstance(jn, int) or jn <= 0:
        issues.append(f"[ERROR] joint_num is {jn!r} — must be a positive integer")
        # Can't continue checking per-joint arrays without a valid count
        return None
    return jn


def _check_required_arrays(cfg: dict, jn: int, issues: list[str]) -> None:
    """Every per-joint required field is present, joint_num long and free of NaN."""
    array_map = {
        "kt":                   cfg.get("motor_kt"),
        "Ilim":                 cfg.get("motor_Ilim"),
        "gear_ratio":           cfg.get("gear_ratio"),
        "encoder":              cfg.get("motor_encoder"),
        "joint_limit_negative": cfg.get("joint_limit_negative"),
        "joint_limit_positive": cfg.get("joint_limit_positive"),
    }
    for tag, arr in array_map.items():
        if arr is None:
            issues.append(f"[ERROR] '{tag}' array is missing from config")
            continue
        arr = np.asarray(arr, dtype=float)
        if len(arr) != jn:
            issues.append(
                f"[ERROR] '{tag}' has {len(arr)} entries but joint_num={jn}"
            )
        if np.any(np.isnan(arr)):
            bad = np.where(np.isnan(arr))[0].tolist()
            issues.append(f"[ERROR] '{tag}' missing on joint(s) {bad}")


# (config field, name in the message, message suffix) — range checks only run when the array is present and full.
_POSITIVE_FIELDS = (
    ("motor_kt",   "kt",         " (must be positive)"),
    ("motor_Ilim", "Ilim",       " (must be positive mA)"),
    ("gear_ratio", "gear_ratio", ""),
)


def _check_positive(cfg: dict, issues: list[str]) -> None:
    """kt, Ilim and gear_ratio must be > 0 on every joint."""
    for name, label, suffix in _POSITIVE_FIELDS:
        arr = _cfg_array(cfg, name)
        if arr is not None and not np.any(np.isnan(arr)):
            bad = np.where(arr <= 0)[0].tolist()
            if bad:
                issues.append(f"[ERROR] {label} <= 0 on joint(s) {bad}{suffix}")


# Review K6 (2026-11-20): the motion limits every consumer clamps with — each must be a finite number above 0. A robot
# XML without <joint_velocity_limit> kept a NaN ceiling (only the acceleration / jerk / torque-rate defaults are
# derived), and every clamp against NaN passes: the arm would run unlimited. Zero / negative were never checked either.
_MOTION_LIMIT_FIELDS = ("joint_velocity_limit", "joint_acceleration_limit", "joint_jerk_limit", "torque_rate_limit",
                        "exec_velocity_limit", "exec_acceleration_limit", "exec_jerk_limit",
                        "exec_stop_acceleration_limit",
                        "stop_smooth_acceleration_limit", "stop_smooth_jerk_limit",
                        "stop_quick_acceleration_limit", "stop_quick_jerk_limit",
                        "rti_velocity_limit", "rti_acceleration_limit", "rti_jerk_limit", "rti_torque_rate_limit",
                        "motor_velocity_limit")


def _check_motion_limits(cfg: dict, issues: list[str]) -> None:
    """Every motion limit finite and > 0 on every joint (a field the config lacks is not judged here)."""
    for name in _MOTION_LIMIT_FIELDS:
        arr = _cfg_array(cfg, name)
        if arr is None:
            continue
        bad = np.where(~np.isfinite(arr) | (arr <= 0))[0].tolist() if arr.ndim else ([0] if not (
            np.isfinite(arr) and arr > 0) else [])
        if bad:
            issues.append(f"[ERROR] {name} is missing, not a number or not above 0 on joint(s) {bad} — every clamp "
                          f"against it would pass: give each joint a finite positive limit in the robot XML")


def _check_encoder_bits(cfg: dict, issues: list[str]) -> None:
    """An encoder resolution outside 8-20 bits is unusual (a warning)."""
    enc = _cfg_array(cfg, "motor_encoder")
    if enc is not None and not np.any(np.isnan(enc)):
        for i, e in enumerate(enc):
            if int(e) not in _VALID_ENCODER_BITS:
                issues.append(
                    f"[WARNING] encoder={int(e)} on joint {i} is unusual "
                    f"(expected {min(_VALID_ENCODER_BITS)}–{max(_VALID_ENCODER_BITS)} bits)"
                )


DRIVE_CAP_TOLERANCE = 0.02     # a drive cap this far below the joint limit or less is not reported (PAR6's J3-J6: 0.2-1 %)


def _check_drive_speed_cap(cfg: dict, issues: list[str]) -> None:
    """A drive told to cap the motor below the joint's speed limit (a warning; 2026-11-19, review K3).

    The drive's <Velocity_limit> (motor ticks/s) at the joint = ticks/s x 2 pi / 2^encoder / gear ratio. Below
    <joint_velocity_limit> (the ceiling of EXEC, RTI and jog), a move near the limit asks for more than the drive gives:
    the joint falls behind its command. PAR6's J2 was 1.23 rad/s against 1.5 until 2026-11-19.
    """
    vel = _cfg_array(cfg, "motor_velocity_limit")
    enc = _cfg_array(cfg, "motor_encoder")
    gear = _cfg_array(cfg, "gear_ratio")
    lim = _cfg_array(cfg, "joint_velocity_limit")
    if vel is None or enc is None or gear is None or lim is None:
        return
    for i in range(min(len(vel), len(enc), len(gear), len(lim))):
        if not all(np.isfinite(x) and x > 0 for x in (vel[i], enc[i], gear[i], lim[i])):
            continue
        cap = vel[i] * 2.0 * np.pi / 2.0 ** enc[i] / gear[i]
        if cap < lim[i] * (1.0 - DRIVE_CAP_TOLERANCE):
            need = int(np.ceil(lim[i] * gear[i] * 2.0 ** enc[i] / (2.0 * np.pi) / 1000.0) * 1000)
            issues.append(
                f"[WARNING] J{i + 1} (joint id {i}): its drive's Velocity_limit {vel[i]:.0f} ticks/s caps the joint at "
                f"{cap:.2f} rad/s, below its joint_velocity_limit {lim[i]:g} rad/s — a move above "
                f"{100.0 * cap / lim[i]:.0f} % of it falls behind; raise Velocity_limit to {need} or lower the limit"
            )


def _check_hard_limits(cfg: dict, jn: int, issues: list[str]) -> tuple[np.ndarray | None, np.ndarray | None]:
    """The hard (endstop) joint limits, in either sign convention. Returns the two arrays for the soft check."""
    lim_neg = _cfg_array(cfg, "joint_limit_negative")
    lim_pos = _cfg_array(cfg, "joint_limit_positive")
    if lim_neg is not None and lim_pos is not None:
        if len(lim_neg) == jn and len(lim_pos) == jn:
            for i, (ln, lp) in enumerate(zip(lim_neg, lim_pos)):
                if np.isnan(ln) or np.isnan(lp):
                    continue
                # Convention A: both positive magnitudes (neg limit applied in code as -ln)
                # Convention B: ln is already negative, lp is positive
                if ln >= 0 and lp >= 0:
                    # magnitude convention — just check they are non-zero
                    if ln == 0 and lp == 0:
                        issues.append(f"[WARNING] joint {i}: both joint limits are 0")
                else:
                    # signed convention — neg must be strictly less than pos
                    if ln >= lp:
                        issues.append(
                            f"[ERROR] joint {i}: joint_limit_negative ({ln}) >= "
                            f"joint_limit_positive ({lp})"
                        )
    return lim_neg, lim_pos


def _check_soft_limits(cfg: dict, jn: int, lim_neg: np.ndarray | None, lim_pos: np.ndarray | None,
                       issues: list[str]) -> None:
    """Software (soft) joint limits — what RTI and JOG hold every joint to; the hard limits are the endstops."""
    # A soft limit outside its hard limit makes both meaningless (PAR6 J6 shipped that way until
    # 2026-09-30), so it is an ERROR. Values are compared SIGNED — the only convention any
    # consumer uses (PAR6 J3's limits are both positive). A robot XML without soft limits still
    # loads, but RTI and JOG then do not limit that joint at all, so say so.
    soft_neg = _cfg_array(cfg, "software_joint_limit_negative")
    soft_pos = _cfg_array(cfg, "software_joint_limit_positive")
    if soft_neg is not None and soft_pos is not None and len(soft_neg) == jn and len(soft_pos) == jn:
        missing = [i for i in range(jn) if np.isnan(soft_neg[i]) or np.isnan(soft_pos[i])]
        if missing:
            issues.append(
                f"[WARNING] no software joint limits on joint(s) {missing} — RTI and JOG "
                f"will not limit them"
            )
        for i in range(jn):
            sn, sp = soft_neg[i], soft_pos[i]
            if np.isnan(sn) or np.isnan(sp):
                continue
            if sn >= sp:
                issues.append(
                    f"[ERROR] joint {i} (J{i + 1}): software_joint_limit_negative ({sn}) >= "
                    f"software_joint_limit_positive ({sp})"
                )
                continue
            if lim_neg is None or lim_pos is None or len(lim_neg) != jn or len(lim_pos) != jn:
                continue
            hn, hp = lim_neg[i], lim_pos[i]
            if np.isnan(hn) or np.isnan(hp):
                continue
            if sn < hn or sp > hp:
                issues.append(
                    f"[ERROR] joint {i} (J{i + 1}): software limits [{sn}, {sp}] are not inside "
                    f"the hard limits [{hn}, {hp}]"
                )


def _check_named_poses(cfg: dict, jn: int, issues: list[str]) -> None:
    """Every named pose (robotics/named_poses.py: <poses>, <park_pose>, the calibration screws) inside the soft limits
    (2026-11-30): a move to a pose outside them is refused (JOINT_LIMIT), so move_to_named_pose could never reach it."""
    from robotics.named_poses import named_poses_rad
    soft_neg = _cfg_array(cfg, "software_joint_limit_negative")
    soft_pos = _cfg_array(cfg, "software_joint_limit_positive")
    if soft_neg is None or soft_pos is None or len(soft_neg) != jn or len(soft_pos) != jn:
        return
    try:
        poses = named_poses_rad(cfg)
    except (KeyError, TypeError, ValueError):
        return
    for name, q in poses.items():
        if len(q) != jn:
            continue
        # a joint whose soft limits are themselves broken (missing, or negative >= positive) is skipped: its ERROR /
        # WARNING above already says so, and every pose would read "outside" it
        out = [i + 1 for i in range(jn) if not np.isnan(soft_neg[i]) and not np.isnan(soft_pos[i])
               and soft_neg[i] < soft_pos[i] and not (soft_neg[i] <= q[i] <= soft_pos[i])]
        if out:
            issues.append(
                f"[WARNING] named pose {name!r}: joint(s) {out} outside the software limits — a move to it is refused"
            )


def _check_loop_timing(cfg: dict, issues: list[str]) -> None:
    """RTI_loop_time must exist and look like a loop period."""
    dt = cfg.get("delta_t")
    if dt is None:
        issues.append("[ERROR] RTI_loop_time missing from XML")
    elif not (1e-5 <= float(dt) <= 0.5):
        issues.append(
            f"[WARNING] delta_t={dt} s looks unusual (expected 10 µs – 500 ms)"
        )


def _check_gripper(cfg: dict, issues: list[str]) -> None:
    """A gripper with a drive on the CAN bus must have brought its kt and Gear_r along. A tool without one (the
    Flange, a vacuum or pneumatic gripper: <CAN_gripper> not 1) has neither, and a missing gripper file stops the start
    since 2026-11-19 (load_gripper_element) — until then this warned for every tool without a drive."""
    gripper_name = cfg.get("gripper_name", "")
    missing = list(cfg.get("gripper_not_measured") or [])
    if missing:          # review K4 (2026-11-19): a variant file whose values are placeholders
        issues.append(f"[WARNING] gripper '{gripper_name}': not measured on this gripper: {', '.join(missing)} — "
                      f"placeholder values (its file's <not_measured>); measure them before relying on its forces, "
                      f"jaw positions or the arm's gravity model")
    try:
        on_can = int(float(cfg.get("gripper_CAN_gripper", 0))) == 1
    except (TypeError, ValueError):
        on_can = False
    if on_can and gripper_name and gripper_name.lower() not in ("none", "unknown", ""):
        gripper_kt = cfg.get("gripper_kt")
        if gripper_kt is None or (isinstance(gripper_kt, float) and np.isnan(gripper_kt)):
            issues.append(
                f"[WARNING] gripper '{gripper_name}' kt not found — "
                f"gripper XML may be missing or mis-named"
            )
        gripper_gear_r = cfg.get("gripper_gear_r")
        if gripper_gear_r is None or (isinstance(gripper_gear_r, float) and np.isnan(gripper_gear_r)):
            issues.append(
                f"[WARNING] gripper '{gripper_name}' Gear_r not found — "
                f"gripper XML may be missing or mis-named"
            )


def _log_issues(issues: list[str]) -> bool:
    """Every issue to the log at its level, the OK line when there is none at all. Returns ok (no ERROR)."""
    ok = not any(i.startswith("[ERROR]") for i in issues)
    for msg in issues:
        if msg.startswith("[ERROR]"):
            _val_logger.error(f"XML validation: {msg.removeprefix('[ERROR] ')}")
        else:
            _val_logger.warning(f"XML validation: {msg.removeprefix('[WARNING] ')}")
    if ok and not issues:
        _val_logger.info("XML validation: OK — all checks passed")
    return ok


def validate_robot_config(cfg: dict) -> tuple[bool, list[str]]:
    """
    Validate the dict returned by load_full_robot_config().

    One validator per rule (Phase 5, 2026-10-03); this is the order they run in.

    Returns
    -------
    ok      : True if no ERROR-level issue was found (WARNINGs are non-fatal)
    issues  : list of human-readable strings, prefixed with [ERROR] or [WARNING]
    """
    issues: list[str] = []

    jn = _check_joint_count(cfg, issues)
    if jn is None:
        return False, issues
    _check_required_arrays(cfg, jn, issues)
    _check_positive(cfg, issues)
    _check_motion_limits(cfg, issues)
    _check_encoder_bits(cfg, issues)
    _check_drive_speed_cap(cfg, issues)
    lim_neg, lim_pos = _check_hard_limits(cfg, jn, issues)
    _check_soft_limits(cfg, jn, lim_neg, lim_pos, issues)
    _check_named_poses(cfg, jn, issues)
    _check_loop_timing(cfg, issues)
    _check_gripper(cfg, issues)
    return _log_issues(issues), issues
