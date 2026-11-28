"""Mastering: each joint's home offset measured on THIS arm against its calibration screw (2026-11-28,
TODO/mastering_plan.md).

Homing sets a joint's angle at its endstop (or J6's Hall magnet) to the robot XML's <home_offset> — one value for every
arm. The arms differ by up to ~1.6 deg (api_tests/65_calibration_screws.py, 2026-10-09 / 11-20), so each arm keeps its
own. Every PAR6 joint has a calibration screw that pins it at a known angle (<calibration_screw_rad>): a homed joint
pinned there should read exactly that angle; what it reads instead is its home offset's error on this arm.

The user's decisions (2026-11-20): its own dashboard tab (Mastering); on an arm that is already homed; each joint dragged
by hand in gravity compensation onto its screw; saved PER ARM and applied after every homing of that arm. Which joints
depend on the tool: J1-J4 the arm's own; J5 per tool (it homes against the tool; its screw fits with a gripper on); J6
per tool (the Hall MAGNET sits in the tool; its screw fits only with the bare Flange) — a joint whose home offset the
gripper XML sets, or that homes to a Hall sensor, is stored per (arm, tool), like the arm table's latches.

A reading: the joint's position averaged over 1 s (it must be still), minus its screw angle = the error; the home
offset that would make it read the screw angle = the offset this homing used - the error (a joint reads offset +- (motor
- master) x k, so its reading moves 1:1 with the offset in both motor directions — SourceRoboticsToolbox.Joint +
robotics/homing/reference.py). Readings from several homings agree within the homing scatter; a Save stores the MEAN
of a joint's readings since its last save, as an ABSOLUTE home offset (the XML value may change later; an arm's own
value does not) — refused more than MAX_CORRECTION_DEG from the file's value (a skipped belt tooth, a slipped coupling,
the wrong screw hole: J3 has a second hole ~12 deg away).

The store (temp_data/mastering.json, machine-specific, its own file: the dashboard writes it, RTI only reads it):
    {"version": 1, "arms": {"PAR6-C28A10": {"name": "Grey Carbon Arm",
        "joints":   {"J1": {"home_offset": rad, "file_offset": rad, "utc", "readings": n, "homings": k,
                            "spread_deg": s}, "J5@MSG_small_motor_150mm_rail": {...}, ...},
        "readings": [{"seq", "key", "utc", "homed_at", "reading_deg", "screw_deg", "error_deg", "offset_used",
                      "corrected_offset", "mode", "gravity_comp", "state": "pending" | "saved" | "discarded"}, ...],
        "history":  [{"utc", "key", "home_offset" | None (back to the file), "previous", ...}, ...],
        "next_seq": int}}}
Arms are keyed by their ID from the arm table (robotics/homing_arms.py `uid`, never changed once made).

No NiceGUI and no shared memory here: the dashboard's tab (gui_mastering_tab.py) and the nets use these functions.
"""
from __future__ import annotations

import copy
import json
import logging
import math
import time

import robotics.homing_arms as ha

logger = logging.getLogger("rti.homing")  # docs/logging.md "Logger names" (as robotics/homing_arms.py)

VERSION = 1
MAX_CORRECTION_DEG = 3.0   # a saved offset further than this from the file's value is refused (TODO/mastering_plan.md)
STILL_DEG = 0.02           # a joint read may move at most this much (peak to peak) over its 1 s average (api_tests/65)
SAMPLES = 20               # ... averaged over SAMPLES readings SAMPLE_S apart (1 s)
SAMPLE_S = 0.05
READINGS_KEPT = 1000       # per arm, the newest (a session is tens of readings)
HISTORY = 200              # saves / resets kept per arm


# ---- the joints ------------------------------------------------------------------------------------------------------
def per_tool_joints(cfg: dict, joint_num: int) -> list[bool]:
    """True for a joint whose home offset depends on the tool: the active gripper XML sets it
    (cfg['gripper_home_offset_joints'], PAR6 J5) or it homes to a Hall sensor whose magnet sits in the tool (PAR6 J6).
    PAR6 J4 is flagged home_offset_gripper_dependent but no tool sets it: the robot XML's value, the arm's own."""
    from_tool = {int(j) for j in (cfg.get("gripper_home_offset_joints") or [])}
    hall = cfg.get("has_hall_sensor")
    out = []
    for j in range(joint_num):
        h = float(hall[j]) if hall is not None and j < len(hall) else 0.0
        out.append(j in from_tool or (h == h and int(h) != 0))       # NaN (missing) = no Hall sensor
    return out


def joint_key(j: int, per_tool, gripper: str) -> str:
    """'J1', or 'J5@MSG_small_motor_150mm_rail' for a joint stored per tool (the arm table's spelling)."""
    return ha.joint_key(j, per_tool, gripper)


def screw_angles_rad(cfg: dict, joint_num: int) -> list:
    """Each joint's calibration screw angle (rad), None where it has none (NaN / missing)."""
    raw = cfg.get("calibration_screw_rad")
    out = []
    for j in range(joint_num):
        v = float(raw[j]) if raw is not None and j < len(raw) else float("nan")
        out.append(None if v != v else v)
    return out


def wrap_deg(x: float) -> float:
    """An angle difference brought into [-180, 180)."""
    return (float(x) + 180.0) % 360.0 - 180.0


# ---- a reading ---------------------------------------------------------------------------------------------------------
def average(samples, joints) -> tuple[list, dict]:
    """`samples` = SAMPLES rows of every joint's position (rad). -> (each joint's mean (rad), {joint: peak-to-peak deg}
    for the `joints` asked)."""
    n = len(samples[0])
    mean = [sum(row[j] for row in samples) / len(samples) for j in range(n)]
    p2p = {j: math.degrees(max(row[j] for row in samples) - min(row[j] for row in samples)) for j in joints}
    return mean, p2p


def make_reading(key: str, q_rad: float, screw_rad: float, offset_used: float, mode: str, gravity_comp: bool,
                 utc: str, homed_at) -> dict:
    """One joint's reading at its screw: its error and the home offset that would have made it read the screw angle."""
    err = wrap_deg(math.degrees(q_rad) - math.degrees(screw_rad))
    return {"key": key, "utc": utc, "homed_at": homed_at, "reading_deg": round(math.degrees(q_rad), 4),
            "screw_deg": round(math.degrees(screw_rad), 4), "error_deg": round(err, 4),
            "offset_used": float(offset_used), "corrected_offset": round(float(offset_used) - math.radians(err), 7),
            "mode": str(mode), "gravity_comp": bool(gravity_comp), "state": "pending"}


def summary(readings) -> dict | None:
    """Readings of one joint -> {"n", "homings", "offset" (the mean corrected offset, rad), "spread_deg" (max - min of
    the corrected offsets), "error_deg" (the mean error, deg)}; None for none."""
    if not readings:
        return None
    v = [r["corrected_offset"] for r in readings]
    return {"n": len(v), "homings": len({r.get("homed_at") for r in readings}), "offset": sum(v) / len(v),
            "spread_deg": math.degrees(max(v) - min(v)),
            "error_deg": sum(r["error_deg"] for r in readings) / len(readings)}


# ---- the store ---------------------------------------------------------------------------------------------------------
def empty_store() -> dict:
    return {"version": VERSION, "arms": {}}


def load_store(path) -> dict:
    """The store in `path`; an empty one when there is no file yet. A file that is not a store is kept as
    <file>.corrupt-<UTC> and an empty store returned (never raises: the tab and RTI's homing go on without it)."""
    try:
        with open(path) as fh:
            s = json.load(fh)
    except FileNotFoundError:
        return empty_store()
    except (OSError, ValueError) as exc:
        _keep_corrupt(path, f"unreadable ({exc})")
        return empty_store()
    if not isinstance(s, dict) or not isinstance(s.get("arms"), dict):
        _keep_corrupt(path, "not a mastering store")
        return empty_store()
    for uid in [u for u, a in s["arms"].items() if not _clean_arm(a)]:
        _keep_corrupt(path, f"arm {uid}'s entry is not usable: dropped")
        del s["arms"][uid]
    return s


def _clean_arm(arm) -> bool:
    """Make an arm entry safe to read (missing parts get their defaults); False when it cannot be used."""
    if not isinstance(arm, dict):
        return False
    for key, default in (("joints", {}), ("readings", []), ("history", []), ("next_seq", 1)):
        if not isinstance(arm.get(key), type(default)):
            arm[key] = copy.deepcopy(default)
    for key, j in list(arm["joints"].items()):
        if not isinstance(j, dict) or not isinstance(j.get("home_offset"), (int, float)) \
                or not math.isfinite(float(j["home_offset"])):
            del arm["joints"][key]
    arm["readings"] = [r for r in arm["readings"] if isinstance(r, dict) and isinstance(r.get("key"), str)
                       and isinstance(r.get("corrected_offset"), (int, float))]
    return True


def _keep_corrupt(path, why: str) -> None:
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    dest = f"{path}.corrupt-{stamp}"
    try:
        import shutil
        shutil.copy2(path, dest)
        logger.warning("mastering store %s: %s — kept as %s", path, why, dest)
    except OSError as exc:
        logger.warning("mastering store %s: %s — and no copy could be kept (%s)", path, why, exc)


def save_store(path, store: dict) -> None:
    """Write the store atomically (a temporary file of this process and thread, then a rename)."""
    ha.save_text(path, json.dumps(store, indent=1))


def arm_entry(store: dict, uid: str, name: str | None = None) -> dict:
    """The arm's entry, made when missing; its name kept current (the arm table's name may change)."""
    arm = store["arms"].setdefault(uid, {"name": name or uid, "joints": {}, "readings": [], "history": [],
                                         "next_seq": 1})
    if name:
        arm["name"] = name
    return arm


# ---- readings, saves ---------------------------------------------------------------------------------------------------
def add_readings(store: dict, uid: str, name: str | None, readings) -> list:
    """Append readings to an arm (each gets its number); the newest READINGS_KEPT are kept. Returns them."""
    arm = arm_entry(store, uid, name)
    for r in readings:
        r["seq"] = arm["next_seq"]
        arm["next_seq"] += 1
        arm["readings"].append(r)
    del arm["readings"][:-READINGS_KEPT]
    return list(readings)


def pending(store: dict, uid: str, key: str) -> list:
    """The joint's readings since its last save (or discard), oldest first."""
    arm = store["arms"].get(uid)
    if arm is None:
        return []
    return [r for r in arm["readings"] if r["key"] == key and r.get("state") == "pending"]


def mastered(store: dict, uid: str, key: str) -> dict | None:
    """The joint's saved value on this arm (its entry), or None."""
    arm = store["arms"].get(uid)
    return None if arm is None else arm["joints"].get(key)


def proposal(store: dict, uid: str, key: str, file_offset: float) -> dict:
    """What a Save would store for the joint: {"ok", "why", "offset", "vs_file_deg", "summary"}. Refused without
    readings, or when the mean is more than MAX_CORRECTION_DEG from the file's value."""
    sm = summary(pending(store, uid, key))
    if sm is None:
        return {"ok": False, "why": "no readings since its last save", "offset": None, "vs_file_deg": None,
                "summary": None}
    vs = wrap_deg(math.degrees(sm["offset"] - float(file_offset)))
    if abs(vs) > MAX_CORRECTION_DEG:
        return {"ok": False, "offset": sm["offset"], "vs_file_deg": vs, "summary": sm,
                "why": f"{vs:+.2f}° from the file's value — more than {MAX_CORRECTION_DEG:g}°: the wrong screw hole, a "
                       f"skipped belt tooth or a slipped coupling? Discard the readings and check the joint"}
    return {"ok": True, "why": "", "offset": sm["offset"], "vs_file_deg": vs, "summary": sm}


def save_joint(store: dict, uid: str, name: str | None, key: str, file_offset: float, utc: str) -> str:
    """Store the joint's proposal as this arm's home offset (its readings marked saved); ValueError when refused.
    Returns the line that says what changed."""
    p = proposal(store, uid, key, file_offset)
    if not p["ok"]:
        raise ValueError(f"{key}: {p['why']}")
    arm = arm_entry(store, uid, name)
    before = arm["joints"].get(key)
    sm = p["summary"]
    arm["joints"][key] = {"home_offset": round(p["offset"], 7), "file_offset": float(file_offset), "utc": utc,
                          "readings": sm["n"], "homings": sm["homings"], "spread_deg": round(sm["spread_deg"], 4)}
    for r in pending(store, uid, key):
        r["state"] = "saved"
    arm["history"].append({"utc": utc, "key": key, "home_offset": round(p["offset"], 7),
                           "previous": None if before is None else before["home_offset"],
                           "file_offset": float(file_offset), "readings": sm["n"], "homings": sm["homings"],
                           "spread_deg": round(sm["spread_deg"], 4)})
    del arm["history"][:-HISTORY]
    was = (f"was {math.degrees(before['home_offset']):.3f}°" if before is not None else "was the file's value")
    return (f"{key}: home offset {math.degrees(p['offset']):.3f}° ({p['vs_file_deg']:+.3f}° from the file's "
            f"{math.degrees(file_offset):.3f}°; {was}) from {sm['n']} reading(s) over {sm['homings']} homing(s), "
            f"spread {sm['spread_deg']:.3f}°")


def discard(store: dict, uid: str, key: str) -> int:
    """Mark the joint's pending readings discarded; returns how many."""
    rs = pending(store, uid, key)
    for r in rs:
        r["state"] = "discarded"
    return len(rs)


def forget(store: dict, uid: str, key: str, utc: str) -> str:
    """The joint goes back to the file's value on this arm (its saved value removed, the history keeps it)."""
    arm = store["arms"].get(uid)
    before = None if arm is None else arm["joints"].pop(key, None)
    if before is None:
        return f"{key}: nothing saved — it uses the file's value"
    arm["history"].append({"utc": utc, "key": key, "home_offset": None, "previous": before["home_offset"]})
    del arm["history"][:-HISTORY]
    return f"{key}: back to the file's value (the saved {math.degrees(before['home_offset']):.3f}° removed)"


def offset_for(store: dict, uid: str | None, key: str, file_offset: float) -> tuple[float, str]:
    """The home offset a homing uses for the joint on this arm: (offset rad, where) — where = "mastered", "file" (no
    saved value, or no arm), or "refused" (a saved value more than MAX_CORRECTION_DEG from the file's value now: the
    file changed since; the file's value is used)."""
    j = mastered(store, uid, key) if uid else None
    if j is None:
        return float(file_offset), "file"
    if abs(wrap_deg(math.degrees(float(j["home_offset"]) - float(file_offset)))) > MAX_CORRECTION_DEG:
        return float(file_offset), "refused"
    return float(j["home_offset"]), "mastered"
