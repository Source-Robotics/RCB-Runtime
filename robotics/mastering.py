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
robotics/homing/reference.py). A new reading REPLACES the joint's unsaved one; a Save stores the joint's LATEST
reading (the user, 2026-11-29: "one mastering run ... saved" — until then Save stored the mean of every reading since
the last save, which silently mixed in readings from earlier sessions), as an ABSOLUTE home offset (the XML value may
change later; an arm's own value does not) — refused more than MAX_CORRECTION_DEG from the file's value (a skipped belt
tooth, a slipped coupling, the wrong screw hole: J3 has a second hole ~12 deg away).

The store (temp_data/mastering.json, machine-specific, its own file: the dashboard writes it, RTI only reads it):
    {"version": 1, "arms": {"PAR6-C28A10": {"name": "Grey Carbon Arm",
        "joints":   {"J1": {"home_offset": rad, "file_offset": rad, "utc", "readings": n, "homings": k,
                            "spread_deg": s, "reading_utc"}, "J5@MSG_small_motor_150mm_rail": {...}, ...},
        "readings": [{"seq", "key", "utc", "homed_at", "reading_deg", "screw_deg", "error_deg", "offset_used",
                      "corrected_offset", "mode", "gravity_comp", "by",
                      "state": "pending" | "saved" | "discarded" | "replaced"}, ...],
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


FACE_ON_SURFACE_DEG = 2.0  # a face reading: the pressing joint (J5) within this of its homing surface (its home offset)


def references(cfg: dict, joint_num: int) -> list:
    """How each joint is pinned at a known angle for mastering (2026-11-29): {"by": "screw" | "face", "rad": angle},
    or None (no mastering for that joint with this tool).

    A joint the active gripper XML names in <arm_joint_mastering> (config/xml_parser/robot.read_tool_mastering) is
    pinned as it says: its calibration screw through the tool (the robot XML's angle), or the tool's flat face pressed
    onto the arm surface the gripper-dependent joint homes against (PAR6 J5), the joint then at the tool's angle — the
    user, 2026-11-29: J6 by the face for every MSG (180 deg), the screw through the Flange, the vacuum and the
    pneumatic gripper; the SSG48's face angle is not known yet. A joint that homes to a Hall MAGNET IN THE TOOL (PAR6
    J6) and that the tool does not name: none (the screw does not fit through every tool). Any other joint: its
    calibration screw (the robot XML), None where it has none."""
    screws = screw_angles_rad(cfg, joint_num)
    tool = cfg.get("tool_mastering") or {}
    hall = cfg.get("has_hall_sensor")
    out: list[dict | None] = []
    for j in range(joint_num):
        t = tool.get(j)
        h = float(hall[j]) if hall is not None and j < len(hall) else 0.0
        if t is not None and t.get("by") == "face" and t.get("rad") is not None:
            out.append({"by": "face", "rad": float(t["rad"])})
        elif t is not None and t.get("by") == "screw":
            out.append(None if screws[j] is None else {"by": "screw", "rad": screws[j]})
        elif h == h and int(h) != 0:                                # a Hall joint the tool says nothing about
            out.append(None)
        else:
            out.append(None if screws[j] is None else {"by": "screw", "rad": screws[j]})
    return out


def press_joint(cfg: dict) -> int | None:
    """The joint a face reading presses onto its homing surface (0-based): the first joint whose home offset the
    gripper XML sets (PAR6 J5 — it homes against the tool), or None."""
    joints = cfg.get("gripper_home_offset_joints") or []
    return int(joints[0]) if len(joints) else None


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
                 utc: str, homed_at, by: str = "screw") -> dict:
    """One joint's reading where it is pinned (its screw, or the tool's face — `by`; "screw_deg" is that angle either
    way): its error and the home offset that would have made it read that angle."""
    err = wrap_deg(math.degrees(q_rad) - math.degrees(screw_rad))
    return {"key": key, "utc": utc, "homed_at": homed_at, "reading_deg": round(math.degrees(q_rad), 4),
            "screw_deg": round(math.degrees(screw_rad), 4), "error_deg": round(err, 4),
            "offset_used": float(offset_used), "corrected_offset": round(float(offset_used) - math.radians(err), 7),
            "mode": str(mode), "gravity_comp": bool(gravity_comp), "state": "pending", "by": str(by)}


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
    """Append readings to an arm (each gets its number); a new reading REPLACES the joint's unsaved one (it is marked
    "replaced" — the user, 2026-11-29: one mastering run, saved as read; Save stores the latest reading, never a mean
    of readings that may come from an earlier session). The newest READINGS_KEPT are kept. Returns them."""
    arm = arm_entry(store, uid, name)
    for r in readings:
        for old in _unsaved(store, uid, r["key"]):
            old["state"] = "replaced"
        r["seq"] = arm["next_seq"]
        arm["next_seq"] += 1
        arm["readings"].append(r)
    del arm["readings"][:-READINGS_KEPT]
    return list(readings)


def _unsaved(store: dict, uid: str, key: str) -> list:
    """Every reading of the joint still marked pending (a store written before 2026-11-29 can hold several)."""
    arm = store["arms"].get(uid)
    if arm is None:
        return []
    return [r for r in arm["readings"] if r["key"] == key and r.get("state") == "pending"]


def pending(store: dict, uid: str, key: str, homed_at=None) -> list:
    """The joint's reading a Save would store: its LATEST since its last save (or discard), as a list of at most one.
    `homed_at` (the arm's last homing, the arm table's last_utc): only a reading from THAT homing (2026-11-29, the user:
    readings from an earlier homing are not shown or used)."""
    rs = [r for r in _unsaved(store, uid, key) if homed_at is None or r.get("homed_at") == homed_at]
    return rs[-1:]


def mastered(store: dict, uid: str, key: str) -> dict | None:
    """The joint's saved value on this arm (its entry), or None."""
    arm = store["arms"].get(uid)
    return None if arm is None else arm["joints"].get(key)


def proposal(store: dict, uid: str, key: str, file_offset: float, homed_at=None) -> dict:
    """What a Save would store for the joint (its latest reading's corrected offset): {"ok", "why", "offset",
    "vs_file_deg", "summary"}. Refused without a reading, or more than MAX_CORRECTION_DEG from the file's value."""
    latest = pending(store, uid, key, homed_at)
    sm = summary(latest)
    if sm is None:
        return {"ok": False, "why": "no reading since its last save" + (" in this homing" if homed_at else ""),
                "offset": None, "vs_file_deg": None, "summary": None}
    vs = wrap_deg(math.degrees(sm["offset"] - float(file_offset)))
    if abs(vs) > MAX_CORRECTION_DEG:
        # what to check depends on how the joint was pinned (2026-11-29: a face reading has no screw hole)
        check = ("is the gripper's face lying flat on the arm surface? Press it flat and read it again"
                 if latest[0].get("by") == "face" else
                 "the wrong screw hole, a skipped belt tooth or a slipped coupling? Discard the reading and check the "
                 "joint")
        return {"ok": False, "offset": sm["offset"], "vs_file_deg": vs, "summary": sm,
                "why": f"{vs:+.2f}° from the file's value — more than {MAX_CORRECTION_DEG:g}°: {check}"}
    return {"ok": True, "why": "", "offset": sm["offset"], "vs_file_deg": vs, "summary": sm}


def save_joint(store: dict, uid: str, name: str | None, key: str, file_offset: float, utc: str,
               homed_at=None) -> str:
    """Store the joint's proposal as this arm's home offset (that reading marked saved, every other unsaved one of the
    joint replaced); ValueError when refused. Returns the line that says what changed."""
    p = proposal(store, uid, key, file_offset, homed_at)
    if not p["ok"]:
        raise ValueError(f"{key}: {p['why']}")
    arm = arm_entry(store, uid, name)
    before = arm["joints"].get(key)
    sm = p["summary"]
    latest = pending(store, uid, key, homed_at)[0]
    arm["joints"][key] = {"home_offset": round(p["offset"], 7), "file_offset": float(file_offset), "utc": utc,
                          "readings": sm["n"], "homings": sm["homings"], "spread_deg": round(sm["spread_deg"], 4),
                          "reading_utc": latest.get("utc")}
    for r in _unsaved(store, uid, key):
        r["state"] = "saved" if r is latest else "replaced"
    arm["history"].append({"utc": utc, "key": key, "home_offset": round(p["offset"], 7),
                           "previous": None if before is None else before["home_offset"],
                           "file_offset": float(file_offset), "readings": sm["n"], "homings": sm["homings"],
                           "spread_deg": round(sm["spread_deg"], 4), "reading_utc": latest.get("utc")})
    del arm["history"][:-HISTORY]
    was = (f"was {math.degrees(before['home_offset']):.3f}°" if before is not None else "was the file's value")
    return (f"{key}: home offset {math.degrees(p['offset']):.3f}° ({p['vs_file_deg']:+.3f}° from the file's "
            f"{math.degrees(file_offset):.3f}°; {was}) from its reading of {latest.get('utc')} UTC")


def set_offset(store: dict, uid: str, name: str | None, key: str, file_offset: float, offset: float, utc: str) -> str:
    """A home offset TYPED by hand (the user, 2026-11-29: "i want to be able to tweek those numbers, like to enter my
    own value") becomes this arm's (absolute, rad; marked "typed"); refused (ValueError) more than MAX_CORRECTION_DEG
    from the file's value, as a reading is — a typo of 10 deg would move the joint's limits by 10 deg. The joint's
    unsaved readings stay. Returns the line that says what changed."""
    offset = float(offset)
    if not math.isfinite(offset):
        raise ValueError(f"{key}: not a number")
    vs = wrap_deg(math.degrees(offset - float(file_offset)))
    if abs(vs) > MAX_CORRECTION_DEG:
        raise ValueError(f"{key}: {vs:+.3f}° from the file's value {math.degrees(float(file_offset)):.3f}° — at most "
                         f"{MAX_CORRECTION_DEG:g}°")
    arm = arm_entry(store, uid, name)
    before = arm["joints"].get(key)
    arm["joints"][key] = {"home_offset": round(offset, 7), "file_offset": float(file_offset), "utc": utc, "typed": True}
    arm["history"].append({"utc": utc, "key": key, "home_offset": round(offset, 7),
                           "previous": None if before is None else before["home_offset"],
                           "file_offset": float(file_offset), "typed": True})
    del arm["history"][:-HISTORY]
    was = (f"was {math.degrees(before['home_offset']):.3f}°" if before is not None else "was the file's value")
    return (f"{key}: home offset {math.degrees(offset):.3f}° ({vs:+.3f}° from the file's "
            f"{math.degrees(float(file_offset)):.3f}°; {was}), typed by hand")


def discard(store: dict, uid: str, key: str) -> int:
    """Mark the joint's unsaved readings discarded (every one, so none comes back); returns how many."""
    rs = _unsaved(store, uid, key)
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


APPLY_STILL_DEG_S = 2.0     # a joint whose reference is re-set at once must turn slower than this (deg/s)


def offsets_now(store: dict, uid: str | None, keys, file_offsets) -> list:
    """Each joint's home offset as the next homing of this arm takes it (offset_for), rad."""
    return [offset_for(store, uid, key, file_offsets[j])[0] for j, key in enumerate(keys)]


def plan_apply(offsets, used, file_offsets, homed, speeds) -> tuple[list, str | None]:
    """Which joints' references to re-set at once (2026-11-29, the user: a saved value "applied once we press save ...
    at once in idle"): (the joints whose offset changes, None) or ([], why not). Every changing joint must be homed
    (an unhomed joint has no reference: its offset applies when it homes), still (|speed| < APPLY_STILL_DEG_S — its
    angle jumps by the difference) and within MAX_CORRECTION_DEG of the file's value. `speeds` rad/s; the rest rad."""
    changed = [j for j in range(len(offsets)) if abs(float(offsets[j]) - float(used[j])) > 1e-9]
    for j in changed:
        if not homed[j]:
            return [], f"J{j + 1} is not homed: its home offset is used when it homes"
        if abs(math.degrees(float(speeds[j]))) >= APPLY_STILL_DEG_S:
            return [], (f"J{j + 1} is moving ({math.degrees(float(speeds[j])):+.1f} deg/s): hold it still — its angle "
                        f"changes by {math.degrees(float(offsets[j]) - float(used[j])):+.3f} deg")
        if abs(wrap_deg(math.degrees(float(offsets[j]) - float(file_offsets[j])))) > MAX_CORRECTION_DEG:
            return [], f"J{j + 1}'s home offset is more than {MAX_CORRECTION_DEG:g} deg from the file's value"
    return changed, None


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
