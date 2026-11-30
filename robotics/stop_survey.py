"""Stop survey: where each joint's mechanical stops are on THIS arm (2026-11-29; the dashboard's Mastering tab,
gui_stop_survey.py).

Why: the robot XML's hard limits (<joint_limit_negative> / <joint_limit_positive>) were never measured on an arm, and
the soft limits sit 5 deg inside them. Since mastering (robotics/mastering.py) a homed joint reads its true angle on
every arm, so a joint pushed by hand onto a stop reads that stop's true angle. The survey keeps those readings per arm,
both ends of every joint, so that ONE set of limits per robot model can be decided from the innermost stop over the
arms measured (the user, 2026-11-29). A TEMPORARY tool: the dashboard's section goes once the limits are decided (the
user) — this module, gui_stop_survey.py, their net and the call in nicegui_test.py are all of it.

A reading: the joint's position averaged over 1 s (still within STILL_DEG) while it is held on its stop, with the home
offset its homing used. reading - offset_used = the joint's travel from its homing reference, which does not depend on
the offset: stop_rad() turns it into the angle the arm reads with its home offset NOW, so readings taken before a joint
was mastered (again) stay right. The encoder sits on the MOTOR: a hand pushing the link winds the gear up a little, so
readings of one stop differ with the push (their spread says how much) — push firmly, the same way each time.

A joint without a mechanical stop (PAR6 J6, homed on a Hall sensor) is read where its cable starts to pull.

The store (temp_data/stop_survey.json, machine-specific, written only by the dashboard):
    {"version": 1, "arms": {"PAR6-C28A10": {"name": "Grey Carbon Arm", "next_seq": int,
        "readings": [{"seq", "key": "J2" | "J5@<tool>", "end": "-" | "+", "utc", "homed_at", "reading_deg",
                      "offset_used" (rad), "mode", "gravity_comp", "state": "kept" | "discarded"}, ...]}}}
Arms are keyed by their ID from the arm table (robotics/homing_arms.py `uid`); a joint whose stop depends on the tool
is keyed per tool, as in mastering (robotics/mastering.joint_key).

No NiceGUI and no shared memory here: the dashboard's section and the net use these functions.
"""
from __future__ import annotations

import json
import logging
import math
import shutil
import time

import robotics.homing_arms as ha

logger = logging.getLogger("rti.homing")  # docs/logging.md "Logger names" (as robotics/mastering.py)

VERSION = 1
ENDS = ("-", "+")          # the joint's negative end, its positive end
STILL_DEG = 0.1            # a joint read may move at most this much (peak to peak) over its 1 s average: a hand holds
#                            it on the stop (mastering's 0.02 deg is for a joint pinned by a screw)
READINGS_KEPT = 2000       # per arm, the newest (a full survey is ~40 readings)


# ---- the store ---------------------------------------------------------------------------------------------------------
def empty_store() -> dict:
    return {"version": VERSION, "arms": {}}


def load_store(path) -> dict:
    """The store in `path`; an empty one when there is no file yet. A file that is not a store is kept as
    <file>.corrupt-<UTC> and an empty store returned (never raises: the tab goes on without it)."""
    try:
        with open(path) as fh:
            s = json.load(fh)
    except FileNotFoundError:
        return empty_store()
    except (OSError, ValueError) as exc:
        _keep_corrupt(path, f"unreadable ({exc})")
        return empty_store()
    if not isinstance(s, dict) or not isinstance(s.get("arms"), dict):
        _keep_corrupt(path, "not a stop survey store")
        return empty_store()
    for uid in [u for u, a in s["arms"].items() if not _clean_arm(a)]:
        _keep_corrupt(path, f"arm {uid}'s entry is not usable: dropped")
        del s["arms"][uid]
    return s


def _clean_arm(arm) -> bool:
    """Make an arm entry safe to read (missing parts get their defaults, unusable readings go); False when the entry
    cannot be used."""
    if not isinstance(arm, dict):
        return False
    if not isinstance(arm.get("readings"), list):
        arm["readings"] = []
    if not isinstance(arm.get("next_seq"), int):
        arm["next_seq"] = 1
    arm["readings"] = [r for r in arm["readings"] if isinstance(r, dict) and isinstance(r.get("key"), str)
                       and r.get("end") in ENDS and _finite(r.get("reading_deg")) and _finite(r.get("offset_used"))]
    return True


def _finite(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _keep_corrupt(path, why: str) -> None:
    dest = f"{path}.corrupt-{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}"
    try:
        shutil.copy2(path, dest)
        logger.warning("stop survey store %s: %s — kept as %s", path, why, dest)
    except OSError as exc:
        logger.warning("stop survey store %s: %s — and no copy could be kept (%s)", path, why, exc)


def save_store(path, store: dict) -> None:
    """Write the store atomically (a temporary file of this process and thread, then a rename)."""
    ha.save_text(path, json.dumps(store, indent=1))


def arm_entry(store: dict, uid: str, name: str | None = None) -> dict:
    """The arm's entry, made when missing; its name kept current (the arm table's name may change)."""
    arm = store["arms"].setdefault(uid, {"name": name or uid, "readings": [], "next_seq": 1})
    if name:
        arm["name"] = name
    return arm


# ---- readings ----------------------------------------------------------------------------------------------------------
def make_reading(key: str, end: str, q_rad: float, offset_used: float, mode: str, gravity_comp: bool, utc: str,
                 homed_at) -> dict:
    """One joint held on its stop at `end` ("-" or "+"): its reading, and the home offset its homing used."""
    if end not in ENDS:
        raise ValueError(f"end {end!r}: must be '-' or '+'")
    return {"key": key, "end": end, "utc": utc, "homed_at": homed_at, "reading_deg": round(math.degrees(q_rad), 4),
            "offset_used": float(offset_used), "mode": str(mode), "gravity_comp": bool(gravity_comp), "state": "kept"}


def add_reading(store: dict, uid: str, name: str | None, reading: dict) -> dict:
    """Append a reading to an arm (it gets its number); the newest READINGS_KEPT are kept. Readings of one stop add
    up (their mean is the stop, their spread says how repeatable the push is). Returns it."""
    arm = arm_entry(store, uid, name)
    reading["seq"] = arm["next_seq"]
    arm["next_seq"] += 1
    arm["readings"].append(reading)
    del arm["readings"][:-READINGS_KEPT]
    return reading


def kept(store: dict, uid: str | None, key: str, end: str) -> list:
    """The stop's readings on this arm that count (not discarded), oldest first."""
    arm = store["arms"].get(uid) if uid else None
    if arm is None:
        return []
    return [r for r in arm["readings"] if r["key"] == key and r["end"] == end and r.get("state") == "kept"]


def discard_last(store: dict, uid: str | None, key: str, end: str) -> dict | None:
    """Mark the stop's newest reading discarded (a slip, the wrong end); returns it, None when there is none."""
    rs = kept(store, uid, key, end)
    if not rs:
        return None
    rs[-1]["state"] = "discarded"
    return rs[-1]


def stop_rad(reading: dict, offset_now: float) -> float:
    """The stop's angle (rad) as the arm reads it with its home offset NOW: the reading's travel from the homing
    reference (reading - the offset that homing used) + the offset now."""
    return math.radians(float(reading["reading_deg"])) - float(reading["offset_used"]) + float(offset_now)


def summary(readings, offset_now: float) -> dict | None:
    """Readings of one stop -> {"n", "homings", "stop" (their mean, rad, with the offset now), "spread_deg" (max - min),
    "utc" (the newest)}; None for none."""
    if not readings:
        return None
    v = [stop_rad(r, offset_now) for r in readings]
    return {"n": len(v), "homings": len({r.get("homed_at") for r in readings}), "stop": sum(v) / len(v),
            "spread_deg": math.degrees(max(v) - min(v)), "utc": readings[-1].get("utc")}


# ---- a stop against the model's limits -------------------------------------------------------------------------------
def wrong_end(q_rad: float, end: str, hard_lo: float, hard_hi: float) -> bool:
    """True when the joint is nearer to its OTHER end's hard limit: the end picked is the wrong one."""
    to_lo, to_hi = abs(float(q_rad) - float(hard_lo)), abs(float(q_rad) - float(hard_hi))
    return to_hi < to_lo if end == "-" else to_lo < to_hi


def outside_deg(stop: float, end: str, limit: float) -> float:
    """How far the stop lies OUTSIDE a limit of that end (deg): positive = the joint reaches the limit before the stop
    (as it should), negative = the stop comes first."""
    return math.degrees(float(stop) - float(limit)) * (-1.0 if end == "-" else 1.0)


def homing_end(offset: float, hard_lo: float, hard_hi: float) -> str:
    """The end a joint with an endstop homes at: the one whose hard limit its home offset is nearer to."""
    return "-" if abs(float(offset) - float(hard_lo)) <= abs(float(offset) - float(hard_hi)) else "+"


def innermost(stops, end: str) -> float | None:
    """Of several arms' stops at one end, the one that leaves the least travel (rad); None for none."""
    stops = [float(s) for s in stops]
    if not stops:
        return None
    return max(stops) if end == "-" else min(stops)


def compare(store: dict, key: str, end: str, offset_of) -> dict:
    """One stop on every arm surveyed: {"arms": [{"uid", "name", "summary"}, ...] (by name), "innermost": rad | None,
    "spread_deg": between the arms (0.0 for one, None for none)}. offset_of(uid) -> that arm's home offset for the
    joint now (rad)."""
    rows = []
    for uid, arm in store["arms"].items():
        sm = summary(kept(store, uid, key, end), offset_of(uid))
        if sm is not None:
            rows.append({"uid": uid, "name": arm.get("name") or uid, "summary": sm})
    rows.sort(key=lambda r: str(r["name"]))
    stops = [r["summary"]["stop"] for r in rows]
    return {"arms": rows, "innermost": innermost(stops, end),
            "spread_deg": math.degrees(max(stops) - min(stops)) if stops else None}
