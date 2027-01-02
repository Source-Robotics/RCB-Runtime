"""Which arm is this, and did every joint home where THIS arm's joint always homes? (2026-10-09, TODO/homing_plan.md H1)

One control box drives several arms (user: grey, light_grey, black, ...) and the drivers all report SERIAL_NUMBER 1, so
nothing tells the box which arm is connected. Homing does: each joint's motor stops at its endstop at a spot within one
motor revolution that is fixed by how that arm was built (where the encoder magnet sat when the motor was mounted) —
it repeats within a few motor ticks on one arm (±0.01-0.05 deg at the joint, measured 2026-10-09) and differs by
thousands of ticks between arms. So after homing, the latches recognise the arm — and a joint that latched somewhere
else on an arm that is otherwise recognised is a FAULT: a false stall both passes repeated (the black arm's J2 stopped
4.8 deg short of its endstop), a skipped belt (grey J3 moved ~0.48 motor revolution) or a slipping coupling. Those
references would be wrong by degrees and nothing else notices.

User decisions (2026-10-09): such a joint FAILS homing; arms are LEARNED automatically (known after 3 homings that
agree); the tolerance is 1 deg at the joint. 2026-10-14 (user, after a pose where J1 itself false-stalled — "another arm?"
let J2 / J3 home wrong and the sequence go on to the gripper): once an arm is KNOWN, first joints that match none of the
known arms FAIL homing at once, and a new arm is learned only after "learn a new arm on the next homing" (the dashboard's
Arms card / `tools/homing_arms.py --learn-next`: `learn_next` in the table, for one homing). And an <approach> pre-move
is checked where it stops against where it stops on the known arms (`check_approach`).

The table (temp_data/homing_arms.json, machine-specific):
    {"version": 1, "arms": [{"id": "arm-1", "uid": "PAR6-7F3A9C", "name": "grey", "known": true, "homings": 7,
                             "joints": {"J1": [latches...], "J4@MSG_small_motor_150mm_rail": [...], ...},
                             "first_utc": "...", "last_utc": "...",
                             "history": [{"utc", "kind", "duration_s", "devs": {"J1": deg}, "two_pass": {"J2": ticks},
                                          "relaxed": {"J2": ticks}, "travel", "backed_off", "approach_contact": the
                                          same}, ...  the newest HISTORY homings]}],
     "last_failed": {"arm": "arm-1", "gripper": "...", "latches": {"1": ...}, "utc": "..."} | null}
A joint whose home offset depends on the gripper (`home_offset_gripper_dependent`: PAR6 J4 / J5 — J5 homes against the
gripper) is stored per gripper, so a new gripper is learned instead of failing. The newest WINDOW latches per joint are
kept; the reference is their circular mean within one motor revolution. A shift of a WHOLE motor revolution cannot be
told apart from the multi-turn count after a power cycle and is not caught.

2026-11-16 (user: "swapping arms and the box detecting them"; TODO/driver_110_rtb15_plan.md item 1): with drive
firmware 110 every drive reports its board id (parameter 86, from the chip, never changes) and a calibration id (87, new
at every calibration). RTI reads them at start; `recognise_boards` names the arm BEFORE homing — then homing checks
every joint against it, the first one too (an off joint asks: the controller's question). The user's decisions: no arm
with these boards = a new arm, learned automatically (no 'learn a new arm' request needed); BOARD_MATCH_MIN of the six
boards = still that arm with a drive replaced (or a calibration id changed): DRIVE_CHANGED_WARNING until a homing stores
the new one; arms learned before (no boards stored) get theirs at their next homing, and until every arm has its boards
an unknown set is decided by homing as before. The table: each arm's "boards" {"J1": "3FDC70EE", ...} and
"calibrations" {"J1": 123, ...}.

RTI: the table is read at start; RTI's real-time thread only touches the dict in memory — a worker thread that moves
itself off RTI's core (as utility/incident_dump does) re-reads the file when a homing starts (to see `tools/homing_arms.py`
edits) and writes it after one ends. `tools/homing_arms.py`: list, name, forget, accept the last failed homing.
"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
logger = logging.getLogger("rti.homing")  # docs/logging.md "Logger names"
import math
import os
import queue
import threading
import time

TOL_DEG = 1.0          # a joint further than this (at the joint) from its usual spot is off (user, 2026-10-09)
KNOWN_AFTER = 3        # homings that agree before an arm counts as known (user, 2026-10-09)
APPROACH_TOL_DEG = 2.0  # an <approach> stopping further than this from where it stops on a known arm fails (2026-10-14)
APPROACH_MIN = 3       # homings with an approach before that spot is learned (until then: only "not short of the latch")
SAME_ARM_MIN = 4       # joints that must agree with a known arm for "this IS that arm" (6 joints; by chance ~1e-4)
WINDOW = 10            # latches kept per joint
HISTORY = 100          # homings kept per arm (the dashboard's history, 2026-10-09)
BOARD_MATCH_MIN = 5    # of the six joint boards: still that arm, one drive replaced (user, 2026-11-16)


def make_uid(prefix: str, seed: str) -> str:
    """An arm's ID, e.g. 'PAR6-7F3A9C' (user, 2026-10-09: a random ID on top of the editable name). Derived from the
    arm's first homing so every program that sees the table derives the same one; stored once made, never changed."""
    return f"{prefix}-{hashlib.sha256(seed.encode()).hexdigest()[:6].upper()}"


def ensure_uids(table: dict, prefix: str) -> bool:
    """Give every arm without one its ID (arms learned before IDs existed). True when the table changed (save it)."""
    changed = False
    taken = {a.get("uid") for a in table["arms"]}
    for arm in table["arms"]:
        if not arm.get("uid"):
            seed = f"{arm['id']}|{json.dumps(arm['joints'], sort_keys=True)}"      # no clock: every reader derives the same
            uid = make_uid(prefix, seed)
            while uid in taken:
                seed += "+"
                uid = make_uid(prefix, seed)
            arm["uid"], changed = uid, True
            taken.add(uid)
    return changed


def empty_table() -> dict:
    return {"version": 1, "arms": [], "last_failed": None}


def joint_key(j: int, gripper_dependent, gripper: str) -> str:
    return f"J{j + 1}@{gripper}" if gripper_dependent[j] else f"J{j + 1}"


def circular_centre(latches, counts: int) -> float:
    """The circular mean of latches within one motor revolution, in [0, counts)."""
    s = sum(math.sin(2 * math.pi * (x % counts) / counts) for x in latches)
    c = sum(math.cos(2 * math.pi * (x % counts) / counts) for x in latches)
    return (math.atan2(s, c) % (2 * math.pi)) / (2 * math.pi) * counts


def off_deg(latch, centre: float, counts: int, gear: float) -> float:
    """How far a latch is from a centre within one motor revolution, in degrees at the joint (signed)."""
    d = (latch % counts - centre + counts / 2.0) % counts - counts / 2.0
    return d / counts / abs(gear) * 360.0


def compare(arm: dict, latches: dict, keys: dict, counts, gears) -> tuple[int, int, list, dict]:
    """(joints that agree, joints compared, [(j, deg) for the ones that do not], {j: deg} for every compared joint) for
    one stored arm — deg = how far this latch is from the joint's usual spot."""
    agree, compared, off, devs = 0, 0, [], {}
    for j, latch in latches.items():
        stored = arm["joints"].get(keys[j])
        if not stored:
            continue
        compared += 1
        d = off_deg(latch, circular_centre(stored, counts[j]), counts[j], gears[j])
        devs[j] = d
        if abs(d) <= TOL_DEG:
            agree += 1
        else:
            off.append((j, d))
    return agree, compared, off, devs


def judge(table: dict, latches: dict, gripper: str, gears, gripper_dependent, counts) -> dict:
    """What this homing's latches ({joint index: motor ticks}) say. kind:
      "known"    — a known arm, every compared joint within TOL_DEG (it is that arm, homed right)
      "fault"    — a known arm by >= SAME_ARM_MIN joints, but `off` joints elsewhere -> homing FAILS
      "learning" — an arm still being learned, every compared joint agrees (one more agreeing homing)
      "relearn"  — an arm being learned, recognised but some joints disagree (it starts over from this homing)
      "new"      — no stored arm matches"""
    keys = {j: joint_key(j, gripper_dependent, gripper) for j in latches}
    best = None
    for arm in table["arms"]:
        agree, compared, off, devs = compare(arm, latches, keys, counts, gears)
        rank = (agree, arm["known"])
        if best is None or rank > best[0]:
            best = (rank, arm, agree, compared, off, devs)
    if best is None or best[2] < SAME_ARM_MIN:
        return {"kind": "new", "arm": None, "agree": 0 if best is None else best[2], "compared": 0, "off": [], "devs": {},
                "keys": keys}
    _, arm, agree, compared, off, devs = best
    if arm["known"]:
        kind = "known" if not off else "fault"
    else:
        kind = "learning" if not off else "relearn"
    return {"kind": kind, "arm": arm["id"], "agree": agree, "compared": compared, "off": off, "devs": devs, "keys": keys}


def history_entry(verdict: dict, utc: str, stats: dict | None) -> dict:
    """One homing in an arm's history: when, the verdict, how long, each joint's distance from its usual spot (deg), and
    from homing itself each joint's two-pass difference and release relaxation (motor ticks)."""
    stats = stats or {}
    return {"utc": utc, "kind": verdict["kind"], "duration_s": stats.get("duration_s"),
            "devs": {f"J{j + 1}": round(float(d), 4) for j, d in sorted(verdict.get("devs", {}).items())},
            "two_pass": {f"J{j + 1}": int(v) for j, v in sorted((stats.get("two_pass") or {}).items()) if v is not None},
            "relaxed": {f"J{j + 1}": int(v) for j, v in sorted((stats.get("relaxed") or {}).items()) if v is not None},
            # pass 1's travel from where the joint started to its endstop, motor ticks (2026-10-14: measured first)
            "travel": {f"J{j + 1}": int(v) for j, v in sorted((stats.get("travel") or {}).items()) if v is not None},
            # how far the back-off moved the joint from its first stall, motor ticks (2026-12-20: measured first)
            "backed_off": {f"J{j + 1}": int(v) for j, v in sorted((stats.get("backed_off") or {}).items()) if v is not None},
            # where an <approach> stopped (at its soft contact), minus the joint's latch, motor ticks (2026-10-14:
            # check_approach learns it; "approach" held the earlier, pressed arrivals — not comparable, not read)
            "approach_contact": {f"J{j + 1}": int(v) for j, v in sorted((stats.get("approach") or {}).items())
                                 if v is not None}}


def apply(table: dict, verdict: dict, latches: dict, gripper: str, utc: str, stats: dict | None = None,
          prefix: str = "ARM") -> None:
    """Fold this homing into the table (in place) according to `verdict`; every homing joins its arm's history."""
    keys = verdict["keys"]
    entry = history_entry(verdict, utc, stats)
    if verdict["kind"] == "fault":
        table["last_failed"] = {"arm": verdict["arm"], "gripper": gripper, "utc": utc,
                                "latches": {str(j): int(v) for j, v in latches.items()}}
        arm = next(a for a in table["arms"] if a["id"] == verdict["arm"])
        arm["history"] = (arm.get("history", []) + [entry])[-HISTORY:]
        return
    if verdict["kind"] == "new":
        n = 1 + max([int(a["id"].split("-")[1]) for a in table["arms"] if a["id"].startswith("arm-")] or [0])
        joints = {keys[j]: [int(v)] for j, v in latches.items()}
        table["arms"].append({"id": f"arm-{n}", "name": "", "known": False, "homings": 1, "first_utc": utc, "last_utc": utc,
                              "joints": joints, "history": [entry]})
        ensure_uids(table, prefix)
        verdict["arm"] = f"arm-{n}"
        return
    arm = next(a for a in table["arms"] if a["id"] == verdict["arm"])
    arm["history"] = (arm.get("history", []) + [entry])[-HISTORY:]
    if verdict["kind"] == "relearn":
        arm["joints"] = {keys[j]: [int(v)] for j, v in latches.items()}
        arm["homings"] = 1
    else:
        for j, v in latches.items():
            arm["joints"].setdefault(keys[j], []).append(int(v))
            arm["joints"][keys[j]] = arm["joints"][keys[j]][-WINDOW:]
        arm["homings"] += 1
        if not arm["known"] and arm["homings"] >= KNOWN_AFTER:
            arm["known"] = True
    arm["last_utc"] = utc


def describe(table: dict, verdict: dict) -> str:
    """The log line for a verdict (after apply)."""
    arm = next((a for a in table["arms"] if a["id"] == verdict["arm"]), None)
    label = arm_label(arm) if arm else "?"
    kind = verdict["kind"]
    if kind == "known":
        return f"arm recognised: {label} — {verdict['agree']}/{verdict['compared']} joints within {TOL_DEG:g} deg of their usual spot"
    if kind == "fault":
        off = ", ".join(f"J{j + 1} {d:+.2f} deg" for j, d in verdict["off"])
        return (f"FAILED: {off} away from where arm {label} always homes "
                f"(a false stall, a skipped belt or a slipping coupling?) — home again; if that joint's mechanics were "
                f"changed on purpose: .venv/bin/python tools/homing_arms.py --accept-last")
    if kind == "learning":
        return (f"arm {label} — learning its homing spots, {arm['homings']}/{KNOWN_AFTER}"
                + (" — now KNOWN: a joint more than 1 deg off fails homing from now on" if arm["known"] else ""))
    if kind == "relearn":
        off = ", ".join(f"J{j + 1} {d:+.2f} deg" for j, d in verdict["off"])
        return f"arm {label} — homed differently than before ({off}) while still learning: learning starts over, 1/{KNOWN_AFTER}"
    return (f"no known arm matches — learning a new one, {label}, 1/{KNOWN_AFTER} "
            f"(name it: .venv/bin/python tools/homing_arms.py --name {verdict['arm']} NAME)")


# ---- editing the table (tools/homing_arms.py and the dashboard's System Info card share these) ------------------------

def arm_label(arm: dict) -> str:
    """'grey [PAR6-7F3A9C]' — the name (or, unnamed, the table's id 'arm-1') and the arm's ID."""
    base = arm["name"] if arm.get("name") else arm["id"]
    return f"{base} [{arm['uid']}]" if arm.get("uid") else base


def joint_spots(arm: dict, gears, counts) -> list:
    """[(key, centre ticks, homings, spread deg)] per stored joint of one arm, sorted by key."""
    out = []
    for key, lat in sorted(arm["joints"].items()):
        j = int(key.split("@")[0][1:]) - 1
        c = circular_centre(lat, counts[j])
        out.append((key, c, len(lat), max(abs(off_deg(x, c, counts[j], gears[j])) for x in lat)))
    return out


def last_failed_offs(table: dict, gears, gripper_dependent, counts) -> list:
    """[(joint index, deg)] of the stored last failed homing that were off its arm's usual spots ([] if none)."""
    lf = table.get("last_failed")
    arm = next((a for a in table["arms"] if lf and a["id"] == lf["arm"]), None)
    if arm is None:
        return []
    latches = {int(j): v for j, v in lf["latches"].items()}
    keys = {j: joint_key(j, gripper_dependent, lf["gripper"]) for j in latches}
    return compare(arm, latches, keys, counts, gears)[2]


def joint_stats(arm: dict, gears, counts) -> list[dict]:
    """Per stored joint of one arm: homings in the window, how far the window's latches spread (max, sd, deg), the
    largest distance from the usual spot over the history, and the mean two-pass difference / release relaxation."""
    hist = arm.get("history", [])
    rows = []
    for key, lat in sorted(arm["joints"].items()):
        j = int(key.split("@")[0][1:]) - 1
        name = f"J{j + 1}"
        c = circular_centre(lat, counts[j])
        dev = [off_deg(x, c, counts[j], gears[j]) for x in lat]
        hd = [abs(h["devs"][name]) for h in hist if name in h.get("devs", {})]
        tp = [h["two_pass"][name] for h in hist if name in h.get("two_pass", {})]
        rx = [h["relaxed"][name] for h in hist if name in h.get("relaxed", {})]
        rows.append({"joint": key, "homings": len(lat), "within_deg": max(abs(d) for d in dev),
                     "sd_deg": math.sqrt(sum(d * d for d in dev) / len(dev)),
                     "worst_seen_deg": max(hd) if hd else None,
                     "two_pass_ticks": sum(tp) / len(tp) if tp else None, "relaxed_ticks": sum(rx) / len(rx) if rx else None})
    return rows


def set_learn_next(table: dict, on: bool = True) -> str:
    """'Learn a new arm on the next homing' (2026-10-14): once an arm is known, first joints that match no known arm
    fail homing — unless this is set; the next homing that gets to the end clears it."""
    table["learn_next"] = bool(on)
    return ("the next homing may learn a NEW arm (once) — home the new arm from its park pose" if on
            else "learning a new arm: off")


def approach_spot(arm: dict, key: str):
    """Where joint `key`'s <approach> stops on this arm, relative to its latch (the median of the newest 20 homings that
    recorded it and homed consistently — new / learning / known, not a fault or a relearn — motor ticks) — None until
    APPROACH_MIN homings recorded it."""
    name = key.split("@")[0]
    vals = [e["approach_contact"][name] for e in arm.get("history", [])
            if e.get("kind") in ("new", "learning", "known") and name in (e.get("approach_contact") or {})][-20:]
    vals.sort()
    return vals[len(vals) // 2] if len(vals) >= APPROACH_MIN else None


def rename(table: dict, arm_id: str, name: str) -> str:
    arm = next((a for a in table["arms"] if a["id"] == arm_id), None)
    if arm is None:
        raise KeyError(f"no arm {arm_id}")
    arm["name"] = name.strip()
    return f"{arm_id} is now '{arm['name']}'"


def forget(table: dict, arm_id: str) -> str:
    before = len(table["arms"])
    table["arms"] = [a for a in table["arms"] if a["id"] != arm_id]
    if len(table["arms"]) == before:
        raise KeyError(f"no arm {arm_id}")
    if (table.get("last_failed") or {}).get("arm") == arm_id:
        table["last_failed"] = None
    return f"forgot {arm_id} — it is learned again from scratch the next time it homes"


def accept_last(table: dict, gears, gripper_dependent, counts) -> str:
    """After a DELIBERATE mechanical change: the joints of the last failed homing that were off take its spot as their
    reference (the others keep their history). Returns a report line."""
    lf = table.get("last_failed")
    if not lf:
        return "nothing to accept: no failed homing stored"
    arm = next((a for a in table["arms"] if a["id"] == lf["arm"]), None)
    if arm is None:
        table["last_failed"] = None
        return f"arm {lf['arm']} no longer exists — cleared"
    changed = []
    for j, d in last_failed_offs(table, gears, gripper_dependent, counts):
        arm["joints"][joint_key(j, gripper_dependent, lf["gripper"])] = [int(lf["latches"][str(j)])]
        changed.append(f"J{j + 1} ({d:+.2f} deg)")
    table["last_failed"] = None
    return (f"{arm_label(arm)}: new reference for " + ", ".join(changed)) if changed else "nothing was off — cleared"


def board_text(value) -> str | None:
    """A drive's board id as 8 hex digits (parameter 86); None for no answer or 0."""
    if value is None:
        return None
    v = int(value) & 0xFFFFFFFF
    return f"{v:08X}" if v else None


def recognise_boards(table: dict, boards: dict, calibrations: dict | None = None) -> dict:
    """The connected arm from its drives' board ids, before homing (2026-11-16). boards {joint index: hex text or None},
    calibrations {joint index: int or None}. -> {"kind", "arm", "changed", "text"}; kind:
      "unread"  — a joint's drive gave no board id (firmware before 109, not answering): homing recognises it, as before
      "known"   — the arm with these boards (at least BOARD_MATCH_MIN of them); "changed" = [(j, "board" | "calibration",
                  old, new)] for a drive replaced or recalibrated since its boards were stored
      "unbound" — no arm has them, and some arm's boards are not stored yet: homing decides (and stores them)
      "new"     — no arm has them, every arm's boards are stored: a new arm, learned on its first homings"""
    calibrations = calibrations or {}
    if not boards or any(b is None for b in boards.values()):
        missing = ", ".join(f"J{j + 1}" for j, b in sorted(boards.items()) if b is None)
        return {"kind": "unread", "arm": None, "changed": [],
                "text": f"no board id from {missing or 'the drives'} (firmware before 109?): the arm is recognised by "
                        f"homing, as before"}
    arm = _arm_by_boards(table, boards)
    if arm is not None:
        changed = _drive_changes(arm, boards, calibrations)
        text = f"arm recognised by its drive boards: {arm_label(arm)}"
        if changed:
            text += " — " + "; ".join(f"J{j + 1}'s drive {'board was replaced' if what == 'board' else 'was recalibrated'}"
                                      for j, what, _, _ in changed) + " (stored at its next homing)"
        return {"kind": "known", "arm": arm["id"], "changed": changed, "text": text}
    if any(not a.get("boards") for a in table["arms"]):
        return {"kind": "unbound", "arm": None, "changed": [],
                "text": "no arm with these drive boards yet — homing recognises the arm (and stores its boards)"}
    return {"kind": "new", "arm": None, "changed": [],
            "text": "a new arm: no known arm has these drive boards — it is learned on its first homings"}


def _arm_by_boards(table: dict, boards: dict) -> dict | None:
    """The stored arm sharing the most boards with `boards`, if at least BOARD_MATCH_MIN of them (all, for fewer)."""
    best: tuple | None = None
    for arm in table["arms"]:
        stored = arm.get("boards") or {}
        if stored:
            agree = sum(1 for j, b in boards.items() if stored.get(f"J{j + 1}") == b)
            if best is None or agree > best[0]:
                best = (agree, arm)
    return best[1] if best is not None and best[0] >= min(BOARD_MATCH_MIN, len(boards)) else None


def _drive_changes(arm: dict, boards: dict, calibrations: dict) -> list:
    """[(j, "board" | "calibration", stored, now)]: a board other than the stored one, or on the stored board a
    calibration id other than the stored one (both known)."""
    stored, cals = arm.get("boards") or {}, arm.get("calibrations") or {}
    changed = [(j, "board", stored.get(f"J{j + 1}"), b) for j, b in sorted(boards.items())
               if stored.get(f"J{j + 1}") != b]
    for j, c in sorted(calibrations.items()):
        old = cals.get(f"J{j + 1}")
        if stored.get(f"J{j + 1}") == boards.get(j) and c is not None and old is not None and old != c:
            changed.append((j, "calibration", old, c))
    return changed


# Review D9 (2026-11-20): an arm entry without one of these keys raised inside RTI's tick at a homing's end; a file that
# could not be read became an empty table SILENTLY (the arm check off for KNOWN_AFTER homings, and the next save
# overwrote the file's history). Now each entry is checked on load: one without an id or joints is dropped, a missing
# optional key gets its default, and a file that is not a readable table is kept as <file>.corrupt-<UTC> first.
_ARM_DEFAULTS = {"known": False, "homings": 0}      # the keys read with arm[...]; every other one with .get()


def _clean_arm(arm):
    """The entry made safe to judge (a copy), or None when it cannot be (no id, no joints, a latch not a number)."""
    if not isinstance(arm, dict) or not isinstance(arm.get("id"), str) or not isinstance(arm.get("joints"), dict):
        return None
    out = dict(arm)
    joints = {}
    for key, lat in arm["joints"].items():
        if not isinstance(lat, list) or not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in lat):
            return None
        joints[str(key)] = [int(x) for x in lat]
    out["joints"] = joints
    for key, default in _ARM_DEFAULTS.items():
        if not isinstance(out.get(key), type(default)):
            out[key] = copy.deepcopy(default)
    return out


def _keep_corrupt(path, why: str) -> None:
    """A copy of a file that is not a usable table, before anything overwrites it (never raises)."""
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    dest = f"{path}.corrupt-{stamp}"
    try:
        import shutil
        shutil.copy2(path, dest)
        logger.warning("arm table %s: %s — kept as %s", path, why, dest)
    except OSError as exc:
        logger.warning("arm table %s: %s — and no copy could be kept (%s)", path, why, exc)


def load_table(path) -> dict:
    """The table in `path`, checked (review D9); an empty one when there is no file yet or it is not a table (then a
    .corrupt copy is kept). Never raises."""
    try:
        with open(path) as fh:
            t = json.load(fh)
    except FileNotFoundError:
        return empty_table()                           # a first start: nothing to keep
    except (OSError, ValueError) as exc:
        _keep_corrupt(path, f"unreadable ({exc}); starting from an empty table")
        return empty_table()
    if not isinstance(t, dict) or not isinstance(t.get("arms"), list):
        _keep_corrupt(path, "not an arm table; starting from an empty table")
        return empty_table()
    arms = [_clean_arm(a) for a in t["arms"]]
    if any(a is None for a in arms):
        _keep_corrupt(path, f"{sum(a is None for a in arms)} arm entr(y/ies) without an id, joints or number "
                            f"latches dropped")
    t["arms"] = [a for a in arms if a is not None]
    if not isinstance(t.get("last_failed"), (dict, type(None))):
        t["last_failed"] = None
    for key in ("relearn", "learn_next"):
        if key in t and not isinstance(t[key], (dict, bool, type(None))):
            del t[key]
    return t


def _load_mastering(path) -> dict:
    """The mastering store (robotics/mastering.load_store: never raises); imported here, not at the top — that module
    imports this one."""
    from robotics.mastering import load_store
    return load_store(path)


def table_text(table: dict) -> str:
    """The table as the file holds it: compact JSON (review D8, 2026-11-20 — the C encoder, ~1 ms for one arm; the
    indented file took the pure-Python encoder ~6 ms, holding the GIL RTI's thread shares). Read it with
    tools/homing_arms.py, or python -m json.tool."""
    return json.dumps(table, separators=(",", ":"))


def save_text(path, text: str) -> None:
    """Write the table's text atomically. The temporary name is this process's and thread's own (review D9: RTI, the
    dashboard and the tool shared one)."""
    tmp = f"{path}.{os.getpid()}-{threading.get_ident()}.tmp"
    with open(tmp, "w") as fh:
        fh.write(text)
    os.replace(tmp, path)


def save_table(path, table: dict) -> None:
    save_text(path, table_text(table))


class HomingArms:
    """RTI's holder: the table in memory, judged on the real-time thread at the end of a homing; the file read and
    written by a worker thread off RTI's core. path=None: memory only (the nets)."""

    def __init__(self, path, gears, gripper_dependent, counts, gripper: str, prefix: str = "ARM", mastering_path=None):
        self.path = None if path is None else str(path)
        # Mastering (2026-11-28, robotics/mastering.py): each arm's own home offsets (temp_data/mastering.json, written
        # by the dashboard's Mastering tab) — read here at start and by the worker when a homing starts, like the table;
        # None = no mastering (the file's values, as before)
        self.mastering_path = None if mastering_path is None else str(mastering_path)
        self.mastering = _load_mastering(self.mastering_path) if self.mastering_path else {"version": 1, "arms": {}}
        self._fresh_mastering: dict | None = None
        self._mastering_arm: tuple[str, str] | None = None   # this homing's arm: (uid, label) or ("", why) — once
        self.gears = [float(g) for g in gears]
        self.gripper_dependent = [bool(int(f)) for f in gripper_dependent]
        self.counts = [int(c) for c in counts]
        self.gripper = str(gripper)
        self.prefix = str(prefix)
        self.table = load_table(self.path) if self.path else empty_table()
        self._fresh = None
        self._q: queue.Queue = queue.Queue()
        self._thread = None
        self._so_far_arm = None        # check_so_far: the arm recognised from the first joints homed
        self._so_far_off = False       # ... none recognised: nothing judged before the end
        # 2026-11-16: the drives' board / calibration ids ({joint index: ...}; set_boards), what they say (by_boards),
        # where RTI reads them again when a homing starts (boards_provider: a drive may have been swapped meanwhile),
        # and the start's warnings for the error pass: base_warnings (RTI's Kt warnings) + a J{n}:DRIVE_CHANGED_WARNING
        # per changed drive = config_warnings (one tuple, rebuilt only when it changes: RTI reads it every tick)
        self.boards: dict = {}
        self.calibrations: dict = {}
        self.by_boards: dict = {"kind": "unread", "arm": None, "changed": [], "text": ""}
        self.boards_provider = None
        self.base_warnings: tuple = ()
        self.config_warnings: tuple = ()
        self._boards_pending = False   # recognise again at the first check of a homing (the table re-read by then)
        self._new_by_boards = False    # this homing learns a new arm: no known arm has its boards
        # 2026-11-28: the arm its boards name is still being learned: (its label, homings so far), else None
        self._learning_by_boards: tuple | None = None
        self._board_note: str | None = None   # the log line of a homing that starts with its arm known by its boards (once)

    def start(self) -> None:
        if self.path and self._thread is None:
            self._thread = threading.Thread(target=self._run, name="homing-arms", daemon=True)
            self._thread.start()

    def on_homing_start(self) -> None:
        """Pick up `tools/homing_arms.py` edits made since the last homing (read off the RT thread)."""
        self._so_far_arm = None
        self._so_far_off = False
        self._new_by_boards = False
        self._learning_by_boards = None
        self._mastering_arm = None
        if self.boards_provider is not None:              # a drive swapped since the start reports its own ids
            boards, cals = self.boards_provider()
            self.boards, self.calibrations = dict(boards), dict(cals)
        self._boards_pending = bool(self.boards)
        if self._thread is not None:
            self._q.put(("load", None))

    def _by_boards_verdict(self, verdict: dict, latches: dict) -> dict:
        """A "new" verdict for an arm its drive boards name (2026-11-18): the arm is that one. With a gripper it has
        not seen, its gripper-dependent joints (J4, J5, J6 on PAR6) have no spot stored yet, so the latches compared
        only J1-J3 — below SAME_ARM_MIN — and the first homing with the Flange learned a NEW arm (arm-2) beside the one
        the boards had named. Now the boards' arm is judged on the joints it has; the others are learned into it."""
        arm_id = (self.by_boards or {}).get("arm") if (self.by_boards or {}).get("kind") == "known" else None
        arm = next((a for a in self.table["arms"] if a["id"] == arm_id), None) if arm_id else None
        if verdict["kind"] != "new" or arm is None:
            return verdict
        keys = {j: joint_key(j, self.gripper_dependent, self.gripper) for j in latches}
        agree, compared, off, devs = compare(arm, latches, keys, self.counts, self.gears)
        if off:
            kind = "fault" if arm["known"] else "relearn"
        else:
            kind = "known" if arm["known"] else "learning"
        return {"kind": kind, "arm": arm["id"], "agree": agree, "compared": compared, "off": off, "devs": devs,
                "keys": keys}

    # ---- a gripper swap (2026-11-18): the next homing re-learns the joints the gripper moves --------------------------
    def mark_relearn(self, joints) -> None:
        """A gripper was taken off the flange and fitted (RTI's gripper change, `removed`): J6's magnet and J5's stop
        are in the gripper, so the next homing takes those joints' spots for THIS gripper as their reference without
        asking (the user, 2026-11-18). Kept in the table (saved): it survives an RTI restart until a homing that
        recognised the arm used it."""
        self.table["relearn"] = {"gripper": self.gripper, "joints": sorted(int(j) for j in joints)}
        if self._thread is not None:
            self._q.put(("save", table_text(self.table)))     # review D8: text, not a deep copy

    def relearn_joints(self) -> set:
        """The joints this homing re-learns (mark_relearn), for the active gripper only."""
        r = self.table.get("relearn") or {}
        return set(r.get("joints") or ()) if r.get("gripper") == self.gripper else set()

    def _recognise_so_far(self, latches: dict, keys: dict) -> dict:
        """check_so_far before an arm is recognised: recognise it from the joints homed so far, or say why not
        (skip / an unknown-arm fault). Split out of check_so_far (2026-11-18, its complexity)."""
        # 2026-11-18 (review C6): not at all when the drive boards say this is a new arm — a first joint homed at
        # a known arm's spot by chance recognised THAT arm, and an Accept then overwrote its spots and boards. (A
        # known arm is still recognised from its first joint otherwise: the user's 2026-10-14 rule, so a false
        # stall of the first joint fails at once.)
        if self._new_by_boards:
            self._so_far_off = True
            return {"kind": "skip", "text": "the first joint(s) homed are not compared — learning a new arm (no "
                                            "known arm has these drive boards)"}
        # 2026-11-28: nor while the arm its boards name is still being learned — its 2nd homing was compared with the
        # OTHER, known arm joint by joint and FAILED at its first joint (a second arm's J3 vs the grey arm's). The end
        # judges it against its own spots (learning, or relearn when it homed differently), as for a new arm.
        if self._learning_by_boards is not None:
            label, homings = self._learning_by_boards
            self._so_far_off = True
            return {"kind": "skip", "text": f"the first joint(s) homed are not compared with other arms — {label}, "
                                            f"which its drive boards name, is still being learned ({homings}/"
                                            f"{KNOWN_AFTER}): judged when homing ends"}
        known = [a for a in self.table["arms"] if a.get("known")]
        closest = None
        for arm in known:
            _, compared, off, devs = compare(arm, latches, keys, self.counts, self.gears)
            if compared and not off:
                self._so_far_arm = arm["id"]
                return {"kind": "ok", "text": f"arm recognised from the joints homed so far: "
                                              f"{arm_label(arm)} — each joint homed from now on is checked at once"}
            if compared and (closest is None or max(abs(d) for _, d in off) < closest[0]):
                closest = (max(abs(d) for _, d in off), arm, off)
        self._so_far_off = True
        if closest is None:                 # still learning the first arm (or nothing comparable): the end check
            return {"kind": "skip"}
        if self.table.get("learn_next") or self._new_by_boards:
            because = ("no known arm has these drive boards" if self._new_by_boards
                       else "requested: 'learn a new arm on the next homing'")
            return {"kind": "skip", "text": f"the first joint(s) homed match none of the known arms — "
                                            f"learning a new arm ({because})"}
        # 2026-10-14 (user): no longer "another arm?" — a joint that false-stalled first (J1 could not turn in a
        # folded pose) made every later joint unchecked and the sequence went on to the gripper on wrong references
        _, arm, off = closest
        why = (f"homed where no known arm's {', '.join(f'J{i + 1}' for i, _ in off)} homes (closest: "
               f"{arm_label(arm)}, {', '.join(f'J{i + 1} {d:+.2f} deg' for i, d in off)}) — a false stall (could it "
               f"move from where it was? the arm touching itself or something?), or a different arm. Move the arm "
               f"to its park pose and home again; a different arm: System Info > 'Arms (homing)' > 'Learn a new arm "
               f"on the next homing'")
        return {"kind": "fault", "unknown": True, "off": off, "reason": f"it {why}",
                "text": f"FAILED: {', '.join(f'J{i + 1}' for i, _ in off)} — it {why}"}

    def check_so_far(self, latches: dict, j: int) -> dict:
        """Mid-homing (2026-10-14, user: "check each joint at once"): joint `j` just homed; `latches` = every arm joint
        homed so far. The arm is recognised as soon as one KNOWN arm has every joint homed so far at its usual spot;
        each joint homed after that must be at that arm's spot too, else {"kind": "fault"} — recorded like the final
        check's fault (last_failed + the history: 'Accept as new reference' works the same). When the first joints
        match no known arm (another arm?) nothing is judged before the end: the final check decides, as before. In
        memory on the RT thread (the save is queued)."""
        fresh, self._fresh = self._fresh, None
        if fresh is not None:
            self.table = fresh
        if self._boards_pending:
            self._boards_at_homing()
        relearn = self.relearn_joints()
        if j in relearn:
            return {"kind": "ok", "text": f"J{j + 1}: re-learned for {self.gripper} after a gripper swap — not compared"}
        latches = {i: v for i, v in latches.items() if i not in relearn}
        if self._so_far_off:
            return {"kind": "skip"}
        keys = {i: joint_key(i, self.gripper_dependent, self.gripper) for i in latches}
        if self._so_far_arm is None:
            return self._recognise_so_far(latches, keys)
        arm = next((a for a in self.table["arms"] if a["id"] == self._so_far_arm), None)
        if arm is None:
            return {"kind": "skip"}
        _, _, off, devs = compare(arm, {j: latches[j]}, keys, self.counts, self.gears)
        if not off:
            note, self._board_note = self._board_note, None
            return {"kind": "ok", "text": note} if note else {"kind": "ok"}
        verdict = {"kind": "fault", "arm": arm["id"], "off": off, "devs": devs, "keys": keys}
        apply(self.table, verdict, latches, self.gripper, time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), {},
              self.prefix)
        if self._thread is not None:
            self._q.put(("save", table_text(self.table)))     # review D8: text, not a deep copy
        d = off[0][1]
        # 2026-11-16 (user: "pause and ask"): the controller asks instead of failing — this text is the question's why
        why = (f"it homed {d:+.2f} deg from where arm {arm_label(arm)} always homes — checked as soon as it homed: a "
               f"false stall (could it move? something in the way?), a skipped belt or a slipping coupling — or a "
               f"deliberate change (the gripper re-fitted, a belt or a drive replaced).")
        verdict["reason"] = why
        verdict["text"] = f"J{j + 1} — {why}"
        return verdict

    def accept_question(self) -> str:
        """Homing's question answered 'accept' (2026-11-16): the joints of the fault check_so_far just recorded take this
        homing's spot as their reference (accept_last); the save is queued. In memory on the RT thread."""
        line = accept_last(self.table, self.gears, self.gripper_dependent, self.counts)
        if self._thread is not None:
            self._q.put(("save", table_text(self.table)))     # review D8: text, not a deep copy
        return line

    def judge_and_learn(self, latches: dict, stats: dict | None = None, utc: str | None = None) -> dict:
        """Called on the real-time thread when the homing sequence is complete: judge, fold in (with homing's own stats
        for the history), queue the save. Returns the verdict with its log line under "text"."""
        fresh, self._fresh = self._fresh, None
        if fresh is not None:
            self.table = fresh
        ensure_uids(self.table, self.prefix)
        utc = utc or time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
        relearn = self.relearn_joints() & set(latches)
        swapped = {j: latches[j] for j in relearn}           # judged without them, stored after (mark_relearn)
        latches = {j: v for j, v in latches.items() if j not in relearn}
        verdict = judge(self.table, latches, self.gripper, self.gears, self.gripper_dependent, self.counts)
        verdict = self._by_boards_verdict(verdict, latches)
        learn = bool(self.table.pop("learn_next", False)) or self._new_by_boards
        unknown = self._unknown_at_end(latches) if verdict["kind"] == "new" and not learn else None
        if unknown is not None:
            # 2026-10-14 (user): a new arm only on request — here no known arm matches and none was requested
            if self._thread is not None:
                self._q.put(("save", table_text(self.table)))     # review D8: text, not a deep copy
            return unknown
        apply(self.table, verdict, latches, self.gripper, utc, stats, self.prefix)
        verdict["text"] = describe(self.table, verdict)
        arm = next((a for a in self.table["arms"] if a["id"] == verdict.get("arm")), None)
        if swapped and arm is not None and verdict["kind"] != "fault":
            for j, v in sorted(swapped.items()):
                arm["joints"][joint_key(j, self.gripper_dependent, self.gripper)] = [int(v)]
            self.table.pop("relearn", None)
            verdict["text"] += (f" — {', '.join(f'J{j + 1}' for j in sorted(swapped))} re-learned for {self.gripper} "
                                f"after a gripper swap")
        stored = self._store_boards(verdict)
        if stored:
            verdict["text"] += f" — {stored}"
        if self._thread is not None:
            self._q.put(("save", table_text(self.table)))     # review D8: text, not a deep copy
        return verdict

    # ---- mastering (2026-11-28, robotics/mastering.py, TODO/mastering_plan.md) ---------------------------------------
    def mastered_offset(self, j: int, file_offset: float, per_tool) -> tuple:
        """Joint j's home offset for this homing — asked on the real-time thread when its reference is set (once per
        joint): this arm's mastered value for the arm its drive boards name (the arm is resolved once per homing), or
        the file's. `per_tool` = robotics.mastering.per_tool_joints of the active config (J5 / J6 keyed per tool).
        -> (offset rad, the note for the reference's log line; '' when nothing is mastered)."""
        from robotics import mastering as ms
        fresh, self._fresh_mastering = self._fresh_mastering, None
        if fresh is not None:
            self.mastering = fresh
        arm_now = self._mastering_arm
        if arm_now is None:
            table = self._fresh if self._fresh is not None else self.table      # the re-read table, if it is in
            rec = recognise_boards(table, self.boards, self.calibrations)
            arm = next((a for a in table["arms"] if a["id"] == rec["arm"]), None) if rec["kind"] == "known" else None
            arm_now = ((str(arm["uid"]), arm_label(arm)) if arm is not None and arm.get("uid")
                       else ("", "the drive boards name no known arm"))
            self._mastering_arm = arm_now
        uid, label = arm_now
        key = joint_key(j, per_tool, self.gripper)
        offset, where = ms.offset_for(self.mastering, uid or None, key, file_offset)
        saved = ms.mastered(self.mastering, uid, key) if uid else None
        if saved is None:                   # "file" (offset_for says "mastered" / "refused" only with a saved value)
            if not uid and self.mastering.get("arms"):
                return offset, f"the file's value ({label}: no mastering)"
            return offset, ""
        if where == "mastered":
            return offset, (f"mastered for {label} ({math.degrees(offset - file_offset):+.3f} deg vs the file, saved "
                            f"{saved.get('utc', '?')})")
        if where == "refused":
            logger.warning("J%d: %s's mastered home offset %.4f rad is more than %g deg from the file's %.4f rad now "
                           "(the file changed since?) — the file's value is used; master %s again",
                           j + 1, label, saved["home_offset"], ms.MAX_CORRECTION_DEG, file_offset, key)
            return offset, f"the file's value: {label}'s mastered value refused (see the warning)"
        return offset, ""

    # ---- the drives' board ids (2026-11-16) ------------------------------------------------------------------------
    def set_boards(self, boards: dict, calibrations: dict) -> dict:
        """RTI's start: the arm joints' board ids {j: hex text | None} and calibration ids {j: int | None}. Recognises
        the arm (recognise_boards) and sets the start's warnings; returns the recognition (its "text" for the log)."""
        self.boards, self.calibrations = dict(boards), dict(calibrations)
        self.by_boards = recognise_boards(self.table, self.boards, self.calibrations)
        self._set_drive_warnings()
        return self.by_boards

    def set_base_warnings(self, warnings) -> None:
        """RTI's other start-up warnings (the Kt check): config_warnings = these + the drive changes."""
        self.base_warnings = tuple(warnings)
        self._set_drive_warnings()

    def _set_drive_warnings(self) -> None:
        drive = tuple(sorted({f"J{j + 1}:DRIVE_CHANGED_WARNING" for j, _, _, _ in self.by_boards.get("changed", [])}))
        self.config_warnings = self.base_warnings + drive

    def _boards_at_homing(self) -> None:
        """A homing's first check (the table re-read): recognise the arm by its boards again — a KNOWN arm is then
        checked joint by joint from its first joint (an off joint asks); an arm with these boards that is still being
        learned is judged at the end (2026-11-28); no arm with these boards (and every arm's boards stored) = this
        homing learns a new arm."""
        self._boards_pending = False
        self.by_boards = recognise_boards(self.table, self.boards, self.calibrations)
        self._set_drive_warnings()
        kind, arm_id = self.by_boards["kind"], self.by_boards["arm"]
        arm = next((a for a in self.table["arms"] if a["id"] == arm_id), None)
        if kind == "known" and arm is not None and arm.get("known"):
            self._so_far_arm = arm_id
            self._board_note = f"{self.by_boards['text']} — each joint homed is checked at once, the first one too"
        elif kind == "known" and arm is not None:
            self._learning_by_boards = (arm_label(arm), int(arm.get("homings", 0)))
        elif kind == "new":
            self._new_by_boards = True

    def _store_boards(self, verdict: dict) -> str:
        """After a homing that recognised (or learned) an arm by where its joints homed: store its drives' boards when
        it has none yet, or when the boards recognised THIS arm with a drive changed. Returns what was done ('' =
        nothing). Never when the boards named another arm (said in the log instead)."""
        if verdict.get("kind") not in ("known", "learning", "relearn", "new") or not self.boards \
                or any(b is None for b in self.boards.values()):
            return ""
        arm = next((a for a in self.table["arms"] if a["id"] == verdict.get("arm")), None)
        if arm is None:
            return ""
        named = self.by_boards.get("arm")
        if named is not None and named != arm["id"]:
            other = next((a for a in self.table["arms"] if a["id"] == named), None)
            return (f"its drive boards belong to arm {arm_label(other) if other else named}: not stored (drives moved "
                    f"between arms?)")
        boards = {f"J{j + 1}": b for j, b in sorted(self.boards.items())}
        cals = {f"J{j + 1}": int(c) for j, c in sorted(self.calibrations.items()) if c is not None}
        if arm.get("boards") == boards and (arm.get("calibrations") or {}) == cals:
            return ""
        first = not arm.get("boards")
        arm["boards"], arm["calibrations"] = boards, cals
        self.by_boards = recognise_boards(self.table, self.boards, self.calibrations)
        self._set_drive_warnings()
        return "its drive boards stored" if first else "its changed drive stored"

    def _unknown_at_end(self, latches: dict) -> dict | None:
        """The end check's verdict when no known arm matches and no new arm was requested: FAILED, each joint off the
        closest known arm named (the table is not changed). None when there is no known arm, or the closest one has no
        joint off (too few joints compared to call it that arm): learned as before."""
        keys = {i: joint_key(i, self.gripper_dependent, self.gripper) for i in latches}
        best: tuple | None = None
        for arm in (a for a in self.table["arms"] if a.get("known")):
            agree, _, off, _ = compare(arm, latches, keys, self.counts, self.gears)
            if best is None or agree > best[0]:
                best = (agree, arm, off)
        if best is None or not best[2]:
            return None
        _, arm, off = best
        why = (f"no known arm matches (closest: {arm_label(arm)}, "
               f"{', '.join(f'J{i + 1} {d:+.2f} deg' for i, d in off)}) — false stalls, or a different arm: System "
               f"Info > 'Arms (homing)' > 'Learn a new arm on the next homing'")
        return {"kind": "fault", "unknown": True, "arm": arm["id"], "off": off,
                "reasons": {i: f"it homed {d:+.2f} deg from where the closest known arm's J{i + 1} homes — {why}"
                            for i, d in off}, "text": f"FAILED: {why}"}

    def check_approach(self, j: int, arrival: int, toward: int) -> dict:
        """<approach> (2026-10-14, user: J3's approach stopped 7 deg short, against the arm's own base, and homing went
        on): where joint j's approach stopped (motor ticks; `toward` = +1 / -1, the side its endstop is on) against the
        known arms' latch for it — it must not stop SHORT (something in the way): with APPROACH_MIN homings that
        recorded it, not more than APPROACH_TOL_DEG short of the spot it stops at on that arm (the history's median
        offset); before that, not more than APPROACH_TOL_DEG short of the latch (a pressed approach stops ~3 deg BEYOND
        it). Stopping beyond is left to the joint's own arm check (a skipped belt, a deliberate change: recorded there for
        'Accept as new reference'). {"kind": "ok" | "skip" | "fault", "reason", "text"}."""
        fresh, self._fresh = self._fresh, None
        if fresh is not None:
            self.table = fresh
        key = joint_key(j, self.gripper_dependent, self.gripper)
        known = [a for a in self.table["arms"] if a.get("known") and a["joints"].get(key)]
        if not known or self.table.get("learn_next"):      # nothing to compare / a new arm is being learned
            return {"kind": "skip"}
        best: tuple | None = None
        for arm in known:
            centre = circular_centre(arm["joints"][key], self.counts[j])
            spot = approach_spot(arm, key)
            d = off_deg(arrival - (spot or 0), centre, self.counts[j], self.gears[j]) * (1 if toward >= 0 else -1)
            ok, miss = d >= -APPROACH_TOL_DEG, -d
            if ok:
                return {"kind": "ok"}
            if best is None or miss < best[0]:
                best = (miss, d, arm, spot)
        if best is None:
            return {"kind": "skip"}
        _, d, arm, spot = best
        where = ("short of where it always stops" if spot is not None else "short of where its endstop always is")
        why = (f"its controlled approach stopped {abs(d):.1f} deg {where} on arm {arm_label(arm)} — something in the "
               f"way (the arm against itself or its base?), or the joint could not carry the arm there. Move the arm to "
               f"its park pose and home again; a different arm: System Info > 'Arms (homing)' > 'Learn a new arm on the "
               f"next homing'")
        return {"kind": "fault", "reason": f"{why}", "text": f"FAILED: J{j + 1} — {why}"}

    def _run(self) -> None:
        from utility.incident_dump import _leave_the_rt_core
        _leave_the_rt_core()
        while True:
            what, table = self._q.get()
            try:
                if what == "load":
                    self._fresh = load_table(self.path)
                    if self.mastering_path:
                        self._fresh_mastering = _load_mastering(self.mastering_path)
                elif what == "save":
                    save_text(self.path, table)            # the text table_text made on the RT thread (review D8)
            except Exception as exc:                       # never take homing down over a file
                logger.warning("arm table %s failed: %s", what, exc)
