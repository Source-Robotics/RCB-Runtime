"""The Mastering tab's STOP SURVEY section (2026-11-29; robotics/stop_survey.py).

Where each joint's mechanical stops are on THIS arm, read by hand: pick a joint and an end, push the joint onto its
stop in gravity compensation, Read (the joint averaged over 1 s, still within robotics/stop_survey.STILL_DEG). The
readings are kept per arm (temp_data/stop_survey.json) and shown against the robot XML's soft and hard limits, for this
arm and for every arm surveyed — from which ONE set of limits per robot model is decided (the user, 2026-11-29).

TEMPORARY (the user: removed from the dashboard once the limits are decided). All of it: this file,
robotics/stop_survey.py, dummy_test_scripts/test_stop_survey.py and the call in nicegui_test.py's Mastering panel.

  - THE WALL: while a joint WITH a mechanical stop is picked (the section open, the tab on screen, IDLE) its freedrive
    wall is kept off (suspend_joint_wall, renewed every WALL_RENEW_S; RTI puts it back 5 s after the last one, and on
    leaving IDLE) — the wall stands at the soft limit, before the stop. One wall at a time (RTI's rule): a joint ticked
    for a FACE reading in the tab above owns the wall, and the survey switches itself off (`face_ticked`). Each
    suspend_joint_wall claims control, so a joint left picked SURVEY_IDLE_S without a Read is switched off.
  - A joint WITHOUT a stop (PAR6 J6, homed on a Hall sensor) keeps its wall: with it off the robot stops with
    HARD_LIMIT just past its hard limit (utility/safety_monitor.py). It is read where its cable starts to pull.
  - What the monitor still does there: a live SOFT_LIMIT_WARNING (expected), and BEYOND_ENDSTOP more than
    <endstop_tolerance_deg> past the XML's hard limit — that one clears the homing; the live line says where it is.
  - A reading on the wrong side (the joint nearer to its other end's hard limit) is refused; a stop's readings add up
    (mean and spread), "Discard its last reading" takes the newest one out.
  - Each stop is shown with the arm's home offset NOW (robotics/mastering.offset_for), so readings from before a joint
    was mastered again stay right (robotics/stop_survey.stop_rad).
Nothing here moves the arm; only the wall needs control.
"""
from __future__ import annotations

import asyncio
import math
import os
import time

import robotics.homing_arms as ha
import robotics.mastering as ms
import robotics.stop_survey as ss
import utility.display_time as dt
from gui_mastering_tab import arm_now, offsets_used

HELP = ("Temporary, for deciding the joint limits: where this arm's joints really stop. Home the arm (and master it "
        "first: only a mastered joint reads its true angle). Pick a joint and an end — that joint's freedrive wall "
        "goes off — push the joint by hand onto its stop, hold it there firmly and Read. Read each stop about 3 times "
        "(lift off, push again). J6 has no stop: read where its cable starts to pull. A soft-limit warning at a stop "
        "is expected. With J5 or J6, the stop belongs to the tool that is fitted.")
WALL_RENEW_S = 1.0          # the picked joint's wall kept off: suspend_joint_wall again this often (RTI's timeout: 5 s)
WALL_RETRY_S = 5.0          # ... after a refusal (shown in the section, never toasted)
SURVEY_IDLE_S = 300.0       # a joint left picked this long without a Read is switched off: its wall back on, and the
#                             dashboard stops holding control (each suspend_joint_wall claims it)
END_NAME = {"-": "− end", "+": "+ end"}


def _get(seg, key):
    """A shared-memory field read with .get (a dashboard started before the field existed has none)."""
    return seg.get(key) if isinstance(seg, dict) else None


def _deg(rad) -> str:
    return "—" if rad is None else f"{math.degrees(rad):.2f}°"


def has_endstop(cfg: dict, joint_num: int) -> list[bool]:
    """True for a joint with a mechanical stop: every joint that does not home to a Hall sensor (PAR6 J6 does)."""
    hall = cfg.get("has_hall_sensor")
    out = []
    for j in range(joint_num):
        h = float(hall[j]) if hall is not None and j < len(hall) else 0.0
        out.append(not (h == h and int(h) != 0))                    # NaN (missing) = no Hall sensor
    return out


def limits(cfg: dict, joint_num: int) -> dict:
    """The robot XML's limits (rad): {"soft": {"-": [...], "+": [...]}, "hard": {"-": [...], "+": [...]}}."""
    def col(name):
        return [float(cfg[name][j]) for j in range(joint_num)]
    return {"soft": {"-": col("software_joint_limit_negative"), "+": col("software_joint_limit_positive")},
            "hard": {"-": col("joint_limit_negative"), "+": col("joint_limit_positive")}}


def survey_rows(store: dict, uid: str | None, keys, lim: dict, offsets, endstop) -> list[dict]:
    """THIS ARM, one row per joint end: the model's soft and hard limit, the arm's stop (the mean of its readings, with
    the home offset now), how far the stop lies beyond the soft limit (today's real margin) and beyond the model's
    hard limit, and — at the end an endstop joint homes at — its homing reference next to the hand reading."""
    rows = []
    for j, key in enumerate(keys):
        for end in ss.ENDS:
            soft, hard = lim["soft"][end][j], lim["hard"][end][j]
            sm = ss.summary(ss.kept(store, uid, key, end), offsets[j])
            row = {"id": f"{key}{end}", "joint": f"J{j + 1}", "end": END_NAME[end], "soft": _deg(soft),
                   "hard": _deg(hard), "stop": "—", "readings": "—", "to_soft": "—", "vs_hard": "—", "homing": ""}
            if sm is not None:
                d_soft = ss.outside_deg(sm["stop"], end, soft)
                d_hard = ss.outside_deg(sm["stop"], end, hard)
                row["stop"] = _deg(sm["stop"])
                row["readings"] = f"{sm['n']}, spread {sm['spread_deg']:.2f}°"
                row["to_soft"] = f"{d_soft:.2f}°" if d_soft >= 0 else f"{-d_soft:.2f}° INSIDE the soft limit"
                row["vs_hard"] = f"{d_hard:.2f}° beyond it" if d_hard >= 0 else f"{-d_hard:.2f}° before it"
            if endstop[j] and end == ss.homing_end(offsets[j], lim["hard"]["-"][j], lim["hard"]["+"][j]):
                row["homing"] = f"homes at {_deg(offsets[j])}"
                if sm is not None:
                    row["homing"] += f" (by hand {ss.outside_deg(sm['stop'], end, offsets[j]):+.2f}°)"
            rows.append(row)
    return rows


def all_arms_rows(store: dict, keys, lim: dict, offset_of) -> list[dict]:
    """EVERY ARM surveyed, one row per joint end that has a reading on some arm: each arm's stop (and how many
    readings), the innermost one and the spread between the arms. offset_of(uid, j) -> that arm's home offset now."""
    rows = []
    for j, key in enumerate(keys):
        for end in ss.ENDS:
            c = ss.compare(store, key, end, lambda uid, j=j: offset_of(uid, j))
            if not c["arms"]:
                continue
            rows.append({"id": f"{key}{end}", "joint": f"J{j + 1}", "end": END_NAME[end],
                         "arms": " · ".join(f"{a['name']} {_deg(a['summary']['stop'])} ({a['summary']['n']})"
                                            for a in c["arms"]),
                         "innermost": _deg(c["innermost"]), "between": f"{c['spread_deg']:.2f}°",
                         "hard": _deg(lim["hard"][end][j]), "soft": _deg(lim["soft"][end][j])})
    return rows


def live_text(j: int, end: str, q: float, lim: dict, endstop: bool, endstop_tol_deg: float) -> str:
    """The picked joint now, against its limits at the picked end."""
    soft, hard = lim["soft"][end][j], lim["hard"][end][j]
    d_soft, d_hard = ss.outside_deg(q, end, soft), ss.outside_deg(q, end, hard)
    text = (f"J{j + 1} now {math.degrees(q):.2f}° · soft limit {_deg(soft)} "
            f"({abs(d_soft):.2f}° {'past' if d_soft >= 0 else 'inside'} it) · model's hard limit {_deg(hard)} "
            f"({abs(d_hard):.2f}° {'past' if d_hard >= 0 else 'before'} it)")
    if endstop:
        trip = hard + math.radians(endstop_tol_deg) * (-1.0 if end == "-" else 1.0)
        text += f" · BEYOND_ENDSTOP error (homing lost) at {_deg(trip)}"
    return text


def add_stop_survey(shared_data, cfg: dict, joint_num: int, is_visible, path=None, arms_path=None,
                    mastering_path=None, clock=time.time, exec_fn=None, monotonic=time.monotonic, face_ticked=None):
    """The section (a closed expansion; call it inside the Mastering tab's panel). exec_fn(fn, label): the dashboard's
    command sender (fn(robot) runs on its thread) — only for the picked joint's wall; None = no wall control.
    face_ticked(): True while a joint is ticked for a face reading in the Mastering tab (it owns the one wall that can
    be off). Returns its handles (refresh, read, discard, keep_wall, the widgets, the state) for the net."""
    from nicegui import ui

    from gui_page_lifecycle import Guarded
    from project_paths import TEMP_DATA_DIR
    path = str(path or os.path.join(str(TEMP_DATA_DIR), "stop_survey.json"))
    arms_path = str(arms_path or os.path.join(str(TEMP_DATA_DIR), "homing_arms.json"))
    mastering_path = str(mastering_path or os.path.join(str(TEMP_DATA_DIR), "mastering.json"))
    gripper = str(cfg.get("gripper_name") or "")
    keys = [ms.joint_key(j, ms.per_tool_joints(cfg, joint_num), gripper) for j in range(joint_num)]
    file_offsets = [float(cfg["home_offset"][j]) for j in range(joint_num)]
    lim = limits(cfg, joint_num)
    endstop = has_endstop(cfg, joint_num)
    endstop_tol = float((cfg.get("safety") or {}).get("endstop_tolerance_deg", 10.0))
    state = {"store": ss.load_store(path), "mtime": None, "table": ha.empty_table(), "arms_mtime": None,
             "mstore": ms.empty_store(), "m_mtime": None, "busy": False, "wall_joint": None, "wall_sent": None,
             "wall_error": None, "since": None, "note": ""}

    def mtime(p):
        try:
            return os.stat(p).st_mtime_ns
        except OSError:
            return None

    def reload(force=False):
        m = mtime(path)
        if force or m != state["mtime"]:
            state["store"], state["mtime"] = ss.load_store(path), m
        m = mtime(arms_path)
        if force or m != state["arms_mtime"]:
            state["table"], state["arms_mtime"] = ha.load_table(arms_path), m
        m = mtime(mastering_path)
        if force or m != state["m_mtime"]:
            state["mstore"], state["m_mtime"] = ms.load_store(mastering_path), m

    def utc_now():
        return time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(clock()))

    def offset_of(uid, j):
        """Joint j's home offset on that arm now (its mastered value, else the file's), rad."""
        return ms.offset_for(state["mstore"], uid, keys[j], file_offsets[j])[0]

    # ---- the layout --------------------------------------------------------------------------------------------------
    with ui.expansion("Stop survey: where this arm's joints stop (temporary, for deciding the joint limits)",
                      icon="straighten").classes("w-full mt-3") as box:
        ui.label(HELP).classes("text-xs text-gray-500 mb-2")
        with ui.row().classes("items-center gap-3"):
            joint_sel = ui.toggle({0: "Off", **{j + 1: f"J{j + 1}" for j in range(joint_num)}}, value=0).props(
                "dense size=sm")
            end_sel = ui.toggle(dict(END_NAME), value="-").props("dense size=sm")
            read_btn = ui.button("Read the stop", icon="my_location").props("color=primary size=sm")
            discard_btn = ui.button("Discard its last reading", icon="delete_sweep").props("outline size=sm")
        wall_lbl = ui.label("").classes("text-xs")
        live_lbl = ui.label("").classes("text-sm font-mono")
        result_lbl = ui.label("").classes("text-sm whitespace-pre-line")
        ui.label("This arm").classes("text-sm font-semibold mt-2")
        table_el = ui.table(columns=[{"name": "joint", "label": "Joint", "field": "joint", "align": "left"},
                                     {"name": "end", "label": "End", "field": "end", "align": "left"},
                                     {"name": "soft", "label": "Soft limit", "field": "soft"},
                                     {"name": "hard", "label": "Model's hard limit", "field": "hard"},
                                     {"name": "stop", "label": "This arm's stop", "field": "stop"},
                                     {"name": "readings", "label": "Readings", "field": "readings"},
                                     {"name": "to_soft", "label": "Stop beyond the soft limit", "field": "to_soft"},
                                     {"name": "vs_hard", "label": "Stop vs the model's hard limit", "field": "vs_hard"},
                                     {"name": "homing", "label": "Homing", "field": "homing", "align": "left"}],
                            rows=[], row_key="id").classes("w-full").props("dense flat")
        ui.label("Every arm surveyed (with this tool for J5 / J6)").classes("text-sm font-semibold mt-2")
        all_el = ui.table(columns=[{"name": "joint", "label": "Joint", "field": "joint", "align": "left"},
                                   {"name": "end", "label": "End", "field": "end", "align": "left"},
                                   {"name": "arms", "label": "Each arm's stop (readings)", "field": "arms",
                                    "align": "left"},
                                   {"name": "innermost", "label": "Innermost stop", "field": "innermost"},
                                   {"name": "between", "label": "Between the arms", "field": "between"},
                                   {"name": "hard", "label": "Model's hard limit", "field": "hard"},
                                   {"name": "soft", "label": "Soft limit", "field": "soft"}],
                          rows=[], row_key="id").classes("w-full").props("dense flat")
        ui.label("A stop is shown with the arm's home offset now; innermost = the stop that leaves the least "
                 "travel.").classes("text-xs text-gray-500")

    def say(text, level="info"):
        result_lbl.set_text(text)
        result_lbl.classes(replace="text-sm whitespace-pre-line " + {"error": "text-red-700", "ok": "text-green-800"}
                           .get(level, "text-gray-800"))

    def selected():
        """The picked joint (0-based), None when off."""
        try:
            v = int(joint_sel.value or 0)
        except (TypeError, ValueError):
            return None
        return v - 1 if 1 <= v <= joint_num else None

    def picked_end():
        return end_sel.value if end_sel.value in ss.ENDS else "-"

    def connected():
        """(arm entry or None, why not)."""
        now = arm_now(shared_data, state["table"], joint_num)
        if now["arm"] is None:
            return None, (f"No known arm: {now['text']}. Home it (System Info > Arms (homing) learns it) — the survey "
                          f"is kept per arm.")
        return now["arm"], ""

    def homed():
        hs = getattr(shared_data, "homed_state", None)
        return hs is not None and hs.get() == "HOMED"

    def robot_mode():
        rm = getattr(shared_data, "robot_mode", None)
        return rm.get() if rm is not None else "?"

    def positions():
        return [float(v) for v in shared_data.joint["joint_position"][:joint_num]]

    def write_store():
        ss.save_store(path, state["store"])
        state["mtime"] = mtime(path)

    # ---- the actions -------------------------------------------------------------------------------------------------
    async def read():
        j, end = selected(), picked_end()
        if state["busy"]:
            return
        if j is None:
            say("Pick a joint first.", "error")
            return
        reload(force=True)
        arm, why = connected()
        if arm is None:
            say(why, "error")
            return
        if not homed() or robot_mode() == "HOMING":
            say("Home the arm first: a reading means something only on a homed arm.", "error")
            return
        state["since"] = None                   # a Read restarts SURVEY_IDLE_S (keep_wall starts it again)
        state["busy"] = True
        read_btn.disable()
        try:
            samples = []
            for _ in range(ms.SAMPLES):
                samples.append(positions())
                await asyncio.sleep(ms.SAMPLE_S)
        finally:
            state["busy"] = False
            read_btn.enable()
        mean, p2p = ms.average(samples, [j])
        if p2p[j] > ss.STILL_DEG:
            say(f"Not recorded: J{j + 1} moved {p2p[j]:.3f}° during the 1 s reading (at most {ss.STILL_DEG:g}°) — hold "
                f"it still on its stop.", "error")
            return
        if ss.wrong_end(mean[j], end, lim["hard"]["-"][j], lim["hard"]["+"][j]):
            other = "+" if end == "-" else "-"
            say(f"Not recorded: J{j + 1} reads {math.degrees(mean[j]):.2f}°, nearer to its {END_NAME[other]} "
                f"({_deg(lim['hard'][other][j])}) than to its {END_NAME[end]} ({_deg(lim['hard'][end][j])}) — is the "
                f"end picked right?", "error")
            return
        used, _ = offsets_used(shared_data, file_offsets)
        grav = _get(getattr(shared_data, "rti", None), "gravity_comp_enabled")
        grav_on = grav is not None and float(grav[0]) >= 0.5
        reading = ss.make_reading(keys[j], end, mean[j], used[j], robot_mode(), grav_on, utc_now(),
                                  arm.get("last_utc"))
        reload(force=True)                                    # another page may have written meanwhile
        ss.add_reading(state["store"], arm["uid"], ha.arm_label(arm), reading)
        write_store()
        sm = ss.summary(ss.kept(state["store"], arm["uid"], keys[j], end), offset_of(arm["uid"], j))
        say(f"J{j + 1} {END_NAME[end]}: reads {reading['reading_deg']:.2f}° — {sm['n']} reading(s) of this stop, mean "
            f"{_deg(sm['stop'])}, spread {sm['spread_deg']:.2f}°.", "ok")
        refresh()

    def discard():
        j, end = selected(), picked_end()
        if j is None:
            say("Pick a joint first.", "error")
            return
        reload(force=True)
        arm, why = connected()
        if arm is None:
            say(why, "error")
            return
        r = ss.discard_last(state["store"], arm["uid"], keys[j], end)
        if r is None:
            say(f"J{j + 1} {END_NAME[end]}: no reading to discard.", "error")
            return
        write_store()
        say(f"J{j + 1} {END_NAME[end]}: the reading of {dt.fmt_utc_text(r.get('utc'), '%H:%M:%S')} "
            f"({r['reading_deg']:.2f}°) discarded.", "ok")
        refresh()

    # ---- the picked joint's freedrive wall ----------------------------------------------------------------------------
    def _suspend(n):
        def run(r):                         # the sender's thread; a refusal is shown in the section, never toasted
            try:
                r.suspend_joint_wall(n)
                state["wall_error"] = None
            except Exception as exc:        # noqa: BLE001 — CommandRejected, a lost connection: all shown
                state["wall_error"] = str(exc)
        return run

    def keep_wall():
        """The picked joint's wall off while the section is open, the tab on screen and the robot in IDLE: asked again
        every WALL_RENEW_S (WALL_RETRY_S after a refusal, at once for another joint); back on once that ends — RTI
        puts it back by itself on leaving IDLE and 5 s after the last ask (a closed page)."""
        if exec_fn is None:
            return
        j = selected()
        idle = robot_mode() == "IDLE"
        face = bool(face_ticked is not None and face_ticked())
        if j is not None and face:              # the face reading owns the one wall that can be off
            joint_sel.set_value(0)
            state["note"] = (f" J{j + 1} was switched off: a joint is ticked for a face reading above (one wall at a "
                             f"time).")
            j = None
        want = j is not None and endstop[j] and idle and is_visible() and bool(box.value)
        now = monotonic()
        if want and state["since"] is not None and now - state["since"] >= SURVEY_IDLE_S:
            joint_sel.set_value(0)              # left picked: the wall and control are not held for ever
            state["note"] = (f" J{j + 1} was switched off after {SURVEY_IDLE_S / 60:g} min without a reading (pick it "
                             f"to go on).")
            want = False
        if not want:
            state["since"] = None
        elif state["since"] is None:
            state["since"], state["note"] = now, ""
        if want:
            wait = WALL_RENEW_S if state["wall_error"] is None else WALL_RETRY_S
            if state["wall_joint"] != j or state["wall_sent"] is None or now - state["wall_sent"] >= wait:
                state["wall_joint"], state["wall_sent"] = j, now
                exec_fn(_suspend(j + 1), "suspend_joint_wall")
        elif state["wall_joint"] is not None:
            state["wall_joint"], state["wall_sent"], state["wall_error"] = None, None, None
            if idle and not face:               # outside IDLE RTI has put it back; a face reading keeps its own off
                exec_fn(_suspend(0), "suspend_joint_wall")

    def wall_text():
        j = selected()
        if j is None:
            return "Pick a joint: its freedrive wall goes off while it is picked (in IDLE)." + state["note"], \
                "text-gray-600"
        if not endstop[j]:
            return (f"J{j + 1} has no mechanical stop: its freedrive wall stays on (with it off the robot stops with "
                    f"HARD_LIMIT just past its hard limit). Read where its cable starts to pull."), "text-gray-600"
        sus = _get(getattr(shared_data, "rti", None), "joint_wall_suspended")
        if sus is not None and int(float(sus[0])) == j + 1:
            return f"J{j + 1}'s freedrive wall: OFF while it is picked", "text-orange-800"
        if exec_fn is None:
            return f"J{j + 1}'s freedrive wall: on (this page cannot switch it off)", "text-gray-600"
        if state["wall_joint"] == j and state["wall_error"]:
            return f"J{j + 1}'s freedrive wall could not be switched off: {state['wall_error']}", "text-red-700"
        mode = robot_mode()
        if mode != "IDLE":
            return f"J{j + 1}'s freedrive wall: on — it goes off only in IDLE (the robot is in {mode})", "text-gray-600"
        return f"J{j + 1}'s freedrive wall: switching off…", "text-gray-600"

    read_btn.on_click(read)
    discard_btn.on_click(lambda: discard())

    # ---- the refresh -------------------------------------------------------------------------------------------------
    def refresh():
        reload()
        arm, _why = connected()
        uid = arm["uid"] if arm else None
        table_el.rows = survey_rows(state["store"], uid, keys, lim, [offset_of(uid, j) for j in range(joint_num)],
                                    endstop)
        table_el.update()
        all_el.rows = all_arms_rows(state["store"], keys, lim, offset_of)
        all_el.update()
        text, colour = wall_text()
        wall_lbl.set_text(text)
        wall_lbl.classes(replace="text-xs " + colour)
        j = selected()
        live_lbl.set_text("" if j is None else live_text(j, picked_end(), positions()[j], lim, endstop[j], endstop_tol))
        busy = state["busy"]
        read_btn.set_enabled(arm is not None and not busy and homed() and j is not None)
        discard_btn.set_enabled(arm is not None and not busy and j is not None)

    guarded = Guarded(refresh, "Stop survey refresh")
    guarded_wall = Guarded(keep_wall, "Stop survey wall")

    def tick():
        guarded_wall()                      # every tick, on screen or not: leaving the tab puts the wall back
        if is_visible() and box.value:
            guarded()

    ui.timer(0.5, tick)
    return {"refresh": refresh, "read": read, "discard": discard, "keep_wall": keep_wall, "joint": joint_sel,
            "end": end_sel, "box": box, "table": table_el, "all": all_el, "wall": wall_lbl, "live": live_lbl,
            "result": result_lbl, "buttons": (read_btn, discard_btn), "state": state, "keys": keys, "limits": lim}
