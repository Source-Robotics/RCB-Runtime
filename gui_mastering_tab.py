"""The dashboard's Mastering tab (2026-11-28; TODO/mastering_plan.md, robotics/mastering.py).

Each joint's home offset measured on THIS arm against its calibration screw, saved per arm (the user, 2026-11-20:
"mastering the arm", its own tab; on a homed arm; each joint dragged by hand in gravity compensation onto its screw;
applied after every homing). The tab:
  - says which arm is connected (by its drives' board ids, robotics/homing_arms.recognise_boards — the arm table's ID
    keys the store), the tool, whether the arm is homed, the mode and gravity compensation;
  - per joint: its screw angle, LIVE its reading minus the screw angle (only a pinned joint means anything), its
    readings since its last save (how many, over how many homings, the mean error, the spread), what a Save would store,
    and the value saved for this arm (or the file's);
  - Read: the ticked joints averaged over 1 s (each must be still: the screw in) — a reading per joint, kept in the
    store with the homing it belongs to (the arm table's last homing time); several readings over a few homings show
    how well the joint repeats (api_tests/65's repeatability session, in the tab);
  - Save (asks first): the mean of each ticked joint's readings since its last save becomes this arm's home offset —
    refused more than robotics/mastering.MAX_CORRECTION_DEG from the file's value; Discard readings; Back to the file's
    value (asks first).
Nothing here moves the arm or needs control. Every edit re-reads the store first (another page may have written it).

RTI applies the saved values when a homing starts (the arm its drive boards name) and publishes the offsets each joint
homed with in shared memory (rti['home_offset_used']); until an RTI with that runs, every homing uses the robot / gripper
XML's values and the tab says so — a reading is then judged against the file's value.
"""
from __future__ import annotations

import asyncio
import math
import os
import time

import robotics.homing_arms as ha
import robotics.mastering as ms
import utility.display_time as dt

HELP = ("Each joint has a calibration screw that pins it at a known angle. Homed and pinned there, it should read that "
        "angle; what it reads instead is how far its home offset is off on this arm. Mastering measures that per arm "
        "and keeps the arm's own value. Home the arm, drag a joint by hand (gravity compensation) until its screw goes "
        "in, tick it and press Read. Readings over two or three homings (screws out, home, screws in, Read) show how "
        "well the joint repeats; Save stores their mean for this arm. A joint that still moves a little on its screw "
        "(play in the hole: J2 has shown ~1.5°): Read it once pushed each way, as often one way as the other — the mean "
        "is the middle. J1-J4 are the arm's own; J5 and J6 depend on the tool fitted (J6's screw fits only with the "
        "bare Flange).")


def _get(seg, key):
    """A shared-memory field read with .get (a dashboard started before the field existed has none)."""
    return seg.get(key) if isinstance(seg, dict) else None


def arm_now(shared_data, table: dict, joint_num: int) -> dict:
    """The connected arm by its drives' board ids: {"arm": the table's entry or None, "text"}."""
    motor = getattr(shared_data, "motor", None)
    ids = _get(motor, "motor_board_id")
    if ids is None:
        return {"arm": None, "text": "the drives' board ids are not in shared memory (an older RTI)"}
    cal = _get(motor, "motor_calibration_id")
    boards = {j: ha.board_text(int(ids[j])) for j in range(joint_num)}
    cals = {j: (int(cal[j]) or None) if cal is not None else None for j in range(joint_num)}
    rec = ha.recognise_boards(table, boards, cals)
    arm = next((a for a in table["arms"] if a["id"] == rec["arm"]), None) if rec["kind"] == "known" else None
    if arm is not None and not arm.get("uid"):
        arm = None
    return {"arm": arm, "text": rec["text"]}


def offsets_used(shared_data, file_offsets) -> tuple[list, bool]:
    """(the home offset each joint homed with, rad; True when RTI published them — it applies mastering). An RTI
    without the field homes with the file's values. All zeros = not written by RTI: any process creates a missing
    segment (data/shared_data._attach_or_create), so a dashboard restarted beside an older RTI finds one of zeros; RTI
    writes the file's values at its start."""
    used = _get(getattr(shared_data, "rti", None), "home_offset_used")
    if used is None or not any(float(used[j]) != 0.0 for j in range(len(file_offsets))):
        return [float(v) for v in file_offsets], False
    return [float(used[j]) for j in range(len(file_offsets))], True


def _deg(v, fmt="+.3f"):
    return "—" if v is None else f"{format(v, fmt)}°"


def joint_rows(store: dict, uid: str | None, keys, screws, file_offsets, live_err) -> list[dict]:
    """One row per joint with a screw."""
    rows = []
    for j, key in enumerate(keys):
        if screws[j] is None:
            continue
        p = ms.proposal(store, uid, key, file_offsets[j]) if uid else None
        sm = p["summary"] if p else None
        saved = ms.mastered(store, uid, key) if uid else None
        if p is None or sm is None:
            new = "—"
        elif p["ok"]:
            new = f"{math.degrees(p['offset']):.3f}° ({p['vs_file_deg']:+.3f}° vs file)"
        else:
            new = f"refused: {p['vs_file_deg']:+.2f}° vs file"
        rows.append({
            "joint": f"J{j + 1}", "key": key, "screw": f"{math.degrees(screws[j]):g}°",
            "live": _deg(live_err[j]),
            "readings": "—" if sm is None else f"{sm['n']} over {sm['homings']} homing(s)",
            "error": "—" if sm is None else _deg(sm["error_deg"]),
            "spread": "—" if sm is None else _deg(sm["spread_deg"], ".3f"),
            "new": new,
            "saved": (f"{math.degrees(saved['home_offset']):.3f}° ({dt.fmt_utc_text(saved['utc'], '%Y-%m-%d %H:%M')})"
                      if saved else f"file: {math.degrees(file_offsets[j]):.3f}°")})
    return rows


def history_rows(store: dict, uid: str | None) -> list[dict]:
    """The arm's saves and resets, newest first."""
    arm = store["arms"].get(uid) if uid else None
    out = []
    for k, h in enumerate(reversed((arm or {}).get("history", []))):
        new, prev = h.get("home_offset"), h.get("previous")
        out.append({"n": k, "utc": dt.fmt_utc_text(h["utc"]), "key": h["key"],
                    "value": "back to the file's value" if new is None else f"{math.degrees(new):.3f}°",
                    "previous": "file's value" if prev is None else f"{math.degrees(prev):.3f}°",
                    "from": (f"{h['readings']} reading(s), {h['homings']} homing(s), spread {h['spread_deg']:.3f}°"
                             if "readings" in h else "")})
    return out


def add_mastering_tab(shared_data, cfg: dict, joint_num: int, is_visible, path=None, arms_path=None,
                      clock=time.time):
    """The tab. Returns its handles (refresh, read, save, discard, forget, the widgets) for the net."""
    from nicegui import ui

    from gui_page_lifecycle import Guarded
    from project_paths import TEMP_DATA_DIR
    path = str(path or os.path.join(str(TEMP_DATA_DIR), "mastering.json"))
    arms_path = str(arms_path or os.path.join(str(TEMP_DATA_DIR), "homing_arms.json"))
    per_tool = ms.per_tool_joints(cfg, joint_num)
    gripper = str(cfg.get("gripper_name") or "")
    screws = ms.screw_angles_rad(cfg, joint_num)
    file_offsets = [float(cfg["home_offset"][j]) for j in range(joint_num)]
    keys = [ms.joint_key(j, per_tool, gripper) for j in range(joint_num)]
    with_screw = [j for j in range(joint_num) if screws[j] is not None]
    state = {"store": ms.load_store(path), "mtime": None, "table": ha.empty_table(), "arms_mtime": None,
             "busy": False}

    def mtime(p):
        try:
            return os.stat(p).st_mtime_ns
        except OSError:
            return None

    def reload(force=False):
        m = mtime(path)
        if force or m != state["mtime"]:
            state["store"], state["mtime"] = ms.load_store(path), m
        m = mtime(arms_path)
        if force or m != state["arms_mtime"]:
            state["table"], state["arms_mtime"] = ha.load_table(arms_path), m

    def utc_now():
        return time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(clock()))

    # ---- the layout --------------------------------------------------------------------------------------------------
    ui.label("Mastering").classes("text-sm font-semibold text-gray-600 uppercase tracking-wide")
    ui.label(HELP).classes("text-xs text-gray-500 mb-2")
    arm_lbl = ui.label("").classes("text-sm")
    robot_lbl = ui.label("").classes("text-sm")
    applied_lbl = ui.label("").classes("text-xs text-gray-600 mb-2")
    with ui.row().classes("items-center gap-3"):
        ui.label("Joints:").classes("text-sm")
        ticks = {j: ui.checkbox(f"J{j + 1}") for j in with_screw}
    with ui.row().classes("items-center gap-2"):
        read_btn = ui.button("Read the ticked joints", icon="my_location").props("color=primary size=sm")
        save_btn = ui.button("Save…", icon="save").props("size=sm")
        discard_btn = ui.button("Discard readings", icon="delete_sweep").props("outline size=sm")
        forget_btn = ui.button("Back to the file's value…", icon="undo").props("outline size=sm")
    result_lbl = ui.label("").classes("text-sm whitespace-pre-line")
    columns = [{"name": "joint", "label": "Joint", "field": "joint", "align": "left"},
               {"name": "screw", "label": "Screw", "field": "screw"},
               {"name": "live", "label": "Live: reading − screw", "field": "live"},
               {"name": "readings", "label": "Readings since the last save", "field": "readings"},
               {"name": "error", "label": "Mean error", "field": "error"},
               {"name": "spread", "label": "Spread", "field": "spread"},
               {"name": "new", "label": "Save would store", "field": "new", "align": "left"},
               {"name": "saved", "label": "This arm's value", "field": "saved", "align": "left"}]
    table_el = ui.table(columns=columns, rows=[], row_key="key").classes("w-full").props("dense flat")
    with ui.expansion("Saves and resets of this arm").classes("w-full"):
        hist_el = ui.table(columns=[{"name": "utc", "label": "When", "field": "utc", "align": "left"},
                                    {"name": "key", "label": "Joint", "field": "key", "align": "left"},
                                    {"name": "value", "label": "Home offset", "field": "value"},
                                    {"name": "previous", "label": "Before", "field": "previous"},
                                    {"name": "from", "label": "From", "field": "from", "align": "left"}],
                           rows=[], row_key="n").classes("w-full").props("dense flat")

    def say(text, level="info"):
        result_lbl.set_text(text)
        result_lbl.classes(replace="text-sm whitespace-pre-line " + {"error": "text-red-700", "ok": "text-green-800"}
                           .get(level, "text-gray-800"))

    def ticked():
        return [j for j, cb in ticks.items() if cb.value]

    def connected():
        """(arm entry or None, why not)."""
        now = arm_now(shared_data, state["table"], joint_num)
        if now["arm"] is None:
            return None, (f"No known arm: {now['text']}. Home it (System Info > Arms (homing) learns it) — mastering is "
                          f"kept per arm.")
        return now["arm"], ""

    def homed():
        hs = getattr(shared_data, "homed_state", None)
        return hs is not None and hs.get() == "HOMED"

    def robot_mode():
        rm = getattr(shared_data, "robot_mode", None)
        return rm.get() if rm is not None else "?"

    def positions():
        return [float(v) for v in shared_data.joint["joint_position"][:joint_num]]

    # ---- the actions ---------------------------------------------------------------------------------------------------
    async def read(joints=None):
        joints = ticked() if joints is None else list(joints)
        if state["busy"]:
            return
        if not joints:
            say("Tick the joints that are pinned on their screws first.", "error")
            return
        reload(force=True)
        arm, why = connected()
        if arm is None:
            say(why, "error")
            return
        if not homed() or robot_mode() == "HOMING":
            say("Home the arm first: a reading means something only on a homed arm.", "error")
            return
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
        mean, p2p = ms.average(samples, joints)
        moving = [j for j in joints if p2p[j] > ms.STILL_DEG]
        if moving:
            say("Not recorded: " + ", ".join(f"J{j + 1} moved {p2p[j]:.3f}°" for j in moving)
                + f" during the 1 s reading (at most {ms.STILL_DEG:g}°) — is the screw in?", "error")
            return
        used, _ = offsets_used(shared_data, file_offsets)
        grav = _get(getattr(shared_data, "rti", None), "gravity_comp_enabled")
        grav_on = grav is not None and float(grav[0]) >= 0.5
        utc, mode = utc_now(), robot_mode()
        readings = [ms.make_reading(keys[j], mean[j], screws[j], used[j], mode, grav_on, utc, arm.get("last_utc"))
                    for j in joints]
        reload(force=True)                                    # another page may have written meanwhile
        ms.add_readings(state["store"], arm["uid"], ha.arm_label(arm), readings)
        ms.save_store(path, state["store"])
        state["mtime"] = mtime(path)
        lines = []
        for j, r in zip(joints, readings):
            sm = ms.summary(ms.pending(state["store"], arm["uid"], keys[j]))
            lines.append(f"J{j + 1}: reads {r['reading_deg']:.3f}°, screw {r['screw_deg']:g}° → error "
                         f"{r['error_deg']:+.3f}°; so far {sm['n']} reading(s) over {sm['homings']} homing(s), "
                         f"spread {sm['spread_deg']:.3f}°")
        say("\n".join(lines), "ok")
        refresh()

    def save_now(joints):
        """Save the joints' proposals (the dialog's Save); returns the lines said."""
        reload(force=True)
        arm, why = connected()
        if arm is None:
            say(why, "error")
            return []
        lines, failed = [], False
        for j in joints:
            try:
                lines.append(ms.save_joint(state["store"], arm["uid"], ha.arm_label(arm), keys[j], file_offsets[j],
                                           utc_now()))
            except ValueError as exc:
                lines.append(f"NOT saved — {exc}")
                failed = True
        ms.save_store(path, state["store"])
        state["mtime"] = mtime(path)
        say("\n".join(lines) + "\nUsed from the next homing.", "error" if failed else "ok")
        refresh()
        return lines

    async def save():
        joints = ticked()
        reload(force=True)
        arm, why = connected()
        if arm is None or not joints:
            say(why or "Tick the joints to save first.", "error")
            return
        props = {j: ms.proposal(state["store"], arm["uid"], keys[j], file_offsets[j]) for j in joints}
        with ui.dialog() as dlg, ui.card().classes("max-w-2xl"):
            ui.label(f"Save these home offsets for {ha.arm_label(arm)}?").classes("text-lg font-bold")
            for j, p in props.items():
                sm = p["summary"]
                if p["ok"]:
                    ui.label(f"{keys[j]}: {math.degrees(p['offset']):.3f}° ({p['vs_file_deg']:+.3f}° vs the file's "
                             f"{math.degrees(file_offsets[j]):.3f}°) — {sm['n']} reading(s) over {sm['homings']} "
                             f"homing(s), spread {sm['spread_deg']:.3f}°").classes("text-sm")
                else:
                    ui.label(f"{keys[j]}: not saved — {p['why']}").classes("text-sm text-red-700")
            ui.label("Used from the next homing of this arm; Read again after it — a pinned joint should then read its "
                     "screw angle within its spread.").classes("text-xs text-gray-600 mt-2")
            with ui.row().classes("gap-2 justify-end w-full mt-2"):
                ui.button("Cancel", on_click=lambda: dlg.submit(False)).props("outline")
                ui.button("Save", on_click=lambda: dlg.submit(True)).props("color=primary")
        if await dlg:
            save_now(joints)                    # a refused joint is said again ("NOT saved — ...") and not stored

    def discard(joints=None):
        joints = ticked() if joints is None else list(joints)
        reload(force=True)
        arm, why = connected()
        if arm is None:
            say(why, "error")
            return
        n = sum(ms.discard(state["store"], arm["uid"], keys[j]) for j in joints)
        ms.save_store(path, state["store"])
        state["mtime"] = mtime(path)
        say(f"{n} reading(s) discarded.", "ok")
        refresh()

    def forget_now(joints):
        reload(force=True)
        arm, why = connected()
        if arm is None:
            say(why, "error")
            return
        lines = [ms.forget(state["store"], arm["uid"], keys[j], utc_now()) for j in joints]
        ms.save_store(path, state["store"])
        state["mtime"] = mtime(path)
        say("\n".join(lines) + "\nUsed from the next homing.", "ok")
        refresh()

    async def forget():
        joints = ticked()
        if not joints:
            say("Tick the joints first.", "error")
            return
        with ui.dialog() as dlg, ui.card():
            ui.label(f"Back to the file's value for {', '.join(keys[j] for j in joints)}?").classes("text-lg font-bold")
            ui.label("Their saved values are removed for this arm (the history keeps them); from the next homing they "
                     "home with the robot / gripper XML's values.").classes("text-sm")
            with ui.row().classes("gap-2 justify-end w-full mt-2"):
                ui.button("Cancel", on_click=lambda: dlg.submit(False)).props("outline")
                ui.button("Back to the file's value", on_click=lambda: dlg.submit(True)).props("color=warning")
        if await dlg:
            forget_now(joints)

    read_btn.on_click(read)
    save_btn.on_click(save)
    discard_btn.on_click(lambda: discard())
    forget_btn.on_click(forget)

    # ---- the refresh -------------------------------------------------------------------------------------------------
    def refresh():
        reload()
        arm, why = connected()
        uid = arm["uid"] if arm else None
        arm_lbl.set_text((f"Arm: {ha.arm_label(arm)} (by its drive boards)" if arm else why)
                         + f" · tool: {gripper or 'none'}")
        rti = getattr(shared_data, "rti", None)
        grav = _get(rti, "gravity_comp_enabled")
        hs = getattr(shared_data, "homed_state", None)
        robot_lbl.set_text(f"{hs.get() if hs is not None else '?'} · {robot_mode()}"
                           + (f" · gravity compensation {'on' if float(grav[0]) >= 0.5 else 'off'}"
                              if grav is not None else ""))
        used, by_rti = offsets_used(shared_data, file_offsets)
        if by_rti:
            off = [f"J{j + 1}" for j in with_screw if abs(used[j] - file_offsets[j]) > 1e-9]
            applied_lbl.set_text("The last homing used this arm's saved values for " + ", ".join(off)
                                 if off else "The last homing used the file's values for every joint.")
        else:
            applied_lbl.set_text("This RTI does not apply mastering yet (an RTI update is pending): every homing uses "
                                 "the robot / gripper XML's values. Readings are judged against them; saved values are "
                                 "kept for it.")
        q = positions()
        live = [None if screws[j] is None else ms.wrap_deg(math.degrees(q[j] - screws[j])) for j in range(joint_num)]
        table_el.rows = joint_rows(state["store"], uid, keys, screws, file_offsets, live)
        table_el.update()
        hist_el.rows = history_rows(state["store"], uid)
        hist_el.update()
        busy = state["busy"]
        for b in (save_btn, discard_btn, forget_btn):
            b.set_enabled(arm is not None and not busy)
        read_btn.set_enabled(arm is not None and not busy and homed())

    guarded = Guarded(refresh, "Mastering tab refresh")
    ui.timer(0.5, lambda: guarded() if is_visible() else None)
    return {"refresh": refresh, "read": read, "save_now": save_now, "discard": discard, "forget_now": forget_now,
            "ticks": ticks, "table": table_el, "history": hist_el, "result": result_lbl, "arm": arm_lbl,
            "robot": robot_lbl, "applied": applied_lbl, "buttons": (read_btn, save_btn, discard_btn, forget_btn),
            "state": state, "keys": keys}
