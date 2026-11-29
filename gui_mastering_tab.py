"""The dashboard's Mastering tab (2026-11-28; TODO/mastering_plan.md, robotics/mastering.py).

Each joint's home offset measured on THIS arm against its calibration screw, saved per arm (the user, 2026-11-20:
"mastering the arm", its own tab; on a homed arm; each joint dragged by hand in gravity compensation onto its screw;
applied after every homing). Two parts (the user, 2026-11-29: "what the offset values currently are per joint and if
they are our user values or default config values ... enter my own value ... too much crap here"):

  - HOME OFFSETS IN USE: per joint the value this arm homes with — "yours" (saved on this arm, or typed by hand) or
    "default" (the robot / gripper XML's), the difference to the default, when it was saved, and "from the next
    homing" while the last homing used another value (rti['home_offset_used']). Edit: type a value (deg, at most
    robotics/mastering.MAX_CORRECTION_DEG from the default — a typo of 10 deg would move the joint's limits by 10 deg);
    Default: back to the file's value (asks first). Save, Edit and Default APPLY at once in IDLE (apply_mastering:
    RTI re-sets the changed joints' references, each homed and still — the user, 2026-11-29: "applied once we press
    save ... at once in idle"); otherwise from the next homing.
  - MASTER A JOINT: tick the pinned joints, Read (the ticked joints averaged over 1 s, each still), Save (asks first),
    Discard. A reading REPLACES the joint's unsaved one and Save stores the latest (the user, 2026-11-29: one mastering
    run, saved as read); only readings from the arm's CURRENT homing are shown or used (the arm table's last_utc). Per
    joint: where it is pinned, LIVE its reading minus that angle (only within LIVE_NEAR_DEG of it — elsewhere it means
    nothing), its reading and what a Save would set.
  - J6 per tool (2026-11-29, robotics/mastering.references): pinned as the gripper XML's <arm_joint_mastering> says —
    its screw through the tool (Flange, vacuum, pneumatic), or the gripper's flat FACE pressed onto the arm surface J5
    homes against (every MSG: J6 at 180 deg). While a face joint is ticked (the tab on screen, IDLE) the tab keeps J5's
    freedrive wall off (suspend_joint_wall, renewed every WALL_RENEW_S; RTI puts it back 5 s after the last one) — the
    surface is ~19.5 deg past J5's soft limit, where its wall pushed back (the user: "J5 is fighting me") — and puts it
    back when J6 is unticked or the tab is left; a face reading needs J5 on its surface
    (robotics/mastering.FACE_ON_SURFACE_DEG). J6 is unticked by the tab after its Save and after FACE_IDLE_S without a
    Read (review 2026-11-29: each suspend_joint_wall claims control, so a page left on the tab with J6 ticked kept the
    dashboard holding control, and J5's wall off, for as long as it stayed open).
  - THE ORDER with a gripper (2026-11-29, found on Light Grey 1): J6 first, home, then J5 — homing turns J6 to its
    angle and THEN J5 homes against the gripper, so a new J6 value moves where J5 stops (order_note: said after a
    Save / Edit / Default of J6, in the face note and in HELP).
  - A saved value the homing REFUSES (more than MAX_CORRECTION_DEG from a default that changed since) is shown as not
    used, with the default as the value in use (offset_rows; review 2026-11-29: it was shown as "yours").
Nothing here moves the arm; only the wall needs control. Every edit re-reads the store first (another page may have
written it).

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

HELP = ("Mastering keeps this arm's own home offsets: the angle each joint's reference is set to when it homes. Arms "
        "are not built exactly alike, so the configuration's defaults can be a fraction of a degree off on one arm. "
        "To master a joint: home the arm, move the joint by hand (gravity compensation) until it is pinned — its "
        "calibration screw in, or with an MSG gripper J6 by the gripper's face — tick it, Read, Save. Reading a joint "
        "again replaces its reading. A joint with play on its screw: hold it in the middle of the play while it is "
        "read. Then check: screws out, home, screws in, Read — each joint should read its pinned angle within about "
        "0.2°. You can also type a value (Edit) or go back to the default. A new value is applied at once when the robot "
        "is in IDLE, else from the next homing. With a gripper on: J6 first, home, then J5.")
WALL_RENEW_S = 1.0          # J5's wall kept off: suspend_joint_wall again this often (RTI's timeout: 5 s)
WALL_RETRY_S = 5.0          # ... after a refusal (shown in the tab, never toasted)
FACE_IDLE_S = 300.0         # a face joint left ticked this long without a Read is unticked: J5's wall back on, and the
                            # dashboard stops holding control (each suspend_joint_wall claims it)
LIVE_NEAR_DEG = 5.0         # the live error is shown only this close to where the joint is pinned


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


def offset_rows(store: dict, uid: str | None, keys, file_offsets, from_tool, used=None) -> list[dict]:
    """HOME OFFSETS IN USE, one row per joint: its value on this arm (saved / typed = "yours", else the default) and
    where it comes from. `from_tool[j]`: the default is the gripper XML's (else the robot XML's). `used`: the offsets
    the last homing used (rti['home_offset_used']; None = not published) — a value that differs is "from the next
    homing". The value shown is the one a homing TAKES (mastering.offset_for): a saved value more than
    MAX_CORRECTION_DEG from the default now (the default changed since) is refused there, so the row shows the default
    and says the saved one is not used ("refused"; "yours" stays True — Default… removes it)."""
    rows = []
    for j, key in enumerate(keys):
        saved = ms.mastered(store, uid, key) if uid else None
        default = float(file_offsets[j])
        value, where = ms.offset_for(store, uid, key, default)
        refused = where == "refused"
        file_source = "default (" + ("gripper" if from_tool[j] else "robot") + " XML)"
        if saved and refused:
            mine = float(saved["home_offset"])
            source = file_source + " — yours not used"
            note = (f"your saved {math.degrees(mine):.3f}° is {ms.wrap_deg(math.degrees(mine - default)):+.2f}° from the "
                    f"default now, more than {ms.MAX_CORRECTION_DEG:g}° (the default changed?): master it again, Edit "
                    f"it, or go back to the default")
        elif saved:
            source = "yours, typed" if saved.get("typed") else "yours"
            note = (f"{ms.wrap_deg(math.degrees(value - default)):+.3f}° vs default {math.degrees(default):.3f}° · "
                    f"saved {dt.fmt_utc_text(saved.get('utc'), '%Y-%m-%d %H:%M')}")
        else:
            source = file_source
            note = ""
        if used is not None and abs(float(used[j]) - value) > 1e-7:
            note += (" · " if note else "") + f"from the next homing (the last one used {math.degrees(used[j]):.3f}°)"
        rows.append({"joint": f"J{j + 1}", "key": key, "value": f"{math.degrees(value):.3f}°", "source": source,
                     "note": note, "yours": saved is not None, "refused": refused})
    return rows


def master_rows(store: dict, uid: str | None, keys, screws, by, file_offsets, live_err, homed_at) -> list[dict]:
    """MASTER A JOINT, one row per joint that can be pinned: where, the live error (only near it), its reading from this
    homing and what a Save would set."""
    rows = []
    for j, key in enumerate(keys):
        if screws[j] is None:
            continue
        p = ms.proposal(store, uid, key, file_offsets[j], homed_at) if uid else None
        sm = p["summary"] if p else None
        if sm is None:
            reading, new = "—", "—"
        else:
            at = dt.fmt_utc_text(ms.pending(store, uid, key, homed_at)[0]["utc"], "%H:%M:%S")
            reading = f"{_deg(sm['error_deg'])} at {at}"
            new = (f"{math.degrees(p['offset']):.3f}° ({p['vs_file_deg']:+.3f}° vs default)" if p["ok"]
                   else f"refused: {p['vs_file_deg']:+.2f}° vs default")
        live = live_err[j]
        rows.append({"joint": f"J{j + 1}", "key": key,
                     "pinned": f"{by[j] if by is not None else 'screw'} {math.degrees(screws[j]):g}°",
                     "live": _deg(live) if live is not None and abs(live) <= LIVE_NEAR_DEG else "—",
                     "reading": reading, "new": new})
    return rows


def history_rows(store: dict, uid: str | None) -> list[dict]:
    """The arm's saves and resets, newest first."""
    arm = store["arms"].get(uid) if uid else None
    out = []
    for k, h in enumerate(reversed((arm or {}).get("history", []))):
        new, prev = h.get("home_offset"), h.get("previous")
        if h.get("typed"):
            src = "typed by hand"
        elif h.get("reading_utc"):
            src = f"the reading of {dt.fmt_utc_text(h['reading_utc'])}"
        elif "readings" in h:
            src = f"{h['readings']} reading(s), {h['homings']} homing(s), spread {h['spread_deg']:.3f}°"
        else:
            src = ""
        out.append({"n": k, "utc": dt.fmt_utc_text(h["utc"]), "key": h["key"],
                    "value": "back to the default" if new is None else f"{math.degrees(new):.3f}°",
                    "previous": "the default" if prev is None else f"{math.degrees(prev):.3f}°", "from": src})
    return out


def tool_notes(refs, per_tool, press, gripper: str) -> list[str]:
    """What the tab says about the tool-dependent joints' references (robotics/mastering.references)."""
    notes = []
    for j, r in enumerate(refs):
        if r is None and per_tool[j]:
            notes.append(f"J{j + 1}: not mastered with {gripper or 'this tool'} yet — its XML does not say how J{j + 1} "
                         f"is pinned (<arm_joint_mastering>): its screw does not fit through every tool, and the face "
                         f"angle of this one is not known yet.")
        elif r is not None and r["by"] == "face":
            pj = f"J{press + 1}"
            notes.append(f"J{j + 1} with {gripper or 'this tool'}: by the gripper's face, at {math.degrees(r['rad']):g}°. "
                         f"Tick J{j + 1} — {pj}'s freedrive wall goes off while it is ticked — then press the gripper's "
                         f"flat face onto the arm surface {pj} homes against until it lies flat (J{j + 1} turns with it), "
                         f"keep it pressed and Read (reading again replaces it). {pj} shows a soft-limit warning there: "
                         f"expected. Master J{j + 1} before {pj}: {pj} homes against the gripper after J{j + 1} has "
                         f"turned it.")
    return notes


def order_note(j: int, press, per_tool) -> str:
    """What to do after joint j's home offset changed, '' when nothing: the joint that homes against the tool (`press`,
    PAR6 J5) must be read again when a joint that turns the tool (stored per tool: PAR6 J6) got a new value — homing
    turns J6 to its angle and THEN J5 homes against the gripper (2026-11-29, Light Grey 1: J6's 2.75 deg correction
    moved J5's stop 0.6 deg, and J5 read +0.44 deg at its screw)."""
    if press is None or j == press or not per_tool[j]:
        return ""
    return (f"J{press + 1} homes against the gripper after J{j + 1} has turned it: home once more, then read J{press + 1} "
            f"on its screw again.")


def add_mastering_tab(shared_data, cfg: dict, joint_num: int, is_visible, path=None, arms_path=None,
                      clock=time.time, exec_fn=None, monotonic=time.monotonic):
    """The tab. exec_fn(fn, label): the dashboard's command sender (fn(robot) runs on its thread) — only for J5's wall
    during a face reading; None = no wall control. Returns its handles (refresh, read, save_now, discard, edit_now,
    default_now, keep_wall, the widgets, the rows) for the net."""
    from nicegui import ui

    from gui_page_lifecycle import Guarded
    from project_paths import TEMP_DATA_DIR
    path = str(path or os.path.join(str(TEMP_DATA_DIR), "mastering.json"))
    arms_path = str(arms_path or os.path.join(str(TEMP_DATA_DIR), "homing_arms.json"))
    per_tool = ms.per_tool_joints(cfg, joint_num)
    gripper = str(cfg.get("gripper_name") or "")
    press = ms.press_joint(cfg)
    refs = ms.references(cfg, joint_num)
    if press is None:                       # a face reading needs a joint that homes against the tool
        refs = [None if r is not None and r["by"] == "face" else r for r in refs]
    screws = [None if r is None else r["rad"] for r in refs]
    by = [None if r is None else r["by"] for r in refs]
    face = [j for j in range(joint_num) if by[j] == "face"]
    file_offsets = [float(cfg["home_offset"][j]) for j in range(joint_num)]
    from_tool = [j in {int(x) for x in (cfg.get("gripper_home_offset_joints") or [])} for j in range(joint_num)]
    keys = [ms.joint_key(j, per_tool, gripper) for j in range(joint_num)]
    with_screw = [j for j in range(joint_num) if screws[j] is not None]
    state = {"store": ms.load_store(path), "mtime": None, "table": ha.empty_table(), "arms_mtime": None,
             "busy": False, "wall_on": False, "wall_sent": None, "wall_error": None, "offsets": [], "applied": "",
             "face_since": None, "wall_note": ""}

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
    applied_lbl = ui.label("").classes("text-xs text-orange-800")
    result_lbl = ui.label("").classes("text-sm whitespace-pre-line")
    now_lbl = ui.label("").classes("text-sm text-gray-800")

    with ui.row().classes("items-center gap-3 mt-3"):
        ui.label("Home offsets in use").classes("text-sm font-semibold")
        apply_btn = ui.button("Apply now", icon="published_with_changes", on_click=lambda: (apply_now(), refresh())
                              ).props("outline dense size=sm")
    cells = {}
    with ui.grid(columns=5).classes("items-center gap-x-4 gap-y-1"):
        for head in ("Joint", "Home offset", "Whose", "", ""):
            ui.label(head).classes("text-xs font-semibold text-gray-600")
        for j in range(joint_num):
            cells[j] = {"joint": ui.label(f"J{j + 1}").classes("text-sm"),
                        "value": ui.label("").classes("text-sm font-mono"),
                        "source": ui.label("").classes("text-sm"),
                        "note": ui.label("").classes("text-xs text-gray-600")}
            with ui.row().classes("gap-1"):
                cells[j]["edit"] = ui.button("Edit…", on_click=lambda j=j: edit(j)).props("flat dense size=sm")
                cells[j]["default"] = ui.button("Default…", on_click=lambda j=j: to_default(j)).props(
                    "flat dense size=sm color=warning")

    ui.label("Master a joint").classes("text-sm font-semibold mt-3")
    with ui.row().classes("items-center gap-3"):
        ticks = {j: ui.checkbox(f"J{j + 1}" + (" (face)" if by[j] == "face" else "")) for j in with_screw}
    for note in tool_notes(refs, per_tool, press, gripper):
        ui.label(note).classes("text-xs text-gray-700")
    wall_lbl = ui.label("").classes("text-xs")
    wall_lbl.set_visibility(bool(face))
    with ui.row().classes("items-center gap-2"):
        read_btn = ui.button("Read the ticked joints", icon="my_location").props("color=primary size=sm")
        save_btn = ui.button("Save…", icon="save").props("size=sm")
        discard_btn = ui.button("Discard reading", icon="delete_sweep").props("outline size=sm")
    columns = [{"name": "joint", "label": "Joint", "field": "joint", "align": "left"},
               {"name": "pinned", "label": "Pinned at", "field": "pinned"},
               {"name": "live", "label": "Live", "field": "live"},
               {"name": "reading", "label": "Reading (this homing)", "field": "reading"},
               {"name": "new", "label": "Save would set", "field": "new", "align": "left"}]
    table_el = ui.table(columns=columns, rows=[], row_key="key").classes("w-full").props("dense flat")
    ui.label(f"Live = the joint's angle minus where it is pinned, shown within {LIVE_NEAR_DEG:g}° of it.").classes(
        "text-xs text-gray-500")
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

    def write_store():
        ms.save_store(path, state["store"])
        state["mtime"] = mtime(path)

    # ---- the actions: master a joint ---------------------------------------------------------------------------------
    async def read(joints=None):
        joints = ticked() if joints is None else list(joints)
        if state["busy"]:
            return
        if not joints:
            say("Tick the joints that are pinned first.", "error")
            return
        reload(force=True)
        arm, why = connected()
        if arm is None:
            say(why, "error")
            return
        if not homed() or robot_mode() == "HOMING":
            say("Home the arm first: a reading means something only on a homed arm.", "error")
            return
        if any(by[j] == "face" for j in joints):
            state["face_since"] = None          # a Read restarts FACE_IDLE_S (keep_wall starts it again)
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
                + f" during the 1 s reading (at most {ms.STILL_DEG:g}°) — is it pinned?", "error")
            return
        used, _ = offsets_used(shared_data, file_offsets)
        by_face = [j for j in joints if by[j] == "face"]
        if by_face:
            # The face lies on J5's homing surface only with J5 on it: J5 reads its home offset there.
            off = math.degrees(mean[press] - used[press])
            if abs(off) > ms.FACE_ON_SURFACE_DEG:
                say(f"Not recorded: {', '.join(f'J{j + 1}' for j in by_face)} is read by the gripper's face, but "
                    f"J{press + 1} reads {math.degrees(mean[press]):.1f}°, {off:+.1f}° from its homing surface "
                    f"({math.degrees(used[press]):.1f}°; at most {ms.FACE_ON_SURFACE_DEG:g}°) — press the face onto "
                    f"that surface.", "error")
                return
        grav = _get(getattr(shared_data, "rti", None), "gravity_comp_enabled")
        grav_on = grav is not None and float(grav[0]) >= 0.5
        utc, mode = utc_now(), robot_mode()
        readings = [ms.make_reading(keys[j], mean[j], screws[j], used[j], mode, grav_on, utc, arm.get("last_utc"),
                                    by=by[j]) for j in joints]
        reload(force=True)                                    # another page may have written meanwhile
        ms.add_readings(state["store"], arm["uid"], ha.arm_label(arm), readings)
        write_store()
        lines = [f"J{j + 1}: reads {r['reading_deg']:.3f}°, {by[j]} {r['screw_deg']:g}° → error {r['error_deg']:+.3f}°"
                 for j, r in zip(joints, readings)]
        say("\n".join(lines) + "\nSave stores these readings; reading a joint again replaces its reading.", "ok")
        refresh()

    def save_now(joints):
        """Save the joints' readings from this homing (the dialog's Save); returns the lines said."""
        reload(force=True)
        arm, why = connected()
        if arm is None:
            say(why, "error")
            return []
        lines, failed, stored = [], False, []
        for j in joints:
            try:
                lines.append(ms.save_joint(state["store"], arm["uid"], ha.arm_label(arm), keys[j], file_offsets[j],
                                           utc_now(), homed_at=arm.get("last_utc")))
                stored.append(j)
            except ValueError as exc:
                lines.append(f"NOT saved — {exc}")
                failed = True
        write_store()
        lines += [n for n in dict.fromkeys(order_note(j, press, per_tool) for j in stored) if n]
        say("\n".join(lines), "error" if failed else "ok")
        if stored:
            apply_now()
        done = [j for j in stored if by[j] == "face" and j in ticks and ticks[j].value]
        if done and exec_fn is not None:        # its reading is saved: J5's wall back on, control no longer held
            for j in done:
                ticks[j].set_value(False)
            state["wall_note"] = (f" — {', '.join(f'J{j + 1}' for j in done)} unticked after its Save (tick it to read "
                                  f"it again)")
            keep_wall()                         # the wall back now, not at the next timer tick
        refresh()
        return lines

    async def save():
        joints = ticked()
        reload(force=True)
        arm, why = connected()
        if arm is None or not joints:
            say(why or "Tick the joints to save first.", "error")
            return
        homing = arm.get("last_utc")
        props = {j: ms.proposal(state["store"], arm["uid"], keys[j], file_offsets[j], homing) for j in joints}
        with ui.dialog() as dlg, ui.card().classes("max-w-2xl"):
            ui.label(f"Save these home offsets for {ha.arm_label(arm)}?").classes("text-lg font-bold")
            for j, p in props.items():
                if p["ok"]:
                    at = dt.fmt_utc_text(ms.pending(state["store"], arm["uid"], keys[j], homing)[0]["utc"], "%H:%M:%S")
                    ui.label(f"J{j + 1}: {math.degrees(p['offset']):.3f}° ({p['vs_file_deg']:+.3f}° vs the default "
                             f"{math.degrees(file_offsets[j]):.3f}°) — from the reading at {at}").classes("text-sm")
                else:
                    ui.label(f"J{j + 1}: not saved — {p['why']}").classes("text-sm text-red-700")
            ui.label("Applied at once when the robot is in IDLE (each changed joint homed and still), else from the next "
                     "homing. Check it with a homing: screws out, home, pin, Read — the joint should read its pinned "
                     "angle within about 0.2°.").classes("text-xs text-gray-600 mt-2")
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
        write_store()
        say(f"{n} reading(s) discarded.", "ok")       # earlier homings' unsaved ones too
        refresh()

    # ---- the actions: home offsets in use ----------------------------------------------------------------------------
    def edit_now(j, value_deg):
        """Store a typed home offset (deg) for joint j on this arm. -> (ok, text)."""
        reload(force=True)
        arm, why = connected()
        if arm is None:
            say(why, "error")
            return False, why
        try:
            v = float(value_deg)
        except (TypeError, ValueError):
            text = f"Not saved — J{j + 1}: not a number ({value_deg!r})"
            say(text, "error")
            return False, text
        try:
            line = ms.set_offset(state["store"], arm["uid"], ha.arm_label(arm), keys[j], file_offsets[j],
                                 math.radians(v), utc_now())
        except ValueError as exc:                  # NaN, or more than MAX_CORRECTION_DEG from the default
            text = f"Not saved — {exc}"
            say(text, "error")
            return False, text
        write_store()
        line = "\n".join(x for x in (line, order_note(j, press, per_tool)) if x)
        say(line, "ok")
        apply_now()
        refresh()
        return True, line

    async def edit(j):
        reload(force=True)
        arm, why = connected()
        if arm is None:
            say(why, "error")
            return
        saved = ms.mastered(state["store"], arm["uid"], keys[j])
        current = math.degrees(float(saved["home_offset"]) if saved else file_offsets[j])
        default = math.degrees(file_offsets[j])
        with ui.dialog() as dlg, ui.card().classes("max-w-lg"):
            ui.label(f"J{j + 1}'s home offset on {ha.arm_label(arm)}").classes("text-lg font-bold")
            ui.label(f"The angle J{j + 1}'s reference is set to when it homes. The default is {default:.3f}°; a value "
                     f"at most {ms.MAX_CORRECTION_DEG:g}° from it. Applied at once in IDLE, else from the next "
                     f"homing.").classes("text-sm")
            num = ui.number("Home offset (°)", value=round(current, 3), format="%.3f", step=0.01).classes("w-48")
            diff = ui.label("").classes("text-sm")

            def show(_=None):
                try:
                    d = ms.wrap_deg(float(num.value) - default)
                    diff.set_text(f"{d:+.3f}° vs the default"
                                  + ("" if abs(d) <= ms.MAX_CORRECTION_DEG else f" — more than {ms.MAX_CORRECTION_DEG:g}°"))
                except (TypeError, ValueError):
                    diff.set_text("not a number")
            num.on_value_change(show)
            show()
            with ui.row().classes("gap-2 justify-end w-full mt-2"):
                ui.button("Cancel", on_click=lambda: dlg.submit(None)).props("outline")
                ui.button("Save", on_click=lambda: dlg.submit(num.value)).props("color=primary")
        value = await dlg
        if value is not None:
            edit_now(j, value)

    def default_now(j):
        reload(force=True)
        arm, why = connected()
        if arm is None:
            say(why, "error")
            return
        line = ms.forget(state["store"], arm["uid"], keys[j], utc_now())
        write_store()
        if "nothing saved" not in line:         # a value was removed: the same reminder as after a Save
            line = "\n".join(x for x in (line, order_note(j, press, per_tool)) if x)
        say(line, "ok")
        apply_now()
        refresh()

    async def to_default(j):
        with ui.dialog() as dlg, ui.card():
            ui.label(f"J{j + 1} back to the default {math.degrees(file_offsets[j]):.3f}°?").classes("text-lg font-bold")
            ui.label("Its value on this arm is removed (the history keeps it); the configuration's value is applied at "
                     "once in IDLE, else from the next homing.").classes("text-sm")
            with ui.row().classes("gap-2 justify-end w-full mt-2"):
                ui.button("Cancel", on_click=lambda: dlg.submit(False)).props("outline")
                ui.button("Back to the default", on_click=lambda: dlg.submit(True)).props("color=warning")
        if await dlg:
            default_now(j)

    def apply_now():
        """The saved values at once (apply_mastering: RTI re-sets the changed joints' references, IDLE only, each
        homed and still — the user, 2026-11-29); outside IDLE, or refused, they wait for the next homing. The outcome
        is shown under the result line (the sender's thread writes it)."""
        if exec_fn is None:
            state["applied"] = "Used from the next homing (this page cannot apply it now)."
            return
        mode = robot_mode()
        if mode != "IDLE":
            state["applied"] = f"Used from the next homing: applied at once only in IDLE (the robot is in {mode})."
            return
        state["applied"] = "Applying it now…"

        def run(r):                         # the sender's thread; the outcome shown in the tab, never toasted
            try:
                res = r.apply_mastering() or {}
                ch = res.get("changed") or {}
                state["applied"] = ("Applied now: " + ", ".join(
                    f"{k} {math.degrees(v[1]):.3f}° ({math.degrees(v[1] - v[0]):+.3f}°)" for k, v in ch.items())
                    if ch else "Already in use: no joint's home offset changed.")
            except Exception as exc:        # noqa: BLE001 — CommandRejected, a lost connection: all shown
                state["applied"] = f"Not applied now — {exc} — used from the next homing."
        exec_fn(run, "apply_mastering")

    # ---- J5's freedrive wall during a face reading -------------------------------------------------------------------
    def _suspend(n):
        def run(r):                         # the sender's thread; a refusal is shown in the tab, never toasted
            try:
                r.suspend_joint_wall(n)
                state["wall_error"] = None
            except Exception as exc:        # noqa: BLE001 — CommandRejected, a lost connection: all shown
                state["wall_error"] = str(exc)
        return run

    def keep_wall():
        """J5's wall off while a face joint is ticked, the tab is on screen and the robot is in IDLE: asked again every
        WALL_RENEW_S (WALL_RETRY_S after a refusal); back on once that ends — RTI puts it back by itself on leaving
        IDLE and 5 s after the last ask (a closed page)."""
        if exec_fn is None or not face:
            return
        idle = robot_mode() == "IDLE"
        want = is_visible() and idle and any(ticks[j].value for j in face)
        now = monotonic()
        if want and state["face_since"] is not None and now - state["face_since"] >= FACE_IDLE_S:
            left = [j for j in face if ticks[j].value]          # left ticked: the wall and control are not held for ever
            for j in left:
                ticks[j].set_value(False)
            state["wall_note"] = (f" — {', '.join(f'J{j + 1}' for j in left)} unticked after {FACE_IDLE_S / 60:g} min "
                                  f"without a reading (tick it to go on)")
            want = False
        if not want:
            state["face_since"] = None
        elif state["face_since"] is None:
            state["face_since"], state["wall_note"] = now, ""
        if want:
            wait = WALL_RENEW_S if state["wall_error"] is None else WALL_RETRY_S
            if state["wall_sent"] is None or now - state["wall_sent"] >= wait:
                state["wall_sent"], state["wall_on"] = now, True
                exec_fn(_suspend(press + 1), "suspend_joint_wall")
        elif state["wall_on"]:
            state["wall_on"], state["wall_sent"], state["wall_error"] = False, None, None
            if idle:                        # outside IDLE RTI has put it back already (and refuses the command)
                exec_fn(_suspend(0), "suspend_joint_wall")

    def wall_text():
        pj = f"J{press + 1}" if press is not None else "J5"
        sus = _get(getattr(shared_data, "rti", None), "joint_wall_suspended")
        off = sus is not None and press is not None and int(float(sus[0])) == press + 1
        if off:
            return f"{pj}'s freedrive wall: OFF while J{face[0] + 1} is ticked (face reading)", "text-orange-800"
        if exec_fn is None:
            return f"{pj}'s freedrive wall: on (this page cannot switch it off)", "text-gray-600"
        if state["wall_on"] and state["wall_error"]:
            return f"{pj}'s freedrive wall could not be switched off: {state['wall_error']}", "text-red-700"
        if state["wall_on"]:
            return f"{pj}'s freedrive wall: switching off…", "text-gray-600"
        return (f"{pj}'s freedrive wall: on (ticking J{face[0] + 1} switches it off, in IDLE)" + state["wall_note"],
                "text-gray-600")

    read_btn.on_click(read)
    save_btn.on_click(save)
    discard_btn.on_click(lambda: discard())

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
        applied_lbl.set_text("" if by_rti else
                             "This RTI does not apply mastering yet (an RTI update is pending): every homing uses the "
                             "robot / gripper XML's values. Readings are judged against them; saved values are kept "
                             "for it.")
        rows = offset_rows(state["store"], uid, keys, file_offsets, from_tool, used if by_rti else None)
        state["offsets"] = rows
        for j, row in enumerate(rows):
            c = cells[j]
            c["value"].set_text(row["value"])
            c["source"].set_text(row["source"])
            c["source"].classes(replace="text-sm " + ("text-red-700 font-semibold" if row["refused"] else
                                                      "text-green-800 font-semibold" if row["yours"] else
                                                      "text-gray-600"))
            c["note"].classes(replace="text-xs " + ("text-red-700" if row["refused"] else "text-gray-600"))
            c["note"].set_text(row["note"])
            c["edit"].set_enabled(arm is not None)
            c["default"].set_enabled(arm is not None and row["yours"])
        apply_btn.set_enabled(arm is not None and by_rti and any("from the next homing" in r["note"] for r in rows))
        q = positions()
        live = [None if screws[j] is None else ms.wrap_deg(math.degrees(q[j] - screws[j])) for j in range(joint_num)]
        table_el.rows = master_rows(state["store"], uid, keys, screws, by, file_offsets, live,
                                    arm.get("last_utc") if arm else None)
        table_el.update()
        if face:
            text, colour = wall_text()
            wall_lbl.set_text(text)
            wall_lbl.classes(replace="text-xs " + colour)
        now_lbl.set_text(state["applied"])
        hist_el.rows = history_rows(state["store"], uid)
        hist_el.update()
        busy = state["busy"]
        for b in (save_btn, discard_btn):
            b.set_enabled(arm is not None and not busy)
        read_btn.set_enabled(arm is not None and not busy and homed())

    guarded = Guarded(refresh, "Mastering tab refresh")
    guarded_wall = Guarded(keep_wall, "Mastering tab wall")

    def tick():
        guarded_wall()                      # every tick, on screen or not: leaving the tab puts the wall back
        if is_visible():
            guarded()

    ui.timer(0.5, tick)
    return {"refresh": refresh, "read": read, "save_now": save_now, "discard": discard, "edit_now": edit_now,
            "default_now": default_now, "keep_wall": keep_wall, "ticks": ticks, "table": table_el, "cells": cells,
            "applied_now": now_lbl, "apply_btn": apply_btn,
            "history": hist_el, "result": result_lbl, "arm": arm_lbl, "robot": robot_lbl, "applied": applied_lbl,
            "wall": wall_lbl, "buttons": (read_btn, save_btn, discard_btn), "state": state, "keys": keys, "refs": refs}
