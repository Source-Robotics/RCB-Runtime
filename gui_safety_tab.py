"""Safety tab — every safety check with its reaction, and per joint the live value each check compares against the
limit it acts at (2026-12-13, TODO/firmware_112_rollout_plan.md item 11; the user chose "checks + live margins", with
the values published by RTI, so the tab shows exactly what the safety monitor compares).

What it shows:
  - Checks: every check of the safety monitor (utility/safety_publish.MODE_INFO) and its reaction in force — stop,
    warn or off — from rti['safety_mode']. OVERSPEED, OUT_OF_RANGE and JOINT_SWING switch between warn and stop
    (robot command set_safety_check), COLLISION between off, warn and stop (set_collision_detection). A switch lasts
    until RTI restarts; the shipped values are config/system.xml <safety_monitor>. Saving a value is a separate step.
  - Live margins: per check and joint "now / peak" in the check's unit (rti['safety_value'] / ['safety_peak']) and the
    limit it acts at (rti['safety_limit']). "-" = not judged now (the mode, at rest, homing, not homed) or no peak yet;
    "off" = that joint unchecked. Colours by the larger of now and peak against the limit: green under half, orange
    from half, red from 0.9 (utility/safety_publish.NEAR / OVER). "Reset peaks" adds 1 to rti['safety_peak_reset'] (a
    signal RTI reads, like the loop-stats reset); the monitor clears the peaks on its next judged tick.
  - Not in the robot yet: greyed-out text only (NOT_IN_ROBOT) — the six stop checks the limit tests ran in their own
    scripts that the robot does not have (current shaking while moving, speed ringing around the command, stuck at the
    current limit, drive temperature, softer gains after a shake, table clearance along a path), with the value each
    test used and what the robot has today. Which of them the robot gets is decided later.
  - Latest: the safety monitor's warnings and errors and its "peaked" lines from logs/RTI.log, newest first, read
    every LOG_POLL_S while the tab is shown (only the new bytes; the first read takes the file's last 512 kB, as the
    Logs tab does).
"""
from __future__ import annotations

import threading
import time
from collections import deque

from nicegui import ui

from gui_logs_tab import read_new
from project_paths import RTI_LOG
from utility import safety_publish as sp
from utility.logger_setup import parse_line

LOG_POLL_S = 2.0               # s between two reads of RTI.log (while the tab is shown)
LATEST_LINES = 30              # the safety lines kept and shown
REFRESH_S = 0.25               # s between two refreshes of the tables (while the tab is shown)
CELL_CLASSES = {"off": "text-gray-400", "idle": "text-gray-500", "ok": "text-green-700",
                "near": "text-orange-600 font-bold", "over": "text-red-600 font-bold"}
MODE_CLASSES = {"stop": "text-green-700 font-bold", "warn": "text-orange-600 font-bold", "off": "text-gray-500",
                "?": "text-red-600"}
# The stop checks the limit tests ran in their own scripts (2026-12, TODO/top_speed_accel_files: arm_cycle_weight.py,
# arm_limits.py, arm_payload_slow.py, the J5 ladders) that the robot does not have. Shown greyed out, text only: which
# of them the robot should get is decided later (the user, 2026-12-13). Each: (check, what the test did, the value it
# used, what the robot has today).
NOT_IN_ROBOT = (
    ("Current shaking while moving",
     "a joint's motor current minus its own 100 ms average (rms), over the value twice in a row -> stop",
     "J1 250, J2 / J3 150, J4 / J5 200, J6 150 mA",
     "HOLD_OSCILLATION_WARNING watches only a joint held still, and only warns"),
    ("Speed ringing around the command",
     "the measured speed minus the commanded speed, rms over 0.24 s -> stop (a buzz the 4 ms current samples miss)",
     "15 deg/s, J6 30 (its speed reading ripples with its speed)",
     "nothing"),
    ("Stuck at the current limit",
     "a joint's current averaged over 0.24 s at 98 % of its limit -> stop",
     "98 %",
     "JOINT_SWING catches only pushes one way, then the other"),
    ("Drive temperature",
     "a drive's temperature -> stop before the drive's own trip",
     "65 degC (the drives trip at 75)",
     "only the drive's own temperature error"),
    ("Softer gains after a shake",
     "a joint stopped for shaking gets softer gains in its drive's RAM at once, so it never holds at gains that shook",
     "a soft set per joint",
     "nothing (it would let the robot change a drive's gains by itself: needs a decision)"),
    ("Table clearance along a path",
     "before a move: the moving parts stay above the table at every pose along it; J3 at most 237.8 deg",
     "30-50 mm",
     "safety zones can do it, but the active cell has no table zone"),
)

# One reader of RTI.log per dashboard process: every page shows the same lines.
_log = {"path": None, "pos": None, "last": None, "lines": deque(maxlen=LATEST_LINES)}
_log_lock = threading.Lock()


def poll_log(path=None, now=None):
    """Read RTI.log's new lines (at most every LOG_POLL_S) and keep the safety monitor's (sp.is_safety_line), newest
    first. path / now: for the test."""
    path = str(path or RTI_LOG)
    t = time.monotonic() if now is None else float(now)
    with _log_lock:
        if _log["path"] != path:                    # another file (the test): start afresh
            _log.update(path=path, pos=None, last=None)
            _log["lines"].clear()
        if _log["last"] is not None and t - _log["last"] < LOG_POLL_S:
            return
        _log["last"] = t
        lines, _log["pos"] = read_new(path, _log["pos"])
        for line in lines:
            if "rti.safety" not in line:            # cheap: most lines are not the monitor's
                continue
            rec = parse_line(line)
            if sp.is_safety_line(rec):
                _log["lines"].appendleft(rec)


def latest_lines():
    """The kept safety lines, newest first (parsed records: level, time, tick, name, message)."""
    with _log_lock:
        return list(_log["lines"])


def _switch(command, check, mode):
    """A button's robot call: set_safety_check(check, mode) or set_collision_detection(mode)."""
    if command == "collision_detection":
        def do(r):
            r.set_collision_detection(mode)
    else:
        def do(r):
            r.set_safety_check(check, mode)
    return do


def _click(exec_fn, fn, label):
    """A button's handler that sends fn (no arguments: NiceGUI then passes no event)."""
    def on_click():
        exec_fn(fn, label)
    return on_click


def add_safety_tab(shared_data, exec_fn, is_visible, fmt_time):
    """The tab. exec_fn(fn, label): a RobotClient call that changes the robot (takes control); is_visible(): the tab is
    shown (it refreshes and reads the log only then); fmt_time(epoch): the dashboard's time format. Returns its parts
    for the test (None when RTI publishes no safety values)."""
    try:
        rti = shared_data.rti
        joints = len(rti["safety_value"]) // len(sp.ROWS)
    except (KeyError, AttributeError, TypeError):
        ui.label("RTI does not publish the safety values — this needs the runtime that has them (a full service "
                 "restart).").classes("text-negative")
        return

    ui.label("Every safety check, its reaction now, and per joint what it compares against the limit it acts at. "
             "A switch lasts until RTI restarts (the shipped values: config/system.xml <safety_monitor>). The "
             "safety monitor is not a safety-rated function: the E-stop is.").classes("text-sm")

    # ---- Checks -------------------------------------------------------------------------------------------------
    with ui.card().classes("w-full"):
        ui.label("Checks").classes("font-bold")
        mode_labels, clicks = {}, {}
        with ui.grid(columns="18rem 5rem auto").classes("items-center gap-y-1"):
            for key, name in sp.MODE_INFO:
                ui.label(name).classes("text-sm")
                mode_labels[key] = ui.label("").classes("font-mono")
                with ui.row().classes("gap-1"):
                    if key in sp.SWITCHES:
                        command, choices = sp.SWITCHES[key]
                        for mode in choices:
                            clicks[key, mode] = _click(exec_fn, _switch(command, key, mode), f"{key} {mode}")
                            ui.button(mode, color={"stop": "primary", "warn": "orange"}.get(mode, "grey"),
                                      on_click=clicks[key, mode]).props("dense size=sm")

    # ---- Live margins -------------------------------------------------------------------------------------------
    with ui.card().classes("w-full"):
        with ui.row().classes("items-center"):
            ui.label("Live margins: now / peak, and the limit").classes("font-bold")

            def reset_peaks():
                rti["safety_peak_reset"][0] += 1.0
            ui.button("Reset peaks", on_click=reset_peaks).props("dense size=sm")
        ui.label("'-' = not judged now (the mode, at rest, homing) or no peak yet; 'off' = that joint unchecked. "
                 "Green under half the limit, orange from half, red from 0.9 of it.").classes("text-xs text-gray-500")
        cells, lims = {}, {}
        with ui.grid(columns=f"14rem 3.5rem repeat({joints}, minmax(6.5rem, 1fr))").classes("items-start gap-y-2"):
            ui.label("check").classes("font-bold text-sm")
            ui.label("unit").classes("font-bold text-sm")
            for j in range(joints):
                ui.label(f"J{j + 1}").classes("font-bold text-sm")
            for r, (_key, label, unit, _f, _d, what) in enumerate(sp.ROW_INFO):
                ui.label(label).classes("text-sm").tooltip(what)
                ui.label(unit).classes("text-sm text-gray-500")
                for j in range(joints):
                    with ui.column().classes("gap-0"):
                        cells[r, j] = ui.label("").classes("font-mono text-sm")
                        lims[r, j] = ui.label("").classes("font-mono text-xs text-gray-500")

    # ---- Not in the robot yet (text only) -----------------------------------------------------------------------
    not_in_robot = []
    with ui.card().classes("w-full"):
        ui.label("Not in the robot yet: checks the limit tests ran in their own scripts (to consider; nothing here "
                 "runs)").classes("font-bold text-gray-500")
        with ui.grid(columns="14rem 1fr 14rem 1fr").classes("items-start gap-y-1"):
            for head in ("check", "what the test did", "value it used", "the robot today"):
                ui.label(head).classes("font-bold text-sm text-gray-400")
            for row in NOT_IN_ROBOT:
                not_in_robot.append([ui.label(text).classes("text-sm text-gray-400") for text in row])

    # ---- Latest -------------------------------------------------------------------------------------------------
    with ui.card().classes("w-full"):
        ui.label(f"Latest safety lines in RTI.log (newest first, the last {LATEST_LINES})").classes("font-bold")
        latest = ui.label("").classes("font-mono text-xs whitespace-pre-wrap")

    shown = {}                                          # element -> what it shows now (send only what changed)

    def put(element, text, classes=None):
        if shown.get(id(element)) == (text, classes):
            return
        shown[id(element)] = (text, classes)
        element.text = text
        if classes is not None:
            element.classes(replace=classes)

    def refresh():
        if not is_visible():
            return
        for key, name in sp.modes(rti["safety_mode"]).items():
            put(mode_labels[key], name.upper(), "font-mono " + MODE_CLASSES.get(name, MODE_CLASSES["?"]))
        rows = sp.grid(rti["safety_value"], rti["safety_peak"], rti["safety_limit"], joints)
        for r, row in enumerate(rows):
            for j in range(joints):
                put(cells[r, j], row[f"j{j + 1}"], "font-mono text-sm " + CELL_CLASSES[row[f"l{j + 1}"]])
                lim = row[f"lim{j + 1}"]
                put(lims[r, j], "" if lim == "off" else f"limit {lim}")
        try:
            poll_log()
        except Exception:                               # a log that cannot be read never breaks the tab
            pass
        text = "\n".join(f"{fmt_time(rec['time'])}  {rec['level']:<8} {rec['message']}" for rec in latest_lines())
        put(latest, text or "(none since the dashboard started reading)")

    ui.timer(REFRESH_S, refresh)
    return {"refresh": refresh, "modes": mode_labels, "clicks": clicks, "cells": cells, "limits": lims,
            "latest": latest, "reset_peaks": reset_peaks,
            "not_in_robot": not_in_robot}                               # for dummy_test_scripts/test_safety_publish.py
