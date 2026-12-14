"""The PID Config tab's card "What else shapes this joint's loops" (2026-12-05, the user: "to see all those other
values that affect our PID loops, so like Speed PLL, those filters that are on or off and all other stuff"; the user
chose: in PID Config, read-only — the speed estimate is edited in Tune Joint, the drive-only values in the Drive
parameters tab).

It follows Tune Joint's joint selector and shows utility/loop_overview.py's rows: the drive's value (from RTI's parameter
read in shared memory, utility/drive_params.py — every drive is read at RTI's start; "Read this drive" reads again),
what it should be (the robot XML's or the expected value), what it does, and a flag when the two disagree; then the
host's feedforward switches. It refreshes once a second while the tab is shown, and never reads a drive by itself.
"""
from __future__ import annotations

import time

from utility.loop_overview import drive_rows, host_rows

COLUMNS = [
    {"name": "name", "label": "Value (parameter)", "field": "name", "align": "left"},
    {"name": "drive", "label": "The drive / RTI now", "field": "drive", "align": "left"},
    {"name": "reference", "label": "Should be", "field": "reference", "align": "left"},
    {"name": "flag", "label": "", "field": "flag", "align": "left"},
    {"name": "what", "label": "What it does", "field": "what", "align": "left"},
]
GROUPS = ("The speed the loops use", "Setpoint and integral", "Current loop", "Anti-cogging and encoder",
          "The drive's own limits and trips", "Motor and timing", "Host (RTI's feedforwards)")


def read_age(times, node: int, now: float | None = None) -> str:
    """'read 12 s ago' (or minutes / hours) from rti['drive_params_time'][node]; 'never read' when 0."""
    try:
        t = float(times[node])
    except (IndexError, TypeError, ValueError):
        return "never read"
    if t <= 0:
        return "never read"
    age = max(0.0, (time.time() if now is None else now) - t)
    if age < 120:
        return f"read {age:.0f} s ago"
    if age < 7200:
        return f"read {age / 60:.0f} min ago"
    return f"read {age / 3600:.1f} h ago"


def add_loop_overview_card(shared_data, joint_num: int, xml_cfg: dict, poll_fn, is_visible, selected_joint):
    """The card. poll_fn(fn, label) sends a RobotClient call (a read is not operating the robot); is_visible() says
    whether the PID Config tab is shown; selected_joint() is Tune Joint's selection (0-based; joint_num = the gripper,
    which has no such view: the speed estimate and the joint firmware's loop values are the joints')."""
    from nicegui import ui

    from robotclient.version import PROTOCOL_VERSION

    with ui.card().classes("w-full mt-3"):
        title = ui.label("").classes("text-sm font-semibold text-gray-600 uppercase tracking-wide")
        ui.label("Everything besides the gains that shapes this joint's loops: what the drive holds now (RTI reads every "
                 "drive at its start), what it should hold, and what it does. A red note = the two disagree. Read-only "
                 "here: the speed estimate is changed in Tune Joint above (live, until RTI restarts), the drive-only "
                 "values in the Drive parameters tab (the arm disabled).").classes("text-xs text-gray-500 mb-2")
        with ui.row().classes("items-center gap-3"):
            age = ui.label("").classes("text-xs font-mono text-gray-500")
            read_btn = ui.button("Read this drive", icon="download").props("outline size=sm")
        tables = {}
        for g in GROUPS:
            ui.label(g).classes("text-xs font-semibold text-gray-600 mt-2")
            t = ui.table(columns=COLUMNS, rows=[], row_key="name").props("dense flat").classes("w-full")
            t.add_slot("body-cell-flag", '<q-td :props="props"><span class="text-negative text-xs">'
                                         "{{ props.value }}</span></q-td>")
            t.add_slot("body-cell-what", '<q-td :props="props"><span class="text-xs text-gray-500" '
                                         'style="white-space: normal">{{ props.value }}</span></q-td>')
            tables[g] = t

    def read():
        j = selected_joint()
        if j is None or j >= joint_num:
            return
        drive = j + 1 if PROTOCOL_VERSION >= 4 else j      # the client counts joints from 1 since protocol 4
        poll_fn(lambda r: r.read_drive_parameters(drive), "read_drive_parameters")

    read_btn.on_click(read)

    def angle(j):
        """The motor angle's calibration, for its row (the Mastering tab's record)."""
        from gui_motor_angle import get_model
        r = get_model(xml_cfg, joint_num, shared_data).row(shared_data, j + 1)
        return ("", r["text"]) if r["state"] == "changed" else (r["text"] if r["state"] != "unknown" else "", "")

    def refresh():
        if not is_visible():
            return
        j = selected_joint()
        rti = shared_data.rti
        if j is None or j >= joint_num:
            title.text = "What else shapes the loops — joints only"
            age.text = "the gripper's drive runs its own firmware mode; pick a joint"
            for t in tables.values():
                t.rows = []
            return
        title.text = f"What else shapes J{j + 1}'s loops"
        age.text = read_age(rti.get("drive_params_time", []), j)
        rows = (drive_rows(j, rti["drive_params"], rti["drive_params_state"], xml_cfg, angle=angle(j))
                + host_rows(rti))
        for g, t in tables.items():
            new = [r for r in rows if r["group"] == g]
            if new != t.rows:
                t.rows = new

    ui.timer(1.0, refresh)
