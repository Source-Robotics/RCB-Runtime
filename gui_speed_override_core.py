"""The speed override on the dashboard — without the look.

The speed override slows every queued move, the one in progress included: 1 to 100 % of the planned speed
(`robot.set_speed_override`). `values` reads the robot's own value from shared memory and gives the readout as the
text shown plus what it MEANS (gui_page_core's OK / WARNING) — never a colour. Anything below 100 % is a WARNING, on
every tab: a 10 % left behind must never be a surprise. `set_override` sends one command through the page's channel
(`gui_page_core.send`) and gives back the percent it sent.

Who may change it is the robot's rule, not the page's: lowering always goes through; raising while another client
holds control is refused by the robot (CONTROL_HELD), which the page shows as its toast. So the control is never
greyed: slower is always allowed. A running block program is the one holder the dashboard can speak through
(`set_override`'s `through_program`): its runner sends the value over the program's own connection.

Nothing here imports NiceGUI or draws. `nicegui_test.py` calls these and keeps only widgets and colours; a GUI with
another look calls the same functions (`TODO/gui_redesign_preparation_plan.md`, `TODO/speed_override_plan.md`).
"""
from __future__ import annotations

import math

import gui_page_core as page_core
from gui_page_core import OK, WARNING

MIN_PCT, MAX_PCT = 1, 100           # the robot's range (below 1 % the arm all but stands still: that is Pause)
PRESETS = (10, 25, 50, 100)         # one press each, sized for a finger


def percent(shared) -> float:
    """The speed override in force, percent: RTI's value, 100 before RTI has written one."""
    value = float(shared.rti["exec_speed_override"][0])
    return value if value > 0.0 else 100.0


def values(shared) -> dict:
    """The readout: `percent` (the override asked for), `rate_pct` (what queued moves play at right now: lower while
    the arm slows down or speeds up, 0 in a pause), `text` as shown, `status` (WARNING below 100 %) and `reduced`."""
    pct = percent(shared)
    reduced = pct < MAX_PCT
    return {"percent": pct, "rate_pct": float(shared.rti["exec_rate"][0]) * 100.0, "text": f"SPEED: {pct:g} %",
            "status": WARNING if reduced else OK, "reduced": reduced}


def clamp(value):
    """A whole percent the robot takes for what a slider or a field gave: rounded, held to 1 .. 100; None for
    anything that is not a number."""
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return float(min(max(round(number), MIN_PCT), MAX_PCT))


def set_override(page, value, through_program=None):
    """Send the speed override. Returns the percent sent, or None when `value` was no number (nothing sent).

    `through_program(percent)` sends it through a RUNNING block program and returns True, or returns False when none
    runs. A block program holds control while it runs, so a raise from the page's own connection would be refused:
    its runner sends it over the program's connection, as it does Resume. Every change goes that one way while a
    program runs — a lower and a raise sent over two connections could arrive in the other order. With no program
    (or no `through_program`) the page's own channel sends it. Either way it counts as a person's action."""
    pct = clamp(value)
    if pct is None:
        return None
    if through_program is not None and through_program(pct):
        page_core.mark_active(page)
        return pct
    page_core.send(page, lambda robot: robot.set_speed_override(pct), "set_speed_override")
    return pct
