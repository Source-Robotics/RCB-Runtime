#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Filename: supervisor/ui/settings.py
Description:
    Data-driven Settings registry. Adding a setting is ONE constructor call —
    EDIT (numbers) and the generic toggle/action handling are done by app.py, so
    new items need zero new UI code. Order here = order on screen.

    Item types:
        number(label, key, lo, hi, step, fmt)   editable value in state.settings[key]
        toggle(label, key)                       on/off value in state.settings[key]
        action(label, run, confirm=False)        runs run(); confirm gates it (incr 4)
"""

from supervisor import state
from supervisor import data_sources as data

SETTINGS = []   # list of item dicts, in display order


def _get(key):
    return lambda: state.settings[key]


def _set(key):
    def setter(value):
        state.settings[key] = value
    return setter


def number(label, key, lo, hi, step, fmt="{:.0f}"):
    SETTINGS.append({
        "label": label, "type": "number",
        "get": _get(key), "set": _set(key),
        "min": lo, "max": hi, "step": step, "fmt": fmt,
    })


def toggle(label, key):
    SETTINGS.append({
        "label": label, "type": "toggle",
        "get": _get(key), "set": _set(key),
    })


def action(label, run, confirm=False):
    SETTINGS.append({
        "label": label, "type": "action", "run": run, "confirm": confirm,
    })


def switch(label, get, set_, value):
    """An on/off item that is not one of state.settings: get() / set_(bool) do the work, value() is its text."""
    SETTINGS.append({
        "label": label, "type": "toggle", "get": get, "set": set_, "value": value,
    })


def value_str(item):
    """Right-hand text for an item in the list."""
    if "value" in item:
        return item["value"]()
    if item["type"] == "toggle":
        return "ON" if item["get"]() else "OFF"
    if item["type"] == "number":
        return item["fmt"].format(item["get"]())
    return ">"   # action — hints "press to run"


# ==========================================================================
# The settings (edit this list to add/remove/reorder)
# ==========================================================================
# The box's own Wi-Fi network (2026-12-10): a phone or a laptop joins it and opens the dashboard; the Info page
# "Wi-Fi" shows its name, password and address. Only on a box that has the system's helper (the card image).
_HOTSPOT_TEXT = {"on": "ON", "off": "OFF", "starting": "...", "stopping": "...", "failed": "ERR"}
if data.hotspot_available():
    switch("Wi-Fi hotspot", lambda: data.hotspot().get("state") in ("on", "starting"), data.hotspot_set,
           lambda: _HOTSPOT_TEXT.get(data.hotspot().get("state"), "..."))
# The way back from a fixed Ethernet address set in the dashboard (2026-12-10), for when the box cannot be reached on
# its network any more: automatic again (the router's address, else 169.254.x.x), at once and kept. Info > Network
# shows which one is set.
if data.ethernet_available():
    action("Ethernet to auto", data.ethernet_auto, confirm=True)
number("Contrast",   "contrast",   0,   255, step=16,  fmt="{:.0f}")
number("Blink rate",  "blink_time", 0.1, 5.0, step=0.1, fmt="{:.1f}s")
# confirmed since 2026-11-18 (review G2: one hold restarted RTI — the drives let go; it is refused while ENABLED)
action("Restart RTI", lambda: state.action_queue.put(("restart", "RTI")), confirm=True)
action("Restart GUI", lambda: state.action_queue.put(("restart", "GUI")), confirm=True)
action("Restart HL",  lambda: state.action_queue.put(("restart", "HIGH_LEVEL")), confirm=True)
# --- destructive: gated behind the CONFIRM screen ---
action("Stop all",    lambda: state.action_queue.put(("stop_all",)),  confirm=True)
action("Reboot Pi",   lambda: state.action_queue.put(("reboot",)),    confirm=True)
action("Shutdown Pi", lambda: state.action_queue.put(("shutdown",)),  confirm=True)
