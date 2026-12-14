"""What the safety monitor publishes for the dashboard's Safety tab (2026-12-13; the user chose "checks + live
margins", with the values published by RTI so the tab shows exactly what the monitor compares).

The monitor (utility/safety_monitor.py, `publish=`) writes, in RTI's process, after the CAN send:

    rti['safety_value']       float64 [len(ROWS) * joints]   [row * joints + j]: the value the check compares this
                                                             tick, in SI units (rad/s, rad, Nm, mA, a count, a ratio);
                                                             NaN = not judged this tick (the mode, at rest, the check
                                                             off, homing, not homed)
    rti['safety_limit']       float64 [len(ROWS) * joints]   the value at which that check acts (warns or stops; the
                                                             contact row always warns); +inf = that joint unchecked.
                                                             Written when RTI starts
    rti['safety_peak']        float64 [len(ROWS) * joints]   the largest value since RTI started or the last reset;
                                                             NaN = none yet
    rti['safety_mode']        float64 [len(MODES)]           every check's reaction in force: 0 off, 1 warn, 2 stop.
                                                             Written when RTI starts and when a check is switched
    rti['safety_peak_reset']  float64 [1]                    a counter: the dashboard adds 1, the monitor clears the
                                                             peaks on the next tick it judges

This module is only the layout and the dashboard's formatting: it imports nothing of the runtime, so
data/shared_data.py sizes the arrays from it.
"""
from __future__ import annotations

import math

# The per-joint rows, in the arrays' order. Each: (key, label, unit shown, factor from SI to that unit, decimals, what
# the check compares).
ROW_INFO = (
    ("overspeed", "Speed", "deg/s", 180.0 / math.pi, 0,
     "the filtered joint speed, against the speed limit x <overspeed_margin> (every mode)"),
    ("tracking", "Tracking error", "deg", 180.0 / math.pi, 2,
     "|commanded - measured| position, against the robot XML's <tracking_limit_deg> (EXEC only)"),
    ("contact", "External torque: contact", "Nm", 1.0, 2,
     "|external torque - its baseline at rest|, against <contact_torque_nm> (a warning; while moving)"),
    ("collision", "External torque: collision", "Nm", 1.0, 2,
     "the same value, against <collision_torque_nm> (while moving in EXEC / JOG / RTI)"),
    ("hold_oscillation", "Hold current ripple", "mA", 1.0, 0,
     "the motor current's ripple above <hold_oscillation_hz>, rms, against <hold_oscillation_ma> (counts while "
     "commanded still)"),
    ("joint_swing", "Swing reversals", "", 1.0, 0,
     "reversals at full current while commanded still, against the count that trips"),
    ("command_check", "Command / its limit", "x", 1.0, 2,
     "the commanded speed, position step, acceleration or position against its ceiling x <command_check_margin>; "
     "1 = at the trip"),
)
ROWS = tuple(r[0] for r in ROW_INFO)

# Every check's reaction, in the mode array's order: (key, label).
MODE_INFO = (
    ("overspeed", "OVERSPEED (where the robot drives the arm)"),
    ("overspeed_freedrive", "OVERSPEED in freedrive / the error hold"),
    ("joint_limit", "OUT_OF_RANGE (soft limits)"),
    ("endstop", "BEYOND_ENDSTOP"),
    ("joint_swing", "JOINT_SWING"),
    ("tracking", "TRACKING"),
    ("contact", "CONTACT_WARNING"),
    ("collision", "COLLISION"),
    ("hold_oscillation", "HOLD_OSCILLATION_WARNING"),
    ("command_check", "COMMAND_JUMP"),
    ("tcp_speed", "TCP_OVERSPEED"),
    ("self_collision", "SELF_COLLISION"),
    ("zones", "ZONE_VIOLATION"),
)
MODES = tuple(m[0] for m in MODE_INFO)
MODE_CODES = {"off": 0.0, "warn": 1.0, "stop": 2.0}
MODE_NAMES = ("off", "warn", "stop")
# The checks the dashboard can switch while RTI runs (until RTI restarts): the robot command and the choices.
SWITCHES = {"overspeed": ("safety_check", ("warn", "stop")),
            "joint_limit": ("safety_check", ("warn", "stop")),
            "joint_swing": ("safety_check", ("warn", "stop")),
            "collision": ("collision_detection", ("off", "warn", "stop"))}

NEAR, OVER = 0.5, 0.9           # a cell's colour: under NEAR of its limit = fine, under OVER = near, else = at the limit


def mode_name(code) -> str:
    """A mode code (0 / 1 / 2) -> "off" / "warn" / "stop"; "?" for anything else (NaN, out of range)."""
    try:
        c = float(code)
    except (TypeError, ValueError):
        return "?"
    if not math.isfinite(c) or c != int(c) or not 0 <= c <= 2:
        return "?"
    return MODE_NAMES[int(c)]


def _fmt(x: float, factor: float, decimals: int) -> str:
    return f"{x * factor:.{decimals}f}"


def cell(value, peak, limit, row: int) -> tuple[str, str]:
    """One joint's cell of one row: (text, level). text = "now / peak" in the row's unit ("-" for not judged now /
    no peak yet; "off" when that joint is unchecked); level = "off" | "idle" | "ok" | "near" | "over" by the larger of
    now and peak against the limit (NEAR / OVER)."""
    _key, _label, _unit, factor, dec, _what = ROW_INFO[row]
    lim = float(limit)
    if not math.isfinite(lim) or lim <= 0.0:
        return "off", "off"
    now, pk = float(value), float(peak)
    text = (_fmt(now, factor, dec) if math.isfinite(now) else "-") + " / " + (
        _fmt(pk, factor, dec) if math.isfinite(pk) else "-")
    seen = [x for x in (now, pk) if math.isfinite(x)]
    if not seen:
        return text, "idle"
    ratio = max(seen) / lim
    return text, "over" if ratio >= OVER else "near" if ratio >= NEAR else "ok"


def limit_text(limit, row: int) -> str:
    """A limit in the row's unit; "off" for an unchecked joint."""
    _key, _label, _unit, factor, dec, _what = ROW_INFO[row]
    lim = float(limit)
    return _fmt(lim, factor, dec) if math.isfinite(lim) and lim > 0.0 else "off"


def grid(values, peaks, limits, joints: int) -> list[dict]:
    """The tab's per-joint table: one dict per row — key, label, unit, what, and per joint j (1-based) "j<j>" the cell
    text, "l<j>" its level, "lim<j>" the limit's text. The arrays are rti['safety_value' / 'safety_peak' /
    'safety_limit'] (any sequence of len(ROWS) * joints)."""
    out = []
    for r, (key, label, unit, _f, _d, what) in enumerate(ROW_INFO):
        row = {"key": key, "label": label, "unit": unit, "what": what}
        for j in range(joints):
            k = r * joints + j
            text, level = cell(values[k], peaks[k], limits[k], r)
            row[f"j{j + 1}"] = text
            row[f"l{j + 1}"] = level
            row[f"lim{j + 1}"] = limit_text(limits[k], r)
        out.append(row)
    return out


def modes(codes) -> dict:
    """rti['safety_mode'] -> {key: "off" | "warn" | "stop" | "?"} in MODES' order."""
    return {key: mode_name(codes[i]) if i < len(codes) else "?" for i, key in enumerate(MODES)}


def is_safety_line(rec: dict | None) -> bool:
    """A parsed RTI.log line (utility/logger_setup.parse_line) the tab lists under "latest": the safety monitor's
    (logger rti.safety) warnings and errors, and its lines that report an excursion's peak."""
    if not rec or rec.get("name") != "rti.safety":
        return False
    return rec.get("level") in ("WARNING", "ERROR", "CRITICAL") or "peaked" in rec.get("message", "")
