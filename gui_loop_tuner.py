"""The loop tuner (2026-11-30, TODO/gains_tuning_plan.md; user: "Pid loop tuner standalone tool in the rcb runtime"): one
joint's control loops seen and tuned ON THE ARM, with the runtime UP — as a page of its own (tools/loop_tuner.py, port
8083) and as the dashboard's "Loop tuner" tab. Both show the SAME state: one TunerModel per process.

What it does:
  gains     the XML's value, what the drive holds now and a new value for the current loop (Kp / Ki, or a bandwidth in
            Hz turned into both from the drive's stored R and L), the speed loop, the position loop, the PD mode and
            the voltage limit. "Apply" sends the changed ones (set_pid_gains: until RTI restarts), "Back to the XML's
            gains" undoes them, "Save to the XML" keeps them (from the next start).
  the hold  the joint's motor current's rms, live (RTI's shared memory, every tick): a joint whose hold starts to
            oscillate with new gains is put back AT ONCE — after an Apply to the values from before, and by a watcher
            that runs as long as any joint holds gains that are not the XML's (it puts the XML's back).
  tests     a current step (a d-axis step recorded inside the drive at 6250 Hz: no torque; the arm DISABLED), the
            automatic sweep of current-loop bandwidths with its stop rules (what api_tests/83_current_loop.py does,
            the same code: utility/loop_tuning.py), a plain recording of any three of the drive's signals, started
            now or by a signal passing a level (any state: for a jog or a program's move), and the MOTION TEST
            (2026-12-01; the arm ENABLED and homed): the joint moves a set distance and back while its drive records
            the position error, the torque current and the speed — how the gains in force follow a move (its tracking
            numbers without the 4 ms setpoint staircase since 2026-12-02); the SPEED TEST (a jog out and back: where
            the voltage limit caps the speed, or the ripple record at 1250 Hz); the EDGE TEST (2026-12-02: the speed
            gain up step by step in slow jogs until the joint rings — its stability edge IN MOTION).
  estimate  the speed estimate's KIND (the drive's parameter 50) shown, and set together with its Hz (arm DISABLED):
            the drive's own value — never saved to the XML, and put back with the XML's gains (set_estimate,
            _kind_back_locked).
  plots     every run's three signals over time, runs overlaid; a table of each run's numbers; saved runs loaded again.
Every run is saved under temp_data/joint_tune/.

The page functions are at the end (add_loop_tuner); everything above them works without a browser and is what the
net tests (dummy_test_scripts/test_loop_tuner.py).
"""
from __future__ import annotations

import collections
import contextlib
import math
import os
import threading
import time

import numpy as np

from utility import loop_analysis as la
from utility import loop_tuning as lt
from utility.drive_params import SPEED_EST_MAX_HZ, SPEED_EST_MIN_HZ, XML_KEYS
from utility.loop_analysis import current_bandwidth, current_pi_gains

# (the drive's parameter number, set_pid_gains' name, what it is). The speed estimate (51) since T8 (2026-12-01): RTI
# sends it from the robot XML before the gains, set_pid_gains' speed_est changes it — so an Apply of a fast current loop
# and its estimate reaches the drive in ONE command, and Back / Save treat them as one tune.
GAINS = ((11, "KPIQ", "Current loop Kp"), (12, "KIIQ", "Current loop Ki"), (51, "speed_est", "Speed estimate, Hz"),
         (9, "KPV", "Speed loop Kp"), (10, "KIV", "Speed loop Ki"), (8, "KPP", "Position loop Kp"),
         (13, "KP", "PD mode: stiffness"), (14, "KD", "PD mode: damping"), (17, "vlim", "Voltage limit, mV"))
GAIN_KEYS = tuple(key for _n, key, _t in GAINS)
# The speed estimate's KIND (the drive's parameter 50; 2026-12-02) is the drive's OWN value: RTI does not send it yet
# (TODO/loop_tuning_reevaluation_2026-12-02.md, stage 4), so it is not one of GAINS — it is written to the drive's RAM
# with the arm DISABLED (set_estimate), it cannot be saved to the robot XML, and its way back (_kind_back_locked)
# disables an enabled arm. Every gain in the robot XML was tuned with the firmware's default kind, the direct PLL.
P_EST_KIND = lt.P_EST_KIND
EST_KINDS = {0: "average of 20 loops", 1: "PLL (smooth, lags)", 2: "direct PLL (no lag, more noise)"}
EST_KIND_DEFAULT = 2
KIND_BACK_WAIT_S = 3.0          # the robot DISABLED within this of the disable the kind's way back sends
HOLD_REF_MAX_MA = 20.0          # a joint's quiet-hold reference is never taken above this (a quiet hold is 1-10 mA rms)
HOLD_WINDOW_S = 0.3             # the watcher's window
SETTLE_AFTER_CHANGE_S = 0.5     # after the robot's state or mode changed, the watcher waits this long before it judges
SHM_RETRY_S = 10.0              # a failed attach to RTI's shared memory is tried again after this long
VLIM_REST_WAIT_S = 5.0          # a guard's revert sends the voltage limit once the joint rests, at most this long after
NOT_WATCHED = ("THE HOLD IS NOT WATCHED here (no access to RTI's shared memory): listen to the joint, and put the "
               "gains back yourself if it buzzes")
REST_MODES = ("IDLE", "ACTIVE_ERROR")      # the modes in which a joint is commanded still (a disabled arm is in one)
MOVE_MODES = ("EXEC", "JOG", "RTI", "SOFT_RTI")   # moving or holding under control: judged with the motion guard's limit
MAX_RUNS = 60
UNUSUAL_FACTOR = 3.0            # a new value above this many times the XML's is asked about first
DEFAULT_SWEEP = "now,160,250,350,500"
DEFAULT_RECORD = ("iq_setpoint", "iq", "velocity_16")
STEP_UNITS = ("mA", "mV", "mA")
# The plot's colours: the eight categorical hues of the dataviz reference palette for a light surface (validated there
# for colour-blind separation), in their fixed order. A run's colour is its number's slot; a ninth is never invented.
SERIES_COLOURS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
GRID_COLOUR = "#e7e7e7"
CRITICAL_COLOUR = "#dc3c3d"      # a status colour: the level above which a hold counts as oscillating
STEP_VIEW_MS = (-3.0, 40.0)      # a current step's plot opens on this part of the recording
MOTION_SHOWN = ("position_error_joint", "iq", "speed_joint")     # a motion test's three signals, at the joint
MOTION_UNITS = ("deg", "mA", "deg/s")
SPEED_SHOWN = ("speed_joint", "u_applied", "uq_applied")    # the speed test's (2026-12-01): at the joint, |U|, Uq
RIPPLE_SHOWN = ("speed_joint", "iq", "position_error_joint")   # its ripple record (2026-12-02): deg/s, mA, deg
RIPPLE_UNITS = ("deg/s", "mA", "deg")
SPEED_RECORDS = ("voltage", "ripple")
EDGE_SIGNALS, EDGE_UNITS = ("ring_current",), ("mA",)      # an edge test's row has no plot of its own
# The step tests (2026-12-02): one loop at a time in RTI mode (utility/loop_tuning "the loops one at a time").
SSTEP_SHOWN, SSTEP_UNITS = ("speed_joint", "iq", "iq_setpoint"), ("deg/s", "mA", "mA")
PSTEP_SHOWN, PSTEP_UNITS = ("position_error_joint", "iq", "speed_joint"), ("deg", "mA", "deg/s")
# (until 2026-12-02 19:10 a position step's record kept the rebuilt position, "position_rel", with the nominal step-back
# time baked in: it could not be analysed again; such records still load)
STEP_KINDS = ("speed", "position")
STEP_MAX_LEVEL_PCT = 60.0       # the speed test's base speed: at most this share of the joint's speed limit
STEP_SWEEP_RANGE = (0.1, lt.EDGE_FACTOR_LIMIT)   # a sweep's values: this many times the gain in force (a typing slip)
STEP_PAIR_WAIT_S = 0.6          # after a release, the session is paired and idle again after 0.5 s
SPEED_UNITS = ("deg/s", "mV", "mV")
X_NAMES = {"step": "ms from the step's start", "motion": "ms from the motion's start", "sstep": "ms from the step",
           "pstep": "ms from the step",
           "speed": "ms from the recording's start"}
SIGNAL_TEXT = {"position_rel": "position from the start", "u_applied": "voltage applied |U|", "position_error_joint": "position error", "speed_joint": "speed","id": "d current", "ud_applied": "d voltage applied", "iq": "torque current (q)",
               "iq_setpoint": "torque current asked", "velocity": "speed", "velocity_16": "speed",
               "position": "position", "position_error": "position error", "uq_applied": "q voltage applied",
               "vbus_10mV": "supply voltage"}


class Refused(Exception):
    """Something the tuner will not do now; the text is for the user."""


def same(a, b) -> bool:
    """Two gain values that are the same value (a drive answers in 32-bit floats: 0.078 comes back 0.07800000161)."""
    if a is None or b is None:
        return a is None and b is None
    return math.isclose(float(a), float(b), rel_tol=2e-5, abs_tol=1e-9)


def gains_of(params: dict) -> dict:
    """{set_pid_gains name: value} of a drive's parameters as read (None: not answered)."""
    return {key: (None if params.get(num) is None else float(params[num])) for num, key, _t in GAINS}


def xml_gains(xml_cfg: dict, joint: int) -> dict:
    """{set_pid_gains name: the robot XML's value} for a joint (1-based); a value the configuration lacks is left
    out."""
    out = {}
    for num, key, _t in GAINS:
        try:
            v = float(xml_cfg[f"motor_{XML_KEYS[num]}"][joint - 1])
        except (KeyError, TypeError, ValueError, IndexError):
            continue
        if math.isfinite(v):
            out[key] = v
    return out


def differing(now: dict, xml: dict) -> list:
    """The names whose value in force is not the XML's."""
    return [k for k in GAIN_KEYS if k in xml and now.get(k) is not None and not same(now[k], xml[k])]


def unusual(values: dict, xml: dict, bandwidth_of=None) -> list:
    """What to ask about before sending new gains — a typing slip is the usual cause: a value more than UNUSUAL_FACTOR
    times the XML's (not the current loop's two, whose range is judged by the bandwidth: above BW_MAX)."""
    out = []
    for key in GAIN_KEYS:
        v, x = values.get(key), xml.get(key)
        if v is None:
            continue
        if key == "KPIQ" and bandwidth_of is not None:
            bw = bandwidth_of(v)
            if bw is not None and bw > lt.BW_MAX * 1.001:
                out.append(f"KPIQ {float(v):.6g} is a current loop of {bw:.0f} Hz (the sweep goes to {lt.BW_MAX:g})")
        elif key not in ("KPIQ", "KIIQ") and x is not None and x > 0 and float(v) > UNUSUAL_FACTOR * x * (1 + 1e-9):
            out.append(f"{key} {float(v):.6g} is {float(v) / x:.1f} x the XML's {x:.6g}")
    return out


def gains_text(values: dict) -> str:
    """'KPIQ 6.03, KPV 0.04' — values as short text, in the table's order."""
    return ", ".join(f"{k} {float(values[k]):.6g}" for k in GAIN_KEYS if k in values)


def fmt(v, digits=6) -> str:
    """A value for the page: '' for none / not a number, else up to `digits` significant digits."""
    if v is None:
        return ""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    return "" if not math.isfinite(f) else f"{f:.{digits}g}"


def joint_of_folder(name: str):
    """The joint in a saved run's folder name ('20261130_201500_J5_current' -> 5), or None."""
    for part in os.path.basename(name.rstrip("/")).split("_"):
        if len(part) >= 2 and part[0] == "J" and part[1:].isdigit():
            return int(part[1:])
    return None


def table_row(run: dict) -> dict:
    """One run as a row of the results table."""
    row = run.get("row") or {}
    step, fit = row.get("step") or {}, row.get("fit") or {}
    ok = run["kind"] == "step" and "error" not in step and row.get("state") == "done"
    gains = ""
    if row.get("kp") is not None:
        gains = f"Kp {fmt(row['kp'], 4)}  Ki {fmt(row.get('ki'), 4)}"
        if row.get("kpv") is not None:
            gains += f"  KPV {fmt(row['kpv'], 4)}"
    out = {"id": run["id"], "utc": run["utc"], "joint": f"J{run['joint']}", "label": run["label"], "gains": gains,
           "bw": fmt(row.get("bandwidth_hz"), 3), "est": fmt(row.get("speed_pll_hz"), 3), "rise": "", "over": "",
           "settle": "", "ripple": "", "iq": "",
           "hold": fmt(row.get("hold_current_rms_ma"), 3), "fit": "", "note": run.get("note", "")}
    if ok:
        out.update({"rise": f"{step['rise_ms']:.2f}", "over": f"{step['overshoot_pct']:.1f}",
                    "settle": f"{step['settle_ms']:.1f}", "ripple": f"{step['ripple_rms']:.1f}",
                    "iq": f"±{fmt(row.get('iq_rest_rms_ma'), 2)} / {fmt(row.get('iq_peak_dev_ma'), 2)}"})
        if "error" not in fit and fit:
            out["fit"] = f"{fit['r_ohm']:.2f} Ω  {fit['l_h'] * 1e3:.2f} mH"
    elif run["kind"] == "step" and step.get("error"):
        out["note"] = (out["note"] + " " + step["error"]).strip()
    elif run["kind"] == "motion":
        out["note"] = (motion_note(row.get("motion") or {}) + ("  " + out["note"] if out["note"] else "")).strip()
    elif run["kind"] == "speed":
        out["note"] = (speed_note(row.get("speed") or {}) + ("  " + out["note"] if out["note"] else "")).strip()
    elif run["kind"] == "ripple":
        out["note"] = (ripple_note(row.get("ripple") or {}) + ("  " + out["note"] if out["note"] else "")).strip()
    elif run["kind"] == "edge":
        out["note"] = (edge_note(row) + ("  " + out["note"] if out["note"] else "")).strip()
    elif run["kind"] in ("sstep", "pstep"):
        out["note"] = (step_note(row.get("step") or {}) + ("  " + out["note"] if out["note"] else "")).strip()
    elif run["kind"] == "steps":
        out["note"] = (str(row.get("result", "")) + ("  " + out["note"] if out["note"] else "")).strip()
    kind = row.get("est_kind")
    if kind is not None and int(kind) != EST_KIND_DEFAULT and out["est"]:
        out["est"] += f" ({'PLL' if int(kind) == 1 else 'average'})"
    return out


def step_note(m: dict) -> str:
    """A step test run's numbers as one line: each step's rise, bandwidth, overshoot and settling; the ring."""
    if not m:
        return ""
    if "error" in m and not any("error" not in (m.get(k) or {"error": 1}) for k in ("up", "down")):
        return m["error"]
    parts = []
    for name in ("up", "down"):
        st = m.get(name) or {}
        if "error" in st or not st:
            parts.append(f"{name}: {st.get('error', '-')}")
        else:
            fit = st.get("fit") or st.get("fit_info") or {}
            parts.append(f"{name}: " + (f"fit {fit['bandwidth_hz']:.0f} Hz, damping {fit['zeta']:.2f} ("
                                        f"{fit['overshoot_pct']:.0f} % overshoot) · " if fit and "error" not in fit
                                        else "") +
                         f"raw rise {st['rise_ms']:.1f} ms, overshoot {st['overshoot_pct']:.0f} %, settled "
                         f"{st['settle_ms']:.0f} ms")
    if m.get("ring_ma") == m.get("ring_ma") and m.get("ring_ma") is not None:
        parts.append(f"Iq {lt.BAND_HZ[0]:.0f}-{lt.BAND_HZ[1]:.0f} Hz {m['ring_ma']:.1f} mA (largest at "
                     f"{m.get('band_hz', float('nan')):.0f} Hz)")
    if m.get("ring_hz") == m.get("ring_hz") and m.get("ring_hz") is not None:
        parts.append(f"rings at {m['ring_hz']:.0f} Hz")
    return " · ".join(parts)


def edge_note(row: dict) -> str:
    """An edge test's result as one line: what ended it, then each step's speed gain and ring current."""
    steps = row.get("steps") or []
    if not steps:
        return str(row.get("result", ""))

    def one(st):
        if st.get("ring_ma") is not None:
            return f"{st['kpv']:.4g}: {st['ring_ma']:.0f} mA"
        return f"{st['kpv']:.4g}: {st.get('state', '?')}"
    return f"{row.get('result', '')} · KPV: ring current — " + ", ".join(one(st) for st in steps)


def ripple_note(m: dict) -> str:
    """A ripple record's numbers as one line (joint deg/s, deg, mA; Hz)."""
    if not m:
        return ""
    if "error" in m:
        return m["error"]
    band = m.get("iq_band_ma")
    return (f"cruise {m['cruise_dps']:.0f}°/s ({m['cruise_s']:.2f} s)"
            + (f" — CAPPED: {m['reached_pct']:.0f} % of the {m['asked_dps']:.0f}°/s asked" if m.get("capped") else "")
            + f" · speed ripple {m['speed_sd_dps']:.1f}°/s at "
            f"{m['speed_hz']:.0f} Hz · position {m['perr_sd_deg']:.3f}° sd, {m['perr_pp_deg']:.3f}° p-p at "
            f"{m['perr_hz']:.0f} Hz · Iq {m['iq_sd_ma']:.0f} mA at {m['iq_hz']:.0f} Hz"
            + (f" · {lt.BAND_HZ[0]:.0f}-{lt.BAND_HZ[1]:.0f} Hz without the 250 Hz setpoint line: {band:.1f} mA, largest "
               f"at {m['iq_band_hz']:.0f} Hz; the line: {m['iq_line_ma']:.1f} mA" if band is not None and band == band
               else "")
            + f" · motor {m['motor_rps']:.2f} rev/s = {m['electrical_hz']:.0f} Hz electrical")


def motion_note(m: dict) -> str:
    """A motion test's numbers as one line (joint degrees, mA)."""
    if not m:
        return ""
    if "error" in m:
        return m["error"]
    return (f"track {m['track_peak']:.3f}° peak, {m['track_rms']:.3f}° rms"
            + (f" without the setpoint staircase (a {m['track_mean_ms']:.0f} ms mean; raw {m['track_peak_raw']:.3f} / "
               f"{m['track_rms_raw']:.3f})" if "track_mean_ms" in m else " (raw: the 4 ms setpoint staircase is in it)")
            + f" · stop {m['stop_peak']:.3f}°, ends "
            f"{m.get('stop_offset', float('nan')):.3f}° off, settled in {m['settle_ms']:.0f} ms"
            f"{'' if m.get('settled', True) else ' (NOT within 0.3 s)'} · Iq noise {m['iq_noise_rms']:.1f} mA, peak "
            f"{m['iq_peak']:.0f}")


def speed_note(m: dict) -> str:
    """A speed test's numbers as one line (deg/s at the joint, volts)."""
    if not m:
        return ""
    if "error" in m:
        return m["error"]
    text = (f"asked {m['asked_dps']:.0f}°/s: cruise +{m['cruise_up_dps']:.0f} / -{m['cruise_down_dps']:.0f} "
            f"({m['reached_pct']:.0f} %) · |U| peak {m['u_peak_mv'] / 1000.0:.2f} V, at cruise "
            f"{m['u_cruise_mv'] / 1000.0:.2f} V (Ud peak {m['ud_peak_mv'] / 1000.0:.2f} V)")
    if m.get("vlim_mv", 0) > 0:
        text += (f" · limit {m['vlim_mv'] / 1000.0:g} V: peak {m['u_peak_pct']:.0f} %, at the limit "
                 f"{m['at_limit_pct']:.0f} % of the moving time")
    return text


def _points(x, y) -> list:
    return [[round(float(a), 4), round(float(b), 3)] for a, b in zip(x, y)]


def drawn_runs(runs) -> tuple:
    """(the runs the plot draws, how many visible ones it leaves out). Runs are overlaid only when they recorded the
    same three signals — the newest visible run decides — and each run has ONE colour, fixed by its number (the same
    whatever else is drawn or hidden): going from the newest back, a run whose colour is already taken is left out, so
    never more than eight are drawn and no two share a colour."""
    shown = [r for r in runs if r.get("visible") and r.get("x") is not None]
    if not shown:
        return [], 0
    signals = shown[-1]["signals"]
    taken, drawn = set(), []
    for r in reversed(shown):
        slot = run_colour_slot(r)
        if r["signals"] == signals and slot not in taken:
            taken.add(slot)
            drawn.append(r)
    drawn.reverse()
    return drawn, len(shown) - len(drawn)


def run_colour_slot(run) -> int:
    return (int(run["id"]) - 1) % len(SERIES_COLOURS)


def plot_options(runs) -> dict:
    """The plot of the visible runs (drawn_runs): three stacked graphs, one per signal, each with its own scale, over
    the same time axis; runs overlaid, a run's three lines in its one colour. A current step opens zoomed on the step
    (STEP_VIEW_MS; the slider shows the whole recording). {} when there is nothing to draw."""
    drawn, left_out = drawn_runs(runs)
    if not drawn:
        return {}
    newest = drawn[-1]
    signals, units = newest["signals"], newest["units"]
    series = []
    for r in drawn:
        name = f"#{r['id']} {r['label']}"
        colour = SERIES_COLOURS[run_colour_slot(r)]
        for k in range(3):
            series.append({"name": name, "type": "line", "xAxisIndex": k, "yAxisIndex": k, "showSymbol": False,
                           "lineStyle": {"width": 2, "color": colour, "join": "round", "cap": "round"},
                           "itemStyle": {"color": colour}, "data": _points(r["x"], r["ys"][k])})
    is_step = newest["kind"] == "step"
    x_name = X_NAMES.get(newest["kind"], "ms from the trigger")
    title = f"J{newest['joint']}" + (f"  ({left_out} more run(s) not drawn: other signals, or more than eight)"
                                      if left_out else "")
    grid = [{"left": 86, "right": 26, "top": 70, "height": "24%"}, {"left": 86, "right": 26, "top": "40%", "height": "22%"},
            {"left": 86, "right": 26, "top": "68%", "bottom": 78}]
    hair = {"lineStyle": {"color": GRID_COLOUR, "width": 1, "type": "solid"}}
    view = {"startValue": STEP_VIEW_MS[0], "endValue": STEP_VIEW_MS[1]} if is_step else {}
    return {
        "animation": False,
        "title": {"text": title, "left": "center", "textStyle": {"fontSize": 13}},
        "legend": {"type": "scroll", "top": 26, "left": 10, "right": 10},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "cross"}},
        "axisPointer": {"link": [{"xAxisIndex": "all"}]},
        "toolbox": {"right": 14, "feature": {"dataZoom": {"yAxisIndex": "none"}, "restore": {}, "saveAsImage": {}}},
        "grid": grid,
        "xAxis": [{"type": "value", "gridIndex": 0, "axisLabel": {"show": False}, "scale": True, "splitLine": hair},
                  {"type": "value", "gridIndex": 1, "axisLabel": {"show": False}, "scale": True, "splitLine": hair},
                  {"type": "value", "gridIndex": 2, "name": x_name, "nameLocation": "middle", "nameGap": 28,
                   "scale": True, "splitLine": hair}],
        "yAxis": [{"type": "value", "gridIndex": k, "scale": True, "nameLocation": "middle", "nameGap": 58,
                   "splitLine": hair, "name": f"{SIGNAL_TEXT.get(signals[k], signals[k])} [{units[k]}]"}
                  for k in range(3)],
        "dataZoom": [{"type": "inside", "xAxisIndex": [0, 1, 2], "zoomOnMouseWheel": True, "moveOnMouseMove": True,
                      "moveOnMouseWheel": False, **view},
                     {"type": "slider", "xAxisIndex": [0, 1, 2], "left": 86, "right": 26, "bottom": 14, "height": 20,
                      **view}],
        "series": series,
    }


def hold_plot_options(history, reference) -> dict:
    """The small graph of the hold: the motor current's rms over the last minute (240 windows of 0.3 s), and the level
    at which it counts as oscillating."""
    if not history:
        return {}
    t0 = history[-1][0]
    data = [[round(t - t0, 2), round(v, 2)] for t, v in history if v == v]
    limit = max(lt.HOLD_FACTOR * reference, reference + lt.HOLD_MARGIN_MA) if reference == reference else None
    line = {"name": "rms", "type": "line", "showSymbol": False, "data": data,
            "lineStyle": {"width": 2, "color": SERIES_COLOURS[0]}, "itemStyle": {"color": SERIES_COLOURS[0]}}
    if limit is not None:
        line["markLine"] = {"silent": True, "symbol": "none", "lineStyle": {"type": "dashed", "color": CRITICAL_COLOUR},
                            "label": {"formatter": "oscillating", "position": "insideEndTop", "color": "#555"},
                            "data": [{"yAxis": round(limit, 1), "name": "oscillating"}]}
    hair = {"lineStyle": {"color": GRID_COLOUR, "width": 1, "type": "solid"}}
    return {"animation": False, "grid": {"left": 44, "right": 12, "top": 22, "bottom": 22},
            "tooltip": {"trigger": "axis"},
            "xAxis": {"type": "value", "min": -72, "max": 0, "axisLabel": {"formatter": "{value} s"}, "splitLine": hair},
            "yAxis": {"type": "value", "min": 0, "name": "mA rms", "nameGap": 6, "splitLine": hair,
                      "max": (None if limit is None else max(round(limit * 1.2, 0), 10))},
            "series": [line]}


class TunerModel:
    """The tuner's state and actions, without a page (see the module text). One per process: every page shows it.
    Every use of the RobotClient is under `lock`; an action marks `busy` while it runs (a second one is refused).
    For tests: `robot` (a stand-in client), `current` (the motor-current array), `state_fn() -> (state, mode)`,
    `external` (the external-torque array), `table_fn(poses) -> (clearance m, index, link)` (the table check),
    `rti_factory(robot)` -> an RTIClient stand-in and `step_clock` (the step tests)."""

    def __init__(self, xml_cfg, joint_num=6, out_root=None, robot=None, shared=None, current=None, state_fn=None,
                 sleep=time.sleep, clock=time.monotonic, host="127.0.0.1", port=29000, watcher=True, guard_robot=None,
                 guard_threads=True, commanded=None, freedrive_fn=None, external=None, table_fn=None, rti_factory=None,
                 step_clock=None):
        self.xml_cfg, self.joint_num = xml_cfg, int(joint_num)
        self.out_root = out_root or os.path.join(os.path.dirname(os.path.abspath(__file__)), "temp_data", "joint_tune")
        self.host, self.port = host, int(port)
        self.lock = threading.RLock()
        self._busy_lock = threading.Lock()
        self._data_lock = threading.Lock()     # the messages and the hold's history: appended by one thread, read by another
        self._shm_lock = threading.Lock()      # the first attach to RTI's shared memory
        self._robot, self._own_robot = robot, robot is None
        self._guard_robot = guard_robot        # the motion guard's own client (made when first needed)
        self._guard_threads = bool(guard_threads)   # False: nothing polls the guard by itself (the nets poll it)
        self._guard = None                     # the motion guard while a motion test runs
        self._commanded = commanded            # the joints' commanded speeds (shared memory when None)
        self._freedrive_fn = freedrive_fn      # -> gravity compensation is on (shared memory when None)
        self._settle_until = -1e9              # the watcher does not judge before this (just after a mode change)
        self._shared, self._current, self._state_fn = shared, current, state_fn
        self._external = external              # the joints' external torque, Nm (shared memory when None)
        self._table_fn = table_fn              # the table check (utility/table_check on the real arm when None)
        self._table_model = None               # utility/table_check's model, built at the first test
        self._rti_factory = rti_factory        # robot -> its RTIClient (the step tests; robotclient's when None)
        self._step_clock = step_clock          # the step tests' pacing clock (time.perf_counter when None)
        self._sleep, self._clock = sleep, clock
        self.joint = 1
        self.params: dict = {}                 # the selected joint's drive parameters as last read
        self.facts: dict | None = None         # ... in plain units (utility/loop_tuning.joint_facts)
        self.read_seq = 0                      # goes up with every read of the selected joint
        self.tuned: set = set()                # the joints that hold gains that are not the XML's (as last read)
        self.est_kind: dict = {}               # {joint: its speed estimate's kind as last read (parameter 50)}
        self.hold_ref: dict = {}               # {joint: its quiet hold's motor-current rms, mA}
        self.hold_rms = np.full(self.joint_num, float("nan"))
        self.hold_hist: collections.deque = collections.deque(maxlen=240)     # (time, rms) of the selected joint
        self.auto_revert = True
        self.busy = ""
        self.stop_requested = False
        self.runs: list = []
        self.runs_rev = 0
        self._run_id = 0
        self.log: collections.deque = collections.deque(maxlen=60)            # (seq, UTC text, level, text)
        self.msg_seq = 0
        self._last_page = 0.0
        self.hold_error = ""                   # why the hold cannot be watched ("" = it is)
        self._shm_tried = -1e9
        self._watch_said = -1e9
        self._stop = threading.Event()
        self._watcher = None
        if watcher:
            self._watcher = threading.Thread(target=self._watch, name="loop-tuner-hold", daemon=True)
            self._watcher.start()

    # ---- the robot, its state ----------------------------------------------------------------------------------------
    def _client(self):
        if self._robot is not None and self._own_robot and not getattr(self._robot, "connected", True):
            self._drop_client()                                # the executor restarted: connect again
        if self._robot is None:
            from robotclient import RobotClient
            robot = RobotClient(sync=True, name="loop tuner")
            robot.connect(self.host, self.port)
            self._robot = robot
        return self._robot

    def _guard_client(self):
        """The motion guard's own connection: its stop must not wait behind the test's move on the test's connection."""
        if self._guard_robot is None:
            from robotclient import RobotClient
            robot = RobotClient(sync=False, name="loop tuner guard")
            robot.connect(self.host, self.port)
            self._guard_robot = robot
        return self._guard_robot

    def _drop_client(self):
        if self._own_robot and self._robot is not None:
            with contextlib.suppress(Exception):
                self._robot.disconnect()
            self._robot = None

    def _shm(self):
        """RTI's shared memory (attached once; a failed try — no runtime on this computer, or a layout that is not
        the running RTI's — is not repeated for SHM_RETRY_S, and `hold_error` says why)."""
        if self._shared is None:
            with self._shm_lock:                               # a second caller waits for the first attach
                if self._shared is None:
                    if self._clock() - self._shm_tried < SHM_RETRY_S:
                        raise RuntimeError(self.hold_error or "shared memory not attached")
                    self._shm_tried = self._clock()
                    try:
                        from data import shared_data
                        shared_data.setup()
                    except Exception as e:                     # noqa: BLE001 — said on the page, tried again later
                        self.hold_error = f"{type(e).__name__}: {e}"
                        raise
                    self._shared = shared_data
                    self.hold_error = ""
        return self._shared

    def _motor_current(self):
        if self._current is None:
            try:
                self._current = self._shm().motor["motor_current"]
            except Exception as e:                             # noqa: BLE001 — no hold monitor here; the page says so
                self.hold_error = self.hold_error or f"{type(e).__name__}: {e}"
                return None
        return self._current

    def _external_torque(self):
        """The joints' external torque, Nm (RTI's tcp['torque_external']: the momentum observer's estimate), or None
        where there is none (another computer)."""
        if self._external is None:
            try:
                self._external = self._shm().tcp["torque_external"]
            except Exception as e:                             # noqa: BLE001 — the test is refused; the page says so
                self.hold_error = self.hold_error or f"{type(e).__name__}: {e}"
                return None
        return self._external

    def _contact_watch(self, j, what) -> tuple:
        """(the external-torque array, joint j's contact limit in Nm = CONTACT_FACTOR x its <collision_torque_nm>) for
        a test's motion guard; Refused when either is missing — no test moves without it."""
        ext = self._external_torque()
        if ext is None:
            raise Refused(f"{NOT_WATCHED}: the {what} needs its contact watch (the external torque) — run the tuner "
                          "on the robot.")
        try:
            limit = lt.CONTACT_FACTOR * float(self.xml_cfg["collision_torque_nm"][j - 1])
        except (KeyError, IndexError, TypeError, ValueError):
            limit = float("nan")
        if not limit > 0:
            raise Refused(f"The robot XML gives J{j} no <collision_torque_nm>: the {what}'s contact watch needs it.")
        return ext, limit

    def _table_clearance(self, poses) -> tuple:
        """(the arm's lowest point above the table over `poses` (deg), m; the pose's index; the link) — utility/
        table_check with the robot and the active gripper of config/system.xml (the model built again when the gripper
        changes). Refused when it cannot be built: no test moves without the table check."""
        if self._table_fn is not None:
            return self._table_fn(poses)
        from utility import table_check as tc
        try:
            import config.xml_parser as xp
            from project_paths import ROBOTS_DIR, SYSTEM_XML
            gripper = xp.load_system_config(SYSTEM_XML, ROBOTS_DIR).get("active_gripper")
            if self._table_model is None or self._table_model["gripper"] != gripper:
                self._table_model = tc.load_model()
            return tc.sweep_clearance(self._table_model, poses)
        except Exception as e:                                 # noqa: BLE001 — refused, with the reason
            raise Refused(f"The table check cannot run ({type(e).__name__}: {e}) — no test moves without it.") from None

    def _table_way(self, j, start, ways, what) -> tuple:
        """The first of `ways` [(sign, the pose at the far end), ...] whose sweep (joint j from start to that end and
        back, utility/table_check.joint_sweep) keeps the arm CLEARANCE_M above the table. -> (sign, end pose, clearance
        m, link); Refused naming each way's lowest point when none does."""
        from utility import table_check as tc
        said = []
        for sign, end in ways:
            poses = tc.joint_sweep(start, j, start[j - 1], end[j - 1])
            clr, i, link = self._table_clearance(poses)
            if clr >= tc.CLEARANCE_M:
                return sign, end, clr, link
            said.append(f"{'up' if sign > 0 else 'down'}: the {link} {clr * 1e3:.0f} mm above it at J{j} "
                        f"{poses[i][j - 1]:.1f}°")
        raise Refused(f"J{j}: the {what} would bring the arm too near the table ({'; '.join(said)}; it must keep "
                      f"{tc.CLEARANCE_M * 1e3:.0f} mm) — start from a pose with more room below the arm, or ask for "
                      "less distance.")

    def _commanded_speed(self):
        """The joints' commanded speeds (RTI's shared memory), or None where there is none (a net's stand-in)."""
        if self._commanded is None and self._state_fn is None:
            try:
                self._commanded = self._shm().joint["joint_speed_commanded"]
            except Exception:                                  # noqa: BLE001
                return None
        return self._commanded

    def freedrive(self) -> bool:
        """Gravity compensation is on: an ENABLED arm in IDLE is in freedrive (a current command — no speed loop)."""
        if self._freedrive_fn is not None:
            return bool(self._freedrive_fn())
        if self._state_fn is not None:
            return False                                       # a net's stand-in without shared memory
        try:
            return float(self._shm().rti["gravity_comp_enabled"][0]) > 0.5
        except Exception:                                      # noqa: BLE001
            return False

    def state(self) -> tuple:
        """(robot state, mode) as RTI publishes them: ("DISABLED", "IDLE"); ("?", "?") without a runtime."""
        if self._state_fn is not None:
            return self._state_fn()
        try:
            shm = self._shm()
            return str(shm.robot_state.get() or "?"), str(shm.robot_mode.get() or "?")
        except Exception:                                      # noqa: BLE001 — hold_error says why
            return "?", "?"

    def at_rest(self) -> bool:
        """The joints are commanded still (IDLE or an error's hold: a disabled arm is in one of them) — only then does
        a restless motor current mean an oscillating hold; in a jog or a program it is the motion."""
        return self.state()[1] in REST_MODES

    def say(self, text, level="info"):
        with self._data_lock:
            self.msg_seq += 1
            self.log.append((self.msg_seq, time.strftime("%H:%M:%S", time.gmtime()), level, str(text)))

    def messages(self) -> list:
        """The messages so far, oldest first: (number, UTC time, level, text)."""
        with self._data_lock:
            return list(self.log)

    def hold_history(self) -> list:
        """(time, rms) of the selected joint's motor current, window after window."""
        with self._data_lock:
            return list(self.hold_hist)

    def tuned_joints(self) -> list:
        """The joints that hold gains that are not the XML's, in order."""
        return sorted(self.tuned.copy())

    def watched_joints(self) -> list:
        """The joints the watcher judges: those holding gains (a speed estimate included) that are not the XML's."""
        return sorted(self.tuned.copy())

    def touch(self):
        """A page shows the tuner now (the hold is sampled while one does, or while a joint is tuned)."""
        self._last_page = self._clock()

    def page_active(self) -> bool:
        return self._clock() - self._last_page < 5.0

    def close(self):
        self._stop.set()
        self._drop_client()
        if self._guard_robot is not None and self._own_robot:
            with contextlib.suppress(Exception):
                self._guard_robot.disconnect()

    @contextlib.contextmanager
    def _action(self, name):
        """One action at a time: marks `busy`, holds the client's lock, gives the client."""
        with self._busy_lock:
            if self.busy:
                raise Refused(f"Wait: '{self.busy}' is still running.")
            self.busy = name
            self.stop_requested = False
        try:
            with self.lock:
                yield self._client()
        except (Refused, lt.HoldOscillates, ValueError):
            raise
        except Exception as e:
            if type(e).__name__ in ("RobotConnectionError", "RobotTimeout", "ConnectionError", "OSError",
                                    "ConnectionRefusedError", "BrokenPipeError"):
                self._drop_client()                            # the next action connects again
            raise
        finally:
            self.busy = ""

    @staticmethod
    def _release(robot):
        with contextlib.suppress(Exception):                   # not holding control is fine
            robot.release_control()

    # ---- the hold ----------------------------------------------------------------------------------------------------
    def _hold_one(self, joint, seconds=lt.HOLD_CHECK_S) -> float:
        current = self._motor_current()
        if current is None:
            return float("nan")
        return lt.hold_current_rms(joint, seconds, current=current, sleep=self._sleep, clock=self._clock)

    def _hold_all(self, seconds) -> np.ndarray:
        return self._window(seconds)[0]

    def _window(self, seconds) -> tuple:
        """One window of every joint's motor current: (buzz_rms per joint — the smooth effort taken out —, still per
        joint: commanded still all through the window; None without commanded speeds)."""
        current = self._motor_current()
        if current is None:
            return np.full(self.joint_num, float("nan")), None
        cmd = self._commanded_speed()
        rows, moving = [], np.zeros(self.joint_num, dtype=bool)
        t_end = self._clock() + seconds
        while self._clock() < t_end:
            rows.append([float(current[i]) for i in range(self.joint_num)])
            if cmd is not None:
                moving |= np.array([abs(float(cmd[i])) > 1e-6 for i in range(self.joint_num)])
            self._sleep(0.004)
        if len(rows) < lt.GUARD_AVG_SAMPLES + 10:
            return np.full(self.joint_num, float("nan")), None
        a = np.array(rows)
        return (np.array([lt.buzz_rms(a[:, i]) for i in range(self.joint_num)]),
                (None if cmd is None else ~moving))

    def hold_ref_of(self, joint) -> float:
        """The joint's quiet-hold reference, mA rms (HOLD_REF_MAX_MA until it has been measured)."""
        return float(self.hold_ref.get(joint, HOLD_REF_MAX_MA))

    def hold_limit(self, joint) -> float:
        """The rms above which the joint's hold counts as oscillating."""
        ref = self.hold_ref_of(joint)
        return max(lt.HOLD_FACTOR * ref, ref + lt.HOLD_MARGIN_MA)

    def take_hold_reference(self, joint=None) -> float:
        """Measure how quiet the joint holds NOW and keep it as its reference (never above HOLD_REF_MAX_MA: a joint
        that is restless already must not make the watcher blind)."""
        j = self.joint if joint is None else int(joint)
        rms = self._hold_one(j, HOLD_WINDOW_S)
        self.hold_ref[j] = min(rms, HOLD_REF_MAX_MA) if rms == rms else HOLD_REF_MAX_MA
        return self.hold_ref[j]

    def _watch(self):
        """The watcher's thread: the motor currents' rms, window after window, while a page shows the tuner or a joint
        is tuned; a tuned joint whose hold oscillates (the arm at rest, nothing else running) gets the XML's gains
        back."""
        while not self._stop.is_set():
            try:
                if self._motor_current() is None or not (self.watched_joints() or self.page_active()):
                    self._stop.wait(0.5)
                    continue
                before = self.state()
                rms, still = self._window(HOLD_WINDOW_S)
                self.hold_rms = rms
                with self._data_lock:
                    self.hold_hist.append((time.time(), float(rms[self.joint - 1])))
                if self.state() != before:                    # the window straddles a change: its samples belong to
                    self._settle_until = self._clock() + SETTLE_AFTER_CHANGE_S   # two kinds of control
                elif self._clock() >= self._settle_until:
                    self._judge(rms, still)
            except Exception as e:                             # noqa: BLE001 — the watcher never dies
                if time.monotonic() - self._watch_said > 60.0:
                    self._watch_said = time.monotonic()
                    self.say(f"The hold watcher: {type(e).__name__}: {e}", "warning")
                self._stop.wait(1.0)

    def _judge(self, rms, still=None) -> None:
        """One window's verdict (the motor current minus its own 100 ms average): with auto-revert on and nothing of
        the tuner's running, every watched joint that buzzes gets the XML's gains (and its speed estimate) back. The
        limit follows what the joint is DOING (2026-12-01): holding through its speed loop — IDLE disabled, an error's
        hold, or commanded still all through the window in EXEC / JOG / RTI / SOFT_RTI (`still`: per joint) — the
        hold's limit; moving, or in freedrive (IDLE enabled with gravity compensation: a current command, the speed
        loop not in use), the motion limit. Never in homing or flashing."""
        if not self.auto_revert or self.busy:
            return
        state, mode = self.state()
        if mode not in REST_MODES and mode not in MOVE_MODES:
            return
        free = mode == "IDLE" and state == "ENABLED" and self.freedrive()
        for j in self.watched_joints():
            if mode in REST_MODES:
                rule = lt.motion_buzz if free else lt.hold_oscillates
            else:
                rule = lt.hold_oscillates if (still is not None and bool(still[j - 1])) else lt.motion_buzz
            if rule(float(rms[j - 1]), self.hold_ref_of(j)):
                self._auto_revert(j, float(rms[j - 1]))

    def _auto_revert(self, joint, rms):
        """The watcher found joint's hold oscillating: the XML's gains (its speed estimate included) back, at once.
        Skipped when an action has the client (that action watches the hold itself; the next window looks again)."""
        if not self.lock.acquire(blocking=False):
            return
        try:
            if self.busy:
                return
            robot = self._client()
            self._revert_locked(robot, joint)
            self._sleep(0.3)
            self._read_locked(robot, joint)
            self._release(robot)
            self.say(f"J{joint}: THE HOLD OSCILLATED — motor current {rms:.0f} mA rms (it holds at "
                     f"{self.hold_ref_of(joint):.1f}). The XML's gains were put back.", "negative")
        except Exception as e:                                 # noqa: BLE001
            self._drop_client()
            self.say(f"J{joint}'s hold oscillates and the XML's gains could NOT be put back ({type(e).__name__}: {e}). "
                     "Press 'Back to the XML's gains', or restart the runtime.", "negative")
        finally:
            self.lock.release()

    # ---- reading, gains ----------------------------------------------------------------------------------------------
    def xml_of(self, joint=None) -> dict:
        return xml_gains(self.xml_cfg, self.joint if joint is None else joint)

    def _read_locked(self, robot, joint=None) -> dict:
        """Read a joint's drive (the caller holds the lock). The selected joint's values are kept for the page; any
        joint's 'tuned' mark is renewed; its hold reference is measured the first time."""
        j = self.joint if joint is None else int(joint)
        params = lt.read_joint(robot, j)
        self.est_kind[j] = params.get(P_EST_KIND)
        if self.own_tune(j, params):
            self.tuned.add(j)
        else:
            self.tuned.discard(j)
        if j not in self.hold_ref:
            self.take_hold_reference(j)
        if j == self.joint:
            self.params = params
            try:
                self.facts = lt.joint_facts(params)
            except ValueError as e:
                self.facts = None
                self.say(f"J{j}: {e} — is the drive answering, with firmware 110?", "warning")
            self.read_seq += 1
        return params

    def select(self, joint) -> None:
        """Another joint: read its drive."""
        joint = int(joint)
        if not 1 <= joint <= self.joint_num:
            raise Refused(f"This robot has joints 1 to {self.joint_num}.")
        with self._action("read") as robot:
            self.joint = joint
            self.params, self.facts = {}, None
            with self._data_lock:
                self.hold_hist.clear()
            self._read_locked(robot)

    def read(self) -> None:
        """Read the selected joint's drive again — and the other joints marked as tuned: an RTI restart since has put
        the XML's gains back on them."""
        with self._action("read") as robot:
            self._read_locked(robot)
            for j in self.tuned_joints():
                if j != self.joint:
                    self._read_locked(robot, j)

    def differs(self, joint=None, params=None) -> list:
        """The gains of a joint that are not the XML's (the selected joint, as last read, by default)."""
        j = self.joint if joint is None else joint
        return differing(gains_of(self.params if params is None else params), self.xml_of(j))

    def kind_of(self, joint=None, params=None):
        """A joint's speed estimate's kind (the drive's parameter 50: EST_KINDS) — from `params` when given, else as
        last read; None when the drive did not say."""
        j = self.joint if joint is None else int(joint)
        k = self.est_kind.get(j) if params is None else params.get(P_EST_KIND)
        return None if k is None else int(k)

    def kind_other(self, joint=None, params=None) -> bool:
        """The joint's speed estimate is not the kind the XML's gains were tuned with (EST_KIND_DEFAULT)."""
        k = self.kind_of(joint, params)
        return k is not None and k != EST_KIND_DEFAULT

    def own_tune(self, joint=None, params=None) -> bool:
        """The joint runs something that is not the XML's: a gain, or another kind of speed estimate."""
        return bool(self.differs(joint, params)) or self.kind_other(joint, params)

    def bandwidth_gains(self, hz) -> tuple:
        """(Kp, Ki) of the current loop for a bandwidth in Hz, from the drive's stored R and L."""
        if self.facts is None:
            raise Refused("Read the drive first.")
        hz = float(hz)
        if not lt.BW_MIN <= hz <= lt.BW_MAX:
            raise Refused(f"A current-loop bandwidth of {lt.BW_MIN:g} to {lt.BW_MAX:g} Hz.")
        return current_pi_gains(self.facts["r_ohm"], self.facts["l_h"], hz)

    def bandwidth_of(self, kp):
        """The current loop's bandwidth in Hz for a Kp, from the drive's stored R and L (None when unknown)."""
        if self.facts is None or kp is None or not self.facts["r_ohm"] > 0 or not self.facts["l_h"] > 0:
            return None
        try:
            return float(current_bandwidth(float(kp), self.facts["r_ohm"], self.facts["l_h"]))
        except (ValueError, ZeroDivisionError):
            return None

    def apply(self, values: dict) -> str:
        """Send the gains that differ from what the drive holds ({set_pid_gains name: value}; None = leave). The hold
        is watched right after: oscillating -> the values from before go back at once. -> "applied", "oscillates" or
        "nothing"."""
        for key, v in values.items():
            if key not in GAIN_KEYS:
                raise Refused(f"{key!r} is not a gain of this page.")
            if v is not None and (not math.isfinite(float(v)) or float(v) < 0.0):
                raise Refused(f"{key}: a number, 0 or above.")
        est = values.get("speed_est")
        if est is not None:
            if float(est) != int(est) or not SPEED_EST_MIN_HZ <= float(est) <= SPEED_EST_MAX_HZ:
                raise Refused(f"The speed estimate: a whole number of Hz, {SPEED_EST_MIN_HZ} to {SPEED_EST_MAX_HZ}.")
            if "speed_est" not in self.xml_of() and not same(est, gains_of(self.params).get("speed_est")):
                raise Refused(f"The robot XML sets no speed estimate for J{self.joint}: add <speed_estimate_hz> to that "
                              "joint first (RTI sends it from there; the tuner puts back only what the XML holds).")
        with self._action("apply") as robot:
            j = self.joint
            now = gains_of(lt.read_joint(robot, j))
            changed = {k: float(v) for k, v in values.items() if v is not None and not same(v, now.get(k))}
            if not changed:
                self.say(f"J{j}: nothing to change — the drive holds these values.")
                return "nothing"
            before = {k: now[k] for k in changed if now.get(k) is not None}
            result = "applied"
            try:
                robot.set_pid_gains(j, **changed)
                self.tuned.add(j)                              # the watcher covers it from here
                self._sleep(lt.HOLD_GAIN_WAIT_S)
                rms = self._hold_one(j, lt.HOLD_CHECK_S)
                if self.at_rest() and lt.hold_oscillates(rms, self.hold_ref_of(j)):
                    robot.set_pid_gains(j, **before)
                    result = "oscillates"
                    self.say(f"J{j}: THE HOLD OSCILLATES with {gains_text(changed)} — motor current {rms:.0f} mA rms "
                             f"(it holds at {self.hold_ref_of(j):.1f}). The values from before are back.", "negative")
                elif rms != rms:
                    self.say(f"J{j}: {gains_text(changed)} applied. {NOT_WATCHED}.", "warning")
                else:
                    self.say(f"J{j}: {gains_text(changed)} applied"
                             + (f"; the hold is quiet ({rms:.1f} mA rms)." if self.at_rest() else
                                " (the hold is not judged while the arm moves)."), "positive")
            finally:
                self._sleep(0.3)                               # the d loop gets changed current gains a few ticks later
                self._read_locked(robot)
                self._release(robot)
            return result

    def set_estimate(self, kind, hz=None) -> str:
        """The selected joint's speed estimate: its KIND (the drive's parameter 50, EST_KINDS: 0 the average of 20
        loops, 1 the PLL — its speed is the integrator: smooth, lags —, 2 the direct PLL — integrator + the
        proportional part: no lag, more noise; every gain in the robot XML was tuned with 2) and, when given, its Hz
        (parameter 51, the PLL's bandwidth: set_pid_gains' speed_est) together. The arm DISABLED: the kind is the
        drive's own value, written to its RAM (gone at the drive's next power-up; the XML cannot hold it yet). The
        order keeps the estimate's lag low in between: to the direct PLL the kind first, to another kind the Hz first.
        The hold is watched right after: oscillating -> both go back at once. -> "applied", "oscillates" or
        "nothing"."""
        try:
            kind = int(kind)
        except (TypeError, ValueError):
            kind = -1
        if kind not in EST_KINDS:
            raise Refused("The speed estimate's kind: " + ", ".join(f"{k} = {t}" for k, t in EST_KINDS.items()) + ".")
        if hz is not None:
            if float(hz) != int(hz) or not SPEED_EST_MIN_HZ <= float(hz) <= SPEED_EST_MAX_HZ:
                raise Refused(f"The speed estimate: a whole number of Hz, {SPEED_EST_MIN_HZ} to {SPEED_EST_MAX_HZ}.")
            if "speed_est" not in self.xml_of() and not same(hz, gains_of(self.params).get("speed_est")):
                raise Refused(f"The robot XML sets no speed estimate for J{self.joint}: add <speed_estimate_hz> to that "
                              "joint first (RTI sends it from there; the tuner puts back only what the XML holds).")
        with self._action("speed estimate") as robot:
            j = self.joint
            self._need_disabled(robot)
            params = lt.read_joint(robot, j)
            kind0, hz0 = params.get(P_EST_KIND), params.get(lt.P_SPEED_PLL)
            if kind0 is None:
                raise Refused(f"J{j}'s drive did not report its speed estimate's kind (parameter 50) — firmware 110?")
            kind0 = int(kind0)
            new_kind = None if kind == kind0 else kind
            new_hz = None if hz is None or same(hz, hz0) else float(hz)
            if new_kind is None and new_hz is None:
                self.say(f"J{j}: nothing to change — its speed estimate is the {EST_KINDS[kind0]}"
                         + (f" at {float(hz0):g} Hz." if hz0 is not None else "."))
                return "nothing"

            def send(k, h):
                steps = []
                if h is not None:
                    steps.append(lambda: robot.set_pid_gains(j, speed_est=h))
                if k is not None:
                    steps.append(lambda: robot.write_drive_parameter(j, P_EST_KIND, k))
                if k == EST_KIND_DEFAULT:
                    steps.reverse()                            # to the direct PLL: the kind first
                for step in steps:
                    step()

            what = (EST_KINDS[kind] if new_kind is not None else f"the {EST_KINDS[kind0]}") + (
                f" at {new_hz:g} Hz" if new_hz is not None else "")
            result = "applied"
            try:
                send(new_kind, new_hz)
                self.est_kind[j] = kind
                self.tuned.add(j)                              # the watcher covers it from here
                self._sleep(lt.HOLD_GAIN_WAIT_S)
                rms = self._hold_one(j, lt.HOLD_CHECK_S)
                if self.at_rest() and lt.hold_oscillates(rms, self.hold_ref_of(j)):
                    send(None if new_kind is None else kind0,
                         None if new_hz is None or hz0 is None else float(hz0))
                    self.est_kind[j] = kind0
                    result = "oscillates"
                    self.say(f"J{j}: THE HOLD OSCILLATES with the speed estimate as {what} — motor current {rms:.0f} "
                             f"mA rms (it holds at {self.hold_ref_of(j):.1f}). The estimate from before is back.",
                             "negative")
                elif rms != rms:
                    self.say(f"J{j}: speed estimate: {what}. {NOT_WATCHED}.", "warning")
                else:
                    self.say(f"J{j}: speed estimate: {what}; the hold is quiet ({rms:.1f} mA rms). A quiet hold does "
                             "not clear it: friction holds the motor still at rest — run the edge test.", "positive")
            finally:
                self._sleep(0.3)
                self._read_locked(robot)
                self._release(robot)
            return result

    def _wait_rest(self, read_speed) -> str:
        """Wait until a joint that may still be moving rests (`read_speed()` deg/s under SPEED_REST_DPS for
        SPEED_REST_S) or the arm is disabled, at most VLIM_REST_WAIT_S: -> "at rest", "disabled" or "still moving"."""
        t_end, since = self._clock() + VLIM_REST_WAIT_S, None
        while self._clock() < t_end:
            if self.state()[0] == "DISABLED":
                return "disabled"
            with contextlib.suppress(Exception):
                if abs(float(read_speed())) < lt.SPEED_REST_DPS:
                    since = self._clock() if since is None else since
                    if self._clock() - since >= lt.SPEED_REST_S:
                        return "at rest"
                else:
                    since = None
            self._sleep(0.01)
        return "still moving"

    def _revert_locked(self, robot, joint, read_speed=None) -> None:
        """The XML's gains to a joint (the caller holds the lock) — its speed estimate in the same command, so a fast
        current loop never meets an estimate it was not tuned with (RTI sends the estimate first; any state).
        `read_speed()` (deg/s) given = the joint may still be MOVING (a guard stopped a test): every gain at once, the
        voltage limit only once it is at rest (2026-12-01: J2's revert cut its limit from 22 to 6 V while it braked into
        the table — at speed the voltage is also what brakes it) or the arm is disabled, at most VLIM_REST_WAIT_S on.
        A joint whose speed estimate is ANOTHER KIND than the XML's gains were tuned with (kind_other): the XML's gains
        WITHOUT the estimate's Hz at once (the Hz belongs to the kind in force: the XML's 60 Hz on the plain PLL is a
        slower estimate than any gain here was tuned with), then the kind's own way back (_kind_back_locked)."""
        gains = self.xml_of(joint)
        other = self.kind_other(joint)
        if other:
            gains = {k: v for k, v in gains.items() if k != "speed_est"}
        if read_speed is None or "vlim" not in gains:
            robot.set_pid_gains(joint, **gains)
        else:
            robot.set_pid_gains(joint, **{k: v for k, v in gains.items() if k != "vlim"})
            how = self._wait_rest(read_speed)
            robot.set_pid_gains(joint, vlim=gains["vlim"])
            if how == "still moving":
                self.say(f"J{joint} was still moving {VLIM_REST_WAIT_S:g} s after the stop: its voltage limit went back "
                         f"to the XML's {gains['vlim'] / 1000.0:g} V all the same.", "warning")
        if other:
            self._kind_back_locked(robot, joint, read_speed)

    def _kind_back_locked(self, robot, joint, read_speed=None) -> None:
        """A joint's speed estimate back to the kind the XML's gains were tuned with, then the XML's Hz (the caller
        holds the lock). The kind is the drive's own value, written only with the arm DISABLED: an ENABLED arm is
        DISABLED for it — once the joint rests, at most VLIM_REST_WAIT_S on; its joints hold meanwhile, as after any
        disable. To the direct PLL the kind goes first, then the Hz: in between the estimate has less lag, never
        more. Says what it did; raises when the robot would not take it."""
        j = int(joint)
        was_enabled = self.state()[0] != "DISABLED"
        try:
            if was_enabled:
                self._wait_rest(read_speed if read_speed is not None else self._joint_readers(robot, j)[1])
                robot.disable()
                t_end = self._clock() + KIND_BACK_WAIT_S
                while self.state()[0] != "DISABLED" and self._clock() < t_end:
                    self._sleep(0.02)
            robot.write_drive_parameter(j, P_EST_KIND, EST_KIND_DEFAULT)
            hz = self.xml_of(j).get("speed_est")
            if hz is not None:
                robot.set_pid_gains(j, speed_est=hz)
        except Exception as e:                                 # a guard's on_fail swallows what this raises: say it
            self.say(f"J{j}: ITS SPEED ESTIMATE COULD NOT BE PUT BACK ({type(e).__name__}: {e}) — it is still the "
                     f"{EST_KINDS.get(self.kind_of(j), 'other kind')}, now with the XML's other gains. Disable the arm "
                     "and press 'Back to the XML's gains'.", "negative")
            raise
        self.est_kind[j] = EST_KIND_DEFAULT
        self.say(f"J{j}: its speed estimate is the {EST_KINDS[EST_KIND_DEFAULT]} again"
                 + (f", at the XML's {hz:g} Hz" if hz is not None else "")
                 + (" — THE ARM WAS DISABLED for that (the estimate's kind is written only with the arm disabled; the "
                    "joints hold). Enable it again when you are ready." if was_enabled else "."), "warning")

    def back_to_xml(self, joint=None) -> None:
        """The XML's gains back on a joint (the selected one by default)."""
        j = self.joint if joint is None else int(joint)
        with self._action("back to the XML") as robot:
            try:
                self._revert_locked(robot, j)
                self._sleep(0.3)
                self.say(f"J{j}: the XML's gains are back ({gains_text(self.xml_of(j))}).", "positive")
            finally:
                self._read_locked(robot, j)
                self._release(robot)

    def save_to_xml(self) -> list:
        """Write the selected joint's gains in force that differ from the XML into the robot XML (each one alone, a
        backup first: save_drive_parameter_to_xml); used from the next start. -> the names saved."""
        with self._action("save to the XML") as robot:
            j = self.joint
            now = gains_of(self._read_locked(robot))
            if self.kind_other(j):
                # the XML cannot hold the kind and RTI does not send it: after a power cycle the drive would run THESE
                # gains on the direct PLL, an estimate they were not tuned with
                raise Refused(f"J{j}'s speed estimate is the {EST_KINDS.get(self.kind_of(j), self.kind_of(j))} "
                              f"(parameter 50 = {self.kind_of(j)}), not the {EST_KINDS[EST_KIND_DEFAULT]} the robot "
                              "XML's gains go with. The XML cannot hold the estimate's kind yet and RTI does not send "
                              "it: gains tuned with it are not saved (a drive that lost power would run them on the "
                              "direct PLL).")
            names = differing(now, self.xml_of(j))
            if not names:
                self.say(f"J{j}: the drive holds the XML's values — nothing to save.")
                return []
            saved = []
            # The XML must never hold a fast current loop with an estimate it was not tuned with, even when a save
            # fails halfway: a LOWER estimate is saved first, a higher one last (a lower estimate is the safe side).
            xml_est = self.xml_of(j).get("speed_est")
            est_first = "speed_est" in names and xml_est is not None and float(now["speed_est"]) < float(xml_est)
            order = sorted(GAINS, key=lambda g: (0 if est_first else 2) if g[1] == "speed_est" else 1)
            try:
                for num, key, _t in order:
                    if key in names:
                        robot.save_drive_parameter_to_xml(j, num, now[key])
                        self.xml_cfg[f"motor_{XML_KEYS[num]}"][j - 1] = now[key]     # this page's copy of the XML
                        saved.append(key)
            finally:
                if differing(now, self.xml_of(j)):
                    self.tuned.add(j)
                else:
                    self.tuned.discard(j)
                self._release(robot)
                if saved:
                    self.say(f"J{j}: saved to the robot XML: {gains_text({k: now[k] for k in saved})} — RTI sends them "
                             "from its next start (they are in force now already).", "positive")
            return saved

    # ---- tests -------------------------------------------------------------------------------------------------------
    def _need_disabled(self, robot):
        state = robot.get_status().get("state")
        if state != "DISABLED":
            raise Refused(f"The robot is {state}: disable it first (a drive's own values are written only while the arm "
                          "is disabled; its joints hold meanwhile).")

    @staticmethod
    def _need_id_zero(joint, params):
        if params.get(lt.P_ID_SETPOINT) != 0:
            raise Refused(f"J{joint}'s Id setpoint is {params.get(lt.P_ID_SETPOINT)} mA, not 0 — set it to 0 first (the "
                          "dashboard's Drive parameters tab, parameter 58).")

    def _session(self, robot, joint, params):
        """A measuring session that starts from the gains in force. When those are not the XML's — or the joint's
        speed estimate was changed here — an oscillating hold puts the XML's gains AND the speed estimate back at once
        (not the session's start: on the arm, J5 with a faster estimate kept oscillating with the XML's gains back),
        and a step is watched also without a gain change."""
        own = self.own_tune(joint, params)
        session = lt.CurrentLoopSession(robot, joint, params=params, hold_rms=self._hold_one, sleep=self._sleep,
                                        clock=self._clock, watch=own,
                                        back_fn=(lambda: self._revert_locked(robot, joint)) if own else None)
        session.hold_start = self.hold_ref_of(joint)
        return session

    def _after_test(self, robot, joint, end):
        """After a session closed: its problems said, the drive read again, and — the last line of defence — a hold that
        still oscillates with gains that are not the XML's gets the XML's."""
        for problem in end.get("problems", ()):
            self.say(f"!! {problem}", "negative")
        params = self._read_locked(robot, joint)
        rms = self._hold_one(joint, lt.HOLD_CHECK_S)
        if (self.at_rest() and lt.hold_oscillates(rms, self.hold_ref_of(joint))
                and self.own_tune(joint, params)):
            self._revert_locked(robot, joint)
            self._sleep(0.3)
            self._read_locked(robot, joint)
            self._release(robot)
            self.say(f"J{joint}: the hold still oscillated after the test ({rms:.0f} mA rms): the XML's gains (its "
                     "speed estimate included) were put back.", "negative")

    def _add_run(self, kind, joint, label, signals, units, x_ms, ys, row=None, note="", folder=None) -> dict:
        self._run_id += 1
        run = {"id": self._run_id, "kind": kind, "joint": int(joint), "label": str(label), "signals": tuple(signals),
               "units": tuple(units), "x": (None if x_ms is None else np.asarray(x_ms, dtype=np.float64)),
               "ys": [np.asarray(y, dtype=np.float64) for y in (ys or ())], "row": row or {}, "note": note,
               "visible": x_ms is not None, "utc": time.strftime("%H:%M:%S", time.gmtime()), "folder": folder}
        self.runs.append(run)
        del self.runs[:-MAX_RUNS]
        self.runs_rev += 1
        return run

    def _add_step_row(self, joint, row, note="") -> dict:
        """A result row of utility/loop_tuning (a step, or why there is none) as a run."""
        state = row.get("state")
        if state == "done":
            if row.get("too_fast"):
                note = (note + f" too fast: {row['too_fast']}").strip()
            if row.get("lost"):
                note = (note + f" {row['lost']} samples lost").strip()
            return self._add_run("step", joint, row["label"], lt.SIGNALS, STEP_UNITS, row["t_ms"],
                                 (row["id_ma"], row["ud_mv"], row["iq_ma"]), row=row, note=note)
        if state == "hold oscillates":
            note = (f"THE HOLD OSCILLATED {row.get('during', '')}: {row.get('hold_current_rms_ma', float('nan')):.0f} mA "
                    "rms — the gains were put back")
        elif state == "not tried":
            note = "not tried"
        else:
            note = f"the recording ended as {state!r}: no data"
        return self._add_run("step", joint, row.get("label", ""), lt.SIGNALS, STEP_UNITS, None, None, row=row, note=note)

    def current_step(self, step_ma=500.0, label="") -> dict | None:
        """One d-axis current step at the gains in force (no torque: the joint does not move), recorded inside the
        drive; the arm DISABLED. The step is made smaller when its first voltage would pass 80 % of the voltage limit.
        -> the run, or None when the hold oscillated."""
        with self._action("current step") as robot:
            j = self.joint
            self._need_disabled(robot)
            params = lt.read_joint(robot, j)
            facts = lt.joint_facts(params)
            self._need_id_zero(j, params)
            step = lt.unclipped_step(lt.bounded_step(step_ma, facts["ilim_ma"]), [(facts["kpiq"], facts["kiiq"])],
                                     params[lt.P_VLIM])
            entry = {"label": label or f"{facts['bandwidth_hz']:.0f} Hz, KPV {facts['kpv']:.4g}", "kp": facts["kpiq"],
                     "ki": facts["kiiq"], "kpv": facts["kpv"], "bandwidth_hz": facts["bandwidth_hz"]}
            session = self._session(robot, j, params)
            run, row = None, None
            try:
                row = lt.measure_step(session, step, entry)
                run = self._add_step_row(j, row)
            except lt.HoldOscillates as h:
                self._add_step_row(j, {**entry, "state": "hold oscillates", "during": h.when,
                                       "hold_current_rms_ma": h.now, "hold_start_rms_ma": h.start})
                self.say(f"J{j}: THE HOLD OSCILLATED {h.when} ({h.now:.0f} mA rms): the step was taken away and the "
                         "XML's gains put back.", "negative")
            finally:
                self._after_test(robot, j, session.close())
            if run is not None and row is not None and row.get("state") == "done":
                run["folder"] = lt.save_results(self.out_root, j, facts, [row])
                self.say(f"J{j}: a {step} mA current step at {entry['label']} — {lt.format_row(row).strip()[:160]}",
                         "positive")
            return run

    def sweep(self, text=DEFAULT_SWEEP, step_ma=500.0, kpv=None, repeats=1) -> list:
        """The automatic sweep (what api_tests/83_current_loop.py does): each entry of `text` — "asfound", "now" or a
        current-loop bandwidth in Hz, rising — set on both current loops, the hold checked, a step recorded; it ends
        at the first that is too fast or whose hold oscillates. `kpv`: a LOWER speed gain set with every entry. At the
        end the gains it started with are back. The arm DISABLED. -> the result rows."""
        words = lt.parse_bandwidths(text)
        with self._action("sweep") as robot:
            j = self.joint
            self._need_disabled(robot)
            params = lt.read_joint(robot, j)
            facts = lt.joint_facts(params)
            self._need_id_zero(j, params)
            if kpv is not None and not 0.0 < float(kpv) <= facts["kpv"] * (1.0 + 1e-9):
                raise Refused(f"The sweep's KPV: above 0 and at most the KPV in force ({facts['kpv']:g}) — it only "
                              "lowers the speed gain.")
            plan = lt.plan_entries(words, facts, kpv=(None if kpv is None else float(kpv)))
            step = lt.unclipped_step(lt.bounded_step(step_ma, facts["ilim_ma"]),
                                     [(e["kp"], e["ki"]) for e in plan if e["kp"] is not None], params[lt.P_VLIM])
            session = self._session(robot, j, params)
            results: list = []
            self.say(f"J{j}: sweep {', '.join(e['label'] for e in plan)} with a {step} mA step"
                     + (f", KPV {float(kpv):g}" if kpv is not None else "") + " …")
            try:
                results = lt.run_sweep(session, plan, step, repeats=repeats,
                                       on_result=lambda row: self._add_step_row(j, row),
                                       should_stop=lambda: self.stop_requested)
            finally:
                self._after_test(robot, j, session.close())
            folder = lt.save_results(self.out_root, j, facts, results)
            done = [r for r in results if r.get("state") == "done"]
            ended = next((r for r in results if r.get("state") == "hold oscillates" or r.get("too_fast")), None)
            self.say(f"J{j}: sweep done — {len(done)} step(s) recorded"
                     + (f"; it ended at {ended['label']} ("
                        + ("the hold oscillated" if ended.get("state") == "hold oscillates" else "too fast") + ")"
                        if ended else "")
                     + f". The gains it started with are back. Saved: {os.path.basename(folder)}", "positive")
            return results

    def record(self, signals=DEFAULT_RECORD, divider=1, trigger="now", level=0, pretrigger=0, timeout=10.0,
               label="") -> dict | None:
        """A plain recording of three of the drive's signals (1024 samples, one every `divider` loops of 160 us),
        started now or when the first signal passes `level`. Changes nothing: any state, any mode. -> the run, or None
        when it ended without data."""
        with self._action("record") as robot:
            j = self.joint
            cap = lt.record(robot, j, signals, divider, trigger, level, pretrigger, timeout)
            if cap.get("state") != "done":
                self.say(f"J{j}: the recording ended as {cap.get('state')!r} — no data"
                         + (" (the first signal never passed the level)." if trigger != "now" else "."), "warning")
                return None
            span_ms = 1024 * int(divider) * lt.LOOP_S * 1e3
            label = label or f"{'/'.join(cap['signals'])} {span_ms:.0f} ms"
            folder = lt.save_record(self.out_root, j, cap, label)
            run = self._add_run("record", j, label, cap["signals"], cap["units"],
                                np.asarray(cap["time_s"], dtype=np.float64) * 1e3, cap["channels"],
                                note=(f"{cap['lost']} samples lost" if cap.get("lost") else ""), folder=folder)
            self.say(f"J{j}: recorded {', '.join(cap['signals'])} over {span_ms:.0f} ms.", "positive")
            return run

    def motion_test(self, distance_deg=10.0, speed_pct=30.0, label="") -> dict | None:
        """The selected joint moves `distance_deg` (the other way when a soft limit is near) and back at speed share
        `speed_pct` % (the planner's time scale: speed_pct x EXEC's speed limit, its square x the acceleration limit),
        while its drive records the position error, the torque current and the speed — how the gains in force follow
        a move. The arm ENABLED and homed, in IDLE or EXEC (from IDLE,
        EXEC is entered for the test and left after). Every other joint holds where it is. -> the run, or None when
        the recording had no data."""
        d, sp = float(distance_deg), float(speed_pct)
        if not 1.0 <= d <= lt.MOTION_MAX_DEG:
            raise Refused(f"The motion test's distance: 1 to {lt.MOTION_MAX_DEG:g} degrees.")
        if not 1.0 <= sp <= lt.MOTION_MAX_SPEED_PCT:
            raise Refused(f"The motion test's speed: 1 to {lt.MOTION_MAX_SPEED_PCT:g} % of the joint's limits.")
        with self._action("motion test") as robot:
            j = self.joint
            st = robot.get_status()
            if st.get("state") != "ENABLED":
                raise Refused("Enable the arm first: the joint moves.")
            if st.get("homed") is not True:
                raise Refused("Home the arm first.")
            mode = st.get("mode")
            if mode not in ("IDLE", "EXEC"):
                raise Refused(f"The robot is in {mode}: the motion test runs from IDLE or EXEC.")
            cfg = self.xml_cfg
            try:
                gear = float(cfg["gear_ratio"][j - 1])
                bits = int(cfg.get("motor_encoder", [14] * self.joint_num)[j - 1])
                v_dps = math.degrees(float(cfg["exec_velocity_limit"][j - 1])) * sp / 100.0
                a_dps2 = math.degrees(float(cfg["exec_acceleration_limit"][j - 1])) * (sp / 100.0) ** 2
                jl = cfg.get("exec_jerk_limit")
                j_dps3 = (math.degrees(float(jl[j - 1])) * (sp / 100.0) ** 3) if jl is not None else None
                lo = math.degrees(float(cfg["software_joint_limit_negative"][j - 1]))
                hi = math.degrees(float(cfg["software_joint_limit_positive"][j - 1]))
            except (KeyError, IndexError, TypeError, ValueError) as e:
                raise Refused(f"The robot's configuration lacks what the motion test needs ({e}).") from None
            current = self._motor_current()
            if current is None:
                raise Refused(f"{NOT_WATCHED}: the motion test needs its guard — run the tuner on the robot.")
            ext, ext_limit = self._contact_watch(j, "motion test")
            start = [float(x) for x in robot.get_joints()]
            ways = []
            for s in (1.0, -1.0):
                with contextlib.suppress(ValueError):
                    ways.append((s, lt.motion_target(start, j, d, lo, hi, signs=(s,))))
            if not ways:
                lt.motion_target(start, j, d, lo, hi)          # raises the soft limits' reason
            _sign, target, _clr, _link = self._table_way(j, start, ways, f"{d:g}° motion test")
            divider = lt.motion_divider(d, v_dps, a_dps2, j_dps3=j_dps3)
            facts = lt.joint_facts(lt.read_joint(robot, j))
            read_speed = self._joint_readers(robot, j)[1]
            cmd = self._commanded_speed()
            guard = lt.MotionGuard(self.hold_ref_of(j), lambda: current[j - 1],
                                   stop_fn=lambda: self._guard_client().stop(wait=False),
                                   disable_fn=lambda: self._guard_client().disable(wait=False),
                                   sleep=self._sleep, clock=self._clock,
                                   still_fn=(None if cmd is None else (lambda: abs(float(cmd[j - 1])) < 1e-6)),
                                   ext_fn=lambda: ext[j - 1], ext_limit=ext_limit)
            self._guard = guard
            entered, cap = False, None
            try:
                if mode != "EXEC":
                    robot.enter_exec_mode(wait=True)
                    entered = True
                guard.baseline()                               # the external torque at rest, before the move
                if self._guard_threads:
                    guard.start()
                cap = lt.run_motion(robot, j, start, target, sp, divider, sleep=self._sleep, clock=self._clock,
                                    abort=lambda: guard.tripped is not None,
                                    on_fail=lambda: (self._revert_locked(robot, j, read_speed)
                                                     if guard.tripped is not None else None))
            except Exception:
                if guard.tripped is None:
                    raise
            finally:
                guard.close()
                self._guard = None
                if entered:
                    with contextlib.suppress(Exception):
                        robot.enter_idle_mode(wait=True)
                self._release(robot)
            if guard.tripped is not None:
                with contextlib.suppress(Exception):
                    self._read_locked(robot, j)
                note = (f"STOPPED by the motion guard: {guard.what()} — the XML's gains are back"
                        + (f"; the arm was DISABLED (the {guard.kind} went on)" if guard.disabled else ""))
                self._add_run("motion", j, label or "motion test", MOTION_SHOWN, MOTION_UNITS, None, None,
                              row={"state": "stopped", "kp": facts["kpiq"], "ki": facts["kiiq"], "kpv": facts["kpv"],
                                   "bandwidth_hz": facts["bandwidth_hz"], "speed_pll_hz": facts.get("speed_pll_hz"),
                                   "stopped_by": guard.kind},
                              note=note)
                self.say(f"J{j}: THE MOTION TEST WAS STOPPED — {guard.what()}. The XML's gains are back"
                         + (f"; the arm was DISABLED because the {guard.kind} went on" if guard.disabled else "")
                         + (". LOOK AT THE ARM: did it touch something?" if guard.kind == "contact" else "."),
                         "negative")
                return None
            if cap is None or cap.get("state") != "done":
                self.say(f"J{j}: the motion test's recording ended as {(cap or {}).get('state')!r} — no data (the joint "
                         "moved and is back).", "warning")
                return None
            dpt = lt.joint_deg_per_tick(gear, bits)
            t = np.asarray(cap["time_s"], dtype=np.float64)
            ch = [np.asarray(c, dtype=np.float64) for c in cap["channels"]]
            err, iq, speed = ch[0] * dpt, ch[1], ch[2] * dpt
            m = la.motion_metrics(t, err, speed, iq, resolution=dpt, mean_samples=lt.staircase_samples(divider))
            onset = m.get("onset_s", 0.0) if "error" not in m else 0.0
            label = label or (f"{facts['bandwidth_hz']:.0f} Hz, KPV {facts['kpv']:.4g}"
                              + (f", est. {facts['speed_pll_hz']:.0f} Hz" if facts.get("speed_pll_hz") else ""))
            row = {"label": label, "kp": facts["kpiq"], "ki": facts["kiiq"], "kpv": facts["kpv"],
                   "bandwidth_hz": facts["bandwidth_hz"], "speed_pll_hz": facts.get("speed_pll_hz"), "state": "done",
                   "est_kind": facts.get("est_kind"), "kiv": facts.get("kiv"), "kpp": facts.get("kpp"),
                   "motion": m, "distance_deg": target[j - 1] - start[j - 1], "speed_pct": sp,
                   "lost": cap.get("lost", 0)}
            folder = lt.save_record(self.out_root, j, {**cap, "channels": [err, iq, speed], "signals": list(MOTION_SHOWN),
                                                       "units": list(MOTION_UNITS)}, label, kind="motion",
                                    extra={"row": {k: v for k, v in row.items() if k != "motion"},
                                           "resolution_deg": dpt})
            run = self._add_run("motion", j, label, MOTION_SHOWN, MOTION_UNITS, (t - onset) * 1e3, (err, iq, speed),
                                row=row, note=(f"{cap['lost']} samples lost" if cap.get("lost") else ""), folder=folder)
            restless = "error" not in m and lt.motion_buzz(m["iq_noise_rms"], self.hold_ref_of(j))
            if restless:
                run["note"] = ("RESTLESS in motion (the drive's record) — " + run["note"]).strip(" —")
            self.say(f"J{j}: motion test {row['distance_deg']:+.0f}° and back at {sp:g} % — {motion_note(m)}"
                     + (" — RESTLESS in motion: the torque current's noise is over the guard's limit (an oscillation "
                        "the guard cannot see at 4 ms sampling, near 250 / 500 Hz?). Put the XML's gains back."
                        if restless else ""),
                     "warning" if ("error" in m or restless) else "positive")
            return run

    # ---- the speed test (2026-12-01) ---------------------------------------------------------------------------------
    def _jog_settings(self) -> tuple:
        """(ramp time s, jerk factor, S-curve) of the robot's jog now (RTI's shared memory: the robot's settings, shared
        with the dashboard — read, never changed here), or the shipped defaults where there is none (a net's
        stand-in)."""
        if self._state_fn is None:
            try:
                rti = self._shm().rti
                ramp, jf = float(rti["jog_accel_time"][0]), float(rti["jog_jerk_factor"][0])
                if ramp > 0 and jf > 0:
                    return ramp, jf, int(rti["jog_profile_idx"][0]) == 1
            except Exception:                                  # noqa: BLE001 — the defaults then
                pass
        return lt.JOG_DEFAULTS

    def _joint_readers(self, robot, j) -> tuple:
        """(position deg, speed deg/s, commanded position deg) readers of joint j: RTI's shared memory (every tick; the
        filtered speed; the commanded position = the jog's target), or the robot's answers where there is none (the
        speed from successive positions; the commanded position from `get_joints_commanded` when the robot has it, else
        the measured one)."""
        if self._state_fn is None:
            try:
                jd = self._shm().joint
                pos, spd, cmd = jd["joint_position"], jd["joint_speed_filtered"], jd["joint_position_commanded"]
                return ((lambda: math.degrees(float(pos[j - 1]))), (lambda: math.degrees(float(spd[j - 1]))),
                        (lambda: math.degrees(float(cmd[j - 1]))))
            except Exception:                                  # noqa: BLE001 — the robot's answers then
                pass
        last = {"t": None, "q": 0.0, "v": 0.0}

        def read_deg():
            q, t = float(robot.get_joints()[j - 1]), self._clock()
            if last["t"] is not None and t > last["t"]:
                last["v"] = (q - last["q"]) / (t - last["t"])
            last["t"], last["q"] = t, q
            return q

        def read_speed():
            read_deg()
            return last["v"]
        get_cmd = getattr(robot, "get_joints_commanded", None)
        read_cmd = (lambda: float(get_cmd()[j - 1])) if get_cmd is not None else read_deg
        return read_deg, read_speed, read_cmd

    def speed_preview(self, speed_pct, distance_deg=None, joint=None, record="voltage") -> dict:
        """The speed test's plan for a joint (the selected one) without moving anything: utility/loop_tuning.speed_plan
        at speed_pct % of the joint's speed limit (the robot XML's <joint_velocity_limit>, the jog's top speed) with the
        jog's acceleration (its limit / the jog's ramp time, never above <joint_acceleration_limit>), + the jog's
        settings; {"error": why} when it cannot run. `record` "ripple": the automatic distance cruises RIPPLE_CRUISE_S
        (its record covers the cruise)."""
        j = self.joint if joint is None else int(joint)
        try:
            v_lim = math.degrees(float(self.xml_cfg["joint_velocity_limit"][j - 1]))
            a_raw = float(self.xml_cfg["joint_acceleration_limit"][j - 1])
            sp = float(speed_pct)
        except (KeyError, IndexError, TypeError, ValueError) as e:
            return {"error": f"the joint's speed limits are not known ({e})"}
        if not 1.0 <= sp <= lt.SPEED_MAX_PCT:
            return {"error": f"the speed: 1 to {lt.SPEED_MAX_PCT:g} % of the joint's limit"}
        a_lim = math.degrees(a_raw) if math.isfinite(a_raw) and a_raw > 0 else math.inf
        ramp, jf, scurve = self._jog_settings()
        try:
            plan = lt.speed_plan(v_lim * sp / 100.0, min(v_lim / ramp, a_lim), jf, scurve, distance_deg,
                                 cruise_s=lt.RIPPLE_CRUISE_S if record == "ripple" else None)
        except ValueError as e:
            return {"error": str(e)}
        return {**plan, "joint": j, "speed_pct": sp, "v_lim_dps": v_lim, "jog_ramp_s": ramp, "jog_jerk_factor": jf,
                "jog_scurve": scurve}

    def _speed_way(self, j, start, plan, lo, hi) -> tuple:
        """The speed test's direction from `start`: up where its soft limits leave room (less SPEED_MARGIN_DEG), else
        down, and only a way whose sweep keeps the arm clear of the table (_table_way). -> (direction, clearance m,
        link); Refused with the soft limits' or the table's reason."""
        ways = []
        for s in (1, -1):
            with contextlib.suppress(ValueError):
                d = lt.speed_direction(start[j - 1], plan["total_deg"], lo, hi, signs=(s,))
                end = list(start)
                end[j - 1] = start[j - 1] + d * plan["total_deg"]
                ways.append((d, end))
        if not ways:
            try:
                lt.speed_direction(start[j - 1], plan["total_deg"], lo, hi)
            except ValueError as e:
                raise Refused(f"J{j}: {e} — move it toward the middle of its range, or ask for less distance.") from None
        d, _end, clr, link = self._table_way(j, start, ways, f"{plan['total_deg']:.0f}° speed test")
        return d, clr, link

    def sweep_note(self, kind, speed_pct=None, distance_deg=None, record="voltage") -> str:
        """For the page's Move dialog: how far above the table the arm stays over the test's sweep from where it is now
        ("speed": speed_pct + distance_deg as speed_test takes them; "motion": distance_deg) — or why it would be
        refused. Never raises; moves nothing."""
        from utility import table_check as tc
        j = self.joint
        try:
            with self.lock:
                start = [float(x) for x in self._client().get_joints()]
            lo = math.degrees(float(self.xml_cfg["software_joint_limit_negative"][j - 1]))
            hi = math.degrees(float(self.xml_cfg["software_joint_limit_positive"][j - 1]))
            if kind == "speed":
                plan = self.speed_preview(speed_pct, distance_deg, record=record)
                if "error" in plan:
                    return f"J{j}: {plan['error']}."
                d, clr, link = self._speed_way(j, start, plan, lo, hi)
                way = "up" if d > 0 else "down"
            else:
                ways = []
                for s in (1.0, -1.0):
                    with contextlib.suppress(ValueError):
                        ways.append((s, lt.motion_target(start, j, float(distance_deg), lo, hi, signs=(s,))))
                if not ways:
                    return f"J{j}: no room for {float(distance_deg):g}° either way inside its soft limits."
                d, _end, clr, link = self._table_way(j, start, ways, f"{float(distance_deg):g}° motion test")
                way = "+" if d > 0 else "-"
        except Refused as e:
            return f"REFUSED: {e}"
        except Exception as e:                                 # noqa: BLE001 — the dialog says it; the test checks again
            return f"The table check could not run here ({type(e).__name__}: {e}); the test checks again before it moves."
        return (f"Table check: J{j} goes {way} first; the arm's lowest point over the whole sweep is {clr * 1e3:.0f} mm "
                f"above the table (the {link}; at least {tc.CLEARANCE_M * 1e3:.0f} mm is kept). Anything else on the "
                "table is NOT checked.")

    def _back_to_start(self, robot, j, start) -> None:
        """A jog ends within a few tenths of a degree of where it began: put the joint back EXACTLY, slowly (EXEC at 10
        %), when it is more than 0.2 deg off — unless the move's path would come too near the table (then it says so
        and leaves the joint where it is)."""
        from utility import table_check as tc
        q = [float(x) for x in robot.get_joints()]
        if abs(q[j - 1] - start[j - 1]) <= 0.2:
            return
        try:
            clr, _i, link = self._table_clearance(tc.line_sweep(q, start))
        except Refused as e:
            self.say(f"J{j} is {q[j - 1] - start[j - 1]:+.1f}° off its start: NOT moved back ({e}).", "warning")
            return
        if clr < tc.CLEARANCE_M:
            self.say(f"J{j} is {q[j - 1] - start[j - 1]:+.1f}° off its start; the move back would bring the {link} to "
                     f"{clr * 1e3:.0f} mm above the table: NOT moved — move it yourself.", "warning")
            return
        robot.enter_exec_mode(wait=True)
        try:
            robot.move_joints(list(start), speed=10)
        finally:
            robot.enter_idle_mode(wait=True)

    def speed_test(self, speed_pct=lt.SPEED_DEFAULT_PCT, distance_deg=None, label="", record="voltage") -> dict | None:
        """The selected joint JOGS out at `speed_pct` % of its speed limit and back (utility/loop_tuning.run_speed;
        `distance_deg` None = the ramps + a short cruise, up where there is room, else down) while its drive records its
        speed and the d / q voltages — where the voltage limit caps its speed. The arm ENABLED, homed, in IDLE; JOG is
        entered for the test and left after; the joint ends where it began. The motion guard watches the motor current
        (a buzz: jog_stop from the guard's own connection, the XML's gains back). -> the run, or None (the guard, or no
        data). `record` "ripple" (2026-12-02, T4): the drive records the speed, the torque current and the position
        error at ~1 kHz from the moment the jog reaches its cruise (lt.RIPPLE_SIGNALS) instead of the voltages — a run
        of kind "ripple" with lt.ripple_metrics."""
        sp = self._speed_args(speed_pct, distance_deg, record)
        with self._action("speed test") as robot:
            return self._speed_locked(robot, sp, distance_deg, label, record)[0]

    @staticmethod
    def _speed_args(speed_pct, distance_deg, record) -> float:
        """The speed test's arguments checked: -> the speed in %; Refused with what is wrong."""
        sp = float(speed_pct)
        if record not in SPEED_RECORDS:
            raise Refused(f"The speed test records {' or '.join(SPEED_RECORDS)}, not {record!r}.")
        if not 1.0 <= sp <= lt.SPEED_MAX_PCT:
            raise Refused(f"The speed test's speed: 1 to {lt.SPEED_MAX_PCT:g} % of the joint's speed limit.")
        if distance_deg is not None and not 1.0 <= float(distance_deg) <= lt.SPEED_MAX_DEG:
            raise Refused(f"The speed test's distance: 1 to {lt.SPEED_MAX_DEG:g} degrees, or empty (automatic).")
        return sp

    def _speed_locked(self, robot, sp, distance_deg, label, record) -> tuple:
        """speed_test's body (the caller holds the action): one jog out and back with its record. -> (the run or None,
        what stopped it — "" or the guard's kind, "buzz" / "contact" —, the ripple run kept from a stopped test or
        None). The edge test runs it once per step."""
        j = self.joint
        st = robot.get_status()
        if st.get("state") != "ENABLED":
            raise Refused("Enable the arm first: the joint moves.")
        if st.get("homed") is not True:
            raise Refused("Home the arm first.")
        if st.get("mode") != "IDLE":
            raise Refused(f"The robot is in {st.get('mode')}: the speed test runs from IDLE.")
        plan = self.speed_preview(sp, distance_deg, record=record)
        if "error" in plan:
            raise Refused(f"J{j}: {plan['error']}.")
        cfg = self.xml_cfg
        try:
            gear = float(cfg["gear_ratio"][j - 1])
            bits = int(cfg.get("motor_encoder", [14] * self.joint_num)[j - 1])
            sign = 1.0 - 2.0 * float(cfg.get("motor_dir", [0] * self.joint_num)[j - 1])
            lo = math.degrees(float(cfg["software_joint_limit_negative"][j - 1]))
            hi = math.degrees(float(cfg["software_joint_limit_positive"][j - 1]))
        except (KeyError, IndexError, TypeError, ValueError) as e:
            raise Refused(f"The robot's configuration lacks what the speed test needs ({e}).") from None
        current = self._motor_current()
        if current is None:
            raise Refused(f"{NOT_WATCHED}: the speed test needs its guard — run the tuner on the robot.")
        ext, ext_limit = self._contact_watch(j, "speed test")
        start = [float(x) for x in robot.get_joints()]
        direction, _clr, _link = self._speed_way(j, start, plan, lo, hi)
        dpt = lt.joint_deg_per_tick(gear, bits)
        if record == "ripple":
            signals, divider, pre = lt.RIPPLE_SIGNALS, lt.RIPPLE_DIVIDER, lt.RIPPLE_PRETRIGGER
            trig, level = lt.ripple_trigger(plan["v_dps"], dpt, direction * sign)
        else:
            signals, divider, pre, trig, level = lt.SPEED_SIGNALS, lt.speed_divider(plan["move_s"]), 0, "now", 0
        facts = lt.joint_facts(lt.read_joint(robot, j))
        read_deg, read_speed, read_cmd = self._joint_readers(robot, j)
        cmd = self._commanded_speed()
        guard = lt.MotionGuard(self.hold_ref_of(j), lambda: current[j - 1],
                               stop_fn=lambda: self._guard_client().jog_stop(),
                               disable_fn=lambda: self._guard_client().disable(wait=False),
                               sleep=self._sleep, clock=self._clock,
                               still_fn=(None if cmd is None else (lambda: abs(float(cmd[j - 1])) < 1e-6)),
                               ext_fn=lambda: ext[j - 1], ext_limit=ext_limit)
        self._guard = guard
        entered, cap = False, None
        try:
            robot.enter_jog_mode(wait=True)
            entered = True
            guard.baseline()                               # the external torque at rest, before the jog
            if self._guard_threads:
                guard.start()
            cap = lt.run_speed(robot, j, start[j - 1], direction, sp, plan["go_deg"], plan["ramp_deg"], divider,
                               read_deg, read_speed, sleep=self._sleep, clock=self._clock, read_cmd_deg=read_cmd,
                               signals=signals, trigger=trig, level=level, pretrigger=pre,
                               abort=lambda: guard.tripped is not None,
                               on_fail=lambda: (self._revert_locked(robot, j, read_speed)
                                                if guard.tripped is not None else None))
        except Exception:
            if guard.tripped is None:
                raise
        finally:
            guard.close()
            self._guard = None
            if entered:
                with contextlib.suppress(Exception):
                    robot.enter_idle_mode(wait=True)
            if cap is not None and guard.tripped is None:
                with contextlib.suppress(Exception):
                    self._back_to_start(robot, j, start)
            self._release(robot)
        row0 = {"kp": facts["kpiq"], "ki": facts["kiiq"], "kpv": facts["kpv"], "bandwidth_hz": facts["bandwidth_hz"],
                "speed_pll_hz": facts.get("speed_pll_hz"), "est_kind": facts.get("est_kind"),
                "kiv": facts.get("kiv"), "kpp": facts.get("kpp"), "speed_pct": sp, "asked_dps": plan["v_dps"],
                "distance_deg": direction * plan["total_deg"], "vlim_mv": facts["vlim_mv"],
                "jog_ramp_s": plan["jog_ramp_s"], "jog_jerk_factor": plan["jog_jerk_factor"],
                "jog_scurve": plan["jog_scurve"]}
        if guard.tripped is not None:
            with contextlib.suppress(Exception):
                self._read_locked(robot, j)
            note = (f"STOPPED by the motion guard: {guard.what()} — the XML's gains are back"
                    + (f"; the arm was DISABLED (the {guard.kind} went on)" if guard.disabled else ""))
            kept = None
            if record == "ripple":                         # the drive's record ended inside run_speed: keep it
                with contextlib.suppress(Exception):       # (2026-12-02: J4 tripped the guard at 75 %; what
                    c2 = robot.get_drive_capture()         # tripped it is what the record shows)
                    if c2.get("state") == "done":
                        kept = self._ripple_run(j, c2, np.asarray(c2["time_s"], dtype=np.float64),
                                                [np.asarray(c, dtype=np.float64) for c in c2["channels"]], dpt,
                                                sign, gear, plan, {**row0, "state": "stopped",
                                                                   "stopped_by": guard.kind}, label, sp, facts,
                                                note=note)
            if kept is None:
                self._add_run("speed", j, label or "speed test", SPEED_SHOWN, SPEED_UNITS, None, None,
                              row={**row0, "state": "stopped", "stopped_by": guard.kind}, note=note)
            self.say(f"J{j}: THE SPEED TEST WAS STOPPED — {guard.what()}. The XML's gains are back"
                     + (f"; the arm was DISABLED because the {guard.kind} went on" if guard.disabled else "")
                     + (". LOOK AT THE ARM: did it touch something?" if guard.kind == "contact" else "")
                     + ". The joint is where the jog braked: move it back yourself."
                     + (f" Its ripple record up to the stop is kept — {ripple_note(kept['row']['ripple'])}"
                        if kept is not None else ""), "negative")
            return None, guard.kind, kept
        if cap is None or cap.get("state") != "done":
            self.say(f"J{j}: the speed test's recording ended as {(cap or {}).get('state')!r} — no data (the joint "
                     "moved and is back)."
                     + (f" The ripple record starts as the joint passes {100 * lt.RIPPLE_TRIGGER_SHARE:.0f} % of the "
                        "speed asked: it never got there — its voltage limit caps it lower? Ask for less speed, or "
                        "look at the voltage record." if record == "ripple" and (cap or {}).get("state") == "timeout"
                        else ""), "warning")
            return None, "", None
        t = np.asarray(cap["time_s"], dtype=np.float64)
        ch = [np.asarray(c, dtype=np.float64) for c in cap["channels"]]
        if record == "ripple":
            return self._ripple_run(j, cap, t, ch, dpt, sign, gear, plan, row0, label, sp, facts), "", None
        speed, uq, ud = ch[0] * dpt * sign, ch[1], ch[2]
        u = np.hypot(uq, ud)
        m = lt.speed_metrics(t, speed, uq, ud, facts["vlim_mv"], plan["v_dps"])
        label = label or f"{sp:g} %, {facts['vlim_mv'] / 1000.0:g} V"
        row = {**row0, "label": label, "state": "done", "speed": m, "lost": cap.get("lost", 0)}
        folder = lt.save_record(self.out_root, j, {**cap, "channels": [speed, u, uq], "signals": list(SPEED_SHOWN),
                                                   "units": list(SPEED_UNITS)}, label, kind="speed",
                                extra={"row": {k: v for k, v in row.items() if k != "speed"}, "resolution_deg": dpt})
        run = self._add_run("speed", j, label, SPEED_SHOWN, SPEED_UNITS, t * 1e3, (speed, u, uq), row=row,
                            note=(f"{cap['lost']} samples lost" if cap.get("lost") else ""), folder=folder)
        capped = "error" not in m and m.get("at_limit_pct", 0.0) >= 5.0
        self.say(f"J{j}: speed test {sp:g} % ({plan['v_dps']:.0f}°/s asked) — {speed_note(m)}"
                 + (" — THE VOLTAGE LIMIT CAPS THE SPEED HERE." if capped else ""),
                 "warning" if ("error" in m or capped) else "positive")
        return run, "", None

    # ---- the edge test (2026-12-02) ----------------------------------------------------------------------------------
    def edge_preview(self, speed_pct=lt.EDGE_SPEED_PCT, max_factor=lt.EDGE_MAX_FACTOR, step=lt.EDGE_STEP) -> dict:
        """The edge test's plan without moving anything: {"steps": the speed gains it would try from the one last read,
        "plan": speed_preview at that speed with the ripple record}, or {"error": why}."""
        try:
            sp = float(speed_pct)
            if not 1.0 <= sp <= lt.EDGE_MAX_SPEED_PCT:
                return {"error": f"the edge test's speed: 1 to {lt.EDGE_MAX_SPEED_PCT:g} % of the joint's limit (slow: "
                                 "it is about the loop, not the speed)"}
            kpv = None if self.facts is None else self.facts.get("kpv")
            if kpv is None:
                return {"error": "read the drive first"}
            steps = lt.edge_steps(kpv, step, max_factor)
        except (TypeError, ValueError) as e:
            return {"error": str(e)}
        plan = self.speed_preview(sp, None, record="ripple")
        if "error" in plan:
            return {"error": plan["error"]}
        return {"steps": steps, "plan": plan}

    def edge_test(self, speed_pct=lt.EDGE_SPEED_PCT, max_factor=lt.EDGE_MAX_FACTOR, step=lt.EDGE_STEP,
                  label="") -> dict | None:
        """The selected joint's stability edge IN MOTION — the number its speed loop is designed from. A hold cannot
        show it: at rest friction holds the motor still, and a tune that is quiet in the hold can buzz as soon as the
        joint moves (J1, J4, J5 on the arm). So the joint jogs slowly out and back (speed_test's jog with the ripple
        record: `speed_pct` % of its speed limit, the automatic distance; its table check, contact stop and motion
        guard) once per step, and from step to step its speed gain KPV goes up by the factor `step`, from the one in
        force to at most `max_factor` times it (utility/loop_tuning.edge_steps; KIV, KPP and everything else stay).
        A step is the EDGE when its record's torque current between lt.BAND_HZ has grown (lt.ring_ma /
        lt.edge_reached), when the hold oscillates right after the new gain, or when the motion guard stops the jog on
        a buzz. The test ends there, or after the last step, at a contact stop, a step without numbers, or Stop
        (`stop_requested`: after the step that is running).
        AFTER: the KPV it started with is back — after a guard's stop the XML's gains are (the guard's own way back).
        The arm ENABLED, homed, in IDLE. -> the run of kind "edge" (row: "steps" [{kpv, factor, ring_ma, band_ma,
        band_hz, line_ma, state}], "edge_kpv" / "quiet_kpv" — the first step at the edge and the last one before it,
        None when there is none —, "kpv_start", "result": one line), or None when not one step ran."""
        sp = self._speed_args(speed_pct, None, "ripple")
        if not sp <= lt.EDGE_MAX_SPEED_PCT:
            raise Refused(f"The edge test's speed: 1 to {lt.EDGE_MAX_SPEED_PCT:g} % of the joint's speed limit (slow: it "
                          "is about the loop, not the speed).")
        try:
            lt.edge_steps(1.0, step, max_factor)
        except (TypeError, ValueError) as e:
            raise Refused(f"{e}.".capitalize()) from None
        with self._action("edge test") as robot:
            j = self.joint
            facts = lt.joint_facts(lt.read_joint(robot, j))
            kpv0 = float(facts["kpv"])
            try:
                kpvs = lt.edge_steps(kpv0, step, max_factor)
            except ValueError as e:
                raise Refused(f"J{j}: {e}.") from None
            self.say(f"J{j}: edge test at {sp:g} % — KPV {', '.join(f'{k:.4g}' for k in kpvs)} (a jog out and back for "
                     "each) …")
            rows: list = []
            base, edge_kpv, ended, changed, guard_stop = None, None, "", False, ""
            try:
                for i, k in enumerate(kpvs):
                    if self.stop_requested:
                        ended = "stopped by you"
                        break
                    row = {"kpv": k, "factor": k / kpv0}
                    if i:
                        robot.set_pid_gains(j, KPV=k)
                        changed = True
                        self.tuned.add(j)                      # the watcher covers it from here
                        self._sleep(lt.HOLD_GAIN_WAIT_S)
                        rms = self._hold_one(j, lt.HOLD_CHECK_S)
                        if self.at_rest() and not self.freedrive() and lt.hold_oscillates(rms, self.hold_ref_of(j)):
                            robot.set_pid_gains(j, KPV=kpv0)
                            changed = False
                            rows.append({**row, "state": "the hold oscillates", "hold_rms_ma": rms})
                            edge_kpv, ended = k, f"the HOLD oscillated at KPV {k:.4g} ({rms:.0f} mA rms)"
                            break
                    run, stopped, kept = self._speed_locked(robot, sp, None, f"{label or 'edge'} KPV {k:.4g}", "ripple")
                    m = ((run or kept or {}).get("row") or {}).get("ripple") or {}
                    if m and "error" not in m:
                        ring = lt.ring_ma(m)
                        row.update({"ring_ma": (ring if ring == ring else None), "band_ma": m["iq_band_ma"],
                                    "band_hz": m["iq_band_hz"], "line_ma": m["iq_line_ma"]})
                    if stopped:
                        guard_stop, changed = stopped, False   # the guard put the XML's gains back
                        rows.append({**row, "state": f"the guard: {stopped}"})
                        if stopped == "buzz":
                            edge_kpv, ended = k, f"the motion guard stopped the jog at KPV {k:.4g} (a buzz)"
                        else:
                            ended = f"a CONTACT stopped the jog at KPV {k:.4g}: no edge from this run"
                        break
                    if run is None or not m or "error" in m or row.get("ring_ma") is None:
                        rows.append({**row, "state": "no numbers"})
                        ended = (f"the step at KPV {k:.4g} gave no numbers"
                                 + (f" ({m['error']})" if m.get("error") else ""))
                        break
                    base = row["ring_ma"] if base is None else base
                    reached = lt.edge_reached(row["ring_ma"], base)
                    rows.append({**row, "state": "rings" if reached else "quiet"})
                    if reached:
                        edge_kpv = k
                        ended = (f"the torque current between {lt.BAND_HZ[0]:.0f} and {lt.BAND_HZ[1]:.0f} Hz grew to "
                                 f"{row['ring_ma']:.0f} mA at KPV {k:.4g} (largest at {m['iq_band_hz']:.0f} Hz; "
                                 f"{base:.0f} mA at the start)")
                        break
            finally:
                try:
                    if changed:
                        robot.set_pid_gains(j, KPV=kpv0)
                except Exception as e:                         # noqa: BLE001 — said loudly, then raised
                    self.say(f"J{j}: THE EDGE TEST COULD NOT PUT KPV {kpv0:.4g} BACK ({type(e).__name__}: {e}) — press "
                             "'Back to the XML's gains'.", "negative")
                    raise
                finally:
                    self._sleep(0.3)
                    with contextlib.suppress(Exception):
                        self._read_locked(robot, j)
                    self._release(robot)
            if not rows:
                self.say(f"J{j}: the edge test did not run a step ({ended or 'nothing to do'}).", "warning")
                return None
            quiet = [r["kpv"] for r in rows if r.get("state") == "quiet"]
            quiet_kpv = quiet[-1] if quiet else None
            if edge_kpv is not None:
                lo, hi = (edge_kpv * x for x in lt.EDGE_DESIGN_SHARE)
                result = (f"EDGE at KPV {edge_kpv:.4g} ({edge_kpv / kpv0:.2f} x the {kpv0:.4g} in force): {ended}"
                          + (f"; the last quiet step: {quiet_kpv:.4g}" if quiet_kpv is not None else
                             " — THE GAIN IN FORCE IS AT ITS EDGE") + f". A speed gain with a margin "
                          f"({lt.EDGE_DESIGN_SHARE[0]:g}-{lt.EDGE_DESIGN_SHARE[1]:g} x the edge): {lo:.3g} to {hi:.3g}")
            elif ended:
                result = f"no edge found: {ended}"
            else:
                first, last = rows[0], rows[-1]
                result = (f"no edge up to KPV {last['kpv']:.4g} ({last['factor']:.2f} x the {kpv0:.4g} in force): the "
                          f"ring current went from {first['ring_ma']:.0f} to {last['ring_ma']:.0f} mA — ask for a "
                          "higher factor to find it")
            back = ("the XML's gains are back (the guard)" if guard_stop else f"KPV {kpv0:.4g} is back")
            row = {"label": label or f"edge {sp:g} %", "state": "done", "kp": facts["kpiq"], "ki": facts["kiiq"],
                   "kpv": kpv0, "kiv": facts.get("kiv"), "kpp": facts.get("kpp"), "bandwidth_hz": facts["bandwidth_hz"],
                   "speed_pll_hz": facts.get("speed_pll_hz"), "est_kind": facts.get("est_kind"),
                   "vlim_mv": facts["vlim_mv"], "speed_pct": sp, "kpv_start": kpv0, "steps": rows,
                   "edge_kpv": edge_kpv, "quiet_kpv": quiet_kpv, "stopped_by": guard_stop, "result": result}
            folder = lt.save_summary(self.out_root, j, "edge", row["label"], row)
            run = self._add_run("edge", j, row["label"], EDGE_SIGNALS, EDGE_UNITS, None, None, row=row,
                                note=back, folder=folder)
            self.say(f"J{j}: edge test — {result}; {back}."
                     + (" LOOK AT THE ARM: did it touch something?" if guard_stop == "contact" else ""),
                     "warning" if (edge_kpv is not None or guard_stop) else "positive")
            return run

    # ---- the loops one at a time: step tests in RTI mode (2026-12-02) -----------------------------------------------
    def _positions_deg(self, robot) -> list:
        """Every joint's measured position, deg: RTI's shared memory, or the robot's answer where there is none."""
        if self._state_fn is None:
            try:
                jd = self._shm().joint
                return [math.degrees(float(x)) for x in jd["joint_position"][:self.joint_num]]
            except Exception:                                  # noqa: BLE001 — the robot's answer then
                pass
        return [float(x) for x in robot.get_joints()]

    def step_plan(self, kind, level_pct=0.0, step=None, sweep=None, facts=None, joint=None, repeats=1) -> dict:
        """A step test's plan, nothing moved: {"kind", "joint", "key", "values" (None = the gains in force), "in_force"
        (the key's value now), "dv" (deg/s) / "dq" (deg) — the step, capped so its first current kick stays under the
        kick share at the LARGEST gain of the sweep —, "capped" (the step asked was larger), "v_base", "profile",
        "travel_deg", "a_max", "j_max", "dpt", "sign", "gear"}. Refused with what is wrong."""
        j = self.joint if joint is None else int(joint)
        if kind not in STEP_KINDS:
            raise Refused(f"A step test is one of {', '.join(STEP_KINDS)}, not {kind!r}.")
        f = facts or self.facts
        if f is None:
            raise Refused("Read the drive first.")
        cfg = self.xml_cfg
        try:
            gear = float(cfg["gear_ratio"][j - 1])
            bits = int(cfg.get("motor_encoder", [14] * self.joint_num)[j - 1])
            sign = 1.0 - 2.0 * float(cfg.get("motor_dir", [0] * self.joint_num)[j - 1])
            v_lim = math.degrees(min(float(cfg["joint_velocity_limit"][j - 1]),
                                     float(cfg.get("rti_velocity_limit", cfg["joint_velocity_limit"])[j - 1])))
            a_max = math.degrees(float(cfg["rti_acceleration_limit"][j - 1])) * lt.STEP_RAMP_SHARE
            j_max = math.degrees(float(cfg["rti_jerk_limit"][j - 1])) * lt.STEP_RAMP_SHARE
        except (KeyError, IndexError, TypeError, ValueError) as e:
            raise Refused(f"The robot's configuration lacks what the step test needs ({e}).") from None
        dpt = lt.joint_deg_per_tick(gear, bits)
        key, values = (None, None)
        if sweep:
            try:
                key, values = lt.parse_sweep(sweep) if isinstance(sweep, str) else (str(sweep[0]).upper(),
                                                                                      [float(v) for v in sweep[1]])
            except ValueError as e:
                raise Refused(str(e)) from None
        gains = {"KPV": f.get("kpv"), "KIV": f.get("kiv"), "KPP": f.get("kpp")}
        if key is not None and kind == "speed" and key == "KPP":
            raise Refused("The speed test runs the speed loop alone: KPP (the position loop) is not in it. Sweep KPV or "
                          "KIV here, KPP in the position test.")
        if key is not None:
            now = gains.get(key)
            if key not in gains or now is None or not now > 0:
                raise Refused(f"J{j}'s drive did not report its {key}: no sweep of it.")
            lo, hi = STEP_SWEEP_RANGE
            bad = [v for v in values if not lo * now <= v <= hi * now * (1 + 1e-9)]
            if bad:
                raise Refused(f"The sweep's {key} values must lie between {lo:g} and {hi:g} x the {now:.4g} in force "
                              f"(a typing slip?): {', '.join(f'{v:.4g}' for v in bad)}.")
        kpv_max = max([gains["KPV"]] + (values if key == "KPV" else []))
        kpp_max = max([gains["KPP"] or 0.0] + (values if key == "KPP" else []))
        try:
            reps = int(repeats)
        except (TypeError, ValueError):
            reps = 0
        if not 1 <= reps <= lt.STEP_MAX_REPEATS or float(repeats) != reps:
            raise Refused(f"Repeats: a whole number, 1 to {lt.STEP_MAX_REPEATS}.")
        lvl = float(level_pct)
        if not 0.0 <= lvl <= STEP_MAX_LEVEL_PCT:
            raise Refused(f"The base speed: 0 to {STEP_MAX_LEVEL_PCT:g} % of the joint's limit.")
        plan = {"kind": kind, "joint": j, "key": key, "values": values, "in_force": gains.get(key) if key else None,
                "dpt": dpt, "sign": sign, "gear": gear, "a_max": a_max, "j_max": j_max, "capped": False,
                "repeats": reps, "kpp_in_force": gains["KPP"]}
        if kind == "speed":
            cap = lt.speed_step_cap(kpv_max, f["ilim_ma"], dpt)
            dv = (lt.SPEED_STEP_PCT if step is None else float(step)) / 100.0 * v_lim
            if not dv > 0:
                raise Refused("The speed step: above 0 % of the joint's limit.")
            if dv > cap:
                dv, plan["capped"] = cap, True
            v_base = lvl / 100.0 * v_lim
            if v_base + dv > v_lim:
                raise Refused(f"J{j}: base {v_base:.0f} + step {dv:.0f} deg/s is over its limit ({v_lim:.0f}).")
            prof = lt.speed_step_profile(v_base, dv, a_max, j_max)
            plan.update({"dv": dv, "v_base": v_base, "profile": prof, "travel_deg": prof["travel_deg"],
                         "v_lim": v_lim, "cap": cap})
        else:
            if not kpp_max > 0:
                raise Refused(f"J{j}'s drive did not report its KPP.")
            cap = lt.position_step_cap(kpp_max, kpv_max, f["ilim_ma"], dpt)
            dq = lt.POSITION_STEP_DEG if step is None else float(step)
            if not dq > 0:
                raise Refused("The position step: above 0 degrees.")
            if dq > cap:
                dq, plan["capped"] = cap, True
            v_base = lvl / 100.0 * v_lim
            prof = lt.position_step_profile(dq, v_base, a_max, j_max)
            plan.update({"dq": dq, "v_base": v_base, "profile": prof, "travel_deg": prof["travel_deg"], "cap": cap})
        return plan

    def step_test(self, kind, level_pct=0.0, step=None, sweep=None, label="", repeats=1) -> dict | None:
        """ONE LOOP AT A TIME (the user, 2026-12-02): the selected joint's speed loop alone ("speed") or its position loop
        alone ("position"), by true steps in RTI mode with the rate limiter OFF (utility/loop_tuning "the loops one at a
        time"; the user's choice). "speed": velocity commands — no position setpoint, KPP out of the loop —, a smooth
        ramp to `level_pct` % of the joint's speed limit (0: from rest), a step of `step` % of it (SPEED_STEP_PCT when
        None) and back; out and back again the other way. "position": position commands with no speed feedforward, a
        step of `step` deg (POSITION_STEP_DEG when None) and back — from rest (`level_pct` 0), or while the command moves
        at `level_pct` % (out and back: kinetic friction only). `repeats`: each value run that many times (each way);
        the sweep judges the median of its steps (lt.sweep_verdict). Either step is capped so its first current kick stays
        under the kick share at the largest gain of the sweep. `sweep` "KEY=a,b,c" / "KEY=start:stop:factor" (KPV, KIV
        or KPP) runs it at each value in turn, ending at the first run that rings, overshoots past the stop share, gives
        no numbers, or that the guard stops; None: once, at the gains in force. The drive records every step at ~1 kHz.
        The table check (the whole travel), the contact stop and the motion guard (an RTI stop: the robot brakes to rest
        within its limits) as in the other tests; every other joint is commanded still and the run stops when one
        moves STEP_DRIFT_DEG. AFTER: the swept gain back to its value (after a guard's stop: the XML's gains), the rate
        limiter on, RTI left (IDLE). The arm ENABLED, homed, in IDLE. -> the run of kind "steps" (row: "runs", "result",
        "use"), or None when not one run gave numbers."""
        from utility import table_check as tc
        with self._action(f"{kind} step test") as robot:
            j = self.joint
            st = robot.get_status()
            if st.get("state") != "ENABLED":
                raise Refused("Enable the arm first: the joint moves.")
            if st.get("homed") is not True:
                raise Refused("Home the arm first.")
            if st.get("mode") != "IDLE":
                raise Refused(f"The robot is in {st.get('mode')}: the step tests run from IDLE.")
            facts = lt.joint_facts(lt.read_joint(robot, j))
            plan = self.step_plan(kind, level_pct, step, sweep, facts=facts, repeats=repeats)
            cfg = self.xml_cfg
            try:
                lo = math.degrees(float(cfg["software_joint_limit_negative"][j - 1]))
                hi = math.degrees(float(cfg["software_joint_limit_positive"][j - 1]))
            except (KeyError, IndexError, TypeError, ValueError) as e:
                raise Refused(f"The robot's configuration lacks the soft limits ({e}).") from None
            current = self._motor_current()
            if current is None:
                raise Refused(f"{NOT_WATCHED}: the step test needs its guard — run the tuner on the robot.")
            ext, ext_limit = self._contact_watch(j, "step test")
            start = self._positions_deg(robot)
            try:
                direction = lt.speed_direction(start[j - 1], plan["travel_deg"], lo, hi, lt.STEP_TRAVEL_MARGIN_DEG)
            except ValueError as e:
                raise Refused(f"J{j}: {e} — move it toward the middle of its range, or ask for less.") from None
            far = list(start)
            far[j - 1] = start[j - 1] + direction * plan["travel_deg"]
            clr, _i, link = self._table_clearance(tc.joint_sweep(start, j, start[j - 1], far[j - 1]))
            if clr < tc.CLEARANCE_M:
                raise Refused(f"J{j}: the step test's travel brings the {link} to {clr * 1e3:.0f} mm above the table "
                              f"(at least {tc.CLEARANCE_M * 1e3:.0f} mm) — start from a pose with more room.")
            key, values = plan["key"], plan["values"]
            abort = threading.Event()
            read_speed = self._joint_readers(robot, j)[1]
            guard = lt.MotionGuard(self.hold_ref_of(j), lambda: current[j - 1], stop_fn=abort.set,
                                   disable_fn=lambda: self._guard_client().disable(wait=False),
                                   sleep=self._sleep, clock=self._clock, still_fn=None,
                                   ext_fn=lambda: ext[j - 1], ext_limit=ext_limit)
            self._guard = guard
            what = (f"speed steps of {plan['dv']:.1f}°/s at {plan['v_base']:.0f}°/s" if kind == "speed"
                    else f"position steps of {plan['dq']:.3g}°")
            self.say(f"J{j}: {kind} step test — {what}"
                     + (" (capped: the first current kick stays under "
                        f"{100 * (lt.SPEED_KICK_SHARE if kind == 'speed' else lt.POSITION_KICK_SHARE):.0f} % of the "
                        "current limit)" if plan["capped"] else "")
                     + (f"; {key} " + ", ".join(f"{v:.4g}" for v in values) if key else "; the gains in force")
                     + " …")
            runs: list = []
            ended, guard_stop, changed, rti, connected = "", "", False, None, False
            base_ring, edge_value, value, prev_over = None, None, None, None
            try:
                guard.baseline()
                if self._guard_threads:
                    guard.start()
                rti = (self._rti_factory or _robotclient_rti)(robot)
                rti.connect()
                connected = True
                with contextlib.suppress(Exception):
                    robot.wait_mode("RTI")
                robot.rti_set_rate_limiter(False)
                for value in (values or [None]):
                    if abort.is_set():
                        break
                    if value is not None:
                        robot.set_pid_gains(j, **{key: value})
                        changed = True
                        self.tuned.add(j)
                    legs = ((direction, -direction) if (kind == "speed" or plan.get("v_base")) else (direction,)) \
                        * plan["repeats"]
                    for leg in legs:
                        if abort.is_set():
                            break
                        res = self._step_run(robot, rti, kind, j, leg, plan, abort, value)
                        res.update({"value": value, "key": key})
                        runs.append(res)
                        if res.get("stopped"):
                            ended = res["stopped"]
                            break
                        status = robot.get_status()
                        if status.get("state") != "ENABLED" or status.get("mode") != "RTI":
                            ended = (f"the robot left RTI ({status.get('state')} / {status.get('mode')}): "
                                     f"{', '.join(map(str, status.get('errors') or [])) or 'see its errors'}")
                            break
                        self._sleep(STEP_PAIR_WAIT_S)
                    if ended or abort.is_set():
                        break
                    m_val = [r["step"] for r in runs if r.get("value") == value and r.get("step")]
                    why = lt.sweep_verdict(kind, m_val)
                    if kind == "position":
                        over_now = lt.sweep_overshoot(m_val)
                        if why and lt.position_keeps_going(why, over_now, prev_over):
                            why = ""
                        prev_over = over_now if over_now == over_now else prev_over
                    if kind == "speed":
                        rings = [float(m["ring_ma"]) for m in m_val
                                 if m.get("ring_ma") is not None and m["ring_ma"] == m["ring_ma"]]
                        ring = max(rings) if rings else float("nan")
                        base_ring = ring if base_ring is None else base_ring
                        if not why and lt.edge_reached(ring, base_ring):
                            why = (f"the torque current between {lt.BAND_HZ[0]:.0f} and {lt.BAND_HZ[1]:.0f} Hz grew to "
                                   f"{ring:.0f} mA (it began at {base_ring:.0f})")
                    if why:
                        ended = (f"{key} {value:.4g}: " if key else "") + why
                        edge_value = value if not why.startswith("no numbers") else None
                        break
            finally:
                try:
                    if abort.is_set() and guard.tripped is not None:
                        guard_stop = guard.kind
                        with contextlib.suppress(Exception):
                            self._revert_locked(robot, j, read_speed)
                        changed = False
                    if changed:
                        try:
                            robot.set_pid_gains(j, **{key: plan["in_force"]})
                        except Exception as e:                 # noqa: BLE001 — said loudly, then raised
                            self.say(f"J{j}: THE STEP TEST COULD NOT PUT {key} {plan['in_force']:.4g} BACK "
                                     f"({type(e).__name__}: {e}) — press 'Back to the XML's gains'.", "negative")
                            raise
                finally:
                    guard.close()
                    self._guard = None
                    if connected:
                        with contextlib.suppress(Exception):
                            robot.rti_set_rate_limiter(True)
                        with contextlib.suppress(Exception):
                            robot.rti_disconnect(wait=True)
                    if rti is not None:
                        with contextlib.suppress(Exception):
                            rti.close()
                    self._sleep(0.3)
                    with contextlib.suppress(Exception):
                        self._read_locked(robot, j)
                    self._release(robot)
            if guard_stop:
                ended = (f"{key} {value:.4g}: " if key and value is not None else "") + \
                    f"the motion guard stopped it: {guard.what()} — the XML's gains are back"
                if guard_stop == "buzz":
                    edge_value = value
            done = [r for r in runs if r.get("step") and "error" not in r["step"]]
            if not runs:
                self.say(f"J{j}: the {kind} step test ran no step ({ended or 'nothing to do'}).", "warning")
                return None
            result, use = self._step_result(kind, key, plan, runs, ended, edge_value)
            row = {"label": label or f"{kind} steps", "state": "done", "test": kind, "key": key, "values": values,
                   "in_force": plan["in_force"], "kp": facts["kpiq"], "ki": facts["kiiq"], "kpv": facts["kpv"],
                   "kiv": facts.get("kiv"), "kpp": facts.get("kpp"), "bandwidth_hz": facts["bandwidth_hz"],
                   "speed_pll_hz": facts.get("speed_pll_hz"), "est_kind": facts.get("est_kind"),
                   "vlim_mv": facts["vlim_mv"], "dv": plan.get("dv"), "v_base": plan.get("v_base"),
                   "dq": plan.get("dq"), "runs": [{k: v for k, v in r.items() if k not in ("t", "ys")} for r in runs],
                   "ended": ended, "stopped_by": guard_stop, "result": result, "use": use}
            folder = lt.save_summary(self.out_root, j, "steps", row["label"], row)
            run = self._add_run("steps", j, row["label"], EDGE_SIGNALS, EDGE_UNITS, None, None, row=row, folder=folder,
                                note=("the XML's gains are back (the guard)" if guard_stop else
                                      (f"{key} {plan['in_force']:.4g} is back" if key else "")))
            self.say(f"J{j}: {kind} step test — {result}" + (" LOOK AT THE ARM: did it touch something?"
                                                              if guard_stop == "contact" else ""),
                     "warning" if (ended or not done) else "positive")
            return run

    def _step_run(self, robot, rti, kind, j, leg, plan, abort, value=None) -> dict:
        """One claim of a step test: the capture armed on the step, the profile streamed (`leg`: +1 / -1, the way the
        joint goes), released, the record read and judged, saved as a run of kind "sstep" / "pstep" (`value`: the swept
        gain's value in force, for its label). -> {"leg", "step": its numbers, "stopped": why the stream stopped early
        ("" when it did not), "folder"}."""
        dpt, sign = plan["dpt"], plan["sign"]
        motor = leg * sign
        if kind == "speed":
            signals, divider, pre = lt.SPEED_STEP_SIGNALS, lt.SPEED_STEP_DIVIDER, lt.SPEED_STEP_PRETRIGGER
            trig, level = lt.step_trigger(plan["v_base"] + lt.SPEED_STEP_TRIGGER_SHARE * plan["dv"], dpt, motor,
                                          velocity16=True)
        else:
            signals, divider, pre = lt.POSITION_STEP_SIGNALS, lt.POSITION_STEP_DIVIDER, lt.POSITION_STEP_PRETRIGGER
            kpp = float(value) if plan["key"] == "KPP" and value is not None else float(plan["kpp_in_force"])
            trail = plan.get("v_base", 0.0) / kpp if kpp > 0 else 0.0      # with no feedforward the joint trails by v/KPP
            trig, level = lt.step_trigger(trail + lt.POSITION_TRIGGER_SHARE * plan["dq"], dpt, motor)
        robot.start_drive_capture(int(j), signals, divider=divider, trigger=trig, level=int(level), pretrigger=pre,
                                  timeout=15.0)
        start = self._positions_deg(robot)
        q0 = [math.radians(x) for x in start]
        prof = plan["profile"]
        if kind == "speed":
            cmd = [math.radians(leg * v) for v in prof["v"]]
        else:
            cmd = [q0[j - 1] + math.radians(leg * q) for q in prof["q"]]

        kpp_run = float(value) if plan["key"] == "KPP" and value is not None else float(plan["kpp_in_force"] or 0.0)
        lag_deg = (plan.get("v_base") or 0.0) / kpp_run if kpp_run > 0 else 0.0

        def check(k=0):
            """Every other joint where it began (STEP_DRIFT_DEG); position: the tested joint near where it is COMMANDED
            at tick k (2026-12-02: on a ramp it travels by design) — the trailing v / KPP, the step and STEP_DRIFT_DEG
            allowed."""
            now = self._positions_deg(robot)
            for i, (a, b) in enumerate(zip(now, start)):
                if i != j - 1 and abs(a - b) > lt.STEP_DRIFT_DEG:
                    return f"J{i + 1} moved {a - b:+.1f}° from where it began (more than {lt.STEP_DRIFT_DEG:g}°)"
            if kind == "position":
                want = math.degrees(cmd[min(int(k), len(cmd) - 1)])
                off = now[j - 1] - want
                if abs(off) > lag_deg + abs(plan["dq"]) + lt.STEP_DRIFT_DEG:
                    return f"J{j} is {off:+.1f}° from where it is commanded — more than its step and trailing allow"
            return None

        rti.claim()
        try:
            how = lt.run_rti_profile(rti, kind, j, q0, cmd, abort.is_set, check, sleep=self._sleep,
                                     clock=self._step_clock or time.perf_counter)
        finally:
            with contextlib.suppress(Exception):
                rti.release()
        stopped = "" if how == "done" else ("the guard" if how == "aborted" else how)
        cap = robot.get_drive_capture(wait=True, timeout=1024 * divider * lt.LOOP_S + 30.0)
        out = {"leg": leg, "stopped": stopped, "step": None, "folder": None}
        if cap.get("state") != "done":
            out["step"] = {"error": f"the record ended as {cap.get('state')!r}"}
            return out
        t = np.asarray(cap["time_s"], dtype=np.float64)
        ch = [np.asarray(c, dtype=np.float64) for c in cap["channels"]]
        if kind == "speed":
            speed, iq, iqs = ch[0] * dpt * motor, ch[1], ch[2]
            m = lt.speed_step_metrics(t, speed, iq, iqs)
            ys, shown, units = (speed, iq, iqs), SSTEP_SHOWN, SSTEP_UNITS
        else:
            perr = ch[0] * dpt * motor
            m = lt.position_step_metrics(t, perr, plan["dq"])
            ys, shown, units = (perr, ch[1], ch[2] * dpt * motor), PSTEP_SHOWN, PSTEP_UNITS
        out["step"] = m
        tag = "sstep" if kind == "speed" else "pstep"
        named = "" if plan["key"] is None or value is None else f" {plan['key']} {value:.4g}"
        lab = f"{kind} step{named} {'+' if leg > 0 else '-'}"
        row = {"state": "done" if not stopped else "stopped", "leg": leg, "step": m, "dv": plan.get("dv"),
               "v_base": plan.get("v_base"), "dq": plan.get("dq"), "stopped": stopped,
               "t_on": m.get("t_on", 0.0) if "error" not in m else 0.0,
               "t_back": m.get("t_back") if "error" not in m else None,
               "trail_deg": m.get("trail_deg", 0.0) if "error" not in m else 0.0}
        folder = lt.save_record(self.out_root, j, {**cap, "channels": list(ys), "signals": list(shown),
                                                   "units": list(units)}, lab, kind=tag,
                                extra={"row": {k: v for k, v in row.items() if k != "step"}, "resolution_deg": dpt})
        self._add_run(tag, j, lab, shown, units, (t - m.get("t_on", 0.0)) * 1e3 if "error" not in m else t * 1e3,
                      ys, row=row, folder=folder, note=(f"stopped: {stopped}" if stopped else ""))
        out["folder"] = folder
        self.say(f"J{j}: {lab} — {step_note(m)}", "warning" if ("error" in m or stopped) else "info")
        return out

    def _step_result(self, kind, key, plan, runs, ended, edge_value=None) -> tuple:
        """(the result in words, the value to use or None) of a finished step test. `edge_value`: the swept value at
        which a speed test found its edge (it rang, overshot past the stop share, or the guard stopped a buzz)."""
        per: dict = {}
        for r in runs:
            per.setdefault(r.get("value"), []).append(r.get("step") or {})

        def worst_over(ms):
            """The median overshoot of each way's steps, the larger of the two (2026-12-02: one noisy fit must not
            decide)."""
            return lt.sweep_overshoot(ms)

        def bw(ms):
            vals = [lt.step_bandwidth(s) for m in ms for s in (m.get("up") or {}, m.get("down") or {})
                    if s and "error" not in s and lt.step_bandwidth(s) == lt.step_bandwidth(s)]
            return float(np.median(vals)) if vals else float("nan")

        lines = []
        for value, ms in per.items():
            tag = "in force" if value is None else f"{key} {value:.4g}"
            ring = [m.get("ring_ma") for m in ms if m.get("ring_ma") == m.get("ring_ma") and m.get("ring_ma") is not None]
            lines.append(f"{tag}: ~{bw(ms):.0f} Hz, overshoot {worst_over(ms):.0f} % (median, the worse way)"
                         + (f", Iq ring {max(ring):.0f} mA" if ring else ""))
        use = None
        if kind == "position" and key == "KPP":
            ok = [v for v, ms in per.items() if v is not None and worst_over(ms) <= lt.POSITION_WELL_DAMPED]
            if ok:
                use = max(ok)
        if kind == "speed" and key == "KPV" and edge_value is not None:
            lo, hi = (edge_value * x for x in lt.EDGE_DESIGN_SHARE)
            use = (lo, hi)
        text = "; ".join(lines) + (f" — ended: {ended}" if ended else " — every value ran")
        if kind == "position" and key == "KPP":
            text += (f". KPP to use: {use:.4g} (the highest whose steps overshoot at most "
                     f"{lt.POSITION_WELL_DAMPED:g} %, the median)" if use is not None else
                     f". No KPP here kept its steps under {lt.POSITION_WELL_DAMPED:g} % overshoot")
        if isinstance(use, tuple):
            text += f". KPV with a margin ({lt.EDGE_DESIGN_SHARE[0]:g}-{lt.EDGE_DESIGN_SHARE[1]:g} x where it ended): " \
                    f"{use[0]:.3g} to {use[1]:.3g}"
        return text, use

    def _ripple_run(self, j, cap, t, ch, dpt, sign, gear, plan, row0, label, sp, facts, note="") -> dict:
        """A finished ripple record as a run of kind "ripple" (saved as <UTC>_J<n>_ripple). `note` given (a test the
        guard stopped): the run carries it and row0's state, and says nothing itself (the caller does)."""
        speed, iq, perr = ch[0] * dpt * sign, ch[1], ch[2] * dpt
        m = lt.ripple_metrics(t, speed, iq, perr, plan["v_dps"], gear)
        label = label or f"ripple {sp:g} %"
        row = {**row0, "label": label, "state": row0.get("state", "done"), "ripple": m, "gear": gear,
               "lost": cap.get("lost", 0)}
        folder = lt.save_record(self.out_root, j, {**cap, "channels": [speed, iq, perr], "signals": list(RIPPLE_SHOWN),
                                                   "units": list(RIPPLE_UNITS)}, label, kind="ripple",
                                extra={"row": {k: v for k, v in row.items() if k != "ripple"}, "resolution_deg": dpt})
        run = self._add_run("ripple", j, label, RIPPLE_SHOWN, RIPPLE_UNITS, t * 1e3, (speed, iq, perr), row=row,
                            note=(note + (f" · {cap['lost']} samples lost" if cap.get("lost") else "")).strip(" ·")
                            if note else (f"{cap['lost']} samples lost" if cap.get("lost") else ""), folder=folder)
        if note:
            return run
        self.say(f"J{j}: ripple record {sp:g} % ({plan['v_dps']:.0f}°/s asked, {facts['bandwidth_hz']:.0f} Hz current "
                 f"loop, KPV {facts['kpv']:.4g}) — {ripple_note(m)}", "warning" if "error" in m else "positive")
        return run

    # ---- runs --------------------------------------------------------------------------------------------------------
    def saved_folders(self, limit=60) -> list:
        """The saved runs' folder names, newest first."""
        try:
            names = [n for n in os.listdir(self.out_root)
                     if n.endswith(("_current", "_record", "_motion", "_speed", "_ripple", "_edge", "_sstep", "_pstep",
                                    "_steps"))
                     and os.path.isdir(os.path.join(self.out_root, n))]
        except OSError:
            return []
        return sorted(names, reverse=True)[:limit]

    def load(self, name) -> int:
        """A saved folder's runs into the list again. -> how many."""
        folder = os.path.join(self.out_root, os.path.basename(str(name)))
        joint = joint_of_folder(folder) or 0
        short = os.path.basename(folder)[:15]
        if folder.endswith("_motion"):
            try:
                rec = lt.load_record(folder)
            except (OSError, KeyError, ValueError) as e:
                raise Refused(f"{os.path.basename(folder)} could not be read ({e}).") from None
            err, iq, speed = rec["channels"]
            res = (rec.get("extra") or {}).get("resolution_deg") or 0.0
            m = la.motion_metrics(rec["t"], err, speed, iq, resolution=res,
                                  mean_samples=lt.staircase_samples(rec.get("divider") or 0))
            onset = m.get("onset_s", 0.0) if "error" not in m else 0.0
            row = {**((rec.get("extra") or {}).get("row") or {}), "motion": m}
            self._add_run("motion", joint, rec.get("label") or short, MOTION_SHOWN, MOTION_UNITS,
                          (rec["t"] - onset) * 1e3, rec["channels"], row=row, note=f"loaded {short}", folder=folder)
            return 1
        if folder.endswith("_speed"):
            try:
                rec = lt.load_record(folder)
            except (OSError, KeyError, ValueError) as e:
                raise Refused(f"{os.path.basename(folder)} could not be read ({e}).") from None
            speed, u, uq = rec["channels"]
            row = dict((rec.get("extra") or {}).get("row") or {})
            ud = np.sqrt(np.maximum(u * u - uq * uq, 0.0))     # |Ud| from |U| and Uq (the record keeps those)
            row["speed"] = lt.speed_metrics(rec["t"], speed, uq, ud, row.get("vlim_mv", 0.0), row.get("asked_dps", 0.0))
            self._add_run("speed", joint, rec.get("label") or short, SPEED_SHOWN, SPEED_UNITS, rec["t"] * 1e3,
                          rec["channels"], row=row, note=f"loaded {short}", folder=folder)
            return 1
        if folder.endswith("_ripple"):
            try:
                rec = lt.load_record(folder)
            except (OSError, KeyError, ValueError) as e:
                raise Refused(f"{os.path.basename(folder)} could not be read ({e}).") from None
            speed, iq, perr = rec["channels"]
            row = dict((rec.get("extra") or {}).get("row") or {})
            row["ripple"] = lt.ripple_metrics(rec["t"], speed, iq, perr, row.get("asked_dps", 0.0), row.get("gear", 1.0))
            self._add_run("ripple", joint, rec.get("label") or short, RIPPLE_SHOWN, RIPPLE_UNITS, rec["t"] * 1e3,
                          rec["channels"], row=row, note=f"loaded {short}", folder=folder)
            return 1
        if folder.endswith(("_sstep", "_pstep")):
            try:
                rec = lt.load_record(folder)
            except (OSError, KeyError, ValueError) as e:
                raise Refused(f"{os.path.basename(folder)} could not be read ({e}).") from None
            row = dict((rec.get("extra") or {}).get("row") or {})
            a, b, c = rec["channels"]
            if folder.endswith("_sstep"):
                row["step"] = lt.speed_step_metrics(rec["t"], a, b, c)
                shown, units, kind = SSTEP_SHOWN, SSTEP_UNITS, "sstep"
            else:
                t_on0 = float(row.get("t_on") or 0.0)
                t_back0 = float(row.get("t_back") or t_on0 + lt.POSITION_HOLD_S)
                dq = float(row.get("dq") or 0.0)
                if (rec.get("signals") or [""])[0] == "position_rel":       # an older record: the rebuilt position
                    perr = (np.where((rec["t"] > t_on0) & (rec["t"] <= t_back0), dq, 0.0) - a
                            + float(row.get("trail_deg") or 0.0))
                else:
                    perr = a
                row["step"] = lt.position_step_metrics(rec["t"], perr, dq) if dq else {"error": "no step size"}
                shown, units, kind = PSTEP_SHOWN, PSTEP_UNITS, "pstep"
            t_on = float(row["step"].get("t_on", 0.0)) if "error" not in row["step"] else 0.0
            self._add_run(kind, joint, rec.get("label") or short, shown, units, (rec["t"] - t_on) * 1e3,
                          rec["channels"], row=row, note=f"loaded {short}", folder=folder)
            return 1
        if folder.endswith(("_edge", "_steps")):
            try:
                summary = lt.load_summary(folder)
            except (OSError, KeyError, ValueError) as e:
                raise Refused(f"{os.path.basename(folder)} could not be read ({e}).") from None
            self._add_run("steps" if folder.endswith("_steps") else "edge", joint, summary.get("label") or short,
                          EDGE_SIGNALS, EDGE_UNITS, None, None, row=dict(summary["extra"]["row"]),
                          note=f"loaded {short}", folder=folder)
            return 1
        if folder.endswith("_record"):
            try:
                rec = lt.load_record(folder)
            except (OSError, KeyError, ValueError) as e:
                raise Refused(f"{os.path.basename(folder)} could not be read ({e}).") from None
            self._add_run("record", joint, rec.get("label") or short, rec.get("signals") or ("a", "b", "c"),
                          rec.get("units") or ("", "", ""), rec["t"] * 1e3, rec["channels"], note=f"loaded {short}",
                          folder=folder)
            return 1
        rows = lt.load_results(folder)
        for row in rows:
            self._add_step_row(joint, row, note=f"loaded {short}")
        if not rows:
            raise Refused(f"{os.path.basename(folder)} holds no recording.")
        return len(rows)

    def set_visible(self, ids) -> None:
        ids = set(ids)
        for run in self.runs:
            run["visible"] = run["id"] in ids and run["x"] is not None
        self.runs_rev += 1

    def clear_runs(self) -> None:
        self.runs.clear()
        self.runs_rev += 1


def _robotclient_rti(robot):
    """The step tests' real-time link: robotclient's RTIClient beside the tuner's RobotClient (send times from this
    computer's clock: hard RTI needs them)."""
    from robotclient import RTIClient
    return RTIClient(robot, clock="pc")


_MODEL: list = [None]


def get_model(xml_cfg=None, joint_num=6, shared=None) -> TunerModel:
    """The process's one TunerModel (made at the first call: the dashboard builds its page again at every page load,
    the state must not start over). A later call with a configuration replaces the model's copy of the XML: the
    dashboard reads the file again at every page load, and a value saved from another tab is in it."""
    if _MODEL[0] is None:
        if xml_cfg is None:
            raise ValueError("the first call needs the robot's configuration")
        _MODEL[0] = TunerModel(xml_cfg, joint_num=joint_num, shared=shared)
    elif xml_cfg is not None:
        _MODEL[0].xml_cfg = xml_cfg
    return _MODEL[0]


# ---- the page --------------------------------------------------------------------------------------------------------
def add_loop_tuner(model: TunerModel, is_visible=None):
    """Build the tuner's page into the current NiceGUI container. `is_visible()`: whether it is shown (the dashboard's
    tab; always, on its own page). The first time a page shows it, the selected joint's drive is read (what the model
    last read may be from before an RTI restart). Returns the elements a test may want."""
    from nicegui import run, ui

    from utility.drive_capture import SIGNAL_TABLE

    seen = {"read": -1, "runs": -1, "msg": 0, "hold": 0.0, "syncing": False, "opened": False}
    built_seq = model.msg_seq           # what was said before this page: shown in its log, not as notifications
    inputs: dict = {}
    xml_labels: dict = {}
    now_labels: dict = {}

    async def act(fn, *args, **kwargs):
        """Run one of the model's actions off the page's thread; what it refuses or what fails is shown, never raised."""
        try:
            return await run.io_bound(fn, *args, **kwargs)
        except (Refused, ValueError) as e:
            ui.notify(str(e), type="warning", timeout=9000, multi_line=True)
        except lt.HoldOscillates as e:
            ui.notify(str(e), type="negative", timeout=12000, multi_line=True)
        except Exception as e:                                 # noqa: BLE001 — a page never dies on a refused command
            text = f"{type(e).__name__}: {e}"
            if getattr(e, "code", "") == "CONTROL_HELD":
                text = ("Another client holds control of the robot (the dashboard keeps it for 5 s after its last "
                        "command, and while a jog button is held): try again in a moment. " + text)
            ui.notify(text, type="negative", timeout=12000, multi_line=True)
        return None

    def card_title(text, sub=""):
        ui.label(text).classes("text-xs font-semibold text-gray-600 uppercase tracking-wide")
        if sub:
            ui.label(sub).classes("text-xs text-gray-500")

    # ---- top: the joint, the state ----
    with ui.row().classes("items-center gap-3 w-full"):
        ui.label("Loop tuner").classes("text-lg font-bold")
        joint_sel = ui.toggle({j: f"J{j}" for j in range(1, model.joint_num + 1)}, value=model.joint).props(
            "dense no-caps")
        read_btn = ui.button("Read the drive", icon="download").props("outline size=sm")
        state_lbl = ui.label("").classes("text-sm font-mono")
        busy_spin = ui.spinner(size="sm")
        busy_lbl = ui.label("").classes("text-sm text-blue-700")
    banner = ui.row().classes("w-full items-center gap-3 bg-amber-100 border border-amber-300 rounded px-3 py-1")
    with banner:
        ui.icon("warning").classes("text-amber-700")
        banner_lbl = ui.label("").classes("text-sm text-amber-900")
        back_btn = ui.button("Back to the XML's gains", icon="undo").props("size=sm color=warning")

    with ui.row().classes("w-full no-wrap items-start gap-3"):
        # ---- left: gains, the hold, tests ----
        with ui.column().classes("gap-2").style("width: 470px; min-width: 470px"):
            with ui.card().classes("w-full"):
                card_title("Gains", "What the drive holds now, the robot XML's value, and a new value to try. 'Apply' "
                                    "sends the changed ones; they last until RTI restarts.")
                facts_lbl = ui.label("").classes("text-xs font-mono text-gray-700")
                with ui.grid(columns="minmax(150px,1.4fr) 1fr 1fr 110px").classes("w-full items-center gap-x-2 gap-y-0"):
                    for head in ("", "XML", "drive now", "new"):
                        ui.label(head).classes("text-xs text-gray-500")
                    for _num, key, text in GAINS:
                        ui.label(text).classes("text-sm")
                        xml_labels[key] = ui.label("").classes("text-sm font-mono text-gray-600")
                        now_labels[key] = ui.label("").classes("text-sm font-mono")
                        inputs[key] = ui.number(format="%.6g").props("dense outlined").classes("w-full")
                with ui.row().classes("items-center gap-2 mt-1"):
                    bw_in = ui.number("Current loop, Hz", min=lt.BW_MIN, max=lt.BW_MAX, format="%.4g").props(
                        "dense outlined").classes("w-36")
                    bw_btn = ui.button("Fill Kp / Ki").props("outline size=sm")
                    bw_lbl = ui.label("").classes("text-xs text-gray-600")
                with ui.row().classes("items-center gap-2 mt-1"):
                    apply_btn = ui.button("Apply", icon="bolt").props("color=primary size=sm")
                    reset_btn = ui.button("Reset the new values").props("flat size=sm")
                    save_btn = ui.button("Save to the XML…", icon="save").props("outline size=sm")
                ui.label("A changed current gain goes to BOTH current loops (torque and field). The speed estimate "
                         "(the drive's speed filter, 10-312 Hz: lower = smoother speed for the speed loop, more lag) "
                         "goes in the same command, before the gains: a fast current loop is tuned WITH its estimate. "
                         "The hold is watched right after an Apply: oscillating = the values from before go back at "
                         "once.").classes("text-xs text-gray-500")
                ui.separator()
                kind_lbl = ui.label("").classes("text-xs font-mono text-gray-700")
                with ui.row().classes("items-center gap-2"):
                    kind_sel = ui.select({k: f"{k}: {t}" for k, t in EST_KINDS.items()},
                                         label="Speed estimate's kind").props("dense outlined").classes("w-64")
                    kind_btn = ui.button("Set kind + Hz", icon="tune").props("outline size=sm")
                ui.label("The estimate's KIND is the drive's own value (parameter 50), not one RTI sends: it is set "
                         "with the arm DISABLED, together with the Hz in the 'new' column above, and the hold is "
                         "watched after (oscillating = both go back). It lasts until the drive loses power. The robot "
                         "XML cannot hold it yet: gains tuned with another kind are not saved, and whatever puts the "
                         "XML's gains back (the button, a guard that stops a test, an oscillating hold) also puts the "
                         "direct PLL back — an enabled arm is DISABLED for that.").classes("text-xs text-gray-500")

            with ui.card().classes("w-full"):
                card_title("The hold", "The joint's motor current, its rms over 0.3 s. A hold that oscillates shows "
                                       "here at once (and you hear it).")
                with ui.row().classes("items-center gap-3"):
                    hold_lbl = ui.label("").classes("text-sm font-mono")
                    hold_badge = ui.badge("").classes("text-xs")
                    ref_btn = ui.button("Take the reference now").props("flat size=sm")
                hold_chart = ui.echart({"animation": False}).classes("w-full").style("height: 120px")
                auto_sw = ui.switch("Put the XML's gains back when a tuned joint's hold oscillates",
                                    value=model.auto_revert).classes("text-sm")
                tuned_lbl = ui.label("").classes("text-xs text-gray-600")

            with ui.card().classes("w-full"):
                card_title("Tests")
                with ui.tabs().props("dense no-caps").classes("w-full") as test_tabs:
                    t_step = ui.tab("Current step")
                    t_sweep = ui.tab("Sweep")
                    t_rec = ui.tab("Record")
                    t_mot = ui.tab("Motion")
                    t_spd = ui.tab("Speed")
                    t_edge = ui.tab("Edge")
                with ui.tab_panels(test_tabs, value=t_step).classes("w-full"):
                    with ui.tab_panel(t_step).classes("p-1"):
                        ui.label("A step of field current (d axis): no torque, the joint does not move. Recorded "
                                 "inside the drive at 6250 Hz, at the gains in force. Arm DISABLED.").classes(
                            "text-xs text-gray-500")
                        with ui.row().classes("items-center gap-2"):
                            step_ma = ui.number("Step, mA", value=500, min=50, max=lt.MAX_STEP_MA, step=50,
                                                format="%d").props("dense outlined").classes("w-28")
                            step_label = ui.input("Label (optional)").props("dense outlined").classes("w-44")
                            step_btn = ui.button("Step", icon="play_arrow").props("color=primary size=sm")
                    with ui.tab_panel(t_sweep).classes("p-1"):
                        ui.label("The automatic sweep: each bandwidth set on both current loops, the hold checked, a "
                                 "step recorded — rising, ending at the first that is too fast or whose hold "
                                 "oscillates. 'now' = the gains in force, 'asfound' = nothing changed. At the end the "
                                 "gains it started with are back. Arm DISABLED.").classes("text-xs text-gray-500")
                        with ui.row().classes("items-center gap-2"):
                            sweep_text = ui.input("Bandwidths", value=DEFAULT_SWEEP).props("dense outlined").classes(
                                "w-56")
                            sweep_kpv = ui.number("KPV (lower, optional)", format="%.5g").props(
                                "dense outlined clearable").classes("w-40")
                        with ui.row().classes("items-center gap-2"):
                            sweep_step = ui.number("Step, mA", value=500, min=50, max=lt.MAX_STEP_MA, step=50,
                                                   format="%d").props("dense outlined").classes("w-28")
                            sweep_rep = ui.number("Steps each", value=1, min=1, max=5, step=1, format="%d").props(
                                "dense outlined").classes("w-24")
                            sweep_btn = ui.button("Run the sweep", icon="play_arrow").props("color=primary size=sm")
                            stop_btn = ui.button("Stop", icon="stop").props("color=negative outline size=sm")
                    with ui.tab_panel(t_rec).classes("p-1"):
                        ui.label("Any three of the drive's signals, 1024 samples. Changes nothing: works in any state "
                                 "— start it, then jog or run a move; or let the first signal start it by passing a "
                                 "level.").classes("text-xs text-gray-500")
                        names = sorted(SIGNAL_TABLE)
                        with ui.row().classes("items-center gap-2"):
                            rec_a = ui.select(names, value=DEFAULT_RECORD[0], label="Signal 1").props(
                                "dense outlined").classes("w-36")
                            rec_b = ui.select(names, value=DEFAULT_RECORD[1], label="Signal 2").props(
                                "dense outlined").classes("w-36")
                            rec_c = ui.select(names, value=DEFAULT_RECORD[2], label="Signal 3").props(
                                "dense outlined").classes("w-36")
                        with ui.row().classes("items-center gap-2"):
                            rec_div = ui.number("One sample every N loops", value=16, min=1, max=2000, step=1,
                                                format="%d").props("dense outlined").classes("w-44")
                            rec_span = ui.label("").classes("text-xs text-gray-600")
                        with ui.row().classes("items-center gap-2"):
                            rec_trig = ui.select({"now": "start now", "rising": "signal 1 rises through",
                                                  "falling": "signal 1 falls through"}, value="now",
                                                 label="Start").props("dense outlined").classes("w-48")
                            rec_level = ui.number("Level", value=0, format="%d").props("dense outlined").classes("w-24")
                            rec_pre = ui.number("Samples before", value=100, min=0, max=1023, step=1,
                                                format="%d").props("dense outlined").classes("w-28")
                        with ui.row().classes("items-center gap-2"):
                            rec_wait = ui.number("Wait for it, s", value=20, min=1, max=120, format="%d").props(
                                "dense outlined").classes("w-28")
                            rec_label = ui.input("Label (optional)").props("dense outlined").classes("w-44")
                            rec_btn = ui.button("Record", icon="fiber_manual_record").props("color=primary size=sm")
                    with ui.tab_panel(t_mot).classes("p-1"):
                        ui.label("The joint moves a set distance and back — the robot's own planner, every other joint "
                                 "holding — while its drive records the position error, the torque current and the "
                                 "speed: how the gains in force follow a move. Arm ENABLED and homed; from IDLE the "
                                 "robot goes into EXEC for the test and back after. Asks before every move. A guard "
                                 "watches the motor current all the while: a buzz stops the move and puts the XML's "
                                 "gains back.").classes(
                            "text-xs text-gray-500")
                        with ui.row().classes("items-center gap-2"):
                            mot_dist = ui.number("Distance, °", value=10, min=1, max=lt.MOTION_MAX_DEG, step=1,
                                                 format="%g").props("dense outlined").classes("w-28")
                            mot_speed = ui.number("Speed, % of the limits", value=30, min=1,
                                                  max=lt.MOTION_MAX_SPEED_PCT, step=5, format="%g").props(
                                "dense outlined").classes("w-44")
                        with ui.row().classes("items-center gap-2"):
                            mot_label = ui.input("Label (optional)").props("dense outlined").classes("w-44")
                            mot_btn = ui.button("Run the motion test", icon="swap_horiz").props(
                                "color=primary size=sm")
                    with ui.tab_panel(t_spd).classes("p-1"):
                        ui.label("Where the voltage limit caps the joint's speed: the joint JOGS out at the speed asked "
                                 "and back (the robot's jog ramp; every other joint holding) while its drive records "
                                 "its speed and the voltages it applies — |U| against the voltage limit; at the limit, "
                                 "the voltage caps the speed. Arm ENABLED, homed, in IDLE; it ends where it began. Asks "
                                 "before every move. The guard stops the jog on a buzz.").classes("text-xs text-gray-500")
                        with ui.row().classes("items-center gap-2"):
                            spd_speed = ui.number("Speed, % of the joint's limit", value=lt.SPEED_DEFAULT_PCT, min=1,
                                                  max=lt.SPEED_MAX_PCT, step=5, format="%g").props(
                                "dense outlined").classes("w-48")
                            spd_dist = ui.number("Distance, ° (empty: automatic)", value=None, min=1,
                                                 max=lt.SPEED_MAX_DEG, step=5, format="%g").props(
                                "dense outlined").classes("w-52")
                            spd_rec = ui.select({"voltage": "Record: speed + voltages",
                                                 "ripple": "Record: ripple (speed, Iq, position error ~1 kHz)"},
                                                value="voltage").props("dense outlined").classes("w-80")
                        spd_plan = ui.label("").classes("text-xs text-gray-700")
                        with ui.row().classes("items-center gap-2"):
                            spd_label = ui.input("Label (optional)").props("dense outlined").classes("w-44")
                            spd_btn = ui.button("Run the speed test", icon="speed").props("color=primary size=sm")
                    with ui.tab_panel(t_edge).classes("p-1"):
                        ui.label("Where the speed loop starts to ring IN MOTION — the number its gain is chosen from. A "
                                 "hold cannot show it: at rest friction holds the motor still. The joint jogs slowly "
                                 "out and back, once per step, while its drive records at 1250 Hz, and its speed gain "
                                 "(KPV) goes up from step to step until the torque current between "
                                 f"{lt.BAND_HZ[0]:.0f} and {lt.BAND_HZ[1]:.0f} Hz has grown, the hold oscillates or the "
                                 "guard stops the jog on a buzz. Afterwards the KPV it started with is back (after a "
                                 "guard's stop: the XML's gains). Arm ENABLED, homed, in IDLE. Asks before it "
                                 "moves.").classes("text-xs text-gray-500")
                        with ui.row().classes("items-center gap-2"):
                            edge_speed = ui.number("Speed, % of the joint's limit", value=lt.EDGE_SPEED_PCT, min=1,
                                                   max=lt.EDGE_MAX_SPEED_PCT, step=1, format="%g").props(
                                "dense outlined").classes("w-48")
                            edge_factor = ui.number("Up to × the KPV in force", value=lt.EDGE_MAX_FACTOR, min=1.1,
                                                    max=lt.EDGE_FACTOR_LIMIT, step=0.25, format="%g").props(
                                "dense outlined").classes("w-44")
                            edge_step = ui.number("More each step, %", value=round(100 * (lt.EDGE_STEP - 1)), min=2,
                                                  max=50, step=5, format="%g").props("dense outlined").classes("w-36")
                        edge_plan = ui.label("").classes("text-xs text-gray-700")
                        with ui.row().classes("items-center gap-2"):
                            edge_label = ui.input("Label (optional)").props("dense outlined").classes("w-44")
                            edge_btn = ui.button("Run the edge test", icon="trending_up").props("color=primary size=sm")
                            edge_stop = ui.button("Stop", icon="stop").props("color=negative outline size=sm")
            with ui.card().classes("w-full"):
                card_title("Messages")
                log = ui.log(max_lines=40).classes("w-full text-xs").style("height: 150px")

        # ---- right: the plot, the runs ----
        with ui.column().classes("gap-2 grow").style("min-width: 0"):
            with ui.card().classes("w-full"):
                empty = ui.label("No run yet. Read a drive, then run a test — or load a saved run below.").classes(
                    "text-sm text-gray-500 py-10 w-full text-center")
                plot = ui.echart({"animation": False}).classes("w-full").style("height: min(640px, calc(100vh - 330px))")
                plot.set_visibility(False)
                ui.label("Wheel or pinch zooms, drag pans, the slider shows the whole recording; a run keeps its "
                         "colour; the table below chooses which runs are drawn (eight at most).").classes(
                    "text-xs text-gray-500")
            with ui.card().classes("w-full"):
                with ui.row().classes("items-center gap-2 w-full"):
                    card_title("Runs")
                    ui.space()
                    load_sel = ui.select([], label="A saved run").props("dense outlined").classes("w-72")
                    load_btn = ui.button("Load", icon="folder_open").props("outline size=sm")
                    clear_btn = ui.button("Clear the list", icon="delete").props("flat size=sm")
                columns = [{"name": n, "label": lab, "field": n, "align": al} for n, lab, al in (
                    ("id", "#", "right"), ("utc", "UTC", "left"), ("joint", "", "left"), ("label", "Run", "left"),
                    ("gains", "Gains", "left"), ("bw", "Loop Hz", "right"), ("est", "Speed est. Hz", "right"),
                    ("rise", "Rise ms", "right"),
                    ("over", "Over %", "right"), ("settle", "Settle ms", "right"), ("ripple", "Ripple mA", "right"),
                    ("iq", "Iq rest / moved mA", "right"), ("hold", "Hold mA", "right"), ("fit", "R, L seen", "left"),
                    ("note", "", "left"))]
                table = ui.table(columns=columns, rows=[], row_key="id", selection="multiple").classes(
                    "w-full").props("dense flat wrap-cells")

    # ---- actions ----
    def new_values() -> dict:
        return {key: (None if inputs[key].value is None else float(inputs[key].value)) for key in GAIN_KEYS}

    async def on_joint(e):
        if seen["syncing"] or e.value is None or int(e.value) == model.joint:
            return
        await act(model.select, int(e.value))

    async def on_apply():
        values = new_values()
        doubts = unusual(values, model.xml_of(), model.bandwidth_of)
        if doubts:
            with ui.dialog() as dlg, ui.card().classes("max-w-xl"):
                ui.label(f"Apply these to J{model.joint}?").classes("text-lg font-bold")
                for text in doubts:
                    ui.label(text).classes("text-sm")
                ui.label("The hold is watched right after and the values from before go back when it oscillates — "
                         "but a joint can jump before that.").classes("text-sm text-gray-600")
                with ui.row().classes("gap-2 justify-end w-full mt-2"):
                    ui.button("Cancel", on_click=lambda: dlg.submit(False)).props("outline")
                    ui.button("Apply", on_click=lambda: dlg.submit(True)).props("color=warning")
            if not await dlg:
                return
        await act(model.apply, values)

    async def on_back():
        await act(model.back_to_xml)

    def fill_inputs():
        now = gains_of(model.params)
        for key in GAIN_KEYS:
            inputs[key].value = now.get(key)
        bw = model.bandwidth_of(now.get("KPIQ"))
        bw_in.value = None if bw is None else round(bw, 1)
        kind_sel.value = model.kind_of() if model.kind_of() in EST_KINDS else None

    async def on_kind():
        if kind_sel.value is None:
            ui.notify("Choose the estimate's kind first", type="warning")
            return
        await act(model.set_estimate, int(kind_sel.value), inputs["speed_est"].value)

    def on_fill_bw():
        if bw_in.value is None:
            ui.notify("Type a bandwidth in Hz first", type="warning")
            return
        try:
            kp, ki = model.bandwidth_gains(bw_in.value)
        except Refused as e:
            ui.notify(str(e), type="warning")
            return
        inputs["KPIQ"].value = round(kp, 5)
        inputs["KIIQ"].value = round(ki, 6)

    async def on_save():
        names = model.differs()
        if not names:
            ui.notify("The drive holds the XML's values — nothing to save", type="info")
            return
        now = gains_of(model.params)
        with ui.dialog() as dlg, ui.card().classes("max-w-xl"):
            ui.label(f"Save J{model.joint}'s gains to the robot XML?").classes("text-lg font-bold")
            ui.label(gains_text({k: now[k] for k in names})).classes("font-mono text-sm")
            ui.label("Each value replaces the XML's (a backup of the file is kept). RTI sends them from its next "
                     "start; they are in force now already.").classes("text-sm")
            with ui.row().classes("gap-2 justify-end w-full mt-2"):
                ui.button("Cancel", on_click=lambda: dlg.submit(False)).props("outline")
                ui.button("Save", on_click=lambda: dlg.submit(True)).props("color=primary")
        if await dlg:
            await act(model.save_to_xml)

    async def on_step():
        await act(model.current_step, float(step_ma.value or 0), str(step_label.value or "").strip())

    async def on_sweep():
        await act(model.sweep, str(sweep_text.value or ""), float(sweep_step.value or 0),
                  (None if sweep_kpv.value in (None, "") else float(sweep_kpv.value)), int(sweep_rep.value or 1))

    def on_stop():
        model.stop_requested = True
        ui.notify("The sweep stops after the step it is recording", type="info")

    def on_edge_stop():
        model.stop_requested = True
        ui.notify("The edge test stops after the jog that is running; the speed gain it started with goes back",
                  type="info")

    def edge_args() -> tuple:
        return (float(edge_speed.value or 0), float(edge_factor.value or 0), 1.0 + float(edge_step.value or 0) / 100.0)

    def edge_text() -> str:
        pv = model.edge_preview(*edge_args())
        if "error" in pv:
            return f"J{model.joint}: {pv['error']}."
        ks, pl = pv["steps"], pv["plan"]
        return (f"J{model.joint}: {len(ks)} jogs of {pl['total_deg']:.0f}° out and back at {pl['v_dps']:.0f}°/s — KPV "
                + ", ".join(f"{k:.4g}" for k in ks) + f" (as last read: {ks[0]:.4g} in force; about "
                f"{len(ks) * (2 * pl['move_s'] + 6.0):.0f} s in all)")

    async def on_edge():
        text = edge_text()
        sp = edge_args()[0]
        note = await run.io_bound(model.sweep_note, "speed", sp, None, "ripple")
        with ui.dialog() as dlg, ui.card().classes("max-w-xl"):
            ui.label(f"Run the edge test on J{model.joint}?").classes("text-lg font-bold")
            ui.label(text + ". Up where there is room (the soft limits and the table), else down; every other joint "
                     "holds; it ends where it began.").classes("text-sm")
            ui.label("Its speed gain goes UP from jog to jog until the joint rings: expect a buzz at the last step — "
                     "the guard stops the jog and puts the gains back.").classes("text-sm")
            ui.label(note).classes("text-sm" + (" text-red-700 font-semibold" if note.startswith("REFUSED") else ""))
            ui.label("Is the arm's path clear? Keep a hand near the E-stop.").classes("text-sm font-semibold")
            with ui.row().classes("gap-2 justify-end w-full mt-2"):
                ui.button("Cancel", on_click=lambda: dlg.submit(False)).props("outline")
                ui.button("Move", on_click=lambda: dlg.submit(True)).props("color=warning")
        if await dlg:
            await act(model.edge_test, *edge_args(), str(edge_label.value or "").strip())

    async def on_record():
        await act(model.record, (rec_a.value, rec_b.value, rec_c.value), int(rec_div.value or 1), rec_trig.value,
                  int(rec_level.value or 0), (int(rec_pre.value or 0) if rec_trig.value != "now" else 0),
                  float(rec_wait.value or 10), str(rec_label.value or "").strip())

    async def on_motion():
        d, sp = float(mot_dist.value or 0), float(mot_speed.value or 0)
        note = await run.io_bound(model.sweep_note, "motion", None, d)
        with ui.dialog() as dlg, ui.card().classes("max-w-xl"):
            ui.label(f"Move J{model.joint}?").classes("text-lg font-bold")
            ui.label(f"J{model.joint} moves {d:g}° (the other way when a soft limit or the table is near) and back at "
                     f"{sp:g} % speed (the planner's scale: acceleration at its square), with the gains in force. "
                     "Every other joint holds.").classes(
                "text-sm")
            ui.label(note).classes("text-sm" + (" text-red-700 font-semibold" if note.startswith("REFUSED") else ""))
            ui.label("Is the arm's path clear? Keep a hand near the E-stop.").classes("text-sm font-semibold")
            with ui.row().classes("gap-2 justify-end w-full mt-2"):
                ui.button("Cancel", on_click=lambda: dlg.submit(False)).props("outline")
                ui.button("Move", on_click=lambda: dlg.submit(True)).props("color=warning")
        if await dlg:
            await act(model.motion_test, d, sp, str(mot_label.value or "").strip())

    def plan_text():
        p = model.speed_preview(spd_speed.value or 0, spd_dist.value or None, record=spd_rec.value or "voltage")
        if "error" in p:
            return f"J{model.joint}: {p['error']}."
        return (f"J{model.joint} at {p['speed_pct']:g} %: {p['v_dps']:.0f}°/s (its limit {p['v_lim_dps']:.0f}); speeds up "
                f"in {p['ramp_s']:.2f} s over {p['ramp_deg']:.0f}°, cruises {p['cruise_s']:.2f} s — {p['total_deg']:.0f}° "
                f"out, then back (the jog's ramp {p['jog_ramp_s']:g} s, "
                f"{'S-curve' if p['jog_scurve'] else 'trapezoid'})")

    async def on_speed():
        sp, d = float(spd_speed.value or 0), (float(spd_dist.value) if spd_dist.value else None)
        text = plan_text()
        note = await run.io_bound(model.sweep_note, "speed", sp, d, spd_rec.value or "voltage")
        with ui.dialog() as dlg, ui.card().classes("max-w-xl"):
            ui.label(f"Jog J{model.joint}?").classes("text-lg font-bold")
            ui.label(text + ". Up where there is room (the soft limits and the table), else down; every other joint "
                     "holds; it ends where it began.").classes("text-sm")
            ui.label(note).classes("text-sm" + (" text-red-700 font-semibold" if note.startswith("REFUSED") else ""))
            ui.label("Is the arm's path clear for that whole distance? Keep a hand near the E-stop.").classes(
                "text-sm font-semibold")
            with ui.row().classes("gap-2 justify-end w-full mt-2"):
                ui.button("Cancel", on_click=lambda: dlg.submit(False)).props("outline")
                ui.button("Move", on_click=lambda: dlg.submit(True)).props("color=warning")
        if await dlg:
            await act(model.speed_test, sp, d, str(spd_label.value or "").strip(), spd_rec.value or "voltage")

    async def on_load():
        if not load_sel.value:
            ui.notify("Choose a saved run first", type="warning")
            return
        await act(model.load, load_sel.value)

    async def on_ref():
        ref = await act(model.take_hold_reference)
        if ref is not None:
            ui.notify(f"J{model.joint} holds at {ref:.1f} mA rms: the reference", type="info")

    def on_select(_e):
        if seen["syncing"]:
            return
        model.set_visible([r["id"] for r in table.selected])

    joint_sel.on_value_change(on_joint)
    read_btn.on_click(lambda: act(model.read))
    back_btn.on_click(on_back)
    apply_btn.on_click(on_apply)
    reset_btn.on_click(fill_inputs)
    save_btn.on_click(on_save)
    bw_btn.on_click(on_fill_bw)
    step_btn.on_click(on_step)
    sweep_btn.on_click(on_sweep)
    stop_btn.on_click(on_stop)
    rec_btn.on_click(on_record)
    mot_btn.on_click(on_motion)
    spd_btn.on_click(on_speed)
    edge_btn.on_click(on_edge)
    edge_stop.on_click(on_edge_stop)
    kind_btn.on_click(on_kind)
    load_btn.on_click(on_load)
    clear_btn.on_click(model.clear_runs)
    ref_btn.on_click(on_ref)
    auto_sw.on_value_change(lambda e: setattr(model, "auto_revert", bool(e.value)))
    table.on_select(on_select)

    buttons = (read_btn, back_btn, apply_btn, save_btn, step_btn, sweep_btn, rec_btn, mot_btn, spd_btn, load_btn,
               edge_btn, kind_btn)

    def refresh():
        # messages first, whatever tab the page shows: "the XML's gains were put back" must reach a user who is jogging
        for seq, utc, level, text in model.messages():
            if seq > seen["msg"]:
                seen["msg"] = seq
                log.push(f"{utc}  {text}")
                if seq > built_seq and level in ("negative", "warning"):
                    ui.notify(text, type=level, timeout=15000, multi_line=True, close_button=True)
        if is_visible is not None and not is_visible():
            return
        model.touch()
        if not seen["opened"]:
            seen["opened"] = True
            if not model.busy:
                ui.timer(0.05, lambda: act(model.read), once=True)
        state, mode = model.state()
        state_lbl.set_text(f"{state} · {mode}")
        busy = model.busy
        busy_spin.set_visibility(bool(busy))
        busy_lbl.set_text(f"{busy} …" if busy else "")
        for b in buttons:
            b.set_enabled(not busy)
        stop_btn.set_enabled(busy == "sweep")
        edge_stop.set_enabled(busy == "edge test")
        disabled = state == "DISABLED"
        if not busy:
            for b in (step_btn, sweep_btn, kind_btn):
                b.set_enabled(disabled)
            mot_btn.set_enabled(state == "ENABLED")
            spd_btn.set_enabled(state == "ENABLED")
            edge_btn.set_enabled(state == "ENABLED")
        spd_plan.set_text(plan_text())
        edge_plan.set_text(edge_text())
        # the joint, its gains
        if joint_sel.value != model.joint:
            seen["syncing"] = True
            joint_sel.value = model.joint
            seen["syncing"] = False
        if seen["read"] != model.read_seq:
            first = seen["read"] == -1
            seen["read"] = model.read_seq
            now, xml = gains_of(model.params), model.xml_of()
            for key in GAIN_KEYS:
                xml_labels[key].set_text(fmt(xml.get(key)))
                now_labels[key].set_text(fmt(now.get(key)) if model.params else "—")
                now_labels[key].classes(remove="text-amber-700 font-bold")
                if model.params and key in xml and now.get(key) is not None and not same(now[key], xml[key]):
                    now_labels[key].classes(add="text-amber-700 font-bold")
            f = model.facts
            facts_lbl.set_text("" if f is None else
                               f"J{model.joint}: R {f['r_ohm']:.2f} Ω, L {f['l_h'] * 1e3:.2f} mH stored · current loop "
                               f"{f['bandwidth_hz']:.0f} Hz · current limit {f['ilim_ma']:.0f} mA · Id setpoint "
                               f"{f['id_setpoint_ma']:.0f} mA")
            bw_lbl.set_text("" if f is None else f"now {f['bandwidth_hz']:.0f} Hz")
            kind, filt = model.kind_of(), (None if f is None else f.get("input_filter_hz"))
            kind_lbl.set_text("" if kind is None else
                              f"J{model.joint}'s speed estimate now: {kind} = {EST_KINDS.get(kind, '?')}"
                              + (f" at {f['speed_pll_hz']:.0f} Hz" if f is not None and f.get("speed_pll_hz") and kind
                                 else "")
                              + ("" if filt is None else
                                 f" · setpoint filter (parameter 74): {'off' if filt == 0 else f'{filt:g} Hz'}"))
            kind_lbl.classes(remove="text-amber-700 font-bold")
            if model.kind_other():
                kind_lbl.classes(add="text-amber-700 font-bold")
            if model.params or first:
                fill_inputs()
        tuned = model.tuned_joints()
        banner.set_visibility(bool(tuned))
        if tuned:
            parts = []
            if model.joint in tuned:
                names = model.differs()
                if names:
                    parts.append(f"J{model.joint} runs gains that are not the XML's: "
                                 f"{gains_text({k: gains_of(model.params)[k] for k in names})}")
                if model.kind_other():
                    parts.append(f"J{model.joint}'s speed estimate is the {EST_KINDS.get(model.kind_of(), '?')}, not "
                                 f"the {EST_KINDS[EST_KIND_DEFAULT]} the XML's gains go with")
            others = [f"J{j}" for j in tuned if j != model.joint]
            if others:
                parts.append(f"{', '.join(others)} also hold{'s' if len(others) == 1 else ''} gains of "
                             f"{'its' if len(others) == 1 else 'their'} own (select the joint to put them back)")
            banner_lbl.set_text(" · ".join(parts) + ". They last until RTI restarts.")
            back_btn.set_visibility(model.joint in tuned)
        watched = model.watched_joints()
        tuned_lbl.set_text("Watching: " + (", ".join(f"J{j}" for j in watched) if watched else "no joint is tuned")
                           + ("" if model.at_rest() else " — moving: judged with the motion limit"))
        # the hold
        j = model.joint
        rms = float(model.hold_rms[j - 1]) if j - 1 < len(model.hold_rms) else float("nan")
        ref, limit = model.hold_ref_of(j), model.hold_limit(j)
        restless = rms == rms and rms > limit
        if model.hold_error:
            hold_lbl.set_text(f"{NOT_WATCHED}. ({model.hold_error[:160]})")
            hold_badge.set_text("NOT WATCHED")
            hold_badge.props("color=warning")
        else:
            hold_lbl.set_text(f"J{j}: {fmt(rms, 3) or '—'} mA rms · holds at {ref:.1f} · oscillating above {limit:.0f}")
            hold_badge.set_text("RESTLESS" if restless else "quiet")
            hold_badge.props(f"color={'negative' if restless else 'positive'}")
        t_now = time.monotonic()
        if t_now - seen["hold"] >= 1.0:
            seen["hold"] = t_now
            opts = hold_plot_options(model.hold_history(), ref)
            if opts:
                hold_chart.options.clear()
                hold_chart.options.update(opts)
                hold_chart.update()
        rec_span.set_text(f"= {1024 * int(rec_div.value or 1) * lt.LOOP_S:.2f} s, "
                          f"{1.0 / (int(rec_div.value or 1) * lt.LOOP_S):.0f} samples a second")
        # the runs
        if seen["runs"] != model.runs_rev:
            seen["runs"] = model.runs_rev
            runs = list(model.runs)
            seen["syncing"] = True
            table.rows = [table_row(r) for r in reversed(runs)]
            visible = {r["id"] for r in runs if r["visible"]}
            table.selected = [row for row in table.rows if row["id"] in visible]
            table.update()
            seen["syncing"] = False
            opts = plot_options(runs)
            plot.set_visibility(bool(opts))
            empty.set_visibility(not opts)
            if opts:
                plot.options.clear()
                plot.options.update(opts)
                plot.update()
            folders = model.saved_folders()
            if list(load_sel.options) != folders:
                load_sel.set_options(folders, value=(load_sel.value if load_sel.value in folders else None))

    ui.timer(0.5, refresh)
    return {"refresh": refresh, "inputs": inputs, "table": table, "plot": plot, "log": log, "joint": joint_sel,
            "bandwidth": bw_in, "sweep_text": sweep_text, "sweep_kpv": sweep_kpv,
            "record_divider": rec_div,
            "buttons": {"read": read_btn, "back": back_btn, "apply": apply_btn, "reset": reset_btn, "save": save_btn,
                        "fill": bw_btn, "step": step_btn, "sweep": sweep_btn, "stop": stop_btn,
                        "record": rec_btn, "motion": mot_btn, "speed": spd_btn, "load": load_btn, "clear": clear_btn,
                        "reference": ref_btn, "edge": edge_btn, "edge_stop": edge_stop, "estimate": kind_btn},
            "motion_distance": mot_dist, "motion_speed": mot_speed, "speed_speed": spd_speed,
            "speed_distance": spd_dist, "speed_plan": spd_plan, "speed_record": spd_rec,
            "edge_speed": edge_speed, "edge_factor": edge_factor, "edge_step": edge_step, "edge_plan": edge_plan,
            "estimate_kind": kind_sel, "estimate_now": kind_lbl}
