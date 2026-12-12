"""J5 test tab — a TEMPORARY dashboard panel for pushing J5 by hand (2026-12-10, the user: "can we like have a small
temp section in gui where we can toggle all this stuff so 104, velocity hold, position hold and that 58 ... Also
disable those safety things where if i go over some speed it switches and over some position. I want to see clearly
with my hands if there is some difference or not").

What it does:
  - the hold: Position hold (a latched error cleared first, then enable + EXEC: the drive holds the position J5 is at)
    or Velocity hold (disable: the drive holds zero speed);
  - J5's drive parameters 104 (the d current that follows the load, firmware 112's B build: mA per A of the q
    setpoint, 0-500) and 58 (a fixed d current, mA) written into the drive's RAM: the arm is disabled for the write and
    the position hold put back after it; both are read back after every write and on "Read". Never saved: a power-off
    drops them;
  - three safety checks, stop or warn (set_safety_check: OVERSPEED where the robot drives the arm, OUT_OF_RANGE,
    JOINT_SWING), shown from shared memory; every RTI restart puts system.xml's values back (stop);
  - a live count from RTI's trace, by TODO/top_speed_accel_files/push_runs.py's rule (j5_b_push.py's summary): a push
    at the limit = |J5 current| > RUN_MA, gaps up to GAP_TICKS joined, one sign, at least MIN_TICKS; it BROKE LOOSE
    when inside it the current passed OVER_MA or J5 stepped more than STEP_DEG in one 4 ms tick; the speed at which J5
    lost its grip = the fastest of the 3 ticks before that. Counted per setting (the hold from the trace's mode, 104
    and 58 from the last read-back). With 104 = 0 J5 let go from 179 deg/s, with 200 not below 486 (2026-12-10).

Remove: delete this file and the lines in nicegui_test.py that mention add_j5_test_tab / tab_j5_test.
"""
import threading
import time
from collections import deque

import numpy as np
from nicegui import ui

from utility.trace_ring import TraceReader

JOINT = 5                                   # 1-based; also the drive's number for the drive-parameter commands
RUN_MA, GAP_TICKS, MIN_TICKS = 2250.0, 50, 10
OVER_MA, STEP_DEG, TOP_DPS = 3000.0, 2.5, 441.0
KEEP_ROWS = 7500                            # 30 s of the trace at 4 ms
CHECKS = (("overspeed", "OVERSPEED", "over 1.2 x the speed limit (J5: 529 deg/s) where the robot drives the arm"),
          ("joint_limit", "OUT_OF_RANGE", "past a soft limit + 2 deg (J5: -98 / +93 deg) where the robot drives the arm"),
          ("joint_swing", "JOINT_SWING", "full current one way, the other way and back while held still"))
MODE_NAMES = ("off", "warn", "stop")


class PushCounter:
    """One per dashboard process (every page shows the same count). poll() is called by the pages' timers (at most
    every 0.2 s); set_setting() by the command sender's thread after a read-back."""

    def __init__(self):
        self.lock = threading.Lock()
        self.reader, self.cols, self.modes = None, None, []
        self.buf = np.empty((0, 5))
        self.latest = None                  # tick, mode, J5 rad, rad/s, mA
        self.done_upto = -1.0               # the trace tick of the last run counted
        self.p104 = self.p58 = None
        self.read_at = ""
        self.stats, self.events = {}, deque(maxlen=12)
        self._last_poll = 0.0

    def set_setting(self, p104, p58):
        with self.lock:
            self.p104 = None if p104 is None else int(p104)
            self.p58 = None if p58 is None else int(p58)
            self.read_at = time.strftime("%H:%M:%S")

    def reset(self):
        with self.lock:
            self.stats.clear()
            self.events.clear()

    def poll(self):
        with self.lock:
            now = time.monotonic()
            if now - self._last_poll < 0.2:
                return
            self._last_poll = now
            if self.reader is None or self.reader.stale():
                self.reader = TraceReader.attach()
                if self.reader is None:
                    return
                lay = self.reader.layout
                arrays = {n: s0 for n, s0, _z in lay["arrays"]}
                scal = dict(lay["scalars"])
                self.cols = [scal["tick"], scal["mode"]] + [arrays[n] + JOINT - 1 for n in ("j_p", "j_s", "m_c")]
                self.modes = list(lay["modes"])
                self.buf = np.empty((0, 5))
                self.done_upto = -1.0                # a new RTI counts its ticks from 0 again
            rows, _lost = self.reader.poll()
            if not len(rows):
                return
            a = rows[:, self.cols].astype(np.float64)
            self.latest = a[-1].copy()
            if len(self.buf) and a[0, 0] != self.buf[-1, 0] + 1.0:
                self.buf = np.empty((0, 5))          # rows lost (the tab was hidden): a gap is no 2.5 deg step
            self.buf = np.concatenate([self.buf, a])[-KEEP_ROWS:]
            self._count()

    def _hold(self, mode_code):
        name = self.modes[int(mode_code)] if 0 <= int(mode_code) < len(self.modes) else str(int(mode_code))
        return "position" if name == "EXEC" else ("velocity" if name in ("IDLE", "ACTIVE_ERROR") else name)

    def _count(self):
        """The pushes that ended (no hot tick for GAP_TICKS), each counted once."""
        b = self.buf
        tick, q, v, c = b[:, 0], np.degrees(b[:, 2]), np.degrees(b[:, 3]), b[:, 4]
        runs = []
        for i in np.flatnonzero(np.abs(c) > RUN_MA):
            if runs and i - runs[-1][1] <= GAP_TICKS and np.sign(c[i]) == np.sign(c[runs[-1][0]]):
                runs[-1][1] = i
            else:
                runs.append([i, i])
        last = len(b) - 1
        for i0, i1 in runs:
            if i1 - i0 < MIN_TICKS or tick[i0] <= self.done_upto or last - i1 <= GAP_TICKS:
                continue
            self.done_upto = float(tick[i0])
            bad = np.flatnonzero((np.abs(c[i0 + 1:i1 + 1]) > OVER_MA) | (np.abs(np.diff(q[i0:i1 + 1])) > STEP_DEG))
            grip = None
            if bad.size:
                k = i0 + 1 + int(bad[0])
                grip = float(np.abs(v[max(0, k - 3):k]).max())
            key = (self._hold(b[i0, 1]), self.p104, self.p58)
            s = self.stats.setdefault(key, {"pushes": 0, "loose": 0, "inside": 0, "lowest": None})
            s["pushes"] += 1
            if grip is not None:
                s["loose"] += 1
                s["inside"] += grip < TOP_DPS
                s["lowest"] = grip if s["lowest"] is None else min(s["lowest"], grip)
            verdict = "held" if grip is None else (f"BROKE LOOSE at {grip:.0f} deg/s"
                                                    + (" (inside the working range)" if grip < TOP_DPS else ""))
            self.events.appendleft(f"{time.strftime('%H:%M:%S')}  {key[0]} hold, 104 = {key[1]}, 58 = {key[2]}: "
                                   f"{'+' if c[i0] > 0 else '-'} push, J5 {q[i0]:+.0f} -> {q[i1]:+.0f} deg, top "
                                   f"{np.abs(v[i0:i1 + 1]).max():.0f} deg/s, {np.abs(c[i0:i1 + 1]).max():.0f} mA — {verdict}")


COUNTER = PushCounter()


def _read_params(r):
    """Read J5's drive parameters (paced inside RTI, ~1 s) and keep 104 / 58 for the count."""
    r.read_drive_parameters(JOINT, wait=True)
    ps = {e["number"]: e["value"] for e in r.get_drive_parameters(JOINT)["drives"][f"J{JOINT}"]["parameters"]}
    COUNTER.set_setting(ps.get(104), ps.get(58))


def _write(number, value):
    """The write needs the arm disabled: disable, write, read back, and the position hold back if it was on."""
    def do(r):
        was_on = r.get_status().get("state") == "ENABLED"
        if was_on:
            r.disable(wait=True)
        try:
            r.write_drive_parameter(JOINT, number, int(value))
        finally:
            _read_params(r)
            if was_on:
                r.enable(wait=True)
                r.enter_exec_mode(wait=True)
    return do


def _switch(check, mode):
    """A safety check to `mode` (a zero-argument factory for the buttons)."""
    def do(r):
        r.set_safety_check(check, mode)
    return do


def _all(mode):
    def do(r):
        for k, _n, _w in CHECKS:
            r.set_safety_check(k, mode)
    return do


def _position_hold(r):
    if r.get_status().get("mode") == "ACTIVE_ERROR":
        r.clear_errors(wait=True)
    r.enable(wait=True)
    r.enter_exec_mode(wait=True)


def _click(exec_fn, fn, label):
    """A button's handler that sends fn (no arguments: NiceGUI then passes no event)."""
    def on_click():
        exec_fn(fn, label)
    return on_click


def add_j5_test_tab(shared_data, exec_fn, poll_fn, is_visible):
    """The tab. exec_fn(fn, label): a RobotClient call that changes the robot (takes control); poll_fn(fn, label): a
    read; is_visible(): the tab is shown (the count polls only then)."""
    ui.label("J5 test — TEMPORARY: push J5 by hand with 104 / 58 / the hold / the safety checks switched here. "
             "Nothing is saved in the drive; every RTI restart puts the safety checks back to stop.").classes("text-sm")
    banner = ui.label("").classes("text-white bg-red-600 px-2 py-1 rounded font-bold")

    with ui.card().classes("w-full"):
        ui.label("Hold").classes("font-bold")
        with ui.row().classes("items-center"):
            ui.button("Position hold (EXEC)", on_click=lambda: exec_fn(_position_hold, "position hold"))
            ui.button("Velocity hold (disabled)", on_click=lambda: exec_fn(lambda r: r.disable(wait=True),
                                                                            "velocity hold"))
            ui.button("Clear errors", on_click=lambda: exec_fn(lambda r: r.clear_errors(wait=True), "clear errors"))
        live = ui.label("").classes("font-mono")

    with ui.card().classes("w-full"):
        ui.label("J5's drive (RAM only, written with the arm disabled; the position hold comes back after)").classes(
            "font-bold")
        setting = ui.label("").classes("font-mono")
        with ui.row().classes("items-center"):
            n104 = ui.number("104 (mA per A, 0-500)", value=200, min=0, max=500, step=50, format="%.0f").classes("w-48")
            ui.button("Write 104", on_click=lambda: exec_fn(_write(104, n104.value or 0), "write 104"))
            ui.button("104 = 0", on_click=lambda: exec_fn(_write(104, 0), "write 104"))
            ui.button("104 = 200", on_click=lambda: exec_fn(_write(104, 200), "write 104"))
        with ui.row().classes("items-center"):
            n58 = ui.number("58 (mA)", value=0, min=-2000, max=2000, step=100, format="%.0f").classes("w-48")
            ui.button("Write 58", on_click=lambda: exec_fn(_write(58, n58.value or 0), "write 58"))
            ui.button("58 = 0", on_click=lambda: exec_fn(_write(58, 0), "write 58"))
            ui.button("58 = +500", on_click=lambda: exec_fn(_write(58, 500), "write 58"))
            ui.button("Read", on_click=lambda: poll_fn(_read_params, "read J5"))

    with ui.card().classes("w-full"):
        ui.label("Safety checks (the whole arm; stop = as shipped)").classes("font-bold")
        mode_labels = {}
        for key, name, what in CHECKS:
            with ui.row().classes("items-center"):
                mode_labels[key] = ui.label("").classes("font-mono w-56")
                ui.label(what).classes("text-sm text-gray-500 w-96")
                ui.button("warn", color="orange", on_click=_click(exec_fn, _switch(key, "warn"), f"{key} warn"))
                ui.button("stop", on_click=_click(exec_fn, _switch(key, "stop"), f"{key} stop"))
        with ui.row():
            ui.button("All three to warn", color="orange", on_click=lambda: exec_fn(_all("warn"), "all warn"))
            ui.button("All three to stop", on_click=lambda: exec_fn(_all("stop"), "all stop"))

    with ui.card().classes("w-full"):
        with ui.row().classes("items-center"):
            ui.label("Live count (pushes at J5's current limit; push_runs.py's rule)").classes("font-bold")
            ui.button("Reset", on_click=COUNTER.reset)
        table = ui.table(columns=[
            {"name": "hold", "label": "hold", "field": "hold"},
            {"name": "p104", "label": "104", "field": "p104"},
            {"name": "p58", "label": "58", "field": "p58"},
            {"name": "pushes", "label": "pushes at the limit", "field": "pushes"},
            {"name": "loose", "label": "broke loose", "field": "loose"},
            {"name": "inside", "label": f"of them below {TOP_DPS:.0f} deg/s", "field": "inside"},
            {"name": "lowest", "label": "lowest grip-loss speed (deg/s)", "field": "lowest"},
        ], rows=[]).classes("w-full")
        events = ui.label("").classes("font-mono text-xs whitespace-pre")

    def refresh():
        if not is_visible():
            return
        COUNTER.poll()
        modes = {}
        for key, name, _w in CHECKS:
            try:
                modes[key] = MODE_NAMES[min(2, max(0, int(shared_data.rti[f"{key}_mode"][0])))]
            except (KeyError, IndexError, ValueError):
                modes[key] = "?"
            mode_labels[key].text = f"{name}: {modes[key].upper()}"
            mode_labels[key].classes(replace="font-mono w-56 " + ("text-green-700" if modes[key] == "stop"
                                                                  else "text-red-600 font-bold"))
        weak = [n for k, n, _w in CHECKS if modes[k] != "stop"]
        banner.text = (f"SAFETY CHECKS NOT STOPPING: {', '.join(weak)} — back to stop with the buttons, or at the next "
                       f"RTI restart" if weak else "")
        banner.visible = bool(weak)
        lt = COUNTER.latest
        try:
            state = f"{shared_data.robot_state.get()} {shared_data.robot_mode.get()}"
        except Exception:
            state = "?"
        live.text = (f"robot {state} | J5 {np.degrees(lt[2]):+7.1f} deg  {np.degrees(lt[3]):+7.0f} deg/s  "
                     f"{lt[4]:+6.0f} mA" if lt is not None else f"robot {state} | J5: no trace yet")
        setting.text = (f"J5 holds 104 = {COUNTER.p104}, 58 = {COUNTER.p58} (read {COUNTER.read_at})"
                        if COUNTER.read_at else "J5: not read yet — press Read")
        with COUNTER.lock:
            rows = [{"hold": k[0], "p104": str(k[1]), "p58": str(k[2]), "pushes": s["pushes"], "loose": s["loose"],
                     "inside": s["inside"], "lowest": "-" if s["lowest"] is None else f"{s['lowest']:.0f}"}
                    for k, s in COUNTER.stats.items()]
            ev = "\n".join(COUNTER.events)
        table.rows = rows
        table.update()
        events.text = ev

    ui.timer(0.25, refresh)
