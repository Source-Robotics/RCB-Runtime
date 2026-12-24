"""The Plots tab's values and actions: what is sampled from shared memory into the tab's history, in which units, the
event markers, the window, each chart's traces and y range, the TCP path and the CSV.

No NiceGUI here. One plain dict per page holds the tab's whole state (`new_state`): the history, the toolbar's
choices, and per chart the joints shown, the Y lock and whether it is collapsed. The page calls `sample` and
`watch_events` on every plot tick, whether the tab is shown or not, so the history stays continuous; only when the tab
is shown and not paused does it draw a frame: `frame` gives what every chart of it shares, `chart_points`,
`cmd_note` and `y_range` what one chart shows. The chart options, the themes, the colours, the chart heights and the
snapshot dialog stay in the page (look): an event is a KIND here (`EVENT_MODE`, `EVENT_ERROR`, `EVENT_ESTOP`), the
page gives it its colour.

The x axis is RTI's loop tick. A window is chosen in seconds (`WINDOWS_S`) and turned into ticks with the robot XML's
loop time (`delta_t`), so its label is right for any loop time; the history holds the longest window's samples at the
plot rate, with half again as margin.

The units (the toolbar's Units, `state["unit"]`):
  'motor'  what the drives report: position in ticks, speed in ticks/s, current in mA; "commanded" is what RTI put
           on the CAN wire (motor_*_sent), and a channel RTI left unset that tick (NaN) is no point
  'joint'  joint space: position, speed, acceleration, jerk in rad..., torque in Nm, the external joint torque
  'tcp'    the tool centre point: pose, twist and acceleration (m and rad), the external wrench in the world and tool
           frames; the TCP path chart. The measured acceleration is RTI's raw Cartesian one; the commanded and target
           ones are worked out here from two speed samples
Angles follow the page's Angles toggle (gui_page_core.angle); the page starts the history afresh when the units or
the Angles toggle change (`clear_history`), so two units never share a chart.

Checked by dummy_test_scripts/test_gui_plots_core.py against a recording of the page before the split.
"""
from collections import deque

import gui_page_core as page_core
from data.shared_memory_index import ESTOP_1

WINDOWS_S = (5, 15, 30)            # the toolbar's Window choices, in seconds
DEFAULT_WINDOW_S = 15
HISTORY_MARGIN = 1.5               # the history holds the longest window's samples times this
DEFAULT_DELTA_T = 0.005            # the loop time when the robot XML gives none (s)
EVENTS_KEPT = 200                  # markers remembered

# One chart per key. jerk / etrq are joint-space extras; fext / ftool are the Cartesian external wrench (world and
# tool frame). etrq / fext / ftool have no commanded, target or filtered trace; jerk has a filtered one only.
KEYS = ('pos', 'spd', 'acc', 'cur', 'jerk', 'etrq', 'fext', 'ftool')

# What feeds each chart per unit: key -> (shared-memory group, field, y-axis label, chart title). TCP acceleration
# has no field: the measured one is tcp['TCP_acceleration_raw'], the commanded / target ones are worked out.
UNIT_META = {
    'motor': {
        'pos': ('motor', 'motor_position', 'ticks',   'Motor Position'),
        'spd': ('motor', 'motor_speed',    'ticks/s', 'Motor Speed'),
        'cur': ('motor', 'motor_current',  'mA',      'Motor Current'),
    },
    'joint': {
        'pos': ('joint', 'joint_position',     'rad',      'Joint Position'),
        'spd': ('joint', 'joint_speed',        'rad/s',    'Joint Speed'),
        'acc': ('joint', 'joint_acceleration', 'rad/s^2',  'Joint Acceleration'),
        'cur': ('joint', 'joint_torque',       'Nm',       'Joint Torque'),
        'jerk': ('joint', 'joint_jerk',        'rad/s^3',  'Joint Jerk'),
        # External joint torque: per joint (Nm), but stored in the tcp group.
        'etrq': ('tcp',  'torque_external',    'Nm',       'External Joint Torque (valid while moving)'),
    },
    'tcp': {
        'pos': ('tcp', 'robot_pose', 'm / rad', 'TCP Pose'),
        'spd': ('tcp', 'TCP_speed',  'm/s / rad/s', 'TCP Speed'),
        'acc': (None, None, 'm/s^2 / rad/s^2', 'TCP Acceleration'),
        # External wrench [Fx, Fy, Fz, Mx, My, Mz] in each frame.
        'fext':  ('tcp', 'force_external',      'N / Nm', 'TCP External Wrench (World)'),
        'ftool': ('tcp', 'force_external_tool', 'N / Nm', 'TCP External Wrench (Tool)'),
    },
}
# (y-axis label, title) of a chart that is not part of the CURRENT units: it is hidden then, but keeps sane labels
# for when the units switch back.
KEY_HOME_LABEL = {
    'pos':   ('rad', 'Joint Position'),
    'spd':   ('rad/s', 'Joint Speed'),
    'acc':   ('rad/s^2', 'Joint Acceleration'),
    'cur':   ('mA', 'Motor Current'),
    'jerk':  ('rad/s^3', 'Joint Jerk'),
    'etrq':  ('Nm', 'External Joint Torque'),
    'fext':  ('N / Nm', 'TCP External Wrench (World)'),
    'ftool': ('N / Nm', 'TCP External Wrench (Tool)'),
}
# The commanded trace (dashed), per unit: key -> field (motor -> the motor group, tcp -> tcp, joint -> joint). In
# motor units it is what RTI actually sent on the CAN wire, in the same units as the measured trace.
CMD_FIELD = {
    'motor': {'pos': 'motor_position_sent',
              'spd': 'motor_speed_sent',
              'cur': 'motor_current_sent'},
    'joint': {'pos': 'joint_position_commanded',
              'spd': 'joint_speed_commanded',
              'acc': 'joint_acceleration_commanded',
              'cur': 'joint_torque_commanded'},
    'tcp':   {'pos': 'TCP_pose_commanded',
              'spd': 'TCP_speed_commanded'},
}
# The target trace (dotted): joint and TCP units only.
TGT_FIELD = {
    'joint': {'pos': 'joint_position_target',
              'spd': 'joint_speed_target',
              'acc': 'joint_acceleration_target',
              'cur': 'joint_torque_target'},
    'tcp':   {'pos': 'TCP_pose_target',
              'spd': 'TCP_speed_target'},
}
# The filtered trace (dash-dot): only where a _filtered twin exists. Position is never filtered and motor units have
# no filtered fields; 'cur' is torque (current itself is not filtered).
FILT_FIELD = {
    'joint': {'spd': 'joint_speed_filtered',
              'acc': 'joint_acceleration_filtered',
              'cur': 'joint_torque_filtered',
              'jerk': 'joint_jerk_filtered'},
    'tcp':   {'spd': 'TCP_speed_filtered',
              'acc': 'TCP_acceleration_filtered'},
}
# The charts that show angles, per unit, for the Angles toggle: in joint units position / speed / acceleration / jerk
# of every joint, in TCP units the rotation components (rx, ry, rz) of pose / speed / acceleration. Torque, current,
# the external wrench, metres and motor ticks never convert.
ANGULAR_KEYS = {'joint': ('pos', 'spd', 'acc', 'jerk'), 'tcp': ('pos', 'spd', 'acc')}
TCP_LABELS = ('X', 'Y', 'Z', 'RX', 'RY', 'RZ')     # a trace's name in TCP units (J1..J6 otherwise)

# The TCP path chart's views: mode -> (x-axis label, y-axis label, x index, y index); 'iso' is an isometric-style
# view of all three (path_project).
PATH_PROJECTIONS = {
    'xy':  ('X', 'Y', 0, 1),
    'xz':  ('X', 'Z', 0, 2),
    'yz':  ('Y', 'Z', 1, 2),
    'iso': ('X-Y', 'Z + 0.5(X+Y)', None, None),
}

# The kinds of event marker (the page colours them): a mode change, an error raised, an E-stop pressed.
EVENT_MODE, EVENT_ERROR, EVENT_ESTOP = 'mode', 'error', 'estop'

# The note beside a chart's title when the commanded trace is on but carries nothing at all.
NOTE_NOT_ON_WIRE = '· CAN Sent: channel not commanded'      # motor units: RTI left the channel unset
NOTE_NO_COMMANDED = '· no commanded data'

# A chart's name in the Snapshot dialog and in its download's file name (snapshot_<name, lower case>.png), for every
# chart of every unit. The first four are the names the dashboard always gave; the other four were missing, so a
# snapshot in joint or TCP units raised (fixed 2026-12-19).
SNAPSHOT_TITLES = {'pos': 'Position', 'spd': 'Speed', 'acc': 'Acceleration', 'cur': 'Torque/Current',
                   'jerk': 'Jerk', 'etrq': 'External Torque',
                   'fext': 'External Wrench (World)', 'ftool': 'External Wrench (Tool)'}


def new_state(delta_t, rate_hz, joints):
    """The Plots tab's state for one page.

    delta_t: RTI's loop time from the robot XML in seconds (None or 0 -> DEFAULT_DELTA_T); rate_hz: how often the
    page samples (PLOT_REFRESH_HZ); joints: the number of joints (one trace each).

    Keys: "joints"; "delta_t"; "refresh_s" (1 / rate_hz, the time between two samples); "windows" ({'5 s': ticks,
    ...}); "window" (the window shown, in ticks; 15 s at the start); "paused"; "unit" ('motor' at the start);
    "show" (the toolbar's switches: actual on, cmd / tgt / filt off, events on); per chart key "ylock" (False),
    "selected" (one flag per joint, all on) and "collapsed" (False); the history: "ticks" and "data" / "cmd" / "tgt"
    / "filt" ({key: one deque per joint}, only for the keys that have that trace); for the TCP acceleration
    "tcp_prev_tick", "tcp_prev_valid" and "tcp_prev_speed"; "path_mode" ('xy'); "events" ((tick, label, kind),
    the last EVENTS_KEPT) and "event_prev" (what the last sample saw); "last_t" / "period_ema" for the FPS readout.
    """
    delta_t = delta_t or DEFAULT_DELTA_T
    size = int(max(WINDOWS_S) * rate_hz * HISTORY_MARGIN)
    windows = {f'{s} s': max(1, round(s / delta_t)) for s in WINDOWS_S}

    def history(keys):
        return {key: [deque(maxlen=size) for _ in range(joints)] for key in keys}

    return {
        "joints": joints, "delta_t": delta_t, "refresh_s": 1.0 / rate_hz,
        "windows": windows, "window": windows[f'{DEFAULT_WINDOW_S} s'], "paused": False, "unit": 'motor',
        "show": {"actual": True, "cmd": False, "tgt": False, "filt": False, "events": True},
        "ylock": {key: False for key in KEYS},
        "selected": {key: [True] * joints for key in KEYS},
        "collapsed": {key: False for key in KEYS},
        "ticks": deque(maxlen=size),
        "data": history(KEYS),
        "cmd": history(('pos', 'spd', 'acc', 'cur')),
        "tgt": history(('pos', 'spd', 'acc', 'cur')),
        "filt": history(('spd', 'acc', 'cur', 'jerk')),
        "tcp_prev_tick": None, "tcp_prev_valid": False,
        "tcp_prev_speed": {'actual': [0.0] * joints, 'cmd': [0.0] * joints, 'tgt': [0.0] * joints},
        "path_mode": 'xy',
        "events": deque(maxlen=EVENTS_KEPT),
        "event_prev": {'mode': None, 'err': None, 'estop': None},
        "last_t": 0.0, "period_ema": 0.0,
    }


def keys_for_unit(unit):
    """The charts a unit shows, in order."""
    if unit == 'motor':
        return ('pos', 'spd', 'cur')
    if unit == 'tcp':
        return ('pos', 'spd', 'acc', 'fext', 'ftool')
    return ('pos', 'spd', 'acc', 'cur', 'jerk', 'etrq')   # joint units


def trace_label(state, i):
    """Trace i's name: X, Y, Z, RX, RY, RZ in TCP units, J1.. otherwise."""
    return TCP_LABELS[i] if state["unit"] == 'tcp' else f'J{i+1}'


def cmd_label(unit):
    """The commanded switch's label: in motor units the trace is the literal CAN payload."""
    return 'CAN Sent' if unit == 'motor' else 'Commanded'


def chart_labels(state, page, key):
    """(title, y-axis label) of chart `key` in the current units and the page's angle unit."""
    meta = UNIT_META.get(state["unit"], {})
    if key in meta:
        _, _, ylabel, title = meta[key]
    else:
        ylabel, title = KEY_HOME_LABEL[key]
    return title, page_core.angle_label(page, ylabel)


# ── sampling ──────────────────────────────────────────────────────────────────────────────────────────────────────────

def _angle(state, page, key, i, value):
    """`value` of chart `key`, joint / axis i, in the page's angle unit (unchanged if it is not an angle)."""
    unit = state["unit"]
    if key not in ANGULAR_KEYS.get(unit, ()):
        return value
    return page_core.angle_tcp(page, value, i) if unit == 'tcp' else page_core.angle(page, value)


def _read(shared, page, state, key, i):
    """The measured sample of chart `key`, joint i, in the current units."""
    group, field, _, _ = UNIT_META[state["unit"]][key]
    return round(_angle(state, page, key, i, float(getattr(shared, group)[field][i])), 4)


def _read_cmd(shared, page, state, key, i):
    """The commanded sample. In motor units the value sent on CAN; NaN there (the channel was not commanded that
    tick) is None, so no point is drawn instead of a NaN."""
    unit = state["unit"]
    if unit == 'motor':
        value = float(shared.motor[CMD_FIELD['motor'][key]][i])
        return None if value != value else round(value, 4)      # value != value is the NaN test
    if unit == 'tcp':
        return round(_angle(state, page, key, i, float(shared.tcp[CMD_FIELD['tcp'][key]][i])), 4)
    return round(_angle(state, page, key, i, float(shared.joint[CMD_FIELD['joint'][key]][i])), 4)


def _read_tgt(shared, page, state, key, i):
    """The target sample (joint and TCP units)."""
    if state["unit"] == 'tcp':
        return round(_angle(state, page, key, i, float(shared.tcp[TGT_FIELD['tcp'][key]][i])), 4)
    return round(_angle(state, page, key, i, float(shared.joint[TGT_FIELD['joint'][key]][i])), 4)


def _read_filt(shared, page, state, key, i):
    """The filtered sample, or None where the units / chart have no filtered twin."""
    field = FILT_FIELD.get(state["unit"], {}).get(key)
    if field is None:
        return None
    group = shared.tcp if state["unit"] == 'tcp' else shared.joint
    return round(_angle(state, page, key, i, float(group[field][i])), 4)


def sample(state, shared, page):
    """Add one sample of every chart of the current units to the history; returns RTI's tick it was taken at."""
    tick = int(shared.rti["loop_tick"][0])
    state["ticks"].append(tick)
    data, cmd, tgt, filt = state["data"], state["cmd"], state["tgt"], state["filt"]
    unit = state["unit"]
    if unit == 'motor':
        for i in range(state["joints"]):
            for key in ('pos', 'spd', 'cur'):
                data[key][i].append(_read(shared, page, state, key, i))
                cmd[key][i].append(_read_cmd(shared, page, state, key, i))
    elif unit == 'joint':
        for i in range(state["joints"]):
            for key in ('pos', 'spd', 'acc', 'cur'):
                data[key][i].append(_read(shared, page, state, key, i))
                cmd[key][i].append(_read_cmd(shared, page, state, key, i))
                tgt[key][i].append(_read_tgt(shared, page, state, key, i))
            for key in ('spd', 'acc', 'cur', 'jerk'):
                filt[key][i].append(_read_filt(shared, page, state, key, i))
            data['jerk'][i].append(_read(shared, page, state, 'jerk', i))
            data['etrq'][i].append(_read(shared, page, state, 'etrq', i))
    else:
        _sample_tcp(state, shared, page, tick)
    return tick


def _sample_tcp(state, shared, page, tick):
    """One TCP sample. The commanded and target accelerations are the change of their speed since the last sample
    over the ticks in between (one sample period when the tick did not move on); 0 at the first sample."""
    prev_tick = state["tcp_prev_tick"]
    dt = ((tick - prev_tick) * state["delta_t"] if prev_tick is not None and tick > prev_tick
          else state["refresh_s"])
    if dt <= 0:
        dt = state["refresh_s"]
    data, cmd, tgt, filt = state["data"], state["cmd"], state["tgt"], state["filt"]
    prev = state["tcp_prev_speed"]
    for i in range(state["joints"]):
        spd = _read(shared, page, state, 'spd', i)
        spd_cmd = _read_cmd(shared, page, state, 'spd', i)
        spd_tgt = _read_tgt(shared, page, state, 'spd', i)
        # The measured TCP acceleration is the RAW Cartesian one, so the filtered trace adds something.
        acc = _angle(state, page, 'acc', i, float(shared.tcp['TCP_acceleration_raw'][i]))
        if state["tcp_prev_valid"]:
            acc_cmd = (spd_cmd - prev['cmd'][i]) / dt
            acc_tgt = (spd_tgt - prev['tgt'][i]) / dt
        else:
            acc_cmd = acc_tgt = 0.0
        data['pos'][i].append(_read(shared, page, state, 'pos', i))
        data['spd'][i].append(spd)
        data['acc'][i].append(round(float(acc), 4))
        cmd['pos'][i].append(_read_cmd(shared, page, state, 'pos', i))
        cmd['spd'][i].append(spd_cmd)
        cmd['acc'][i].append(round(float(acc_cmd), 4))
        tgt['pos'][i].append(_read_tgt(shared, page, state, 'pos', i))
        tgt['spd'][i].append(spd_tgt)
        tgt['acc'][i].append(round(float(acc_tgt), 4))
        filt['spd'][i].append(_read_filt(shared, page, state, 'spd', i))
        filt['acc'][i].append(_read_filt(shared, page, state, 'acc', i))
        data['fext'][i].append(_read(shared, page, state, 'fext', i))
        data['ftool'][i].append(_read(shared, page, state, 'ftool', i))
        prev['actual'][i] = spd
        prev['cmd'][i] = spd_cmd
        prev['tgt'][i] = spd_tgt
    state["tcp_prev_tick"] = tick
    state["tcp_prev_valid"] = True


def watch_events(state, shared, tick):
    """Note a marker at `tick` for a mode change, an error raised and an E-stop pressed (the hardware channel or the
    software E-stop) since the last call; the first call only learns what is there."""
    mode = shared.robot_mode.get()
    error = int(shared.rti['error_active'][0])
    estop = int(shared.gpio_states[ESTOP_1]) == 0 or bool(shared.rti['software_estop'][0])
    prev = state["event_prev"]
    if prev['mode'] is not None and mode != prev['mode']:
        state["events"].append((tick, mode, EVENT_MODE))
    if prev['err'] is not None and error and not prev['err']:
        state["events"].append((tick, 'ERROR', EVENT_ERROR))
    if prev['estop'] is not None and estop and not prev['estop']:
        state["events"].append((tick, 'E-STOP', EVENT_ESTOP))
    prev['mode'], prev['err'], prev['estop'] = mode, error, estop


def clear_history(state):
    """Start the history afresh (the units or the angle unit changed): every sample goes, the markers stay."""
    state["ticks"].clear()
    for group in ("data", "cmd", "tgt", "filt"):
        for buffers in state[group].values():
            for buffer in buffers:
                buffer.clear()
    state["tcp_prev_valid"] = False


def frame_period(state, now, alpha):
    """Measure the plot loop's real rate: `now` is a monotonic time in seconds, `alpha` the smoothing of the period
    (an EMA, in ms)."""
    if state["last_t"]:
        period = (now - state["last_t"]) * 1e3
        state["period_ema"] = alpha * period + (1 - alpha) * state["period_ema"]
    state["last_t"] = now


def fps_text(state):
    """The FPS readout: the measured rate, not the nominal one."""
    return f"FPS: {1000.0 / state['period_ema']:.1f}" if state["period_ema"] > 0 else "FPS: —"


# ── one frame ─────────────────────────────────────────────────────────────────────────────────────────────────────────

def overlays(state):
    """Which traces are drawn: {"actual", "cmd", "tgt", "filt"}. Commanded exists in every unit; target and filtered
    in joint and TCP units only."""
    show, unit = state["show"], state["unit"]
    return {"actual": show["actual"],
            "cmd": show["cmd"] and unit in ('motor', 'joint', 'tcp'),
            "tgt": show["tgt"] and unit in ('joint', 'tcp'),
            "filt": show["filt"] and unit in ('joint', 'tcp')}


def frame(state, tick):
    """What every chart of a frame drawn at `tick` shares: {"win_min", "win_max"} (the window, in ticks), "times"
    (the history's ticks), "start" (the first sample in the window: the last one when none is), "on" (overlays) and
    "markers" (the events in the window, when the Events switch is on: (tick, label, kind))."""
    win_min = max(0, tick - state["window"])
    times = list(state["ticks"])
    start = 0
    for start in range(len(times)):
        if times[start] >= win_min:
            break
    markers = [event for event in state["events"] if event[0] >= win_min] if state["show"]["events"] else []
    return {"win_min": win_min, "win_max": tick, "times": times, "start": start, "on": overlays(state),
            "markers": markers}


def cmd_note(state, key, on):
    """The note beside chart `key`'s title: when the commanded trace is on but every joint's latest sample is None,
    an empty trace would look like no trace at all, so it says so; '' otherwise."""
    cmd = state["cmd"].get(key)
    if on["cmd"] and cmd is not None and all(len(cmd[i]) and cmd[i][-1] is None for i in range(state["joints"])):
        return NOTE_NOT_ON_WIRE if state["unit"] == 'motor' else NOTE_NO_COMMANDED
    return ''


def _tail_points(values, times, win_min, drop_none):
    """[[tick, value], ...] of one trace in the window. A trace may be shorter than the history's ticks (it was
    switched on later): it lines up with their END."""
    values = list(values)
    at = times[len(times) - len(values):]
    return [[at[j], values[j]] for j in range(len(values))
            if at[j] >= win_min and not (drop_none and values[j] is None)]


def chart_points(state, key, frame_):
    """The points of every trace of chart `key`, in the series order of the page's chart: the measured traces of
    joint 1.. (solid), then commanded (dashed), target (dotted), filtered (dash-dot) — 4 per joint. A joint not
    selected, a trace switched off or one the chart does not have gives [] (nothing is sent for it). None samples
    (a channel not commanded, no filtered twin) are no point."""
    times, start, win_min, on = frame_["times"], frame_["start"], frame_["win_min"], frame_["on"]
    selected, data = state["selected"][key], state["data"][key]
    joints = range(state["joints"])
    points = [[[times[j], data[i][j]] for j in range(start, len(times))] if on["actual"] and selected[i] else []
              for i in joints]
    for trace, drop_none in (("cmd", True), ("tgt", False), ("filt", True)):
        buffers = state[trace].get(key)
        for i in joints:
            if on[trace] and buffers is not None and selected[i] and len(buffers[i]):
                points.append(_tail_points(buffers[i], times, win_min, drop_none))
            else:
                points.append([])
    return points


def y_range(state, key, frame_):
    """(min, max) of chart `key`'s y axis: with its Y lock on, the drawn measured / commanded / target samples of the
    selected joints in the window, 5 % padded (at least 1); (None, None) = the chart scales itself.

    A trace this chart does not have (jerk and external torque have no commanded or target one) and a sample that is
    no point (None: a CAN channel not on the wire) do not count — both raised before 2026-12-19, every frame."""
    on = frame_["on"]
    datasets = []
    if on["actual"]:
        datasets.append(state["data"][key])
    if on["cmd"]:
        datasets.append(state["cmd"].get(key))
    if on["tgt"]:
        datasets.append(state["tgt"].get(key))
    if not state["ylock"][key] or not datasets:
        return None, None
    selected, ticks, win_min = state["selected"][key], list(state["ticks"]), frame_["win_min"]
    lo, hi = None, None
    for data in datasets:
        if data is None:                                    # no such trace for this chart
            continue
        for i in range(state["joints"]):
            if not selected[i]:
                continue
            offset = len(ticks) - len(data[i])
            for j, value in enumerate(data[i]):
                index = offset + j
                if value is None or index < 0 or index >= len(ticks) or ticks[index] < win_min:
                    continue
                lo = value if lo is None else min(lo, value)
                hi = value if hi is None else max(hi, value)
    if lo is None:
        return None, None
    pad = max(1, (hi - lo) * 0.05)
    return lo - pad, hi + pad


# ── the TCP path ──────────────────────────────────────────────────────────────────────────────────────────────────────

def path_project(mode, x, y, z):
    """A TCP position (m) as a point of path view `mode` (PATH_PROJECTIONS)."""
    if mode == 'xy':
        return x, y
    if mode == 'xz':
        return x, z
    if mode == 'yz':
        return y, z
    return x - y, z + 0.5 * (x + y)          # 'iso': a simple isometric-style view of all three


def path_axis_labels(mode):
    """(x-axis, y-axis) label of path view `mode`."""
    xlabel, ylabel, _, _ = PATH_PROJECTIONS[mode]
    return xlabel, ylabel


def path_points(state, pos_buffers, win_min):
    """The TCP path in the window, from the pose history `pos_buffers` (measured, commanded or target: x, y, z are
    its first three), in the state's path view: [[x, y], ...]."""
    x_vals, y_vals, z_vals = [list(pos_buffers[i]) for i in range(3)]
    n = min(len(x_vals), len(y_vals), len(z_vals), len(state["ticks"]))
    if n <= 0:
        return []
    ticks = list(state["ticks"])[-n:]
    x_vals, y_vals, z_vals = x_vals[-n:], y_vals[-n:], z_vals[-n:]
    out = []
    for tick, x, y, z in zip(ticks, x_vals, y_vals, z_vals):
        if tick < win_min:
            continue
        px, py = path_project(state["path_mode"], float(x), float(y), float(z))
        out.append([round(px, 5), round(py, 5)])
    return out


def path_bounds(series_list):
    """(x min, x max, y min, y max) that hold every point of the path series, square (one scale on both axes) and 8 %
    padded; all None when there is no point."""
    xs, ys = [], []
    for series in series_list:
        for point in series:
            xs.append(point[0])
            ys.append(point[1])
    if not xs or not ys:
        return None, None, None, None
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    cx, cy = (xmin + xmax) / 2.0, (ymin + ymax) / 2.0
    span = max(xmax - xmin, ymax - ymin, 0.001)
    half = span / 2.0 + span * 0.08
    return cx - half, cx + half, cy - half, cy + half


# ── actions ───────────────────────────────────────────────────────────────────────────────────────────────────────────

def toggle_pause(state):
    """Pause or resume drawing (sampling goes on); returns whether it is paused now."""
    state["paused"] = not state["paused"]
    return state["paused"]


def set_window(state, label):
    """Show the window `label` ('5 s', ...); the next frame draws it."""
    state["window"] = state["windows"][label]


def show(state, trace, on):
    """A toolbar switch: trace "actual", "cmd", "tgt", "filt" or "events" drawn or not."""
    state["show"][trace] = bool(on)


def set_unit(state, unit):
    """The Units toggle. Target and filtered have no motor-units trace: they are switched off there. Returns what the
    overlay switches show now: {"overlays_off" (target and filtered were switched off), "cmd_text", "tgt_enabled",
    "filt_enabled"}. The page then starts the history afresh."""
    state["unit"] = unit
    if unit == 'motor':
        state["show"]["tgt"] = False
        state["show"]["filt"] = False
    return {"overlays_off": unit == 'motor', "cmd_text": cmd_label(unit),
            "tgt_enabled": unit in ('joint', 'tcp'), "filt_enabled": unit in ('joint', 'tcp')}


def set_path_mode(state, mode):
    """The TCP path chart's view: 'xy', 'xz', 'yz' or 'iso'."""
    state["path_mode"] = mode


def toggle_ylock(state, key):
    """Lock chart `key`'s y axis to its data (no autoscale jitter) or free it; returns the button's text."""
    state["ylock"][key] = not state["ylock"][key]
    return 'Y: Lock' if state["ylock"][key] else 'Y: Auto'


def toggle_joint(state, key, i):
    """Show or hide joint i's traces in chart `key` (a hidden one is not sent at all); returns whether it is shown."""
    state["selected"][key][i] = not state["selected"][key][i]
    return state["selected"][key][i]


def set_all_joints(state, key, on):
    """Chart `key`'s All / None."""
    for i in range(state["joints"]):
        state["selected"][key][i] = on


def toggle_collapse(state, key):
    """Collapse chart `key` to its header bar (it is not drawn then), or open it."""
    state["collapsed"][key] = not state["collapsed"][key]


def layout(state):
    """(the charts the units show, the ones of them that are open) — the open ones share the height."""
    shown = keys_for_unit(state["unit"])
    return shown, [key for key in shown if not state["collapsed"][key]]


# ── CSV ───────────────────────────────────────────────────────────────────────────────────────────────────────────────

def csv_text(state, page):
    """The whole history as CSV, one row per sample: the tick, then every chart of the current units for every joint
    (its unit in the header), then the commanded and target columns (when the commanded / target history holds
    position samples) and the filtered ones (per chart, when it holds samples). A trace that was switched on later
    lines up with the END of the ticks; an empty cell where it has no sample."""
    keys, trace_keys = _csv_keys(state)
    joints = range(state["joints"])
    ticks = list(state["ticks"])
    measured = {k: [list(q) for q in state["data"][k]] for k in keys}
    traces = [{k: [list(q) for q in state[trace][k]] for k in trace_keys[trace]} for trace in ("cmd", "tgt", "filt")]
    lines = [','.join(_csv_header(state, page, keys, trace_keys))]
    for r in range(len(ticks)):
        row = [str(ticks[r])]
        for k in keys:
            row += [str(measured[k][i][r]) if r < len(measured[k][i]) else '' for i in joints]
        for snapshot in traces:
            for values in snapshot.values():
                offset = len(ticks) - len(values[0]) if values and values[0] else len(ticks)
                row += [str(values[i][r - offset]) if 0 <= r - offset < len(values[i]) else '' for i in joints]
        lines.append(','.join(row))
    return ''.join(line + '\n' for line in lines)


def _csv_keys(state):
    """(the charts of the current units, {"cmd" / "tgt" / "filt": the charts that get that trace's columns})."""
    keys = list(keys_for_unit(state["unit"]))
    return keys, {
        "cmd": [k for k in keys if k in state["cmd"]] if any(len(q) for q in state["cmd"]['pos']) else [],
        "tgt": [k for k in keys if k in state["tgt"]] if any(len(q) for q in state["tgt"]['pos']) else [],
        "filt": [k for k in keys if k in state["filt"] and any(len(q) for q in state["filt"][k])]}


def _csv_header(state, page, keys, trace_keys):
    """The CSV's column names: J1_pos[unit] ..., then J1_pos_cmd ..., J1_pos_target ..., J1_spd_filtered ..."""
    joints = range(state["joints"])
    header = ['tick']
    for k in keys:
        label = page_core.angle_label(page, UNIT_META[state["unit"]][k][2])
        header += [f'J{i+1}_{k}[{label}]' for i in joints]
    for trace, suffix in (("cmd", 'cmd'), ("tgt", 'target'), ("filt", 'filtered')):
        for k in trace_keys[trace]:
            header += [f'J{i+1}_{k}_{suffix}' for i in joints]
    return header


def csv_name(state, now):
    """The CSV's file name: the units and `now` (a wall-clock time, s)."""
    return f'plot_{state["unit"]}_{int(now)}.csv'
