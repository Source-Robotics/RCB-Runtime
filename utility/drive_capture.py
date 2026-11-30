"""A drive's own recording of a fault (2026-11-17, user: "auto-capture faults"; TODO/driver_110_rtb15_plan.md).

Firmware 109+ records three signals inside its own control loop (6250 Hz on a STEPFOC), 1024 samples, and can be armed
to trigger when one of its errors rises. RTI arms every drive at start (and again after Clear Errors and after reading
a capture): the motor current, its speed (/16) and the position error, every 4th loop (1562 Hz: 0.66 s, 800 samples
— 0.51 s — before the fault). When a drive's live fault bit rises (rti['node_error_bits'], from every reply), RTI
waits 0.5 s (the drive finishes the samples after the trigger), asks how many samples and where the trigger is, reads
the samples back and publishes them; recorder.py saves the file in temp_data/drive_captures/. Read 2 samples per
request, one request every other free status-poll slot — never in one request: the drive answers a buffer read with
one frame per sample "as fast as the bus takes them", ~130 ms of solid bus for 1024 samples, which would starve the
higher-numbered drives' data replies for ~30 ticks. ~4 s per capture.

Shared memory (data/shared_data.py): rti['drive_capture'] float64 [3 * 1024] the samples (channel-major, oldest first,
in the drive's units: mA, ticks/s / 16, ticks); rti['drive_capture_meta'] float64 [12]: seq (raised last, when the rest
is written), node, count, trigger index, divider, loop rate Hz, signal ids A / B / C, the fault's Unix time, its tick,
samples lost on the way.

ON DEMAND (2026-11-30, TODO/gains_tuning_plan.md T0: tuning the loops on the arm with RTI running): request() takes ONE
capture of any three signals (SIGNAL_TABLE) on one drive, with the drive's own trigger (now, or channel A rising /
falling through a level, with samples kept from before it) — the step responses of the current, speed and position
loops at the control loop's rate. It uses the same queue, so the frames per tick stay what they are: the capture's
seven settings (behind a parameter read or a sound, which go first — every drive's parameters take ~5 s; the time
allowed for the trigger counts from the moment the drive is armed), then the capture's state asked every
SCOPE_POLL_TICKS until the drive says done, then the same paced read-out. Meanwhile that drive's fault capture is off (the drive has one recorder) and the read-out of another drive's
fault waits; when the capture ends — done, the trigger never came (timeout: the capture is stopped), or the drive did
not answer — the drive's fault capture is armed again. Published apart from the fault captures (the recorder saves
those as files): rti['drive_scope'] float64 [3 * 1024], the samples as the drive sent them (int16, channel-major, oldest
first); rti['drive_scope_meta'] float64 [16]: seq (raised last, when a capture ends), state (SCOPE_STATES), the
request's number, node, count, trigger index, divider, loop rate Hz, signal ids A / B / C, trigger mode, level,
pre-trigger samples, samples lost on the way, the Unix time it ended.
"""
from __future__ import annotations

import contextlib
import logging
import time
from collections import deque
from typing import Any

import numpy as np

SIGNALS = ("iq", "velocity_16", "position_error")
SIGNAL_IDS = (1, 5, 7)                    # the library's SIGNALS numbers of the three
UNITS = ("mA", "ticks/s", "ticks")        # velocity_16 is shown x16
SCALE = (1.0, 16.0, 1.0)
DIVIDER, PRETRIGGER, LENGTH = 4, 800, 1024
CHUNK = 2                                 # samples per buffer-read request
SETTLE_TICKS = 125                        # 0.5 s after the fault before reading: the 224 samples after it are recorded
WAIT_TICKS = 6                            # an answer is in a few ticks after asking
LOOP_RATES = {1: 6250.0, 2: 5000.0}       # STEPFOC, Spectral Micro (product id)
# the capture's parameters (the library's PARAM_CAPTURE_*)
P_SOURCE_A, P_SOURCE_B, P_SOURCE_C, P_DIVIDER, P_TRIGGER, P_LEVEL, P_PRETRIGGER = 24, 25, 26, 27, 28, 29, 30
P_STATE, P_COUNT, P_TRIGGER_INDEX = 31, 32, 33
TRIGGER_ERROR = 2
BUFFER_CAPTURE = 0
META = 12

# ---- on demand ----
TRIGGER_STOP, TRIGGER_NOW, TRIGGER_RISING, TRIGGER_FALLING = 0, 1, 3, 4
TRIGGER_NAMES = {"now": TRIGGER_NOW, "rising": TRIGGER_RISING, "falling": TRIGGER_FALLING}
CAPTURE_DONE = 3                          # the drive's capture state (parameter 31): idle 0, armed 1, recording 2, done 3
SCOPE_META = 16
SCOPE_IDLE, SCOPE_ARMING, SCOPE_WAITING, SCOPE_READING, SCOPE_DONE, SCOPE_TIMEOUT, SCOPE_FAILED = range(7)
SCOPE_STATES = {SCOPE_IDLE: "idle", SCOPE_ARMING: "arming", SCOPE_WAITING: "waiting", SCOPE_READING: "reading",
                SCOPE_DONE: "done", SCOPE_TIMEOUT: "timeout", SCOPE_FAILED: "failed"}
SCOPE_POLL_TICKS = 12                     # the capture's state is asked this often while it waits and records
# name -> (the firmware's signal number, the unit after scaling, the scale): the library's SIGNALS names. The drive
# sends int16: "velocity" saturates at +-32767 ticks/s (use velocity_16 above that), "position" is the low 16 bits
# (it wraps: channel_values() unwraps it).
SIGNAL_TABLE = {
    "iq": (1, "mA", 1.0), "id": (2, "mA", 1.0), "iq_setpoint": (3, "mA", 1.0), "velocity": (4, "ticks/s", 1.0),
    "velocity_16": (5, "ticks/s", 16.0), "position": (6, "ticks", 1.0), "position_error": (7, "ticks", 1.0),
    "electrical_angle": (8, "counts", 1.0), "encoder": (9, "counts", 1.0), "vbus_10mV": (10, "mV", 10.0),
    "sense1": (11, "counts", 1.0), "sense2": (12, "counts", 1.0), "loop_time_us": (13, "us", 1.0),
    "cogging_ff": (14, "mA", 1.0), "iq_setpoint_loop": (15, "mA", 1.0), "uq_mV": (16, "mV", 1.0),
    "ud_applied": (17, "mV", 1.0), "uq_applied": (18, "mV", 1.0),
}
SIGNAL_BY_ID = {v[0]: (k, v[1], v[2]) for k, v in SIGNAL_TABLE.items()}


class DriveCapture:
    """RTI's side (see the module docstring). step() and send_next() run in the poll slot; nothing waits."""

    def __init__(self, samples, meta, error_bits, nodes, clock=time.time, scope_samples=None, scope_meta=None):
        self.samples, self.meta, self.err = samples, meta, error_bits
        self.scope_samples, self.scope_meta = scope_samples, scope_meta      # the on-demand capture's (None: off)
        self.od: dict[str, Any] | None = None   # the on-demand capture in progress, see request()
        # Shared memory outlives RTI: a capture that was in progress when RTI stopped is gone with it. Say so
        # ("failed", a new seq), or a client waiting for it would wait for ever (found in the simulator, 2026-11-30).
        if scope_meta is not None and int(scope_meta[1]) in (SCOPE_ARMING, SCOPE_WAITING, SCOPE_READING):
            scope_meta[1] = float(SCOPE_FAILED)
            scope_meta[15] = float(clock())
            scope_meta[0] += 1.0
        self.nodes = list(nodes)
        self.clock = clock
        # ("set", node, number, value) the capture's settings | ("get", node, number) | ("buf", node, first, n) |
        # ("par", node, number, value) another parameter write (send_parameter)
        self.queue: deque = deque()
        self.prev = [0] * (max(self.nodes) + 1 if self.nodes else 0)
        self.armed: set = set()
        self.pending: deque = deque()        # (node, fault tick, fault Unix time)
        self.phase = None                    # None | "meta" | "data"
        self.node = -1
        self.count = 0
        self.fault = (0, 0.0)
        self.tick = 0
        self.last_send = 0
        self.tries = 0

    def watch(self, node) -> None:
        """Watch one more node from now on (2026-11-18, P2b: a gripper with a drive applied live after RTI started with
        a tool without one); arm it with arm()."""
        node = int(node)
        if node not in self.nodes:
            self.nodes.append(node)
            self.prev.extend([0] * (node + 1 - len(self.prev)))

    def arm(self, nodes) -> None:
        """Arm `nodes`: the three signals, the divider, the samples kept before the trigger, trigger on an error.
        Not the drive an on-demand capture runs on (arming would restart its recording): it is armed when that ends."""
        od_node = self.od["node"] if self.od is not None else None
        for n in nodes:
            if n == od_node:
                continue
            for number, value in ((P_SOURCE_A, SIGNAL_IDS[0]), (P_SOURCE_B, SIGNAL_IDS[1]), (P_SOURCE_C, SIGNAL_IDS[2]),
                                  (P_DIVIDER, DIVIDER), (P_PRETRIGGER, PRETRIGGER), (P_LEVEL, 0),
                                  (P_TRIGGER, TRIGGER_ERROR)):
                self.queue.append(("set", n, number, value))
            self.armed.add(n)

    def rearm(self, nodes) -> None:
        """Arm `nodes` again (Clear Errors) — except a drive whose capture is waiting to be read or being read: arming
        restarts its recording and would overwrite the samples on the way."""
        busy = {p[0] for p in self.pending}
        if self.phase is not None:
            busy.add(self.node)
        self.arm([n for n in nodes if n not in busy])       # (arm() itself leaves an on-demand capture's drive alone)

    def send_next(self, motors) -> None:
        """Send the next request (one frame)."""
        if not self.queue:
            return
        item = self.queue.popleft()
        m = motors[item[1]]
        if item[0] == "set" or item[0] == "par":
            m.Send_Parameter(item[2], item[3])
        elif item[0] == "get":
            params = getattr(m, "parameters", None)
            if params is not None:
                params.pop(item[2], None)
            m.Send_Get_Parameter(item[2])
        else:
            m.Send_Buffer_Read(BUFFER_CAPTURE, item[2], item[3])
        self.last_send = self.tick

    def step(self, motors) -> None:
        """Every poll tick: a rising fault bit on an armed drive is a capture to read; the reading's next step."""
        self.tick += 1
        err = self.err
        for n in self.nodes:
            e = 1 if int(err[n]) == 1 else 0
            if e and not self.prev[n] and n in self.armed:
                self.armed.discard(n)
                self.pending.append((n, self.tick, self.clock()))
                self._drop_arming(n)
            self.prev[n] = e
        if self.queue or self.tick - self.last_send < WAIT_TICKS:
            return
        if self.phase is None:
            if self.od is not None:              # an on-demand capture: a fault's read-out waits until it has ended
                self._scope_step(motors)
            elif self.pending and self.tick - self.pending[0][1] >= SETTLE_TICKS:
                self._start(motors)
        elif self.phase == "meta":
            self._after_meta(motors)
        else:
            self._after_data(motors)

    def _drop_arming(self, node) -> None:
        """On `node`'s fault edge: its arming frames not sent yet are dropped (review C10, 2026-11-21). A fault right
        after Clear Errors, while they waited, was followed by them — they restarted the drive's recording over it. Off
        the per-tick path (a fault edge only)."""
        keep = [q for q in self.queue if not (q[0] == "set" and q[1] == node)]
        self.queue.clear()
        self.queue.extend(keep)

    def _start(self, motors) -> None:
        n, t, wall = self.pending.popleft()
        self.node, self.fault, self.phase, self.tries = n, (t, wall), "meta", 0
        for number in (P_STATE, P_COUNT, P_TRIGGER_INDEX):
            self.queue.append(("get", n, number))

    def _after_meta(self, motors) -> None:
        params = getattr(motors[self.node], "parameters", None) or {}
        count = params.get(P_COUNT)
        if count is None:                     # no answer (a drive that lost power at an E-stop): once more, then give up
            self.tries += 1
            if self.tries <= 1:
                for number in (P_STATE, P_COUNT, P_TRIGGER_INDEX):
                    self.queue.append(("get", self.node, number))
            else:
                self.phase = None             # nothing to read; Clear Errors arms it again
            return
        self.count = max(0, min(int(count), LENGTH))
        if self.count == 0:
            self.phase = None
            self.arm([self.node])
            return
        cap = getattr(motors[self.node], "capture", None)
        if cap is not None:
            cap.clear()
        for first in range(0, self.count, CHUNK):
            self.queue.append(("buf", self.node, first, min(CHUNK, self.count - first)))
        self.phase = "data"

    def _after_data(self, motors) -> None:
        m = motors[self.node]
        cap = getattr(m, "capture", None) or {}
        params = getattr(m, "parameters", None) or {}
        # One list, one array, three slice copies (review D16, 2026-11-22): value by value into shared memory it cost
        # ~0.8 ms of RTI's tick for 1024 samples, now ~0.5 ms (measured off the RT core; the same numbers).
        lost, last, rows = 0, (0, 0, 0), []
        get = cap.get
        for i in range(self.count):
            row = get(i)
            if row is None:
                lost += 1
                row = last
            last = row
            rows.append(row)
        if rows:
            arr = np.asarray(rows, dtype=np.float64)
            for k in range(3):
                self.samples[k * LENGTH:k * LENGTH + self.count] = arr[:, k]
        meta = self.meta
        meta[1], meta[2] = float(self.node), float(self.count)
        trig = params.get(P_TRIGGER_INDEX)
        meta[3] = float(trig) if trig is not None else -1.0
        meta[4] = float(DIVIDER)
        meta[5] = LOOP_RATES.get(getattr(m, "product_id", None) or 1, 6250.0)
        meta[6], meta[7], meta[8] = (float(s) for s in SIGNAL_IDS)
        meta[9], meta[10], meta[11] = float(self.fault[1]), float(self.fault[0]), float(lost)
        meta[0] += 1.0                        # last: the recorder saves when it sees a new seq
        self.phase = None
        self.arm([self.node])


    def send_parameter(self, node, number, value) -> None:
        """Write ONE parameter of a drive through this queue: a frame in a free poll slot, never part of a burst
        (2026-11-30: the current gains for both axes, parameters 11 / 12 — RTI's config burst at ticks 50 / 150 / 300
        must not grow). A write still waiting for the same node and number is replaced. Not read back; kept through a
        fault and a capture request (they drop only the capture's own settings)."""
        item = ("par", int(node), int(number), value)
        for k, q in enumerate(self.queue):
            if q[0] == "par" and q[1] == item[1] and q[2] == item[2]:
                self.queue[k] = item
                return
        self.queue.append(item)

    # ---- on demand (see the module docstring) ----
    def request(self, node, sources, divider, trigger, level, pretrigger, timeout_ticks, req=0):
        """Start ONE capture on `node`: `sources` three signal numbers (channel A is the trigger's), `divider` control
        loops per sample, `trigger` TRIGGER_NOW / RISING / FALLING, `level` in channel A's units, `pretrigger` samples
        kept from before the trigger; given up `timeout_ticks` poll ticks after the drive is armed (the caller adds
        the recording's own time). Returns None when it is taken, else why not (nothing sent)."""
        node = int(node)
        if self.scope_meta is None or self.scope_samples is None:
            return "on-demand captures are not set up here"
        if self.od is not None:
            return f"a capture is already running (node {self.od['node']})"
        if node not in self.nodes:
            return f"no drive {node} here"
        if (self.phase is not None and self.node == node) or any(p[0] == node for p in self.pending):
            return "that drive's recording of a fault is still being read"
        self._drop_arming(node)                  # its fault-arming frames not sent yet would restart the recording
        self.armed.discard(node)
        for number, value in ((P_SOURCE_A, sources[0]), (P_SOURCE_B, sources[1]), (P_SOURCE_C, sources[2]),
                              (P_DIVIDER, divider), (P_PRETRIGGER, pretrigger), (P_LEVEL, level), (P_TRIGGER, trigger)):
            self.queue.append(("set", node, int(number), int(value)))
        # the deadline counts from the moment the drive is ARMED (the arm -> wait step below), not from now: the
        # settings wait their turn behind a parameter read (every drive: ~5 s) or a sound
        self.od = {"node": node, "phase": "arm", "timeout_ticks": int(timeout_ticks), "deadline": 0, "asked": False,
                   "next_poll": 0, "tries": 0, "count": 0}
        m = self.scope_meta
        m[1], m[2], m[3], m[4], m[5] = float(SCOPE_ARMING), float(req), float(node), 0.0, -1.0
        m[6], m[7] = float(divider), 0.0
        m[8], m[9], m[10] = (float(x) for x in sources)
        m[11], m[12], m[13], m[14], m[15] = float(trigger), float(level), float(pretrigger), 0.0, 0.0
        return None

    def _scope_end(self, state) -> None:
        """The on-demand capture is over (done / timeout / failed): publish that, arm the drive's fault capture again."""
        node = self.od["node"] if self.od is not None else -1
        meta = self.scope_meta
        meta[1], meta[15] = float(state), float(self.clock())
        meta[0] += 1.0                        # last: a reader waits for a new seq
        self.od = None
        if node >= 0:
            self.arm([node])

    def _scope_step(self, motors) -> None:
        """The on-demand capture's next step; called when the queue is empty and the last frame went WAIT_TICKS ago."""
        od = self.od
        if od is None:
            return
        n = od["node"]
        m = motors[n]
        params = getattr(m, "parameters", None) or {}
        phase = od["phase"]
        if phase == "arm":                    # the settings and the trigger have gone out
            od["phase"] = "wait"
            od["deadline"] = self.tick + od["timeout_ticks"]
            self.scope_meta[1] = float(SCOPE_WAITING)
            return
        if phase == "wait":                   # ask the capture's state until the drive says done
            if od["asked"]:
                od["asked"] = False
                state = params.get(P_STATE)
                if state is not None and int(state) == CAPTURE_DONE:
                    od["phase"], od["tries"] = "meta", 0
                    self.scope_meta[1] = float(SCOPE_READING)
                    for number in (P_COUNT, P_TRIGGER_INDEX):
                        self.queue.append(("get", n, number))
                    return
            if self.tick >= od["deadline"]:   # the trigger never came, or the drive does not answer: stop it
                self.queue.append(("set", n, P_TRIGGER, TRIGGER_STOP))
                self._scope_end(SCOPE_TIMEOUT)
                return
            if self.tick >= od["next_poll"]:
                self.queue.append(("get", n, P_STATE))
                od["asked"], od["next_poll"] = True, self.tick + SCOPE_POLL_TICKS
            return
        if phase == "meta":
            count = params.get(P_COUNT)
            if count is None:                 # no answer: once more, then give up
                od["tries"] += 1
                if od["tries"] <= 1:
                    for number in (P_COUNT, P_TRIGGER_INDEX):
                        self.queue.append(("get", n, number))
                else:
                    self._scope_end(SCOPE_FAILED)
                return
            od["count"] = max(0, min(int(count), LENGTH))
            if od["count"] == 0:
                self._scope_end(SCOPE_FAILED)
                return
            cap = getattr(m, "capture", None)
            if cap is not None:
                cap.clear()
            for first in range(0, od["count"], CHUNK):
                self.queue.append(("buf", n, first, min(CHUNK, od["count"] - first)))
            od["phase"] = "data"
            return
        # "data": every sample has been asked for; copy what arrived (as _after_data does) and publish
        cap = getattr(m, "capture", None) or {}
        count = od["count"]
        lost, last, rows = 0, (0, 0, 0), []
        get = cap.get
        for i in range(count):
            row = get(i)
            if row is None:
                lost += 1
                row = last
            last = row
            rows.append(row)
        if rows:
            arr = np.asarray(rows, dtype=np.float64)
            for k in range(3):
                self.scope_samples[k * LENGTH:k * LENGTH + count] = arr[:, k]
        meta = self.scope_meta
        trig = params.get(P_TRIGGER_INDEX)
        meta[4], meta[5] = float(count), (float(trig) if trig is not None else -1.0)
        meta[7] = LOOP_RATES.get(getattr(m, "product_id", None) or 1, 6250.0)
        meta[14] = float(lost)
        self._scope_end(SCOPE_DONE)


# ---- the on-demand capture's readers (the executor) -------------------------------------------------------------------
def channel_values(raw, signal_id: int) -> list:
    """One channel in its unit: scaled (SIGNAL_TABLE), and "position" (the low 16 bits) unwrapped."""
    name, _unit, scale = SIGNAL_BY_ID.get(int(signal_id), ("none", "", 1.0))
    vals = [float(v) for v in raw]
    if name == "position" and vals:
        out, offset, prev = [vals[0]], 0.0, vals[0]
        for v in vals[1:]:
            d = v - prev
            if d > 32768.0:
                offset -= 65536.0
            elif d < -32768.0:
                offset += 65536.0
            prev = v
            out.append(v + offset)
        return out
    return [v * scale for v in vals]


def scope_report(samples, meta) -> dict:
    """The on-demand capture as published (rti['drive_scope'], rti['drive_scope_meta']) for a client: its state and
    facts, and — when it is done — the three channels in their units with the time of each sample (s, 0 at the trigger,
    or at the first sample when there was none)."""
    state = int(meta[1])
    ids = [int(meta[8]), int(meta[9]), int(meta[10])]
    names = [SIGNAL_BY_ID.get(i, ("none", "", 1.0))[0] for i in ids]
    units = [SIGNAL_BY_ID.get(i, ("none", "", 1.0))[1] for i in ids]
    rate = float(meta[7])
    divider = int(meta[6])
    count, trigger_index = int(meta[4]), int(meta[5])
    sample_s = divider / rate if rate else None
    out: dict[str, Any] = {
           "seq": int(meta[0]), "state": SCOPE_STATES.get(state, "idle"), "request": int(meta[2]), "node": int(meta[3]),
           "count": count, "trigger_index": trigger_index, "divider": divider, "loop_rate_hz": rate,
           "sample_s": sample_s, "signals": names, "units": units,
           "trigger": {v: k for k, v in TRIGGER_NAMES.items()}.get(int(meta[11]), "now"), "level": int(meta[12]),
           "pretrigger": int(meta[13]), "lost": int(meta[14]), "ended": float(meta[15])}
    if state == SCOPE_DONE and count > 0 and sample_s is not None:
        out["channels"] = [channel_values(samples[k * LENGTH:k * LENGTH + count], ids[k]) for k in range(3)]
        t0 = max(trigger_index, 0)
        out["time_s"] = [(i - t0) * sample_s for i in range(count)]
    return out


# ---- the recorder's side ----------------------------------------------------------------------------------------------
def capture_arrays(samples, meta):
    """(meta dict, three channels in their units) of a published capture."""
    count = int(meta[2])
    channels = [[float(samples[k * LENGTH + i]) * SCALE[k] for i in range(count)] for k in range(3)]
    info = {"seq": int(meta[0]), "node": int(meta[1]), "count": count, "trigger_index": int(meta[3]),
            "divider": int(meta[4]), "loop_rate_hz": float(meta[5]), "signals": list(SIGNALS), "units": list(UNITS),
            "fault_time": float(meta[9]), "fault_tick": int(meta[10]), "lost": int(meta[11])}
    info["sample_s"] = info["divider"] / info["loop_rate_hz"] if info["loop_rate_hz"] else None
    return info, channels


def node_label(node: int, joint_num: int) -> str:
    return f"J{node + 1}" if node < joint_num else "gripper"


class CaptureSaver:
    """recorder.py's side: a new seq in rti['drive_capture_meta'] -> temp_data/drive_captures/<UTC>_<J3>.npz."""

    KEEP = 30

    def __init__(self, samples, meta, folder, joint_num, activity=None):
        self.samples, self.meta, self.folder = samples, meta, folder
        self.joint_num = joint_num
        self.activity = activity
        self.seen = int(meta[0])              # what was there before the recorder started is not saved again

    RETRY_S = 30.0                        # a failed save (a full card) is tried again this long after

    def poll(self, now=None):
        """Save a new capture; returns its path or None. A save that fails is tried again RETRY_S later, until it
        succeeds or a newer capture replaces it (review C10, 2026-11-21: it was marked saved first, so a failure lost it
        for good); one warning per capture."""
        import json
        import numpy as np
        seq = int(self.meta[0])
        if seq == self.seen:
            return None
        now = time.monotonic() if now is None else now
        if getattr(self, "_failed", None) == seq and now < self._retry_at:
            return None
        info, channels = capture_arrays(self.samples, self.meta)
        label = node_label(info["node"], self.joint_num)
        stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime(info["fault_time"] or time.time()))
        path = self.folder / f"{stamp}_{label}_drive_capture.npz"
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, meta=json.dumps(info), **{s: np.asarray(c) for s, c in zip(SIGNALS, channels)})
        except OSError as e:
            if getattr(self, "_failed", None) != seq:
                logging.getLogger("rec").warning("drive capture %s could not be saved (%s) — tried again every %g s",
                                                 path.name, e, self.RETRY_S)
            self._failed, self._retry_at = seq, now + self.RETRY_S
            with contextlib.suppress(OSError):
                path.unlink()                 # a half-written file is not a capture
            return None
        self.seen = seq
        for old in sorted(self.folder.glob("*_drive_capture.npz"))[:-self.KEEP]:
            old.unlink()
        if self.activity is not None:
            self.activity("info", "DRIVE_CAPTURE_SAVED", f"{label}: the drive's own recording of its fault, "
                          f"{info['count']} samples at {1 / info['sample_s']:.0f} Hz -> {path.name}", None, None)
        return path
