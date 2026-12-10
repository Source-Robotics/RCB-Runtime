"""A joint drive's encoder table, written by the runtime (drive firmware 112; 2026-12-10, TODO/top_speed_accel_plan.md).

A drive reads its motor's angle from a magnet encoder that is a little wrong within each turn of the motor (PAR6: 10-29
deg electrical peak to peak, 0.2-0.6 deg of the motor shaft). The drive commutates with that angle, so at full current
part of the current pushes the wrong way: on J5 that let the joint break loose. The drive corrects the angle with a table
of 128 entries per motor turn. It can measure that table itself only on a motor that turns freely; from firmware 112 a
host can write one that was measured on the assembled arm (the back-EMF reading of utility/motor_angle.py, per angle).

The table: 128 whole numbers. Entry i is how far the encoder reads AHEAD of the true angle at raw count 128 * i, in 1/16
count of the motor shaft (16384 counts a turn); between entries the drive interpolates. From an error e in electrical
degrees: entry = e / pole pairs / 360 * 16384 * 16 (14.56 per degree at 50 pole pairs). A mean is not the table's: it is
the electrical offset's (parameter 61).

Writing one (the firmware's protocol, and what TableJob does):
  1. parameter 102 = 0: the drive forgets what a host wrote before. It counts the entries written since its last take or
     forget, so a frame lost on the way makes the take fail and never mixes with an older write;
  2. the entries go to the drive's buffer 5, three a frame (CAN command 43);
  3. buffer 5 is read back (command 41) and compared: a difference ends the job ("mismatch"), nothing is taken;
  4. parameter 102 = 1: the drive checks the table and uses it from its next control loop on;
  5. parameter 102 is read: 10-13 say why the drive refused (TAKE_REFUSALS), which is silent otherwise ("refused");
  6. the table in force (buffer 4) is read and compared with what was sent: only then "done". (102 reads 1 also when an
     OLDER host table is still in force and the take never arrived; then the take is sent once more.)
The table is in the drive's RAM until the drive saves its config; parameter 53 switches it off and on.

TableJob is RTI's side: one write or one read at a time, paced like the parameter read (one frame every other free poll
slot, so the frames per tick stay what they are). A read asks for CHUNK entries a request, two answer frames: never the
whole buffer, which the drive would send back to back. A write takes about 1 s. Published in shared memory:
  rti['encoder_table']       float64 [128]  the entries last read from the drive: the table in force (a read, and a
                                            write that ended "done"), or buffer 5 as it read back ("refused", "mismatch")
  rti['encoder_table_meta']  float64 [8]    seq (raised last, when a job ends), state (STATES), the request's number,
                                            node, 1 a write / 0 a read, parameter 102 as read at the end (-1 not read),
                                            parameter 53 (-1 not read), the Unix time it ended
"""
from __future__ import annotations

import math
import time
from collections import deque

import numpy as np

ENTRIES = 128
COUNTS = 16384                          # encoder counts per motor turn
POLE_PAIRS = 50                         # every PAR6 joint motor (the drive checks with its own number)
MIN_FIRMWARE = 112
KIND_TABLE, KIND_STAGED = 4, 5          # buffer kinds: the table in force (read only), the one a host is writing
P_USE, P_TAKE = 53, 102
TAKE_NONE, TAKE_HOST = 0, 1             # parameter 102: the table in RAM is the drive's own (or none), a host's
TAKE_REFUSALS = {10: "not all 128 entries arrived",
                 11: "an entry is over 30 deg electrical, or the table is over 4 deg of the shaft peak to peak",
                 12: "the table's mean is over 2 deg electrical",
                 13: "a calibration is running in the drive"}
MAX_DEG, MAX_MEAN_DEG, MAX_SHAFT_DEG = 30, 2, 4       # the drive's checks (deg electrical, deg electrical, deg of the shaft)

CHUNK = 6                               # entries per read request: two answer frames
WAIT_TICKS = 6                          # an answer is in a few ticks after asking
TRIES = 3

IDLE, RUNNING, DONE, REFUSED, MISMATCH, FAILED = 0, 1, 2, 3, 4, 5
STATES = {IDLE: "idle", RUNNING: "running", DONE: "done", REFUSED: "refused", MISMATCH: "mismatch", FAILED: "failed"}
META = 8


def units_per_deg(pole_pairs: int = POLE_PAIRS) -> float:
    """Table units (1/16 count of the motor shaft) per degree electrical."""
    return 16.0 * COUNTS / 360.0 / pole_pairs


def problem(entries, pole_pairs: int = POLE_PAIRS) -> str | None:
    """Why the drive would not take `entries`, or None: its own checks (firmware 112, in its whole-number arithmetic),
    so that a table it refuses never goes on the bus."""
    try:
        n = len(entries)
    except TypeError:
        return "a table is a list of 128 whole numbers"
    if n != ENTRIES:
        return f"a table has {ENTRIES} entries, not {n}"
    for v in entries:
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
            return f"an entry is a whole number, not {v!r}"
    deg = (16 * COUNTS // 360) // pole_pairs                    # 14 units per deg electrical at 50 pole pairs
    lo, hi = int(min(entries)), int(max(entries))
    if hi > MAX_DEG * deg or lo < -MAX_DEG * deg:
        return f"an entry is over {MAX_DEG} deg electrical ({MAX_DEG * deg} units): the table runs {lo} to {hi}"
    if hi - lo > MAX_SHAFT_DEG * 16 * COUNTS // 360:
        return f"the table is over {MAX_SHAFT_DEG} deg of the shaft peak to peak ({hi - lo} units)"
    mean = int(math.trunc(sum(int(v) for v in entries) / ENTRIES))
    if abs(mean) > MAX_MEAN_DEG * deg:
        return (f"the table's mean is {mean} units, over {MAX_MEAN_DEG} deg electrical: a mean belongs to the "
                f"electrical offset (parameter 61)")
    return None


def harmonics_of(turn, eps, count: int = 12, slice_turns: float = 0.0) -> tuple:
    """The error's harmonics from a measurement: `eps` (deg electrical) at the raw angles `turn` (motor turns; any whole
    part is dropped). A least-squares fit of the mean and harmonics 1 to `count`. `slice_turns`: each eps is a mean over
    a slice of the turn this wide (0: a sample at a point); a slice's mean reads harmonic k too small by
    sinc(k * slice_turns), which is undone here. -> (mean, [(a_k, b_k)] for k = 1..count): the error is
    mean + the sum of a_k cos(k t) + b_k sin(k t), t = 2 pi turn. ValueError with fewer than 2 * count + 1 values."""
    x = 2.0 * math.pi * (np.asarray(turn, dtype=float) % 1.0)
    e = np.asarray(eps, dtype=float)
    if x.shape != e.shape or x.ndim != 1:
        raise ValueError("the angles and the errors are two lists of the same length")
    if len(x) < 2 * count + 1:
        raise ValueError(f"{count} harmonics need at least {2 * count + 1} values, not {len(x)}")
    if not (np.isfinite(x).all() and np.isfinite(e).all()):
        raise ValueError("a value is not a number")
    cols = [np.ones_like(x)]
    for k in range(1, count + 1):
        cols += [np.cos(k * x), np.sin(k * x)]
    fit = np.linalg.lstsq(np.stack(cols, axis=1), e, rcond=None)[0]
    out = []
    for k in range(1, count + 1):
        shrink = float(np.sinc(k * slice_turns))
        if abs(shrink) < 0.2:
            raise ValueError(f"harmonic {k} does not show in slices {slice_turns:g} of a turn wide")
        out.append((float(fit[2 * k - 1]) / shrink, float(fit[2 * k]) / shrink))
    return float(fit[0]), out


def error_at(harmonics, turn):
    """The error (deg electrical) that the harmonics [(a_k, b_k)] give at the raw angle `turn` (motor turns; a number
    or an array)."""
    t = 2.0 * math.pi * np.asarray(turn, dtype=float)
    return sum(a * np.cos((k + 1) * t) + b * np.sin((k + 1) * t) for k, (a, b) in enumerate(harmonics))


def from_harmonics(harmonics, pole_pairs: int = POLE_PAIRS) -> list:
    """The 128 entries for an error given as harmonics [(a_k, b_k)] in deg electrical (harmonics_of; no mean)."""
    scale = units_per_deg(pole_pairs)
    e = np.asarray(error_at(harmonics, np.arange(ENTRIES) / ENTRIES), dtype=float) * np.ones(ENTRIES)
    return [int(v) for v in np.round(e * scale)]


def to_degrees(entries, pole_pairs: int = POLE_PAIRS) -> list:
    """The entries as deg electrical."""
    scale = units_per_deg(pole_pairs)
    return [float(v) / scale for v in entries]


def frames(entries) -> list:
    """The write's frames: [(index, (three entries))], the last one filled with zeros (the drive ignores entries past
    the end)."""
    v = [int(x) for x in entries]
    return [(i, tuple((v[i:i + 3] + [0, 0])[:3])) for i in range(0, len(v), 3)]


def take_text(code) -> str:
    """Parameter 102 in words."""
    if code is None or code < 0:
        return "not read"
    if code == TAKE_HOST:
        return "a table written by a host"
    if code == TAKE_NONE:
        return "no table written by a host"
    return "refused: " + TAKE_REFUSALS.get(int(code), f"code {int(code)}")


class TableJob:
    """RTI's side (see the module docstring): start() queues the first frames, send_next() sends one in the poll slot,
    on_frame() takes the drive's buffer answers from the receive path, step() runs every poll tick while a job runs.
    `table` / `meta`: the shared memory arrays (or stand-ins)."""

    def __init__(self, table, meta, clock=time.time):
        self.table, self.meta, self.clock = table, meta, clock
        # ("par", node, number, value) | ("get", node, number) | ("put", node, index, values) |
        # ("ask", node, kind, first, count)
        self.queue: deque = deque()
        self.active = False
        self.tick = 0
        self.last_send = 0
        self.node, self.kind, self.writing = -1, KIND_TABLE, False
        self.phase = ""                  # "written" | "staged" | "flags" | "table"
        self.tries = 0                   # answers that did not come, in this phase
        self.takes = 0                   # takes sent
        self.take: int | None = None     # parameters 102 and 53 as read
        self.use: int | None = None
        self.sent = [0] * ENTRIES
        self.got = [0] * ENTRIES
        self.seen = [False] * ENTRIES
        # Shared memory outlives RTI: a job that ran when RTI stopped is gone with it. Say so, or a client waiting for
        # it would wait until its timeout.
        if int(meta[1]) == RUNNING:
            meta[7] = float(clock())
            meta[1] = float(FAILED)
            meta[0] += 1.0

    def start(self, node, request, entries=None) -> str | None:
        """Write `entries` to drive `node` and have the drive take them, or (entries None) read its table in force.
        -> why not, or None when it has started."""
        if self.active:
            return "a table is being written or read: wait until it has ended"
        self.node, self.writing = int(node), entries is not None
        self.tries, self.takes, self.tick, self.last_send = 0, 0, 0, 0
        self.take = self.use = None
        meta = self.meta
        meta[1] = float(RUNNING)         # the state before the request's number: see report()
        meta[3], meta[4], meta[5], meta[6], meta[7] = float(self.node), float(self.writing), -1.0, -1.0, 0.0
        meta[2] = float(request)
        if self.writing:
            self.sent[:] = [int(v) for v in entries]
            self.queue.append(("par", self.node, P_TAKE, 0))
            for index, values in frames(self.sent):
                self.queue.append(("put", self.node, index, values))
            self.phase = "written"
        else:
            self._read(KIND_TABLE, "table")
        self.active = True
        return None

    def _read(self, kind, phase) -> None:
        """Ask for every entry of buffer `kind`."""
        self.kind, self.phase, self.tries = kind, phase, 0
        for i in range(ENTRIES):
            self.seen[i] = False
            self.got[i] = 0
        self._ask_missing()

    def _ask_missing(self) -> None:
        for first in range(0, ENTRIES, CHUNK):
            count = min(CHUNK, ENTRIES - first)
            if not all(self.seen[first:first + count]):
                self.queue.append(("ask", self.node, self.kind, first, count))

    def _ask_flags(self) -> None:
        self.queue.append(("get", self.node, P_TAKE))
        self.queue.append(("get", self.node, P_USE))
        self.phase = "flags"

    def _take(self) -> None:
        self.takes += 1
        self.tries = 0
        self.queue.append(("par", self.node, P_TAKE, 1))
        self._ask_flags()

    def send_next(self, motors) -> None:
        """Send the next frame."""
        if not self.queue:
            return
        item = self.queue.popleft()
        m = motors[item[1]]
        what = item[0]
        if what == "put":
            m._send_buffer_frame(KIND_STAGED, item[2], item[3])     # the library has no call of its own for buffer 5
        elif what == "ask":
            m.Send_Buffer_Read(item[2], item[3], item[4])
        elif what == "par":
            m.Send_Parameter(item[2], item[3])
        else:
            params = getattr(m, "parameters", None)
            if params is not None:
                params.pop(item[2], None)        # a missing answer is never an old one
            m.Send_Get_Parameter(item[2])
        self.last_send = self.tick

    def on_frame(self, node, data) -> None:
        """A buffer answer (CAN command 42) from the receive path: [kind << 13 | index][three int16], big-endian."""
        if not self.active or node != self.node or len(data) != 8:
            return
        header = (data[0] << 8) | data[1]
        if header >> 13 != self.kind:
            return
        index = header & 0x1FFF
        for k in range(3):
            i = index + k
            if i < ENTRIES:
                v = (data[2 + 2 * k] << 8) | data[3 + 2 * k]
                self.got[i] = v - 65536 if v >= 32768 else v
                self.seen[i] = True

    def step(self, motors) -> None:
        """Every poll tick while a job runs: when every frame is out and its answer had time, the next step."""
        self.tick += 1
        if self.queue or self.tick - self.last_send < WAIT_TICKS:
            return
        phase = self.phase
        if phase == "written":                       # step 3: buffer 5 read back before the take
            self._read(KIND_STAGED, "staged")
        elif phase == "flags":
            params = getattr(motors[self.node], "parameters", None) or {}
            take, use = params.get(P_TAKE), params.get(P_USE)
            # a drive before firmware 112 has no parameter 102: in a read, its answer to 53 says that it is there
            if use is None or (take is None and self.writing):
                self.tries += 1
                if self.tries >= TRIES:
                    self._end(FAILED)
                else:
                    self._ask_flags()
                return
            self.take, self.use = take, use
            if not self.writing:
                self._end(DONE)
            elif take in TAKE_REFUSALS:
                self._end(REFUSED)
            else:
                self._read(KIND_TABLE, "table")      # step 6
        else:                                        # "staged" | "table": every entry in?
            if not all(self.seen):
                self.tries += 1
                if self.tries >= TRIES:
                    self._end(FAILED)
                else:
                    self._ask_missing()
                return
            if phase == "staged":
                if self.got != self.sent:
                    self.queue.append(("par", self.node, P_TAKE, 0))     # forget it: nothing half-written stays
                    self._end(MISMATCH)
                else:
                    self._take()
            elif not self.writing:
                self.tries = 0
                self._ask_flags()
            elif self.got == self.sent and self.take == TAKE_HOST:
                self._end(DONE)
            elif self.takes >= TRIES:
                self._end(FAILED)
            else:
                self._take()                         # the take did not arrive (the entries are still in buffer 5)

    def _end(self, state) -> None:
        self.table[:ENTRIES] = self.got
        meta = self.meta
        meta[5] = -1.0 if self.take is None else float(self.take)
        meta[6] = -1.0 if self.use is None else float(self.use)
        meta[7] = float(self.clock())
        meta[1] = float(state)           # after the entries: a reader that sees an end state has all of them
        meta[0] += 1.0
        self.active = False
        self.phase = ""


def report(table, meta) -> dict:
    """What RTI published (rti['encoder_table'], rti['encoder_table_meta']), for a client. The request's number is read
    BEFORE the state, and start() writes them the other way round: a reader that sees a request's number never sees
    the state of the request before it. `entries`: the 128 entries when the drive sent them all, else None."""
    request = int(meta[2])
    state = int(meta[1])
    out = {"state": STATES.get(state, "idle"), "request": request, "node": int(meta[3]),
           "what": "write" if int(meta[4]) == 1 else "read", "take": None, "take_text": take_text(None),
           "from_host": None, "in_use": None, "entries": None, "ended": float(meta[7]), "seq": int(meta[0])}
    if state in (DONE, REFUSED, MISMATCH, FAILED):
        take, use = int(meta[5]), int(meta[6])
        out["take"] = take if take >= 0 else None
        out["take_text"] = take_text(take)
        # after a refused write 102 holds the reason, not whether an older host table is still in force
        out["from_host"] = {TAKE_HOST: True, TAKE_NONE: False}.get(take)
        out["in_use"] = bool(use) if use >= 0 else None
    if state in (DONE, REFUSED, MISMATCH):
        out["entries"] = [int(x) for x in table[:ENTRIES]]
    return out
