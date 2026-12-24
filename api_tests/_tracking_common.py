"""Shared by the per-tick telemetry tests (api_tests/66_tracking.py, 68_rti_feedforward.py; moved verbatim from 66 on
2026-10-11): the UDP telemetry capture, packets -> arrays, "is the arm enabled?", and the best time shift. Since
2026-12-23 also how a saved recording is read back (66, 68, 69, 73, 74): split_packets, read_packets, run_arrays;
and fill_lost_ticks (66, 68; 2026-12-20): one move's arrays on its full tick grid."""
import os
import socket
import struct
import threading

import numpy as np

from robotclient.rti_client import parse_state_packet
from robotclient.telemetry import MAGIC

TELEMETRY_PORT = 30003            # config/networking.py TELEMETRY_PORT (the import would pull in zmq setup)
ARRAYS_READER = 2                 # a run's .npz carries it as 'reader': 2 = parsed from whole packets (split_packets)
_BINARY_HEADER = struct.Struct("<4sHHII")       # robotclient/telemetry.py: magic, format, values_at, count, reserved
NEED = ("j_p", "j_pc", "j_s", "j_sc", "j_ac", "j_t", "j_tc", "tick")
OPTIONAL = ("j_t_inertia", "j_t_coriolis",      # 2026-10-10; zeros in runs recorded before them
            "j_pt")                             # the target (RTI: the PC's raw request), 2026-10-11; zeros before
DELAY_MAX_S, DELAY_STEP_S, DELAY_COARSE_S = 0.020, 0.00025, 0.001   # the time shift searched for each move


class Capture:
    """Receives the robot's per-tick UDP telemetry on this machine (the robot sends it to itself as shipped)."""
    def __init__(self, port=TELEMETRY_PORT):
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("0.0.0.0", port))
        self._sock.settimeout(0.2)
        self.packets = []
        self._run = True
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()

    def _loop(self):
        while self._run:
            try:
                data, _ = self._sock.recvfrom(65535)
            except socket.timeout:
                continue
            self.packets.append(data)

    def last_tick(self):
        """The newest tick received (scans back past packets of another recipe)."""
        for raw in reversed(self.packets[-50:]):
            try:
                r = parse_state_packet(raw)             # text or binary (2026-11-26)
            except Exception:
                continue
            if "tick" in r and "j_ac" in r:
                return int(r["tick"])
        return None

    def stop(self):
        self._run = False
        self._t.join(timeout=1.0)
        self._sock.close()


def to_arrays(packets, joint_num=6):
    """Raw packets -> arrays ordered by tick, duplicates and packets of another recipe dropped."""
    rows = {}
    for raw in packets:
        try:
            r = parse_state_packet(raw)                 # text or binary (2026-11-26)
        except Exception:
            continue
        if all(k in r for k in NEED):
            rows[int(r["tick"])] = r
    ticks = sorted(rows)
    out = {"tick": np.array(ticks, dtype=np.int64),
           "mode": np.array([str(rows[t].get("mode", "")) for t in ticks])}
    for k in NEED[:-1] + OPTIONAL:
        out[k] = np.array([np.resize(np.asarray(rows[t].get(k, 0.0), float), joint_num) for t in ticks]) if ticks \
            else np.zeros((0, joint_num))
    return out


def split_packets(data):
    """A saved recording's bytes -> its packets, as they were received.

    These tests save a recording as its packets joined with one newline byte. A text packet holds no newline. A binary
    packet (2026-11-26) can hold that byte anywhere in its header or its values, so it is cut by the length its own
    header gives (values_at + 8 x count) and never searched for a newline. Until 2026-12-23 the readers split the whole
    file on newlines: every binary packet holding the byte came back in pieces and was dropped (44 % of the ticks of
    the recording it was found on). Bytes that are not a whole binary packet (a file cut short) are read up to the
    next newline, as a text packet is."""
    packets = []
    pos, size = 0, len(data)
    while pos < size:
        end = -1
        if data[pos:pos + 4] == MAGIC and pos + _BINARY_HEADER.size <= size:
            _, _, values_at, count, _ = _BINARY_HEADER.unpack_from(data, pos)
            end = pos + values_at + 8 * count
            if end > size or data[end:end + 1] not in (b"", b"\n"):
                end = -1
        if end < 0:
            end = data.find(b"\n", pos)
            if end < 0:
                end = size
        packets.append(data[pos:end])
        pos = end + 1
    return packets


def read_packets(path):
    """The packets of a recording file one of these tests saved (split_packets)."""
    with open(path, "rb") as fh:
        return split_packets(fh.read())


def run_arrays(stem):
    """A saved run's arrays (to_arrays): from <stem>.npz when this reader wrote it, else parsed from <stem>.raw, once
    (the .npz is written). An .npz from before 2026-12-23 has no 'reader' entry and may lack up to half of the ticks
    (split_packets): it is parsed again from the .raw. Only when the .raw is not there is it used as it is, and the
    ticks missing between its first and last are counted and printed."""
    npz, raw = stem + ".npz", stem + ".raw"
    if os.path.exists(npz):
        saved = np.load(npz)
        whole = "reader" in saved.files
        if whole or not os.path.exists(raw):
            d = {k: saved[k] for k in saved.files if k != "reader"}
            tick = d["tick"]
            gaps = 0 if whole or not tick.size else int(tick[-1] - tick[0]) + 1 - tick.size
            if gaps:
                print(f"NOTE: {os.path.basename(npz)} was written before 2026-12-23, by a reader that could lose "
                      f"packets: {gaps} of the {gaps + tick.size} ticks between its first and last are not in it, "
                      f"and its .raw is not here to read again.")
            return d
    d = to_arrays(read_packets(raw))
    np.savez_compressed(npz, reader=ARRAYS_READER, **d)
    return d


def fill_lost_ticks(s):
    """(segment, ticks filled in): a stretch of arrays on its FULL tick grid, the ticks that were lost on straight lines
    (mode and target j_pt: the last before them) — the measures count samples as time, so a lost packet would shorten
    every duration."""
    tick = s["tick"]
    if tick.size < 2 or tick[-1] - tick[0] + 1 == tick.size:
        return s, 0
    grid = np.arange(tick[0], tick[-1] + 1)
    last = np.searchsorted(tick, grid, side="right") - 1
    out = {}
    for k, x in s.items():
        if k == "tick":
            out[k] = grid
        elif x.dtype.kind == "f" and k != "j_pt":
            out[k] = np.column_stack([np.interp(grid, tick, col) for col in x.T]) if x.ndim == 2 else np.interp(grid, tick, x)
        else:
            out[k] = x[last]
    return out, int(grid.size - tick.size)


def best_delay(t, cmd, meas, mask):
    """The shift D (0..DELAY_MAX_S) minimising the RMS of cmd(t - D) - meas(t) over `mask`, and that residual (deg).
    Coarse 1 ms grid, then the 0.25 ms grid within +/-0.75 ms of the coarse best: 28 evaluations instead of 81 (the
    full grid made the analysis heavy enough to slow RTI's loop, 2026-10-10)."""
    tm, mm = t[mask], meas[mask]
    best = [np.inf, 0.0, None]

    def try_at(D):
        r = np.degrees(np.interp(tm - D, t, cmd) - mm)
        e = float(np.mean(r ** 2))
        if e < best[0]:
            best[:] = [e, float(D), r]
    for D in np.arange(0.0, DELAY_MAX_S + 1e-12, DELAY_COARSE_S):
        try_at(D)
    c = best[1]
    for D in np.arange(max(0.0, c - 0.00075), min(DELAY_MAX_S, c + 0.00075) + 1e-12, DELAY_STEP_S):
        try_at(D)
    return best[1], best[2]


def robot_enabled(host, port):
    """True / False from the executor's status(); None when it cannot be reached (an analysis on another machine)."""
    try:
        from robotclient import RobotClient
        r = RobotClient(sync=False)
        r.connect(host, port)
        try:
            return r.status().get("state") == "ENABLED"
        finally:
            r.disconnect()
    except Exception:
        return None
