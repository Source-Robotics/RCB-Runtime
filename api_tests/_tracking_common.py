"""Shared by the per-tick telemetry tests (api_tests/66_tracking.py, 68_rti_feedforward.py; moved verbatim from 66 on
2026-10-11): the UDP telemetry capture, the recording file, packets -> arrays, "is the arm enabled?", and the best time
shift.

THE RECORDING FILE (.raw; 66, 68, 69, 73, 74 — 2026-12-20). write_packets() stores each packet with its length in front.
Until then the packets were joined with newlines and split on them again, which a TEXT packet survives and a BINARY one
does not: its float64 values contain the newline byte, and about 40 % of the packets of a run were lost on reading,
without a word. read_packets() reads both: in an old file a binary packet's own header says how long it is."""
import os
import socket
import struct
import threading

import numpy as np

from robotclient import telemetry
from robotclient.rti_client import parse_state_packet

TELEMETRY_PORT = 30003            # config/networking.py TELEMETRY_PORT (the import would pull in zmq setup)
NEED = ("j_p", "j_pc", "j_s", "j_sc", "j_ac", "j_t", "j_tc", "tick")
OPTIONAL = ("j_t_inertia", "j_t_coriolis",      # 2026-10-10; zeros in runs recorded before them
            "j_pt")                             # the target (RTI: the PC's raw request), 2026-10-11; zeros before
DELAY_MAX_S, DELAY_STEP_S, DELAY_COARSE_S = 0.020, 0.00025, 0.001   # the time shift searched for each move
RAW_MAGIC = b"RCBRAW2\n"          # a .raw file of length + packet; without it: packets joined with newlines (before 2026-12-20)
READER = 2                        # stored in the .npz made from a .raw; an .npz without it was read by splitting on newlines
_LENGTH = struct.Struct("<I")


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


def write_packets(path, packets):
    """Save a run's raw packets, exactly as they arrived (the module docstring)."""
    with open(path, "wb") as fh:
        fh.write(RAW_MAGIC)
        for packet in packets:
            fh.write(_LENGTH.pack(len(packet)))
            fh.write(packet)


def read_packets(path):
    """(packets, problems) of a .raw file, new or old; problems: what could not be read, in words ([] = all of it)."""
    with open(path, "rb") as fh:
        data = fh.read()
    if not data.startswith(RAW_MAGIC):
        return split_joined(data)
    packets, at = [], len(RAW_MAGIC)
    while at < len(data):
        end = at + _LENGTH.size
        size = _LENGTH.unpack_from(data, at)[0] if end <= len(data) else 0
        if end > len(data) or end + size > len(data):
            return packets, [f"the file ends inside its last packet ({len(data) - at} bytes left over)"]
        packets.append(data[end:end + size])
        at = end + size
    return packets, []


def binary_length(head):
    """The length in bytes of the binary packet that starts with these 16 bytes (robotclient/telemetry.py's header), or
    None when they are no such header."""
    if len(head) < telemetry._HEADER.size:
        return None
    magic, fmt, values_at, count, _ = telemetry._HEADER.unpack(head)
    if magic != telemetry.MAGIC or fmt != telemetry.FORMAT_BINARY or values_at < telemetry._HEADER.size:
        return None
    return values_at + 8 * count


def split_joined(data):
    """(packets, problems) of packets joined with newlines, text and binary mixed. A binary packet is taken by the length
    its header gives; text ends at the newline."""
    packets, at, cut, lost = [], 0, 0, 0
    joint = b"\n" + telemetry.MAGIC
    while at < len(data):
        end = -1
        if telemetry.is_binary(data[at:at + 4]):
            size = binary_length(data[at:at + telemetry._HEADER.size])
            if size is None or at + size > len(data) or data[at + size:at + size + 1] not in (b"", b"\n"):
                nxt = data.find(joint, at + 1)
                if nxt < 0 and (size is None or at + size > len(data)):
                    cut = len(data) - at                       # the last one: the recording was cut while it was written
                    break
                lost += 1                                      # no packet after all: go on at the next one
                at = len(data) if nxt < 0 else nxt + 1
                continue
            end = at + size
        else:
            end = data.find(b"\n", at)
            end = len(data) if end < 0 else end
        if end > at:
            packets.append(data[at:end])
        at = end + 1
    return packets, ([f"the file ends inside its last packet ({cut} bytes left over)"] if cut else []) \
        + ([f"{lost} damaged binary packet(s) left out"] if lost else [])


def rows_by_tick(packets, need):
    """({tick: packet as a dict}, problems) — the packets that carry every tag of `need`, each tick once; problems say how
    many were unreadable, came twice or are missing between the first and the last tick ([] = complete)."""
    rows, unreadable, twice = {}, 0, 0
    for raw in packets:
        try:
            r = parse_state_packet(raw)                 # text or binary (2026-11-26)
        except Exception:
            unreadable += 1
            continue
        if all(k in r for k in need):
            twice += int(r["tick"]) in rows
            rows[int(r["tick"])] = r
    missing = (max(rows) - min(rows) + 1 - len(rows)) if rows else 0
    return rows, [f"{n} {what}" for n, what in ((unreadable, "packet(s) could not be read"), (twice, "tick(s) came twice"),
                                                (missing, "tick(s) are missing")) if n]


def to_arrays(packets, joint_num=6, problems=None):
    """Raw packets -> arrays ordered by tick, duplicates and packets of another recipe dropped. `problems`: a list that
    gets rows_by_tick's."""
    rows, found = rows_by_tick(packets, NEED)
    if problems is not None:
        problems.extend(found)
    ticks = sorted(rows)
    out = {"tick": np.array(ticks, dtype=np.int64),
           "mode": np.array([str(rows[t].get("mode", "")) for t in ticks])}
    for k in NEED[:-1] + OPTIONAL:
        out[k] = np.array([np.resize(np.asarray(rows[t].get(k, 0.0), float), joint_num) for t in ticks]) if ticks \
            else np.zeros((0, joint_num))
    return out


def load_arrays(stem):
    """A saved run's arrays: <stem>.npz when it was made by this reader, else <stem>.raw read again (and the .npz written).
    An .npz without its .raw is used as it is, and one that holds MORE ticks than its .raw gives is kept: both are a
    recovered recording. Prints what the recording lacks."""
    npz, raw = stem + ".npz", stem + ".raw"
    saved = None
    if os.path.exists(npz):
        with np.load(npz, allow_pickle=False) as z:
            saved = {k: z[k] for k in z.files}
        if int(saved.pop("reader", 0)) == READER or not os.path.exists(raw):
            return saved
    packets, problems = read_packets(raw)
    d = to_arrays(packets, problems=problems)
    for what in problems:
        print(f"  {os.path.basename(raw)}: {what}")
    if saved is not None and saved["tick"].size > d["tick"].size:
        print(f"  {os.path.basename(npz)} holds {saved['tick'].size} ticks, the .raw {d['tick'].size}: the .npz is used")
        return saved
    np.savez_compressed(npz, reader=READER, **d)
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
