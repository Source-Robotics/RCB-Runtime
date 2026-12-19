"""How the joints swing when a move ends or a pushed joint is let go (2026-12-15, TODO/pd_mode_plan.md section 6).

A joint held by a spring (PD control) that is damped too little passes its rest position and comes back, once or many
times. This measures it from a recording (a telemetry capture or an incident, one row per control tick), for EVERY
joint at each event: one joint's stop can set the whole arm swinging. tools/swing_report.py prints it.

An event is
  a stop      the commanded speed of all joints reaches zero after a move;
  a let-go    with the command at rest, a joint pushed at least PUSH_DEG away starts back fast (halfway within
              HALF_FALL_S: a hand that leads the joint back slowly is not one).
Only ticks with a position command on the wire count (freedrive and homing have none).

For each joint, on measured - commanded position from the event until it settles (SETTLE_S inside a band of 2 x the
floor below) or the next move begins, at most WINDOW_S; after a let-go also no longer than the pushed joint takes to
settle (the next push is not its swing). The floor is FLOOR_DEG, for a pushed joint at least FLOOR_SHARE of the push:
  rest_deg    where it came to rest, against the command (friction holds a spring off its target)
  past_deg    how far it went past that rest, at most
  turns       how many times it turned around by at least the floor: 0 = no swing, 1 = it passed by once
  freq_hz     from the time between the turns
  damping     from how fast the swings shrink, friction included (friction makes small swings look better damped than
              large ones): 1 = none, under ~0.5 = it visibly swings, 0 = it never ends
  keeps       it did not shrink: the gains have to go back at once
"""
from __future__ import annotations

import math

import numpy as np

FLOOR_DEG = 0.03         # smaller wiggles are not a turn
FLOOR_SHARE = 0.01       # ... nor, after a push, less than this share of it
WINDOW_S = 4.0           # J1 at 12 Nm/rad swings at ~0.9 Hz: three periods
MIN_WINDOW_S = 0.6       # a shorter pause between two moves says nothing
SETTLE_S = 0.6           # longer than a slow swing dwells at its turn
MOVING_DPS = 0.05        # commanded: above this a joint is being moved
PUSH_DEG = 1.0
HALF_FALL_S = 0.5
MERGE_S = 0.15           # let-gos of two joints this close are one
KEEPS_SHARE = 0.9        # the last of at least KEEPS_TURNS swings this share of the first: not shrinking
KEEPS_TURNS = 4


def turning_points(y, floor=FLOOR_DEG):
    """(indexes, tail): where y turns around by at least `floor`, its first sample first; tail = the extreme reached
    after the last turn (where it was still going, or came to rest)."""
    idx, way, ext = [0], 0, 0
    for i in range(1, len(y)):
        if way == 0:
            if abs(y[i] - y[0]) >= floor:
                way, ext = (1 if y[i] > y[0] else -1), i
        elif (y[i] - y[ext]) * way > 0:
            ext = i
        elif (y[ext] - y[i]) * way >= floor:
            idx.append(ext)
            way, ext = -way, i
    return idx, ext


def push_floor(start_deg) -> float:
    """The floor for a joint let go this far from its target."""
    return max(FLOOR_DEG, FLOOR_SHARE * abs(float(start_deg)))


def settled(y, dt, floor=FLOOR_DEG, hold_s=SETTLE_S):
    """The first index from which y stays within 2 x `floor` (peak to peak) for hold_s; None when it never does."""
    n = max(2, int(round(hold_s / dt)))
    if len(y) < n:
        return None
    w = np.lib.stride_tricks.sliding_window_view(np.asarray(y, dtype=np.float64), n)
    calm = np.nonzero(w.max(axis=1) - w.min(axis=1) <= 2.0 * floor)[0]
    return int(calm[0]) if calm.size else None


def measure(y, dt, released=False) -> dict:
    """One joint after one event: y = measured - commanded position (deg) from the event on. `released`: it starts at
    rest away from its target (a let-go), so the way from there to the first turn is half a swing too."""
    y = np.asarray(y, dtype=np.float64)
    floor = push_floor(y[0]) if released else FLOOR_DEG
    s = settled(y, dt, floor)
    n_hold = int(round(SETTLE_S / dt))
    rest = float(np.median(y[s:s + n_hold] if s is not None else y[-max(1, len(y) // 5):]))
    part = y if s is None else y[:s + n_hold]
    idx, _tail = turning_points(part, floor)
    turns = idx[1:]
    out = {"rest_deg": rest, "past_deg": 0.0, "turns": len(turns), "freq_hz": math.nan, "damping": math.nan,
           "keeps": False, "settle_s": math.nan if s is None else s * dt}
    if not turns:
        return out
    start_side = np.sign(part[0] - rest) if released else 0.0
    out["past_deg"] = float(max(0.0 if np.sign(part[k] - rest) == start_side else abs(part[k] - rest) for k in turns))
    half = idx if released else turns                # the points half a period apart
    if len(half) >= 2:
        out["freq_hz"] = (len(half) - 1) / (2.0 * (half[-1] - half[0]) * dt)
    sizes = np.abs(np.diff(part[half]))
    if len(sizes) >= 2:
        shrink = math.log(sizes[0] / sizes[-1]) / (len(sizes) - 1)
    elif released and abs(part[0] - rest) > 0.0 and abs(part[turns[0]] - rest) > 0.0:
        shrink = math.log(abs(part[0] - rest) / abs(part[turns[0]] - rest))      # it passed by once
    else:
        return out
    out["damping"] = shrink / math.hypot(math.pi, shrink)
    out["keeps"] = bool(len(sizes) >= KEEPS_TURNS and sizes[-1] >= KEEPS_SHARE * sizes[0])
    return out


def _spans(flag):
    """[(first, end)] of the runs of True."""
    edges = np.flatnonzero(np.diff(np.concatenate(([0], np.asarray(flag, dtype=np.int8), [0]))))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def let_go(y, dt, push=PUSH_DEG):
    """[(index where the joint was let go, index where it had settled or y's end)] in y (deg, the command at rest)."""
    y = np.asarray(y, dtype=np.float64)
    out: list[tuple[int, int]] = []
    idx, tail = turning_points(y, 0.5 * push)
    points = idx + [tail]
    free_from = 0
    for p, q in zip(points, points[1:]):
        drop = abs(y[p] - y[q])
        if q <= p or drop < push or abs(y[p]) < push or (y[p] - y[q]) * y[p] <= 0.0 or p < free_from:
            continue                                 # small, or away from the target, or the swing of the last one
        way = np.sign(y[q] - y[p])
        h = p + int(np.argmax(np.abs(y[p:q + 1] - y[q]) <= 0.5 * drop))
        i = h
        while i > p and (y[i] - y[i - 1]) * way > 0.0:      # back to where this fall began
            i -= 1
        if (h - i) * dt > HALF_FALL_S:
            continue
        s = settled(y[i:], dt, push_floor(y[i]))
        free_from = len(y) if s is None else i + s
        out.append((i, free_from))
    return out


def find_events(pos_deg, cmd_deg, cmd_dps, held, dt) -> list[dict]:
    """[{"kind": "stop" | "let go", "at", "end", "joints", "speed_dps"}] in order; at / end are row indexes."""
    err = np.asarray(pos_deg) - np.asarray(cmd_deg)
    speed = np.abs(np.asarray(cmd_dps))
    held = np.asarray(held, dtype=bool)
    still = held & ~(speed > MOVING_DPS).any(axis=1)
    moves = _spans(held & ~still)
    n_min, n_win, n_hold = int(MIN_WINDOW_S / dt), int(WINDOW_S / dt), int(round(SETTLE_S / dt))
    events = []
    for a, b in _spans(still):
        before = next(((m0, m1) for m0, m1 in moves if m1 == a), None)
        if before is not None and b - a >= n_min:
            peak = speed[before[0]:before[1]].max(axis=0)
            events.append({"kind": "stop", "at": a, "end": min(b, a + n_win), "joints": np.flatnonzero(peak > MOVING_DPS).tolist(),
                           "speed_dps": float(peak.max())})
        gone: list[dict] = []
        for j in range(err.shape[1]):
            for i, calm in let_go(err[a:b, j], dt):
                end = min(b, a + i + n_win, a + calm + n_hold)
                near = next((e for e in gone if abs(e["at"] - (a + i)) * dt <= MERGE_S), None)
                if near is not None:
                    near["joints"].append(j)
                    near["end"] = max(near["end"], end)
                elif b - (a + i) >= n_min:
                    gone.append({"kind": "let go", "at": a + i, "end": end, "joints": [j], "speed_dps": 0.0})
        events += gone
    return sorted(events, key=lambda e: e["at"])


def analyse(rec, dt) -> list[dict]:
    """The events of a recording with, per joint, what `measure` says ("per_joint"); "pd": True / False / None = the
    recording does not tell. `rec`: {"j_p", "j_pc" [rad], "j_sc" [rad/s], "m_pc", optionally "m_pd"}."""
    pos, cmd, dps = (np.degrees(np.asarray(rec[k], dtype=np.float64)) for k in ("j_p", "j_pc", "j_sc"))
    held = np.isfinite(np.asarray(rec["m_pc"], dtype=np.float64)).all(axis=1)
    law = np.asarray(rec["m_pd"], dtype=np.float64).reshape(len(pos), -1)[:, 0] if "m_pd" in rec else None
    err = smooth(pos - cmd)
    events = find_events(pos, cmd, dps, held, dt)
    for e in events:
        e["pd"] = None if law is None or not np.isfinite(law[e["at"]]) else bool(law[e["at"]] >= 0.5)
        e["per_joint"] = [measure(err[e["at"]:e["end"], j], dt, released=e["kind"] == "let go" and j in e["joints"])
                          for j in range(pos.shape[1])]
    return events


def smooth(y, n=3):
    """A centred mean over n ticks (12 ms): the encoder's steps, not the swing."""
    y = np.asarray(y, dtype=np.float64)
    if len(y) < n:
        return y
    pad = np.pad(y, ((n // 2, n // 2), (0, 0)), mode="edge")
    c = np.cumsum(np.vstack([np.zeros((1, y.shape[1])), pad]), axis=0)
    return (c[n:] - c[:-n]) / n


def shared_swing(event, within=0.15) -> list[int]:
    """The joints (0-based) that swing together: at least two, with two turns or more, at frequencies within `within`
    of their median — the whole arm swings as one, not each joint for itself."""
    f = [(j, m["freq_hz"]) for j, m in enumerate(event["per_joint"]) if m["turns"] >= 2 and math.isfinite(m["freq_hz"])]
    if len(f) < 2:
        return []
    mid = float(np.median([v for _j, v in f]))
    same = [j for j, v in f if abs(v - mid) <= within * mid]
    return same if len(same) >= 2 else []


def inertia_from_swing(stiffness_nm_rad, freq_hz, damping) -> float:
    """kg m^2: what must hang on a spring of this stiffness to swing like that. nan without a swing."""
    if not (math.isfinite(freq_hz) and freq_hz > 0.0 and stiffness_nm_rad > 0.0):
        return math.nan
    z = damping if math.isfinite(damping) else 0.0
    wn = 2.0 * math.pi * freq_hz / math.sqrt(max(1e-6, 1.0 - z * z))
    return stiffness_nm_rad / (wn * wn)
