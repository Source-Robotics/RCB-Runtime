"""What a control loop's step response says (2026-11-30, TODO/gains_tuning_plan.md T0): ONE analysis for the tuning
tools — a joint on the arm (api_tests/83_current_loop.py, the drive's own capture read through RTI) and a free motor
on the bench (tools/tune_motor_loops.py). Pure functions on arrays: no robot, no file.

  current_pi_gains / current_bandwidth   the drive firmware's own current-loop gains from R, L and a bandwidth, and
                                         back (firmware 110, motor_control.cpp Current_gains_from_RL): the numbers a
                                         drive computes when its parameter 49 is written
  step_onset                             when the step really began in a record whose time 0 is a TRIGGER LEVEL (a
                                         capture triggered at half the step holds the step's start some samples
                                         before 0)
  step_metrics                           rise time, overshoot, settling, the bandwidth the rise time implies, whether
                                         it still oscillates at the end, the noise before the step
  fit_rl                                 R and L as the drive sees them, from the voltage it applied and the current
                                         it measured during a current step at standstill (u = R i + L di/dt)
"""
from __future__ import annotations

import math

import numpy as np

LOOP_S = 160e-6          # a STEPFOC drive's control loop: 6250 Hz


def current_pi_gains(r_ohm: float, l_h: float, bandwidth_hz: float, loop_s: float = LOOP_S) -> tuple[float, float]:
    """(Kp [ohm], Ki [ohm per loop]) of the current PI for a closed-loop bandwidth, as firmware 110 computes them:
    ki = 1 - exp(-R T / L) (the PI's zero on the motor's R-L pole), Kp = R (2 pi bandwidth T) / ki (about 2 pi
    bandwidth L), Ki = ki Kp. ValueError unless all three are finite and above 0."""
    if not all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0.0 for v in (r_ohm, l_h, bandwidth_hz, loop_s)):
        raise ValueError("resistance, inductance, bandwidth and the loop time must all be finite and above 0")
    ki = 1.0 - math.exp(-r_ohm * loop_s / l_h)
    kp = r_ohm * (2.0 * math.pi * bandwidth_hz * loop_s) / ki
    return kp, ki * kp


def current_bandwidth(kp: float, r_ohm: float, l_h: float, loop_s: float = LOOP_S) -> float:
    """The bandwidth [Hz] a current Kp stands for with this R and L: the inverse of current_pi_gains (what a drive
    reports as its parameter 49)."""
    ki = 1.0 - math.exp(-r_ohm * loop_s / l_h)
    return kp * ki / (r_ohm * 2.0 * math.pi * loop_s)


def step_onset(t, y, t_trigger: float = 0.0, rest_fraction: float = 0.5, k_sigma: float = 8.0):
    """The time of the LAST RESTING sample before a step, in a record triggered at a level.

    A capture triggered when a signal passes a level (half the step) has its time 0 at that crossing: the step itself
    began some samples earlier, and everything measured from 0 (the baseline, the rise time, the fit) would be wrong
    (the first measurement on the arm, 2026-11-30: a current step that began 14 samples before its trigger). The
    resting band is taken from the first `rest_fraction` of the samples before the trigger: its mean +- the larger of
    `k_sigma` x its rms and 2 % of the whole change. Going back from the trigger, the first sample inside that band is
    the last resting one. Use the sharpest signal there is (the voltage a current loop applies jumps in one sample).
    None when the record has no resting part or the signal never leaves it."""
    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    pre = np.nonzero(t < t_trigger)[0]
    if t.size != y.size or pre.size < 8:
        return None
    rest = pre[:max(4, int(pre.size * rest_fraction))]
    base = float(np.mean(y[rest]))
    rms = float(np.sqrt(np.mean((y[rest] - base) ** 2)))
    tail = y[int(t.size * 0.75):]
    change = abs(float(np.mean(tail)) - base) if tail.size else 0.0
    band = max(k_sigma * rms, 0.02 * change, 1e-9)
    k_trig = int(pre[-1]) + 1
    if k_trig >= t.size or abs(y[min(k_trig + 2, t.size - 1)] - base) <= band:
        return None                           # nothing has left the resting band by the trigger: no step here
    for k in range(k_trig, -1, -1):
        if abs(y[k] - base) <= band:
            return float(t[k])
    return None


def step_metrics(t, y, t_step: float = 0.0, tail_fraction: float = 0.25) -> dict:
    """A step response's numbers. `t` seconds, `y` the response, the step at `t_step` — the last resting sample
    (step_onset), NOT a level trigger's time.

    baseline / final: the means before the step and over the last `tail_fraction` of the time after it; delta their
    difference. rise_ms: 10 % -> 90 % of delta; dead_ms: the step to 10 %; bandwidth_hz: 0.35 / rise time (a first-
    order loop's -3 dB point; for comparing runs, not a measurement of the loop's own bandwidth); noise_rms: the rms
    about the baseline before the step. ripple: half the peak-to-peak over the tail, in y's unit (ripple_rms its rms,
    ripple_pct in % of delta) — what the response still does once it has settled; a current that carries a steady
    ripple has it at every gain (measured on the arm 2026-11-30: ~6 mA rms on J6's d current whatever the gain), so
    overshoot_pct is the transient's peak BEYOND the tail's own peak, in % of delta, and settle_ms the last time
    outside +- the larger of 5 % of delta and 1.5 x the ripple. oscillating: ripple above 10 % of delta — a sustained
    oscillation, or a small step on a rippling signal: compare `ripple` between runs to tell.
    {"error": why} when there is too little to judge."""
    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if t.size != y.size or t.size < 20:
        return {"error": "too few samples"}
    pre = t <= t_step
    post = t > t_step
    if int(pre.sum()) < 5 or int(post.sum()) < 10:
        return {"error": "the step is not inside the record (samples before and after it are needed)"}
    baseline = float(np.mean(y[pre]))
    noise = float(np.sqrt(np.mean((y[pre] - baseline) ** 2)))
    tp, yp = t[post], y[post]
    span = tp[-1] - t_step
    tail = tp >= tp[-1] - tail_fraction * span
    final = float(np.mean(yp[tail]))
    delta = final - baseline
    if abs(delta) < 1e-9 or abs(delta) < 4.0 * noise:
        return {"error": "no step in the response (the change is within the noise)", "baseline": baseline,
                "final": final, "noise_rms": noise}
    sign = 1.0 if delta > 0 else -1.0

    def cross(frac):
        """The first time the response reaches baseline + frac * delta, interpolated between samples."""
        thr = baseline + frac * delta
        hit = np.nonzero(sign * (yp - thr) >= 0.0)[0]
        if hit.size == 0:
            return float("nan")
        k = int(hit[0])
        if k == 0:
            return float(tp[0])
        y0, y1 = yp[k - 1], yp[k]
        if y1 == y0:
            return float(tp[k])
        return float(tp[k - 1] + (thr - y0) / (y1 - y0) * (tp[k] - tp[k - 1]))

    t10, t90 = cross(0.10), cross(0.90)
    rise = t90 - t10
    ripple = float((np.max(yp[tail]) - np.min(yp[tail])) / 2.0)
    ripple_rms = float(np.sqrt(np.mean((yp[tail] - final) ** 2)))
    tail_peak = float(np.max(sign * (yp[tail] - final)))          # how far the settled response itself goes beyond
    peak = float(np.max(sign * (yp - final)))                     # the furthest the whole response goes beyond
    overshoot = max(0.0, (peak - tail_peak) / abs(delta) * 100.0)
    band = max(0.05 * abs(delta), 1.5 * ripple)
    outside = np.nonzero(np.abs(yp - final) > band)[0]
    settle = float(tp[outside[-1]] - t_step) if outside.size else 0.0
    return {
        "baseline": baseline, "final": final, "delta": delta, "noise_rms": noise,
        "dead_ms": (t10 - t_step) * 1e3, "rise_ms": rise * 1e3,
        "bandwidth_hz": (0.35 / rise if rise > 0 else float("nan")),
        "overshoot_pct": overshoot, "settle_ms": settle * 1e3,
        "ripple": ripple, "ripple_rms": ripple_rms,
        "ripple_pct": ripple / abs(delta) * 100.0, "oscillating": bool(ripple / abs(delta) > 0.10),
    }


def fit_rl(t, i_ma, u_mv, t_step: float = 0.0, window_s: float = 0.02, max_shift: int = 3) -> dict:
    """R [ohm] and L [H] as the drive sees them, and the loop's delay, from a current step at standstill.

    `i_ma` the measured current (mA) and `u_mv` the voltage the drive applied (mV) on the same axis, one sample per
    control loop. At standstill there is no back-EMF and no cross-coupling, so the d axis is the plain R-L circuit
    (winding + bridge + sense resistor + dead time): i[k+1] - i[k] = T/L (u[k-d] - R i[k]). Least squares over the
    `window_s` after the step, on the changes from the values before it, for each whole delay d = 0..max_shift; the d
    that explains the current best is reported as delay_samples — the samples between a voltage in the record and the
    current answering it, which sets how fast the loop can be made. {"error": why} when the record does not allow it.
    L comes out up to ~10 % low with noisy current (the fit leans on sample-to-sample differences)."""
    t = np.asarray(t, dtype=np.float64)
    i = np.asarray(i_ma, dtype=np.float64) / 1000.0
    u = np.asarray(u_mv, dtype=np.float64) / 1000.0
    n = t.size
    if not (n == i.size == u.size) or n < 30:
        return {"error": "too few samples"}
    pre = t <= t_step
    if int(pre.sum()) < 5:
        return {"error": "no samples before the step"}
    dt = float(np.median(np.diff(t)))
    if not dt > 0.0:
        return {"error": "the sample times do not increase"}
    i = i - float(np.mean(i[pre]))
    u = u - float(np.mean(u[pre]))
    idx_all = np.nonzero((t >= t_step - 2.0 * dt) & (t <= t_step + window_s))[0]
    if idx_all.size < 12 or float(np.max(np.abs(i[idx_all]))) < 1e-4:
        return {"error": "no current step in the window"}
    best = None
    for d in range(int(max_shift) + 1):
        idx = idx_all[(idx_all - d >= 0) & (idx_all + 1 < n)]
        if idx.size < 10:
            continue
        a_mat = np.column_stack([u[idx - d], i[idx]])
        y = i[idx + 1] - i[idx]
        coef, _res, rank, _sv = np.linalg.lstsq(a_mat, y, rcond=None)
        if rank < 2 or not coef[0] > 0.0:
            continue
        ss_res = float(np.sum((y - a_mat @ coef) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("-inf")
        if best is None or r2 > best[0]:
            best = (r2, d, float(dt / coef[0]), float(-coef[1] / coef[0]), int(idx.size))
    if best is None or not (math.isfinite(best[2]) and math.isfinite(best[3])) or best[3] <= 0.0:
        return {"error": "the fit did not find a resistance and an inductance above 0"}
    return {"r_ohm": best[3], "l_h": best[2], "delay_samples": best[1], "r2": best[0], "samples": best[4]}


def motion_metrics(t, err, speed, iq, move_fraction=0.10, stop_window_s=0.3, resolution=0.0, smooth_s=0.02,
                   gap_s=0.06, min_move_s=0.03, min_peak_fraction=0.3, start_fraction=0.01, mean_samples=0) -> dict:
    """What a recorded move says about how a joint follows it (2026-12-01, the loop tuner's motion test).

    t: seconds; err: the position error (setpoint - measured), in any unit — the error numbers come out in it; speed:
    the joint's speed in any unit; iq: the torque current, mA; resolution: the error's step (one encoder tick at the
    joint, in err's unit; 0 = none).

    MOVING is judged on the speed averaged over `smooth_s`: above `move_fraction` of that average's peak; moving pieces
    less than `gap_s` apart are one move; pieces shorter than `min_move_s`, or whose averaged speed never reaches
    `min_peak_fraction` of the peak (a wobble between two moves), are not moves. (On the arm, 2026-12-01: at low speed
    J5's raw speed jitters — stick-slip, cogging — and a threshold on it split one move into 15-25 pieces.) The hold's
    noise is taken before the motion's real start: from the first move's 10 % point back while the averaged speed is
    above `start_fraction` of its peak (the 10 % point lies 60-120 ms into J5's moves).

    `mean_samples` (2026-12-02): the robot sends a drive one position setpoint every 4 ms and the drive holds it, so
    while the joint MOVES the drive's own position error is a sawtooth of speed x 4 ms peak to peak around the real
    error (J4 at 110 deg/s: 0.44 deg) — 20-55 % of what "track" read on the arm, and nothing the gains can change.
    Given the number of consecutive samples that hold each phase of the 4 ms period once (25 when the record's divider
    is not a multiple of 5: utility/loop_tuning.staircase_samples), "track_peak" / "track_rms" are taken from the error
    averaged over that many samples — exactly without the sawtooth — and the raw ones are kept as "track_peak_raw" /
    "track_rms_raw"; "track_mean_ms" says how long that average is (the divider x 4 ms). 0: the raw error, as before.
    The stop's numbers are always the raw error's: a joint at rest has no sawtooth.

    -> {"onset_s": the first move's start, "moves": how many moves, "peak_speed" (raw),
        "track_peak" / "track_rms": the error while moving (rms about 0: a steady lag counts),
        "stop_peak": the largest error in the stop_window_s after a move ends,
        "stop_offset": the largest |mean error| over the last third of those windows (where the joint stays),
        "settle_ms": how long after a move's end the error stays above the band — max(5 x the rest's rms, 10 % of
        track_peak, 2 x resolution; 5, not 3: over a window's samples a 3-sigma band is crossed by the noise alone,
        which read as 268 ms instead of ~95 on a synthetic move) — the longest of the moves; "settled": every move's
        error was inside the band by the window's end,
        "rest_rms": the error's rms before the first move (the hold), "iq_noise_rms": the torque current minus its own
        5 ms average (the buzz, not the effort), "iq_peak": the largest |torque current|}
    or {"error": why there are no numbers}."""
    t, err, speed, iq = (np.asarray(x, dtype=np.float64) for x in (t, err, speed, iq))
    n = t.size
    if n < 20 or err.size != n or speed.size != n or iq.size != n:
        return {"error": "too few samples"}
    dt = float(np.median(np.diff(t)))
    if not dt > 0.0:
        return {"error": "the sample times do not increase"}
    ks = max(1, int(round(smooth_s / dt)))
    s = np.convolve(np.abs(speed), np.ones(ks) / ks, mode="same")
    peak = float(np.max(s))
    if not peak > 0.0:
        return {"error": "no motion in the record"}
    edges = np.diff(np.concatenate(([0], (s > move_fraction * peak).astype(np.int8), [0])))
    pieces = [[int(a), int(b)] for a, b in zip(np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0] - 1)]
    merged: list = []
    for a, b in pieces:
        if merged and t[a] - t[merged[-1][1]] < gap_s:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    runs = [(a, b) for a, b in merged
            if t[b] - t[a] >= min_move_s and float(np.max(s[a:b + 1])) >= min_peak_fraction * peak]
    if not runs:
        return {"error": "no motion in the record"}
    moving = np.zeros(n, dtype=bool)
    for a, b in runs:
        moving[a:b + 1] = True
    t_on = float(t[runs[0][0]])
    i_start = runs[0][0]
    while i_start > 0 and s[i_start - 1] > start_fraction * peak:
        i_start -= 1
    rest = t < t[i_start] - 0.01
    rest_rms = float(np.std(err[rest])) if int(rest.sum()) >= 10 else float("nan")
    track_peak = float(np.max(np.abs(err[moving])))
    track_rms = float(np.sqrt(np.mean(err[moving] ** 2)))
    extra = {}
    km = int(mean_samples)
    if km > 1 and n > 2 * km:
        mean = np.convolve(err, np.ones(km) / km, mode="same")
        inner = moving.copy()
        inner[:km // 2] = inner[n - km // 2:] = False          # the average is not whole at the record's two ends
        if inner.any():
            extra = {"track_peak_raw": track_peak, "track_rms_raw": track_rms, "track_mean_ms": km * dt * 1e3,
                     "track_peak": float(np.max(np.abs(mean[inner]))),
                     "track_rms": float(np.sqrt(np.mean(mean[inner] ** 2)))}
    band = max(5.0 * rest_rms if rest_rms == rest_rms else 0.0, 0.1 * track_peak, 2.0 * float(resolution), 1e-12)
    stop_peak, stop_offset, settle_ms, settled = 0.0, 0.0, 0.0, True
    for k, (_a, b) in enumerate(runs):
        nxt = runs[k + 1][0] if k + 1 < len(runs) else n
        win = np.arange(b + 1, nxt)
        win = win[t[win] <= t[b] + stop_window_s]
        if win.size < 3:
            continue
        e = np.abs(err[win])
        stop_peak = max(stop_peak, float(np.max(e)))
        stop_offset = max(stop_offset, abs(float(np.mean(err[win[-max(1, win.size // 3):]]))))
        over = np.nonzero(e > band)[0]
        if over.size:
            settle_ms = max(settle_ms, float(t[win[over[-1]]] - t[b]) * 1e3)
            settled = settled and bool(over[-1] < win.size - 1)
    k = max(3, int(round(0.005 / dt)))
    k += 1 - k % 2
    if n > 3 * k:
        smooth = np.convolve(iq, np.ones(k) / k, mode="same")
        iq_noise = float(np.std((iq - smooth)[k:-k]))
    else:
        iq_noise = float("nan")
    return {"onset_s": t_on, "start_s": float(t[i_start]), "moves": len(runs), "peak_speed": float(np.max(np.abs(speed))), "track_peak": track_peak,
            "track_rms": track_rms, "stop_peak": stop_peak, "stop_offset": stop_offset, "settle_ms": settle_ms,
            "settled": settled, "band": band, "rest_rms": rest_rms, "iq_noise_rms": iq_noise,
            "iq_peak": float(np.max(np.abs(iq))), **extra}
