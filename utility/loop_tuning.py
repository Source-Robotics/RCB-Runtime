"""Measuring a joint's control loops ON THE ARM, with RTI running (2026-11-30, TODO/gains_tuning_plan.md): the ONE
procedure behind the command line (api_tests/83_current_loop.py) and the loop tuner's page (gui_loop_tuner.py,
tools/loop_tuner.py). The analysis itself is utility/loop_analysis.py; this is what is SENT, in which order, and what
is watched meanwhile.

The current loop (T2 of the plan): the arm DISABLED (its joints hold at zero speed; a drive's own parameters are
written only then). A step of d-axis current — the drive's Id setpoint, its parameter 58: no torque, the joint does not
move — is recorded inside the drive at its control loop's rate (start_drive_capture: the d current, the d voltage
applied, the q current; trigger on the d current rising through half the step, PRETRIGGER samples kept from before).
Gains are set with set_pid_gains: RTI sends CHANGED current gains to BOTH current loops, so the d step measures the
loop the torque current uses.

What is watched (all of it found on the arm, 2026-11-30):
  the HOLD     a joint holds through its SPEED loop, tuned for the slow current loop: J5's hold oscillated (~270 Hz,
               the torque current +-390 mA) with its current loops at 350 Hz and above, J1's at 250, while the d step
               itself looked perfect. Right after new gains, and all the while a capture is read back (~4 s: J1's grew
               then), the joint's MOTOR CURRENT (RTI's shared memory, every tick) is watched: its rms over
               HOLD_FACTOR x the session's start AND HOLD_MARGIN_MA above it = the hold oscillates -> the step is
               taken away, the start's gains go back AT ONCE (HoldOscillates). Needs to run ON the robot.
  the STEP     one size for a whole sweep, small enough that the fastest gains' first voltage, (Kp + Ki) x step, stays
               under VOLTAGE_SHARE of the joint's voltage limit (a step that hits the limit is slowed by it); never
               above half the current limit or MAX_STEP_MA (the Id setpoint is NOT bounded by the drive's limit).
  the ORDER    a sweep's bandwidths in rising order; the first whose step overshoots more than STOP_OVERSHOOT_PCT
               (beyond the settled ripple) or whose settled ripple is STOP_RIPPLE_FACTOR x the sweep's first AND
               STOP_RIPPLE_MARGIN_MA above it ends it: nothing faster is set.
  the END      whatever happens (Ctrl+C, an error, a closed page) CurrentLoopSession.close() puts the Id setpoint
               back to 0 — read back — and changed gains back to the session's start.
Nothing here saves anything to a drive or to the robot XML.
"""
from __future__ import annotations

import collections
import contextlib
import json
import math
import os
import threading
import time

import numpy as np

from utility.loop_analysis import LOOP_S, current_bandwidth, current_pi_gains, fit_rl, step_metrics, step_onset

# the drive's parameter numbers used here
P_KPP, P_KPV, P_KIV, P_KPIQ, P_KIIQ, P_KP, P_KD, P_VEL_LIM, P_ILIM, P_VLIM = 8, 9, 10, 11, 12, 13, 14, 15, 16, 17
P_BANDWIDTH, P_SPEED_PLL, P_ID_SETPOINT, P_R, P_L = 49, 51, 58, 76, 77
P_EST_KIND, P_INPUT_FILTER = 50, 74      # the speed estimate's kind (0 average, 1 PLL, 2 direct PLL); the setpoint filter, Hz
SIGNALS = ("id", "ud_applied", "iq")
PRETRIGGER = 100
MAX_STEP_MA = 1000
BW_MIN, BW_MAX = 20.0, 500.0           # the firmware takes 10 .. 625 Hz; this stays inside it
STOP_OVERSHOOT_PCT = 35.0              # a step that overshoots more, or rings: faster ones are not tried
STOP_RIPPLE_FACTOR, STOP_RIPPLE_MARGIN_MA = 3.0, 20.0   # "rings": the settled ripple this x the first one AND this above
VOLTAGE_SHARE = 0.8                    # the step's first voltage, (Kp + Ki) x step, stays under this share of the limit
HOLD_CHECK_S = 0.3                     # the motor current is watched this long after new gains, before any step
HOLD_GAIN_WAIT_S = 0.15                # ... starting this long after they were sent (both loops have them in ~0.05 s)
HOLD_FACTOR, HOLD_MARGIN_MA = 5.0, 40.0    # "the hold oscillates": the rms over 5 x the start's AND 40 mA above it
SETTLE_S = 0.4                         # after new gains / after the step is taken away
ENDED = ("idle", "done", "timeout", "failed")
WORDS = ("asfound", "xml", "now")      # a sweep's entries that are not a bandwidth in Hz


class HoldOscillates(Exception):
    """The joint's hold oscillated with the gains just set; the session's start gains are back already.
    now / start: the motor current's rms in mA; when: "after the gains" or "while the step is on"."""

    def __init__(self, now, start, when):
        super().__init__(f"the hold oscillates {when}: motor current {now:.0f} mA rms (it was {start:.1f})")
        self.now, self.start, self.when = float(now), float(start), when


# ---- small rules -----------------------------------------------------------------------------------------------------
def hold_current_rms(joint, seconds=HOLD_CHECK_S, current=None, sleep=time.sleep, clock=time.monotonic):
    """The rms of one joint's motor current about its mean over `seconds`, mA: RTI's shared memory (the drive's own
    reading in every reply), a reading every tick (4 ms). A hold that oscillates at a few hundred Hz shows here at once
    (sampled at 250 Hz it folds down, its size stays). `current`: the shared array (the live one when None)."""
    if current is None:
        from data import shared_data
        shared_data.setup()
        current = shared_data.motor["motor_current"]
    vals = []
    t_end = clock() + seconds
    while clock() < t_end:
        vals.append(float(current[joint - 1]))
        sleep(0.004)
    return float(np.std(vals)) if len(vals) > 5 else float("nan")


def hold_oscillates(rms_now, rms_start) -> bool:
    """The joint's hold oscillates: its motor current's rms is over HOLD_FACTOR x the start's and HOLD_MARGIN_MA above
    it (both: a quiet joint's rms is 1-10 mA, where a factor alone means nothing; in motor current, not joint torque —
    through J2's 25:1 a torque margin would be a tenth of the current one)."""
    return bool(rms_now == rms_now and rms_start == rms_start
                and rms_now > HOLD_FACTOR * rms_start and rms_now > rms_start + HOLD_MARGIN_MA)


def too_fast(step: dict, first_ripple: float | None = None) -> bool:
    """A step response that says: do not go faster — it overshoots more than STOP_OVERSHOOT_PCT (beyond its settled
    ripple), or its settled ripple is STOP_RIPPLE_FACTOR times the sweep's first step's AND STOP_RIPPLE_MARGIN_MA above
    it (`first_ripple`, mA: both, or 13 mA after 4 would end a sweep; without one, the response's own 'oscillating')."""
    if "error" in step:
        return False
    if step.get("overshoot_pct", 0.0) > STOP_OVERSHOOT_PCT:
        return True
    if first_ripple is not None and first_ripple > 0.0:
        ripple = step.get("ripple", 0.0)
        return bool(ripple > STOP_RIPPLE_FACTOR * first_ripple and ripple > first_ripple + STOP_RIPPLE_MARGIN_MA)
    return bool(step.get("oscillating"))


def bounded_step(step_ma, ilim_ma) -> int:
    """The Id step in mA: what was asked, at most half the joint's current limit and MAX_STEP_MA; at least 50."""
    step = int(min(float(step_ma), 0.5 * float(ilim_ma), MAX_STEP_MA))
    if step < 50:
        raise ValueError("the step must be at least 50 mA")
    return step


def unclipped_step(step_ma, gains, vlim_mv) -> int:
    """The step in mA for a whole sweep: `step_ma`, made smaller until the largest (Kp + Ki) of `gains` x the step is
    at most VOLTAGE_SHARE of the voltage limit (mV; 0 = the supply, taken as 24 V). ValueError under 100 mA."""
    limit = float(vlim_mv) if vlim_mv else 24000.0
    top = max([kp + ki for kp, ki in gains] or [0.0])
    out = int(min(float(step_ma), VOLTAGE_SHARE * limit / top)) if top > 0.0 else int(step_ma)
    if out < 100:
        raise ValueError(f"the fastest gains would need a step under 100 mA to stay below the voltage limit "
                         f"({limit:.0f} mV): leave the fastest bandwidth out")
    return out


def parse_bandwidths(text) -> list:
    """'asfound,xml,160,250' -> ["asfound", "xml", 160.0, 250.0]: the words first, as given ("asfound", "xml" and
    "now": the gains in force on both loops — "xml" from the command line, where they are the XML's; "now" from the
    tuner's page, where they may be the user's own); then the Hz (BW_MIN .. BW_MAX) in RISING order. ValueError for
    anything else or an empty list."""
    out: list = []
    for part in str(text).split(","):
        part = part.strip()
        if part in WORDS:
            out.append(part)
            continue
        try:
            v = float(part)
        except ValueError:
            raise ValueError(f"bandwidth {part!r}: a number of Hz, 'asfound', 'xml' or 'now'") from None
        if not BW_MIN <= v <= BW_MAX:
            raise ValueError(f"bandwidth {v:g} Hz: {BW_MIN:g} to {BW_MAX:g} Hz")
        out.append(v)
    if not out:
        raise ValueError("no bandwidth given")
    return [x for x in out if isinstance(x, str)] + sorted(x for x in out if not isinstance(x, str))


# ---- the drive's values ----------------------------------------------------------------------------------------------
def read_joint(robot, joint) -> dict:
    """{parameter number: value} of the joint's drive, read now (a value the drive did not answer is None)."""
    robot.read_drive_parameters(joint, wait=True)
    return {p["number"]: p["value"] for p in robot.get_drive_parameters(joint)["drives"][f"J{joint}"]["parameters"]}


def joint_facts(params: dict) -> dict:
    """What a session needs of a drive's parameters, in plain units. ValueError naming what the drive did not report
    (older firmware, a drive that did not answer)."""
    need = {P_R: "R", P_L: "L", P_KPIQ: "KPIQ", P_KIIQ: "KIIQ", P_KPV: "KPV", P_ILIM: "the current limit",
            P_VLIM: "the voltage limit", P_ID_SETPOINT: "the Id setpoint"}
    missing = [name for num, name in need.items() if params.get(num) is None]
    if missing:
        raise ValueError(f"the drive did not report {', '.join(missing)}")
    r_ohm, l_h = float(params[P_R]) / 1000.0, float(params[P_L]) / 1e6
    kp, ki = float(params[P_KPIQ]), float(params[P_KIIQ])
    return {"r_ohm": r_ohm, "l_h": l_h, "kpiq": kp, "kiiq": ki, "kpv": float(params[P_KPV]),
            "kiv": (float(params[P_KIV]) if params.get(P_KIV) is not None else None),
            "kpp": (float(params[P_KPP]) if params.get(P_KPP) is not None else None),
            "ilim_ma": float(params[P_ILIM]), "vlim_mv": float(params[P_VLIM]),
            "id_setpoint_ma": float(params[P_ID_SETPOINT]),
            "speed_pll_hz": (float(params[P_SPEED_PLL]) if params.get(P_SPEED_PLL) is not None else None),
            "est_kind": (int(params[P_EST_KIND]) if params.get(P_EST_KIND) is not None else None),
            "input_filter_hz": (float(params[P_INPUT_FILTER]) if params.get(P_INPUT_FILTER) is not None else None),
            "bandwidth_hz": (current_bandwidth(kp, r_ohm, l_h) if r_ohm > 0 and l_h > 0 else float("nan"))}


def plan_entries(bandwidths, facts: dict, kpv=None) -> list:
    """A sweep's entries from parse_bandwidths' list: {label, kp, ki, bandwidth_hz, kpv}. "asfound" changes nothing (kp
    None); "xml" / "now" = the gains in force on both loops; a number = the gains for that bandwidth from the drive's stored
    R and L. `kpv`: the speed gain set with every entry but "asfound" (None = left alone)."""
    out: list = []
    for bw in bandwidths:
        if bw == "asfound":
            out.append({"label": "asfound", "kp": None, "ki": None, "bandwidth_hz": None, "kpv": None})
        elif bw in ("xml", "now"):
            out.append({"label": bw, "kp": facts["kpiq"], "ki": facts["kiiq"], "bandwidth_hz": facts["bandwidth_hz"],
                        "kpv": kpv})
        else:
            kp, ki = current_pi_gains(facts["r_ohm"], facts["l_h"], float(bw))
            out.append({"label": f"{float(bw):g} Hz", "kp": kp, "ki": ki, "bandwidth_hz": float(bw), "kpv": kpv})
    return out


# ---- one recorded step, in numbers -----------------------------------------------------------------------------------
def analyse_current_step(t, id_ma, ud_mv, iq_ma) -> dict:
    """One d-current step's numbers: the step (utility/loop_analysis.step_metrics), the fit of R / L / delay, the q
    current's disturbance and its quiet before the step, the gain the d loop showed. The record's time 0 is the
    TRIGGER (the current at half the step): the step's real start is found first (the voltage's jump, else the current
    leaving its rest) and every number is taken from there; `t_ms` is the time axis from that start."""
    t, id_ma, ud_mv, iq_ma = (np.asarray(x, dtype=np.float64) for x in (t, id_ma, ud_mv, iq_ma))
    t_on = step_onset(t, ud_mv)
    if t_on is None:
        t_on = step_onset(t, id_ma)
    nan = float("nan")
    if t_on is None:
        return {"step": {"error": "no step found in the record"}, "fit": {"error": "no step found in the record"},
                "iq_peak_dev_ma": nan, "ud_peak_mv": nan, "onset_ms": nan, "gain_seen_ohm": nan, "iq_rest_rms_ma": nan}
    ts = t - t_on
    m = step_metrics(ts, id_ma)
    f = fit_rl(ts, id_ma, ud_mv)
    pre, post = ts <= 0, ts > 0
    iq_dev = float(np.max(np.abs(iq_ma[post] - np.mean(iq_ma[pre])))) if pre.any() and post.any() else nan
    # the voltage's jump in the first loop after the step / the current error then = Kp + Ki of the d loop as it runs
    k1 = int(np.nonzero(post)[0][0])
    d_i = m["delta"] if "error" not in m else nan
    gain = (float(ud_mv[k1] - np.mean(ud_mv[pre])) / d_i) if d_i == d_i and abs(d_i) > 1e-9 else nan
    rest = ts < -4 * LOOP_S
    return {"step": m, "fit": f, "iq_peak_dev_ma": iq_dev, "onset_ms": float(t_on * 1e3), "gain_seen_ohm": gain,
            "iq_rest_rms_ma": float(np.std(iq_ma[rest])) if int(rest.sum()) > 10 else nan,
            "ud_peak_mv": float(np.max(np.abs(ud_mv))) if ud_mv.size else nan}


def simulate_step(r_ohm, l_h, kp, ki, step_ma=500.0, n=1024, pre=PRETRIGGER, noise_ma=1.0, delay=1, seed=0):
    """A drive's d-axis current loop on an R-L winding, AS THE CAPTURE RECORDS IT (the selftests' stand-in): the
    discrete PI of the firmware, the voltage acting `delay` loops later; time 0 is the TRIGGER — the sample where the
    current passes half the step, `pre` samples into the record — so the step itself lies before 0, as on the drive.
    -> (t s, id mA, ud mV)."""
    rng = np.random.default_rng(seed)
    lead = 400                                             # resting samples simulated before the step
    i_a, integ, u_hist, ids, uds = 0.0, 0.0, [0.0] * (delay + 2), [], []
    for k in range(lead + n):
        meas = i_a * 1000.0 + rng.normal(0.0, noise_ma)
        err = (step_ma if k >= lead else 0.0) - meas
        integ += err * ki
        u = kp * err + integ
        u_hist.append(u)
        i_a += LOOP_S / l_h * (u_hist[-1 - delay] / 1000.0 - r_ohm * i_a)
        ids.append(meas)
        uds.append(u)
    ids, uds = np.array(ids), np.array(uds)
    if step_ma:
        hit = np.nonzero(ids[lead:] >= 0.5 * step_ma)[0]
        k_trig = lead + (int(hit[0]) if hit.size else 0)
    else:
        k_trig = lead
    a = k_trig - pre
    return (np.arange(n) - pre) * LOOP_S, ids[a:a + n], uds[a:a + n]


# ---- a session on one joint ------------------------------------------------------------------------------------------
class CurrentLoopSession:
    """One joint's measuring session (see the module text): it knows the gains it started with, sets gains on both
    current loops, watches the hold, runs steps, and puts everything back in close(). `robot`: a RobotClient (sync);
    `params`: the drive's parameters when already read (read_joint); `hold_rms(joint, seconds)`: the motor current's rms
    (the live shared memory by default). For a session that STARTS from gains of the user's own (the tuner's page):
    `watch` = the hold is watched during a step also when this session changed no gain, and `back_fn()` = what an
    oscillating hold calls instead of putting the session's start back (the page: the XML's gains)."""

    def __init__(self, robot, joint, params=None, hold_rms=None, sleep=time.sleep, clock=time.monotonic, watch=False,
                 back_fn=None):
        self.robot, self.joint = robot, int(joint)
        self.params = params if params is not None else read_joint(robot, joint)
        self.facts = joint_facts(self.params)
        self.kp0, self.ki0, self.kpv0 = self.facts["kpiq"], self.facts["kiiq"], self.facts["kpv"]
        self.in_force = [self.kp0, self.ki0]     # what RTI holds: it sends both loops only what CHANGES
        self.changed = False                     # a current gain was changed (close() puts the start's back)
        self.kpv_changed = False
        self.first_ripple = None                 # the settled ripple (mA) of the session's first good step
        self._hold_rms = hold_rms if hold_rms is not None else hold_current_rms
        self._sleep, self._clock = sleep, clock
        self._watch, self._back_fn = bool(watch), back_fn
        self.hold_start = float("nan")

    def begin(self) -> float:
        """The motor current's noise as the joint holds now: the reference every later check is judged against."""
        self.hold_start = self._hold_rms(self.joint, HOLD_CHECK_S)
        return self.hold_start

    def set_gains(self, kp, ki, kpv=None, settle=SETTLE_S) -> None:
        """These gains on BOTH current loops (and `kpv` on the speed loop, in the same message). RTI writes the d loop
        only when the values change, so the same pair again is first nudged by a millionth (the XML's own pair, right
        after "asfound")."""
        more = {} if kpv is None else {"KPV": float(kpv)}
        if kpv is not None:
            self.kpv_changed = True
        if [kp, ki] == self.in_force:
            self.robot.set_pid_gains(self.joint, KPIQ=float(kp) * (1.0 + 1e-6), KIIQ=float(ki), **more)
            self._sleep(0.1)
        self.robot.set_pid_gains(self.joint, KPIQ=float(kp), KIIQ=float(ki), **more)
        self.in_force = [kp, ki]
        self.changed = True
        self._sleep(settle)

    def back(self) -> None:
        """The session's start gains on both loops (and its KPV, when that was changed), at once."""
        self.set_gains(self.kp0, self.ki0, kpv=(self.kpv0 if self.kpv_changed else None))

    def oscillating(self) -> None:
        """The hold oscillates: the gains go back AT ONCE — the session's start, or what `back_fn` does (then close()
        leaves the gains as back_fn set them)."""
        if self._back_fn is None:
            self.back()
            return
        self._back_fn()
        self.changed = self.kpv_changed = False
        self.in_force = [None, None]

    def apply(self, kp, ki, kpv=None) -> float:
        """New gains, then the hold is watched HOLD_CHECK_S. Returns the motor current's rms (mA); raises
        HoldOscillates — the start's gains are back by then."""
        self.set_gains(kp, ki, kpv, settle=HOLD_GAIN_WAIT_S)
        now = self._hold_rms(self.joint, HOLD_CHECK_S)
        if hold_oscillates(now, self.hold_start):
            self.oscillating()
            raise HoldOscillates(now, self.hold_start, "after the gains")
        self._sleep(max(0.0, SETTLE_S - HOLD_GAIN_WAIT_S - HOLD_CHECK_S))
        return now

    def step(self, step_ma) -> dict:
        """One d-current step at the gains in force, recorded inside the drive: the capture as get_drive_capture
        returns it (its `state` says whether it has samples). The hold is watched all the while the capture is read
        back (when this session changed gains, or was told to `watch`: else there is nothing to put back); oscillating =
        the step taken away, the start's gains back, HoldOscillates. The Id setpoint goes back to 0 whatever happens."""
        r, step_ma = self.robot, int(step_ma)
        r.start_drive_capture(self.joint, SIGNALS, divider=1, trigger="rising", level=step_ma // 2,
                              pretrigger=PRETRIGGER, timeout=5.0)
        grew = None
        cap = {}
        try:
            r.write_drive_parameter(self.joint, P_ID_SETPOINT, step_ma)
            t_end = self._clock() + 30.0
            while True:
                cap = r.get_drive_capture()
                if cap.get("state") in ENDED or self._clock() > t_end:
                    break
                h = self._hold_rms(self.joint, 0.15)
                if (self.changed or self._watch) and hold_oscillates(h, self.hold_start):
                    grew = h
                    break
        finally:
            r.write_drive_parameter(self.joint, P_ID_SETPOINT, 0)
        if grew is not None:
            self.oscillating()
            r.get_drive_capture(wait=True, timeout=30.0)      # let the capture end before the next one
            raise HoldOscillates(grew, self.hold_start, "while the step is on")
        self._sleep(SETTLE_S)
        return cap

    def close(self) -> dict:
        """Everything back, whatever happened: the Id setpoint 0 (read back), changed gains at the session's start.
        -> {"id_setpoint": the value read back (None when it could not be), "gains_back": changed gains were put back,
        "problems": [what could not be done, for the user to do by hand]}."""
        problems, left = [], None
        try:
            self.robot.write_drive_parameter(self.joint, P_ID_SETPOINT, 0)
        except Exception as e:                                          # noqa: BLE001 — every step is tried
            problems.append(f"the Id setpoint could not be set back to 0 ({e}): set J{self.joint}'s parameter 58 to 0")
        gains_back = False
        try:
            if self.changed:
                self.back()
                gains_back = True
        except Exception as e:                                          # noqa: BLE001
            problems.append(f"the gains could not be put back ({e}): set KPIQ {self.kp0:g}, KIIQ {self.ki0:g}"
                            + (f", KPV {self.kpv0:g}" if self.kpv_changed else "") + f" on J{self.joint}")
        self._sleep(SETTLE_S)
        try:
            left = read_joint(self.robot, self.joint).get(P_ID_SETPOINT)
            if left != 0:
                problems.append(f"J{self.joint}'s Id setpoint reads {left} — it must be 0")
        except Exception as e:                                          # noqa: BLE001
            problems.append(f"the Id setpoint could not be read back ({e})")
        with contextlib.suppress(Exception):                            # not holding control is fine
            self.robot.release_control()
        return {"id_setpoint": left, "gains_back": gains_back, "problems": problems}


def measure_step(session: CurrentLoopSession, step_ma, entry: dict, hold_now=None, repeat=1) -> dict:
    """One step at the gains in force as a result row: the entry's label and gains, the capture's state, and — when
    it has samples — the arrays (t_ms from the step's start, id_ma, ud_mv, iq_ma) and analyse_current_step's numbers."""
    cap = session.step(step_ma)
    row = {"label": entry["label"], "kp": entry.get("kp"), "ki": entry.get("ki"), "kpv": entry.get("kpv"),
           "bandwidth_hz": entry.get("bandwidth_hz"), "state": cap.get("state"), "step_ma": int(step_ma),
           "repeat": repeat, "hold_current_rms_ma": hold_now if hold_now is not None else session.hold_start,
           "lost": cap.get("lost", 0), "speed_pll_hz": session.facts.get("speed_pll_hz")}
    if cap.get("state") != "done":
        return row
    t = np.asarray(cap["time_s"], dtype=np.float64)
    idc, udc, iqc = (np.asarray(c, dtype=np.float64) for c in cap["channels"])
    a = analyse_current_step(t, idc, udc, iqc)
    onset = a["onset_ms"] if a["onset_ms"] == a["onset_ms"] else 0.0
    row.update(a)
    row.update({"t": t, "t_ms": t * 1e3 - onset, "id_ma": idc, "ud_mv": udc, "iq_ma": iqc})
    return row


def run_sweep(session: CurrentLoopSession, entries, step_ma, repeats=1, on_result=None, should_stop=None) -> list:
    """The entries (plan_entries) in order, each: its gains in and the hold checked, then `repeats` steps. Ends at the
    first entry that is too fast (too_fast) or whose hold oscillates — the rest are reported "not tried". Every result
    row goes to `on_result` as it is made and into the list returned. `should_stop()`: asked before each entry (a Stop
    button). The caller closes the session (close()) in a finally."""
    results, stop = [], False

    def emit(row):
        results.append(row)
        if on_result is not None:
            on_result(row)

    for e in entries:
        if stop or (should_stop is not None and should_stop()):
            stop = True
            emit({"label": e["label"], "kp": e.get("kp"), "ki": e.get("ki"), "kpv": e.get("kpv"),
                  "bandwidth_hz": e.get("bandwidth_hz"), "state": "not tried",
                  "speed_pll_hz": session.facts.get("speed_pll_hz")})
            continue
        try:
            hold_now = session.hold_start
            if e.get("kp") is not None:
                hold_now = session.apply(e["kp"], e["ki"], e.get("kpv"))
            for rep in range(max(1, int(repeats))):
                row = measure_step(session, step_ma, e, hold_now, rep + 1)
                if row["state"] == "done" and "error" not in row["step"]:
                    if session.first_ripple is None:
                        session.first_ripple = max(float(row["step"]["ripple"]), 1.0)
                    if e.get("kp") is not None and too_fast(row["step"], session.first_ripple):
                        row["too_fast"] = (f"overshoot above {STOP_OVERSHOOT_PCT:g} %"
                                           if row["step"]["overshoot_pct"] > STOP_OVERSHOOT_PCT
                                           else f"its ripple is over {STOP_RIPPLE_FACTOR:g} x the first step's")
                        stop = True
                emit(row)
                if stop:
                    break
        except HoldOscillates as h:
            emit({"label": e["label"], "kp": e.get("kp"), "ki": e.get("ki"), "kpv": e.get("kpv"),
                  "bandwidth_hz": e.get("bandwidth_hz"), "state": "hold oscillates", "during": h.when,
                  "hold_current_rms_ma": h.now, "hold_start_rms_ma": h.start,
                  "speed_pll_hz": session.facts.get("speed_pll_hz")})
            stop = True
    return results


# ---- words and files -------------------------------------------------------------------------------------------------
def format_row(row: dict) -> str:
    """One result row as a line of text (the command line's table)."""
    label = f"  {row['label']:>8s}  "
    kp, ki = row.get("kp"), row.get("ki")
    gains = (f"Kp {kp:6.3f} Ki {ki:6.4f}" if kp is not None and kp == kp else "the drive's own gains")
    if row.get("kpv") is not None:
        gains += f" KPV {row['kpv']:g}"
    state = row.get("state")
    if state == "not tried":
        return label + "not tried"
    if state == "hold oscillates":
        return (label + gains + f"  THE HOLD OSCILLATES {row.get('during', '')}: motor current "
                f"{row['hold_current_rms_ma']:.0f} mA rms (it was {row['hold_start_rms_ma']:.1f}) — the start's gains are "
                "back; nothing faster is tried. The speed loop's gains do not suit a current loop this fast.")
    if state != "done":
        return label + gains + f"  the capture ended as {state!r} — no data (did the d current reach half the step?)"
    m, f = row["step"], row["fit"]
    if "error" in m:
        return label + gains + f"  — {m['error']}"
    fit = (f"R {f['r_ohm']:.2f} ohm, L {f['l_h'] * 1e3:.2f} mH, delay {f['delay_samples']}" if "error" not in f
           else f"fit: {f['error']}")
    text = (label + gains + f"  rise {m['rise_ms']:5.2f} ms  overshoot {m['overshoot_pct']:4.1f} %  "
            f"settle {m['settle_ms']:5.1f} ms  ripple {m['ripple_rms']:4.1f} mA rms  rest noise {m['noise_rms']:3.1f} mA  "
            f"Iq at rest +-{row.get('iq_rest_rms_ma', float('nan')):5.1f} mA, moved {row['iq_peak_dev_ma']:3.0f}  "
            f"Ud peak {row['ud_peak_mv']:5.0f} mV  Kp+Ki seen {row['gain_seen_ohm']:5.2f}  | {fit}  "
            f"hold {row['hold_current_rms_ma']:.1f} mA")
    if row.get("lost"):
        text += f"  ({row['lost']} samples lost)"
    if row.get("too_fast"):
        text += f"\n            ^ too fast for this drive ({row['too_fast']}): nothing faster is tried"
    return text


ARRAYS = ("t", "t_ms", "id_ma", "ud_mv", "iq_ma")


def _plain(obj):
    """A result row / dict without its arrays, JSON-safe (a float that is not finite -> None)."""
    if isinstance(obj, dict):
        return {k: _plain(v) for k, v in obj.items() if k not in ARRAYS}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(float(obj)) else None
    return obj


def _new_folder(root, joint, kind, stamp=None) -> str:
    """A NEW folder <stamp>_J<n>_<kind> under root (a second one in the same second gets <stamp>-2, ...): made, and
    returned."""
    stamp = stamp or time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    os.makedirs(str(root), exist_ok=True)
    n = 1
    while True:
        out_dir = os.path.join(str(root), f"{stamp}{'' if n == 1 else f'-{n}'}_J{joint}_{kind}")
        try:
            os.mkdir(out_dir)
            return out_dir
        except FileExistsError:
            n += 1


def save_results(root, joint, facts: dict, results, stamp=None) -> str:
    """One run's folder under `root` (temp_data/joint_tune): run_<label>.npz per recorded step (t, id_ma, ud_mv,
    iq_ma: t in seconds from the TRIGGER, as recorded) and summary.json (everything but the arrays). -> the folder."""
    out_dir = _new_folder(root, joint, "current", stamp)
    seen: dict = {}
    for row in results:
        if row.get("state") != "done" or "t" not in row:
            continue
        tag = row["label"].replace(" ", "")
        seen[tag] = seen.get(tag, 0) + 1
        if seen[tag] > 1:
            tag += f"_{seen[tag]}"
        np.savez_compressed(os.path.join(out_dir, f"run_{tag}.npz"), t=row["t"], id_ma=row["id_ma"], ud_mv=row["ud_mv"],
                            iq_ma=row["iq_ma"])
    steps = [r.get("step_ma") for r in results if r.get("step_ma")]
    with open(os.path.join(out_dir, "summary.json"), "w") as fh:
        json.dump({"joint": int(joint), "step_ma": (steps[0] if steps else None), "r_ohm_stored": facts["r_ohm"],
                   "l_h_stored": facts["l_h"], "kp_start": facts["kpiq"], "ki_start": facts["kiiq"],
                   "kpv_start": facts["kpv"], "speed_pll_hz": facts.get("speed_pll_hz"),
                   "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   "runs": _plain(list(results))}, fh, indent=1)
    return out_dir


def load_results(folder) -> list:
    """A saved run's rows again, analysed with today's analysis (the arrays from run_*.npz, the labels and gains from
    summary.json when it is there), in the order they were recorded."""
    import glob
    summary: dict = {}
    try:
        with open(os.path.join(folder, "summary.json")) as fh:
            for r in json.load(fh).get("runs", []):
                summary.setdefault(str(r.get("label", "")).replace(" ", ""), r)
    except (OSError, ValueError):
        pass
    rows = []
    for path in sorted(glob.glob(os.path.join(folder, "run_*.npz")), key=os.path.getmtime):
        z = np.load(path)
        tag = os.path.basename(path)[4:-4]
        s = summary.get(tag.split("_")[0], {})
        t, idc, udc, iqc = (np.asarray(z[k], dtype=np.float64) for k in ("t", "id_ma", "ud_mv", "iq_ma"))
        a = analyse_current_step(t, idc, udc, iqc)
        onset = a["onset_ms"] if a["onset_ms"] == a["onset_ms"] else 0.0
        row = {"label": s.get("label", tag), "kp": s.get("kp"), "ki": s.get("ki"), "kpv": s.get("kpv"),
               "bandwidth_hz": s.get("bandwidth_hz"), "state": "done", "step_ma": s.get("step_ma"), "repeat": 1,
               "hold_current_rms_ma": s.get("hold_current_rms_ma", float("nan")), "lost": s.get("lost", 0),
               "speed_pll_hz": s.get("speed_pll_hz"),
               "t": t, "t_ms": t * 1e3 - onset, "id_ma": idc, "ud_mv": udc, "iq_ma": iqc}
        row.update(a)
        rows.append(row)
    return rows


# ---- a plain recording (any three signals) ---------------------------------------------------------------------------
def record(robot, joint, signals, divider=1, trigger="now", level=0, pretrigger=0, timeout=10.0) -> dict:
    """One recording inside the joint's drive of any three of its signals (start_drive_capture's arguments), waited for
    and returned as get_drive_capture gives it. Nothing is changed on the drive: it works in any state and mode (that
    drive's own recording of a fault is off meanwhile and armed again after)."""
    robot.start_drive_capture(int(joint), tuple(signals), divider=int(divider), trigger=trigger, level=int(level),
                              pretrigger=int(pretrigger), timeout=float(timeout))
    return robot.get_drive_capture(wait=True, timeout=float(timeout) + 1024 * int(divider) * LOOP_S + 30.0)


def save_record(root, joint, cap: dict, label="", stamp=None, kind="record", extra=None) -> str:
    """One finished recording (state "done") as its own folder under `root`, <stamp>_J<n>_<kind>: record.npz (t in
    seconds from the trigger; a, b, c: the three signals in their units) and summary.json (the signals, units and
    settings, and `extra` — the motion test's row). -> the folder."""
    out_dir = _new_folder(root, joint, kind, stamp)
    a, b, c = (np.asarray(x, dtype=np.float64) for x in cap["channels"])
    np.savez_compressed(os.path.join(out_dir, "record.npz"), t=np.asarray(cap["time_s"], dtype=np.float64), a=a, b=b, c=c)
    keep = ("signals", "units", "divider", "loop_rate_hz", "sample_s", "trigger", "level", "pretrigger", "count",
            "trigger_index", "lost", "ended_utc", "drive")
    with open(os.path.join(out_dir, "summary.json"), "w") as fh:
        json.dump({"joint": int(joint), "label": str(label), **{k: _plain(cap.get(k)) for k in keep},
                   "extra": _plain(extra or {})}, fh, indent=1)
    return out_dir


def save_summary(root, joint, kind, label, row: dict, stamp=None) -> str:
    """A result without a record of its own (the edge test: its steps' ripple records are saved one by one) as the
    folder <stamp>_J<n>_<kind> under `root` with summary.json: {"joint", "label", "extra": {"row": row}}. -> the
    folder."""
    out_dir = _new_folder(root, joint, kind, stamp)
    with open(os.path.join(out_dir, "summary.json"), "w") as fh:
        json.dump({"joint": int(joint), "label": str(label), "extra": {"row": _plain(row)}}, fh, indent=1)
    return out_dir


def load_summary(folder) -> dict:
    """save_summary's file again: {"joint", "label", "extra": {"row": ...}}. OSError / ValueError when it is not one."""
    with open(os.path.join(folder, "summary.json")) as fh:
        out = dict(json.load(fh))
    if not isinstance((out.get("extra") or {}).get("row"), dict):
        raise ValueError("no result row in the folder")
    return out


def load_record(folder) -> dict:
    """A saved recording again: {"label", "signals", "units", "divider", "trigger", "t", "channels": [a, b, c], ...}.
    OSError / KeyError / ValueError when the folder is not one."""
    with open(os.path.join(folder, "summary.json")) as fh:
        out = dict(json.load(fh))
    z = np.load(os.path.join(folder, "record.npz"))
    out["t"] = np.asarray(z["t"], dtype=np.float64)
    out["channels"] = [np.asarray(z[k], dtype=np.float64) for k in ("a", "b", "c")]
    return out


# ---- a test move (the arm ENABLED) -----------------------------------------------------------------------------------
# The motion test (2026-12-01): one joint moves a set distance and back while its drive records how it follows. The
# robot's own planner moves it (move_joints, every other joint holds where it is); the record starts at once ("now")
# and the numbers are taken from the move's start (utility/loop_analysis.motion_metrics).
MOTION_SIGNALS = ("position_error", "iq", "velocity_16")
MOTION_MAX_DEG, MOTION_MAX_SPEED_PCT = 30.0, 50.0
MOTION_PAUSE_S = 0.3                   # between the move out and the move back
MOTION_LIMIT_MARGIN_DEG = 2.0          # the target stays this far inside the soft limits
# The robot sends a drive one position setpoint every 4 ms (RTI's tick) = PACKET_LOOPS of the drive's loops, and the
# drive holds it: every signal that follows the setpoint carries a 250 Hz pattern and its harmonics ("the staircase";
# J4 at 110 deg/s: the position error saws 0.44 deg peak to peak, the current setpoint ~190 mA). A record's divider
# decides where that pattern lands (2026-12-02, TODO/loop_tuning_reevaluation_2026-12-02.md):
#   NOT a multiple of 5: any 25 consecutive samples hold each of the period's 25 loops once, so their mean is free of
#     the pattern, exactly, whatever its shape (measured on J4's records: the cruise's position error 0.13 deg sd raw,
#     0.014 averaged) — the motion test's tracking error. At other rates the harmonics fold everywhere.
#   5: every harmonic folds onto 250 Hz, 500 Hz or 0 — a spectrum with ONE line to leave out (the ripple record).
PACKET_LOOPS = 25
PACKET_HZ = 1.0 / (PACKET_LOOPS * LOOP_S)


def joint_deg_per_tick(gear_ratio, encoder_bits=14) -> float:
    """Joint degrees per motor encoder tick (the drive's position error and speed are in motor ticks)."""
    return 360.0 / float(2 ** int(encoder_bits)) / float(gear_ratio)


def move_time_s(distance_deg, v_dps, a_dps2, j_dps3=None) -> float:
    """A rest-to-rest move's time at speed v, acceleration a and — when given — jerk j: the longest of the trapezoid's
    time and the jerk-only move's, (32 d / j)^(1/3). For a move at speed share s the planner uses v = s x the speed
    limit, a = s^2 x the acceleration limit, j = s^3 x the jerk limit (its speed is a time scale); on the arm
    (2026-12-01) J5 at 30 % was JERK-limited: ~1.4 s for 10 deg where the trapezoid said 0.71."""
    d, v, a = abs(float(distance_deg)), float(v_dps), float(a_dps2)
    if not (v > 0.0 and a > 0.0):
        raise ValueError("speed and acceleration must be above 0")
    t = 2.0 * math.sqrt(d / a) if d <= v * v / a else d / v + v / a
    if j_dps3 is not None:
        if not float(j_dps3) > 0.0:
            raise ValueError("jerk must be above 0")
        t = max(t, (32.0 * d / float(j_dps3)) ** (1.0 / 3.0))
    return t


def motion_divider(distance_deg, v_dps, a_dps2, margin_s=1.2, j_dps3=None) -> int:
    """The capture's divider (1..64) so its 1024 samples hold the move out, the pause and the move back — each move's
    time x 1.25 — and margin_s for the command's way to RTI, the sync client's return between the moves, and the
    settling (on the arm, 2026-12-01: the move began ~0.15 s after the record); one more when that is a multiple of 5
    (the tracking error is read from the mean of 25 samples: staircase_samples)."""
    window = 2.0 * move_time_s(distance_deg, v_dps, a_dps2, j_dps3) * 1.25 + MOTION_PAUSE_S + float(margin_s)
    d = max(1, min(64, int(math.ceil(window / (1024 * LOOP_S)))))
    return d + 1 if d % 5 == 0 else d                      # never a multiple of 5: staircase_samples


def staircase_samples(divider) -> int:
    """How many consecutive samples of a record taken every `divider` loops hold each loop of the 4 ms setpoint period
    once — their mean has no staircase: PACKET_LOOPS when the divider shares no factor with it (not a multiple of 5),
    else 0 (such a record sees only 5 phases, or 1: no mean of it is free of the staircase)."""
    return PACKET_LOOPS if math.gcd(int(divider), PACKET_LOOPS) == 1 else 0


def motion_target(start_deg, joint, distance_deg, soft_min_deg, soft_max_deg, margin_deg=MOTION_LIMIT_MARGIN_DEG,
                  signs=(1.0, -1.0)):
    """The joint angles to move to: `joint` + distance, or - distance when + would come within margin_deg of its
    soft limit; every other joint where it is. `signs`: the ways tried, in order. ValueError when none fits."""
    q = [float(x) for x in start_deg]
    i, d = int(joint) - 1, abs(float(distance_deg))
    for sign in signs:
        a = q[i] + sign * d
        if soft_min_deg + margin_deg <= a <= soft_max_deg - margin_deg:
            out = list(q)
            out[i] = a
            return out
    raise ValueError(f"J{joint} is at {q[i]:.1f} deg: {d:g} deg either way comes within {margin_deg:g} deg of its soft "
                     f"limits ({soft_min_deg:.1f} / {soft_max_deg:.1f}) — move it away first, or ask for less")


class GuardStop(RuntimeError):
    """The motion guard stopped a test: the joint buzzed while it moved."""


def run_motion(robot, joint, start_deg, target_deg, speed_pct, divider, sleep=time.sleep, abort=None, on_fail=None,
               clock=time.monotonic) -> dict:
    """The joint's drive records MOTION_SIGNALS from now (a sample every `divider` loops) while the arm moves to
    `target_deg` and back to `start_deg` at speed_pct % (move_joints' `speed`: a time scale — velocity x s,
    acceleration x s^2; NOT also `accel`, which would cut the acceleration again: J5 crawled at 15 deg/s on the arm,
    2026-12-01) on a sync client: each call returns when its move has finished; the robot must be in EXEC. -> the
    capture as get_drive_capture returns it. A move the robot refuses moves nothing.
    `abort()` (the motion guard has tripped) is asked before and after each move and while the record is read back:
    True -> GuardStop. Whatever fails, `on_fail()` runs FIRST (the gains go back) and only then is the capture let end
    (a next capture would be refused while it runs; reading it back takes seconds)."""
    robot.start_drive_capture(int(joint), MOTION_SIGNALS, divider=int(divider), trigger="now", pretrigger=0,
                              timeout=2.0)
    wait = 1024 * int(divider) * LOOP_S + 30.0

    def check():
        if abort is not None and abort():
            raise GuardStop("the motion guard stopped the test: the joint buzzed")

    try:
        check()
        robot.move_joints(list(target_deg), speed=float(speed_pct))
        check()
        sleep(MOTION_PAUSE_S)
        check()
        robot.move_joints(list(start_deg), speed=float(speed_pct))
        t_end = clock() + wait
        while True:
            check()
            cap = robot.get_drive_capture()
            if cap.get("state") in ENDED:
                return cap
            if clock() > t_end:
                raise RuntimeError(f"the recording had not ended after {wait:.0f} s")
            sleep(0.1)
    except Exception:
        if on_fail is not None:
            with contextlib.suppress(Exception):
                on_fail()
        with contextlib.suppress(Exception):
            robot.get_drive_capture(wait=True, timeout=wait)
        raise


# ---- the speed test (the arm ENABLED) --------------------------------------------------------------------------------
# Where does the voltage limit cap a joint's speed (TODO/gains_tuning_plan.md T3)? 2026-12-01, the user: "build it, 50 %
# for the first runs then we can try to raise that up and see what are the max speeds". The joint JOGS out at speed_pct %
# of its speed limit and back while its drive records its speed and the d / q voltages it applies: |U| = hypot(ud, uq)
# (the drive's voltage limit clamps the d-q vector) against the voltage limit. Sitting at the limit = the voltage caps
# the speed there, and a higher limit would help. By JOG, not EXEC: move_joints' speed is a time scale (acceleration x
# speed^2), so reaching ANY cruise takes top_speed^2 / acceleration — ~137 deg on J1 — while a jog speeds up at the
# robot's jog ramp (the joint's speed limit / the ramp time, never above the robot XML's acceleration limit) whatever
# the speed asked. The jog's settings are the robot's (shared with the dashboard): read, never changed here.
SPEED_SIGNALS = ("velocity_16", "uq_applied", "ud_applied")
SPEED_DEFAULT_PCT = 50.0          # the user: 50 % for the first runs
SPEED_MAX_PCT = 100.0             # the joint's own speed limit (the jog never goes above it)
SPEED_MAX_DEG = 270.0
SPEED_CRUISE_S = 0.3              # the cruise the automatic distance leaves (J1 at 50 %: ~125 deg in all)
SPEED_MIN_CRUISE_S = 0.05         # a distance shorter than both ramps + this much cruise is refused (0.15 until
                                  # 2026-12-01: J4 / J5 at full speed need a short top to fit their range)
SPEED_PAUSE_S = 0.5               # at rest between out and back
SPEED_REST_DPS = 2.0              # at rest: the (filtered) speed under this ...
SPEED_REST_S = 0.15               # ... for this long
SPEED_AT_LIMIT = 0.95             # |U| at or above this share of the voltage limit counts as at the limit
SPEED_PLATEAU = 0.8               # the cruise: the samples at this share of the peak speed or above
SPEED_ALIVE_S = 0.2               # jog_alive this often (the robot stops a jog 0.6 s after the last one)
SPEED_MARGIN_DEG = 2.0            # room kept from the soft limits
SPEED_POLL_S = 0.005              # the jog loop's pace (the stop is sent within about this of its point)
SPEED_CAUGHT_UP_DEG = 1.0         # at rest also means the joint within this of the jog's target (a lagging joint)
JOG_DEFAULTS = (0.55, 3.0, True)  # (ramp time s, jerk factor, S-curve): system.xml <jog_defaults> as shipped
# The RIPPLE record (2026-12-02, T4): J4 / J5's speed ripples 11-24 deg/s at ~55-70 Hz in jogs from ~66 deg/s (the
# voltage records at ~190 Hz, 2026-12-01), largest where the motor's electrical frequency (50 pole pairs x its turns
# per second) passes ~60 Hz — a resonance driven by a per-electrical-cycle ripple, or the speed ESTIMATE's own ripple
# that the speed loop then makes real? The position error tells them apart (a real vibration moves the joint), the
# torque current shows what the loop does. So: those three at ~1 kHz, triggered as the jog reaches its cruise.
# (What it found: the "55-70 Hz" was the 250 Hz setpoint pattern read at ~190 Hz — a 190 Hz record names no frequency.)
RIPPLE_SIGNALS = ("velocity_16", "iq", "position_error")
RIPPLE_DIVIDER = 5                # 1250 Hz: 1024 samples = 0.82 s, Nyquist 625 Hz. 5, not 6 (until 2026-12-02): at 5
                                  # every harmonic of the 4 ms setpoint pattern folds onto 250 / 500 / 0 Hz; at 6 its
                                  # third harmonic read as a line at 292 Hz and its fourth at 42 Hz
RIPPLE_PRETRIGGER = 0             # the record starts at the trigger
RIPPLE_TRIGGER_SHARE = 0.5        # the record starts as the speed passes this share of the speed asked: the end of
                                  # the speed-up (at most ~0.45 s with the shipped jog ramp), then the cruise. 0.5, not
                                  # 0.85 (until 2026-12-02): a joint its voltage limit caps below 85 % of the speed asked
                                  # never triggered, and its record ended as "timeout" where it was wanted most
RIPPLE_CRUISE_SHARE = 0.85        # the cruise: the samples at this share of the speed reached (or asked) or above
RIPPLE_CRUISE_S = 0.45            # the automatic distance's cruise in a ripple run (the record covers it)
RIPPLE_MIN_CRUISE_S = 0.15        # less cruise in the record than this: no numbers
RIPPLE_CAPPED_PCT = 90.0          # a cruise under this share of the speed asked counts as capped (the voltage limit)
POLE_PAIRS = 50                   # the joints' 1.8 deg (200-step) motors: electrical turns per motor turn
# Where a speed loop near its edge rings: the band's rms WITHOUT the setpoint pattern's own line. The joints are two
# masses (rotor - belt - link); the gain a speed loop can take is bounded where the rotor alone answers: J5's buzz on
# the arm was ~270 Hz with a fast current loop, the model rings at 170-180 Hz with the XML's 71 Hz one, and a slower
# estimate rings lower still — hence from 100 Hz. At SPEED the 250 Hz pattern excites that very band, so the line
# itself says nothing about the loop there (J4: 4 mA at 44 deg/s, 28 at 154) and the band around it does; mind the
# motor's electrical frequency too (J4 at 331 deg/s: 184 Hz, the band's largest line in that record).
BAND_HZ = (100.0, 400.0)
BAND_NOTCH_HZ = 12.0              # the 250 Hz line, left out of the band: PACKET_HZ +- this
# The EDGE test (2026-12-02): a joint's stability edge IN MOTION. A hold cannot show it — at rest the friction locks the
# rotor ("quiet in the hold, buzzes in motion": J1, J4, J5 on the arm). The joint cruises slowly (little staircase,
# little voltage) with the ripple record while its speed gain goes up step by step, until the band's current has grown
# or the motion guard stops it; the speed loop is then designed from that gain (~0.6-0.7 of it).
EDGE_SPEED_PCT = 5.0              # the cruise, % of the joint's speed limit: ~4000 motor ticks/s on every PAR6 joint
                                  # (J4 / J5: 22 deg/s), where the setpoint pattern is 16 ticks peak to peak
EDGE_MAX_SPEED_PCT = 25.0         # ... never faster than this: the test is about the loop, not the speed
EDGE_STEP = 1.15                  # KPV x this per step
EDGE_MAX_FACTOR = 2.0             # ... to at most this many times the KPV it started with
EDGE_FACTOR_LIMIT = 4.0           # the most the page lets anyone ask
EDGE_GROWTH = 3.0                 # the edge: the ring current over this many times the first step's ...
EDGE_MARGIN_MA = 15.0             # ... AND this far above it (J4's band at 44 deg/s: 3 mA — 3 x that is nothing)
EDGE_ABS_MA = 100.0               # ... or over this whatever the first step read (a test that STARTS past the edge;
                                  # every real oscillation on the arm read >= 300 mA, J4's clean 331 deg/s 18)
EDGE_DESIGN_SHARE = (0.6, 0.7)    # the speed gain to use: this share of the edge


def jog_ramp(v_dps, a_dps2, jerk_factor=3.0, scurve=True) -> tuple:
    """(seconds, degrees) a jog takes to speed up from rest to `v_dps` — and to brake from it: v / a, plus 1 / jerk factor
    s with the S-curve profile (robotics/jog.py; set_jog_accel), at an average of half the speed."""
    t = float(v_dps) / float(a_dps2) + (1.0 / float(jerk_factor) if scurve and jerk_factor > 0 else 0.0)
    return t, 0.5 * float(v_dps) * t


def speed_plan(v_dps, a_dps2, jerk_factor=3.0, scurve=True, distance_deg=None, cruise_s=None) -> dict:
    """The speed test's legs at `v_dps` with the jog's acceleration: {total_deg (out, rest to rest), go_deg (where
    jog_stop is sent: the braking runs the rest), ramp_s, ramp_deg, cruise_s, move_s}. `distance_deg` None = the ramps
    + `cruise_s` (None: SPEED_CRUISE_S) of cruise. ValueError when the distance leaves less than SPEED_MIN_CRUISE_S of
    cruise."""
    v = float(v_dps)
    if not v > 0 or not float(a_dps2) > 0:
        raise ValueError("no speed or no acceleration")
    t_r, d_r = jog_ramp(v, a_dps2, jerk_factor, scurve)
    least = 2.0 * d_r + v * SPEED_MIN_CRUISE_S
    cruise_auto = SPEED_CRUISE_S if cruise_s is None else float(cruise_s)
    total = 2.0 * d_r + v * cruise_auto if distance_deg is None else float(distance_deg)
    if total < least:
        raise ValueError(f"at {v:.0f} deg/s the joint needs at least {least:.0f} deg (to speed up, cruise "
                         f"{SPEED_MIN_CRUISE_S:g} s and brake)")
    cruise = (total - 2.0 * d_r) / v
    return {"total_deg": total, "go_deg": total - d_r, "ramp_s": t_r, "ramp_deg": d_r, "cruise_s": cruise,
            "move_s": 2.0 * t_r + cruise, "v_dps": v, "a_dps2": float(a_dps2)}


def speed_direction(start_deg, total_deg, soft_min_deg, soft_max_deg, margin_deg=SPEED_MARGIN_DEG, signs=(1, -1)) -> int:
    """+1 when the joint has room for `total_deg` up (inside its soft limits less the margin), else -1 down; ValueError
    when neither. `signs`: the ways tried, in order."""
    for sign in signs:
        if sign > 0 and start_deg + total_deg <= soft_max_deg - margin_deg:
            return 1
        if sign < 0 and start_deg - total_deg >= soft_min_deg + margin_deg:
            return -1
    raise ValueError(f"no room for {total_deg:.0f} deg {'either way' if len(signs) > 1 else ('up' if signs[0] > 0 else 'down')} "
                     f"from {start_deg:.1f} deg (soft limits {soft_min_deg:.0f} / {soft_max_deg:.0f}, {margin_deg:g} deg "
                     "kept)")


def ripple_trigger(v_dps, deg_per_tick, motor_sign) -> tuple:
    """The ripple record's trigger: ("rising" / "falling", level) on the drive's velocity_16 (ticks/s / 16) as the
    joint passes RIPPLE_TRIGGER_SHARE of `v_dps`; `motor_sign` = the motor's direction in that leg (+1 / -1: the
    joint's direction x the motor's own sign)."""
    raw = int(round(RIPPLE_TRIGGER_SHARE * float(v_dps) / float(deg_per_tick) / 16.0))
    return ("rising", raw) if motor_sign > 0 else ("falling", -raw)


def band_levels(x, dt, band=BAND_HZ, notch_hz=BAND_NOTCH_HZ) -> dict:
    """How much of a signal lies where a speed loop rings: {"band": the rms of `x` (sampled every `dt` s) between the
    band's two frequencies WITHOUT PACKET_HZ +- notch_hz, "band_hz": the largest line there, "line": the rms within
    the notch — the 4 ms setpoint pattern itself} in x's unit, about x's own linear trend (Hann window). Record at
    RIPPLE_DIVIDER: at another rate the pattern's harmonics fold into the band. NaN where the record's rate does not
    reach the band or it is too short."""
    y = np.asarray(x, dtype=np.float64)
    n, nan = y.size, float("nan")
    if n < 64 or not float(dt) > 0 or 0.5 / float(dt) < band[1]:
        return {"band": nan, "band_hz": nan, "line": nan}
    k = np.arange(n)
    y = y - np.polyval(np.polyfit(k, y, 1), k)
    w = np.hanning(n)
    power = 2.0 * np.abs(np.fft.rfft(y * w)) ** 2 / (n * float(np.sum(w * w)))     # sums to the signal's mean square
    freq = np.fft.rfftfreq(n, float(dt))
    line = np.abs(freq - PACKET_HZ) <= notch_hz
    sel = (freq >= band[0]) & (freq <= band[1]) & ~line
    if not sel.any():
        return {"band": nan, "band_hz": nan, "line": nan}
    return {"band": float(np.sqrt(np.sum(power[sel]))), "band_hz": float(freq[sel][int(np.argmax(power[sel]))]),
            "line": float(np.sqrt(np.sum(power[line])))}


def edge_steps(kpv, step=EDGE_STEP, max_factor=EDGE_MAX_FACTOR) -> list:
    """The speed gains an edge test tries, the one in force first: x `step` each time, the last at most `max_factor`
    times the first. ValueError for a gain that is not above 0, a step outside 1.02-1.5 or a factor outside
    1-EDGE_FACTOR_LIMIT."""
    kpv, step, max_factor = float(kpv), float(step), float(max_factor)
    if not kpv > 0.0:
        raise ValueError("the speed gain in force must be above 0")
    if not 1.02 <= step <= 1.5:
        raise ValueError("the edge test's step: 2 to 50 % more speed gain each time")
    if not 1.0 < max_factor <= EDGE_FACTOR_LIMIT:
        raise ValueError(f"the edge test goes to more than 1 and at most {EDGE_FACTOR_LIMIT:g} times the speed gain in "
                         "force")
    out, f = [kpv], step
    while f <= max_factor * (1.0 + 1e-9):
        out.append(kpv * f)
        f *= step
    return out


def ring_ma(metrics: dict) -> float:
    """An edge step's judge from its ripple record's numbers: the torque current's rms over the whole of BAND_HZ, the
    250 Hz line INCLUDED — at the test's slow cruise the setpoint pattern's own line is small (2 mA on J4), and a loop
    that rings right at 250 Hz shows nowhere else (the motion guard, sampling every 4 ms, is blind there too)."""
    return float(math.hypot(float(metrics["iq_band_ma"]), float(metrics["iq_line_ma"])))


def edge_reached(ring, base) -> bool:
    """A step's ring current (ring_ma) against the first step's: the edge — over EDGE_GROWTH times it AND
    EDGE_MARGIN_MA above it, or over EDGE_ABS_MA whatever the first read. A value that is not a number (no band in the
    record) is never the edge."""
    b, b0 = float(ring), float(base)
    if b != b:
        return False
    return b > EDGE_ABS_MA or (b0 == b0 and b > EDGE_GROWTH * b0 and b > b0 + EDGE_MARGIN_MA)


def ripple_metrics(t, speed_dps, iq_ma, perr_deg, asked_dps, gear) -> dict:
    """The ripple record's numbers over its cruise — the longest run of samples whose 50 ms average stays at
    RIPPLE_CRUISE_SHARE of the speed asked or above (of the speed REACHED when that is lower: a joint its voltage
    limit caps): the cruise speed and its share of the speed asked ("reached_pct"; "capped" under RIPPLE_CAPPED_PCT);
    the speed's ripple (sd about its own linear trend) and its main frequency; the position error's (sd, peak to peak,
    frequency) — a real vibration of the joint; the torque current's (sd, frequency), its rms in BAND_HZ without the
    250 Hz setpoint line ("iq_band_ma", its largest line "iq_band_hz") and at that line ("iq_line_ma"): band_levels;
    the motor's turns per second and electrical frequency (POLE_PAIRS x that).
    {"error": why} with less than RIPPLE_MIN_CRUISE_S of cruise."""
    t = np.asarray(t, dtype=np.float64)
    v, iq, pe = (np.asarray(x, dtype=np.float64) for x in (speed_dps, iq_ma, perr_deg))
    if t.size < 32 or not float(asked_dps) > 0:
        return {"error": "no record"}
    dt = float(np.median(np.diff(t)))
    k = max(1, int(round(0.05 / dt)))
    avg = np.convolve(np.abs(v), np.ones(k) / k, mode="same")
    ok = avg >= RIPPLE_CRUISE_SHARE * min(float(asked_dps), float(np.max(avg)))
    best, start = (0, 0), None
    for i, flag in enumerate(ok):
        if flag:
            start = i if start is None else start
            if i - start + 1 > best[1] - best[0]:
                best = (start, i + 1)
        else:
            start = None
    a, b = best
    a, b = a + k // 2, b - k // 2                          # the average's own edges out
    if (b - a) * dt < RIPPLE_MIN_CRUISE_S:
        return {"error": f"only {(max(b - a, 0)) * dt:.2f} s of cruise in the record — a longer distance"}

    def ripple(x):
        n = b - a
        y = x[a:b] - np.polyval(np.polyfit(np.arange(n), x[a:b], 1), np.arange(n))
        spec = np.abs(np.fft.rfft(y * np.hanning(n)))
        freq = np.fft.rfftfreq(n, dt)
        j = 1 + int(np.argmax(spec[1:])) if n > 4 else 0
        return y, float(np.std(y)), float(freq[j])

    _yv, v_sd, v_hz = ripple(v)
    ype, pe_sd, pe_hz = ripple(pe)
    _yi, iq_sd, iq_hz = ripple(iq)
    cruise = float(np.mean(np.abs(v[a:b])))
    rps = cruise * float(gear) / 360.0
    reached = 100.0 * cruise / float(asked_dps)
    levels = band_levels(iq[a:b], dt)
    return {"asked_dps": float(asked_dps), "cruise_dps": cruise, "cruise_s": (b - a) * dt, "speed_sd_dps": v_sd,
            "speed_hz": v_hz, "perr_sd_deg": pe_sd, "perr_pp_deg": float(np.ptp(ype)), "perr_hz": pe_hz,
            "iq_sd_ma": iq_sd, "iq_hz": iq_hz, "motor_rps": rps, "electrical_hz": POLE_PAIRS * rps,
            "sample_hz": 1.0 / dt, "reached_pct": reached, "capped": reached < RIPPLE_CAPPED_PCT,
            "iq_band_ma": levels["band"], "iq_band_hz": levels["band_hz"], "iq_line_ma": levels["line"]}


def speed_divider(move_s, margin_s=1.5) -> int:
    """Control loops per sample for one recording over both legs (out, rest, pause, back, rest) and a margin."""
    window = 2.0 * (float(move_s) + SPEED_REST_S + 0.3) + SPEED_PAUSE_S + margin_s
    return int(min(64, max(1, math.ceil(window / (1024 * LOOP_S)))))


def run_speed(robot, joint, start_deg, direction, speed_pct, go_deg, back_deg, divider, read_deg, read_speed_dps,
              sleep=time.sleep, abort=None, on_fail=None, clock=time.monotonic, leg_timeout_s=10.0,
              read_cmd_deg=None, signals=SPEED_SIGNALS, trigger="now", level=0, pretrigger=0) -> dict:
    """The joint's drive records `signals` (SPEED_SIGNALS; from now, or from `trigger` / `level` / `pretrigger` as
    start_drive_capture takes them — the ripple record starts at the cruise) while it jogs at `speed_pct` % in `direction` until it is
    `go_deg` from `start_deg` (jog_stop: the braking runs the rest), comes to rest, pauses, then jogs back until it is
    `back_deg` (the braking distance) short of the start and comes to rest; the robot must be in JOG. `read_deg()` /
    `read_speed_dps()`: the joint's position / speed now; `read_cmd_deg()`: the jog's TARGET (the commanded position) —
    the legs are judged by it (2026-12-01 on the arm: J1 capped by the voltage lagged its target; judged by the measured
    position, jog_stop came late and the joint ran ~48 deg past the plan, catching the target up), and at rest means the
    joint also within SPEED_CAUGHT_UP_DEG of it. None: the measured position for both (no commanded one known).
    jog_alive every SPEED_ALIVE_S all along — the pause included — and right before each jog (a stalled test stops the
    jog 0.6 s later). `abort()` (the motion guard has tripped) is asked all along: True -> GuardStop. Whatever fails:
    jog_stop, `on_fail()`, and only then the capture is let end. -> the capture as get_drive_capture returns it."""
    robot.start_drive_capture(int(joint), tuple(signals), divider=int(divider), trigger=str(trigger),
                              level=int(level), pretrigger=int(pretrigger), timeout=2.0 if trigger == "now" else 15.0)
    wait = 1024 * int(divider) * LOOP_S + 30.0
    alive = [-math.inf]

    def check():
        if abort is not None and abort():
            raise GuardStop("the motion guard stopped the test: the joint buzzed")
        if clock() - alive[0] >= SPEED_ALIVE_S:
            robot.jog_alive()
            alive[0] = clock()

    target = read_cmd_deg if read_cmd_deg is not None else read_deg

    def leg(sign, arrived):
        alive[0] = -math.inf                         # a fresh jog_alive right before the jog (the dead-man's clock)
        check()
        robot.jog(int(joint), int(sign), float(speed_pct))
        t_end = clock() + leg_timeout_s
        while not arrived(float(target())):
            check()
            if clock() > t_end:
                raise RuntimeError(f"J{joint} did not get there within {leg_timeout_s:g} s (a limit, a jog refused?)")
            sleep(SPEED_POLL_S)
        robot.jog_stop()
        t_end, since = clock() + 5.0, None
        while True:
            check()
            if (abs(float(read_speed_dps())) < SPEED_REST_DPS
                    and abs(float(target()) - float(read_deg())) <= SPEED_CAUGHT_UP_DEG):
                since = clock() if since is None else since
                if clock() - since >= SPEED_REST_S:
                    return
            else:
                since = None
            if clock() > t_end:
                raise RuntimeError(f"J{joint} did not come to rest within 5 s of the jog's stop")
            sleep(0.01)

    try:
        check()
        leg(direction, lambda q: (q - start_deg) * direction >= go_deg)
        t_pause = clock() + SPEED_PAUSE_S
        while clock() < t_pause:                     # jog_alive through the pause too: 2026-12-01 on the arm, a plain
            check()                                  # 0.5 s sleep let the robot's dead-man (0.6 s) stop the jog back
            sleep(0.02)                              # 2 ms after it began
        leg(-direction, lambda q: (q - start_deg) * direction <= back_deg)
        t_end = clock() + wait
        while True:
            check()
            cap = robot.get_drive_capture()
            if cap.get("state") in ENDED:
                return cap
            if clock() > t_end:
                raise RuntimeError(f"the recording had not ended after {wait:.0f} s")
            sleep(0.1)
    except Exception:
        with contextlib.suppress(Exception):
            robot.jog_stop()
        if on_fail is not None:
            with contextlib.suppress(Exception):
                on_fail()
        with contextlib.suppress(Exception):
            robot.get_drive_capture(wait=True, timeout=wait)
        raise


def speed_metrics(t, speed_dps, uq_mv, ud_mv, vlim_mv, asked_dps) -> dict:
    """A speed test's numbers (speeds in deg/s at the joint, + = the joint's positive direction; voltages in mV):
    per direction ("up" / "down") the peak and the cruise (the median over the samples within 20 % of the peak — on the
    arm, J6's cruise rippled +-5 %, and 5 % of the peak took only the ripple's tops: 104 % "reached" for 100 %); the
    lower cruise as a share of the speed asked; |U| = hypot(uq, ud): its peak, at the cruise, as a share of the voltage
    limit, and the share of the moving time at SPEED_AT_LIMIT of it or above; the peaks of |uq| and |ud|. `vlim_mv`
    <= 0 (the supply's voltage) -> no shares. {"error": why} when the joint hardly moved."""
    t = np.asarray(t, dtype=np.float64)
    s = np.asarray(speed_dps, dtype=np.float64)
    uq, ud = np.asarray(uq_mv, dtype=np.float64), np.asarray(ud_mv, dtype=np.float64)
    asked = abs(float(asked_dps))
    if s.size < 10 or not asked > 0 or not np.isfinite(s).all():
        return {"error": "no usable recording"}
    u = np.hypot(uq, ud)
    moving = np.abs(s) > 0.1 * asked
    if moving.sum() < 5:
        return {"error": f"the joint hardly moved (peak {np.max(np.abs(s)):.1f} deg/s, asked {asked:.0f})"}
    out = {"asked_dps": asked, "move_s": float(moving.sum()) * float(np.median(np.diff(t))) if t.size > 1 else 0.0}
    plateaus = np.zeros(s.size, dtype=bool)
    cruises = []
    for name, sign in (("up", 1.0), ("down", -1.0)):
        sel = moving & (sign * s > 0)
        if sel.sum() < 3:
            out[f"peak_{name}_dps"] = out[f"cruise_{name}_dps"] = float("nan")
            continue
        peak = float(np.max(sign * s[sel]))
        plateau = sel & (sign * s >= SPEED_PLATEAU * peak)
        plateaus |= plateau
        cruise = float(np.median(sign * s[plateau]))
        cruises.append(cruise)
        out[f"peak_{name}_dps"], out[f"cruise_{name}_dps"] = peak, cruise
    out["reached_pct"] = 100.0 * min(cruises) / asked if cruises else float("nan")
    out["u_peak_mv"] = float(np.max(u[moving]))
    out["u_cruise_mv"] = float(np.median(u[plateaus])) if plateaus.any() else float("nan")
    out["uq_peak_mv"], out["ud_peak_mv"] = float(np.max(np.abs(uq[moving]))), float(np.max(np.abs(ud[moving])))
    vlim = float(vlim_mv)
    out["vlim_mv"] = vlim
    if vlim > 0:
        out["u_peak_pct"] = 100.0 * out["u_peak_mv"] / vlim
        out["u_cruise_pct"] = 100.0 * out["u_cruise_mv"] / vlim
        out["at_limit_pct"] = 100.0 * float(np.mean(u[moving] >= SPEED_AT_LIMIT * vlim))
    return out


# ---- the motion guard ------------------------------------------------------------------------------------------------
# While a tuner test moves the arm (2026-12-01: J5 with KPV 0.05 buzzed 3-4 s in EXEC — 331 mA rms — where the disabled
# hold check had passed it). The joint's motor current is read every RTI tick (4 ms, shared memory). Moving, it carries
# a large SMOOTH part — the effort to accelerate, ~500 mA on J5 — so the measure is the current minus its own 100 ms
# average: the effort nearly cancels, a buzz stays. 100 ms, not less: at 4 ms sampling an oscillation near 250 Hz LOOKS
# slow (J5's ~270 Hz looks like 20 Hz) and a 20 ms average swallowed 76 % of it; 100 ms keeps everything that looks like
# 10 Hz or faster. Blind: an oscillation within ~10 Hz of 250 or 500 Hz looks almost constant at 250 Hz sampling — the
# drive's own record of each motion test (6250 Hz / divider) flags that afterwards. Measured on J5's records resampled to
# 4 ms: normal motion 29-50 mA at most, the KPV 0.05 buzz 756 mA.
GUARD_TICK_S = 0.004
GUARD_AVG_SAMPLES = 25                 # 100 ms at 4 ms
GUARD_WINDOW_S = 0.3                   # the window judged
GUARD_STEP_S = 0.1                     # judged this often
GUARD_MARGIN_MA = 200.0                # a buzz: over HOLD_FACTOR x the joint's quiet level AND this far above it
# 200 mA since 2026-12-02 (was 100; the user's OK): CLEAN fast wrist moves read 104-161 mA (J4 at 75 %, 331 deg/s, 6 and
# 10 V: the hard braking, the 250 Hz setpoint ripple and a ~2 Hz load swing as the wrist turns) and stopped every test,
# while every REAL oscillation caught so far read >= 300 mA (J4 KPV 0.06: 312; J1's faster current loops: 337-549; J5
# KPV 0.05: 331 in EXEC, 756 in its record; J5's hold at 350 Hz: 390). The measure stays the 100 ms average: a local
# quadratic fit follows a fast stop better but drops what LOOKS like 10-20 Hz at 4 ms sampling — J5's real ~270 Hz buzz
# looks like 20 Hz (a 60 ms fit kept 41 % of it) — and J4's fast moves carry real ~20 Hz content anyway: amplitude,
# not frequency, tells them apart. The hold's limit at rest (HOLD_MARGIN_MA, 40 mA) is unchanged.
GUARD_ESCALATE_S = 0.5                 # still buzzing this long after the stop -> the arm is disabled
# A CONTACT stops a test too (2026-12-02, after J2's speed test hit the table): the MOVING joint's external torque
# (the momentum observer's estimate, RTI's tcp['torque_external']) minus its value at rest just before the move, over
# CONTACT_FACTOR x the joint's <collision_torque_nm>, for CONTACT_SUSTAIN samples in a row. 2 x (the user): the safety
# monitor's own CONTACT / COLLISION warnings fired on every clean fast J2 run (braking: J2 up to 5.5 Nm, 1.2 x its
# 4.47 Nm threshold; J1's lag incident 1.9 x), the crash reached 12.1 Nm (2.7 x). Still over the limit
# GUARD_ESCALATE_S after the stop (pushing on whatever it hit) -> the arm is disabled, as for a buzz.
CONTACT_FACTOR = 2.0
CONTACT_SUSTAIN = 3                    # samples (12 ms at 4 ms): one noisy sample is not a contact
CONTACT_BASE_SAMPLES = 25              # the baseline: the mean over 100 ms at rest before the move


def buzz_rms(samples, k=GUARD_AVG_SAMPLES) -> float:
    """The rms of the samples minus their own centred k-sample average (NaN with fewer than k + 10 samples)."""
    x = np.asarray(samples, dtype=np.float64)
    if x.size < k + 10:
        return float("nan")
    avg = np.convolve(x, np.ones(k) / k, mode="valid")
    h = k // 2
    return float(np.std(x[h:h + avg.size] - avg))


def motion_buzz(rms, ref) -> bool:
    """A joint buzzes in motion: buzz_rms over HOLD_FACTOR x its quiet level `ref` AND GUARD_MARGIN_MA above it."""
    return bool(rms == rms and ref == ref and rms > HOLD_FACTOR * ref and rms > ref + GUARD_MARGIN_MA)


class MotionGuard:
    """Watches one joint's motor current while a test moves the arm (see above) — and, given `ext_fn`, its external
    torque (a CONTACT, see above). `read_fn()` -> the current now, mA; `stop_fn()` stops the motion (a second client's
    stop: open to every client while the test's own connection waits for its move); `disable_fn()` disables the arm;
    `still_fn()` -> the joint is commanded still now (its commanded speed 0: a window still all through is judged by
    the hold's limit — a hum while holding, as J5's 44 mA with KPV 0.05; None: always the motion limit). `ext_fn()` ->
    the joint's external torque now, Nm; `ext_limit`: the contact limit, Nm (over the baseline, which baseline() takes
    at rest before the move). poll() samples for one step and judges; start() runs it on a thread until close().
    `tripped`: not None once tripped — the buzz's rms (mA) or the contact's torque (Nm); `kind`: "buzz" / "contact";
    `tripped_limit`: the limit it passed (mA or Nm)."""

    def __init__(self, ref, read_fn, stop_fn, disable_fn=None, sleep=time.sleep, clock=time.monotonic, still_fn=None,
                 ext_fn=None, ext_limit=None):
        self.ref = float(ref)
        self._read, self._stop_fn, self._disable_fn, self._still_fn = read_fn, stop_fn, disable_fn, still_fn
        self._ext_fn = ext_fn
        self.ext_limit = float(ext_limit) if ext_limit is not None else float("nan")
        self.ext_base = 0.0
        self.ext_peak = 0.0                    # the largest |external torque - baseline| seen, Nm
        self._over = 0                         # samples in a row over the contact limit
        self.stills: collections.deque = collections.deque(maxlen=int(round(GUARD_WINDOW_S / GUARD_TICK_S)))
        self.tripped_limit = float("nan")
        self._sleep, self._clock = sleep, clock
        self._n = int(round(GUARD_WINDOW_S / GUARD_TICK_S))
        self.samples: collections.deque = collections.deque(maxlen=self._n)
        self.tripped = None
        self.kind = None
        self.t_trip = None
        self.disabled = False
        self.last = float("nan")
        self._done = threading.Event()
        self._thread = None

    def baseline(self, samples=CONTACT_BASE_SAMPLES) -> float:
        """The external torque at rest, before the move: the mean of `samples` readings GUARD_TICK_S apart (no ext_fn:
        0). -> the baseline, Nm."""
        if self._ext_fn is None:
            return 0.0
        vals = []
        for _ in range(int(samples)):
            vals.append(float(self._ext_fn()))
            self._sleep(GUARD_TICK_S)
        self.ext_base = float(np.mean(vals))
        return self.ext_base

    def limit(self, still=False) -> float:
        """The rms over which a window counts as a buzz: the hold's limit when the joint was still all through it."""
        return max(HOLD_FACTOR * self.ref, self.ref + (HOLD_MARGIN_MA if still else GUARD_MARGIN_MA))

    def _trip(self, value, kind, limit) -> None:
        self.tripped, self.kind, self.t_trip, self.tripped_limit = value, kind, self._clock(), limit
        with contextlib.suppress(Exception):
            self._stop_fn()

    def poll(self, seconds=GUARD_STEP_S) -> float:
        """Sample for `seconds`, then judge: a contact (CONTACT_SUSTAIN samples in a row over the contact limit) or a
        buzz (the last GUARD_WINDOW_S) -> stop_fn() (once); either still there GUARD_ESCALATE_S after that ->
        disable_fn() (once). -> the window's buzz_rms (NaN until the window is full)."""
        t_end = self._clock() + seconds
        contact = False
        while self._clock() < t_end:
            self.samples.append(float(self._read()))
            self.stills.append(bool(self._still_fn()) if self._still_fn is not None else False)
            if self._ext_fn is not None and self.ext_limit == self.ext_limit:
                e = abs(float(self._ext_fn()) - self.ext_base)
                self.ext_peak = max(self.ext_peak, e)
                self._over = self._over + 1 if e > self.ext_limit else 0
                contact = contact or self._over >= CONTACT_SUSTAIN
            self._sleep(GUARD_TICK_S)
        rms = float("nan")
        buzz, still = False, False
        if len(self.samples) >= self._n:
            rms = buzz_rms(self.samples)
            self.last = rms
            still = len(self.stills) >= self._n and all(self.stills)
            buzz = (hold_oscillates if still else motion_buzz)(rms, self.ref)
        if self.tripped is None:
            if contact:
                self._trip(self.ext_peak, "contact", self.ext_limit)
            elif buzz:
                self._trip(rms, "buzz", self.limit(still))
        elif ((contact or buzz) and not self.disabled and self._disable_fn is not None
              and self._clock() - self.t_trip >= GUARD_ESCALATE_S):
            self.disabled = True
            with contextlib.suppress(Exception):
                self._disable_fn()
        return rms

    def what(self) -> str:
        """The trip in words, for the tuner's messages: 'a buzz: ... mA (the limit ...)' or 'a CONTACT: ... Nm ...'."""
        if self.tripped is None:
            return "not tripped"
        if self.kind == "contact":
            return (f"a CONTACT: {self.tripped:.2f} Nm of external torque (the limit {self.tripped_limit:.2f} Nm = "
                    f"{CONTACT_FACTOR:g} x its collision threshold)")
        return f"a buzz: {self.tripped:.0f} mA (the limit {self.tripped_limit:.0f})"

    def start(self) -> None:
        def run():
            while not self._done.is_set():
                try:
                    self.poll()
                except Exception:                              # noqa: BLE001 — the guard never dies of a read
                    self._done.wait(0.05)
        self._thread = threading.Thread(target=run, name="loop-tuner-motion-guard", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._done.set()
        if self._thread is not None:
            self._thread.join(1.0)


# ---- the loops one at a time: step tests in RTI mode (2026-12-02) ----------------------------------------------------
# The user, 2026-12-02: "why didn't [we test] the speed loop's stability in raw speed mode, so no position loop involved?
# ... first tune the raw current loop, then velocity loop and then position loop". A jog runs the drive in POSITION mode
# (KPP in the loop: J4's 20 Hz oscillation at speed was KPP 94 over its speed loop, invisible in slow jogs). These two
# tests take one loop at a time through hard RTI with the RATE LIMITER OFF (the user's choice: the PC's commands reach
# the drives unshaped, a true step; the soft limits, gravity, the first-command check and the 40 ms watchdog still
# apply; rti_connect() switches it on again):
#   SPEED     velocity commands: the drive runs its speed loop alone (no position setpoint). The joint ramps to a base
#             speed (shaped HERE, within STEP_RAMP_SHARE of its <rti_limits>), settles, a true step of +dv, holds, a
#             step back, holds, ramps to 0; every other joint is commanded 0 (its speed loop holds it).
#   POSITION  position commands with NO speed feedforward (no generator with the limiter off): a true step of +dq,
#             held, a step back, held; every other joint holds where it began.
# The drive records the step at ~1 kHz, triggered by the step itself. Step sizes are capped so the loop's first current
# kick (KPV x dv, or KPP x dq x KPV) stays under a share of the drive's current limit, with the LARGEST gain a sweep
# will try: a kick under the motion guard's 200 mA margin is not read as a buzz, a real oscillation (>= 300 mA) is.
RTI_TICK_S = 0.004
STEP_RAMP_SHARE = 0.5             # the speed test's own ramps: at most this share of the joint's RTI accel / jerk limits
SPEED_STEP_SIGNALS = ("velocity_16", "iq", "iq_setpoint")
SPEED_STEP_DIVIDER = 5            # 1250 Hz: 1024 samples = 0.82 s
SPEED_STEP_PRETRIGGER = 125       # 0.1 s before the trigger
SPEED_STEP_TRIGGER_SHARE = 0.6    # the record starts as the speed passes base + this share of dv
SPEED_SETTLE_S = 0.25             # at the base speed before the step
SPEED_HOLD_S = 0.3                # at base + dv, then at base again (both inside the record)
SPEED_REST_S = 0.2                # at rest before and after
SPEED_STEP_PCT = 10.0             # the step, % of the joint's speed limit (then capped by the kick)
SPEED_KICK_SHARE = 0.25           # KPV x dv <= this share of the current limit
POSITION_STEP_SIGNALS = ("position_error", "iq", "velocity_16")
POSITION_STEP_DIVIDER = 7         # 893 Hz: 1024 samples = 1.15 s (not a multiple of 5)
POSITION_STEP_PRETRIGGER = 100
POSITION_HOLD_S = 0.5             # at +dq, then back at the start
POSITION_REST_S = 0.2             # at the start before the step
POSITION_STEP_DEG = 0.5           # the step (then capped by the kick)
POSITION_KICK_SHARE = 0.2         # KPP x dq x KPV <= this share of the current limit
STEP_DRIFT_DEG = 2.0              # another joint further than this from where it began: the run stops
STEP_TRAVEL_MARGIN_DEG = 2.0      # the tested joint's whole travel stays this far inside its soft limits
SPEED_OVERSHOOT_STOP = 50.0       # a sweep ends at a speed step overshooting more than this (%) ...
POSITION_OVERSHOOT_STOP = 30.0    # ... or at a position step overshooting more than this (%)
POSITION_WELL_DAMPED = 10.0       # the KPP to use: the highest whose steps overshoot at most this (%) — damping ~0.6
SWEEP_KEYS = ("KPV", "KIV", "KPP")
SWEEP_MAX_VALUES = 12
STEP_RIPPLE_GROWTH = 2.0          # "still oscillates": the ripple after the step this many times the ripple before it
STEP_MAX_REPEATS = 5              # each value run up to this many times (each leg): the sweep judges the median
POSITION_TRIGGER_SHARE = 0.6      # a position step's record starts as the error passes its trailing level + this x dq
STEP_FIT_WINDOW_S = (0.03, 0.15)  # the second-order fit: from this long before the step's onset to this long after it


def smooth_ramp(v_from, v_to, a_max, j_max, dt=RTI_TICK_S) -> np.ndarray:
    """Speeds every `dt` from v_from to v_to (both ends included) along a raised cosine whose peak acceleration
    (pi/2 x dv / T) and peak jerk (pi^2/2 x dv / T^2) stay within a_max / j_max."""
    dv = abs(float(v_to) - float(v_from))
    if dv == 0.0:
        return np.array([float(v_to)])
    if not (a_max > 0 and j_max > 0):
        raise ValueError("a ramp needs an acceleration and a jerk limit above 0")
    duration = max(math.pi * dv / (2.0 * a_max), math.sqrt(math.pi ** 2 * dv / (2.0 * j_max)), dt)
    n = max(2, int(math.ceil(duration / dt)) + 1)
    s = np.linspace(0.0, 1.0, n)
    return float(v_from) + (float(v_to) - float(v_from)) * 0.5 * (1.0 - np.cos(math.pi * s))


def speed_step_profile(v_base, dv, a_max, j_max, dt=RTI_TICK_S) -> dict:
    """The speed test's command for the tested joint (deg/s, along the way it goes; the caller signs it), one value per
    RTI tick: rest, a smooth ramp to v_base (0: the step starts from rest), settle, a TRUE step to v_base + dv, hold, a
    true step back to v_base, hold, a smooth ramp to 0, rest. a_max / j_max (deg/s^2, deg/s^3) bound the ramps only.
    -> {"v", "t_step" (the step's time from the start, s), "travel_deg", "seconds", "v_base", "dv"}."""
    if not (v_base >= 0.0 and dv > 0.0):
        raise ValueError("a speed step needs a base speed of 0 or more and a step above 0")
    rest = np.zeros(int(round(SPEED_REST_S / dt)))
    up = smooth_ramp(0.0, v_base, a_max, j_max, dt) if v_base > 0 else np.zeros(0)
    settle = np.full(int(round(SPEED_SETTLE_S / dt)), float(v_base))
    high = np.full(int(round(SPEED_HOLD_S / dt)), float(v_base + dv))
    back = np.full(int(round(SPEED_HOLD_S / dt)), float(v_base))
    down = smooth_ramp(v_base, 0.0, a_max, j_max, dt) if v_base > 0 else np.zeros(0)
    v = np.concatenate([rest, up, settle, high, back, down, rest])
    return {"v": v, "t_step": (rest.size + up.size + settle.size) * dt, "travel_deg": float(np.sum(v) * dt),
            "seconds": v.size * dt, "v_base": float(v_base), "dv": float(dv)}


def position_step_profile(dq, v_base=0.0, a_max=None, j_max=None, dt=RTI_TICK_S) -> dict:
    """The position test's command for the tested joint, deg from where it began, one value per tick: rest, a TRUE step
    to +dq held, a true step back held. With `v_base` > 0 (deg/s; a_max / j_max bound its ramps, as the speed test's)
    the whole command also MOVES: a smooth ramp to v_base, a settle, the step and its way back while it moves, a smooth
    ramp to 0 — the joint slides (kinetic friction only: J4's static friction is as large as a 0.5 deg step's first
    kick) and, with no feedforward, trails the command by v / KPP, a constant the analysis measures the step against.
    -> {"q", "t_step", "seconds", "dq", "v_base", "travel_deg"}."""
    if not float(dq) != 0.0:
        raise ValueError("a position step needs a size")
    if not float(v_base) >= 0.0:
        raise ValueError("the base speed is 0 or more")
    n_rest, n_hold = int(round(POSITION_REST_S / dt)), int(round(POSITION_HOLD_S / dt))
    if float(v_base) == 0.0:
        q = np.concatenate([np.zeros(n_rest), np.full(n_hold, float(dq)), np.zeros(n_hold)])
        return {"q": q, "t_step": n_rest * dt, "seconds": q.size * dt, "dq": float(dq), "v_base": 0.0,
                "travel_deg": abs(float(dq))}
    up = smooth_ramp(0.0, v_base, a_max, j_max, dt)
    n_settle = int(round(SPEED_SETTLE_S / dt))
    v = np.concatenate([np.zeros(n_rest), up, np.full(n_settle + 2 * n_hold, float(v_base)),
                        smooth_ramp(v_base, 0.0, a_max, j_max, dt), np.zeros(n_rest)])
    k_step = n_rest + up.size + n_settle
    ramp = np.concatenate([[0.0], np.cumsum(v[:-1]) * dt])
    step = np.zeros(v.size)
    step[k_step:k_step + n_hold] = float(dq)
    q = ramp + step
    return {"q": q, "t_step": k_step * dt, "seconds": q.size * dt, "dq": float(dq), "v_base": float(v_base),
            "travel_deg": float(ramp[-1]) + abs(float(dq))}


def speed_step_cap(kpv_max, ilim_ma, deg_per_tick, share=SPEED_KICK_SHARE) -> float:
    """The largest speed step (joint deg/s) whose first current kick — KPV x dv, dv in motor ticks/s — stays under
    `share` of the current limit at the largest KPV a sweep will try."""
    return float(share) * float(ilim_ma) / float(kpv_max) * float(deg_per_tick)


def position_step_cap(kpp_max, kpv_max, ilim_ma, deg_per_tick, share=POSITION_KICK_SHARE) -> float:
    """The largest position step (joint deg) whose first current kick — KPP x dq x KPV, dq in motor ticks — stays
    under `share` of the current limit at the largest KPP and KPV a sweep will try."""
    return float(share) * float(ilim_ma) / (float(kpp_max) * float(kpv_max)) * float(deg_per_tick)


def parse_sweep(text) -> tuple:
    """"KEY=a,b,c" or "KEY=start:stop:factor" (each value the last x factor, up to stop) -> (KEY, [values]). KEY one of
    SWEEP_KEYS; values above 0, at most SWEEP_MAX_VALUES. ValueError with what is wrong."""
    if "=" not in str(text):
        raise ValueError(f"a sweep is KEY=a,b,c or KEY=start:stop:factor (KEY: {', '.join(SWEEP_KEYS)})")
    key, spec = (s.strip() for s in str(text).split("=", 1))
    key = key.upper()
    if key not in SWEEP_KEYS:
        raise ValueError(f"the sweep's gain is one of {', '.join(SWEEP_KEYS)}, not {key!r}")
    try:
        if ":" in spec:
            a, b, f = (float(x) for x in spec.split(":"))
            if not (a > 0 and b >= a and 1.01 <= f <= 3.0):
                raise ValueError
            values = [a]
            while values[-1] * f <= b * (1 + 1e-9) and len(values) <= SWEEP_MAX_VALUES:
                values.append(values[-1] * f)
        else:
            values = [float(x) for x in spec.split(",") if x.strip()]
    except ValueError:
        raise ValueError(f"{text!r}: KEY=a,b,c or KEY=start:stop:factor (start <= stop, factor 1.01-3)") from None
    if not values or any(not (v > 0 and math.isfinite(v)) for v in values) or len(values) > SWEEP_MAX_VALUES:
        raise ValueError(f"{text!r}: 1 to {SWEEP_MAX_VALUES} values, each above 0")
    return key, values


def step_trigger(level_deg, deg_per_tick, motor_sign, velocity16=False) -> tuple:
    """A step test's trigger on the drive's own signal: ("rising" / "falling", level) as it passes `level_deg` (joint
    deg or deg/s, along the way the joint goes) — in motor ticks, or ticks/s / 16 for velocity_16."""
    raw = abs(float(level_deg)) / float(deg_per_tick) / (16.0 if velocity16 else 1.0)
    raw = max(1, int(round(raw)))
    return ("rising", raw) if motor_sign > 0 else ("falling", -raw)


def run_rti_profile(rti, kind, joint, q0_rad, cmd, abort, check=None, sleep=time.sleep, clock=time.perf_counter,
                    dt=RTI_TICK_S, check_every=25) -> str:
    """Stream one step test's commands through an RTIClient whose control is CLAIMED, one every `dt`, paced on `clock`
    (no drift; a late tick is not made up). `kind` "speed": `cmd` is the tested joint's speed per tick (rad/s, signed),
    every other joint 0; "position": `cmd` is the tested joint's position per tick (rad), every other joint at
    q0_rad, no speed feedforward. Every tick `abort()` True -> rti.stop() (the robot brakes to rest within its limits
    and holds) and "aborted"; every `check_every` ticks `check(k)` (k: the command's index) -> a reason (str) ->
    rti.stop() and that reason.
    Drains the state stream every tick. -> "done", "aborted" or the check's reason."""
    j = int(joint) - 1
    q0 = [float(x) for x in q0_rad]
    out = [0.0] * len(q0) if kind == "speed" else list(q0)
    t_next = clock()
    for k, c in enumerate(cmd):
        if abort():
            rti.stop()
            return "aborted"
        if check is not None and k % int(check_every) == 0:
            why = check(k)
            if why:
                rti.stop()
                return str(why)
        out[j] = float(c)
        if kind == "speed":
            rti.send_joint_velocity(out)
        else:
            rti.send_joint_position(out)
        with contextlib.suppress(Exception):
            rti.read_state()
        t_next += dt
        wait = t_next - clock()
        if wait > 0:
            sleep(wait)
        else:
            t_next = clock()
    return "done"


def second_order_step(t, t0, wn, zeta) -> np.ndarray:
    """The unit step response of a second-order system (natural frequency wn rad/s, damping 0 < zeta < 1) starting at
    t0; 0 before it."""
    x = np.maximum(np.asarray(t, dtype=np.float64) - t0, 0.0)
    rz = math.sqrt(1.0 - zeta * zeta)
    out = 1.0 - np.exp(-zeta * wn * x) / rz * np.sin(wn * rz * x + math.acos(zeta))
    return np.where(x > 0.0, out, 0.0)


def fit_step(t, y, t_on, window=STEP_FIT_WINDOW_S) -> dict:
    """A second-order step fitted to `y` around a step at `t_on` (seconds): base + size x second_order_step(t0, wn,
    zeta), least squares with a robust (soft L1) loss so that a steady ripple on top — the motors' own, at their
    electrical frequency and its harmonics — counts as noise. -> {"wn_hz", "zeta", "t0" (s), "overshoot_pct" (what
    zeta means: 100 exp(-pi zeta / sqrt(1 - zeta^2))), "bandwidth_hz" (the second order's -3 dB), "rms" (what the fit
    leaves), "size"} or {"error": why}. zeta is bounded to 0.05-0.99: a fit at 0.99 means no overshoot."""
    from scipy.optimize import least_squares
    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    sel = (t >= t_on - window[0]) & (t <= t_on + window[1])
    if int(sel.sum()) < 40:
        return {"error": "too few samples around the step"}
    ts, ys = t[sel], y[sel]
    pre = ts < t_on
    post = ts > t_on + 0.6 * window[1]
    if int(pre.sum()) < 5 or int(post.sum()) < 5:
        return {"error": "the step is not inside the record"}
    b0 = float(np.mean(ys[pre]))
    g0 = float(np.mean(ys[post])) - b0
    if g0 == 0.0:
        return {"error": "no step"}

    def resid(p):
        b, g, t0, wn, z = p
        return b + g * second_order_step(ts, t0, wn, z) - ys

    scale = max(float(np.std(ys[pre])), abs(g0) * 0.01, 1e-9)
    best = None
    for wn0 in (2 * math.pi * 10, 2 * math.pi * 30, 2 * math.pi * 80):
        for z0 in (0.3, 0.7):
            try:
                r = least_squares(resid, [b0, g0, t_on, wn0, z0], loss="soft_l1", f_scale=scale,
                                  bounds=([-np.inf, -np.inf, t_on - window[0], 2 * math.pi * 1.0, 0.05],
                                          [np.inf, np.inf, t_on + 0.6 * window[1], 2 * math.pi * 400.0, 0.99]))
            except ValueError:
                continue
            if best is None or r.cost < best.cost:
                best = r
    if best is None:
        return {"error": "the fit did not converge"}
    b, g, t0, wn, z = (float(x) for x in best.x)
    bw = wn * math.sqrt(1 - 2 * z * z + math.sqrt(4 * z ** 4 - 4 * z * z + 2)) / (2 * math.pi)
    return {"wn_hz": wn / (2 * math.pi), "zeta": z, "t0": t0, "size": g, "bandwidth_hz": bw,
            "overshoot_pct": 100.0 * math.exp(-math.pi * z / math.sqrt(1.0 - z * z)),
            "rms": float(np.sqrt(np.mean(resid(best.x) ** 2)))}


def _segment_step(t, y, t_on, t_end, pre_s=0.1) -> dict:
    sel = (t >= t_on - pre_s) & (t <= t_end)
    if int(sel.sum()) < 30:
        return {"error": "the step is not inside the record"}
    out = step_metrics(t[sel], y[sel], t_step=t_on)
    if "error" not in out:
        out["fit"] = fit_step(t[sel], y[sel], t_on, (min(STEP_FIT_WINDOW_S[0], pre_s), min(STEP_FIT_WINDOW_S[1],
                                                                                            t_end - t_on)))
    return out


def midpoint_onset(t, y, pre_end=-0.02, post=(0.03, 0.2), smooth=5, lead_s=0.006):
    """A step's onset from the step itself when no sharp signal shows it: the levels before (t < pre_end) and after
    (`post`, s from the trigger), the first time the response (a `smooth`-sample mean) passes their midpoint, less
    `lead_s` (a second-order loop at ~20-30 Hz is there ~6 ms after its step; fit_step refines it). None when the
    response does not change by 3 x its noise."""
    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    pre = t < pre_end
    hi = (t >= post[0]) & (t <= post[1])
    if int(pre.sum()) < 10 or int(hi.sum()) < 10:
        return None
    b, h = float(np.mean(y[pre])), float(np.mean(y[hi]))
    if abs(h - b) < 3.0 * max(float(np.std(y[pre])), 1e-12):
        return None
    ys = np.convolve(y, np.ones(int(smooth)) / int(smooth), mode="same")
    idx = np.nonzero((np.sign(h - b) * (ys - 0.5 * (b + h)) >= 0.0) & (t > pre_end))[0]
    return float(t[idx[0]] - lead_s) if idx.size else None


def speed_step_metrics(t, speed_dps, iq_ma, iq_set_ma, hold_s=SPEED_HOLD_S) -> dict:
    """A speed step's numbers. The record (seconds from its trigger) holds the step up at its onset — the current
    SETPOINT's jump (the speed loop's output steps by KPV x dv in one sample; utility/loop_analysis.step_onset) — and the
    step back `hold_s` later. -> {"up": step_metrics of the speed over the step up, "down": over the step back (rise_ms,
    overshoot_pct, settle_ms, bandwidth_hz = 0.35 / rise: comparable between runs), "ring_ma" / "band_ma" / "band_hz" /
    "line_ma": the torque current in BAND_HZ over the second half of the high hold (ring_ma = band and 250 Hz line
    together, as the edge test), "speed_sd_dps": the speed's sd there, "t_on"} or {"error": why}."""
    t = np.asarray(t, dtype=np.float64)
    v, iq, iqs = (np.asarray(x, dtype=np.float64) for x in (speed_dps, iq_ma, iq_set_ma))
    if t.size < 64:
        return {"error": "no record"}
    t_on = step_onset(t, iqs, 0.0)
    if t_on is None:
        t_on = step_onset(t, v, 0.0)
    if t_on is None:                      # (J4 at 220 deg/s: a drifting, rippling current setpoint hides the kick)
        t_on = midpoint_onset(t, v)
    if t_on is None:
        return {"error": "no step found in the record (neither the current setpoint nor the speed shows one)"}
    up = _segment_step(t, v, t_on, t_on + hold_s)
    fit = up.get("fit") or {}
    if fit and "error" not in fit and abs(fit["t0"] - t_on) > 0.5 * float(np.median(np.diff(t))):
        t_on = float(fit["t0"])           # the fit's onset: the raw numbers measured from it
        up = _segment_step(t, v, t_on, t_on + hold_s)
    down = _segment_step(t, v, t_on + hold_s, t_on + 2.0 * hold_s)
    dt = float(np.median(np.diff(t)))
    late = (t >= t_on + 0.5 * hold_s) & (t < t_on + hold_s)
    levels = band_levels(iq[late], dt) if int(late.sum()) >= 64 else {"band": float("nan"), "band_hz": float("nan"),
                                                                       "line": float("nan")}
    out = {"t_on": float(t_on), "up": up, "down": down, "band_ma": levels["band"], "band_hz": levels["band_hz"],
           "line_ma": levels["line"], "speed_sd_dps": float(np.std(v[late])) if late.any() else float("nan")}
    out["ring_ma"] = (ring_ma({"iq_band_ma": levels["band"], "iq_line_ma": levels["line"]})
                      if levels["band"] == levels["band"] else float("nan"))
    if "error" in up and "error" in down:
        out["error"] = up["error"]
    return out


def position_step_metrics(t, perr_deg, dq, hold_s=POSITION_HOLD_S) -> dict:
    """A position step's numbers. The record (seconds from its trigger) holds the step at its onset — the position
    error's jump by dq above its level before (the setpoint steps in one sample; on a ramp the joint trails by a
    constant first) — and the step back `hold_s` later. The joint's position, relative to that trailing level, is the
    step (dq while held, else 0) minus the error's change. -> {"up", "down": step_metrics of that position over each
    step (rise_ms, overshoot_pct, settle_ms, bandwidth_hz; + its fit), "ring_hz": the main frequency of what is left
    about the final value over the step up (when it overshoots), "t_on", "trail_deg": the level before} or
    {"error": why}."""
    t = np.asarray(t, dtype=np.float64)
    e = np.asarray(perr_deg, dtype=np.float64)
    dq = float(dq)
    if t.size < 64 or dq == 0.0:
        return {"error": "no record"}
    # the step and the step back: ONE-SAMPLE jumps of +-dq in the error (2026-12-02 on the arm: on a ramp the record
    # can start in the ramp-up, where the error's own transient passes any level; and RTI's packets land +-4 ms
    # around the nominal hold, so the step back is found, not assumed)
    d = np.sign(dq) * np.diff(e)
    k_up = int(np.argmax(d))
    if not d[k_up] >= 0.5 * abs(dq):
        return {"error": "no step found in the record (the position error never jumped by half the step)"}
    t_on = float(t[k_up])
    later = np.arange(d.size) > k_up + int(0.2 * hold_s / max(float(np.median(np.diff(t))), 1e-9))
    k_back = int(np.argmin(np.where(later, d, np.inf))) if later.any() else -1
    t_back = float(t[k_back]) if k_back >= 0 and d[k_back] <= -0.5 * abs(dq) else t_on + hold_s
    before = (t > t_on - 0.06) & (t <= t_on)
    trail = float(np.median(e[before])) if int(before.sum()) >= 5 else 0.0
    e = e - trail
    setpoint = np.where((t > t_on) & (t <= t_back), dq, 0.0)
    y = setpoint - e
    up = _segment_step(t, y, t_on, t_back, pre_s=0.05)
    down = _segment_step(t, y, t_back, t_back + hold_s, pre_s=0.05)
    for st in (up, down):                 # judged by the raw response (see step_overshoot); the fit only for reference
        if "fit" in st:
            st["fit_info"] = st.pop("fit")
    ring = float("nan")
    if "error" not in up and up["overshoot_pct"] >= 3.0:
        sel = (t > t_on) & (t <= t_on + hold_s)
        r = y[sel] - up["final"]
        n = r.size
        if n >= 32:
            dt = float(np.median(np.diff(t)))
            spec = np.abs(np.fft.rfft((r - r.mean()) * np.hanning(n)))
            freq = np.fft.rfftfreq(n, dt)
            ok = freq >= 3.0
            if ok.any():
                ring = float(freq[ok][int(np.argmax(spec[ok]))])
    out = {"t_on": t_on, "t_back": t_back, "up": up, "down": down, "ring_hz": ring, "trail_deg": trail}
    if "error" in up and "error" in down:
        out["error"] = up["error"]
    return out


def step_overshoot(s: dict) -> float:
    """A step's overshoot, %: its second-order fit's (the motors' ripple does not move it) when there is one, else the
    raw peak's (step_metrics) — a POSITION step has no fit (its "fit_info" is for reference: the position is smooth,
    and a position loop over a speed PI is third-order, which a second-order fit misreads)."""
    fit = s.get("fit") or {}
    return float(fit["overshoot_pct"]) if fit and "error" not in fit else float(s["overshoot_pct"])


def step_bandwidth(s: dict) -> float:
    """A step's bandwidth, Hz: its second-order fit's when there is one, else 0.35 / the rise time."""
    fit = s.get("fit") or {}
    return float(fit["bandwidth_hz"]) if fit and "error" not in fit else float(s["bandwidth_hz"])


def sweep_verdict(kind, ms) -> str:
    """Why a sweep ends at one value, judged over EVERY step run at it ("" = it goes on; 2026-12-02: one noisy fit must
    not end a sweep): no numbers in any; the MEDIAN overshoot (step_overshoot: the fit's) of its steps up, or of its
    steps back, over the kind's stop share; most of them still oscillating (step_verdict's rule)."""
    good = [m for m in ms if m and "error" not in m]
    if not good:
        first: dict = next((m for m in ms if m), {}) or {}
        return f"no numbers ({first.get('error', 'no record')})"
    limit = SPEED_OVERSHOOT_STOP if kind == "speed" else POSITION_OVERSHOOT_STOP
    for name in ("up", "down"):
        steps = [m[name] for m in good if m.get(name) and "error" not in m[name]]
        if not steps:
            continue
        over = float(np.median([step_overshoot(st) for st in steps]))
        if over > limit:
            return (f"the step {name} overshoots {over:.0f} % (the limit {limit:g} %)" if len(steps) == 1 else
                    f"the steps {name} overshoot {over:.0f} % (the median of {len(steps)}; the limit {limit:g} %)")
        osc = [st for st in steps if st.get("oscillating")
               and st.get("ripple_rms", math.inf) > STEP_RIPPLE_GROWTH * st.get("noise_rms", 0.0)]
        if 2 * len(osc) > len(steps):
            st = osc[0]
            return (f"the step {name} still oscillates ({st['ripple_pct']:.0f} % of the step, "
                    f"{st.get('ripple_rms', math.inf) / max(st.get('noise_rms', 0.0), 1e-12):.1f} x the ripple before "
                    "it)" if len(steps) == 1 else f"the steps {name} still oscillate ({len(osc)} of {len(steps)})")
    return ""


def sweep_overshoot(ms) -> float:
    """One value's overshoot over all its steps: the median of each way's (step_overshoot), the larger of the two."""
    ways = []
    for name in ("up", "down"):
        vals = [step_overshoot(m[name]) for m in ms if m and "error" not in m and m.get(name)
                and "error" not in m[name]]
        if vals:
            ways.append(float(np.median(vals)))
    return max(ways) if ways else float("nan")


def position_keeps_going(why, over, prev) -> bool:
    """A position sweep's overshoot verdict is let pass while the overshoot is not RISING (2026-12-02: J4's overshoot
    is high at very low KPP too — the speed loop's integral acts as an integral on position — falls, then rises as KPP
    nears the speed loop): `why` an overshoot verdict, `over` this value's sweep_overshoot, `prev` the last value's
    (None: the first). Every other verdict ends the sweep."""
    return "overshoot" in str(why) and (prev is None or not over > prev)


def step_verdict(kind, m: dict) -> str:
    """Why a sweep ends at this run ("" = it goes on): its numbers missing; a step overshooting more than the kind's
    stop share (step_overshoot: the fit's); or still oscillating — step_metrics' oscillating (the ripple after the step
    over 10 % of it) AND that ripple over STEP_RIPPLE_GROWTH x the ripple before the step (on the arm, 2026-12-02: the
    motors' own speed ripple, 2-6 deg/s sd, is there before and after every speed step and is no loop's oscillation)."""
    if not m or "error" in m:
        return f"no numbers ({(m or {}).get('error', 'no record')})"
    limit = SPEED_OVERSHOOT_STOP if kind == "speed" else POSITION_OVERSHOOT_STOP
    for name in ("up", "down"):
        s = m.get(name) or {}
        if "error" in s:
            continue
        over = step_overshoot(s)
        if over > limit:
            return f"the step {name} overshoots {over:.0f} % (the limit {limit:g} %)"
        if s.get("oscillating") and s.get("ripple_rms", math.inf) > STEP_RIPPLE_GROWTH * s.get("noise_rms", 0.0):
            return (f"the step {name} still oscillates ({s['ripple_pct']:.0f} % of the step, "
                    f"{s.get('ripple_rms', math.inf) / max(s.get('noise_rms', 0.0), 1e-12):.1f} x the ripple before it)")
    return ""
