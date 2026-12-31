"""The Cartesian jog's scout: how far the jog's line is free, and how fast the tool may go along it (2026-12-27,
TODO/continuous_cartesian_jog_plan.md C2).

A joint jog knows where it must stop from a formula (the soft limits along its ray). On a Cartesian line the joints
follow a curve, so "ahead" has to be WALKED: this module walks the line of robotics/cart_jog_path.LineTracker in
small steps, off the real-time tick (the self-collision worker runs it), and gives the jog handler two things:

    the free length   how far along the line the jog may go: up to the first of
                        a soft joint limit                           (WHY_LIMIT)
                        the self-collision jog margin                (WHY_COLLISION, the caller's `blocked`)
                        a place where the tool could only crawl      (WHY_CRAWL: the joints would allow less than
                                                                      the crawl share of the jog's top speed)
                        a place the arm cannot move on from          (WHY_REACH: no solution, or the direction blocked)
                        the end of the table                         (WHY_LENGTH)
                      each found to 1/32 of the grid step by bisection, from the free side. It never decreases.
    the speed table   at every grid step along the line, the highest tool speed from which the jog can still keep
                      every limit AHEAD: the joints' speed limits (the slider's share of them), their acceleration
                      limits, and a stop at the end of the free length. One backward pass over the scanned places
                      (`_brake_pass`), so the handler only reads a number: `table_speed`.

How the walk steps. The grid is LINE_STEP_M of travel or LINE_STEP_RAD of turning. Between two grid places the walk
takes as many steps as it needs for no joint to move more than JOINT_STEP_RAD per step (the spacing of the
self-collision checks, the same as the joint jog's ray scan), so next to a singularity it slows down by itself and
the number of checks is the joints' travel / 0.5 deg, whatever the line. Each step is two tracking steps: one to the
new place, one more there that corrects it and measures what the first left. The bend of the joint path over a step
is the change of per_unit from the last free place (read there exactly, by the next step's first tracking step) to
the new one (read before its correction): within 2 % of a fully converged walk next to a singularity, exact away
from one (measured 2026-12-27).

The limits behind the table, at each place (per_unit = the joints' speed per unit of tool speed there):
    speed          SPEED_SHARE x share x the joints' speed limits / per_unit     (share = the jog's speed slider)
    acceleration   a joint's acceleration is  per_unit' x speed^2 + per_unit x acceleration along the line.
                   ACC_SPLIT of each joint's acceleration limit goes to the first term (a speed limit where the
                   joint path bends), the rest to the second (how hard the jog may brake there).
    the top        share x the jog's top tool speed
Then, backwards from the end (`_brake_pass`): the highest speed from which braking with BRAKE_SHARE of the braking
available gets under everything ahead and comes to rest at the end of the free length. The jog's own ramp may brake
twice as hard, which is its room for following the table.

How the jog reads it (RTI's tick; simulated with the jog's ramp generator on 25 lines of the real arm, at 100 % and
20 % of the slider, 2026-12-27, plan step C3):
    1. Ahead, not at the tool. The jog's ramp is limited in jerk, so it cannot turn its acceleration around at once.
       Read at the tool's own place only, the table was passed by 37 % of the top speed and a line that ends next to
       a singularity was overrun. The speed limit of a tick is the LOWEST table value from the tool's place to where
       it will be once its acceleration has turned into the hardest braking the table asks for:
           table_floor(..., s, s + lead_distance(speed, acceleration, BRAKE_SHARE x the braking it has there,
                                                 jerk, tick))
    2. Never below zero. A jerk-limited ramp generator that finds itself over a falling speed limit brakes as hard
       as it can and, by default, may pass through zero speed to as far as minus the limit: the tool moved BACK for
       a moment at the end of every line that ends at a joint limit (up to 18 mm/s). Its lowest speed has to be set
       to 0 (ruckig: min_velocity = 0). With no jerk limit there is nothing to undershoot and the setting is left.
    With both: the joints stay at or under SPEED_SHARE of the slider's share of their speed limits and under half
    their acceleration limits (81 % with no jerk limit), the tool never passes the table or the end, never moves
    back, and stops at the end of the free length exactly. Jerk-shaped ramps in the table were tried instead of
    (2) and are not needed.

Pure logic: numpy, math and cart_jog_path only. No shared memory, no robot file, no collision model: the robot comes
in through the LineTracker, the limits as arrays, the self-collision test as one function.
"""
from __future__ import annotations

import math

import numpy as np

from robotics.cart_jog_path import path_speed

LINE_STEP_M = 0.0005                  # the grid along a line: 0.5 mm
LINE_STEP_RAD = math.radians(0.25)    # the grid along a turn: 0.25 deg
LINE_TABLE = 2048                     # grid places a line can have: 1.02 m or 512 deg (the shared-memory table's size)
JOINT_STEP_RAD = math.radians(0.5)    # no joint moves more between two checked places (the ray scan's RAY_STEP_RAD)
# Checked places per worker cycle (a bisection may add a few, as in the ray scan). 16 x 0.5 deg per 10 ms = 800 deg/s
# of joint travel: twice what the fastest joint may do in a jog (SPEED_SHARE x 441 deg/s), and 0.8 m/s of line:
# three times the top tool speed. Each costs about 0.4 ms on the Pi (two tracking steps and a collision check).
LINE_BUDGET = 16
END_PARTS = 32                        # an end is found to the grid step / 32 (16 um, 0.008 deg)
SMALLEST_PARTS = 1024                 # a step that keeps failing is halved down to the grid step / 1024, then: an end
RESIDUAL_M = 5e-5                     # a tracking step that leaves more than this is not taken (0.05 mm ...
RESIDUAL_RAD = math.radians(0.05)     # ... 0.05 deg): the step is halved

SPEED_SHARE = 0.9       # of a joint's speed limit: the rest is room for what the tracking step adds
ACC_SPLIT = 0.5         # of a joint's acceleration limit, for the bend of the joint path; the rest for braking
BRAKE_SHARE = 0.5       # of the braking available, in the backward pass: the jog's ramp may brake twice as hard

WHY_NONE, WHY_LIMIT, WHY_COLLISION, WHY_CRAWL, WHY_REACH, WHY_LENGTH = 0, 1, 2, 3, 4, 5
WHY_WORDS = ("still scanning", "a joint limit", "the arm would come too close to itself",
             "the joints would have to move too fast (near a singularity)",
             "the arm cannot move further in this direction", "the longest line one jog can make")
_FREE, _RETRY = -1, -2                # a probe's other answers: free; the step must be smaller


def grid_step(twist):
    """The grid step along a line with this twist (6 numbers: 3 of translation, 3 of rotation), in the line's own
    unit: LINE_STEP_M of travel or LINE_STEP_RAD of turning, the smaller when the twist does both. Infinite for a
    twist of zeros (no line)."""
    travel = math.sqrt(twist[0] * twist[0] + twist[1] * twist[1] + twist[2] * twist[2])
    turn = math.sqrt(twist[3] * twist[3] + twist[4] * twist[4] + twist[5] * twist[5])
    step = math.inf
    if travel > 1e-9:
        step = LINE_STEP_M / travel
    if turn > 1e-9:
        step = min(step, LINE_STEP_RAD / turn)
    return step


def table_speed(table, count, step, s_free, s):
    """The speed limit at `s` along the line from a scout's table: `table[i]` is the limit at i x `step`, `count`
    of them are valid, and the limit is 0 at `s_free` (the end of the free length) and past it. Between two places,
    and from the last one to `s_free`, the SQUARE of the speed is interpolated: exact for a braking curve. No memory
    is created (RTI's tick reads it)."""
    if count < 1 or s >= s_free:
        return 0.0
    if s < 0.0:
        s = 0.0
    last = count - 1
    place = s / step
    i = int(place)
    if i >= last:                                    # past the last grid place: down to 0 at s_free
        span = s_free - last * step
        if span <= 0.0:
            return 0.0
        return table[last] * math.sqrt((s_free - s) / span)
    low, high = table[i], table[i + 1]
    return math.sqrt(max(0.0, low * low + (high * high - low * low) * (place - i)))


def lead_distance(speed, accel_now, brake, jerk, tick):
    """How far ahead of the tool the speed table has to be read (the module's docstring): the distance the tool
    covers while its acceleration turns from `accel_now` (signed, along the line) into the braking `brake` (the
    hardest the table asks for: BRAKE_SHARE x the braking the jog has at this place), at the jog's `jerk`; plus
    two ticks of travel (`tick` in seconds). With no jerk limit (not finite) only the two ticks."""
    ahead = 2.0 * speed * tick
    if speed <= 0.0:
        ahead = 0.0
    turn = accel_now + brake
    if turn > 0.0 and jerk < math.inf:
        turn /= jerk
        covered = speed * turn + 0.5 * accel_now * turn * turn - jerk * turn * turn * turn / 6.0
        if covered > 0.0:
            ahead += covered
    return ahead


def table_floor(table, count, step, s_free, s, s_to):
    """The lowest speed limit from `s` to `s_to` along the line (`table_speed`'s arguments): the jog's speed limit
    of this tick, with `s_to` = `s` + `lead_distance(...)`. No memory is created (RTI's tick reads it)."""
    low = table_speed(table, count, step, s_free, s)
    if s_to <= s or low <= 0.0:
        return low
    i = int(s / step) + 1
    last = int(s_to / step)
    if last > count - 1:
        last = count - 1
    while i <= last:
        if table[i] < low:
            low = table[i]
        i += 1
    end = table_speed(table, count, step, s_free, s_to)
    return end if end < low else low


def line_start(tracker, q0, twist, top_speed, accel, lo, hi, vel, acc, crawl_share, blocked=None):
    """Begin the scan of one jog line. Returns the scan (a dict); advance it with `line_advance`.

    tracker       a cart_jog_path.LineTracker of the scout's OWN robot model (begun here: one scan at a time)
    q0, twist     the joint angles the jog starts from (rad) and its direction in BASE axes (`LineTracker.twist`)
    top_speed     the jog's top speed along the line at 100 % (m/s on a line, rad/s on a turn)
    accel         the jog's acceleration along the line (the same unit per second)
    lo, hi        the soft joint limits (rad). A joint outside one at the start may come back, never go further out
    vel, acc      the joints' speed and acceleration limits (rad/s, rad/s^2)
    crawl_share   the line ends where the joints would allow less than this share of `top_speed`
    blocked       None, or blocked(q) -> {pair: gap}: what stops the jog at the joint angles q ({} = free)

    What the scan holds for its reader: "s_free" (the free length), "done", "why" (a WHY_ number), "joint" (the
    joint at its limit, from 0, or -1), "hit" (blocked()'s answer at the end), "ds" (the grid step), "n" (valid
    places in "table"), "table" (the speed limits, for "share"), "changed_from" (the first place the last
    line_advance changed, or "n" when none). Read the table with `table_floor` (the module's docstring)."""
    joints = len(q0)
    step = grid_step(twist)
    scan = {"tracker": tracker, "ds": step, "top": float(top_speed), "accel": float(accel),
            "lo": lo, "hi": hi, "vel": vel, "acc": acc, "crawl": float(crawl_share) * float(top_speed),
            "blocked": blocked, "s_free": 0.0, "done": False, "why": WHY_NONE, "joint": -1, "hit": {},
            "n": 0, "share": -1.0, "table": np.zeros(LINE_TABLE, dtype=np.float64), "changed_from": 0,
            "q": np.array(q0, dtype=np.float64), "q_try": np.zeros(joints), "q_new": np.zeros(joints),
            "per": np.zeros(joints), "slope": np.zeros(joints), "allow": np.zeros(joints), "new": (0.0, 0.0, 0.0),
            "v_vel": [math.inf] * LINE_TABLE, "v_curv": [math.inf] * LINE_TABLE, "a_path": [math.inf] * LINE_TABLE,
            "pend": [math.inf, math.inf, math.inf], "cut": math.inf, "dirty": 0, "stale": True}
    if not math.isfinite(step) or not top_speed > 0.0 or not accel > 0.0:
        scan["done"], scan["why"] = True, WHY_REACH           # no line, or a jog with no speed: nothing to scan
        return scan
    tracker.start(scan["q"], twist, "base")
    if not tracker.step(scan["q"], 0.0, scan["q_new"]):       # at the start: only to read the joints' speeds there
        scan["done"], scan["why"] = True, WHY_REACH
        return scan
    scan["per"][:] = tracker.per_unit
    allow = scan["allow"]
    for j in range(joints):                                    # how far outside its range each joint starts
        allow[j] = max(scan["q"][j] - hi[j], lo[j] - scan["q"][j], 0.0)
    speed = tracker.speed_limit(vel)
    if speed < scan["crawl"]:
        scan["done"], scan["why"] = True, (WHY_REACH if speed == 0.0 else WHY_CRAWL)
        return scan
    scan["v_vel"][0], scan["a_path"][0], scan["n"] = speed, path_speed(tracker.per_unit, acc), 1
    return scan


def _probe(scan, s_to):
    """Try the place `s_to` from the last free place. Returns (answer, joint): _FREE (the joint angles are in
    scan["q_new"], their values in scan["new"]), _RETRY (the step must be smaller), or the WHY_ that blocks it."""
    tracker = scan["tracker"]
    q, q_try, q_new = scan["q"], scan["q_try"], scan["q_new"]
    if not tracker.step(q, s_to, q_try):
        return _RETRY, -1
    # This first step read the joints' speeds AT the last free place's joint angles. _commit kept the ones of the
    # step before the correction, a little behind: a slope between two readings that are behind by different
    # amounts is 10-20 % off when the step size changes (measured 2026-12-27, while an end is being bisected).
    scan["per"][:] = tracker.per_unit
    if not tracker.step(q_try, s_to, q_new):
        return _RETRY, -1
    if tracker.residual_m > RESIDUAL_M or tracker.residual_rad > RESIDUAL_RAD:
        return _RETRY, -1
    lo, hi, allow = scan["lo"], scan["hi"], scan["allow"]
    out_joint = -1
    for j in range(len(q)):
        if abs(q_new[j] - q[j]) > 2.0 * JOINT_STEP_RAD:        # further than one check may cover
            return _RETRY, -1
        if out_joint < 0 and max(q_new[j] - hi[j], lo[j] - q_new[j], 0.0) > allow[j] + 1e-12:
            out_joint = j
    speed = tracker.speed_limit(scan["vel"])
    slope = scan["slope"]
    np.subtract(tracker.per_unit, scan["per"], out=slope)
    slope /= s_to - scan["s_free"]
    bend = math.sqrt(ACC_SPLIT * path_speed(slope, scan["acc"]))
    if speed == 0.0:
        return WHY_REACH, -1
    if speed < scan["crawl"] or bend < scan["crawl"]:
        return WHY_CRAWL, -1
    if out_joint >= 0:
        return WHY_LIMIT, out_joint
    if scan["blocked"] is not None:
        hit = scan["blocked"](q_new)
        if hit:
            scan["hit"] = hit
            return WHY_COLLISION, -1
    scan["new"] = (speed, bend, path_speed(tracker.per_unit, scan["acc"]))
    return _FREE, -1


def _commit(scan, s_to, on_grid):
    """Take the place the last _probe found free: the new last free place, and its values into the grid."""
    speed, bend, brake = scan["new"]
    q, q_new, lo, hi, allow = scan["q"], scan["q_new"], scan["lo"], scan["hi"], scan["allow"]
    q[:] = q_new
    scan["per"][:] = scan["tracker"].per_unit
    for j in range(len(q)):                                    # a joint that came back in may not go out again
        over = max(q[j] - hi[j], lo[j] - q[j], 0.0)
        if over < allow[j]:
            allow[j] = over
    scan["s_free"] = s_to
    n = scan["n"]
    v_vel, v_curv, a_path, pend = scan["v_vel"], scan["v_curv"], scan["a_path"], scan["pend"]
    before = n - 1                                             # the grid place at or before the segment just walked
    v_curv[before] = min(v_curv[before], bend)                 # the bend belongs to the segment: both its ends
    if on_grid:
        v_vel[n], v_curv[n], a_path[n] = min(pend[0], speed), min(pend[1], bend), min(pend[2], brake)
        pend[0] = pend[1] = pend[2] = math.inf
        scan["n"] = n + 1
    else:                                                      # between two grid places: it counts for both
        v_vel[before], a_path[before] = min(v_vel[before], speed), min(a_path[before], brake)
        pend[0], pend[1], pend[2] = min(pend[0], speed), min(pend[1], bend), min(pend[2], brake)
    scan["stale"] = True                                       # (scan["dirty"] is already at or before `before`)


def _brake_pass(scan, share):
    """The speed table for `share` of the jog's speed, from the end of the free length backwards (the module's
    docstring). Stops where nothing changes any more; scan["changed_from"] = the first place it changed."""
    n, step, table = scan["n"], scan["ds"], scan["table"]
    whole = share != scan["share"]
    scan["share"], scan["stale"] = share, False
    if n < 1:
        scan["changed_from"], scan["dirty"] = 0, 0
        return
    v_vel, v_curv, a_path = scan["v_vel"], scan["v_curv"], scan["a_path"]
    top, accel, dirty = share * scan["top"], scan["accel"], scan["dirty"]
    i = n - 1
    ahead, gap = 0.0, max(0.0, scan["s_free"] - i * step)      # the speed at the next place on, and how far it is
    while True:
        brake = BRAKE_SHARE * min(accel, ACC_SPLIT * a_path[i])
        value = min(top, share * SPEED_SHARE * v_vel[i], v_curv[i], math.sqrt(ahead * ahead + 2.0 * brake * gap))
        old = table[i]
        table[i] = value
        if i == 0 or (not whole and i <= dirty and value == old):
            break
        ahead, gap = value, step
        i -= 1
    scan["changed_from"], scan["dirty"] = i, n - 1


def line_advance(scan, share, budget=LINE_BUDGET):
    """Extend the scan by about `budget` checked places (the bisection of an end may add a few) and bring the speed
    table up to date for `share`: the jog's speed slider, 0-1 (the joints get that share of their speed limits; the
    table is made again when it changes). The free length never decreases; reaching an end sets "done" and "why"."""
    share = min(max(float(share), 0.0), 1.0) if math.isfinite(share) else 0.0
    step, per = scan["ds"], scan["per"]
    probes = 0
    while probes < budget and not scan["done"]:
        n, s = scan["n"], scan["s_free"]
        if n >= LINE_TABLE:
            scan["done"], scan["why"], scan["stale"] = True, WHY_LENGTH, True
            break
        fastest = 0.0
        for j in range(len(per)):
            if abs(per[j]) > fastest:
                fastest = abs(per[j])
        reach = min(JOINT_STEP_RAD / fastest if fastest > 1e-12 else math.inf, scan["cut"])
        on_grid = s + reach >= n * step
        s_to = n * step if on_grid else s + reach
        probes += 1
        answer, joint = _probe(scan, s_to)
        if answer == _FREE:
            _commit(scan, s_to, on_grid)
            scan["cut"] = math.inf
            continue
        if answer == _RETRY:
            if s_to - s > step / SMALLEST_PARTS:
                scan["cut"] = 0.5 * (s_to - s)
                continue
            scan["done"], scan["why"], scan["stale"] = True, WHY_REACH, True
            break
        low, high = s, s_to                                    # an end between them: find it from the free side
        while high - low > step / END_PARTS:
            middle = 0.5 * (low + high)
            probes += 1
            found, found_joint = _probe(scan, middle)
            if found == _FREE:
                _commit(scan, middle, False)
                low = middle
            else:
                high = middle
                if found != _RETRY:
                    answer, joint = found, found_joint
        scan["done"], scan["why"], scan["joint"], scan["stale"] = True, answer, joint, True
        if answer != WHY_COLLISION:
            scan["hit"] = {}                                   # a pair seen further on is not what ends the line
    if scan["stale"] or share != scan["share"]:
        _brake_pass(scan, share)
    else:
        scan["changed_from"] = scan["n"]
