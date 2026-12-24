"""EXEC mode handler (RTI side) — consumes trajectory batches, feeds the controller.

Runs inside the RTI loop (one tick every 4 ms on PAR6) via the mode-dispatch pipeline. It does NOT generate
trajectories (that's the planner thread in command_executor) and it does NOT touch CAN.
Like every handler, ``step()`` returns ``(TickResult, ControlOutput)`` and
``utility/mode_dispatch.py::dispatch_step`` owns commit → FK → motor-space → CAN send.
JogHandler (robotics/jog.py) is the reference pattern.

Data flow:
  planner (command_executor)  --ZMQ PUSH-->  ZMQ_EXEC_TRAJECTORY_SOCKET (we PULL/bind)
  us, on last-chunk done      --ZMQ PUSH-->  ZMQ_EXEC_STATUS_SOCKET (executor PULL/binds)

Per tick:
  1. Flush any pending checkpoint statuses (non-blocking).
  2. Paused (or stopped) at rest: hold in place — see "Controlled pause / stop" below.
  3. Pre-fetch the next batch before the current one runs out (double-buffer, no gap).
  4. Swap to the pre-fetched batch when the current is exhausted; publish checkpoint.
  5. Read this tick's waypoint → ControlOutput(pos, vel, torque_ff + gravity).
  6. If no batch available: hold last position (Speed=0) with gravity feedforward.

At a swap (2026-11-19, review S9):
  - CONTINUITY: a batch whose first sample is farther from the last target than JUMP_MARGIN x the joint's speed limit
    x dt (jump_speed: the robot XML's <joint_velocity_limit>) is never played — the program is dropped, the hold kept,
    and EXEC_DISCONTINUITY raised (take_errors(): RTI's error pass -> ACTIVE_ERROR). A planned path moves at most
    one tick's worth between two samples; a program planned from a stale position jumped there in one tick.
  - UNDERRUN: running out of samples where the path goes on (a chunk that is not its command's last, or a blended
    command's end) holds at the last sample — a dead stop from speed. It is counted (`underruns`) and logged, once
    when it starts and once when motion resumes (it was silent).
  - A STOP never starts a new command: braking may run on through a seam of the path (a chunk, a blend), never
    across a command's end at rest into the next command (a Stop during a "settled" hold started the stopped
    program's next move until 2026-11-19).

Controlled pause / stop (2026-10-13, user's choice: as industrial arms commonly do it). pause() / resume() /
begin_stop() are called from RTI.py's command dispatch ("exec_pause[:<kind>]" / "exec_resume"; "exec_stop:<epoch>
[:<kind>]"; a set_mode:IDLE while EXEC plays — enter_idle_mode(), the stop's fallback — calls begin_stop()), the same
single-threaded pattern as JogHandler.set_jog — no locking.
  - pause() brakes the arm ALONG THE PLANNED PATH with a JERK RAMP (2026-12-11, TODO/smooth_stop_plan.md; the user:
    "stop nice and clean and not jerk around") and holds it there; exec_paused once it is at rest. Two kinds, each
    joint's acceleration and jerk from the robot XML's <stop_limits>: SMOOTH (the normal one; PAR6: a quarter of the
    move jerks) and QUICK (the shortest distance, a ~30 ms ramp) — or since 2026-12-12 a PERCENT between them, 0 =
    smooth .. 100 = quick (the braking's build-up time a / j and the acceleration linear between the two); the
    default is system.xml's <stop_kind>. A pause / stop already braking only gets harder (a higher percent, never
    back). Before 2026-12-11 the braking stepped to full
    deceleration in one tick (the stop acceleration, jerk-limited only by the <joint_jerk_limit> interface guard,
    500 x acceleration): J2's stops in the stretched pose swung J5 holding 0.5 kg (~2.5 Hz, up to 4 deg).
  - resume() speeds it back up along the same path within EXEC's own acceleration and jerk (<exec_limits>), the same
    ramp, and continues from exactly where it stopped.
  - A STOP (exec_stop:<epoch> — the client's stop(), 2026-10-14, user: "stays in EXEC, holding") brakes the same way,
    then drops the program — what it holds and everything on the socket up to the planner's FENCE of that epoch
    (communication/exec_channels.pack_fence; batches carry the epoch they arrived in) — and holds there, still in
    EXEC, exec_stop_seq = the epoch. Braking never runs into a batch from after the fence (a new program).
  - set_mode:IDLE while EXEC moves (enter_idle_mode()) brakes the same way (the default kind), waits for the measured
    arm to come to rest (IDLE is freedrive — a moving arm would coast), then asks for IDLE. A refused batch: smooth.
  - An error the arm brakes for before the hold (utility/error_checks.BRAKE_FIRST_KEYS, 2026-12-12: the software
    E-stop, the executor link lost, a zone, a self-collision, a joint out of range, the tool too fast): brake_for_error()
    brakes the same way at the quick stop, never resumed, and the error pass switches to ACTIVE_ERROR once
    error_braked(). Every other error and the E-stop button stay instant (ACTIVE_ERROR). An error during a pause drops
    the rest by leaving EXEC.
Until 2026-10-13 a pause FROZE the setpoint (the drives stopped the arm as hard as they could) and a stop switched
to IDLE at speed (freedrive: the arm coasted).

How: playback has a RATE r (1 = as planned, 0 = stopped) and a fractional PLAYHEAD between two samples. Each tick
the playhead advances by the new rate r'; the setpoint is the planned path interpolated there, its velocity the
planned velocity w (taken where the old rate would have put the playhead) times r'. r follows a jerk-limited
S-curve to its target (_rate_step): |r'| <= R_a = min over the moving joints of a_j / |w_j|, |r''| <= R_j = min of
j_j / |w_j| (the kind's limits braking, EXEC's resuming), recomputed every tick; the deceleration ramps in, holds,
and ramps out to land at the target with zero rate velocity (an exact two-tick landing at the end). The ramp-out is
planned with the R_j the playhead will MEET on the way, the smallest over the samples it still crosses (_jerk_ahead,
2026-12-23): where the path speeds up R_j falls under the rate, and planned at the tick's own value the rate arrived
still moving and was cut at 0 / 1 (a resume early in a move: up to 11.6 x the jerk limit in one tick). Then the exact
guard: on every joint the commanded velocity changes by at most a * dt per tick, |w * r' - v_last| <= a * dt —
linear in r', one bound per joint (_accel_guard). At r = 1 on a whole sample the tick is the plain sample read,
exactly as before.

The speed override (2026-12-23, TODO/speed_override_plan.md): set_speed_override(f), 0.01 <= f <= 1, is the rate a
program PLAYS at — the same playback rate, with a target between stopped and as planned. Every profile scales in time
alike (speed x s, acceleration x s^2, jerk x s^3), so a program played at rate f is the program planned at f times its
speeds, on the same path. A change of it ramps the rate at EXEC's own acceleration and jerk, both ways; resume()
returns to it; it is kept across programs, pauses, stops and mode changes until it is set again (1.0 at every RTI
start). At 1.0 nothing here differs from before it existed: the plain sample read. A delay()'s rows
(BATCH_FLAG_DWELL) count time and are played one a tick whatever the override (a pause still freezes them).
Two regimes move the rate, a pause / stop (the stop kind's limits) and play (a resume, a change of the override:
EXEC's limits). While the rate still carries motion the OTHER one built, that motion is handled at the higher of the
two limits (_rate_step): at the lower one the rate would run past where the motion being changed was planned to land.
A target that moves closer than the rate can stop (the override changed again mid-ramp) is passed and come back to,
within the same limits — never cut to.

The drives follow a program in PID or in PD (set_control_mode, 2026-12-16, TODO/pd_mode_plan.md section 7; "pid" as
shipped). PD has no integral: a joint rests off its target by friction / stiffness, so "settled" means the arm stands still
there (_is_settled), and PD -> PID holds where the arm IS. Everything else — pause, stop, braking, holds — is the same.

RT rules (see CLAUDE.md): all numpy buffers and the ControlOutput are pre-allocated in
__init__; step() only writes into them. ZMQ receives/sends are non-blocking — the RT
tick never blocks on IPC.
"""

import logging
import math

from collections import deque

import numpy as np
import zmq

from utility.state_machine import RobotMode
from utility.tick_types import CONTROL_MODES, ControlOutput, TickResult
from communication.exec_channels import BATCH_FLAG_BLEND_CONTINUES, BATCH_FLAG_DWELL, fence_epoch, unpack_batch
from config.networking import ZMQ_EXEC_TRAJECTORY_SOCKET, ZMQ_EXEC_STATUS_SOCKET, background_zmq_context
from config.xml_parser.system import STOP_KIND_PERCENT, stop_kind_percent

logger = logging.getLogger("rti.exec")  # docs/logging.md "Logger names"

COMPLETION_COMMANDED = 0
COMPLETION_SETTLED = 1
COMPLETION_STRICT = 2
COMPLETION_POLICIES = {
    "commanded": COMPLETION_COMMANDED,
    "settled": COMPLETION_SETTLED,
    "strict": COMPLETION_STRICT,
}
COMPLETION_POLICY_NAMES = ("commanded", "settled", "strict")


def stop_limits_at(percent, smooth_accel, smooth_jerk, quick_accel, quick_jerk, out=None):
    """A controlled stop's acceleration and jerk per joint at `percent` (0 = smooth .. 100 = quick; 2026-12-12,
    TODO/smooth_stop_plan.md §10, the user: "0-100 %, 0 = smooth"). The time the braking takes to build up, T = a / j,
    and the acceleration go linearly from the smooth stop's to the quick stop's; the jerk is a / T. (Linear in the jerk
    instead, halfway would be almost the quick stop.) 0 and 100 return the given arrays themselves. -> (accel, jerk).
    out: three preallocated arrays (accel, jerk, T) to fill — nothing is allocated then (the EXEC handler's, in the RT
    loop's command drain); None: new arrays (the tools)."""
    if percent == 0.0:
        return smooth_accel, smooth_jerk
    if percent == 100.0:
        return quick_accel, quick_jerk
    if out is None:
        out = (np.empty(len(smooth_accel)), np.empty(len(smooth_accel)), np.empty(len(smooth_accel)))
    acc, jerk, ramp = out
    f = percent / 100.0
    np.divide(quick_accel, quick_jerk, out=ramp)              # quick's T
    np.divide(smooth_accel, smooth_jerk, out=jerk)            # smooth's T (jerk as scratch)
    ramp -= jerk
    ramp *= f
    ramp += jerk                                              # T = Ts + f (Tq - Ts)
    np.subtract(quick_accel, smooth_accel, out=acc)
    acc *= f
    acc += smooth_accel                                       # a = as + f (aq - as)
    np.divide(acc, ramp, out=jerk)                            # j = a / T
    return acc, jerk


class ExecHandler:
    """Consumes ZMQ trajectory batches and produces per-tick joint setpoints."""

    # BUFFER BY SAMPLES, NOT BY BATCHES. This used to hold exactly ONE prefetched batch
    # (`_next`) plus whatever ZMQ had queued, so the runway was measured in BATCHES — and a
    # blended chain is sent as ONE BATCH PER COMMAND. On a G-code stream of short commands
    # (~7 samples each, measured) that made RTI's whole buffer ~10 batches = ~280ms, no
    # matter how much trajectory the planner had actually sent.
    #
    # It stayed hidden while blended motion was slow. The 2026-07-12 arc-length fix made it
    # ~5x faster, which cut the samples-per-command ~5x, which cut RTI's runway ~5x — and the
    # arm stalled mid-stream for 0.20s (hardware, 200-chord run). The speedup did not cause
    # that; it uncovered it.
    #
    # Now we drain the socket until we hold TARGET_BUFFER_SAMPLES of actual motion, so the
    # runway is a TIME, independent of how the planner chose to chunk it. This also makes
    # `exec_samples_remaining` mean what its name says (see _mirror_exec_state) — the planner
    # had been flying on a wall-clock estimate because the published number was structurally
    # tiny for short commands.
    TARGET_BUFFER_SAMPLES = 750        # 3.0s at 4ms — comfortably over the planner's margin
    MAX_PULLS_PER_TICK = 8             # bound the per-tick unpack cost; this is the RT loop
    # Bound how many batches ZMQ buffers ahead of us (each <=256 KB, but a per-command batch
    # on a dense toolpath is only a few hundred bytes). Must be deep enough to hold
    # TARGET_BUFFER_SAMPLES worth of SHORT batches, or we re-create the bug above one layer
    # down — and it must not be so deep that the planner can run far ahead of a stop().
    RECV_HWM = 512
    # Kept for compatibility with anything that reads it; the sample-based target above is
    # what actually drives prefetching now.
    PREFETCH_THRESHOLD = 100
    # Completion policy defaults. At a 1 kHz RTI tick, 500 ticks is 0.5 s.
    DEFAULT_SETTLE_TOLERANCE_RAD = 0.01
    DEFAULT_SETTLE_MAX_TICKS = 500
    # Controlled pause / stop (module docstring). A stop asks for IDLE once the MEASURED arm is at rest — every
    # joint's filtered speed below this — or after
    # STOP_REST_MAX_S at the latest: IDLE is freedrive, where a still-moving arm would coast.
    STOP_REST_SPEED_RAD_S = 0.02
    STOP_REST_MAX_S = 0.5
    # In PD a move has settled once the measured arm stands still (the same speed) for this long: no distance from the
    # target says it, friction leaves a joint up to degrees off. Longer than a slow joint's turning point in a swing.
    PD_STILL_S = 0.1
    # A batch may start at most this many times one tick's travel at the joint's speed limit from the last target
    # (module docstring, "At a swap"). The command check warns at 1.2x the same step and has been quiet at program
    # starts since 2026-10-27: 2x refuses only a real jump.
    JUMP_MARGIN = 2.0
    _VEL_EPS = 1e-9            # rad/s: a joint the path does not move at the new playhead sets no bound on the rate
    _RATE_EPS = 1e-12          # a rate this close to its target is there
    # The speed override (module docstring): the lowest value taken. Below it the arm all but stands still without
    # being paused — that is what pause() is for.
    OVERRIDE_MIN = 0.01
    _BUILT_BRAKE = 1           # who built the rate's motion in its current direction (_rate_step): a pause / stop,
    _BUILT_PLAY = 2            # or a resume / a change of the speed override
    # The landing's look-ahead (_jerk_ahead): the most samples of the plan read ahead of the playhead in one tick (the
    # longest ramp-down of the rate is ~160 ticks: a smooth stop from J1's top speed), and how often the reach is
    # re-sized in a tick when the plan ahead turns out faster than the reach assumed.
    _AHEAD_MAX = 256
    _AHEAD_PASSES = 3

    def __init__(
            self,
            joint_num,
            shared_data=None,
            completion_policy="settled",
            settle_tolerance_rad=DEFAULT_SETTLE_TOLERANCE_RAD,
            settle_max_ticks=DEFAULT_SETTLE_MAX_TICKS,
            *,
            smooth_accel,
            smooth_jerk,
            quick_accel,
            quick_jerk,
            resume_accel,
            resume_jerk,
            stop_kind="smooth",
            jump_speed=None):
        """smooth_accel / smooth_jerk, quick_accel / quick_jerk: how a pause or a stop of each kind brakes, per joint —
        the robot XML's <stop_limits> (rad/s^2, rad/s^3); resume_accel / resume_jerk: EXEC's own acceleration and jerk
        (<exec_limits>), at which a resume speeds back up; stop_kind: the kind a pause / stop that names none brakes
        with (system.xml <stop_kind>: "smooth" / "quick" or a percent 0-100 between them); jump_speed: the joints' speed limits (rad/s, <joint_velocity_limit>) the
        continuity check at a swap measures a batch's start against (None: no check — a test harness)."""
        self.joint_num = joint_num
        self._shared_data = shared_data

        # Controlled pause / stop limits — copies, so nothing outside can change them under the RT loop.
        self._kind_accel = {"smooth": np.array(smooth_accel, dtype=np.float64),
                            "quick": np.array(quick_accel, dtype=np.float64)}
        self._kind_jerk = {"smooth": np.array(smooth_jerk, dtype=np.float64),
                           "quick": np.array(quick_jerk, dtype=np.float64)}
        self._resume_accel = np.array(resume_accel, dtype=np.float64)
        self._resume_jerk = np.array(resume_jerk, dtype=np.float64)
        self._jump_speed = None if jump_speed is None else np.array(jump_speed, dtype=np.float64)
        for name, lim in (("smooth_accel", self._kind_accel["smooth"]), ("smooth_jerk", self._kind_jerk["smooth"]),
                          ("quick_accel", self._kind_accel["quick"]), ("quick_jerk", self._kind_jerk["quick"]),
                          ("resume_accel", self._resume_accel), ("resume_jerk", self._resume_jerk),
                          ("jump_speed", self._jump_speed)):
            if lim is None:
                continue
            if lim.shape != (joint_num,) or not np.all(np.isfinite(lim)) or np.any(lim <= 0.0):
                raise ValueError(f"ExecHandler {name} must be {joint_num} finite values > 0, got {lim!r}")
        try:
            default_percent = stop_kind_percent(stop_kind)
        except ValueError as exc:
            raise ValueError(f"ExecHandler stop_kind: {exc}") from None
        # A reversal (a resume while a pause still brakes, a pause while a resume still speeds up) unwinds the rate's
        # motion the other way at the higher of the two jerks per joint (_rate_step).
        self._unwind_jerk = {k: np.maximum(self._kind_jerk[k], self._resume_jerk) for k in STOP_KIND_PERCENT}
        # ... and, where the rate goes on TOWARD its new target at a speed the other regime built (a resume to a speed
        # override below the rate while a pause still brakes; a pause while a lowered override still slows the rate),
        # within the higher of the two accelerations: the lower one would cut the rate's speed in one tick.
        self._unwind_accel = {k: np.maximum(self._kind_accel[k], self._resume_accel) for k in STOP_KIND_PERCENT}
        # A stop BETWEEN the kinds (2026-12-12, TODO/smooth_stop_plan.md §10): stop_limits_at, filled in place by
        # _set_brake_limits from the kinds' arrays as they are then.
        self._mix_accel = np.zeros(joint_num, dtype=np.float64)
        self._mix_jerk = np.zeros(joint_num, dtype=np.float64)
        self._mix_time = np.zeros(joint_num, dtype=np.float64)
        self._mix_unwind = np.zeros(joint_num, dtype=np.float64)
        self._mix_unwind_accel = np.zeros(joint_num, dtype=np.float64)
        self._mix_out = (self._mix_accel, self._mix_jerk, self._mix_time)      # stop_limits_at fills these
        self._default_kind = default_percent           # a percent: 0 = smooth, 100 = quick
        # The kind the braking in progress (or the next) uses — a percent — and its arrays, never copied in the tick.
        self._brake_kind = default_percent
        self._set_brake_limits(default_percent)
        # The continuity check (S9): the allowed start distance per joint for the dt it was computed for.
        self._jump_tol = np.zeros(joint_num, dtype=np.float64)
        self._jump_dt = 0.0
        self._jump_d = np.zeros(joint_num, dtype=np.float64)
        self._jump_hit = np.zeros(joint_num, dtype=bool)
        self._seam_d = np.zeros(joint_num, dtype=np.float64)     # the ramp's crossing check (_locate)
        self._seam_hit = np.zeros(joint_num, dtype=bool)
        self._errors = ()                  # error keys for RTI's error pass, taken once (take_errors)
        self.underruns = 0                 # trajectory underruns since RTI started (S9)
        self._underrun_ticks = 0           # ticks the current underrun has held (0 = none)

        # Pre-allocated buffers — never reallocated inside step().
        self._target_pos     = np.zeros(joint_num, dtype=np.float64)  # rad
        self._target_vel     = np.zeros(joint_num, dtype=np.float64)  # rad/s
        self._target_acc     = np.zeros(joint_num, dtype=np.float64)  # rad/s^2, derived from velocity setpoint
        self._target_trq_ff  = np.zeros(joint_num, dtype=np.float64)  # Nm (planner feedforward)
        self._trq            = np.zeros(joint_num, dtype=np.float64)  # Nm (ff + gravity, commanded)
        self._vel_zero       = np.zeros(joint_num, dtype=np.float64)  # rad/s, hold velocity
        self._acc_zero       = np.zeros(joint_num, dtype=np.float64)  # rad/s^2, hold acceleration
        self._last_target_pos = np.zeros(joint_num, dtype=np.float64)  # rad, hold position
        self._last_target_vel = np.zeros(joint_num, dtype=np.float64)  # rad/s, for finite-diff acceleration
        self._after_hold = True          # the tick before was a hold (or nothing has played yet): _acc_from_velocity
        self._settle_error   = np.zeros(joint_num, dtype=np.float64)  # rad

        # Reused ControlOutput — fields overwritten each tick (no per-tick alloc).
        self._out = ControlOutput(mode="pid")

        # Batch state (double-buffer for seamless swaps).
        self._current = None   # dict from unpack_batch (holds arrays that keep raw alive)
        self._index = 0
        # A QUEUE of pending batches plus a RUNNING SAMPLE COUNT. The count is maintained
        # incrementally (never re-summed) so step() stays O(1) and allocation-free.
        self._pending = deque()
        self._pending_samples = 0

        # Checkpoint statuses awaiting a successful non-blocking send.
        self._pending_status = []

        # Playback rate and playhead (module docstring). The last OUTPUT sat at playhead (_index - 1) + _frac of
        # the current batch (-1 = the tail below); at r = 1 the fraction stays 0 and this is the plain sample read.
        self._rate = 1.0
        self._rate_target = 1.0            # 0 = pause / stop asked for, 1 = play (resume)
        self._rate_vel = 0.0               # d(rate)/dt, 1/s: the S-curve's state (0 whenever the rate sits at its target)
        self._override = 1.0               # the speed override: the rate a program plays at and a resume returns to
        self._override_pct = 100.0         # ... as the percent shown (rounded: 0.29 x 100 is 28.999999999999996)
        self._rate_built = 0               # _BUILT_* bits: what built the rate's motion since it last stood or turned
        if shared_data is not None:        # readable before EXEC's first tick (step() mirrors them from then on)
            shared_data.rti['exec_speed_override'][0] = 100.0
            shared_data.rti['exec_rate'][0] = 1.0
        self._frac = 0.0
        self._stopping = False             # begin_stop(): brake, then hold (a stop) or IDLE once the arm is at rest
        self._stop_epoch = None            # a STOP's epoch (hold in EXEC); None = the stop ends in IDLE
        self._stop_done = 0                # the epoch of the last completed stop (mirrored: exec_stop_seq)
        self._rx_epoch = 0                 # the last fence received: every batch is tagged with it on arrival
        self._stop_ticks = 0               # ticks since begin_stop() (the log line)
        self._rest_wait = 0                # ticks at r = 0 waiting for the measured arm to come to rest
        self._rest_wait_max = 0            # STOP_REST_MAX_S in ticks (set with the bands, from dt)
        self._idle_asked = False
        self._band_dt = 0.0                # the dt the per-tick values below were computed for
        # The sample before the current batch's first: the previous batch's last (or the hold point) — a playhead
        # between the two interpolates across the seam. Shaped like a batch so _locate() treats it as one.
        self._tail = {'num_points': 1, 'is_last_chunk': False, 'checkpoint_id': '', 'flags': 0,
                      'joint_positions': np.zeros((1, joint_num), dtype=np.float64),
                      'joint_velocities': np.zeros((1, joint_num), dtype=np.float64),
                      'torque_ff': np.zeros((1, joint_num), dtype=np.float64)}
        # Rate solver buffers.
        self._ramp_w = np.zeros(joint_num, dtype=np.float64)        # path velocity at the candidate playhead
        self._ramp_lo = np.zeros(joint_num, dtype=np.float64)
        self._ramp_hi = np.zeros(joint_num, dtype=np.float64)
        self._ramp_t1 = np.zeros(joint_num, dtype=np.float64)
        self._ramp_t2 = np.zeros(joint_num, dtype=np.float64)
        self._ramp_abs = np.zeros(joint_num, dtype=np.float64)
        self._ramp_band = np.zeros(joint_num, dtype=np.float64)     # the acceleration guard's velocity band
        self._ramp_moving = np.zeros(joint_num, dtype=bool)
        self._ramp_p = -1.0                                         # the candidate playhead _ramp_w was read at
        # The landing's look-ahead (_jerk_ahead): |plan velocity| of the samples ahead, their largest per joint.
        self._ahead_abs = np.zeros((self._AHEAD_MAX, joint_num), dtype=np.float64)
        self._ahead_max = np.zeros(joint_num, dtype=np.float64)
        self._ahead_run = np.zeros(joint_num, dtype=np.float64)
        self._ahead_moving = np.zeros(joint_num, dtype=bool)
        self._tick_ok = TickResult()
        self._tick_to_idle = TickResult(pending_mode=RobotMode.IDLE)

        # Completion state. "commanded" completes after the last commanded sample.
        # "settled" and "strict" hold the final target until measured joints are
        # within tolerance or the settle window expires.
        self._completion_policy = COMPLETION_SETTLED
        self._settle_tolerance_rad = float(settle_tolerance_rad)
        self._settle_max_ticks = int(settle_max_ticks)
        self._settling = False
        self._settling_checkpoint_id = ""
        self._settling_policy = COMPLETION_SETTLED
        self._settling_ticks = 0
        self._still_ticks = 0              # PD: ticks in a row the settling arm has stood still
        self.set_completion_policy(completion_policy)

        # ZMQ sockets — bound/connected once for the process lifetime. enter()/exit()
        # only drain and reset local state; they do not open/close sockets (avoids
        # IPC rebind races on every mode transition).
        # Its I/O threads at normal priority off the RT core (config/networking.background_zmq_context).
        ctx = background_zmq_context(zmq.Context.instance())
        self._traj_sock = ctx.socket(zmq.PULL)
        self._traj_sock.setsockopt(zmq.RCVHWM, self.RECV_HWM)
        self._traj_sock.bind(ZMQ_EXEC_TRAJECTORY_SOCKET)

        self._status_sock = ctx.socket(zmq.PUSH)
        self._status_sock.setsockopt(zmq.SNDHWM, 64)
        self._status_sock.setsockopt(zmq.LINGER, 0)
        self._status_sock.connect(ZMQ_EXEC_STATUS_SOCKET)

    # ------------------------------------------------------------------ #
    # Mode handler interface (called by mode_dispatch / RTI.py)
    # ------------------------------------------------------------------ #

    def enter(self, ctx, **kwargs):
        """Reset batch state; drain any stale batches; capture hold position."""
        self._drain_traj_socket()
        self._current = None
        self._pending.clear()
        self._pending_samples = 0
        self._index = 0
        self._pending_status.clear()
        self._reset_playback()
        self._clear_settling()
        self._mirror_exec_state(ctx)
        self._underrun_ticks = 0
        self._last_target_pos[:] = ctx.shared_data.joint['joint_position'][:self.joint_num]
        # ZERO, the speed the hold that follows commands — never the measured speed (2026-12-10). This is the
        # "previous commanded velocity" the next move's first tick differences into its acceleration: seeded with the
        # measured speed (as it was), an arm still moving when EXEC was entered (falling under an undeclared weight
        # right after an enable, or moved by hand) put (0 - that speed) / dt into the inertia feedforward for one
        # tick, however much later the move came — J5 with 0.5 kg: -7197 mA asked, a 0.2-0.3 deg kick.
        self._last_target_vel.fill(0.0)
        self._after_hold = True          # and no difference across the entry itself (_acc_from_velocity)

    def pause(self, kind=None):
        """Brake along the planned path to rest and hold there (exec_paused once at rest); resume() continues. kind:
        "smooth" / "quick" or a percent between them, 0 = smooth .. 100 = quick (None = system.xml's <stop_kind>); a
        ValueError for anything else (config.xml_parser.system.stop_kind_percent)."""
        kind = self._check_kind(kind)
        if not self._stopping:
            self._choose_kind(kind)
            self._rate_target = 0.0

    def resume(self):
        """Speed back up along the same path, from exactly where pause() stopped it, at EXEC's acceleration and jerk,
        to the speed override (1.0 = as planned). Ignored while stopping."""
        if not self._stopping:
            self._rate_target = self._override

    @property
    def speed_override(self):
        """The speed override in force: the rate a program plays at, 0.01 .. 1.0."""
        return self._override

    def set_speed_override(self, fraction):
        """The rate a program plays at from now on, OVERRIDE_MIN (0.01) <= fraction <= 1.0 (1.0 = as planned); a
        ValueError for anything else, and nothing changes. While a program plays, the rate ramps there along the path
        at EXEC's acceleration and jerk (module docstring). During a pause or a stop it is only kept: a resume, or the
        next program, goes to it. Kept until it is set again."""
        try:
            f = float(fraction)
        except (TypeError, ValueError):
            raise ValueError(f"the speed override must be a number, got {fraction!r}") from None
        if not (math.isfinite(f) and self.OVERRIDE_MIN <= f <= 1.0):
            raise ValueError(f"the speed override must be {self.OVERRIDE_MIN:g} to 1 (1 % to 100 %), got {f!r}")
        if f == self._override:
            return
        pct = round(f * 100.0, 9)
        logger.info("speed override %g %% -> %g %%", self._override_pct, pct)
        self._override = f
        self._override_pct = pct
        if self._rate_target != 0.0:           # not pausing / stopping: play goes there
            self._rate_target = f
            if self._current is None:
                # Nothing plays (a hold, a settle): nothing to ramp. Without this a program whose first batch was
                # taken in the very tick the value arrived started at the OLD rate and ramped (test_speed_override B).
                self._rate_at_target()
        if self._shared_data is not None:
            self._shared_data.rti['exec_speed_override'][0] = pct

    def begin_stop(self, epoch=None, kind=None):
        """Brake along the planned path. epoch (a Stop): then drop the program up to that epoch's fence and hold, in
        EXEC. None (set_mode:IDLE): ask for IDLE once the measured arm is at rest (step() returns it) — also when a
        stop is already braking or waiting for its fence (the executor's fallback). kind: "smooth" / "quick" or a
        percent between them, 0 = smooth .. 100 = quick (None = system.xml's <stop_kind>); a ValueError for anything
        else. A stop already braking only ever gets harder (a higher percent, never back)."""
        kind = self._check_kind(kind)
        self._choose_kind(kind)
        if self._stopping:
            if epoch is None:
                self._stop_epoch = None
            elif self._stop_epoch is not None and epoch > self._stop_epoch:
                # A second Stop while one runs (two clients, 2026-10-14: the Blocks server and its runner, 0.5 ms
                # apart): it takes over — its fence comes after the first's, so it covers everything, and the
                # executor waits for ITS epoch (ignored, it fell back to IDLE after 1.5 s).
                self._stop_epoch = int(epoch)
            return
        if epoch is not None and self._current is not None and self._current.get('epoch', 0) >= epoch:
            self._stop_done = max(self._stop_done, int(epoch))    # its program ended already: this one came after it
            return
        self._stopping = True
        self._stop_epoch = None if epoch is None else int(epoch)
        self._rate_target = 0.0
        self._stop_ticks = 0
        self._rest_wait = 0
        self._idle_asked = False

    def brake_for_error(self):
        """An error latched that the arm brakes for before the hold (utility/error_checks.BRAKE_FIRST_KEYS,
        2026-12-12): brake along the planned path at the quick stop (100 %), as a stop — resume() and a pause are
        ignored, a stop already braking turns quick. The error pass switches to ACTIVE_ERROR once error_braked(), before
        the stop could ask for IDLE."""
        self.begin_stop(kind=100.0)

    def error_braked(self):
        """True once nothing moves along the path: the playback rate at rest, or no batch playing (a hold, a settle,
        between two moves — where the next move must not start)."""
        return self._current is None or (self._rate == 0.0 and self._rate_vel == 0.0)

    def set_completion_policy(self, policy):
        """Set final-checkpoint completion behavior: commanded, settled, or strict."""
        if isinstance(policy, str):
            key = policy.strip().lower()
            if key not in COMPLETION_POLICIES:
                raise ValueError(
                    f"unknown EXEC completion policy '{policy}' "
                    f"(expected one of {', '.join(COMPLETION_POLICIES)})")
            self._completion_policy = COMPLETION_POLICIES[key]
            self._mirror_completion_policy()
            return
        policy_idx = int(policy)
        if policy_idx < 0 or policy_idx >= len(COMPLETION_POLICY_NAMES):
            raise ValueError(f"unknown EXEC completion policy index {policy_idx}")
        self._completion_policy = policy_idx
        self._mirror_completion_policy()

    @property
    def control_mode(self):
        """How the drives follow a program: "pid" or "pd"."""
        return self._out.mode

    def set_control_mode(self, mode):
        """"pid" (the drives' position and speed loops with their integral) or "pd" (stiffness and damping, no integral)
        for everything EXEC commands. Only with nothing to play — no move, pause, settle or stop — and "pd" only with
        gravity compensation on; a ValueError with the reason otherwise. PD -> PID: the hold starts again at the MEASURED
        pose. PD rests off its target, and PID would pull that out at full stiffness, through whatever holds the arm off
        it; the executor starts the next move from there too (command_executor._handle_set_exec_control_mode)."""
        if mode not in CONTROL_MODES:
            raise ValueError(f"unknown control mode {mode!r} (expected one of {', '.join(CONTROL_MODES)})")
        if mode == self._out.mode:
            return
        if self._current is not None or self._pending or self._settling or self._stopping:
            raise ValueError("a program is running or paused: change it once its moves are done (wait_idle()) or stopped")
        if mode == "pd" and not self._shared_data.rti['gravity_comp_enabled'][0]:
            raise ValueError("PD needs gravity compensation, which is off: the arm would sag. Switch it on first")
        if mode == "pid":
            self._last_target_pos[:] = self._shared_data.joint['joint_position'][:self.joint_num]
        self._out.mode = mode
        self._shared_data.rti['exec_control_mode'][0] = CONTROL_MODES.index(mode)
        logger.info("programs run in %s control", mode.upper())

    def step(self, ctx):
        # 0. Flush any checkpoint statuses that couldn't send on earlier ticks.
        self._flush_status()

        # Mirror pause state into shared memory every tick (cheap; keeps
        # command_executor's status stream correct even if pause()/resume() raced
        # with a status read). Cheaper than diffing — it's one float64 write.
        self._mirror_exec_state(ctx)

        # 1. A controlled pause / stop / resume runs (rate or target below 1), or the playhead sits between two
        #    samples (a resume ended there): the ramped read below. Paused or stopped AT REST: hold right there —
        #    batch and playhead untouched, so resume() continues seamlessly.
        if self._stopping:
            self._stop_ticks += 1
        # A PAUSE during a settle hold (review S8, 2026-11-20): the settle goes on — nothing moves while settling, the arm
        # holds the final target either way — and the pause holds from the next tick. Checked after it, a pause stopped
        # the settle check, and the move's completion waited for resume(). A STOP still takes the at-rest path below.
        if self._settling and not self._stopping:
            self._rate_at_target()             # nothing moves while settling: no ramp to run
            return TickResult(), self._tick_settling(ctx)
        ramp = self._rate != 1.0 or self._rate_target != 1.0 or self._frac != 0.0 or self._rate_vel != 0.0
        if ramp and self._rate == 0.0 and self._rate_target == 0.0 and self._rate_vel == 0.0:
            return self._tick_at_rest(ctx)

        if self._settling:
            self._rate_at_target()             # nothing moves while settling: no ramp to run
            return TickResult(), self._tick_settling(ctx)

        # 2. PRE-FETCH until we hold TARGET_BUFFER_SAMPLES of motion — a TIME-based runway,
        #    not a batch-count one. Bounded pulls per tick so a burst cannot blow the budget.
        remaining = (self._current['num_points'] - self._index) if self._current else 0
        pulls = 0
        while (remaining + self._pending_samples < self.TARGET_BUFFER_SAMPLES
               and pulls < self.MAX_PULLS_PER_TICK):
            raw = self._recv_nonblocking()
            if raw is None:
                break
            if self._note_fence(raw):
                pulls += 1
                continue
            batch = self._safe_unpack(raw)
            if batch is None:
                break
            batch['epoch'] = self._rx_epoch
            self._pending.append(batch)
            self._pending_samples += batch['num_points']
            pulls += 1

        # 3. SWAP if the current batch is exhausted (or absent). Not while the playhead sits between its last sample
        #    and the next batch's first (a fraction left): the ramped read crosses that seam itself.
        if self._frac == 0.0 and (self._current is None or self._index >= self._current['num_points']):
            held = self._swap(ctx)
            if held is not None:
                return TickResult(), held

        if ramp:
            self._read_ramped(ctx)
            return TickResult(), self._output(ctx)

        # 4. READ this tick's waypoint into pre-allocated buffers.
        i = self._index
        self._target_pos[:]    = self._current['joint_positions'][i]
        self._target_vel[:]    = self._current['joint_velocities'][i]
        self._target_trq_ff[:] = self._current['torque_ff'][i]
        self._acc_from_velocity(ctx.delta_t)
        self._index += 1
        self._last_target_pos[:] = self._target_pos
        self._last_target_vel[:] = self._target_vel
        return TickResult(), self._output(ctx)

    def _swap(self, ctx):
        """Step 3: the current batch is exhausted (or absent) — completion, the next batch (the continuity check, an
        underrun, a stop at a command's end: module docstring "At a swap"). Returns the hold output when nothing plays
        this tick, else None (the new current batch is read)."""
        self._keep_tail()
        if self._current is not None and self._current['is_last_chunk']:
            if self._begin_completion(self._current['checkpoint_id'], self._current.get('flags', 0)):
                self._current = None
                self._rate_at_target()             # holding: no ramp to run
                return self._hold(ctx)
        # The path runs on into the next batch (a chunk, a blend): braking may cross that seam, an underrun is
        # a dead stop there. Not across a command's end at rest.
        seam = self._current is not None and self._path_continues(self._current)
        if self._current is not None and self._underrun_ticks == 0 and seam:
            self._underrun_ticks = -1          # armed: a hold below, before any batch plays, is an underrun
        # Mark the finished batch consumed so its checkpoint can't re-fire on
        # subsequent hold ticks (when no next batch is available).
        self._current = None
        if self._stopping and not seam:
            # A stop never starts the next command (S9): at a command's end the arm is at rest — finish here.
            self._underrun_ticks = 0
            self._rate_target = 0.0
            self._rate_at_target()
            return self._hold(ctx)

        if self._pending and not self._after_stop(self._pending[0]):
            self._current = self._pending.popleft()
            self._pending_samples -= self._current['num_points']
            self._index = 0
        else:
            # Nothing pre-fetched (or only a program from after a stop's fence) — one more try, else hold.
            batch = None if self._pending else self._recv_one()
            if batch is not None and not self._after_stop(batch):
                self._current = batch
                self._index = 0
            else:
                if batch is not None:                # from after the stop's fence: it plays once the stop is done
                    self._pending.append(batch)
                    self._pending_samples += batch['num_points']
                self._rate_at_target()             # holding: no ramp to run
                if self._underrun_ticks:
                    self._underrun_hold(ctx)
                return self._hold(ctx)
        if self._starts_away(self._current, ctx):
            return self._hold(ctx)
        if self._underrun_ticks > 0:
            logger.warning("EXEC trajectory flowing again after a %.0f ms underrun (%d since RTI started)",
                           self._underrun_ticks * ctx.delta_t * 1000.0, self.underruns)
        self._underrun_ticks = 0
        return None

    def _output(self, ctx):
        """The tick's ControlOutput from the _target_* buffers just read."""
        # Commanded torque = planner feedforward + gravity comp (when enabled).
        if bool(ctx.shared_data.rti['gravity_comp_enabled'][0]):
            np.add(self._target_trq_ff,
                   ctx.shared_data.joint['joint_gravity_torque'][:self.joint_num],
                   out=self._trq)
        else:
            self._trq[:] = self._target_trq_ff

        out = self._out
        out.pos_rad = self._target_pos
        out.vel_rad = self._target_vel
        out.acc_rad = self._target_acc
        out.trq_nm  = self._trq
        # Target = raw planner intent (before gravity comp), commanded = what we send.
        out.target_pos_rad = self._target_pos
        out.target_vel_rad = self._target_vel
        out.target_acc_rad = self._target_acc
        out.target_trq_nm  = self._target_trq_ff
        return out

    def exit(self, ctx):
        """Flush remaining batches so a re-entry starts clean. Sockets stay open."""
        self._drain_traj_socket()
        self._current = None
        self._pending.clear()
        self._pending_samples = 0
        self._index = 0
        self._underrun_ticks = 0
        self._reset_playback()
        self._clear_settling()
        self._mirror_exec_state(ctx)

    def take_errors(self):
        """One-shot read of the error keys the handler raised (EXEC_DISCONTINUITY), for RTI.py's error pass;
        () when none."""
        e = self._errors
        if e:
            self._errors = ()
        return e

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #

    def _acc_from_velocity(self, dt):
        """This tick's acceleration (what the inertia feedforward is computed from): the commanded velocity's change
        over the tick — never across a hold tick (2026-12-10). A hold commands zero speed, while _last_target_vel
        still holds whatever was commanded before it; differenced across the hold, the first sample of the next move
        carried that speed / dt for one tick: after EXEC was entered with the arm moving (J5 with 0.5 kg: -7197 mA
        asked, a 0.2-0.3 deg kick), and after an underrun followed by a new program. The first sample after a hold
        takes zero: one tick of a plan's own starting acceleration, nothing a move from rest notices."""
        if self._after_hold:
            self._after_hold = False
            self._target_acc.fill(0.0)
            return
        np.subtract(self._target_vel, self._last_target_vel, out=self._target_acc)
        self._target_acc *= (1.0 / dt) if dt > 0 else 0.0

    def _hold(self, ctx):
        """Hold last target position with Speed=0 and gravity feedforward."""
        self._after_hold = True
        if bool(ctx.shared_data.rti['gravity_comp_enabled'][0]):
            self._trq[:] = ctx.shared_data.joint['joint_gravity_torque'][:self.joint_num]
        else:
            self._trq[:] = 0.0
        out = self._out
        out.pos_rad = self._last_target_pos
        out.vel_rad = self._vel_zero
        out.acc_rad = self._acc_zero
        out.trq_nm  = self._trq
        out.target_pos_rad = self._last_target_pos
        out.target_vel_rad = self._vel_zero
        out.target_acc_rad = self._acc_zero
        out.target_trq_nm  = None
        return out

    # ---- controlled pause / stop (module docstring) ------------------------------------------------------------

    def _reset_playback(self):
        self._rate = self._override            # nothing moves where this runs: the next program starts at the override
        self._rate_target = self._override
        self._rate_vel = 0.0
        self._rate_built = 0
        self._frac = 0.0
        self._stopping = False
        self._stop_epoch = None
        self._stop_ticks = 0
        self._rest_wait = 0
        self._idle_asked = False

    def _rate_at_target(self):
        """The rate jumps to its target: nothing moves where this is called (a hold, a settle, the end of the path)."""
        self._rate = self._rate_target
        self._rate_vel = 0.0
        self._rate_built = 0

    def _check_kind(self, kind):
        """The kind asked for as a percent, 0 = smooth .. 100 = quick (None = system.xml's default), or a ValueError —
        before anything changes."""
        if kind is None:
            return self._default_kind
        return stop_kind_percent(kind)

    def _choose_kind(self, percent):
        """The kind the braking uses from now on (a percent, 0 = smooth .. 100 = quick). A pause / stop already braking
        only gets harder: a softer kind is ignored. 0 and 100 are the robot XML's arrays themselves; a kind between fills
        the _mix_* arrays in place (_set_brake_limits, no allocation): T = a / j and a move linearly from smooth's to
        quick's, j = a / T."""
        braking = self._rate_target == 0.0 and (self._rate > 0.0 or self._rate_vel != 0.0)
        if braking and percent < self._brake_kind:
            return
        self._brake_kind = percent
        self._set_brake_limits(percent)

    def _set_brake_limits(self, percent):
        """Point the braking's acceleration / jerk / unwind jerk at the kind's arrays (see _choose_kind): 0 / 100 the
        robot XML's own, a percent between the _mix_* arrays, filled in place by stop_limits_at."""
        word = "smooth" if percent == 0.0 else "quick" if percent == 100.0 else None
        if word is not None:
            self._brake_accel = self._kind_accel[word]
            self._brake_jerk = self._kind_jerk[word]
            self._brake_unwind = self._unwind_jerk[word]
            self._brake_unwind_accel = self._unwind_accel[word]
            return
        stop_limits_at(percent, self._kind_accel["smooth"], self._kind_jerk["smooth"], self._kind_accel["quick"],
                       self._kind_jerk["quick"], out=self._mix_out)
        np.maximum(self._mix_jerk, self._resume_jerk, out=self._mix_unwind)
        np.maximum(self._mix_accel, self._resume_accel, out=self._mix_unwind_accel)
        self._brake_accel = self._mix_accel
        self._brake_jerk = self._mix_jerk
        self._brake_unwind = self._mix_unwind
        self._brake_unwind_accel = self._mix_unwind_accel

    def _tick_at_rest(self, ctx):
        """Paused or stopped at rest: hold. A stop then drops its program and holds (a Stop), or asks for IDLE once
        the measured arm is at rest too (set_mode:IDLE)."""
        if self._stopping and self._stop_epoch is not None:
            return self._finish_stop(ctx)
        if self._stopping:
            if self._band_dt != ctx.delta_t:
                self._set_bands(ctx.delta_t)
            self._rest_wait += 1
            if self._arm_at_rest(ctx) or self._rest_wait >= self._rest_wait_max:
                if not self._idle_asked:
                    self._idle_asked = True
                    logger.info("stop: braked along the path, at rest %.0f ms after the stop (%s) -> IDLE",
                                self._stop_ticks * ctx.delta_t * 1000.0,
                                "measured still" if self._rest_wait < self._rest_wait_max else
                                "still moving after %.1f s — IDLE anyway" % self.STOP_REST_MAX_S)
                return self._tick_to_idle, self._hold(ctx)
        return self._tick_ok, self._hold(ctx)

    def _arm_at_rest(self, ctx):
        np.abs(ctx.shared_data.joint['joint_speed_filtered'][:self.joint_num], out=self._ramp_abs)
        return float(self._ramp_abs.max()) < self.STOP_REST_SPEED_RAD_S

    def _note_fence(self, raw):
        """True when `raw` was a stop's fence (its epoch noted: every batch after it is tagged with it)."""
        e = fence_epoch(raw)
        if e is None:
            return False
        if e > self._rx_epoch:
            self._rx_epoch = e
        return True

    def _recv_one(self):
        """One more non-blocking try for a batch — a fence noted on the way —, tagged with its epoch; else None."""
        raw = self._recv_nonblocking()
        if raw is None or self._note_fence(raw):
            return None
        batch = self._safe_unpack(raw)
        if batch is not None:
            batch['epoch'] = self._rx_epoch
        return batch

    def _after_stop(self, batch):
        """A batch from after the fence of the stop in progress — a new program, never played while stopping."""
        return self._stop_epoch is not None and batch['epoch'] >= self._stop_epoch

    def _finish_stop(self, ctx):
        """A Stop at rest: drop the stopped program (the batch played, everything queued before the fence), wait for
        the fence if it is not in yet (what arrives before it is the stopped program too), then hold here in EXEC —
        what came after the fence plays next."""
        n = self._stop_epoch
        self._current = None
        self._index = 0
        self._frac = 0.0
        self._clear_settling()
        while self._pending and self._pending[0]['epoch'] < n:
            self._pending_samples -= self._pending.popleft()['num_points']
        pulls = 0
        while self._rx_epoch < n and pulls < self.MAX_PULLS_PER_TICK:
            raw = self._recv_nonblocking()
            if raw is None:
                break
            pulls += 1
            self._note_fence(raw)              # anything else before the fence: the stopped program, dropped
        if self._rx_epoch < n:
            return self._tick_ok, self._hold(ctx)
        self._stop_done = n
        logger.info("stop: braked along the path, at rest %.0f ms after the stop; the program dropped "
                    "(epoch %d), holding here in EXEC", self._stop_ticks * ctx.delta_t * 1000.0, n)
        self._reset_playback()
        self._mirror_exec_state(ctx)
        return self._tick_ok, self._hold(ctx)

    def _set_bands(self, dt):
        """The values that depend on the tick: the wait for the measured arm at rest, the continuity check's distance."""
        self._rest_wait_max = max(1, int(round(self.STOP_REST_MAX_S / dt))) if dt > 0 else 1
        self._band_dt = dt
        self._set_jump_tol(dt)

    @staticmethod
    def _path_continues(batch):
        """The planned path goes on past `batch` without coming to rest: a chunk that is not its command's last, or a
        command blended into the next (BATCH_FLAG_BLEND_CONTINUES)."""
        return (not batch['is_last_chunk']) or bool(batch.get('flags', 0) & BATCH_FLAG_BLEND_CONTINUES)

    def _underrun_hold(self, ctx):
        """Cold path: the path should have gone on and nothing is there — counted and logged once (S9)."""
        if self._underrun_ticks < 0:
            self.underruns += 1
            self._underrun_ticks = 0
            logger.warning("EXEC trajectory underrun: the path goes on but no batch is here — holding at the last "
                           "sample, a dead stop from speed (%d since RTI started; the planner fell behind)",
                           self.underruns)
        self._underrun_ticks += 1

    def _starts_away(self, batch, ctx):
        """True when `batch` starts too far from the last target to be played (S9's continuity check): it, everything
        pending and the playback are dropped, EXEC_DISCONTINUITY is raised, the hold stays. No check without
        jump_speed."""
        if self._jump_speed is None:
            return False
        self._set_jump_tol(ctx.delta_t)
        d = self._jump_d
        np.subtract(batch['joint_positions'][0], self._last_target_pos, out=d)
        np.abs(d, out=d)
        np.greater(d, self._jump_tol, out=self._jump_hit)
        if not self._jump_hit.any():
            return False
        j = int(np.argmax(d - self._jump_tol))              # cold from here
        logger.error("EXEC_DISCONTINUITY: a trajectory batch (checkpoint %r) starts %.2f deg from the last target on "
                     "J%d (at most %.2f deg in one tick) — refused before it moved, the program dropped, holding",
                     batch.get('checkpoint_id', ''), math.degrees(d[j]), j + 1, math.degrees(self._jump_tol[j]))
        self._current = None
        self._index = 0
        self._pending.clear()
        self._pending_samples = 0
        self._underrun_ticks = 0
        self._clear_settling()
        self._rate_at_target()
        self._errors = ("EXEC_DISCONTINUITY",)
        return True

    def _set_jump_tol(self, dt):
        """The continuity check's allowed start distance per joint for `dt` (JUMP_MARGIN x speed limit x dt)."""
        if self._jump_speed is not None and dt != self._jump_dt and dt > 0:
            np.multiply(self._jump_speed, dt * self.JUMP_MARGIN, out=self._jump_tol)
            self._jump_dt = dt

    def _seam_breaks(self, prev, nxt):
        """True when `nxt` does not start where `prev` ends (the continuity check's tolerance): the ramped read
        never crosses that seam — it stops on prev's last sample, and the swap then refuses nxt (_starts_away)."""
        if self._jump_speed is None or self._jump_dt <= 0.0:
            return False
        np.subtract(nxt['joint_positions'][0], prev['joint_positions'][prev['num_points'] - 1], out=self._seam_d)
        np.abs(self._seam_d, out=self._seam_d)
        np.greater(self._seam_d, self._jump_tol, out=self._seam_hit)
        return bool(self._seam_hit.any())

    def _keep_tail(self):
        """The sample before the next batch's first: this batch's last, or (no batch) the hold point at rest."""
        tail = self._tail
        cur = self._current
        if cur is not None:
            n = cur['num_points'] - 1
            tail['joint_positions'][0] = cur['joint_positions'][n]
            tail['joint_velocities'][0] = cur['joint_velocities'][n]
            tail['torque_ff'][0] = cur['torque_ff'][n]
        else:
            tail['joint_positions'][0] = self._last_target_pos
            tail['joint_velocities'][0] = 0.0
            tail['torque_ff'][0] = 0.0

    def _continues(self, batch):
        """Playback runs straight on from `batch` into the next one — exactly when _begin_completion would not hold."""
        if not batch['is_last_chunk'] or not batch['checkpoint_id']:
            return True
        if batch.get('flags', 0) & BATCH_FLAG_BLEND_CONTINUES:
            return True
        return self._completion_policy == COMPLETION_COMMANDED

    def _locate(self, k):
        """The batch and row of playhead sample k: -1 is the tail, past the current batch the pending ones in order
        as far as playback runs on into them. (None, 0) beyond the end of the playable path."""
        if k < 0:
            return self._tail, 0
        b = self._current
        j = 0
        while k >= b['num_points']:
            if (j >= len(self._pending) or not self._continues(b) or self._after_stop(self._pending[j])
                    or self._seam_breaks(b, self._pending[j])):        # S9: never into a batch that jumps
                return None, 0
            k -= b['num_points']
            b = self._pending[j]
            j += 1
        return b, k

    def _path_point(self, p, key, out):
        """out = the planned `key` interpolated at playhead p. Returns the playhead used: p, or the last sample of
        the playable path when p lies beyond it (p is never more than one sample past the last output)."""
        k = math.floor(p)
        b, i = self._locate(k)
        if b is None:                      # past the end of the playable path: stay on its last sample
            k -= 1
            b, i = self._locate(k)
            out[:] = b[key][i]
            return float(k)
        g = p - k
        if g == 0.0:
            out[:] = b[key][i]
            return p
        b2, i2 = self._locate(k + 1)
        if b2 is None:
            out[:] = b[key][i]
            return float(k)
        np.subtract(b2[key][i2], b[key][i], out=out)
        out *= g
        out += b[key][i]
        return p

    def _rate_step(self, rate, dt):
        """The new rate: one tick of a jerk-limited move of the rate to its target (0 = brake; play = the speed override,
        1 unless set_speed_override lowered it), landing there with no acceleration left (module docstring "How"). The
        limits on the rate come from the joints' at the path velocity w (_ramp_w, at the candidate playhead):
        |d rate/dt| <= min over the moving joints of a_j / |w_j|, |d2 rate/dt2| <= min of j_j / |w_j| — so the rate
        change's share of each joint's acceleration and jerk stays within that joint's. Braking: the stop kind's
        <stop_limits>; play (a resume, a change of the override): EXEC's acceleration and jerk; motion of the rate
        that the OTHER of the two built is handled at the higher limits of the two (_rate_built, below). The ramp-down
        onto the target is planned with the jerk bound the playhead will meet on the way (_jerk_ahead: where the path
        speeds up the bound falls), so the rate lands with no speed left. A rate that can no longer stop at a target
        that moved closer — or beyond what the look-ahead reaches: a batch that arrived meanwhile — runs past it and
        comes back (at 0 and 1 it is clamped: it never plays backwards or faster than planned). Then the acceleration
        guard (_accel_guard): where it changes the step, the rate's speed becomes
        the step's own, except that a trimmed step never undoes braking of the rate that was planned.
        No joint moves at the playhead: the rate jumps to the target (nothing moves).
        Updates _rate_vel and _rate_built; scalar arithmetic and preallocated buffers only."""
        target = self._rate_target
        v0 = self._rate_vel
        if target == 0.0:
            acc, jerk = self._brake_accel, self._brake_jerk
            mine = self._BUILT_BRAKE
        else:
            acc, jerk = self._resume_accel, self._resume_jerk
            mine = self._BUILT_PLAY
        # The rate's motion was built by the OTHER regime (a resume while the pause brakes, a pause while the resume
        # speeds up or a lowered override still slows it down, a resume to an override below the rate while the pause
        # brakes): it is handled at the higher of the two jerks. At the lower one the rate could run on past where the
        # motion being changed was planned to land (0 / 1) and be cut there (a jerk spike). With the override at 1.0
        # this is exactly "still running the other way", as before the override existed.
        mixed = v0 != 0.0 and (self._rate_built & ~mine) != 0
        toward = mixed and (target - rate) * v0 > 0.0
        if mixed:
            jerk = self._brake_unwind
            if toward:
                # ... and it runs TOWARD the new target (only with an override below 1): within the higher of the two
                # accelerations too. The lower one alone would cut the rate's speed to its own bound in one tick.
                acc = self._brake_unwind_accel
        np.abs(self._ramp_w, out=self._ramp_abs)
        np.greater(self._ramp_abs, self._VEL_EPS, out=self._ramp_moving)
        if not self._ramp_moving.any():
            self._rate_vel = 0.0
            self._rate_built = 0
            return target
        self._ramp_t1.fill(np.inf)
        np.divide(acc, self._ramp_abs, out=self._ramp_t1, where=self._ramp_moving)
        ra = float(self._ramp_t1.min())
        self._ramp_t1.fill(np.inf)
        np.divide(jerk, self._ramp_abs, out=self._ramp_t1, where=self._ramp_moving)
        rj = float(self._ramp_t1.min())
        # In the direction of the target: E = the rate still to go, u = how fast the rate goes there (1/s).
        e = target - rate
        s = 1.0 if e > 0.0 or (e == 0.0 and self._rate_vel < 0.0) else -1.0
        dist = e if s > 0.0 else -e
        u = s * self._rate_vel
        jd = rj * dt
        lo = u - jd                                   # the jerk limit, both ways
        hi = u + jd
        if hi > ra:                                   # the acceleration limit (binding even against the jerk: it is
            hi = ra                                   # the safety bound, the jerk the comfort one)
        # The jerk bound the ramp-down to the target will MEET, not this tick's: the playhead goes on while the rate
        # ramps down, and where the path speeds up there rj = j / |w| falls under it. Planned at this tick's rj the
        # rate arrived still moving — past an override below 100 % and back, CUT at 0 and 1 (2026-12-23, replayed with
        # PAR6's limits: a raise to 100 % at 19 deg/s on a path gaining 2.8 % in the 20 ticks of the ramp-down arrived
        # at 0.95 / s, a one-tick step of 3.9 % of J1's acceleration limit, 2.4 x its jerk). The ramp-down from u'
        # takes u' / (rj dt) ticks, and the playhead advances by the rate each tick: at most the target rising to
        # it, the target + a third of the way falling to it (the mean of a constant-jerk ramp-down).
        land = rj
        if hi > 0.0:
            land = self._jerk_ahead(jerk, rj, hi, target if s > 0.0 else target + dist / 3.0, dt)
        # The fastest u' from which the rate can still ramp down to zero speed exactly at the target (trapezoidal
        # steps of the rate: the ramp-down from u' covers u'^2 / (2 rj)): u'^2 / (2 rj) + u' dt / 2 <= dist - u dt / 2.
        disc = 0.25 * dt * dt + 2.0 * (dist - 0.5 * u * dt) / land
        un = land * (math.sqrt(disc) - 0.5 * dt) if disc > 0.0 else lo
        if un < lo:
            un = lo
        if un > hi:
            un = hi
        # The landing, exact on the tick grid: the u' from which the NEXT tick, at u'' = 0, ends exactly at the target
        # (dist - (u + u') dt / 2 = u' dt / 2). Taken as soon as it is within the jerk limit both ways — only in the
        # last ticks. Without it the continuous bound above leaves a remainder that the steps never close.
        two = dist / dt - 0.5 * u
        if lo <= two <= hi and -jd <= two <= jd:
            un = two
        left = dist - 0.5 * (u + un) * dt
        if -self._RATE_EPS <= left <= self._RATE_EPS:   # at the target: no rate speed left (the last step's remainder
            self._rate_vel = 0.0                        # is below one tick of the jerk — nothing a joint notices)
            new = target
        else:
            # Short of the target — or PAST it (left < 0): the rate ran toward a target that then moved closer (the
            # override changed again mid-ramp, a resume to an override the pause had not braked down to yet) and cannot
            # stop there within the jerk. It runs past and comes back, within the same limits; cut to the target it
            # was a jerk spike. Past 0 or 1 it is clamped below, as it always was (the only targets before the
            # override existed: there this equals the old "at or past the target = there").
            self._rate_vel = s * un
            new = target - s * left
        if new < 0.0:
            new = 0.0
        elif new > 1.0:
            new = 1.0
        guarded = self._accel_guard(new, acc, dt)
        if guarded != new:
            # The guard changed the step: the rate's speed is what the tick really did (its mean) — unless the guard
            # only made the step SMALLER while the rate's speed was being braked, and the speed planned for the end
            # of the tick is slower still. Then the planned one stays. With the mean there, every tick the guard
            # trimmed (by however little) kept half the braking only: the rate reached its target still moving and
            # was cut there — raising the override back to 100 % on a path that accelerates near its limit: the
            # rate's speed 0.99 / s cut to 0 in one tick, 31 % of the acceleration limit (test_speed_override D,
            # 2026-12-23). A resume and a pause's landing ran through the same lines.
            mean = (guarded - rate) / dt
            planned = self._rate_vel
            if not (planned * mean > 0.0 and abs(planned) < abs(mean) and abs(guarded - rate) < abs(new - rate)):
                self._rate_vel = mean
        if guarded == target:                         # at the target (landed, or clamped there): nothing left to run
            self._rate_vel = 0.0
        self._note_built(v0, mine, mixed, toward)
        return guarded

    def _note_built(self, v0, mine, mixed, toward):
        """_rate_step's last step, a function of its own only to keep _rate_step readable: who built the rate's
        motion in the direction it now runs (_rate_built, what `mixed` reads on the next tick). Nobody at rest; this
        regime (mine) alone once it starts or turns the rate; this regime too where it made the rate faster (its own
        motion, or the other's it carries on toward its target); unchanged where it only slows the rate, or unwinds
        the other regime's motion. v0: the rate's speed before the tick; mixed / toward: as _rate_step found them."""
        v1 = self._rate_vel
        if v1 == 0.0:
            self._rate_built = 0
        elif v0 == 0.0 or (v1 > 0.0) != (v0 > 0.0):
            self._rate_built = mine
        elif abs(v1) > abs(v0) and (toward or not mixed):
            self._rate_built |= mine

    def _jerk_ahead(self, jerk, rj, u_top, mean_rate, dt):
        """The smallest bound on the rate's jerk, min over the joints of jerk_j / |w_j|, over the stretch of the plan
        the playhead crosses while the rate ramps down from the speed u_top (1/s): from the candidate playhead
        (_ramp_p; rj is the bound there) over u_top / (bound x dt) ticks x mean_rate samples a tick, + 2. The reach
        grows when the plan ahead is faster than it assumed (at most _AHEAD_PASSES times, _AHEAD_MAX samples), and
        ends where the playable path ends (_locate: a command's end at rest, a batch not there yet). A joint that
        only starts to move ahead counts. One abs + max per batch crossed, into preallocated buffers."""
        out = rj
        np.copyto(self._ahead_run, self._ramp_abs)
        first = math.floor(self._ramp_p) + 1               # the first sample ahead of the candidate playhead
        done = 0
        for _ in range(self._AHEAD_PASSES):
            want = int(mean_rate * u_top / (out * dt)) + 2
            if want > self._AHEAD_MAX:
                want = self._AHEAD_MAX
            if want <= done:
                break
            while done < want:
                b, i = self._locate(first + done)
                if b is None:                              # the end of the playable path: nothing beyond it to meet
                    want = done
                    break
                m = b['num_points'] - i
                if m > want - done:
                    m = want - done
                seg = self._ahead_abs[:m]
                np.abs(b['joint_velocities'][i:i + m], out=seg)
                seg.max(axis=0, out=self._ahead_max)
                np.maximum(self._ahead_run, self._ahead_max, out=self._ahead_run)
                done += m
            np.greater(self._ahead_run, self._VEL_EPS, out=self._ahead_moving)
            self._ramp_t1.fill(np.inf)
            np.divide(jerk, self._ahead_run, out=self._ramp_t1, where=self._ahead_moving)
            new = float(self._ramp_t1.min())
            if new >= out:
                break
            out = new
        return out

    def _accel_guard(self, new, acc, dt):
        """The acceleration bound, exact: on every joint the velocity sent, w * r', changes by at most band * dt from
        the last one sent, i.e. r' in [(v_last - band dt) / w, (v_last + band dt) / w], band = acc — or the joint's last
        acceleration where that is higher (a resume while a pause still brakes harder than EXEC's acceleration: the
        S-curve brings it down at the jerk limit; cut to acc at once it was a jerk of (a_stop - a_exec) / dt). The rate
        step bounds only the braking's share; this also counts the path's own change of velocity (a stop during the
        plan's own braking). A joint the path does not move there sets no bound; joints whose ranges do not overlap
        leave the rate as it is. Rounding room (1e-10) on acc only: on the last acceleration too, a joint held at the
        bound gained it every tick (1 + 4e-8 of acc after 40 ticks, test_exec_handler N, 2026-12-11)."""
        w = self._ramp_w
        np.multiply(acc, 1.0 + 1e-10, out=self._ramp_band)
        if not self._after_hold:                      # after a hold the last acceleration is a hold's: zero
            np.abs(self._target_acc, out=self._ramp_t1)
            np.maximum(self._ramp_band, self._ramp_t1, out=self._ramp_band)
        self._ramp_band *= dt
        np.subtract(self._last_target_vel, self._ramp_band, out=self._ramp_lo)
        np.add(self._last_target_vel, self._ramp_band, out=self._ramp_hi)
        self._ramp_t1.fill(-np.inf)
        self._ramp_t2.fill(np.inf)
        np.divide(self._ramp_lo, w, out=self._ramp_t1, where=self._ramp_moving)
        np.divide(self._ramp_hi, w, out=self._ramp_t2, where=self._ramp_moving)
        np.minimum(self._ramp_t1, self._ramp_t2, out=self._ramp_lo)
        np.maximum(self._ramp_t1, self._ramp_t2, out=self._ramp_hi)
        lo = float(self._ramp_lo.max())
        hi = float(self._ramp_hi.min())
        if lo > hi:
            return new
        if new < lo:
            return lo
        if new > hi:
            return hi
        return new

    def _read_ramped(self, ctx):
        """This tick's setpoint at the new rate: the playhead advanced by it, the path interpolated there."""
        dt = ctx.delta_t
        if self._band_dt != dt:
            self._set_bands(dt)
        last = (self._index - 1) + self._frac
        rate = self._rate
        # The path velocity where the CURRENT rate would put the playhead; the new rate scales it. That makes the
        # bound exact (the velocity sent is w * r', the very expression bounded) — the path velocity at the new
        # playhead differs from w only by the plan's acceleration over (rate - r') of a sample (< 0.002 rad/s).
        self._ramp_p = self._path_point(last + rate, 'joint_velocities', self._ramp_w)
        new = rate
        if self._rate_target != rate or self._rate_vel != 0.0:
            new = self._rate_step(rate, dt)
        step = new
        if new != 1.0 and self._rate_target != 0.0 and self._current.get('flags', 0) & BATCH_FLAG_DWELL:
            step = 1.0                         # a delay()'s rows count time: the speed override does not stretch them
        p = self._path_point(last + step, 'joint_positions', self._target_pos)
        self._path_point(p, 'torque_ff', self._target_trq_ff)
        np.multiply(self._ramp_w, new, out=self._target_vel)
        self._acc_from_velocity(dt)
        self._last_target_pos[:] = self._target_pos
        self._last_target_vel[:] = self._target_vel
        self._rate = new
        # The playhead into the next batch when it crossed over (_locate only lets it into one that continues).
        n = self._current['num_points']
        while p >= n:
            self._keep_tail()
            cur = self._current
            if cur['is_last_chunk']:
                self._begin_completion(cur['checkpoint_id'], cur.get('flags', 0))   # continues: reported, no hold
            self._current = self._pending.popleft()
            self._pending_samples -= self._current['num_points']
            p -= n
            n = self._current['num_points']
        k = math.floor(p)
        self._index = k + 1
        self._frac = p - k

    def _mirror_exec_state(self, ctx):
        if ctx.shared_data is not None:
            paused = self._rate == 0.0 and self._rate_target == 0.0 and not self._stopping
            ctx.shared_data.rti['exec_paused'][0] = 1.0 if paused else 0.0
            ctx.shared_data.rti['exec_stopping'][0] = 1.0 if self._stopping else 0.0
            ctx.shared_data.rti['exec_stop_seq'][0] = float(self._stop_done)
            ctx.shared_data.rti['exec_settling'][0] = 1.0 if self._settling else 0.0
            ctx.shared_data.rti['exec_completion_policy_idx'][0] = float(self._completion_policy)
            # The speed override asked for (percent) and the rate in force this tick (0 = stopped .. 1 = as planned):
            # they differ while the rate ramps, and during a pause or a stop.
            ctx.shared_data.rti['exec_speed_override'][0] = self._override_pct
            ctx.shared_data.rti['exec_rate'][0] = self._rate
            # Buffered runway (samples not yet consumed in current + prefetched next).
            # The planner reads this for the rolling-buffer deadline cross-check
            # (TODO/blending_design.md §6): when this drops below the planner's
            # safety margin and it's still holding a command's tail back, it must
            # commit the tail now or RTI will run dry and hold (freeze) at the
            # boundary. Written every tick from the RT loop — one float64 store.
            remaining = 0
            if self._current is not None:
                remaining += self._current['num_points'] - self._index
            remaining += self._pending_samples
            ctx.shared_data.rti['exec_samples_remaining'][0] = float(remaining)

    def _mirror_completion_policy(self):
        if self._shared_data is not None:
            self._shared_data.rti['exec_completion_policy_idx'][0] = float(self._completion_policy)

    def _recv_nonblocking(self):
        try:
            return self._traj_sock.recv(flags=zmq.NOBLOCK, copy=True)
        except zmq.Again:
            return None

    def _drain_traj_socket(self):
        while True:
            raw = self._recv_nonblocking()
            if raw is None:
                return
            self._note_fence(raw)              # a stop's fence still counts (its stop may be waiting for it)

    def _safe_unpack(self, raw):
        try:
            batch = unpack_batch(raw)
        except Exception as e:  # malformed batch — drop it, don't crash the RT loop
            logger.error(f"Dropped malformed trajectory batch: {e}")
            return None
        why = self._batch_problem(batch)
        if why is None:
            return batch
        # 2026-11-18 review S3: a batch with no sample, another joint count or a NaN / infinite value raised inside
        # this tick (indexing row 0, a broadcast, int() of NaN in dispatch) and ended RTI. Cold path: refused, its
        # command fails, and the arm brakes along what it plays to rest, then IDLE — the executor ends the program.
        logger.error("refused a trajectory batch (%s): %s — braking to rest", batch.get('checkpoint_id') or "no id", why)
        self._error_checkpoint(batch.get('checkpoint_id') or "", "PLAN_FAIL",
                               f"RTI refused the move's samples: {why}")
        self.begin_stop(None, kind="smooth")       # D2 (TODO/smooth_stop_plan.md): a refused batch brakes smoothly
        return None

    def _batch_problem(self, batch):
        """Why RTI cannot play this batch, or None (once per batch, never per tick)."""
        n, j = int(batch['num_points']), int(batch['joint_num'])
        if n < 1:
            return "it holds no sample"
        if j != self.joint_num:
            return f"it is for {j} joints, not {self.joint_num}"
        for key in ('joint_positions', 'joint_velocities', 'torque_ff'):
            if not np.isfinite(batch[key]).all():
                return f"its {key.replace('joint_', '')} are not all finite"
        return None

    def _begin_completion(self, checkpoint_id, flags=0):
        """Return True if playback should pause for settle checking."""
        if not checkpoint_id:
            return False
        if flags & BATCH_FLAG_BLEND_CONTINUES:
            # A blended successor is already waiting; do not force a settled hold at
            # the corner or the velocity-continuous seam turns into a stop/start.
            self._complete_checkpoint(checkpoint_id)
            return False
        if self._completion_policy == COMPLETION_COMMANDED:
            self._complete_checkpoint(checkpoint_id)
            return False
        self._settling = True
        self._settling_checkpoint_id = checkpoint_id
        self._settling_policy = self._completion_policy
        self._settling_ticks = 0
        self._still_ticks = 0
        return True

    def _tick_settling(self, ctx):
        if self._is_settled(ctx):
            self._complete_checkpoint(self._settling_checkpoint_id)
            self._clear_settling()
            self._mirror_exec_state(ctx)
            return self._hold(ctx)

        self._settling_ticks += 1
        if self._settling_ticks >= self._settle_max_ticks:
            if self._settling_policy == COMPLETION_STRICT:
                self._error_checkpoint(
                    self._settling_checkpoint_id,
                    "SETTLE_TIMEOUT",
                    "EXEC final target did not settle within tolerance")
            else:
                self._complete_checkpoint(self._settling_checkpoint_id)
            self._clear_settling()
            self._mirror_exec_state(ctx)
        return self._hold(ctx)

    def _is_settled(self, ctx):
        """PID: every joint within the tolerance of the target. PD: the arm has stood still for PD_STILL_S — "strict" asks
        for the tolerance in PD too, an accuracy PD does not promise."""
        if self._out.mode == "pd" and self._settling_policy != COMPLETION_STRICT:
            self._still_ticks = self._still_ticks + 1 if self._arm_at_rest(ctx) else 0
            return self._still_ticks * ctx.delta_t >= self.PD_STILL_S
        actual = ctx.shared_data.joint['joint_position'][:self.joint_num]
        np.subtract(actual, self._last_target_pos, out=self._settle_error)
        np.abs(self._settle_error, out=self._settle_error)
        return bool(np.all(self._settle_error <= self._settle_tolerance_rad))

    def _clear_settling(self):
        self._settling = False
        self._settling_checkpoint_id = ""
        self._settling_ticks = 0

    def _complete_checkpoint(self, checkpoint_id):
        if checkpoint_id:
            self._pending_status.append({"checkpoint_id": checkpoint_id, "status": "complete"})
        self._flush_status()

    def _error_checkpoint(self, checkpoint_id, code, message):
        if checkpoint_id:
            self._pending_status.append({
                "checkpoint_id": checkpoint_id,
                "status": "error",
                "code": code,
                "message": message,
            })
        self._flush_status()

    def _flush_status(self):
        """Non-blocking send of pending checkpoint completions. Retries next tick."""
        while self._pending_status:
            status = self._pending_status[0]
            try:
                self._status_sock.send_json(status, flags=zmq.NOBLOCK)
            except zmq.Again:
                break  # executor not draining yet — retry next tick
            self._pending_status.pop(0)
