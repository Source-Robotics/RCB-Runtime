"""JOG mode handler — joint jogging along a direction in joint space, with PLANNED, exact stops at every limit.

All internal state (position, velocity, limits, acceleration) is in joint space:
  position  — radians
  velocity  — rad/s
  limits    — radians

Motor-space conversion (ticks, ticks/s) and CAN sends happen inside dispatch
(utility/mode_dispatch.py::_to_motor_space + _send), not here. This handler
returns a ControlOutput describing the joint-space setpoint; dispatch owns
the rest of the pipeline.

set_jog() / stop_jog() are called from RTI.py's ZMQ command handler and write
into plain Python attributes — no shared memory, no locking needed since RTI.py
is single-threaded on the command-handling path.

HOW A JOG MOVES (2026-10-07; TODO/self_collision_plan.md S3e, docs/self_collision.md). A jog is a DIRECTION in joint
space — a unit vector; today's buttons and joysticks set one joint (set_jog), set_jog_vector() takes any mix of joints
(multi-joint / joystick jogging, the user's requirement) — and a speed along it. It moves along the ray
ref + s * direction (ref = the commanded pose when the jog session began) and BRAKES along the same ray, all moving
joints together, so where it can stop is always on that line. The motion along the ray is one-dimensional and
planned by Ruckig every tick (the jog's own acceleration and jerk, the speed slider as the speed): cruise, and brake
so as to ARRIVE at the nearer limit with zero speed —
  * the soft joint limits along the ray (exact, computed here once per session), and
  * the self-collision limit along the ray: the collision worker scans the same ray and publishes how far it is free
    (rti['sc_ray_free'] for rti['sc_ray_session'] — a verified frontier, then the exact entry into the jog margin by
    bisection). Until the worker has answered for THIS session the free length is 0: the jog waits (~10-20 ms).
So a jog comes to rest AT the limit at any speed and acceleration — the user's rule ("the stops and distance need
to be consistent and respected"). Before this, limit stops were TRIGGERED (stop now, then the fixed ramp) and the
rest point depended on the speed: soft limits early by up to half the stopping distance, self-collision 5-22 mm.
A new direction waits until the previous motion has braked to rest, then starts a new session from where it stopped.

A SPEED LOWERED WHILE THE JOG MOVES (2026-12-28) is a slow-down that lands ON the new speed (_ramp). Given only a
lower speed limit, a jerk-limited Ruckig brakes as hard as it can until it is under the limit and only then lets
its braking go: the speed dipped under the new one by up to accel^2 / (2 jerk) and came back (J1 at 180 deg/s
lowered to 20 %: -18.5 deg/s for a moment, BACKWARDS). The plan to the limit still decides whenever the limit
itself asks for more braking, so the stop stays where it was planned.

A CARTESIAN JOG (2026-12-27; TODO/continuous_cartesian_jog_plan.md C3). set_jog_cartesian() moves the TOOL along a
straight line, or turns it about its centre point, in the base's axes or the tool's own. The session is the same
idea with a line in place of the ray: s is the distance (m) or the angle (rad) along the line, Ruckig plans it, and
ONE tracking step a tick (robotics/cart_jog_path.LineTracker) turns it into joint angles. The joints follow a curve
there, so nothing "ahead" is a formula: the collision worker walks the line (robotics/cart_jog_scout.py) and
publishes how far it is free (up to a soft joint limit, the jog margin, or a place near a singularity where the tool
could only crawl) and a table of speed limits along it. Each tick the jog's speed limit is that table read AHEAD of
the tool, its acceleration is what the joints leave for braking where the tool is, and its ramp may not go below
zero speed (cart_jog_scout's docstring, "How the jog reads it": the three were found by simulation). So it comes to
rest AT the end of the free length, as a joint jog does at its limit, and the tool never moves back.
The slider lowered while the tool moves: the worker's table is for the share the jog ASKS for
(rti['jog_line_setup'][2]), and the jog asks for a lower one only once the tool has slowed down to it; a table made
again under a moving tool would be a step down in its speed limit. Until then the tool slows to the old table scaled
by new / old, which the new share's table allows at least (_step_line). On a stretch where that scaled table keeps
falling the tool follows it from just above and the worker is told later, when it is within _LANDED of it.
"""

import logging
import math

import numpy as np
from ruckig import ControlInterface, InputParameter, OutputParameter, Result, Ruckig

from robotics.cart_jog_path import AXES, FRAMES, axis_twist, path_speed
from robotics.cart_jog_scout import ACC_SPLIT, BRAKE_SHARE, WHY_COLLISION, WHY_WORDS, lead_distance, table_floor
from utility.activity_log import get_rti_activity_logger, log_activity
from utility.tick_types import ControlOutput, TickResult

_PROFILE_TO_IDX = {"trapezoidal": 0, "scurve": 1}   # trapezoidal = Ruckig with unlimited jerk
_CONTROL_TO_IDX = {"pid": 0, "pd": 1}
_REST = 1e-9            # rad/s along the ray: at rest
_ARRIVED = 1e-6         # rad along the ray: at the planned limit
_SAME_SPEED = 1e-6      # relative: two speeds this close count as equal (JogHandler._replan_to)
_CLEAR = 1e-5           # relative: a speed limit this far over the speed a ramp ends at is one Ruckig never brakes for
_LANDED = 1e-3          # relative: a slow-down this close to its speed has landed (a line's worker is told the new share)


def ray_soft_free(ref, direction, lo, hi):
    """rad: the path length from `ref` along the unit joint-space `direction` to the first soft limit (inf when no
    moving joint has one). A joint already outside its range gives 0 for a direction that takes it further out and a
    positive length for one that brings it back — never further out (the rule every motion source follows)."""
    s = math.inf
    for j in range(len(direction)):
        dj = direction[j]
        if dj > 1e-12 and hi is not None:
            s = min(s, (hi[j] - ref[j]) / dj)
        elif dj < -1e-12 and lo is not None:
            s = min(s, (lo[j] - ref[j]) / dj)
    return max(0.0, s)


def ray_limits(direction, vmax, amax, jmax):
    """(vel, accel, jerk) along the ray: every moving joint within its own limit (|dq_j/dt| = |ds/dt| * |d_j|)."""
    v = a = j = math.inf
    for k in range(len(direction)):
        dk = abs(direction[k])
        if dk > 1e-12:
            v, a, j = min(v, vmax[k] / dk), min(a, amax[k] / dk), min(j, jmax[k] / dk)
    return v, a, j


class JogHandler:

    def __init__(self, joint_num: int, max_vel_rad, delta_t: float,
                 limit_neg=None, limit_pos=None,
                 accel_time: float = 0.55, accel_limit=None,
                 profile: str = "scurve",
                 jerk_factor: float = 3.0,
                 control_mode: str = "pid",
                 speed_pct: float = 0.20,
                 shared_data=None,
                 self_collision: bool = False,
                 line_tracker=None, tool_speed: float = 0.0, tool_turn_speed: float = 0.0):
        """
        Args:
            joint_num:     Number of arm joints.
            max_vel_rad:   Per-joint velocity limits in rad/s (from XML joint_velocity_limit).
            delta_t:       RT loop period in seconds.
            limit_neg:     Per-joint negative soft limits in radians.
            limit_pos:     Per-joint positive soft limits in radians.
            accel_time:    Time (s) to ramp from 0 to full speed.
            profile:       'trapezoidal' or 'scurve' (jerk-limited) motion along the ray.
            jerk_factor:   jerk = accel * factor (S-curve only).
            control_mode:  'pid' (Send_data_pack_1) or 'pd' (Send_data_pack_PD).
            speed_pct:     Initial slider value 0.0–1.0 (no effect until set_jog).
            shared_data:   Optional reference to data.shared_data module. When
                           provided, the handler mirrors its config to
                           shared_data.rti[] so new GUI tabs see live values,
                           and publishes the jog session for the collision worker.
            self_collision: True when <self_collision><enabled> is on: the worker's free length along the ray
                           limits the jog (and no answer yet = wait). False: soft limits only.
            line_tracker:  A robotics.cart_jog_path.LineTracker on RTI's own robot model, for the Cartesian jog
                           (set_jog_cartesian). None: this robot has no Cartesian jog.
            tool_speed:    The Cartesian jog's top tool speed along a line, m/s (the robot XML's <jog_tool_limits>).
                           0: no jog along a line.
            tool_turn_speed: Its top turning speed about the tool's centre point, rad/s. 0: no turning jog.

        Defaults match the <jog_defaults> example in config/system.xml. RTI.py
        seeds the real defaults from system.xml at startup.
        """
        self.joint_num   = joint_num
        self._delta_t    = delta_t
        self._shared_data = shared_data
        self._sc_enabled = bool(self_collision) and shared_data is not None

        self._max_vel_rad = np.asarray(max_vel_rad, dtype=np.float64)
        # The PHYSICAL ceiling from the robot XML (<joint_acceleration_limit>). accel_time is
        # an operator PREFERENCE — a GUI slider — and preferences live inside limits, they do
        # not override them. Before this clamp existed, dragging the slider to its 0.05 s floor
        # commanded 30 rad/s^2 on joint 1 against a declared limit of 3.0: ten times over.
        # +inf when the XML is silent, so a robot without the field behaves exactly as before.
        self._accel_limit = (np.full_like(self._max_vel_rad, np.inf) if accel_limit is None
                             else np.where(np.isnan(np.asarray(accel_limit, dtype=np.float64)),
                                           np.inf, np.asarray(accel_limit, dtype=np.float64)))
        self._accel_time  = float(max(0.05, accel_time))
        self._accel_rad   = self._compute_accel(self._accel_time)   # rad/s²

        self._limit_neg = np.asarray(limit_neg, dtype=np.float64) if limit_neg is not None else None
        self._limit_pos = np.asarray(limit_pos, dtype=np.float64) if limit_pos is not None else None

        # Pre-allocated buffers — never reallocated inside step()
        self._target_pos_rad  = np.zeros(joint_num, dtype=np.float64)  # rad
        self._target_vel_rad  = np.zeros(joint_num, dtype=np.float64)  # rad/s
        self._accel_state     = np.zeros(joint_num, dtype=np.float64)  # rad/s²: the ray's acceleration per joint (telemetry + the inertia feedforward)
        self._tmp             = np.zeros(joint_num, dtype=np.float64)

        # Per-joint direction block indicator for the GUI: 0 = free, +1 / -1 = that direction is at a limit.
        # Set when a jog arrives at its limit (soft or self-collision); cleared when another direction is pressed.
        self._blocked_dir = np.zeros(joint_num, dtype=np.int8)

        # Motion profile along the ray
        if profile not in _PROFILE_TO_IDX:
            profile = "scurve"
        self._profile_name = profile
        self._jerk_factor = float(max(0.5, jerk_factor))
        self._jerk_rad    = self._accel_rad * self._jerk_factor  # rad/s³

        # Control mode: "pid" → Send_data_pack_1, "pd" → Send_data_pack_PD
        if control_mode not in ("pid", "pd"):
            control_mode = "pid"
        self._control_mode = control_mode

        # The requested jog (written by set_jog / set_jog_vector / stop_jog)
        self._want_dir    = np.zeros(joint_num, dtype=np.float64)    # unit vector, or zeros = no jog
        self._want_on     = False
        self._want_is_session = False                                # the request is the running session's direction
        self._jog_axis    = -1                                       # the axis of a single-joint jog (logs, indicator)
        self._jog_direction = 0
        self._jog_speed_pct = float(max(0.0, min(1.0, speed_pct)))

        # The jog session: one ray. ref = the commanded pose it began at; s / sv / sa = the position, speed and
        # acceleration along it (Ruckig's state); s_soft = the soft limits' free length along it.
        self._dir     = np.zeros(joint_num, dtype=np.float64)
        self._ref     = np.zeros(joint_num, dtype=np.float64)
        self._session = 0
        self._s = self._sv = self._sa = 0.0
        self._s_soft  = 0.0
        self._has_session = False
        self._v_ray = self._a_ray = self._j_ray = 0.0
        self._limits_dirty = True
        self._limit_logged = False

        # Ruckig along the ray, 1 DOF. ALLOCATION NOTE: new_position / new_velocity / new_acceleration return fresh
        # one-element lists — the same deliberate exception to the hot-path rule as motion/rti_handler.py's Ruckig
        # (no zero-copy view in the binding); the inputs are pre-allocated arrays. ~2 us per update (measured).
        self._rk     = Ruckig(1, delta_t)
        self._rk_in  = InputParameter(1)
        self._rk_out = OutputParameter(1)
        self._rk_x   = np.zeros(1); self._rk_v = np.zeros(1); self._rk_a = np.zeros(1)
        self._rk_tx  = np.zeros(1); self._rk_zero = np.zeros(1)
        self._rk_tv  = np.zeros(1)       # the speed a slow-down lands on (_ramp)
        self._rk_vmax = np.zeros(1); self._rk_amax = np.zeros(1); self._rk_jmax = np.zeros(1)
        self._replan_scale = 1.0         # the speed limit of the plan in use, as a share of the jog's speed (step)
        self._rk_in.target_velocity = self._rk_zero
        self._rk_in.target_acceleration = self._rk_zero

        # The Cartesian session (set_jog_cartesian; the module's docstring): the tracker of the line, the jog's top
        # tool speeds, the most each joint may move in one tick; the requested line and the session's.
        self._tracker   = line_tracker
        self._tool_top  = (float(tool_speed), float(tool_turn_speed))    # m/s along a line, rad/s in a turn
        self._max_step  = self._max_vel_rad * delta_t                    # rad per tick, per joint
        self._want_line = False                                          # the request is a Cartesian line ...
        self._want_twist = np.zeros(6, dtype=np.float64)                 # ... in this direction (3 along, 3 about) ...
        self._want_frame = "base"                                        # ... of this frame's axes
        self._line       = False                                         # the session is a Cartesian line
        self._line_twist = np.zeros(6, dtype=np.float64)
        self._line_frame = "base"
        self._line_top = self._line_accel = 0.0                          # its top speed and acceleration along the line
        self._line_jerk = math.inf
        self._q_before   = np.zeros(joint_num, dtype=np.float64)         # the joint targets of the tick before ...
        self._vel_before = np.zeros(joint_num, dtype=np.float64)         # ... and their speeds
        self._line_msg = tuple("cartesian: " + words for words in WHY_WORDS)
        self._slowing    = False                                         # the last tick was still slowing down to a lowered speed

        # Activity log — session/limit edge tracking (see TODO/activity_log_design.md). Texts built once: nothing is
        # formatted on the tick.
        self._activity_logger    = get_rti_activity_logger()
        self._jog_session_active = False
        self._error_brake = False        # brake_for_error ran: new jog requests are ignored until enter() / exit()
        self._cmd_id = None              # the jog command's id for JOG_STARTED (set_jog)
        self._limit_msg = [(f"axis={i} direction=-1", f"axis={i} direction=+1") for i in range(joint_num)]
        self._sc_msg = [(f"axis={i} direction=-1 self-collision", f"axis={i} direction=+1 self-collision") for i in range(joint_num)]

        # Mirror initial config to shared memory so the GUI sees XML defaults
        # immediately on the first page load.
        self._mirror_all_to_shared_memory()

    # -------------------------------------------------------------------------
    # Shared-memory mirroring — keeps rti[] in sync so new GUI tabs see live state
    # -------------------------------------------------------------------------

    def _mirror_all_to_shared_memory(self):
        if self._shared_data is None:
            return
        rti = self._shared_data.rti
        rti['jog_speed_pct'][0]    = self._jog_speed_pct
        rti['jog_accel_time'][0]   = self._accel_time
        rti['jog_jerk_factor'][0]  = self._jerk_factor
        rti['jog_profile_idx'][0]  = _PROFILE_TO_IDX[self._profile_name]
        rti['jog_control_mode'][0] = _CONTROL_TO_IDX[self._control_mode]

    # -------------------------------------------------------------------------
    # External interface — called from RTI.py ZMQ command handler
    # -------------------------------------------------------------------------

    def set_jog(self, axis: int, direction: int, speed_pct: float, cmd_id=None):
        """Jog one joint: `direction` +1 / -1 (0 = stop), speed as a fraction of that joint's velocity limit.
        `cmd_id`: the jog command's id, for the activity log's JOG_STARTED / JOG_STOPPED (2026-10-15)."""
        self._cmd_id = cmd_id
        if not 0 <= int(axis) < self.joint_num:      # the executor refuses it; never an IndexError in the loop (2026-10-24)
            logging.getLogger("rti").warning("jog refused: no joint %s (joints count from 0)", axis)
            return
        if direction == 0:
            self.stop_jog(cmd_id)
            return
        vec = self._tmp
        vec[:] = 0.0
        vec[axis] = 1.0 if direction > 0 else -1.0
        # the indicator: pressing anything but the blocked direction clears it
        for i in range(self.joint_num):
            if self._blocked_dir[i] != 0 and not (i == axis and self._blocked_dir[i] == (1 if direction > 0 else -1)):
                log_activity(self._activity_logger, "RTI", "info", "LIMIT_CLEARED", message=f"axis={i}")
                self._blocked_dir[i] = 0
        self._jog_axis, self._jog_direction = axis, (1 if direction > 0 else -1)
        self._request(vec, speed_pct, f"axis={axis} direction={self._jog_direction:+d}")

    def set_jog_vector(self, direction, speed_pct: float, cmd_id=None):
        """Jog several joints at once: `direction` is any joint-space vector (normalised here); the speed is a fraction
        of the fastest speed along it that keeps every moving joint within its own velocity limit. Stops at the
        nearer of the soft limits and the self-collision margin along that ray, exactly like a single-joint jog."""
        self._cmd_id = cmd_id
        d = np.asarray(direction, dtype=np.float64)[:self.joint_num]
        norm = float(np.linalg.norm(d))
        if norm < 1e-9:
            self.stop_jog(cmd_id)
            return
        for i in range(self.joint_num):
            if self._blocked_dir[i] != 0:
                log_activity(self._activity_logger, "RTI", "info", "LIMIT_CLEARED", message=f"axis={i}")
                self._blocked_dir[i] = 0
        self._jog_axis, self._jog_direction = -1, 0
        self._request(d / norm, speed_pct, "vector=" + np.array2string(d / norm, precision=3, separator=","))

    def set_jog_cartesian(self, axis: str, direction: int, speed_pct: float, frame: str = "base", cmd_id=None):
        """Jog the TOOL: along a straight line (`axis` "x" / "y" / "z") or turning about its centre point ("rx" /
        "ry" / "rz"), in the axes of `frame` ("base", or "tool" = the tool's own axes where the jog begins);
        `direction` +1 / -1 (0 = stop); the speed as a fraction of the jog's top tool speed. It stops by itself at
        the end of the line's free length (the module's docstring). Returns None, or why it is refused (a text)."""
        self._cmd_id = cmd_id
        if direction == 0:
            self.stop_jog(cmd_id)
            return None
        if self._tracker is None:
            return "this robot has no Cartesian jog set up"
        if not self._sc_enabled:
            return "a Cartesian jog needs the self-collision check, which is off: it finds how far the line is free"
        if axis not in AXES or frame not in FRAMES:
            return f"no axis {axis!r} in the frame {frame!r} (axes: {', '.join(AXES)}; frames: {', '.join(FRAMES)})"
        turning = axis in AXES[3:]
        if not self._tool_top[1 if turning else 0] > 0.0:
            return "the jog's top " + ("turning speed" if turning else "tool speed") + " is 0"
        if self._error_brake:                        # braking for an error (brake_for_error): no new jog until the hold
            return None
        for i in range(self.joint_num):
            if self._blocked_dir[i] != 0:
                log_activity(self._activity_logger, "RTI", "info", "LIMIT_CLEARED", message=f"axis={i}")
                self._blocked_dir[i] = 0
        self._jog_axis, self._jog_direction = -1, 0
        twist = axis_twist(axis, direction, out=self._want_twist)
        self._want_frame = frame
        self._want_line = True
        self._want_is_session = (self._has_session and self._line and frame == self._line_frame
                                 and bool(np.array_equal(twist, self._line_twist)))
        if not self._want_is_session and self._shared_data is not None:
            self._shared_data.rti['jog_line_setup'][3] = 0.0         # another line: not at its end
        self._wanted(speed_pct, f"cartesian axis={axis} direction={1 if direction > 0 else -1:+d} frame={frame}")
        return None

    def _request(self, unit_dir, speed_pct, what):
        if self._error_brake:                        # braking for an error (brake_for_error): no new jog until the hold
            return
        self._want_is_session = self._has_session and not self._line and bool(np.array_equal(unit_dir, self._dir))
        self._want_dir[:] = unit_dir
        self._want_line = False
        self._wanted(speed_pct, what)

    def _wanted(self, speed_pct, what):
        """A jog is wanted from now on: its speed, and the activity log's JOG_STARTED when none was running."""
        self._want_on = True
        # NaN / infinity: no speed (2026-10-24: max(0, min(1, nan)) is 1 — a NaN speed ran the joint at FULL speed)
        self._jog_speed_pct = max(0.0, min(1.0, speed_pct)) if math.isfinite(speed_pct) else 0.0
        if self._shared_data is not None:
            self._shared_data.rti['jog_speed_pct'][0] = self._jog_speed_pct
        if not self._jog_session_active:
            self._jog_session_active = True
            log_activity(self._activity_logger, "RTI", "info", "JOG_STARTED", id=self._cmd_id,
                         message=f"{what} speed_pct={self._jog_speed_pct:.2f}")

    def stop_jog(self, cmd_id=None):
        self._want_on = False
        # The indicator stays (a release does not unblock: pressing the same direction again stays at the limit).
        if self._jog_session_active:
            self._jog_session_active = False
            log_activity(self._activity_logger, "RTI", "info", "JOG_STOPPED", id=cmd_id,
                         message=f"axis={self._jog_axis}")

    def brake_for_error(self):
        """An error latched that the arm brakes for before the hold (utility/error_checks.BRAKE_FIRST_KEYS,
        2026-12-12): the jog's own release stop along its ray, at its acceleration time and jerk (the user: "jog's own
        ramp"); new jog requests are ignored from now until the mode is left. The error pass switches to ACTIVE_ERROR
        once error_braked()."""
        self._error_brake = True
        self.stop_jog()

    def error_braked(self):
        """True once the jog is at rest along its ray."""
        return abs(self._sv) <= _REST and abs(self._sa) <= _REST

    def _compute_accel(self, accel_time):
        """Ramp acceleration for a given accel_time, never above the XML limit."""
        return np.minimum(self._max_vel_rad / accel_time, self._accel_limit)

    def set_accel_time(self, accel_time: float):
        accel_time = max(0.05, accel_time)  # floor at 50 ms
        self._accel_time = float(accel_time)
        self._accel_rad  = self._compute_accel(accel_time)
        self._jerk_rad   = self._accel_rad * self._jerk_factor
        self._limits_dirty = True
        if self._shared_data is not None:
            self._shared_data.rti['jog_accel_time'][0] = self._accel_time

    def set_profile(self, name: str):
        """Switch the motion profile along the ray. Options: 'trapezoidal' (unlimited jerk), 'scurve' (jerk-limited)."""
        if name not in _PROFILE_TO_IDX:
            raise ValueError(f"Unknown jog profile {name!r}. Choose from: {list(_PROFILE_TO_IDX)}")
        self._profile_name = name
        self._limits_dirty = True
        if self._shared_data is not None:
            self._shared_data.rti['jog_profile_idx'][0] = _PROFILE_TO_IDX[name]

    def set_jerk_factor(self, factor: float):
        """Set jerk as a multiple of accel (default 3.0). Higher = snappier S-curve corners."""
        self._jerk_factor = max(0.5, factor)
        self._jerk_rad    = self._accel_rad * self._jerk_factor
        self._limits_dirty = True
        if self._shared_data is not None:
            self._shared_data.rti['jog_jerk_factor'][0] = self._jerk_factor

    def set_control_mode(self, mode: str):
        """Switch jog control mode. Options: 'pid' (Send_data_pack_1), 'pd' (Send_data_pack_PD; only with gravity
        compensation on). Raises ValueError with the reason."""
        if mode not in ("pid", "pd"):
            raise ValueError(f"Unknown jog control mode {mode!r}. Choose from: 'pid', 'pd'")
        if mode == "pd" and self._shared_data is not None and not self._shared_data.rti['gravity_comp_enabled'][0]:
            # PD has no integral: without gravity compensation nothing but its soft spring holds the arm's weight, and
            # it sags by degrees (2026-12-15, TODO/pd_mode_plan.md). RTI's gravity_comp handler refuses the other order.
            raise ValueError("PD needs gravity compensation, which is off: the arm would sag. Switch it on first")
        self._control_mode = mode
        if self._shared_data is not None:
            self._shared_data.rti['jog_control_mode'][0] = _CONTROL_TO_IDX[mode]

    # -------------------------------------------------------------------------
    # The jog session (cold: once per new direction)
    # -------------------------------------------------------------------------

    def _start_session(self):
        """A new ray from where the jog stands: the commanded pose, the requested direction, its soft-limit free
        length and limits; published for the collision worker (ref and direction BEFORE the session number)."""
        self._end_line()
        self._ref[:] = self._target_pos_rad
        self._dir[:] = self._want_dir
        self._has_session = self._want_is_session = True
        self._session += 1
        self._s = self._sv = self._sa = 0.0
        self._s_soft = ray_soft_free(self._ref, self._dir, self._limit_neg, self._limit_pos)
        self._limits_dirty = True
        self._limit_logged = False
        if self._shared_data is not None:
            rti = self._shared_data.rti
            rti['jog_ref'][:self.joint_num] = self._ref
            rti['jog_dir'][:self.joint_num] = self._dir
            rti['jog_session'][0] = self._session

    def _start_line_session(self):
        """A new Cartesian line from where the jog stands: the tool's pose at the commanded joint angles, the
        requested direction, the jog's top speed, acceleration and jerk along it; published for the collision worker,
        which walks it (the start, the direction in base axes and the setup BEFORE the session number)."""
        tracker = self._tracker
        self._ref[:] = self._target_pos_rad
        self._dir[:] = 0.0
        self._line_twist[:] = self._want_twist
        self._line_frame = self._want_frame
        tracker.start(self._ref, self._want_twist, self._want_frame)
        tracker.step(self._ref, 0.0, self._tmp)                      # only to read the joints' speeds at the start
        self._line = self._has_session = self._want_is_session = True
        self._session += 1
        self._s = self._sv = self._sa = 0.0
        self._vel_before[:] = 0.0
        turning = bool(self._want_twist[3] or self._want_twist[4] or self._want_twist[5])
        self._line_top = self._tool_top[1 if turning else 0]
        self._line_accel = self._line_top / self._accel_time
        self._line_jerk = self._line_accel * self._jerk_factor if self._profile_name == "scurve" else math.inf
        self._rk_jmax[0] = self._line_jerk
        # Never below zero speed: over a falling speed limit a jerk-limited Ruckig brakes as hard as it can and may
        # by default dip to MINUS the limit (the tool moved back at a line's end). Not with unlimited jerk: nothing
        # to undershoot, and there it made Ruckig refuse at the very end.
        self._rk_in.min_velocity = self._rk_zero if self._line_jerk < math.inf else None
        self._limits_dirty = False                                   # a line's limits are set here, once
        self._limit_logged = False
        if self._shared_data is not None:
            rti = self._shared_data.rti
            rti['jog_ref'][:self.joint_num] = self._ref
            rti['jog_dir'][:self.joint_num] = 0.0
            rti['jog_line_start'][:self.joint_num] = self._ref
            rti['jog_line_twist'][:6] = tracker.twist
            rti['jog_line_setup'][0], rti['jog_line_setup'][1] = self._line_top, self._line_accel
            rti['jog_line_setup'][2] = self._jog_speed_pct       # the share the speed table is to be made for
            rti['jog_session'][0] = self._session

    def _end_line(self):
        """The session was a Cartesian line and is over: Ruckig as a joint jog uses it, and no line for the worker."""
        if self._line:
            self._line = False
            self._rk_in.min_velocity = None
            if self._shared_data is not None:
                self._shared_data.rti['jog_line_twist'][:6] = 0.0

    def _refresh_limits(self):
        jerk = self._jerk_rad if self._profile_name == "scurve" else np.full(self.joint_num, np.inf)
        self._v_ray, self._a_ray, self._j_ray = ray_limits(self._dir, self._max_vel_rad, self._accel_rad, jerk)
        self._rk_amax[0], self._rk_jmax[0] = self._a_ray, self._j_ray
        self._limits_dirty = False

    # -------------------------------------------------------------------------
    # Mode handler interface — called by mode_dispatch
    # -------------------------------------------------------------------------

    def enter(self, ctx, **kwargs):
        """Capture current joint position as starting point; no motion, no session."""
        self._target_pos_rad[:] = ctx.shared_data.joint['joint_position'][:self.joint_num]
        self._target_vel_rad[:] = 0.0
        self._accel_state[:]    = 0.0
        self._blocked_dir[:] = 0
        self._error_brake = False
        self._want_on = self._want_is_session = self._has_session = self._want_line = False
        self._end_line()
        self._want_dir[:] = 0.0
        self._dir[:] = 0.0
        self._ref[:] = self._target_pos_rad                          # no session: the targets stay where the arm is
        self._s = self._sv = self._sa = 0.0
        self._jog_axis, self._jog_direction = -1, 0
        self._jog_speed_pct = 0.0
        if self._shared_data is not None:
            self._shared_data.rti['jog_dir'][:self.joint_num] = 0.0

    def _replan_to(self, s_lim, v_jog):
        """The ray's end now; when it is a new one (the collision worker's free length grew) the jog re-plans at its speed
        `v_jog`. Never with a speed limit EXACTLY the speed the ramp is about to end at (2026-12-07): there Ruckig can miss the cruise
        and brake gently all the way to the limit instead — a held jog slowed down by itself (J4 90 -> 58 deg/s). A
        limit 2e-6 lower is enough, and never above the jog's speed."""
        if s_lim == self._rk_tx[0]:
            return
        self._rk_tx[0] = s_lim
        v_ramp_end = self._sv + 0.5 * self._sa * abs(self._sa) / self._rk_jmax[0]
        self._replan_scale = 1.0 - 2.0 * _SAME_SPEED if abs(v_ramp_end - v_jog) <= _SAME_SPEED * v_jog else 1.0

    def _plan(self):
        """One Ruckig update of the session's ramp. False: no plan. (This Ruckig RAISES when it finds none; the joint
        jog only tested the result until 2026-12-28, so the exception would have left RTI's tick.)"""
        try:
            res = self._rk.update(self._rk_in, self._rk_out)
        except Exception:                                    # cold
            return False
        return res == Result.Working or res == Result.Finished

    def _ramp(self, held, pref, hard):
        """One tick of the ramp along the session's path (the ray, or the line), within self._rk_amax / _rk_jmax.
        Held: towards the path's end (self._rk_tx) with zero speed there, at the speed `pref` (what is wanted now)
        and never over `hard` (a limit that is not a wish: a line's speed table; infinite on a ray; pref <= hard).
        Released: to rest. True: s / sv / sa are the next tick's. False: Ruckig found no plan and they are as they
        were (the caller holds).

        A `pref` UNDER what this state can meet (the speed lowered while the jog moves) is not given to Ruckig as
        its speed limit (the module's docstring: it would undershoot). Two plans instead. The plan to the end, with
        a limit it does not have to brake for: the speed this state reaches once its acceleration is back at zero,
        or `hard` when that is lower (a falling speed table is followed by exactly that braking: cart_jog_scout's
        docstring). And a velocity ramp that lands on `pref`. The slow-down is taken while it brakes at least as
        hard as the plan to the end (its acceleration after the tick at or under that plan's); the plan to the end
        as soon as the end of the path (or the table) asks for more. With no jerk limit Ruckig's own slow-down is a
        plain ramp already, and nothing changes."""
        inp = self._rk_in
        self._rk_x[0], self._rk_v[0], self._rk_a[0] = self._s, self._sv, self._sa
        inp.current_position, inp.current_velocity, inp.current_acceleration = self._rk_x, self._rk_v, self._rk_a
        inp.max_acceleration, inp.max_jerk = self._rk_amax, self._rk_jmax
        limit = pref
        slow = self._slowing = False
        if held:
            inp.control_interface = ControlInterface.Position
            inp.target_position = self._rk_tx
            jerk = self._rk_jmax[0]
            if jerk < math.inf:
                reach = self._sv                             # the speed once the acceleration is back at zero
                if self._sa > 0.0:
                    reach += 0.5 * self._sa * self._sa / jerk
                if reach > pref * (1.0 + 3.0 * _SAME_SPEED):
                    slow = pref < hard                       # (a table that is itself the wish: its braking, as ever)
                    self._slowing = slow and reach > pref * (1.0 + _LANDED)
                    limit = reach * (1.0 + _CLEAR)
                    if hard < limit:
                        limit = hard
        else:
            inp.control_interface = ControlInterface.Velocity
        self._rk_vmax[0] = max(limit, 1e-9)
        inp.max_velocity = self._rk_vmax
        ok = self._plan()
        s, sv, sa = self._s, self._sv, self._sa
        if ok:
            s, sv, sa = self._rk_out.new_position[0], self._rk_out.new_velocity[0], self._rk_out.new_acceleration[0]
        if slow:
            inp.control_interface = ControlInterface.Velocity
            self._rk_tv[0] = pref
            inp.target_velocity = self._rk_tv
            if self._plan():
                # Taken unless the plan to the end brakes harder (ends the tick at a lower acceleration). At equal
                # accelerations the slow-down: both plans can end a tick at zero acceleration, the plan to the end
                # a hair FASTER (its limit is a hair over the speed), and taken it crept up tick by tick. Equal
                # within rounding: a slow-down that has just ended leaves an acceleration of 1e-18.
                a_slow = self._rk_out.new_acceleration[0]
                if not ok or a_slow <= sa + 1e-9 * self._rk_amax[0]:
                    s, sv, sa = self._rk_out.new_position[0], self._rk_out.new_velocity[0], a_slow
                    ok = True
            inp.target_velocity = self._rk_zero
        if ok:
            self._s, self._sv, self._sa = s, sv, sa
        return ok

    def _step_line(self, rti, moving_same):
        """One tick of a Cartesian session (the module's docstring): the free length and the speed limits the
        collision worker has walked for it, Ruckig along the line, one tracking step to the joint angles."""
        if not self._has_session or (not moving_same and abs(self._sv) <= _REST and abs(self._sa) <= _REST):
            self._sv = self._sa = 0.0                        # released and at rest (or its ramp settings changed):
            self._target_vel_rad[:] = 0.0                    # the targets stay where they are
            self._accel_state[:] = 0.0
            self._vel_before[:] = 0.0
            return
        tracker = self._tracker

        # 1. the free length: what the worker has walked for THIS session (no answer yet: 0, the jog waits). Read
        #    before the speed table: the worker writes the table first, so the table is never the older of the two.
        s_lim, final = 0.0, False
        if rti['sc_ray_session'][0] == self._session:
            s_lim = rti['sc_ray_free'][0]
            final = rti['sc_ray_done'][0] >= 0.5

        # 2. Ruckig along the line: to the end of the free length with zero speed (jogging), or to rest (released)
        a_now = ACC_SPLIT * path_speed(tracker.per_unit, self._accel_limit)   # what the joints leave for braking here
        if a_now > self._line_accel:
            a_now = self._line_accel
        self._rk_amax[0] = max(a_now, 1e-9)
        s_before = self._s
        if moving_same:
            self._rk_tx[0] = s_lim
            info = rti['sc_line']                            # [why it ends, the grid step, the valid places, the share, ...]
            ahead = self._s + lead_distance(self._sv, self._sa, BRAKE_SHARE * a_now, self._line_jerk, self._delta_t)
            hard = table_floor(rti['sc_line_speed'], int(info[2]), info[1], s_lim, self._s, ahead)
            share = self._jog_speed_pct
            pref = self._line_top * share
            if share < info[3]:
                # The slider is under the share the table was made for (the worker is told a lower share only once
                # the tool has slowed down to it: below). The new share's table will allow at least this table
                # scaled by new / old: every limit in it scales by that or not at all, and a braking curve scaled
                # down still brakes in time. The tool slows down to that; the new table is then no step down.
                scaled = hard * share / info[3]
                if scaled < pref:
                    pref = scaled
            elif hard < pref:
                pref = hard
            ok = self._ramp(True, pref, hard)
            setup = rti['jog_line_setup']
            if share != setup[2] and not self._slowing:
                setup[2] = share                             # the worker makes the table for this share from now on
        else:
            ok = self._ramp(False, max(self._line_top, abs(self._sv)), math.inf)
        if not ok or self._sv <= -_REST:                     # cold: no plan, or one that moves the tool BACK: hold
            self._s = s_before
            self._sv = self._sa = 0.0

        # 3. the joint angles on the line: one tracking step, no joint further than its speed limit allows in a tick
        q = self._target_pos_rad
        self._q_before[:] = q
        if not tracker.step(q, self._s, q, self._max_step):  # cold: no solution here: the targets stay, at rest
            self._s, self._sv, self._sa = s_before, 0.0, 0.0
        np.subtract(q, self._q_before, out=self._target_vel_rad)
        self._target_vel_rad /= self._delta_t
        np.subtract(self._target_vel_rad, self._vel_before, out=self._accel_state)
        self._accel_state /= self._delta_t
        self._vel_before[:] = self._target_vel_rad

        # 4. arrived at the end of the line while the jog is still held: one activity-log line
        if (moving_same and final and not self._limit_logged and abs(self._sv) <= _REST
                and self._s >= s_lim - _ARRIVED):
            self._limit_logged = True
            why = int(rti['sc_line'][0])
            rti['jog_line_setup'][3] = why                           # for the dashboard: at the end, and why
            log_activity(self._activity_logger, "RTI", "warning",
                         "SELF_COLLISION_BLOCK" if why == WHY_COLLISION else "LIMIT_REACHED",
                         message=self._line_msg[why] if 0 <= why < len(self._line_msg) else "cartesian")

    def _step_ray(self, rti, moving_same):
        """One tick of a joint-space session (a ray): the free length along it, Ruckig along it, the joint
        targets and, once a held jog has arrived at a final limit, the GUI indicator and one activity-log line."""
        # 2. the free length along the ray: the nearer of the soft limits and the self-collision limit
        s_lim = self._s_soft
        sc_final = True
        if moving_same and self._sc_enabled:
            if rti['sc_ray_session'][0] == self._session:
                s_sc = rti['sc_ray_free'][0]
                sc_final = rti['sc_ray_done'][0] >= 0.5
            else:
                s_sc, sc_final = 0.0, False                  # the worker has not answered for this ray yet: wait
            if s_sc < s_lim:
                s_lim = s_sc

        # 3. Ruckig along the ray: to the limit with zero speed (jogging), or to rest (released / switching)
        if moving_same:
            v_jog = self._v_ray * self._jog_speed_pct
            self._replan_to(s_lim, v_jog)
            speed = v_jog * self._replan_scale
        else:
            speed = max(self._v_ray, abs(self._sv))
        if self._has_session and not self._ramp(moving_same, speed, math.inf):
            self._sv = self._sa = 0.0                        # cold: Ruckig refused — hold where the command is

        # 4. the joint targets: on the ray
        np.multiply(self._dir, self._s, out=self._tmp)
        np.add(self._ref, self._tmp, out=self._target_pos_rad)
        np.multiply(self._dir, self._sv, out=self._target_vel_rad)
        np.multiply(self._dir, self._sa, out=self._accel_state)

        # 5. arrived at a final limit while the jog is still held: the GUI indicator and one activity-log line
        if (moving_same and sc_final and not self._limit_logged and abs(self._sv) <= _REST
                and self._s >= s_lim - _ARRIVED):
            self._limit_logged = True
            soft = s_lim >= self._s_soft - _ARRIVED
            if self._jog_axis >= 0:
                k = 1 if self._jog_direction > 0 else 0
                self._blocked_dir[self._jog_axis] = self._jog_direction
                log_activity(self._activity_logger, "RTI", "warning", "LIMIT_REACHED" if soft else "SELF_COLLISION_BLOCK",
                             message=self._limit_msg[self._jog_axis][k] if soft else self._sc_msg[self._jog_axis][k])
            else:
                for i in range(self.joint_num):
                    if self._dir[i] != 0.0:
                        self._blocked_dir[i] = 1 if self._dir[i] > 0 else -1
                log_activity(self._activity_logger, "RTI", "warning", "LIMIT_REACHED" if soft else "SELF_COLLISION_BLOCK",
                             message="vector jog")

    def step(self, ctx):
        rti = ctx.shared_data.rti

        # 1. the session: a new direction starts once the previous motion is at rest
        if self._line and self._limits_dirty and self._has_session and abs(self._sv) <= _REST:
            # New ramp settings at rest: a line's speed limits were made for the ones it began with, so the line is
            # over; a jog that is still wanted begins a new one (walked again) right below.
            self._has_session = self._want_is_session = False
        moving_same = self._want_on and self._want_is_session
        if self._want_on and not moving_same and abs(self._sv) <= _REST:
            if self._want_line:
                self._start_line_session()
            else:
                self._start_session()
            moving_same = True
        if self._limits_dirty and self._has_session and abs(self._sv) <= _REST:
            # New ramp settings (accel time, jerk factor, profile) take effect at rest (2026-10-24): a longer ramp
            # applied mid-jog lengthened the stopping distance the session had planned with, and could carry the
            # joint past its soft limit.
            self._refresh_limits()

        if self._line:                                       # a Cartesian line: its own free length, speed
            self._step_line(rti, moving_same)                # limit and joint angles
        else:                                                # a joint-space ray: steps 2 to 5
            self._step_ray(rti, moving_same)

        ctx.shared_data.joint['jog_blocked'][:self.joint_num] = self._blocked_dir

        # Gravity-comp feedforward only when enabled. Dispatch's _to_motor_space
        # converts Nm → mA in one in-place multiply.
        grav_on = bool(rti['gravity_comp_enabled'][0])
        trq = ctx.shared_data.joint['joint_gravity_torque'][:self.joint_num] if grav_on else None

        # target == commanded in JOG (the planned ray is already within every limit). acc_rad is the ray's current
        # acceleration (rad/s^2) per joint (direction x the 1-DOF profile's acceleration). No CAN pack carries an
        # acceleration, but since 2026-10-10 dispatch feeds it forward as inertia / Coriolis torque
        # (utility/mode_dispatch._add_dynamics_ff, behind the robot-wide switches) — it DOES change what the arm gets.
        # EXEC fills the same channel.
        return TickResult(), ControlOutput(
            pos_rad=self._target_pos_rad,
            vel_rad=self._target_vel_rad,
            acc_rad=self._accel_state,
            trq_nm=trq,
            mode=self._control_mode,
            target_pos_rad=self._target_pos_rad,
            target_vel_rad=self._target_vel_rad,
            target_acc_rad=self._accel_state,
        )

    def exit(self, ctx):
        if self._jog_session_active:
            self._jog_session_active = False
            log_activity(self._activity_logger, "RTI", "info", "JOG_STOPPED", message="mode exit")
        self._error_brake = False
        self._want_on = self._want_is_session = self._has_session = self._want_line = False
        self._end_line()
        self._dir[:] = 0.0
        self._ref[:] = self._target_pos_rad
        self._s = self._sv = self._sa = 0.0
        self._target_vel_rad[:] = 0.0
        self._accel_state[:]    = 0.0
        self._blocked_dir[:] = 0
        ctx.shared_data.joint['jog_blocked'][:self.joint_num] = 0
        if self._shared_data is not None:
            self._shared_data.rti['jog_dir'][:self.joint_num] = 0.0
