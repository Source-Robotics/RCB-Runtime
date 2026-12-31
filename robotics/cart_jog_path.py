"""The Cartesian jog's line and its tracking IK: pure maths (2026-12-27, TODO/continuous_cartesian_jog_plan.md C1).

A Cartesian jog moves the tool along ONE line: from the pose it started at, `s` metres along an axis, or `s` radians
about an axis through the tool's centre point (which then stays where it is). `s` is the only number that changes;
this module turns it into joint angles:

    axis_twist()     a named jog direction ("x" ... "rz", + or -) as 6 numbers: 3 of translation, 3 of rotation
    LineTracker      one line: start(), pose_at(s), and step(): from the joint angles of the last tick to the pose
                     at the new s, by ONE damped least-squares step on the Jacobian (TODO/singularity.md §11.4);
                     speed_limit(): how fast s may change there, 0 where the arm cannot move along the line
    path_speed()     the same number from the joint speeds per unit of path speed alone

Nothing here knows shared memory, RTI or a robot file. The robot enters as one function,
`fk_and_jacobian(q) -> (pose 4x4, Jacobian 6xN)`: the tool point's Jacobian in base axes, linear rows first, which is
what the runtime's Pinocchio backend gives (`robot.pinocchio_fkine_and_jacob0`). The jog handler in RTI's tick and the
scout in the self-collision worker both use this module, each with its own model, so the path the scout checks is the
path RTI plays.

Why one step is enough: at the jog's top speed the target moves 1 mm or 0.6 deg in a 4 ms tick, and one step from
the last joint angles lands within a few micrometres of it (measured: 3 um median, 14 um in 99 % of the ticks; the
plan's §7b). The error a step leaves is measured at the next step, for free, and corrected by it. Next to a
singularity that is no longer true: there the caller must not let s run faster than the joints can follow
(`path_speed`), and must act on what `step()` reports (`residual_m`, `residual_rad`, `step_scale`).

Cost (measured on the Pi 5): one `step()` about 40 us; it keeps no memory and creates nothing the garbage collector
tracks, so it may run in RTI's tick. A LineTracker's buffers are made once, in `__init__`: create it before the loop.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.linalg import lapack

AXES = ("x", "y", "z", "rx", "ry", "rz")
FRAMES = ("base", "tool")

# The damping of the least-squares step. It only matters where the arm is singular to within this number (the
# smallest singular value of the Jacobian, in m/rad or rad/rad); the jog's planned stop near a singularity is far
# outside that. Smaller than the planner's (motion/ik_config.IKConfig.dls_damping, 1e-3) on purpose: at 1e-3 the
# joint speed per unit of path speed (`per_unit`) reads up to a third too low where a line is about to be stopped,
# and the speed limit along the line is made from it. Large steps are bounded by `max_step`, not by the damping.
JOG_DLS_DAMPING = 1e-4

# How far the twist the joints can really make may differ from the line's unit twist before the direction counts
# as blocked (`LineTracker.speed_limit` = 0). Inside the damped zone, and exactly at a singularity, the damped
# solution asks the joints for LESS than the line needs: read alone it would promise a speed the arm cannot hold.
TWIST_TOLERANCE = 0.05

_SMALL_ANGLE = 1e-6           # rad: below it the rotation formulas use their first terms
_NEAR_HALF_TURN = 1e-6         # the sine of the angle below which a rotation near 180 deg takes its axis another way


def axis_twist(axis, direction, out=None):
    """A named jog direction as a unit twist in ITS OWN frame's axes: `axis` one of AXES ("x", "y", "z": along that
    axis; "rx", "ry", "rz": a turn about it), `direction` positive or negative. Returns `out` (6 numbers: 3 of
    translation, 3 of rotation; a new array when `out` is None). ValueError for an unknown axis or direction 0."""
    if axis not in AXES:
        raise ValueError(f"axis must be one of {', '.join(AXES)}, got {axis!r}")
    if not direction:
        raise ValueError("direction must be positive or negative, got 0")
    if out is None:
        out = np.zeros(6, dtype=np.float64)
    else:
        out[:] = 0.0
    out[AXES.index(axis)] = 1.0 if direction > 0 else -1.0
    return out


def rotation_from_vector(vector, out):
    """The rotation of |vector| radians about vector / |vector| (Rodrigues' formula, any angle, more than a turn
    included), written into `out` (3x3). Returns `out`."""
    x, y, z = float(vector[0]), float(vector[1]), float(vector[2])
    angle = math.sqrt(x * x + y * y + z * z)
    if angle < _SMALL_ANGLE:                       # identity + the vector's cross-product matrix: exact to angle^2
        out[0, 0], out[0, 1], out[0, 2] = 1.0, -z, y
        out[1, 0], out[1, 1], out[1, 2] = z, 1.0, -x
        out[2, 0], out[2, 1], out[2, 2] = -y, x, 1.0
        return out
    x, y, z = x / angle, y / angle, z / angle
    c, s = math.cos(angle), math.sin(angle)
    t = 1.0 - c
    out[0, 0], out[0, 1], out[0, 2] = c + x * x * t, x * y * t - z * s, x * z * t + y * s
    out[1, 0], out[1, 1], out[1, 2] = y * x * t + z * s, c + y * y * t, y * z * t - x * s
    out[2, 0], out[2, 1], out[2, 2] = z * x * t - y * s, z * y * t + x * s, c + z * z * t
    return out


def rotation_vector(rotation, out):
    """The rotation vector of a 3x3 rotation matrix (its angle in radians times its axis; the angle from 0 to 180
    deg), written into `out` (3 numbers). Returns `out`. At exactly 180 deg the axis has two valid signs: one of
    them is returned."""
    r = rotation
    sx, sy, sz = 0.5 * (r[2, 1] - r[1, 2]), 0.5 * (r[0, 2] - r[2, 0]), 0.5 * (r[1, 0] - r[0, 1])   # sin(angle) * axis
    sine = math.sqrt(sx * sx + sy * sy + sz * sz)
    cosine = 0.5 * (r[0, 0] + r[1, 1] + r[2, 2] - 1.0)
    if sine >= _NEAR_HALF_TURN:
        factor = math.atan2(sine, cosine) / sine
        out[0], out[1], out[2] = sx * factor, sy * factor, sz * factor
        return out
    if cosine > 0.0:                               # no rotation to speak of: the vector is the sine part itself
        out[0], out[1], out[2] = sx, sy, sz
        return out
    # A half turn (to within _NEAR_HALF_TURN): the sine part is too small to give the axis. r = 2 a a' - 1 there, so
    # the axis comes from the diagonal, its signs from the largest component's row.
    ax = math.sqrt(max(0.0, 0.5 * (r[0, 0] + 1.0)))
    ay = math.sqrt(max(0.0, 0.5 * (r[1, 1] + 1.0)))
    az = math.sqrt(max(0.0, 0.5 * (r[2, 2] + 1.0)))
    if ax >= ay and ax >= az:
        ay = math.copysign(ay, r[0, 1] + r[1, 0])
        az = math.copysign(az, r[0, 2] + r[2, 0])
    elif ay >= az:
        ax = math.copysign(ax, r[0, 1] + r[1, 0])
        az = math.copysign(az, r[1, 2] + r[2, 1])
    else:
        ax = math.copysign(ax, r[0, 2] + r[2, 0])
        ay = math.copysign(ay, r[1, 2] + r[2, 1])
    angle = math.atan2(sine, cosine)
    out[0], out[1], out[2] = ax * angle, ay * angle, az * angle
    return out


def path_speed(per_unit, joint_speed_limits):
    """How fast s may change (its units per second: m/s on a line, rad/s on a turn) before the first joint reaches
    its speed limit: the smallest of limit / |joint speed per unit of path speed|. `per_unit` is a LineTracker's
    after a step. Infinite when the line needs no joint to move."""
    best = math.inf
    for i in range(len(per_unit)):
        need = abs(per_unit[i])
        if need > 1e-12:
            allowed = joint_speed_limits[i] / need
            if allowed < best:
                best = allowed
    return best


class LineTracker:
    """One Cartesian jog line and the joint angles that follow it. Create ONE before the loop (its buffers are made
    here); `start()` begins a line, `step()` is called once a tick.

    After `start()`:
        start_pose    the tool's pose where the line began (4x4)
        twist         the line's direction in base axes at the tool point (6: 3 of translation, 3 of rotation)
    After each `step()`:
        per_unit      the joint speeds per unit of path speed at the joint angles the step started from (N): the
                      speed feedforward is `per_unit * s_dot`; the speed limit is `speed_limit(limits)`
        twist_error   how far the twist those joint speeds really make is from the line's (the largest of its 6
                      differences; next to 0 away from a singularity, of the order of 1 where the arm cannot move
                      along the line)
        residual_m, residual_rad
                      how far the tool was from the LAST step's target when this step began: what that step left
        step_scale    1.0, or under 1.0 when `max_step` cut the step short (the tool then falls behind the line)
    """

    def __init__(self, fk_and_jacobian, joints, damping=JOG_DLS_DAMPING):
        self._fk_and_jacobian = fk_and_jacobian
        self._joints = int(joints)
        self._damping_sq = float(damping) * float(damping)
        self.start_pose = np.eye(4, dtype=np.float64)
        self.twist = np.zeros(6, dtype=np.float64)
        self.per_unit = np.zeros(self._joints, dtype=np.float64)
        self.twist_error = 0.0
        self.residual_m = 0.0
        self.residual_rad = 0.0
        self.step_scale = 1.0
        self._turns = False
        self._made = np.zeros(6, dtype=np.float64)
        self._target = np.eye(4, dtype=np.float64)
        self._error = np.zeros(6, dtype=np.float64)
        self._delta = np.zeros(self._joints, dtype=np.float64)
        self._turn_vector = np.zeros(3, dtype=np.float64)
        self._turn = np.eye(3, dtype=np.float64)
        self._rotation = np.eye(3, dtype=np.float64)        # C-contiguous results of the 3x3 products
        self._difference = np.eye(3, dtype=np.float64)
        self._normal = np.zeros((6, 6), dtype=np.float64)   # J J' + damping^2: symmetric, so its transpose view is
        self._normal_fortran = self._normal.T               # the same matrix in the order LAPACK works on in place
        self._diagonal = self._normal.reshape(-1)[::7]      # a view of its diagonal
        self._rhs = np.zeros((6, 2), dtype=np.float64, order="F")   # two right-hand sides: the error, the twist

    def start(self, q, twist, frame="base"):
        """Begin a line at the tool pose of the joint angles `q`. `twist`: the direction (6 numbers, `axis_twist`'s
        for a named axis) in the axes of `frame`: "base", or "tool" = the tool's own axes at this start pose. A turn
        is always about the tool's centre point. ValueError for an unknown frame."""
        if frame not in FRAMES:
            raise ValueError(f"frame must be one of {', '.join(FRAMES)}, got {frame!r}")
        pose, _ = self._fk_and_jacobian(q)
        self.start_pose[:] = pose
        self._target[:] = pose
        if frame == "tool":                        # the tool's axes are the start rotation's columns
            np.dot(pose[:3, :3], twist[:3], out=self.twist[:3])
            np.dot(pose[:3, :3], twist[3:], out=self.twist[3:])
        else:
            self.twist[:] = twist
        self._turns = bool(self.twist[3] or self.twist[4] or self.twist[5])
        self.per_unit[:] = 0.0
        self.twist_error = 0.0
        self.residual_m = 0.0
        self.residual_rad = 0.0
        self.step_scale = 1.0

    def speed_limit(self, joint_speed_limits):
        """How fast s may change at the joint angles the last step started from (m/s on a line, rad/s on a turn):
        `path_speed` of its `per_unit`, and 0.0 where the joints cannot make the line's twist (`twist_error` over
        TWIST_TOLERANCE: at a singularity the damped `per_unit` alone would promise a speed the arm cannot hold)."""
        if self.twist_error > TWIST_TOLERANCE:
            return 0.0
        return path_speed(self.per_unit, joint_speed_limits)

    def pose_at(self, s, out):
        """The line's pose at `s`, written into `out` (4x4): the start position moved s along the twist's
        translation, the start rotation turned s about the twist's rotation (in base axes). Returns `out`."""
        out[:] = self.start_pose
        out[0, 3] += s * self.twist[0]
        out[1, 3] += s * self.twist[1]
        out[2, 3] += s * self.twist[2]
        if self._turns:
            self._turn_vector[0] = s * self.twist[3]
            self._turn_vector[1] = s * self.twist[4]
            self._turn_vector[2] = s * self.twist[5]
            rotation_from_vector(self._turn_vector, self._turn)
            np.dot(self._turn, self.start_pose[:3, :3], out=self._rotation)
            out[:3, :3] = self._rotation
        return out

    def _error_to(self, target, pose):
        """self._error = target (-) pose: 3 of position, 3 of rotation (a rotation vector), in base axes."""
        error = self._error
        error[0] = target[0, 3] - pose[0, 3]
        error[1] = target[1, 3] - pose[1, 3]
        error[2] = target[2, 3] - pose[2, 3]
        np.dot(target[:3, :3], pose[:3, :3].T, out=self._difference)
        rotation_vector(self._difference, error[3:])

    def step(self, q, s, q_out, max_step=None):
        """ONE damped least-squares step from the joint angles `q` toward the line's pose at `s`; the new joint
        angles go into `q_out` (it may be `q` itself). `max_step` (N numbers or None): the most each joint may change
        in this step, for instance its speed limit times the tick; a step that would pass it is shortened as a whole
        (every joint by the same factor, so the direction is kept) and `step_scale` says by how much.

        Returns False, with `q_out` untouched, when the solve failed or gave a value that is not a number: the
        caller then stops the jog. See the class for what it leaves in `per_unit`, `residual_*`, `step_scale`."""
        pose, jacobian = self._fk_and_jacobian(q)
        error = self._error
        self._error_to(self._target, pose)                 # the LAST target: what the last step left
        self.residual_m = math.sqrt(error[0] * error[0] + error[1] * error[1] + error[2] * error[2])
        self.residual_rad = math.sqrt(error[3] * error[3] + error[4] * error[4] + error[5] * error[5])
        self.pose_at(s, self._target)
        self._error_to(self._target, pose)
        rhs = self._rhs
        rhs[:, 0] = error
        rhs[:, 1] = self.twist
        transposed = jacobian.T
        np.dot(jacobian, transposed, out=self._normal)
        self._diagonal += self._damping_sq
        _, solved, info = lapack.dposv(self._normal_fortran, rhs, lower=0, overwrite_a=1, overwrite_b=1)
        if info != 0:
            return False
        delta = self._delta
        np.dot(transposed, solved[:, 0], out=delta)
        np.dot(transposed, solved[:, 1], out=self.per_unit)
        made = self._made
        np.dot(jacobian, self.per_unit, out=made)          # the twist these joint speeds really make
        worst = 0.0
        for i in range(6):
            miss = abs(made[i] - self.twist[i])
            if miss > worst:
                worst = miss
        self.twist_error = worst
        scale = 1.0
        total = 0.0
        for i in range(self._joints):
            change = abs(delta[i])
            total += change
            if max_step is not None and change > max_step[i]:
                ratio = max_step[i] / change
                if ratio < scale:
                    scale = ratio
        if not math.isfinite(total):
            return False
        self.step_scale = scale
        if scale < 1.0:
            delta *= scale
        np.add(q, delta, out=q_out)
        return True
