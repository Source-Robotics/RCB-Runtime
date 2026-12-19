"""One joint's freedrive wall switched off for a few seconds (2026-11-29; the Mastering tab's J6 face reading — the
user: J5 must not fight while the gripper's face is pressed onto the arm surface J5 homes against, which with an MSG
is ~19.5 deg past J5's soft limit, where its wall pushes back at its full cap).

While a joint's wall is suspended it has none in freedrive: no wall torque (utility/haptic_walls.py) and no JOINT_WALL
check (utility/safety_monitor.py — a joint with an endstop and no wall has no passive bound; BEYOND_ENDSTOP still
watches it and SOFT_LIMIT_WARNING still shows). Gravity compensation is untouched: the joint floats, it does not fall.

RTI calls start() / stop() from its `suspend_joint_wall:<n>` command (n = 1..joint_num; 0 = the wall back now) and
tick() every tick while active. The wall comes back by itself on leaving IDLE, on a pending mode change, and
TIMEOUT_S after the last `suspend_joint_wall:<n>` for that joint: a client keeps it off by sending it again (the
Mastering tab: every second), so a page or client that dies never leaves the wall off for long. Putting it back
re-installs every wall, which re-arms them all (HapticWalls / SafetyMonitor.set_joint_walls): a joint that is past its
wall then is not pushed, and not checked, until it has been back inside once — the wall never shoves an arm that is
still pressed on its surface.

`install(joint_or_None)` is RTI's: it installs walls_in_force(the resolved walls, that joint) into the walls and the
monitor. One joint at a time: suspending another puts the first one's wall back.
"""
from __future__ import annotations

TIMEOUT_S = 5.0              # the wall comes back this long after the last suspend_joint_wall:<n> for its joint
_TIMED_OUT = f"{TIMEOUT_S:g} s without a renewal"
_LEFT_IDLE = "the robot left IDLE or a mode change was requested"


def walls_in_force(walls, joint):
    """The resolved walls (haptic_walls.resolve_joint_walls) with `joint`'s (0-based; None = none) switched off."""
    if joint is None:
        return walls
    return [dict(w, enabled=False) if w["joint"] == joint else w for w in walls]


def has_wall(walls, joint) -> bool:
    """True when `joint` (0-based) has a wall in force among the resolved walls."""
    return any(w["joint"] == joint and w["enabled"] for w in (walls or ()))


class WallSuspend:
    """One joint's freedrive wall off. `rti` = the rti shared-memory dict (`joint_wall_suspended`: the joint's number,
    0 = none); `timeout_ticks` = TIMEOUT_S in RTI's ticks."""

    def __init__(self, joint_num, install, rti, timeout_ticks, log=None):
        self.joint_num = int(joint_num)
        self.install = install
        self.rti = rti
        self.timeout_ticks = max(1, int(timeout_ticks))
        self.log = log
        self.joint = None                       # 0-based while a wall is suspended
        self._ticks = 0
        self.rti["joint_wall_suspended"][0] = 0

    @property
    def active(self) -> bool:
        return self.joint is not None

    # ------------------------------------------------------------------------------------------------ cold path
    def start(self, joint, walls, idle, mode_pending):
        """Suspend `joint`'s wall (0-based). Returns None, or why it was refused (nothing changes then). The same joint
        again renews TIMEOUT_S; another joint puts the first one's wall back."""
        if not 0 <= int(joint) < self.joint_num:
            return f"no joint {int(joint) + 1} (this robot has J1-J{self.joint_num})"
        if not idle or mode_pending:
            return "only in IDLE (a freedrive wall acts only there)"
        joint = int(joint)
        if not has_wall(walls, joint):
            return (f"J{joint + 1} has no freedrive wall (joint walls off in <haptic_walls>, or no inertia from the "
                    f"model): nothing to switch off")
        self._ticks = 0
        if self.joint == joint:
            return None                         # renewed
        was = self.joint
        self.joint = joint
        self.install(joint)
        self.rti["joint_wall_suspended"][0] = joint + 1
        if self.log:
            self.log(f"J{joint + 1}'s freedrive wall OFF" + (f" (J{was + 1}'s back on)" if was is not None else "")
                     + f" — on again {TIMEOUT_S:g} s after the last suspend_joint_wall, or on leaving IDLE")
        return None

    def stop(self, reason="stopped"):
        if not self.active:
            return
        j = self.joint
        self.joint = None
        self.install(None)
        self.rti["joint_wall_suspended"][0] = 0
        if self.log:
            self.log(f"J{j + 1}'s freedrive wall back on ({reason}); every wall re-armed")

    # ------------------------------------------------------------------------------------------------ per tick
    def tick(self, idle_and_no_mode_change):
        """Every tick while active. No allocation on the normal path."""
        if not idle_and_no_mode_change:
            self.stop(_LEFT_IDLE)
            return
        self._ticks += 1
        if self._ticks >= self.timeout_ticks:
            self.stop(_TIMED_OUT)
