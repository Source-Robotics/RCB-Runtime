"""The Cartesian step jog on the dashboard — without the look (2026-12-25, TODO/cartesian_step_jog_and_limits_plan.md).

One press moves the tool by one small step along an axis (millimetres) or about it (degrees), in a straight line,
and stops: `press` sends ONE relative linear move through EXEC — `robot.move_linear_rel_world` for the base frame,
`robot.move_linear_rel_tool` for the tool frame — so every check a program's move gets applies (joint limits,
self-collision, zones, singularities, the speed override). A turn is about the axis THROUGH the tool centre point.

The card's own rules:
  * the steps are the listed ones (STEPS_MM, STEPS_DEG): nothing larger can be sent from here;
  * one step at a time: a press while the last step has not finished is refused (`refusal`), never queued;
  * a press enters EXEC by itself when the robot is not in it (the user's decision D4, as "Go to" does);
  * the speed is the card's own percent of the joint limits (1 .. MAX_SPEED_PCT: the planner runs a linear move at
    no more than that share, motion/trajectory_planner.py CARTESIAN_MOVE_MAX_SPEED_SCALE), the speed override on top.

`press` runs on the sender's own thread (`submit_async`), not the page's ordered queue: it waits for the step to
finish, and Disable or a jog stop must never sit behind that wait. What happened is told as a toast and kept in the
step's `last` text. Nothing here imports NiceGUI or draws: `nicegui_test.py` keeps only widgets and colours.
"""
from __future__ import annotations

import gui_page_core as page_core

FRAMES = ("base", "tool")           # the axes a step follows: the robot's base, or the tool's own
AXES = ("X", "Y", "Z")
STEPS_MM = (0.1, 1.0, 5.0, 10.0)    # a step along an axis; the largest is the most this card sends
STEPS_DEG = (0.1, 1.0, 5.0)         # a step about an axis
DEFAULT_MM, DEFAULT_DEG = 1.0, 1.0
MIN_SPEED_PCT, MAX_SPEED_PCT, DEFAULT_SPEED_PCT = 1, 20, 10
MODES_FROM = ("IDLE", "JOG", "EXEC")    # a step may start from these; from the others (homing, streaming, ...) not
START_GRACE_S = 3.0                 # a step whose job never started (no connection to the executor) stops
                                    # counting as under way after this

# A planner refusal in plain words (the codes: robotclient's move_linear_rel_world, "Errors").
WHY = {
    "IK_TARGET_UNREACHABLE": "the arm cannot reach that far",
    "IK_PARTIAL_PATH": "the arm cannot reach a point on the way",
    "IK_MARGIN_VIOLATION": "a joint would pass its limit",
    "JOINT_LIMIT": "a joint would pass its limit",
    "IK_BRANCH_JUMP": "the arm would have to flip its wrist or elbow on the way (too close to a singularity)",
    "CARTESIAN_PATH_DEVIATION": "the tool would leave the straight line (too close to a singularity)",
    "SELF_COLLISION": "the arm would come too close to itself",
    "ZONE_LIMIT": "the step would enter a safety zone",
    "CONTROL_HELD": "another client holds control of the robot",
    "STOPPED": "stopped",
    "ABORTED": "cancelled: the robot left EXEC or an earlier command failed",
}


def new_step() -> dict:
    """One page's step jog: the frame, the selected step of each kind, the speed, whether a step is under way
    (`busy`: sent and not finished; `started`: its job runs; `sent_at`: the page's clock at the press) and the last
    result as text (`last`). A new page starts at the defaults."""
    return {"frame": FRAMES[0], "mm": DEFAULT_MM, "deg": DEFAULT_DEG, "speed": float(DEFAULT_SPEED_PCT),
            "busy": False, "started": False, "sent_at": 0.0, "last": ""}


def set_frame(step, frame) -> bool:
    """Choose the base or the tool frame; False (nothing changed) for any other value."""
    if frame not in FRAMES:
        return False
    step["frame"] = frame
    return True


def set_size(step, turn, size) -> bool:
    """Choose the step along (turn False, mm) or about (turn True, deg) an axis; False for a size not on the list."""
    sizes = STEPS_DEG if turn else STEPS_MM
    if isinstance(size, bool) or size not in sizes:
        return False
    step["deg" if turn else "mm"] = float(size)
    return True


def set_speed(step, percent):
    """The card's speed, a whole percent held to MIN_SPEED_PCT .. MAX_SPEED_PCT; returns it, or None (nothing
    changed) for what is not a number."""
    if isinstance(percent, bool):
        return None
    try:
        number = float(percent)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    step["speed"] = float(min(max(round(number), MIN_SPEED_PCT), MAX_SPEED_PCT))
    return step["speed"]


def step_vector(axis, sign, turn, size) -> list:
    """The six numbers of the relative move, [dx, dy, dz (m), drx, dry, drz (deg)]: `size` mm along axis 0 / 1 / 2,
    or `size` degrees about it, in the direction `sign` (+1 / -1). ValueError for an axis, a sign or a size this
    card does not have."""
    if isinstance(axis, bool) or axis not in (0, 1, 2):
        raise ValueError(f"axis must be 0, 1 or 2; got {axis!r}")
    if isinstance(sign, bool) or sign not in (1, -1):
        raise ValueError(f"sign must be +1 or -1; got {sign!r}")
    if isinstance(size, bool) or size not in (STEPS_DEG if turn else STEPS_MM):
        raise ValueError(f"no such step: {size!r} {'deg' if turn else 'mm'}")
    vector = [0.0] * 6
    if turn:
        vector[3 + axis] = sign * float(size)
    else:
        vector[axis] = sign * float(size) / 1000.0
    return vector


def describe(step, axis, sign, turn) -> str:
    """The step in words, as the buttons and the result line name it: "X+ 1 mm (base)", "Rz- 5 deg (tool)"."""
    size = step["deg"] if turn else step["mm"]
    return (f"{'R' if turn else ''}{AXES[axis] if not turn else AXES[axis].lower()}{'+' if sign > 0 else '-'} "
            f"{size:g} {'deg' if turn else 'mm'} ({step['frame']})")


def under_way(page, step) -> bool:
    """A step of this page was sent and has not finished. A step whose job never started — the sender had no
    connection to the executor and dropped it — counts for START_GRACE_S only, so the card cannot stay locked."""
    if not step["busy"]:
        return False
    return step["started"] or page["clock"]() - step["sent_at"] < START_GRACE_S


def refusal(page, shared, step, program_running=False):
    """Why a step cannot be sent now, in words — or None when it can. Read from the robot's shared memory and this
    page's own step; the planner and the executor's control rules still have the last word on what is sent."""
    if under_way(page, step):
        return "The last step has not finished."
    if program_running:
        return "A block program is running."
    if shared.robot_state.get() != "ENABLED":
        return "The robot is not enabled."
    if shared.homed_state.get() != "HOMED":
        return "The robot is not homed."
    if int(shared.rti["error_active"][0]):
        return "The robot has an error: clear it first."
    mode = shared.robot_mode.get()
    if mode not in MODES_FROM:
        return f"Not from {mode} mode."
    if mode == "EXEC" and float(shared.rti["exec_samples_remaining"][0]) > 0.0:
        return "The robot is moving."
    return None


def explain(exc) -> str:
    """A failed step in plain words: the planner's or the executor's code through WHY, else the error's own text."""
    failures = getattr(exc, "failures", None)
    code = failures[0].get("code") if failures else getattr(exc, "code", None)
    if code in WHY:
        return WHY[code]
    if failures:
        return f"{code}: {failures[0].get('message', '')}".strip(": ")
    return str(exc) or type(exc).__name__


def press(page, step, shared, axis, sign, turn, program_running=False) -> bool:
    """One press: send the selected step, or say why not. True when a step was sent.

    A refusal (`refusal`) is a warning toast and nothing is sent. Otherwise the step is marked busy and one job goes
    to the sender's own thread: EXEC first when the robot is not in it, the one relative move at the card's speed,
    then the wait for it to finish. Its end — done, or why not (`explain`) — is a toast and the step's `last`; busy
    is cleared whatever happened. Counts as a person's action."""
    why = refusal(page, shared, step, program_running)
    if why is not None:
        page_core.toast(page, why, "warning")
        return False
    vector = step_vector(axis, sign, turn, step["deg"] if turn else step["mm"])
    name, frame, speed = describe(step, axis, sign, turn), step["frame"], step["speed"]

    def _step(robot):
        step["started"] = True
        try:
            if (robot.get_status() or {}).get("mode") != "EXEC":
                robot.enter_exec_mode(wait=True)
            move = robot.move_linear_rel_tool if frame == "tool" else robot.move_linear_rel_world
            move(*vector, angle_unit="deg", speed=speed)
            robot.wait_idle()
            step["last"] = f"{name}: done"
        except Exception as exc:                    # every failure is told; the sender must not also raise it
            step["last"] = f"{name}: not done — {explain(exc)}"
            page_core.toast(page, step["last"], "negative")
        finally:
            step["busy"] = False

    step["busy"], step["started"], step["sent_at"] = True, False, page["clock"]()
    step["last"] = f"{name}: moving"
    page_core.mark_active(page)
    page_core.page_sender(page).submit_async(_step, "cartesian_step")
    return True
