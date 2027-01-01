"""The Cartesian step jog on the dashboard — without the look (2026-12-25, TODO/cartesian_step_jog_and_limits_plan.md).

One press moves the tool by one small step along an axis (millimetres) or about it (degrees), in a straight line,
and stops: `press` sends ONE relative linear move through EXEC — `robot.move_linear_rel_world` for the base frame,
`robot.move_linear_rel_tool` for the tool frame — so every check a program's move gets applies (joint limits,
self-collision, zones, singularities, the speed override). A turn is about the axis THROUGH the tool centre point.

A HELD button repeats the step (2026-12-26, the user: "add hold-to-repeat"): `hold_down` makes the first step at once;
when a step has finished and the same button is still down — it has been down for HOLD_REPEAT_AFTER_S (a tap is ONE
step) and its keep-alives from the browser are no older than HOLD_ALIVE_S (`hold_alive`; gui_cart_step_hold.py) — the
next step follows, each one its own checked move that stops. Letting go (`hold_up`), a lost connection, a step that
fails, the robot no longer ready or a block program starting ends it: the step under way finishes, nothing follows.

The card's own rules:
  * the steps are the listed ones (STEPS_MM, STEPS_DEG): nothing larger can be sent from here;
  * one step at a time: a press while the last step has not finished is refused (`refusal`), never queued;
  * a joint that is already OUTSIDE its software limits (pushed there by hand in freedrive) is said in plain words
    and nothing is sent (`limit_refusal`): the planner refuses every straight-line move from such a pose at its very
    first point, and that refusal cancels motion until Clear errors. The joint jog brings the joint back in;
  * a press enters EXEC by itself when the robot is not in it (the user's decision D4, as "Go to" does);
  * the speed is the card's own percent of the joint limits (1 .. MAX_SPEED_PCT), the speed override on top.
    MAX_SPEED_PCT is the CARD's top speed for a step: it was the planner's cap on linear moves until that cap went
    (2027-01-01) and stays 20 for steps.

`press` runs on the sender's own thread (`submit_async`), not the page's ordered queue: it waits for the step to
finish, and Disable or a jog stop must never sit behind that wait. What happened is told as a toast and kept in the
step's `last` text. Nothing here imports NiceGUI or draws: `nicegui_test.py` keeps only widgets and colours.
"""
from __future__ import annotations

import math
import time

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
HOLD_REPEAT_AFTER_S = 0.5           # a held button repeats its step only once it has been down this long: a tap is
                                    # ONE step, however fast the step itself is
HOLD_ALIVE_S = 0.6                  # a held button whose keep-alives stopped this long ago counts as released (the
                                    # browser sends one every 0.2 s: gui_cart_step_hold.ALIVE_MS)
HOLD_POLL_S = 0.02                  # how often a finished step looks whether its button is still down
LIMIT_TOLERANCE_RAD = 1e-9          # how far past a software limit still counts as inside: the planner's own
                                    # tolerance on a linear move's points (motion/ik_path.py _check_limits)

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
    (`busy`: sent and not finished; `started`: its job runs; `sent_at`: the page's clock at the press), the last
    result as text (`last`) and the button held down (`held`: (axis, sign, turn) or None; `held_since`: the page's
    clock when it went down; `held_at`: at its last keep-alive). A new page starts at the defaults."""
    return {"frame": FRAMES[0], "mm": DEFAULT_MM, "deg": DEFAULT_DEG, "speed": float(DEFAULT_SPEED_PCT),
            "busy": False, "started": False, "sent_at": 0.0, "last": "",
            "held": None, "held_since": 0.0, "held_at": 0.0}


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


def _running(program_running) -> bool:
    """Whether a block program runs: `program_running` is the answer, or a function that gives it now."""
    return bool(program_running() if callable(program_running) else program_running)


def robot_refusal(shared):
    """Why the ROBOT cannot take a step now, in words — or None: not enabled, not homed, an error, a mode a step
    cannot start from, EXEC still playing a move. Read from the robot's shared memory."""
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


def limit_refusal(shared, limits):
    """Why a straight-line step cannot START from where the arm is, in words — or None: a joint is outside its
    software limits now. The planner checks every point of a linear move against those limits, the first one — the
    measured pose — included, so from such a pose it refuses every step (IK_MARGIN_VIOLATION), even one that would
    bring the joint back in; this says so before anything is sent, and names the joint.

    `limits`: (lows, highs) in rad, one per joint — the robot XML's software limits, the ones the planner's robot
    model carries; None = not looked at. A joint within LIMIT_TOLERANCE_RAD of a limit counts as inside, as for the
    planner; a reading that is no number is left to the planner. Read from the robot's shared memory."""
    if limits is None:
        return None
    lows, highs = limits
    measured = shared.joint["joint_position"]
    outside = []
    for j in range(min(len(lows), len(highs), len(measured))):
        q, low, high = float(measured[j]), float(lows[j]), float(highs[j])
        if q < low - LIMIT_TOLERANCE_RAD or q > high + LIMIT_TOLERANCE_RAD:
            outside.append(f"Joint {j + 1} is outside its limits: {math.degrees(q):.2f} deg, limits "
                           f"{math.degrees(low):.2f} to {math.degrees(high):.2f}.")
    if not outside:
        return None
    return " ".join(outside) + f" Move {'it' if len(outside) == 1 else 'them'} back in with the joint jog first."


def refusal(page, shared, step, program_running=False, limits=None):
    """Why a step cannot be sent now, in words — or None when it can: this page's last step has not finished, a
    block program runs (`program_running`: True / False, or a function that says so now), the robot cannot take
    one (`robot_refusal`), or a joint is outside its software limits (`limit_refusal`; `limits` as there). The
    planner and the executor's control rules still have the last word on what is sent."""
    if under_way(page, step):
        return "The last step has not finished."
    if _running(program_running):
        return "A block program is running."
    return robot_refusal(shared) or limit_refusal(shared, limits)


def button_from(args):
    """The step button a browser event names, as (axis, sign, turn) — or None for anything that is no step button.
    `args`: what gui_cart_step_hold.py's script sent, {"turn": 0 / 1, "axis": 0 / 1 / 2, "sign": 1 / -1} (alone or
    as the only item of a list)."""
    if isinstance(args, (list, tuple)) and len(args) == 1:
        args = args[0]
    if not isinstance(args, dict):
        return None
    turn, axis, sign = args.get("turn"), args.get("axis"), args.get("sign")
    if any(isinstance(value, bool) or not isinstance(value, int) for value in (turn, axis, sign)):
        return None
    if turn not in (0, 1) or axis not in (0, 1, 2) or sign not in (1, -1):
        return None
    return axis, sign, bool(turn)


def holding(page, step, button) -> bool:
    """`button` — (axis, sign, turn) — is the one held down, and its last keep-alive is younger than HOLD_ALIVE_S."""
    return step["held"] == button and page["clock"]() - step["held_at"] < HOLD_ALIVE_S


def repeat_due(page, step, button) -> bool:
    """After a finished step: True when `button` is still held and has been down for HOLD_REPEAT_AFTER_S — waited
    for, while it stays held (a step shorter than that must not repeat under a tap). False as soon as it is not held.
    Waits with the page's "sleep" when it has one (tests), else time.sleep."""
    sleep = page.get("sleep") or time.sleep
    while holding(page, step, button):
        if page["clock"]() - step["held_since"] >= HOLD_REPEAT_AFTER_S:
            return True
        sleep(HOLD_POLL_S)
    return False


def hold_down(page, step, shared, axis, sign, turn, program_running=False, limits=None) -> bool:
    """A step button went down: one step now (`press`), and the button is remembered as held so that the step
    repeats while it stays down. True when the step was sent; a refused press starts no hold. `program_running`,
    `limits`: as `press`'s."""
    now = page["clock"]()
    step["held"], step["held_since"], step["held_at"] = (axis, sign, bool(turn)), now, now
    sent = press(page, step, shared, axis, sign, turn, program_running, limits)
    if not sent:
        step["held"] = None
    return sent


def hold_alive(page, step, axis, sign, turn) -> bool:
    """A keep-alive of a held button: True (and the hold lives on) when it is the button that is held."""
    if step["held"] != (axis, sign, bool(turn)):
        return False
    step["held_at"] = page["clock"]()
    return True


def hold_up(step):
    """The held button was released (or the browser can no longer tell): the step under way finishes, none follows."""
    step["held"] = None


def explain(exc) -> str:
    """A failed step in plain words: the planner's or the executor's code through WHY, else the error's own text."""
    failures = getattr(exc, "failures", None)
    code = failures[0].get("code") if failures else getattr(exc, "code", None)
    if code in WHY:
        return WHY[code]
    if failures:
        return f"{code}: {failures[0].get('message', '')}".strip(": ")
    return str(exc) or type(exc).__name__


def press(page, step, shared, axis, sign, turn, program_running=False, limits=None) -> bool:
    """One press: send the selected step, or say why not. True when a step was sent.

    A refusal (`refusal`) is a warning toast and nothing is sent. Otherwise the step is marked busy and one job goes
    to the sender's own thread: EXEC first when the robot is not in it, the one relative move at the card's speed,
    then the wait for it to finish — and, while this button is held (`hold_down`, `repeat_due`), the robot can still
    take a step (`robot_refusal`, `limit_refusal`) and no block program has started, the same move again. Its end —
    done (with the number of steps when more than one), or why not (`explain`) — is a toast and the step's `last`;
    busy is cleared whatever happened. Counts as a person's action. `program_running`, `limits`: as `refusal`'s."""
    why = refusal(page, shared, step, program_running, limits)
    if why is not None:
        page_core.toast(page, why, "warning")
        return False
    vector = step_vector(axis, sign, turn, step["deg"] if turn else step["mm"])
    name, frame, speed = describe(step, axis, sign, turn), step["frame"], step["speed"]
    button = (axis, sign, bool(turn))

    def _step(robot):
        step["started"] = True
        done = 0
        try:
            if (robot.get_status() or {}).get("mode") != "EXEC":
                robot.enter_exec_mode(wait=True)
            move = robot.move_linear_rel_tool if frame == "tool" else robot.move_linear_rel_world
            while True:
                move(*vector, angle_unit="deg", speed=speed)
                robot.wait_idle()
                done += 1
                if (not repeat_due(page, step, button) or _running(program_running)
                        or robot_refusal(shared) is not None or limit_refusal(shared, limits) is not None):
                    break
            step["last"] = f"{name}: done" if done == 1 else f"{name}: done, {done} steps"
        except Exception as exc:                    # every failure is told; the sender must not also raise it
            after = f" after {done} step{'s' if done != 1 else ''}" if done else ""
            step["last"] = f"{name}: not done{after} — {explain(exc)}"
            page_core.toast(page, step["last"], "negative")
        finally:
            step["busy"] = False

    step["busy"], step["started"], step["sent_at"] = True, False, page["clock"]()
    step["last"] = f"{name}: moving"
    page_core.mark_active(page)
    page_core.page_sender(page).submit_async(_step, "cartesian_step")
    return True
