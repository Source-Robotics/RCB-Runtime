"""The continuous Cartesian jog on the dashboard — without the look (2026-12-30, TODO/continuous_cartesian_jog_plan.md C5).

Hold a Cartesian button and the tool moves along a straight line (X / Y / Z) or turns about its centre point
(Rx / Ry / Rz), in the base frame or the tool's own, until the button is let go: `down` sends ONE
`robot.jog_cartesian(axis, direction, speed, frame)` in JOG mode and `up` sends `robot.jog_stop()`. The robot checks
the line ahead of the tool and comes to rest by itself, with planned braking, at a joint limit, at the
self-collision jog margin and where the arm could only crawl (near a singularity); the card then says so and why
(`refresh`, from the number RTI's jog handler leaves in shared memory).

The Cartesian buttons are one set with a switch (KINDS): "continuous" is this module, "step" is
gui_cart_step_core.py (one press = one checked step through EXEC, unchanged). The browser's half is the step's
(gui_cart_step_hold.py: down / still down every 0.2 s / up, a mouse and touch alike).

The card's own rules:
  * a press enters JOG by itself (the user's decision D8): from IDLE directly, from EXEC through IDLE. The mode
    change WAITS for the robot, so it runs on the sender's own thread, where Disable and a stop never sit behind
    it; the jog itself goes through the page's ORDERED queue, as a joint jog does, so a stop can never overtake the
    start it belongs to. A button let go while the mode changed starts nothing;
  * starting is gated: another client holds control, a block program runs, a step has not finished, the robot
    cannot take a jog (not enabled, not homed, an error, a mode a jog cannot start from, EXEC still playing a move:
    gui_cart_step_core.robot_refusal). STOPPING NEVER IS: a release always sends `jog_stop`;
  * the dead-man: each keep-alive of the BROWSER while the button is down becomes one `jog_alive()` (`alive`); the
    executor stops a jog of this connection whose keep-alives stopped for 0.6 s. From the browser, never from a
    server timer, so a lost release or a lost connection stops the tool;
  * the speed is the Jog card's own speed slider: a percent of the jog's top tool speed, the robot XML's
    `<jog_tool_limits>` (`speed_text` says it in mm/s and deg/s).

What happened is the state's `last` text, and a toast when a jog could not start. Nothing here imports NiceGUI or
draws: `nicegui_test.py` keeps only widgets and colours.
"""
from __future__ import annotations

import math

import gui_cart_step_core as step_core
import gui_page_core as page_core

KINDS = ("continuous", "step")      # what a Cartesian button does: move while held, or one step per press
DEFAULT_KIND = "continuous"         # a held button moves the tool (the user, 2026-12-27)
AXIS_NAMES = ("x", "y", "z")        # `jog_cartesian`'s axis of the card's X / Y / Z; a turn about it: "r" + the name

# Why a line ended, in the card's words: one per number of robotics/cart_jog_scout.py's WHY_ list (0 = not ended).
END_WORDS = ("", "a joint limit", "the arm would come too close to itself",
             "the joints would have to move too fast (near a singularity)",
             "the arm cannot move further in this direction", "the longest line one jog can make")
END_LIMIT = 1                       # the reason that names a joint (rti['sc_line'][4]: the joint, from 1)


def new_jog() -> dict:
    """One page's continuous Cartesian jog: the buttons' kind (KINDS), the button held down (`held`: (axis, sign,
    turn) or None), whether its jog was accepted by the robot (`sent`), its name for the result line (`name`) and
    the last result as text (`last`). A new page starts at the default kind with nothing held."""
    return {"kind": DEFAULT_KIND, "held": None, "sent": False, "name": "", "last": ""}


def set_kind(page, state, kind) -> bool:
    """Choose what the Cartesian buttons do; False (nothing changed) for any other value. A jog held at that
    moment is let go first."""
    if kind not in KINDS:
        return False
    up(page, state)
    state["kind"] = kind
    return True


def axis_name(axis, turn) -> str:
    """`jog_cartesian`'s name of the card's axis 0 / 1 / 2: "x" / "y" / "z", or "rx" / "ry" / "rz" for a turn.
    ValueError for an axis this card does not have."""
    if isinstance(axis, bool) or axis not in (0, 1, 2):
        raise ValueError(f"axis must be 0, 1 or 2; got {axis!r}")
    return ("r" if turn else "") + AXIS_NAMES[axis]


def describe(axis, sign, turn, frame) -> str:
    """The jog in words, as the buttons and the result line name it: "X+ (base)", "Rz- (tool)"."""
    name = axis_name(axis, turn)
    return f"{name.capitalize() if turn else name.upper()}{'+' if sign > 0 else '-'} ({frame})"


def speed_text(jog, tool_limits) -> str:
    """The jog's speed at the Jog card's slider, for the card: "20% = 50 mm/s, 30 deg/s". `jog`: the page's jog
    state (gui_jog_core, `speed_pct` a fraction); `tool_limits`: the robot XML's `<jog_tool_limits>` as parsed
    ({"speed": m/s, "turning_speed": rad/s}), None or without a value = this robot has no Cartesian jog."""
    limits = tool_limits or {}
    top, turn = float(limits.get("speed", 0.0)), float(limits.get("turning_speed", 0.0))
    if not (top > 0.0 or turn > 0.0):
        return "this robot has no Cartesian jog set up (the robot XML's <jog_tool_limits>)"
    share = float(jog["speed_pct"])
    return f"{share * 100.0:g}% = {share * top * 1000.0:.3g} mm/s, {math.degrees(share * turn):.3g} deg/s"


def held(state) -> bool:
    """This page holds a continuous Cartesian jog: the idle release must not take control away meanwhile."""
    return state["held"] is not None


def let_go(state) -> bool:
    """The page's browser is gone: forget its held jog. Returns whether one was held (gui_page_core.browser_lost
    then ends the page's channel, and the executor stops the jog that connection started)."""
    was_held = held(state)
    state["held"], state["sent"] = None, False
    return was_held


def refusal(page, shared, step, program_running=False):
    """Why a jog cannot START now, in words — or None when it can: this page's last step has not finished, a block
    program runs (`program_running`: True / False, or a function that says so now), or the robot cannot take one
    (gui_cart_step_core.robot_refusal). RTI and the executor's control rules still have the last word."""
    if step_core.under_way(page, step):
        return "The last step has not finished."
    if program_running() if callable(program_running) else program_running:
        return "A block program is running."
    return step_core.robot_refusal(shared)


def explain(exc) -> str:
    """A jog that could not start, in plain words: the robot's own message (RTI's reason is in it), else the
    error's text."""
    if getattr(exc, "code", None) == "CONTROL_HELD":
        return step_core.WHY["CONTROL_HELD"]
    return str(getattr(exc, "message", "") or exc) or type(exc).__name__


def down(page, state, shared, jog, step, axis, sign, turn, program_running=False) -> bool:
    """A Cartesian button went down in the continuous kind: the tool starts along that axis at the Jog card's speed
    and in the step card's frame, and moves until `up`. True when the start was sent on its way.

    Nothing starts, and False, while another client holds control (the buttons are greyed then) or with a refusal
    (`refusal`: a warning toast). In JOG mode the one `jog_cartesian` goes to the page's ordered queue at once.
    From IDLE or EXEC the mode change runs first, on the sender's own thread (EXEC: through IDLE), and the jog is
    queued when the robot is in JOG and the button is still down. A start that fails — the mode change or the jog,
    refused by the executor or by RTI — is a toast and the state's `last`, and the hold is over. Counts as a
    person's action."""
    if page["control"]["other"]:
        return False
    why = refusal(page, shared, step, program_running)
    if why is not None:
        page_core.toast(page, why, "warning")
        return False
    button = (axis, sign, bool(turn))
    name, frame, speed = describe(axis, sign, turn, step["frame"]), step["frame"], jog["speed_pct"] * 100.0
    wire_axis = axis_name(axis, turn)

    def _failed(exc):
        if state["held"] == button:
            state["held"], state["sent"] = None, False
        state["last"] = f"{name}: not started — {explain(exc)}"
        page_core.toast(page, state["last"], "negative")

    def _jog(robot):
        if state["held"] != button:                 # let go before the start's turn came: nothing starts
            return
        try:
            robot.jog_cartesian(wire_axis, sign, speed, frame)
        except Exception as exc:                    # every failure is told; the sender must not also raise it
            _failed(exc)
            return
        if state["held"] == button:
            state["sent"] = True

    def _enter(robot):
        try:
            if (robot.get_status() or {}).get("mode") == "EXEC":
                robot.enter_idle_mode(wait=True)
            robot.enter_jog_mode(wait=True)
        except Exception as exc:                    # as above
            _failed(exc)
            return
        if state["held"] == button:
            page_core.send(page, _jog, "jog_cartesian")

    state["held"], state["sent"], state["name"], state["last"] = button, False, name, f"{name}: starting"
    page_core.mark_active(page)
    if shared.robot_mode.get() == "JOG":
        page_core.send(page, _jog, "jog_cartesian")
    else:
        page_core.page_sender(page).submit_async(_enter, "enter_jog_mode")
    return True


def alive(page, state, axis, sign, turn) -> bool:
    """A keep-alive of a held button: one `jog_alive()` to the executor when it is the button whose jog the robot
    accepted; True then. Before that there is no jog to keep alive, and nothing is sent."""
    if state["held"] != (axis, sign, bool(turn)) or not state["sent"]:
        return False
    page_core.send(page, lambda robot: robot.jog_alive(), "jog_alive")
    return True


def up(page, state) -> bool:
    """The held button was released (or the browser can no longer tell): `jog_stop`, never gated. True when a
    button was held; with none held nothing is sent, so a pointer passing by stops nobody's jog. A line that had
    already ended by itself keeps its reason in `last`."""
    if state["held"] is None:
        return False
    name = state["name"]
    state["held"], state["sent"] = None, False
    if state["last"] in (f"{name}: starting", f"{name}: moving"):
        state["last"] = f"{name}: stopped"
    page_core.send(page, lambda robot: robot.jog_stop(), "jog_stop")
    return True


def refresh(shared, state) -> str:
    """The card's result line, looked at on every page refresh. While this page's jog is held and accepted it is
    "moving", or — once the tool is at the end of its line (rti['jog_line_setup'][3], set by RTI's jog handler) —
    that it stopped by itself and why, with the joint for a joint limit. Otherwise the last text stays."""
    if state["held"] is not None and state["sent"]:
        why = int(shared.rti["jog_line_setup"][3])
        if 0 < why < len(END_WORDS):
            joint = int(shared.rti["sc_line"][4]) if why == END_LIMIT else 0
            state["last"] = (f"{state['name']}: stopped by itself — {END_WORDS[why]}"
                             + (f" (joint {joint})" if joint > 0 else ""))
        else:
            state["last"] = f"{state['name']}: moving"
    return state["last"]
