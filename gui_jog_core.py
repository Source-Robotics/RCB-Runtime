"""The dashboard's jog card: its settings, what a press and a release do, what it shows — without the look.

One plain dict per page (`new_jog`), never kept at module level (see gui_page_core): the jog settings as the robot has
them, and whether this page holds a jog. Starting a jog is gated by who holds control; STOPPING NEVER IS — a release,
a joystick let go or a pointer leaving the button always sends `jog_stop`, also when control changed hands mid-press.

What stays the drawing code's job (function that hides in the look, `TODO/gui_redesign_preparation_plan.md` §3):
a jog control carries the class `rcb-jog` (the browser's keep-alive finds it by that), a button starts on mousedown
and stops on mouseup AND mouseleave, nothing may move under a held button, and the card is dimmed with opacity, never
`pointer-events: none` (the release must still arrive).

Nothing here imports NiceGUI or draws.
"""
from __future__ import annotations

import math

import gui_page_core as page_core

PROFILE_NAMES = {0: "trapezoidal", 1: "scurve"}       # rti['jog_profile_idx']
CONTROL_NAMES = {0: "pid", 1: "pd"}                   # rti['jog_control_mode']
JOYSTICK_DEADZONE = 0.04                              # a deflection below this fraction of full range is "centred"


def new_jog(shared, joint_base) -> dict:
    """One page's jog state. The settings are read from shared memory, so a fresh page shows what RTI has now (the XML
    defaults at boot, or what was last set); a setting RTI has not written yet (0: RTI not started) gets the XML's
    usual default, so the card is usable on its own.

    `joint_base` is added to a joint's index (0 = J1) to get the number the client's `jog` takes: 1 since command
    protocol 4, 0 before — the page passes the one of the client module it has loaded."""
    rti = shared.rti
    speed = float(rti["jog_speed_pct"][0])
    accel = float(rti["jog_accel_time"][0])
    jerk = float(rti["jog_jerk_factor"][0])
    return {
        "joint_base": joint_base,
        "speed_pct": 0.20 if speed <= 0.0 else speed,       # a FRACTION of each joint's speed limit (0.20 = 20 %)
        "accel_time": 0.55 if accel <= 0.0 else accel,      # seconds
        "jerk_factor": 3.0 if jerk <= 0.0 else jerk,
        "profile": PROFILE_NAMES.get(int(rti["jog_profile_idx"][0]), "scurve"),
        "control_mode": CONTROL_NAMES.get(int(rti["jog_control_mode"][0]), "pid"),
        "pressed": False,           # a jog button is held on this page
        "joystick": False,          # a joystick is deflected (held still it sends no events, but the joint moves)
    }


# ── a held jog ───────────────────────────────────────────────────────────────────────────────────────────────────────

def held(jog) -> bool:
    """This page holds a jog (a button or a joystick): the idle release must not take control away meanwhile."""
    return bool(jog["pressed"] or jog["joystick"])


def let_go(jog) -> bool:
    """The page's browser is gone: forget its held jog. Returns whether one was held (gui_page_core.browser_lost then
    ends the page's channel, and the executor stops the jog that connection started)."""
    was_held = held(jog)
    if was_held:
        jog["pressed"] = False
        jog["joystick"] = False
    return was_held


def start(page, jog, joint_idx, direction) -> bool:
    """Start jogging joint `joint_idx` (0 = J1) in `direction` (+1 / -1) at the card's speed. Refused, and False,
    while another client holds control. Only the START is gated: see `stop`."""
    if page["control"]["other"]:
        return False
    speed = jog["speed_pct"] * 100.0          # the slider's fraction; jog() takes percent (protocol 2)
    joint = joint_idx + jog["joint_base"]
    page_core.send(page, lambda robot: robot.jog(joint, direction, speed), "jog_set")
    return True


def stop(page):
    """Stop the jog. Never gated by who holds control."""
    page_core.send(page, lambda robot: robot.jog_stop(), "jog_stop")


def button_down(page, jog, joint_idx, direction):
    """A jog button was pressed: the jog starts, and the page remembers the press only if it did."""
    if start(page, jog, joint_idx, direction):
        jog["pressed"] = True


def button_up(page, jog):
    """A jog button was released, or the pointer left it: stop — but only if a button was actually pressed, so that a
    pointer passing over a button sends nothing."""
    if jog["pressed"]:
        jog["pressed"] = False
        stop(page)


def left_button(event) -> bool:
    """A mouse event from the LEFT button (a right press opened the context menu and its release never came: the jog
    ran on — review G3, 2026-11-18). An event without button information counts as left."""
    return not isinstance(getattr(event, "args", None), dict) or event.args.get("button", 0) == 0


def joystick_move(page, jog, x, joint_idx):
    """A joystick moved: `x` from -1.0 (full left) to +1.0 (full right). Inside the dead zone the jog stops (never
    gated); outside it the joint jogs at |x| of full speed, unless another client holds control."""
    if abs(x) < JOYSTICK_DEADZONE:
        jog["joystick"] = False
        stop(page)
        return
    if page["control"]["other"]:
        return          # start/continue is gated; the stop above and joystick_end never are
    jog["joystick"] = True
    direction = 1 if x > 0 else -1
    speed_pct = min(abs(x), 1.0) * 100.0          # jog() takes percent (command protocol 2)
    joint = joint_idx + jog["joint_base"]
    page_core.send(page, lambda robot: robot.jog(joint, direction, speed_pct), "jog_set")


def joystick_end(page, jog):
    """A joystick was let go: stop. Never gated."""
    jog["joystick"] = False
    stop(page)


# ── modes and settings ───────────────────────────────────────────────────────────────────────────────────────────────

def enter(page):
    page_core.send(page, lambda robot: robot.enter_jog_mode(), "enter_jog_mode")


def leave(page):
    page_core.send(page, lambda robot: robot.enter_idle_mode(), "enter_idle_mode")


def set_speed(jog, percent):
    """The speed slider (1-100 %): kept for this page's next jog, nothing is sent."""
    jog["speed_pct"] = percent / 100.0


def set_accel(page, jog, hundredths):
    """The acceleration slider, in hundredths of a second: kept and sent to the robot."""
    seconds = hundredths / 100.0
    jog["accel_time"] = seconds
    page_core.send(page, lambda robot: robot.set_jog_accel(seconds), "jog_accel")


def set_profile(page, jog, profile):
    """'trapezoidal' or 'scurve': sent to the robot."""
    jog["profile"] = profile
    page_core.send(page, lambda robot: robot.set_jog_profile(profile), "jog_profile")


def set_jerk_factor(page, jog, tenths):
    """The jerk slider, in tenths: kept and sent to the robot."""
    factor = tenths / 10.0
    jog["jerk_factor"] = factor
    page_core.send(page, lambda robot: robot.set_jog_jerk_factor(factor), "jog_jerk_factor")


def set_control_mode(page, jog, shared, mode):
    """'pid' or 'pd': sent to the robot. PD needs gravity compensation (RTI refuses it too, robotics/jog.py): then
    nothing is sent and the reason comes back as text, for the page to show and to put its switch back. None = sent."""
    if mode == "pd" and not (shared.rti["gravity_comp_enabled"][0] > 0.5):
        return "PD needs gravity compensation: switch Grav Comp on first"
    jog["control_mode"] = mode
    page_core.send(page, lambda robot: robot.set_jog_control_mode(mode), "jog_control_mode")
    return None


# ── what the card shows ──────────────────────────────────────────────────────────────────────────────────────────────

def speed_text(percent) -> str:
    """The speed slider's label, from the slider's value (percent)."""
    return f"{percent}%"


def accel_text(hundredths) -> str:
    """The acceleration slider's label, from the slider's value (hundredths of a second)."""
    return f"{hundredths / 100.0:.2f}s"


def jerk_text(tenths) -> str:
    """The jerk slider's label, from the slider's value (tenths)."""
    return f"{tenths / 10.0:.1f}×"


def ticks_per_rad(xml_cfg, joints) -> list:
    """Motor encoder ticks per radian of each joint, from the robot XML (encoder bits and gear ratio)."""
    return [(2 ** int(xml_cfg["motor_encoder"][i])) * float(xml_cfg["gear_ratio"][i]) / (2.0 * math.pi)
            for i in range(joints)]


def speed_texts(jog, max_vel_rad, ticks_rad, angle, angle_label) -> list:
    """Each joint's jog speed at the slider's setting, as shown under its buttons: in the page's angle unit
    (`angle`, `angle_label`: gui_page_core's, bound to the page) and in motor ticks per second."""
    texts = []
    for vel, ticks in zip(max_vel_rad, ticks_rad):
        rad_s = jog["speed_pct"] * vel
        texts.append(f"{angle(rad_s):.2f} {angle_label('rad/s')} · {rad_s * ticks:.0f} t/s")
    return texts


def blocked(shared, mode, joints=6) -> list:
    """Per joint: -1 or +1 when the jog handler has blocked that direction at a soft limit, else 0. Only meaningful in
    JOG mode: 0 for every joint in any other."""
    in_jog = mode == "JOG"
    return [int(shared.joint["jog_blocked"][i]) if in_jog else 0 for i in range(joints)]
