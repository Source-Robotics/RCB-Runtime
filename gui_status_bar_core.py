"""What the dashboard's status bar shows and does — without the look.

`values` reads shared memory and gives every readout as the text shown plus what it MEANS (gui_page_core's OK /
WARNING / FAULT / OFF) — never a colour: how a fault looks is the drawing code's choice. `control_values` does the same
for who holds control. The other functions are the bar's actions: each sends one command through the page's channel
(`gui_page_core.send`) or sets one shared-memory signal, and gives back what the page should say about it.

Nothing here imports NiceGUI or draws. `nicegui_test.py` calls these and keeps only widgets and colours; a GUI with
another look calls the same functions (`TODO/gui_redesign_preparation_plan.md`, step 3).

Never greyed, whoever holds control: Disable, Clear Errors, the software E-stop and MOTORS OFF ("lock the queue, never
lock the stop"). Which other controls a page greys while another client holds control is still the page's list.
"""
from __future__ import annotations

import html
import re

import gui_page_core as page_core
from gui_page_core import FAULT, OFF, OK, WARNING

RTI_STALE_REFRESHES = 3         # refreshes without a new loop tick before RTI counts as stopped (~300 ms at 10 Hz)
GO_TO_SPEED_PCT = 20.0          # % of the joint speed limits: a pose move from the dashboard is never a fast one
_MARKDOWN_SPECIALS = re.compile(r"([\\`*_{}\[\]()#+\-.!|~])")


# ── values ───────────────────────────────────────────────────────────────────────────────────────────────────────────

def new_liveness() -> dict:
    """One page's memory for `rti_alive`: the last loop tick seen and for how many refreshes it has stood still."""
    return {"tick": -1, "stale": 0}


def rti_alive(liveness, tick, limit=RTI_STALE_REFRESHES) -> bool:
    """RTI runs: its loop tick moved since the last call, or has stood still for fewer than `limit` calls in a row."""
    if tick != liveness["tick"]:
        liveness["tick"] = tick
        liveness["stale"] = 0
        return True
    liveness["stale"] += 1
    return liveness["stale"] < limit


def mode_status(mode) -> str:
    """What the mode badge means. The names that count as OK are lower case while the robot's modes are upper case, so
    today a mode shows as FAULT when its name holds 'error' and as OFF otherwise — kept exactly as the dashboard did."""
    if mode in ("running", "rti", "active"):
        return OK
    return FAULT if "error" in mode.lower() else OFF


def switch(name, on) -> dict:
    """A compensation switch's readout: its label says the state it is in."""
    return {"text": f"{name} {'ON' if on else 'OFF'}", "on": bool(on)}


def sw_estop_text(on) -> str:
    """The software E-stop button's label: what a press does now."""
    return "Release E-Stop" if on else "SW E-STOP"


def values(shared, liveness) -> dict:
    """Every status bar readout from shared memory: the text as shown and, where it has one, its meaning.

    `liveness` is this page's `new_liveness()`: call once per refresh, RTI counts as stopped after
    RTI_STALE_REFRESHES calls without a new loop tick. The switches (`on`) are the ROBOT's state, never a page's own
    flag: a label then says what a press does on every open page."""
    rti = shared.rti
    alive = rti_alive(liveness, int(rti["loop_tick"][0]))
    mode = shared.robot_mode.get()
    motors_off = mode == "SAFETY_STOP"
    estop = bool(rti["software_estop"][0])
    can_ok = bool(rti["robot_can_connected"][0])
    homed = shared.homed_state.get()
    errors = int(rti["error_active"][0])
    violation = int(rti["safety_violation"][0])
    return {
        "rti": {"text": "RTI: RUNNING" if alive else "RTI: STOPPED", "status": OK if alive else FAULT},
        "motors_off": {"text": "RESTORE MOTORS" if motors_off else "MOTORS OFF", "on": motors_off},
        "sw_estop": {"text": sw_estop_text(estop), "on": estop},
        "gravity_comp": switch("Grav Comp", rti["gravity_comp_enabled"][0] > 0.5),
        "inertia_comp": switch("Inertia", rti["inertia_comp_enabled"][0] > 0.5),
        "coriolis_comp": switch("Coriolis", rti["coriolis_comp_enabled"][0] > 0.5),
        "can": {"text": "ROBOT: CONNECTED" if can_ok else "ROBOT: NO CAN", "status": OK if can_ok else FAULT},
        "mode": {"text": f"MODE: {mode}", "name": mode, "status": mode_status(mode)},
        "payload": {"text": (f"RTI: {rti['payload_mass'][0]:.3f} kg @ ({rti['payload_com_x'][0]*1000:.0f}, "
                             f"{rti['payload_com_y'][0]*1000:.0f}, {rti['payload_com_z'][0]*1000:.0f}) mm")},
        "state": {"text": f"STATE: {shared.robot_state.get()}"},
        "homed": {"text": homed, "status": OK if homed == "HOMED" else WARNING},
        "simulation": shared.sim_mode.get() == "ON",
        "errors": {"text": f"ERR: {errors}", "count": errors, "status": FAULT if errors else OK},
        "safety": {"text": "SAFETY: STOP" if violation else "SAFETY: OK", "violation": violation,
                   "status": FAULT if violation else OK},
        "command": {"text": f"CMD: {shared.robot_command.get()}"},
        "recipe": {"text": f"Recipe: {shared.active_recipe.get()}"},
    }


def control_values(state) -> dict:
    """Who holds control, for the status bar. `state` is what `gui_page_core.refresh_control` returned.

    `can_take`: another client holds control (offer Take control); `can_release`: this page does (offer Release);
    `locked`: another client holds it, so this page's owned controls and its jog card are shown as unavailable."""
    if not state["connected"]:
        text, status = "CONTROL: —", OFF
    elif state["holder"] is None:
        text, status = "CONTROL: free", OFF
    elif state["mine"]:
        text, status = "CONTROL: YOU", OK
    else:
        text, status = f"CONTROL: {state['holder']}", WARNING
    return {"text": text, "status": status, "can_take": state["other"], "can_release": state["mine"],
            "locked": state["other"]}


def motion_settings_text(settings) -> str:
    """The session's motion settings every queued move starts from (review P8), as one line; a dash before the page
    has a connection. `settings` is `gui_page_core.motion_settings`'s dict or None."""
    if not settings:
        return "moves: —"
    pd = " · PD" if settings.get("control_mode") == "pd" else ""     # PID, the normal, is not named
    return (f"moves: {settings.get('speed', 0):g} % · blend {settings.get('blend', 0):g} % · "
            f"{settings.get('profile')} · {settings.get('completion_policy')}{pd}")


# ── actions: enable, modes, control ──────────────────────────────────────────────────────────────────────────────────

def enable(page):
    page_core.send(page, lambda robot: robot.enable(), "enable")


def disable(page):
    page_core.send(page, lambda robot: robot.disable(), "disable")


def home(page):
    page_core.send(page, lambda robot: robot.home(), "home")


def enter_exec(page):
    page_core.send(page, lambda robot: robot.enter_exec_mode(), "enter_exec_mode")


def exit_exec(page):
    page_core.send(page, lambda robot: robot.enter_idle_mode(), "enter_idle_mode")


def release_control(page):
    page_core.send(page, lambda robot: robot.release_control(), "release_control")


def takeover_question(page, shared) -> dict:
    """What to ask before taking control from its holder: the dialog's `text` (Markdown), whether someone at the
    control box must agree (`gate`), and the note to show while waiting (`waiting`).

    The holder's label is a client's own name: escaped so that it shows as plain text (raw HTML in a name passed
    through, review G9 2026-11-20). Taking control does NOT stop what the holder already queued, and the text says so."""
    holder = page["control"]["holder"] or "another client"
    holder = _MARKDOWN_SPECIALS.sub(r"\\\1", html.escape(str(holder), quote=False))
    gate = force_confirm_enabled(shared)
    text = (f"**{holder}** holds control and may be running a program.\n\n"
            "Taking control does **not** stop anything it already queued — press Stop "
            "first if that matters."
            + ("\n\nThe **control box will ask for confirmation**: hold B2 to allow, "
               "tap B1 to deny. This waits up to 20 s." if gate else
               "\n\nTakeover approval is OFF, so this takes effect immediately."))
    return {"text": text, "gate": gate,
            "waiting": "Waiting for approval at the control box…" if gate else "Taking control…"}


def force_confirm_enabled(shared) -> bool:
    """Takeover approval as the ROBOT has it: a forced takeover needs B2 held on the control box."""
    return bool(float(shared.rti["force_confirm_enabled"][0]) >= 0.5)


def force_confirm_label(on) -> str:
    return "Takeover approval ON" if on else "Takeover approval OFF"


def set_force_confirm(page, on):
    """Switch takeover approval. Returns (message, kind) for the page to show."""
    page_core.send(page, lambda robot: robot.set_force_confirm(on), "set_force_confirm")
    if on:
        return ("Takeover approval ON: taking control away from a program that holds it now needs "
                "B2 held on the control box.", "positive")
    return ("Takeover approval OFF: any program or PC on the network can take control away "
            "from another at once, without anyone at the robot agreeing.", "warning")


# ── actions: the stops ───────────────────────────────────────────────────────────────────────────────────────────────

def clear_errors(page, shared):
    """Signal RTI to wipe the error latch; errors still active latch again at the next tick.

    Two ways on purpose: the shared-memory signal works with the executor down, and the executor's clear_errors is the
    only thing that clears a MOTION ABORT. RTI may see two clears in a row — harmless. Not sent as a person's action
    (`page_sender().submit`, not `send`): clearing errors does not make this page claim the idle clock."""
    shared.clear_error_signal.set("1")
    page_core.page_sender(page).submit(lambda robot: robot.clear_errors(wait=False), "clear_errors")


def toggle_sw_estop(shared) -> bool:
    """Assert the software E-stop if it is off, release it if it is on. Written straight to shared memory, where RTI
    reads it: it works with the executor down. Returns the new state."""
    current = int(shared.rti["software_estop"][0])
    shared.rti["software_estop"][0] = 0 if current else 1
    return bool(shared.rti["software_estop"][0])


def motors_are_off(shared) -> bool:
    """The arm is in SAFETY_STOP: every motor commanded with nothing, so MOTORS OFF now means RESTORE."""
    return shared.robot_mode.get() == "SAFETY_STOP"


def cut_motors(page):
    """SAFETY_STOP: no position loop, no speed loop, no holding torque — THE ARM GOES LIMP AND FALLS. The page asks
    first; this only sends."""
    page_core.send(page, lambda robot: robot.safety_stop(), "safety_stop")


def restore_motors(page):
    page_core.send(page, lambda robot: robot.release_safety_stop(), "release_safety_stop")


# ── actions: compensation switches, payload ──────────────────────────────────────────────────────────────────────────

def toggle_gravity_comp(page, shared) -> bool:
    """Ask for the opposite of the ROBOT's gravity compensation (not of a page flag: after a reload, or on a second
    page, a click sent the same state again — review G4). Returns what was asked for."""
    enabled = not (shared.rti["gravity_comp_enabled"][0] > 0.5)
    page_core.send(page, lambda robot: robot.set_gravity_comp(enabled), "gravity_comp")
    return enabled


def toggle_inertia_comp(page, shared) -> bool:
    """Ask for the opposite of the robot's inertia feedforward. Returns what was asked for."""
    enabled = not (shared.rti["inertia_comp_enabled"][0] > 0.5)
    page_core.send(page, lambda robot: robot.set_inertia_comp(enabled), "inertia_comp")
    return enabled


def toggle_coriolis_comp(page, shared) -> bool:
    """Ask for the opposite of the robot's Coriolis feedforward. Returns what was asked for."""
    enabled = not (shared.rti["coriolis_comp_enabled"][0] > 0.5)
    page_core.send(page, lambda robot: robot.set_coriolis_comp(enabled), "coriolis_comp")
    return enabled


def set_payload(page, mass_kg, com_mm) -> str:
    """Declare the part the gripper holds: its mass in kg and its centre of mass in the TOOL frame, in mm (metres on
    the wire). An empty field counts as 0. Returns the message to show."""
    mass = float(mass_kg or 0.0)
    com = tuple(float(value or 0.0) / 1000.0 for value in com_mm)
    page_core.send(page, lambda robot: robot.set_payload(mass, com), "set_payload")
    return f"Payload {mass:.3f} kg at ({com[0]*1000:.0f}, {com[1]*1000:.0f}, {com[2]*1000:.0f}) mm requested"


# ── actions: named poses ─────────────────────────────────────────────────────────────────────────────────────────────

def named_poses(xml_cfg) -> dict:
    """The robot XML's named poses in degrees ({} when it has none or they cannot be read)."""
    from robotics.named_poses import named_poses_deg
    try:
        return named_poses_deg(xml_cfg or {})
    except (KeyError, TypeError, ValueError):
        return {}


def go_to_refusal(shared, poses, name):
    """Why a move to the named pose cannot start, as (message, kind) — or None when it can."""
    if poses.get(name) is None:
        return f"This robot has no named pose {name!r}.", "warning"
    if shared.homed_state.get() != "HOMED":
        return "The robot is NOT HOMED, so it cannot be moved to a pose. Home it first.", "negative"
    return None


def go_to_question(name, pose, speed_pct=GO_TO_SPEED_PCT):
    """What to ask before the move, as (title, text): the target in degrees and the speed."""
    pretty = ", ".join(f"{v:.1f}" for v in pose)
    return (f"Move the arm to {name}?",
            f"Target (degrees): {pretty}\nSpeed: {speed_pct:.0f} % of the joint limits.\n\n"
            "The arm will move. Make sure its path is clear.")


def go_to_pose(page, name, speed_pct=GO_TO_SPEED_PCT):
    """Move to a named pose: EXEC first if the robot is not in it, then the move at `speed_pct`."""
    def _go(robot):
        if (robot.get_status() or {}).get("mode") != "EXEC":
            robot.enter_exec_mode(wait=True)
        robot.move_to_named_pose(name, speed=speed_pct)
    page_core.send(page, _go, f"move_to_named_pose({name})")
