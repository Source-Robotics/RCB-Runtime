"""The dashboard's "Restart the runtime…" button and the banner that asks for it (2026-11-28, utility/runtime_restart.py).

The user, connecting a second and a third arm: the procedure should be unplug, plug, clear errors, home — from the
dashboard. RTI must restart after an arm swap (it loads each drive's Kt and runs its start-up checks only at start) and
after a flash from the Firmware tab (it re-sends the robot XML's settings only at start). The banner (on every page,
above the tabs) shows when the drives connected now are not the ones RTI started with; the button is on it, in System
Info and in the Firmware tab.

The button asks first (the arm goes limp ~0.1 s after RTI stops: parked or supported; homing is cleared), refuses
while the arm is ENABLED (the supervisor refuses too) or in a simulated run (no supervisor), then writes the request
the supervisor takes within ~2 s (utility/runtime_restart.py). The page stays; RTI is back within a few seconds (measured 2 s, 2026-11-28).
"""
import logging

from nicegui import ui

import project_paths
from utility import runtime_restart as rr

logger = logging.getLogger("gui")

CONFIRM = ("RTI stops and starts again (a few seconds). The arm goes LIMP about 0.1 s after RTI stops — it must be parked "
           "or supported. Homing is cleared: home the arm afterwards. RTI then loads the connected drives: their torque "
           "constants, the robot XML's settings, its start-up checks.")


def _get(shared, name):
    s = getattr(shared, name, None)
    try:
        return s.get() if s is not None else None
    except Exception:
        return None


def refusal(shared_data) -> str | None:
    """Why the runtime cannot be restarted from here now, or None."""
    if project_paths.SIMULATION or _get(shared_data, "sim_mode") == "ON":
        return "a simulated run: no supervisor here — stop the simulated run and start it again"
    if _get(shared_data, "robot_state") == "ENABLED":
        return "the arm is ENABLED: park it (or support it) and Disable it first"
    return None


def ask_restart(shared_data, who: str, path=None) -> tuple:
    """(ok, text): the request written for the supervisor, or why not."""
    why = refusal(shared_data)
    if why:
        return False, f"Not restarted: {why}."
    try:
        rr.request(who, path=path)
    except OSError as exc:
        logger.exception("restart request not written")
        return False, f"Not restarted: the request could not be written ({exc})."
    logger.info("runtime restart requested from the dashboard (%s)", who)
    return True, "Restart requested: RTI stops within ~2 s and is back a few seconds later. Home the arm afterwards."


def add_restart_button(shared_data, who: str = "dashboard", label: str = "Restart the runtime…", path=None):
    """The button + its confirmation dialog. Returns the button."""
    def confirmed(dlg):
        dlg.close()
        ok, text = ask_restart(shared_data, who, path=path)
        ui.notify(text, type="positive" if ok else "warning", multi_line=True, timeout=8000)

    def open_dialog():
        why = refusal(shared_data)
        if why:
            ui.notify(f"Not restarted: {why}.", type="warning", multi_line=True)
            return
        with ui.dialog() as dlg, ui.card().classes("max-w-lg"):
            ui.label("Restart the runtime?").classes("text-lg font-bold")
            ui.label(CONFIRM).classes("text-sm")
            with ui.row().classes("gap-2 mt-2"):
                ui.button("The arm is parked: restart", icon="restart_alt",
                          on_click=lambda: confirmed(dlg)).props("color=warning")
                ui.button("Cancel", on_click=dlg.close).props("flat")
        dlg.open()

    return ui.button(label, icon="restart_alt", on_click=open_dialog).props("outline color=warning size=sm")


def add_arm_changed_banner(shared_data, joint_num: int):
    """A banner (hidden until needed) with the restart button. Returns its refresh function, for a timer."""
    with ui.row().classes("w-full items-center gap-3 px-3 py-2 bg-orange-100 text-orange-900") as banner:
        ui.icon("swap_horiz").classes("text-2xl")
        text = ui.label("").classes("text-sm font-semibold")
        add_restart_button(shared_data, who="dashboard (the arm-changed banner)")
    banner.set_visibility(False)

    def refresh():
        why = rr.arm_changed(shared_data, joint_num)
        if why:
            text.set_text(why[0].upper() + why[1:])
        banner.set_visibility(bool(why))
    refresh.banner, refresh.text = banner, text          # for the net (test_runtime_restart.py)
    return refresh
