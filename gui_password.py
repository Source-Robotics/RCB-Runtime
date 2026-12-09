"""The login password in the dashboard (2026-12-09): a banner on every page while the factory password is set, a card
in the System Info tab, and the dialog both open to change it. The checks and the change are in
utility/box_password.py (no NiceGUI there).

The user (2026-12-09): "yes i want password change prompt". The image's boxes all start with the same password and SSH
password login on (D7, D8 of the image plan): the banner stays until the password is changed.
"""
from __future__ import annotations

import logging
import threading

from nicegui import run, ui

import project_paths
from utility import box_password as bp

logger = logging.getLogger("gui")

HEAD = "text-sm font-semibold mb-1 text-gray-600 uppercase tracking-wide"
_started = [False]                     # the first check: once per dashboard PROCESS (script mode re-runs the page)


def start_check() -> None:
    """The first is_default() check, off the page's thread; not in a simulated run (the PC's own login)."""
    if _started[0] or project_paths.SIMULATION:
        return
    _started[0] = True
    threading.Thread(target=bp.is_default, daemon=True, name="password-check").start()


def open_change_dialog(on_done=None) -> None:
    st = bp.known_state()
    user = st.get("user") or bp.user_name()
    with ui.dialog() as dlg, ui.card().classes("w-[30rem] max-w-full"):
        ui.label(f"Change the login password of {user}").classes("text-base font-semibold")
        ui.label("It is the password for SSH and for sudo on this box. Keep it somewhere safe: a forgotten password "
                 "can only be reset with a screen and a keyboard on the box, or by flashing the card again."
                 ).classes("text-sm")
        if st.get("default"):
            ui.label(f"The current one is the factory password, {bp.DEFAULT_PASSWORD}.").classes("text-sm")
        cur = ui.input("Current password", password=True, password_toggle_button=True).classes("w-full")
        new = ui.input("New password", password=True, password_toggle_button=True).classes("w-full")
        rep = ui.input("New password again", password=True, password_toggle_button=True).classes("w-full")
        ui.label(f"At least {bp.MIN_LEN} characters. The dashboard is plain HTTP: change the password only on a "
                 f"network you trust.").classes("text-xs text-gray-500")
        msg = ui.label("").classes("text-sm text-negative")

        def close():
            for field in (cur, new, rep):
                field.set_value("")
            dlg.close()

        async def go():
            change_btn.disable()
            msg.set_text("Changing…")
            try:
                ok, text = await run.io_bound(bp.change, cur.value or "", new.value or "", rep.value or "")
            except Exception as exc:  # noqa: BLE001 - said in the dialog, never a broken page
                logger.exception("password change")
                ok, text = False, f"Not changed: {type(exc).__name__}."
            finally:
                change_btn.enable()
            if not ok:
                msg.set_text(text)
                return
            close()
            ui.notify(text, type="positive", timeout=20000)
            if on_done is not None:
                on_done()

        with ui.row().classes("justify-end w-full gap-2"):
            ui.button("Not now", on_click=close).props("flat")
            change_btn = ui.button("Change the password", on_click=go).props("color=primary")
    dlg.open()


def add_password_banner():
    """The banner (hidden until the first check finds the factory password). Returns its refresh, for a timer."""
    start_check()
    with ui.row().classes("w-full items-center gap-3 px-3 py-2 bg-red-100 text-red-900") as banner:
        ui.icon("lock_open").classes("text-2xl")
        ui.label("This robot still has the factory password: anyone on this network can log in to it over SSH."
                 ).classes("text-sm font-semibold")
        ui.button("Change the password…", on_click=lambda: open_change_dialog(refresh)).props("dense color=negative")
    banner.set_visibility(False)

    def refresh():
        banner.set_visibility(bp.known_state().get("default") is True)
    refresh.banner = banner
    return refresh


def status_text(st: dict) -> str:
    user = st.get("user") or "this box's user"
    if not st.get("checked"):
        return "Not checked yet."
    if st.get("default") is True:
        return (f"{user} still has the factory password ({bp.DEFAULT_PASSWORD}). Anyone on this network can log in "
                f"over SSH: change it.")
    if st.get("default") is False:
        return f"{user} has its own password (not the factory one)."
    return f"This box cannot check {user}'s password (no unix_chkpwd): change it over SSH with passwd."


def add_password_card():
    """The System Info card. Returns its refresh."""
    start_check()
    with ui.card().classes("w-full mt-2"):
        ui.label("Login password").classes(HEAD)
        status = ui.label("").classes("text-sm")
        ui.button("Change the password…", icon="password",
                  on_click=lambda: open_change_dialog(refresh)).props("dense")

    def refresh():
        status.set_text(status_text(bp.known_state()))
    ui.timer(2.0, refresh)
    refresh()
    return refresh
