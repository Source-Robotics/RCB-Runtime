"""The dashboard's Network card (System Info tab, 2026-12-10): the Ethernet port and the box's own Wi-Fi hotspot.

The user (2026-12-10): "Can it also be made so that we can control hotspot stuff and networking from the GUI
itself??", then "do both A and B":

  Ethernet       the cable, the address and where it came from (the router, the box's own 169.254.x.x when no router
                 answers, or fixed), the gateway and DNS, the box's name address (<host>.local:8081).
                 "Set a fixed address" / "Back to automatic": TRIED first. The box uses it at once, and it is undone
                 by itself after 2 minutes unless Keep is pressed: from the new address, which proves the box can be
                 reached there. A restart also brings the kept setting back; the front panel's "Ethernet to auto"
                 is the way back at the box (utility/ethernet.py, the card image's rcb-network).
  Wi-Fi hotspot  on / off, its name, password (hidden until Show), address and the devices joined; "New password"
                 makes another (whoever had joined has to join again) (utility/hotspot.py, the card image's
                 rcb-hotspot).

The dashboard has no login of its own: whoever can open it can already move the arm, so the hotspot's switch and
password here give nobody more than that. The Ethernet change is the one that can lock a person out: hence the try.
A box without the image's helpers (set up by hand, or an older card) shows what it can and says what it cannot do.
"""
from __future__ import annotations

import ipaddress
import logging
import socket

from nicegui import run, ui

from config.networking import GUI_PORT
from utility import ethernet as eth
from utility import hotspot

logger = logging.getLogger("gui")

HEAD = "text-sm font-semibold mb-1 text-gray-600 uppercase tracking-wide"
SUB = "text-sm font-semibold text-gray-700"
WHO = "dashboard (Network card)"
KIND_TEXT = {"router": "from the router", "auto": "the box's own: no router answered", "fixed": "fixed"}
HOTSPOT_TEXT = {"on": "On", "off": "Off", "starting": "Switching on…", "stopping": "Switching off…",
                "failed": "Error", "none": "Not on this box"}


def page_host() -> str:
    """The address this browser opened the dashboard at ('' when unknown)."""
    try:
        req = getattr(ui.context.client, "request", None)
        return (req.url.hostname or "") if req is not None else ""
    except Exception:  # noqa: BLE001 - only a hint for the texts
        return ""


def addresses_text(addrs: list[dict]) -> str:
    if not addrs:
        return "none"
    return "\n".join(f"{a['address']}/{a['prefix']} ({KIND_TEXT.get(a['kind'], a['kind'])})" for a in addrs)


def setting_text(st: dict) -> str:
    if st.get("mode") == "fixed":
        extra = [f"gateway {st['gateway']}" if st.get("gateway", "-") != "-" else "no gateway",
                 f"DNS {st['dns'].replace(',', ', ')}" if st.get("dns", "-") != "-" else "no DNS"]
        return f"Fixed: {st.get('address', '?')} ({', '.join(extra)})"
    return "Automatic: the router's address, or 169.254.x.x when no router answers"


def try_text(st: dict, host: str) -> str:
    left = int(st.get("try_left", 0))
    clock = f"{left // 60}:{left % 60:02d}"
    back = "its fixed address" if st.get("mode") == "fixed" else "automatic"
    if st.get("trying") == "fixed":
        new = st.get("try_address", "?").split("/")[0]
        where = (f"Open http://{new}:{GUI_PORT} and press Keep there"
                 if host != new else "This page is open at the new address: press Keep")
        return (f"Trying the fixed address {st.get('try_address')}. {where} within {clock}, or the box goes back to "
                f"{back}.")
    return (f"Trying automatic. Find the box's new address on its front panel (IP) or open "
            f"http://{socket.gethostname()}.local:{GUI_PORT}, and press Keep there within {clock}, or the box goes "
            f"back to {back}.")


def add_network_card(is_visible=lambda: True):
    """The System Info card. is_visible(): refresh only while the tab is shown. Returns its refresh."""
    host = page_host()
    has_net = eth.available()
    has_hotspot = hotspot.available()
    busy = {"on": False, "updating": False}
    last = {"st": {}, "live": {}, "hs": {}}

    with ui.card().classes("w-full mt-2"):
        ui.label("Network").classes(HEAD)
        with ui.row().classes("w-full gap-10 items-start flex-wrap"):
            # --- Ethernet ---
            with ui.column().classes("flex-1 min-w-80 gap-1"):
                ui.label("Ethernet").classes(SUB)
                with ui.grid(columns="auto 1fr").classes("gap-x-6 gap-y-1 text-sm"):
                    ui.label("Cable")
                    cable_lbl = ui.label("…")
                    ui.label("Address")
                    addr_lbl = ui.label("…").classes("font-mono whitespace-pre-line")
                    ui.label("Gateway")
                    gw_lbl = ui.label("…").classes("font-mono")
                    ui.label("DNS")
                    dns_lbl = ui.label("…").classes("font-mono")
                    ui.label("By name")
                    ui.label(f"http://{socket.gethostname()}.local:{GUI_PORT}").classes("font-mono")
                    ui.label("Setting")
                    mode_lbl = ui.label("…")
                with ui.column().classes("w-full gap-2 bg-amber-50 border border-amber-300 p-2 rounded") as try_box:
                    try_lbl = ui.label("").classes("text-sm")
                    with ui.row().classes("gap-2"):
                        keep_btn = ui.button("Keep", icon="check").props("color=positive dense")
                        undo_btn = ui.button("Undo now", icon="undo").props("flat dense")
                with ui.row().classes("gap-2") as eth_btns:
                    fixed_btn = ui.button("Set a fixed address…", icon="edit").props("dense")
                    auto_btn = ui.button("Back to automatic…", icon="autorenew").props("flat dense")
                if not has_net:
                    ui.label("This card image cannot change the address (its system is older than 2026-12-10): "
                             "a new card image can.").classes("text-xs text-gray-500")
            # --- Wi-Fi hotspot ---
            with ui.column().classes("flex-1 min-w-80 gap-1"):
                ui.label("Wi-Fi hotspot").classes(SUB)
                if not has_hotspot:
                    ui.label("This box has no hotspot (its system is older than 2026-12-10, or it was set up by "
                             "hand).").classes("text-xs text-gray-500")
                with ui.column().classes("gap-1") as hs_col:
                    with ui.row().classes("items-center gap-3"):
                        hs_switch = ui.switch("Hotspot")
                        hs_state = ui.label("").classes("text-sm")
                    with ui.grid(columns="auto 1fr").classes("gap-x-6 gap-y-1 text-sm items-center"):
                        ui.label("Name")
                        hs_name = ui.label("—").classes("font-mono")
                        ui.label("Password")
                        with ui.row().classes("items-center gap-1"):
                            hs_pass = ui.label("—").classes("font-mono")
                            show_btn = ui.button(icon="visibility").props("flat dense round size=sm")
                            show_btn.tooltip("Show / hide")
                        ui.label("Open")
                        ui.label(f"http://{hotspot.ADDRESS}:{GUI_PORT}").classes("font-mono")
                        ui.label("Joined")
                        hs_joined = ui.label("—")
                    with ui.row().classes("gap-2"):
                        newpass_btn = ui.button("New password…", icon="key").props("flat dense")
                    ui.label("A phone or a laptop joins it and opens the dashboard; it reaches only this box, "
                             "nothing behind it. The box gives no internet: a phone may have to have its mobile "
                             "data off to open the page.").classes("text-xs text-gray-500")
                hs_col.set_visibility(has_hotspot)
                show = {"on": False}

    # --- refresh -----------------------------------------------------------------------------------------------
    def gather():
        return eth.setting(), eth.live(), (hotspot.status() if has_hotspot else {})

    async def refresh(force: bool = False):
        if not force and not is_visible():
            return
        try:
            st, lv, hs = await run.io_bound(gather)
        except Exception:  # noqa: BLE001 - a card that cannot read must not break the page
            logger.exception("network card")
            return
        last.update(st=st, live=lv, hs=hs)
        cable = lv.get("cable")
        cable_lbl.set_text({True: "connected", False: "not connected", None: "no Ethernet port"}[cable])
        addr_lbl.set_text(addresses_text(lv.get("addresses", [])))
        gw_lbl.set_text(lv.get("gateway") or "none")
        dns_lbl.set_text(", ".join(lv.get("dns") or []) or "none")
        trying = "trying" in st
        mode_lbl.set_text(setting_text(st) + (" (kept; the change below is being tried)" if trying else ""))
        try_box.set_visibility(trying)
        if trying:
            try_lbl.set_text(try_text(st, host))
        eth_btns.set_visibility(has_net and not trying)
        auto_btn.set_visibility(st.get("mode") == "fixed")
        for b in (keep_btn, undo_btn, fixed_btn, auto_btn):
            b.set_enabled(not busy["on"])
        if has_hotspot:
            state = hs.get("state", "")
            busy["updating"] = True
            try:
                hs_switch.set_value(state in ("on", "starting"))
            finally:
                busy["updating"] = False
            hs_state.set_text(HOTSPOT_TEXT.get(state, "…") + (f": {hs.get('error')}" if hs.get("error") else ""))
            hs_name.set_text(hs.get("ssid", "—"))
            pw = hs.get("password", "")
            hs_pass.set_text((pw if show["on"] else "•" * len(pw)) if pw else "made when it is first switched on")
            hs_joined.set_text(hs.get("clients", "—") if state == "on" else "—")
            newpass_btn.set_visibility(hotspot.can_new_password())

    async def guarded(fn, *args):
        if busy["on"]:
            ui.notify("A network change is running", type="warning")
            return {}
        busy["on"] = True
        try:
            res = await run.io_bound(fn, *args)
        except Exception as exc:  # noqa: BLE001
            logger.exception("network card")
            res = {"error": f"{type(exc).__name__}: {exc}"}
        finally:
            busy["on"] = False
        if res.get("error"):
            ui.notify(f"Not changed: {res['error']}", type="negative", timeout=15000)
        await refresh(force=True)
        return res

    # --- Ethernet ----------------------------------------------------------------------------------------------
    def open_fixed_dialog():
        lv = last["live"]
        cur = next((a for a in lv.get("addresses", []) if a["kind"] != "auto"), None)
        prefix = cur["prefix"] if cur else 24
        with ui.dialog() as dlg, ui.card().classes("w-[34rem] max-w-full"):
            ui.label("Set a fixed Ethernet address").classes("text-base font-semibold")
            ui.label("The box then always uses this address, with a router or without. Pick one in the same range "
                     "as the other devices (with the mask 255.255.255.0: the same first three numbers), that no other "
                     "device uses, and outside the range the router hands out itself.").classes("text-sm")
            a_in = ui.input("Address", value=(cur["address"] if cur else ""),
                            placeholder="192.168.1.50").classes("w-full")
            m_in = ui.input("Mask", value=str(ipaddress.ip_network(f"0.0.0.0/{prefix}").netmask)).classes("w-full")
            g_in = ui.input("Gateway (the router's address; empty: no internet)",
                            value=lv.get("gateway", "")).classes("w-full")
            d_in = ui.input("DNS servers (usually the router's address; empty: none)",
                            value=", ".join(lv.get("dns") or [])).classes("w-full")
            ui.label("Gateway and DNS are needed only to reach the internet (updates 'From the internet'). The box "
                     "uses the address at once and goes back by itself after 2 minutes unless you press Keep "
                     "from the new address."
                     + (" If the address changes, this page stops answering at the old one: open the new one."
                        if host and host != hotspot.ADDRESS else "")).classes("text-xs text-gray-500")
            msg = ui.label("").classes("text-sm text-negative")

            async def go():
                err, checked = eth.check_fixed(a_in.value, m_in.value, g_in.value, d_in.value)
                if err:
                    msg.set_text(err.capitalize() + ".")
                    return
                dlg.close()
                res = await guarded(eth.try_fixed, checked)
                if not res.get("error"):
                    logger.info("Ethernet: trying the fixed address %s (%s)", checked["cidr"], WHO)

            with ui.row().classes("justify-end w-full gap-2"):
                ui.button("Cancel", on_click=dlg.close).props("flat")
                ui.button("Try it", on_click=go).props("color=primary")
        dlg.open()

    def open_auto_dialog():
        with ui.dialog() as dlg, ui.card().classes("w-[30rem] max-w-full"):
            ui.label("Back to an automatic address?").classes("text-base font-semibold")
            ui.label(f"The box asks the router for an address again, or gives itself a 169.254.x.x address when no "
                     f"router answers. Its address changes: find the new one on the front panel (IP), or open "
                     f"http://{socket.gethostname()}.local:{GUI_PORT}, and press Keep there within 2 minutes, or the "
                     f"box goes back to its fixed address.").classes("text-sm")

            async def go():
                dlg.close()
                res = await guarded(eth.try_auto)
                if not res.get("error"):
                    logger.info("Ethernet: trying automatic (%s)", WHO)

            with ui.row().classes("justify-end w-full gap-2"):
                ui.button("Cancel", on_click=dlg.close).props("flat")
                ui.button("Try automatic", on_click=go).props("color=primary")
        dlg.open()

    async def keep():
        res = await guarded(eth.keep)
        if not res.get("error"):
            logger.info("Ethernet: kept %s (%s)", setting_text(res), WHO)
            ui.notify("Kept: " + setting_text(res), type="positive", timeout=10000)

    async def undo():
        res = await guarded(eth.undo)
        if not res.get("error"):
            ui.notify("Undone: " + setting_text(res), type="info", timeout=10000)

    fixed_btn.on_click(open_fixed_dialog)
    auto_btn.on_click(open_auto_dialog)
    keep_btn.on_click(keep)
    undo_btn.on_click(undo)

    # --- Wi-Fi hotspot -----------------------------------------------------------------------------------------
    def switch_hotspot(on: bool):
        hotspot.set_on(on, who=WHO)
        ui.timer(0.5, lambda: refresh(force=True), once=True)
        ui.timer(3.0, lambda: refresh(force=True), once=True)

    def on_switch(e):
        if busy["updating"]:
            return
        if e.value:
            switch_hotspot(True)
            return
        if host == hotspot.ADDRESS:
            with ui.dialog() as dlg, ui.card():
                ui.label("Switch the hotspot off?").classes("text-base font-semibold")
                ui.label("This page is open through the hotspot: it stops here, and the phone or laptop leaves "
                         "the box's network. Switch it on again at the box: Settings, Wi-Fi hotspot.").classes(
                    "text-sm")

                def no():
                    dlg.close()
                    ui.timer(0.1, lambda: refresh(force=True), once=True)

                def yes():
                    dlg.close()
                    switch_hotspot(False)
                with ui.row().classes("justify-end w-full gap-2"):
                    ui.button("Keep it on", on_click=no).props("flat")
                    ui.button("Switch off", on_click=yes).props("color=negative")
            dlg.open()
        else:
            switch_hotspot(False)

    def toggle_show():
        show["on"] = not show["on"]
        show_btn.props(f"icon={'visibility_off' if show['on'] else 'visibility'}")
        ui.timer(0.05, lambda: refresh(force=True), once=True)

    def open_newpass_dialog():
        with ui.dialog() as dlg, ui.card().classes("w-[30rem] max-w-full"):
            ui.label("Make a new hotspot password?").classes("text-base font-semibold")
            ui.label("For when someone who should no longer join knows the password. Every phone or laptop on the "
                     "hotspot is dropped and has to join again with the new one"
                     + (", this one too: this page stops here." if host == hotspot.ADDRESS else ".")
                     + " The front panel (Info, Wi-Fi) and this card show it.").classes("text-sm")

            async def go():
                dlg.close()
                res = await guarded(hotspot.new_password, WHO)
                if res.get("state") != "failed":
                    ui.notify("A new hotspot password is set", type="positive")

            with ui.row().classes("justify-end w-full gap-2"):
                ui.button("Cancel", on_click=dlg.close).props("flat")
                ui.button("New password", on_click=go).props("color=primary")
        dlg.open()

    hs_switch.on_value_change(on_switch)
    show_btn.on_click(toggle_show)
    newpass_btn.on_click(open_newpass_dialog)

    try_box.set_visibility(False)
    ui.timer(0.1, lambda: refresh(force=True), once=True)
    ui.timer(2.0, refresh)
    return refresh
