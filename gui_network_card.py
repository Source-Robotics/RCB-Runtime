"""The dashboard's Network card (System Info tab, 2026-12-10): the box's name, the Ethernet port and the box's own
Wi-Fi hotspot.

The user (2026-12-10): "Can it also be made so that we can control hotspot stuff and networking from the GUI
itself??", then "do both A and B", then "do all four, including the custom box name" (names without ":8081", an
address check, the network card's MAC for a router reservation, the box's own name) with a "(?)" that explains the
router's address pool and the reservation:

  Box name       NAME.local, and the hotspot's Wi-Fi name; Change… (utility/ethernet.py rename, rcb-network name).
  Ethernet       the cable, the addresses and where they came from (the router, the box's own 169.254.x.x when no
                 router answers, or fixed), the gateway and DNS, the network card's MAC, the address by name.
                 "Set a fixed address" / "Back to automatic": TRIED first. The box uses it at once, and it is undone
                 by itself after 2 minutes unless Keep is pressed: from the new address, which proves the box can be
                 reached there. A restart also brings the kept setting back; the front panel's "Ethernet to auto"
                 is the way back at the box (utility/ethernet.py, the card image's rcb-network). Before a fixed
                 address is tried, and at each start, the box asks whether another device answers on it: if one does
                 at a start, it uses an automatic address for that start and this card says so (Check again).
  Wi-Fi hotspot  on / off, its name, password (hidden until Show), address and the devices joined; "New password"
                 makes another (whoever had joined has to join again) (utility/hotspot.py, the card image's
                 rcb-hotspot).

Addresses are shown without ":8081" when the card image sends port 80 to the dashboard (rcb-web-port.service).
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


def web(host: str, port80: bool) -> str:
    return f"http://{host}" if port80 else f"http://{host}:{GUI_PORT}"


def addresses_text(addrs: list[dict]) -> str:
    if not addrs:
        return "none"
    return "\n".join(f"{a['address']}/{a['prefix']} ({KIND_TEXT.get(a['kind'], a['kind'])})" for a in addrs)


def setting_text(st: dict) -> str:
    if st.get("mode") == "fixed":
        extra = [f"gateway {st['gateway']}" if st.get("gateway", "-") != "-" else "no gateway",
                 f"DNS {st['dns'].replace(',', ', ')}" if st.get("dns", "-") != "-" else "no DNS"]
        text = f"Fixed: {st.get('address', '?')} ({', '.join(extra)})"
        return text + (": not in use now, another device has it" if st.get("conflict") else "")
    return "Automatic: the router's address, or 169.254.x.x when no router answers"


def try_text(st: dict, host: str, name: str, port80: bool) -> str:
    left = int(st.get("try_left", 0))
    clock = f"{left // 60}:{left % 60:02d}"
    back = "its fixed address" if st.get("mode") == "fixed" else "automatic"
    if st.get("trying") == "fixed":
        new = st.get("try_address", "?").split("/")[0]
        where = (f"Open {web(new, port80)} and press Keep there"
                 if host != new else "This page is open at the new address: press Keep")
        return (f"Trying the fixed address {st.get('try_address')}. {where} within {clock}, or the box goes back to "
                f"{back}.")
    return (f"Trying automatic. Find the box's new address on its front panel (IP) or open "
            f"{web(name + '.local', port80)}, and press Keep there within {clock}, or the box goes back to {back}.")


def conflict_text(st: dict) -> str:
    return (f"Another device answers on this box's fixed address {st.get('conflict')} (its network card: "
            f"{st.get('conflict_mac', '?')}). The box does not fight over it: since this start it uses an automatic "
            f"address instead (above), so neither device loses its connection. Give that device another address, or "
            f"this box another fixed address, or make a reservation in the router (?). Check again uses the fixed "
            f"address as soon as no other device has it.")


def _sentence(text: str) -> str:
    """A check's message (utility/ethernet.py) as the dialog shows it: the first letter upper case, the rest exactly as
    written, and a full stop. (2026-12-20: str.capitalize() made the rest lower case — "wi-fi", "dns", and the address
    or server name the user typed.)"""
    return text[:1].upper() + text[1:] + "."


def address_help(name_url: str, mac: str) -> list[tuple[str, str]]:
    """The (?) next to the Ethernet setting: (heading, text) pairs."""
    return [
        ("Automatic (as the box comes)",
         "The router gives the box an address. It may give it another one later, for example after the router "
         "restarts. With no router, the box gives itself a 169.254.x.x address. Either way the box can be found by "
         f"its name: {name_url}."),
        ("Fixed",
         "You choose the address and the box keeps it, with a router or without. Your router is not told about it. "
         "If the address is inside the range the router hands out itself (its address pool, often .100 to .199, or "
         ".2 to .254), the router thinks the address is free and can give it to a phone or a laptop, for example "
         "while the box is switched off. Choose an address outside that pool, and one no other device uses: the "
         "router's settings show the pool (look for DHCP range or address pool)."),
        ("If another device gets it anyway",
         "Two devices on one address both lose their connection on and off: the network sends that address's "
         "traffic sometimes to one, sometimes to the other. So the box asks the network before it tries a fixed "
         "address, and again at each start. If another device answers on it at a start, the box uses an automatic "
         "address for that start, and this card and the front panel (Info, Network: Eth conflict) say so."),
        ("A reservation in the router: often the best, on a network with a router",
         "Keep the box Automatic and, in the router's settings, reserve an address for the box's network card"
         + (f" ({mac})" if mac else "") + ". The router then always gives the box that address and never gives it "
         "to another device. Look for DHCP reservation, static lease or address reservation. When the box moves to "
         "another network, it simply gets that network's address there."),
    ]


def name_help(name_url: str) -> list[tuple[str, str]]:
    return [
        ("Found by name",
         f"Computers and phones find the box by its name, without its address: {name_url}. It is also the name of "
         "the box's Wi-Fi hotspot. Windows 10 and 11, macOS, iPhones, Linux and most Android phones find .local "
         "names; on a phone that does not, use the address."),
        ("One name per box",
         "Each box on a network needs its own name. If two boxes have the same name, the second one adds -2 to it "
         "by itself, and is then found as NAME-2.local."),
        ("What a name may be", f"Letters a-z, digits and hyphens, at most {eth.NAME_MAX} characters."),
    ]


def open_help(title: str, parts: list[tuple[str, str]]) -> None:
    with ui.dialog() as dlg, ui.card().classes("w-[36rem] max-w-full"):
        ui.label(title).classes("text-base font-semibold")
        for head, text in parts:
            ui.label(head).classes("text-sm font-semibold mt-1")
            ui.label(text).classes("text-sm")
        with ui.row().classes("justify-end w-full"):
            ui.button("Close", on_click=dlg.close).props("flat")
    dlg.open()


def help_button(on_click):
    b = ui.button(icon="help_outline", on_click=on_click).props("flat dense round size=sm color=grey-7")
    b.tooltip("What does this mean?")
    return b


def add_network_card(is_visible=lambda: True):
    """The System Info card. is_visible(): refresh only while the tab is shown. Returns its refresh."""
    host = page_host()
    has_net = eth.available()
    can_rename = has_net and eth.can_rename()
    has_hotspot = hotspot.available()
    busy = {"on": False, "updating": False}
    now = {"name": socket.gethostname(), "port80": eth.web_port(), "mac": eth.mac()}
    last = {"st": {}, "live": {}, "hs": {}}

    def name_url():
        return web(now["name"] + ".local", now["port80"])

    with ui.card().classes("w-full mt-2"):
        ui.label("Network").classes(HEAD)
        with ui.row().classes("items-center gap-3"):
            ui.label("Box name").classes(SUB)
            name_lbl = ui.label(now["name"]).classes("font-mono text-sm")
            rename_btn = ui.button("Change…", icon="badge").props("flat dense")
            rename_btn.set_visibility(can_rename)
            help_button(lambda: open_help("The box's name", name_help(name_url())))
        with ui.row().classes("w-full gap-10 items-start flex-wrap"):
            # --- Ethernet ---
            with ui.column().classes("flex-1 min-w-80 gap-1"):
                ui.label("Ethernet").classes(SUB)
                with ui.grid(columns="auto 1fr").classes("gap-x-6 gap-y-1 text-sm items-center"):
                    ui.label("Cable")
                    cable_lbl = ui.label("…")
                    ui.label("Address")
                    addr_lbl = ui.label("…").classes("font-mono whitespace-pre-line")
                    ui.label("Gateway")
                    gw_lbl = ui.label("…").classes("font-mono")
                    ui.label("DNS")
                    dns_lbl = ui.label("…").classes("font-mono")
                    ui.label("By name")
                    url_lbl = ui.label(name_url()).classes("font-mono")
                    ui.label("Network card")
                    ui.label(f"{now['mac'] or '—'} (MAC)").classes("font-mono")
                    ui.label("Setting")
                    with ui.row().classes("items-center gap-1 no-wrap"):
                        mode_lbl = ui.label("…")
                        help_button(lambda: open_help("Automatic or fixed: how the box gets its address",
                                                      address_help(name_url(), now["mac"])))
                with ui.column().classes("w-full gap-2 bg-red-50 border border-red-300 p-2 rounded") as clash_box:
                    clash_lbl = ui.label("").classes("text-sm")
                    with ui.row().classes("gap-2"):
                        recheck_btn = ui.button("Check again", icon="refresh").props("dense")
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
                        hs_url = ui.label(web(hotspot.ADDRESS, now["port80"])).classes("font-mono")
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
        return (eth.setting(), eth.live(), (hotspot.status() if has_hotspot else {}),
                {"name": socket.gethostname(), "port80": eth.web_port()})

    async def refresh(force: bool = False):
        if not force and not is_visible():
            return
        try:
            st, lv, hs, sysinfo = await run.io_bound(gather)
        except Exception:  # noqa: BLE001 - a card that cannot read must not break the page
            logger.exception("network card")
            return
        last.update(st=st, live=lv, hs=hs)
        now.update(sysinfo)
        name_lbl.set_text(now["name"])
        url_lbl.set_text(name_url())
        hs_url.set_text(web(hotspot.ADDRESS, now["port80"]))
        cable = lv.get("cable")
        cable_lbl.set_text({True: "connected", False: "not connected", None: "no Ethernet port"}[cable])
        addr_lbl.set_text(addresses_text(lv.get("addresses", [])))
        gw_lbl.set_text(lv.get("gateway") or "none")
        dns_lbl.set_text(", ".join(lv.get("dns") or []) or "none")
        trying = "trying" in st
        mode_lbl.set_text(setting_text(st) + (" (kept; the change below is being tried)" if trying else ""))
        clash_box.set_visibility(bool(st.get("conflict")) and not trying)
        if st.get("conflict"):
            clash_lbl.set_text(conflict_text(st))
        try_box.set_visibility(trying)
        if trying:
            try_lbl.set_text(try_text(st, host, now["name"], now["port80"]))
        eth_btns.set_visibility(has_net and not trying)
        auto_btn.set_visibility(st.get("mode") == "fixed")
        for b in (keep_btn, undo_btn, fixed_btn, auto_btn, recheck_btn, rename_btn):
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

    # --- the box's name ----------------------------------------------------------------------------------------
    def open_rename_dialog():
        old = now["name"]
        with ui.dialog() as dlg, ui.card().classes("w-[32rem] max-w-full"):
            ui.label("Rename the box").classes("text-base font-semibold")
            n_in = ui.input("Name", value=old).classes("w-full")
            ui.label("The box is then found as NAME.local, and its Wi-Fi hotspot takes the same name: phones and "
                     "laptops on the hotspot have to join it again under the new name. The address (the numbers) "
                     "does not change. Each box on a network needs its own name."
                     + (" This page was opened by the old name: open the new one afterwards."
                        if host.endswith(".local") else "")).classes("text-xs text-gray-500")
            msg = ui.label("").classes("text-sm text-negative")
            n_in.on_value_change(lambda: msg.set_text(""))

            async def go():
                err, name = eth.check_name(n_in.value)
                if err:
                    msg.set_text(_sentence(err))
                    return
                dlg.close()
                if name == old:
                    return
                res = await guarded(eth.rename, name)
                if not res.get("error"):
                    logger.info("the box renamed %s -> %s (%s)", old, name, WHO)
                    ui.notify(f"The box is now {name}: {web(name + '.local', now['port80'])}", type="positive",
                              timeout=15000)

            with ui.row().classes("justify-end w-full gap-2"):
                ui.button("Cancel", on_click=dlg.close).props("flat")
                ui.button("Rename", on_click=go).props("color=primary")
        dlg.open()

    rename_btn.on_click(open_rename_dialog)

    # --- Ethernet ----------------------------------------------------------------------------------------------
    def open_fixed_dialog():
        lv = last["live"]
        cur = next((a for a in lv.get("addresses", []) if a["kind"] != "auto"), None)
        prefix = cur["prefix"] if cur else 24
        with ui.dialog() as dlg, ui.card().classes("w-[34rem] max-w-full"):
            with ui.row().classes("items-center w-full justify-between no-wrap"):
                ui.label("Set a fixed Ethernet address").classes("text-base font-semibold")
                help_button(lambda: open_help("Automatic or fixed: how the box gets its address",
                                              address_help(name_url(), now["mac"])))
            ui.label("The box then always uses this address, with a router or without. Pick one in the same range "
                     "as the other devices (with the mask 255.255.255.0: the same first three numbers), that no other "
                     "device uses, and outside the range the router hands out itself (?).").classes("text-sm")
            a_in = ui.input("Address", value=(cur["address"] if cur else ""),
                            placeholder="192.168.1.50").classes("w-full")
            m_in = ui.input("Mask", value=str(ipaddress.ip_network(f"0.0.0.0/{prefix}").netmask)).classes("w-full")
            g_in = ui.input("Gateway (the router's address; empty: no internet)",
                            value=lv.get("gateway", "")).classes("w-full")
            d_in = ui.input("DNS servers (usually the router's address; empty: none)",
                            value=", ".join(lv.get("dns") or [])).classes("w-full")
            ui.label("Gateway and DNS are needed only to reach the internet (the Update card's 'Check online'). The box "
                     "first checks that no other device answers on the address. It uses the address at once and "
                     "goes back by itself after 2 minutes unless you press Keep from the new address."
                     + (" If the address changes, this page stops answering at the old one: open the new one."
                        if host and host != hotspot.ADDRESS else "")).classes("text-xs text-gray-500")
            msg = ui.label("").classes("text-sm text-negative")
            for field in (a_in, m_in, g_in, d_in):
                field.on_value_change(lambda: msg.set_text(""))

            async def go():
                err, checked = eth.check_fixed(a_in.value, m_in.value, g_in.value, d_in.value)
                if err:
                    msg.set_text(_sentence(err))
                    return
                dlg.close()
                res = await guarded(eth.try_fixed, checked)
                if not res.get("error"):
                    logger.info("Ethernet: trying the fixed address %s (%s)", checked["cidr"], WHO)
                    if res.get("checked") == "no":
                        ui.notify("Not checked for another device on that address: the cable is not connected.",
                                  type="warning", timeout=15000)

            with ui.row().classes("justify-end w-full gap-2"):
                ui.button("Cancel", on_click=dlg.close).props("flat")
                ui.button("Try it", on_click=go).props("color=primary")
        dlg.open()

    def open_auto_dialog():
        with ui.dialog() as dlg, ui.card().classes("w-[30rem] max-w-full"):
            ui.label("Back to an automatic address?").classes("text-base font-semibold")
            ui.label(f"The box asks the router for an address again, or gives itself a 169.254.x.x address when no "
                     f"router answers. Its address changes: find the new one on the front panel (IP), or open "
                     f"{name_url()}, and press Keep there within 2 minutes, or the box goes back to its fixed "
                     f"address.").classes("text-sm")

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

    async def recheck():
        fixed = (last["st"].get("conflict") or "").split("/")[0]
        # Said before the check: if the address is free the box moves to it at once, and a page opened at the
        # automatic address then stops before the answer below can reach it.
        if fixed and host and host not in (fixed, hotspot.ADDRESS) and not host.endswith(".local"):
            ui.notify(f"Checking {fixed}. If no other device answers, the box takes it back at once: this page then "
                      f"stops here; open {web(fixed, now['port80'])} or {name_url()}.", timeout=20000)
        res = await guarded(eth.recheck)
        if res.get("error"):
            return
        if res.get("conflict"):
            ui.notify(f"Another device still answers on {res['conflict']}", type="warning", timeout=10000)
        else:
            logger.info("Ethernet: the fixed address is free again, in use (%s)", WHO)
            ui.notify("The fixed address is free: the box uses it again. If this page stops, open it at that "
                      "address.", type="positive", timeout=15000)

    fixed_btn.on_click(open_fixed_dialog)
    auto_btn.on_click(open_auto_dialog)
    keep_btn.on_click(keep)
    undo_btn.on_click(undo)
    recheck_btn.on_click(recheck)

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
    clash_box.set_visibility(False)
    ui.timer(0.1, lambda: refresh(force=True), once=True)
    ui.timer(2.0, refresh)
    return refresh
