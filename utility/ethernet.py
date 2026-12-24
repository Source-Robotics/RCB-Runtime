"""The box's Ethernet address: automatic or fixed (2026-12-10), for the dashboard's Network card and the front panel.

The user (2026-12-10): "do both A and B": the hotspot and the network controlled from the dashboard, and a fixed
Ethernet address. Automatic is the card image's own setting: the router's address (DHCP), or a 169.254.x.x address
the box gives itself when no router answers. A fixed address is one the user chooses; the box keeps it, router or not.

The work is the system's: /usr/local/sbin/rcb-network (the card image, RCB-rpi5-image's par6 profile). A change is
TRIED first and undone by itself after TRY_S seconds unless someone keeps it (the dashboard's Keep, pressed from the
new address), so a wrong address cannot cut the box off its network for longer than that; a restart also brings the
kept setting back. The front panel's "Ethernet to auto" puts it back to automatic at once. It runs as root; the
robot's user may run it through `sudo -n` (/etc/sudoers.d/21-rcb-network). A box set up by hand, or a card image from
before 2026-12-10, has no helper: available() is False, and the dashboard only shows the address.

The setting itself is not secret: the helper also writes it to KEPT_FILE and TRY_FILE (readable by all), so reading
it needs no sudo (a dashboard open on the System Info tab reads it every few seconds).
"""
from __future__ import annotations

import ipaddress
import json
import logging
import os
import subprocess
import threading
import time

logger = logging.getLogger("gui")

HELPER = os.environ.get("RCB_NETWORK_HELPER", "/usr/local/sbin/rcb-network")
SUDO = "/usr/bin/sudo"
IFACE = "eth0"
TRY_S = 120
TIMEOUT_S = 40.0
KEPT_FILE = os.environ.get("RCB_NETWORK_KEPT", "/var/lib/rcb/network/kept")
TRY_FILE = os.environ.get("RCB_NETWORK_TRY", "/run/rcb-network/try")
CONFLICT_FILE = os.environ.get("RCB_NETWORK_CONFLICT", "/run/rcb-network/conflict")
WEB_PORT_UNIT = "rcb-web-port.service"         # the card image's: port 80 goes to the dashboard (no ":8081")
HOTSPOT_NET = ipaddress.ip_network("10.42.0.0/24")     # rcb-hotspot's: a fixed address must not overlap it
LINK_LOCAL = ipaddress.ip_network("169.254.0.0/16")


def available() -> bool:
    """The helper is installed (a card image from 2026-12-10 on)."""
    return os.path.isfile(HELPER)


def parse(text: str) -> dict:
    """key=value lines as a dict (pure, for tests)."""
    out = {}
    for line in (text or "").splitlines():
        key, sep, value = line.strip().partition("=")
        if sep and key:
            out[key] = value
    return out


# --- the setting -------------------------------------------------------------------------------------------------
def _read(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            return parse(f.read())
    except OSError:
        return {}


def setting(now: float | None = None) -> dict:
    """The kept setting and the one being tried, from the helper's files (no sudo): {mode: auto|fixed, address,
    gateway, dns} plus, while a change is tried, {trying: auto|fixed, try_address, try_gateway, try_dns, try_left}.
    Pure enough for tests: the paths come from RCB_NETWORK_KEPT / RCB_NETWORK_TRY."""
    kept = _read(KEPT_FILE)
    out = {"mode": "fixed", **kept} if kept.get("address") else {"mode": "auto"}
    tried = _read(TRY_FILE)
    if tried.get("mode"):
        now = time.time() if now is None else now
        try:
            left = max(0, int(float(tried.get("until", "0")) - now))
        except ValueError:
            left = 0
        out.update({"trying": tried["mode"], "try_address": tried.get("address", "-"),
                    "try_gateway": tried.get("gateway", "-"), "try_dns": tried.get("dns", "-"), "try_left": left})
    clash = _read(CONFLICT_FILE)
    if clash.get("address"):
        # Another device answered on the kept fixed address at this start: the box took an automatic one instead
        out.update({"conflict": clash["address"], "conflict_mac": clash.get("mac", "?")})
    return out


def mac() -> str:
    """The Ethernet port's network card ID (MAC), for a reservation in the router."""
    try:
        with open(f"/sys/class/net/{IFACE}/address") as f:
            return f.read().strip()
    except OSError:
        return ""


_web = {"t": -1e9, "on": False}


def web_port() -> bool:
    """Port 80 goes to the dashboard (the card image's rcb-web-port.service): addresses need no ':8081'. Asked of
    systemd at most once a minute."""
    now = time.monotonic()
    if now - _web["t"] >= 60:
        try:
            r = subprocess.run(["systemctl", "is-active", "--quiet", WEB_PORT_UNIT], timeout=5)
            _web["on"] = r.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            _web["on"] = False
        _web["t"] = now
    return _web["on"]


WEB_PORT_WANTS = "/etc/systemd/system/multi-user.target.wants/" + WEB_PORT_UNIT


def web_port_enabled() -> bool:
    """The same answer as web_port() for the front panel, from a file only (its loop never waits on a process)."""
    return os.path.exists(WEB_PORT_WANTS)


def url(host: str, port: int = 8081) -> str:
    """http://<host>, or http://<host>:8081 on a box without port 80."""
    return f"http://{host}" if web_port() else f"http://{host}:{port}"


# --- what the port has now (ip, resolvectl; no sudo) ---------------------------------------------------------------
def parse_addresses(ip_json: str) -> list[dict]:
    """`ip -j -4 addr show dev eth0` -> [{address, prefix, kind}], kind: router (DHCP), auto (169.254, the box's own)
    or fixed (pure, for tests)."""
    try:
        links = json.loads(ip_json or "[]")
    except ValueError:
        return []
    out = []
    for link in links:
        for a in link.get("addr_info", []):
            if a.get("family") != "inet" or not a.get("local"):
                continue
            ip = ipaddress.ip_address(a["local"])
            kind = "auto" if ip in LINK_LOCAL else ("router" if a.get("dynamic") else "fixed")
            out.append({"address": a["local"], "prefix": int(a.get("prefixlen", 0)), "kind": kind})
    return out


def parse_gateway(route_json: str) -> str:
    try:
        routes = json.loads(route_json or "[]")
    except ValueError:
        return ""
    for r in routes:
        if r.get("dst") == "default" and r.get("gateway"):
            return r["gateway"]
    return ""


def parse_dns(resolvectl_out: str) -> list[str]:
    """`resolvectl dns eth0` -> its servers: 'Link 2 (eth0): 192.168.0.1 1.1.1.1'."""
    _, sep, rest = (resolvectl_out or "").partition("):")
    return rest.split() if sep else []


def _out(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def live() -> dict:
    """{cable: True|False|None, addresses: [...], gateway, dns: [...]} of the Ethernet port now."""
    try:
        with open(f"/sys/class/net/{IFACE}/carrier") as f:
            cable = f.read().strip() == "1"
    except OSError:
        cable = False if os.path.exists(f"/sys/class/net/{IFACE}") else None   # down / no such port
    return {
        "cable": cable,
        "addresses": parse_addresses(_out(["ip", "-j", "-4", "addr", "show", "dev", IFACE])),
        "gateway": parse_gateway(_out(["ip", "-j", "-4", "route", "show", "default", "dev", IFACE])),
        "dns": parse_dns(_out(["resolvectl", "dns", IFACE])),
    }


# --- checks: the same as the helper's, with sentences for the dashboard ----------------------------------------------
def prefix_of(mask: str) -> int:
    """'24', '/24' or '255.255.255.0' -> 24; ValueError otherwise."""
    m = (mask or "").strip().lstrip("/")
    if m.isdigit():
        return int(m)
    return ipaddress.ip_network(f"0.0.0.0/{m}").prefixlen


def check_fixed(address: str, mask: str, gateway: str = "", dns: str = "") -> tuple[str, dict]:
    """('', {cidr, gateway, dns}) for the helper, or (a sentence saying what is wrong, {}). gateway and dns may be
    empty ('-' for the helper); dns: up to three, separated by commas or spaces."""
    address, gateway = (address or "").strip(), (gateway or "").strip()
    try:
        ip = ipaddress.IPv4Address(address)
    except ValueError:
        return f"'{address}' is not an address like 192.168.1.50", {}
    try:
        prefix = prefix_of(mask)
    except ValueError:
        return f"'{mask}' is not a mask like 255.255.255.0 (or 24)", {}
    if not 8 <= prefix <= 30:
        return "the mask must be from 255.0.0.0 (8) to 255.255.255.252 (30)", {}
    net = ipaddress.IPv4Network(f"{ip}/{prefix}", strict=False)
    if ip.is_loopback or ip.is_multicast or ip.is_unspecified or ip.is_reserved or int(ip) >> 24 == 0:
        return f"{ip} cannot be a device's address", {}
    if ip in LINK_LOCAL:
        return "169.254.x.x addresses are the automatic ones: choose Automatic instead", {}
    if ip == net.network_address:
        return f"{ip} is the network's own address ({net}): pick another", {}
    if ip == net.broadcast_address:
        return f"{ip} is the network's broadcast address: pick another", {}
    if net.overlaps(HOTSPOT_NET):
        return "it overlaps the box's Wi-Fi hotspot (10.42.0.x): pick another range", {}
    gw = "-"
    if gateway:
        try:
            g = ipaddress.IPv4Address(gateway)
        except ValueError:
            return f"the gateway '{gateway}' is not an address", {}
        if g not in net:
            return f"the gateway {g} is not in {net}: it must be in the same range as the address", {}
        if g == ip:
            return "the gateway is the box's own address", {}
        if g in (net.network_address, net.broadcast_address):
            return f"the gateway {g} cannot be the network's own or broadcast address", {}
        gw = str(g)
    servers = [s for s in (dns or "").replace(",", " ").split() if s]
    if len(servers) > 3:
        return "give one to three DNS servers", {}
    for s in servers:
        try:
            ipaddress.IPv4Address(s)
        except ValueError:
            return f"the DNS server '{s}' is not an address", {}
    return "", {"cidr": f"{ip}/{prefix}", "gateway": gw, "dns": ",".join(servers) or "-"}


NAME_MAX = 32          # it is also the hotspot's Wi-Fi name (SSID): 32 bytes at most


def check_name(name: str) -> tuple[str, str]:
    """('', the name) or (a sentence saying what is wrong, ''). The same rules as rcb-network: lowercase letters,
    digits and hyphens, not at either end, 1 to NAME_MAX characters. Capitals are made lowercase (names on a network
    are not case-sensitive)."""
    n = (name or "").strip().lower()
    if not n:
        return "give a name", ""
    if len(n) > NAME_MAX:
        return f"a name has at most {NAME_MAX} characters (it is also the hotspot's Wi-Fi name)", ""
    if not all(c.isascii() and (c.isalnum() or c == "-") for c in n) or n[0] == "-" or n[-1] == "-":
        return "a name has only letters a-z, digits and hyphens, and does not start or end with a hyphen", ""
    return "", n


# --- changes (root, through sudo -n) -----------------------------------------------------------------------------
def _run(args: list[str]) -> dict:
    geteuid = getattr(os, "geteuid", None)            # not on Windows, where the tests also run
    cmd = [HELPER, *args] if geteuid is not None and geteuid() == 0 else [SUDO, "-n", HELPER, *args]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT_S)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"error": str(exc)}
    st = parse(p.stdout)
    if p.returncode != 0 and "error" not in st:
        st["error"] = (p.stderr.strip().splitlines() or [f"exit {p.returncode}"])[-1]
    return st


def try_fixed(checked: dict) -> dict:
    """Try check_fixed()'s result; {error} when the helper refuses."""
    return _run(["try", "fixed", checked["cidr"], checked["gateway"], checked["dns"]])


def try_auto() -> dict:
    return _run(["try", "auto"])


def keep() -> dict:
    return _run(["keep"])


def undo() -> dict:
    return _run(["undo"])


def auto_now() -> dict:
    """Automatic at once, kept (the front panel's way back)."""
    return _run(["auto"])


def recheck() -> dict:
    """The kept fixed address another device had at the start: used again if no device answers on it now."""
    return _run(["recheck"])


def rename(name: str) -> dict:
    """The box's name (check_name()'s): NAME.local, and the hotspot's Wi-Fi name (it restarts with it if on)."""
    return _run(["name", name])


def can_rename() -> bool:
    """The helper knows `name` and `recheck` (a card image from the second Network round of 2026-12-10 on)."""
    try:
        with open(HELPER, encoding="utf-8", errors="replace") as f:
            return "    name)" in f.read()
    except OSError:
        return False


# --- the front panel ----------------------------------------------------------------------------------------------
_panel = {"busy": False}


def panel_mode() -> str:
    """'auto', 'fixed', 'trying', 'conflict' (another device has the fixed address: automatic for now) or '...'
    (being set): what the front panel shows. Reads files only."""
    if _panel["busy"]:
        return "..."
    st = setting()
    if "trying" in st:
        return "trying"
    return "conflict" if "conflict" in st else st["mode"]


def panel_auto() -> None:
    """The front panel's "Ethernet to auto", in the background (the panel's loop never waits)."""
    if not available() or _panel["busy"]:
        return
    _panel["busy"] = True

    def work():
        try:
            st = auto_now()
            if st.get("error"):
                logging.getLogger("sup").warning("Ethernet to automatic failed: %s", st["error"])
            else:
                logging.getLogger("sup").info("Ethernet set to automatic from the front panel")
        finally:
            _panel["busy"] = False

    threading.Thread(target=work, name="ethernet-auto", daemon=True).start()
