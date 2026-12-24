"""The box's own Wi-Fi hotspot, for the front panel and the dashboard's Network card (gui_network_card.py) (2026-12-10).

The user (2026-12-10): "could we have an option where pi servers as wifi hotspot ... and then we can connect to it and
have gui that way? ... enable / disable that with the buttons on the control box". A phone or a laptop joins the box's
network and opens the dashboard at http://10.42.0.1:8081: no router, no cable.

The work is the system's: /usr/local/sbin/rcb-hotspot (the card image, RCB-rpi5-image's par6 profile) switches
hostapd and the hotspot's address, keeps the on/off choice for the next start and makes the network's password, one
per box. It runs as root; the robot's user may run it through `sudo -n` (/etc/sudoers.d/20-rcb-hotspot). A box set up
by hand has no helper: available() is False and the panel shows no hotspot item.

The panel's loop must never wait on it: status() answers from a cache that a background thread refreshes (the helper
takes ~0.2 s; switching on, ~0.3 s on the test Pi), and set_on() returns at once. While a switch runs, status() shows
the state asked for, so the panel's ON/OFF follows the button press.

Tried on the test Pi (2026-12-10): on in 0.2 s, a Windows PC joined it (10.42.0.41) and opened the dashboard; the
hotspot came back on after a reboot.
"""
from __future__ import annotations

import logging
import os
import subprocess
import threading
import time

logger = logging.getLogger("sup")         # the supervisor's: the front panel runs in it

HELPER = os.environ.get("RCB_HOTSPOT_HELPER", "/usr/local/sbin/rcb-hotspot")
SUDO = "/usr/bin/sudo"
REFRESH_S = 5.0
TIMEOUT_S = 30.0
ADDRESS = "10.42.0.1"

_lock = threading.Lock()
_cache: dict = {"t": 0.0, "status": {}, "busy": None, "refreshing": False}


def available() -> bool:
    """The helper is installed (the card image). Checked once per call; cheap."""
    return os.path.isfile(HELPER)


def parse(text: str) -> dict:
    """The helper's key=value lines as a dict (pure, for tests)."""
    out = {}
    for line in (text or "").splitlines():
        key, sep, value = line.strip().partition("=")
        if sep and key:
            out[key] = value
    return out


def _run(arg: str) -> dict:
    geteuid = getattr(os, "geteuid", None)            # not on Windows, where the tests also run
    cmd = [HELPER, arg] if geteuid is not None and geteuid() == 0 else [SUDO, "-n", HELPER, arg]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT_S)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"state": "failed", "error": str(exc)}
    st = parse(p.stdout)
    if p.returncode != 0:
        st.setdefault("state", "failed")
        st.setdefault("error", (p.stderr.strip().splitlines() or [f"exit {p.returncode}"])[-1])
    return st


def _refresh():
    try:
        st = _run("status")
    finally:
        with _lock:
            _cache["refreshing"] = False
    with _lock:
        _cache["status"], _cache["t"] = st, time.monotonic()


def status() -> dict:
    """The last known status (state, ssid, password, address, clients, error), never blocking. A refresh starts in
    the background when the cache is older than REFRESH_S."""
    if not available():
        return {"state": "none"}
    with _lock:
        stale = time.monotonic() - _cache["t"] >= REFRESH_S
        start = stale and not _cache["refreshing"] and _cache["busy"] is None
        if start:
            _cache["refreshing"] = True
        st = dict(_cache["status"])
        busy = _cache["busy"]
    if start:
        threading.Thread(target=_refresh, name="hotspot-status", daemon=True).start()
    if busy is not None:
        st["state"] = "starting" if busy else "stopping"
    return st


def is_on() -> bool:
    """On, or being switched on: what the panel's toggle shows."""
    return status().get("state") in ("on", "starting")


def set_on(on: bool, who: str = "the front panel") -> None:
    """Switch it in the background; status() shows the state asked for until the helper answers."""
    if not available():
        return
    with _lock:
        if _cache["busy"] is not None:
            return                                   # one switch at a time; the panel shows it
        _cache["busy"] = bool(on)

    def work():
        st = _run("on" if on else "off")
        if st.get("state") == "failed":
            logger.warning("Wi-Fi hotspot %s failed: %s", "on" if on else "off", st.get("error", "?"))
        else:
            logger.info("Wi-Fi hotspot switched %s from %s", "on" if on else "off", who)
        with _lock:
            _cache["status"], _cache["t"], _cache["busy"] = st, time.monotonic(), None

    threading.Thread(target=work, name="hotspot-switch", daemon=True).start()


def can_new_password() -> bool:
    """The helper knows `newpass` (a card image from 2026-12-10 on; the first hotspot image did not)."""
    try:
        with open(HELPER, encoding="utf-8", errors="replace") as f:
            return "newpass)" in f.read()
    except OSError:
        return False


def new_password(who: str = "the dashboard") -> dict:
    """A new password, made by the helper (the dashboard's "New password", 2026-12-10). Blocks ~0.5 s when the
    hotspot is on (hostapd restarts with it): call it off the page's thread. Whoever had joined has to join again."""
    st = _run("newpass")
    if st.get("state") == "failed":
        logger.warning("Wi-Fi hotspot: no new password: %s", st.get("error", "?"))
    else:
        logger.info("Wi-Fi hotspot: a new password, from %s", who)
    with _lock:
        _cache["status"], _cache["t"] = st, time.monotonic()
    return st
