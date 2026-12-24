"""The box's login password: is it still the factory one, and changing it from the dashboard (2026-12-09).

The user (2026-12-09): "yes i want password change prompt". Every box made from our image has the same login, user
`robot` with the password DEFAULT_PASSWORD (decision D7 of the image plan), and SSH password login stays on (D8) so a box
with no screen can be reached. Until the password is changed, anyone on the same network can log in to the robot. The
dashboard says so on every page and offers the change (gui_password.py).

- check(): the system's own check, unix_chkpwd: the helper pam_unix runs when a process that is not root checks a
  password (setgid shadow; it checks only the calling user's own password). No sudo needed, so it works on a box with
  password-free sudo (the reference robot has NOPASSWD: ALL) and on the image's, where sudo asks for the password.
  It ends with 0 (the password matches) or 7 (it does not). A failed check is noted in the system's auth log, so
  is_default() runs once per dashboard process and after a change, never in a loop.
- change(): the current password is checked first, also where sudo would not ask for it: the dashboard has no login,
  so knowing the current password is what allows the change. Then `chpasswd` runs as root through sudo, without a
  password where sudo allows that, else with the current password as sudo's first line of input (`sudo -S`; the rest
  goes to chpasswd). The new password is checked the same way afterwards.
- Tried on the test Pi (the v2 image, 2026-12-09): unix_chkpwd answers 0 / 7 and needs the password's NUL terminator;
  `sudo -n` says "a password is required"; chpasswd keeps a ':' inside the password; `-k` leaves no sudo credentials
  cached behind.

No NiceGUI here (gui_password.py is the dashboard's part). Passwords are never logged.
"""
from __future__ import annotations

import logging
import os
import subprocess
import threading
import time

logger = logging.getLogger("gui")

DEFAULT_PASSWORD = "boxsetup"        # the image's user-data (D7); change both together
CHKPWD = ("/usr/sbin/unix_chkpwd", "/sbin/unix_chkpwd")
SUDO = "/usr/bin/sudo"
CHPASSWD = "/usr/sbin/chpasswd"
MIN_LEN = 8
MAX_LEN = 128
WRONG_DELAY_S = 2.0                  # after a wrong current password: guessing through the dashboard stays slow

_lock = threading.Lock()             # one check or change at a time
_state = {"default": None, "checked": 0.0, "user": None}


def user_name() -> str:
    try:
        import pwd
        return pwd.getpwuid(os.getuid()).pw_name
    except (ImportError, KeyError):
        import getpass
        return getpass.getuser()


def _helper() -> str | None:
    if os.name != "posix":
        return None
    return next((c for c in CHKPWD if os.path.exists(c)), None)


def check(password: str, user: str | None = None, run=subprocess.run) -> bool | None:
    """True: it is this user's password; False: it is not; None: this box cannot tell (no helper, an error)."""
    helper = _helper()
    if helper is None:
        return None
    if "\0" in password:
        return False
    try:
        r = run([helper, user or user_name(), "nonull"], input=password.encode() + b"\0", capture_output=True,
                timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return {0: True, 7: False}.get(r.returncode)


def is_default(refresh: bool = False, run=subprocess.run) -> bool | None:
    """Is the factory password still set (None: cannot tell)? Checked once, then remembered; refresh=True checks
    again."""
    with _lock:
        if refresh or not _state["checked"]:
            _state.update(default=check(DEFAULT_PASSWORD, run=run), checked=time.time(), user=user_name())
        return _state["default"]


def known_state() -> dict:
    """The last answer of is_default() without checking (for the dashboard's timers)."""
    return dict(_state)


def problem(new: str, repeat: str, current: str) -> str | None:
    """Why the new password cannot be used, or None."""
    if new != repeat:
        return "the two new passwords differ"
    if len(new) < MIN_LEN:
        return f"it needs at least {MIN_LEN} characters"
    if len(new) > MAX_LEN:
        return f"it can have at most {MAX_LEN} characters"
    if any(ord(c) < 32 or ord(c) == 127 for c in new):
        return "it cannot contain a line break, a tab or another control character"
    if new != new.strip():
        return "it cannot start or end with a space"
    if new == DEFAULT_PASSWORD:
        return "it cannot be the factory password"
    if new == current:
        return "it is the same as the current one"
    return None


def change(current: str, new: str, repeat: str | None = None, user: str | None = None, run=subprocess.run,
           sleep=time.sleep) -> tuple[bool, str]:
    """Change this user's login password. (ok, what to tell the person)."""
    user = user or user_name()
    why = problem(new, new if repeat is None else repeat, current)
    if why:
        return False, f"Not changed: {why}."
    with _lock:
        ok = check(current, user, run)
        if ok is None:
            return False, "Not changed: this box cannot check passwords (no unix_chkpwd)."
        if not ok:
            sleep(WRONG_DELAY_S)
            return False, "Not changed: the current password is not right."
        line = f"{user}:{new}\n".encode()
        try:
            r = run([SUDO, "-n", "-k", CHPASSWD], input=line, capture_output=True, timeout=20)
            if r.returncode != 0 and b"password is required" in r.stderr:
                r = run([SUDO, "-S", "-k", "-p", "", CHPASSWD], input=current.encode() + b"\n" + line,
                        capture_output=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return False, f"Not changed: {type(exc).__name__}."
        if r.returncode != 0:
            err = [x for x in r.stderr.decode(errors="replace").splitlines() if x.strip()]
            return False, f"Not changed: {err[-1] if err else f'chpasswd ended with {r.returncode}'}."
        now_ok = check(new, user, run)
        _state.update(default=check(DEFAULT_PASSWORD, user, run), checked=time.time(), user=user)
    if now_ok is not True:
        logger.warning("password change for %s: chpasswd ended well but the new password does not check", user)
        return False, ("chpasswd ended well, but the new password does not check. Try it over SSH; the old one may "
                       "still be set.")
    logger.info("the login password of %s was changed from the dashboard", user)
    return True, f"The password of {user} is changed. Use it for SSH and sudo from now on."
