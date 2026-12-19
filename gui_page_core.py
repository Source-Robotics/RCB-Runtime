"""One dashboard page's core: its command channel, who holds control, what a lost browser does — without the look.

Every browser page has ONE core (`new_page`): its own connection to command_executor (an `ExecCommandSender`), so
control ownership, the idle release and the jog stop of a lost browser are per PAGE, as the executor sees them per
connection (`TODO/gui_interaction_characterization.md`, `TODO/control_arbitration_plan.md` §4.3). `nicegui_test.py`
makes one per page load and draws from it; a GUI with another look does the same
(`TODO/gui_redesign_preparation_plan.md`, step 2).

Nothing here imports NiceGUI or draws: who holds control comes back as values, a message for the user is queued
(`pending_toasts`) for the page to show.

The state is one plain dict per page, never kept at module level: NiceGUI's script mode runs the page file again at
every page load while this module stays as first imported, so a value kept HERE would be shared by every open page.
"""
from __future__ import annotations

import logging
import math
import queue
import time

import gui_page_lifecycle
from gui_command_sender import ExecCommandSender, auto_release_due

logger = logging.getLogger("gui")  # docs/logging.md "Logger names"

RTI_MODES = ("RTI", "SOFT_RTI")       # the modes in which a PC streams to the robot
RTI_CONTROL_ACTIVE = 2.0              # rti['rti_substate'] from here up: the PC drives (motion/rti_handler.py)
RAD_TO_DEG = 180.0 / math.pi          # one factor for an angle and all its derivatives (rad/s, rad/s², rad/s³)

# What a status readout MEANS. The part cores (gui_*_core.py) give one of these with each status text; which colour or
# icon a meaning gets is the drawing code's choice, never theirs.
OK, WARNING, FAULT, OFF = "ok", "warning", "fault", "off"


def new_page(make_sender=ExecCommandSender, clock=time.monotonic) -> dict:
    """The state of one browser page, with its own channel to command_executor.

    make_sender: called as `make_sender(on_error=...)` for the page's channel, and again when the channel was closed
    (`page_sender`); clock: the time source of the idle release, seconds (`time.monotonic`). Both are there for tests.

    The keys:
      sender           the page's `ExecCommandSender` (use `page_sender(page)`: it replaces a closed one)
      toasts           a `queue.Queue` of (message, kind) for the user, filled from any thread (`pending_toasts`)
      last_command_at  when this page last sent a command that counts as a person's action (`send`, a takeover)
      release_sent     True once the idle release of the control this page holds was sent, until it is needed again
      control          {"holder", "mine", "other"}: who holds control as this page last saw it (`refresh_control`).
                       Stale by up to the refresh period: a wrong guess costs a refused command, never motion
      control_shown    what `refresh_control` last reported as changed (None before the first refresh)
      angle_unit       "rad" or "deg": the unit this page SHOWS angles in (`set_angle_unit`); a new page starts in rad
    """
    page = {
        "make_sender": make_sender,
        "clock": clock,
        "toasts": queue.Queue(),
        "sender": None,
        "last_command_at": clock(),
        "release_sent": False,
        "control": {"holder": None, "mine": False, "other": False},
        "control_shown": None,
        "angle_unit": "rad",
    }
    page["sender"] = _new_sender(page)
    return page


def _new_sender(page):
    return page["make_sender"](on_error=lambda label, exc: command_failed(page, label, exc))


def command_failed(page, label, exc) -> None:
    """A command of this page failed (the sender's `on_error`, called from its thread): a toast for the user. A
    background poll (a label ending in `_poll`) is only logged — it is not something the user did."""
    if label and label.endswith("_poll"):
        logger.debug("%s failed: %s", label, exc)
        return
    page["toasts"].put((f"{label or 'command'}: {exc}", "negative"))


def toast(page, message, kind="positive") -> None:
    """Queue a message for this page's user. kind: "positive", "negative", "warning" or "info". Any thread."""
    page["toasts"].put((message, kind))


def pending_toasts(page):
    """The queued messages, oldest first, as (message, kind); each is taken off the queue as it is handed out. For
    the page's own timer: a sender thread cannot show a message itself."""
    while True:
        try:
            yield page["toasts"].get_nowait()
        except queue.Empty:
            return


def page_sender(page):
    """This page's channel to command_executor; a closed one (its browser was lost in the middle of a jog, or an old
    socket's disconnect arrived after a reconnect) is replaced, so the page's next command has a channel."""
    if page["sender"].closed:
        page["sender"] = _new_sender(page)
    return page["sender"]


def mark_active(page) -> None:
    """A person just used this page: the idle release counts from now."""
    page["last_command_at"] = page["clock"]()
    page["release_sent"] = False


def send(page, fn, label="") -> None:
    """Send `fn(robot)` to command_executor in order, without blocking and without raising: a failure becomes a toast
    (`command_failed`). Counts as a person's action — except the release of control itself, which must not restart
    the idle clock it comes from. A background poll goes through `page_sender(page).submit(...)`: not an action."""
    if label != "release_control":
        mark_active(page)
    page_sender(page).submit(fn, label=label)


def take_control(page) -> None:
    """Take control from whoever holds it (`take_control(force=True)`). The page asks the user first.

    On its own thread, NOT the ordered queue: the control box can ask for a confirmation, and the call then blocks for
    that whole wait — Disable and a jog stop must never sit behind it. When it is granted the idle clock restarts (a
    takeover that waited 20 s is not "5 s idle") and the user is told; a refusal becomes a toast like any failure."""
    def _take(robot):
        robot.take_control(force=True)
        mark_active(page)
        toast(page, "This dashboard now holds control.", "positive")
    page_sender(page).submit_async(_take, "take_control")


def rti_session_active(shared) -> bool:
    """A PC is driving the robot in RTI / SOFT_RTI right now. Judged by the MODE as well as the sub-state: the
    sub-state is published only while the RTI handler steps, so after a link-loss stop it stays at 4 for minutes
    (reading it alone locked the dashboard's claim in place). Cannot tell = True: never release on a guess."""
    try:
        return (shared.robot_mode.get() in RTI_MODES
                and float(shared.rti["rti_substate"][0]) >= RTI_CONTROL_ACTIVE)
    except Exception:
        return True


def refresh_control(page, shared, jog_active=False):
    """Read who holds control from this page's channel, and hand control back once the page has been idle.

    For a timer (the dashboard: every 0.5 s). Returns (state, changed): state is the sender's `control_state()`
    ({"connected", "holder", "mine", "busy", "other"}); changed is True when connected / holder / mine differ from the
    last call, so a page redraws only then (rewriting every control twice a second floods the websocket).

    The release (`gui_command_sender.auto_release_due`): only what THIS connection holds, after
    `GUI_IDLE_RELEASE_S` without an action, never while a jog is held (`jog_active`), a program this page queued
    runs, or a PC drives in RTI (`rti_session_active`). It goes through the ordered queue, after anything already
    submitted, and once per claim.
    """
    state = page["sender"].control_state()
    page["control"].update(holder=state["holder"], mine=state["mine"], other=state["other"])
    if not state["mine"]:
        page["release_sent"] = False
    elif not page["release_sent"]:
        if auto_release_due(state, page["clock"]() - page["last_command_at"], jog_active=jog_active,
                            rti_active=rti_session_active(shared)):
            page["release_sent"] = True
            page_sender(page).submit(lambda robot: robot.release_control(), label="release_control")
    key = (state["connected"], state["holder"], state["mine"])
    changed = key != page["control_shown"]
    page["control_shown"] = key
    return state, changed


def motion_settings(page, state):
    """The session's motion settings ({"speed", "blend", "profile", "completion_policy", "control_mode"}) from the
    status the executor pushes to this page's connection; None before the page has a connection (it connects with its
    first command), and with a client too old to have them. state: what `refresh_control` returned."""
    try:
        return page["sender"]._robot.latest_status().get("motion_settings") if state.get("connected") else None
    except Exception:              # an older client without latest_status, a closed connection
        return None


def set_angle_unit(page, unit) -> None:
    """Show this page's angles in `unit` from now on: "deg", or "rad" (anything else is rad).

    Display only, and per page: shared memory, the API and every computation stay in radians. The page re-labels
    its tables and charts itself when it calls this."""
    page["angle_unit"] = "deg" if unit == "deg" else "rad"


def angle(page, value):
    """An angle, angular speed, acceleration or jerk (stored in rad...) in this page's display unit."""
    return value * RAD_TO_DEG if page["angle_unit"] == "deg" else value


def angle_tcp(page, value, index):
    """Component `index` of a TCP 6-vector [x, y, z, rx, ry, rz] (pose, twist, acceleration) in this page's display
    unit: the three rotation components convert, x / y / z (metres) never do."""
    return angle(page, value) if index >= 3 else value


def angle_label(page, text):
    """A unit label in this page's display unit: 'Speed (rad/s)' -> 'Speed (deg/s)'. Only for a label whose 'rad' is
    a unit."""
    return text.replace("rad", "deg") if page["angle_unit"] == "deg" else text


def browser_lost(page, jog_held) -> bool:
    """The page's browser disconnected. With a jog held (a button or a joystick), end this page's channel at once;
    True when it did.

    Closing the page's own connection is what stops the jog: the executor stops a jog only when the connection that
    sent the latest jog command goes. Other pages' jogs and queued programs keep their own connections, and a page
    with nothing held keeps its channel (a reload in the middle of a program must not stop the program).
    """
    if not jog_held:
        return False
    page["sender"].abort()
    return True


def page_deleted(page, client) -> None:
    """The page is gone for good (NiceGUI deletes a client 3 s after its browser left without coming back: a closed
    tab, a reload): retire its channel — a move this page queued runs to its end first — and let the page be freed.

    client: the page's NiceGUI client, captured when the page was built. A page that never connected still has its
    timers waiting for the browser, and they hold the whole page: they are woken BEFORE the page is counted as gone
    (`gui_page_lifecycle.release_waiters`, `page_gone`; review G6, 2026-11-21 / 22). The `getattr`s: a dashboard not
    restarted since an update still holds the older modules.
    """
    retire = getattr(page["sender"], "retire", None)
    if retire is not None:
        retire()
    getattr(gui_page_lifecycle, "release_waiters", lambda client: False)(client)
    getattr(gui_page_lifecycle, "page_gone", lambda: None)()
