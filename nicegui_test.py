"""NiceGUI robot dashboard — Source Robotics."""

from nicegui import ui, app
from data import shared_data
import math
import asyncio
import time
import psutil
import gc
import logging
logger = logging.getLogger("gui")  # docs/logging.md "Logger names"

# ── GC tuning: smooth out the periodic ~1 ms plot freezes ──────────────────
# The live-plot loop rebuilds the whole windowed series each frame (~5k short-
# lived list objects at 20 Hz). That high allocation rate makes CPython's
# generational GC fire a full gen2 collection every few seconds → a brief stall.
# Raising the thresholds (esp. gen2) makes those full collections far rarer; the
# objects are tiny and short-lived, so the small memory trade-off is worth the
# smoothness. Reference counting still frees everything promptly regardless.
gc.set_threshold(50_000, 500, 1000)   # default is (700, 10, 10)

# The dashboard's own log, logs/gui.log (2026-10-15). Until then this process never set up logging: its INFO lines
# were dropped and its warnings reached GUI.out.log through Python's last-resort handler, without a time.
from project_paths import GUI_LOG                       # noqa: E402
from utility.logger_setup import setup_logging          # noqa: E402
setup_logging(str(GUI_LOG), log_to_console=True)

import gui_page_core as page_core    # this page's command channel, control ownership, browser-loss rules (no look)
import gui_status_bar_core as status_bar_core   # what the status bar shows and does (no look)
import gui_jog_core as jog_core      # the jog card: its settings, a press and a release, what it shows (no look)
import gui_speed_override_core as speed_override_core   # the speed override: its readout and its command (no look)
import gui_cart_jog_core as cart_jog_core     # the continuous Cartesian jog: hold = move, release = stop (no look)
import gui_cart_step_core as cart_step_core   # the Cartesian step jog: what a press sends, and when (no look)
import gui_gripper_core as gripper_core     # the Gripper tab: what it shows, what its controls send (no look)
import gui_motor_core as motor_core  # the Motor tab's values and every drive readout's texts (no look)
import gui_rt_diagnostics_core as rt_diagnostics_core   # RT Diagnostics: loop, link, nodes, GUI timing (no look)
import gui_power_core as power_core  # the Power & CB tab's values (no look)
import gui_io_core as io_core        # the I/O tab's signals and what each means (no look)
import gui_system_info_core as system_info_core   # System Info: its texts, and publishing them (no look)
import gui_errors_core as errors_core    # the Errors tab: the live error latch as lines (no look)
import gui_pid_config_core as pid_config_core   # PID Config: the gain tables, the tuner's loads and Apply (no look)
import gui_filters_core as filters_core  # Tune Filters: config/filters.xml as a form, and saving it (no look)
import gui_firmware_core as firmware_core   # Firmware: the bus handover, the flasher and its images (no look)
import gui_plots_core as plots_core   # Plots: its history, units, window, traces, path, CSV (no look)
from gui_joint_tcp_rows import joint_tcp_rows
from config.xml_parser import load_system_config, load_full_robot_config
from project_paths import SYSTEM_XML, ROBOTS_DIR, GRIPPERS_DIR, ACTIVITY_RTI_LOG, ACTIVITY_EXEC_LOG, ACTIVITY_REC_LOG, CONFIG_DIR
from utility.signal_filters import FILTER_KINDS
# A pure constant — importing rti_handler pulls no hardware, it is the RT-side motion generator module. Used so the
# RTI panel's help text names the real window rather than a copy of it that can drift (TODO/RTI_mode_plan.md §9.1 is
# what happens when numbers get retyped). The budget and the thresholds: gui_rt_diagnostics_core.py reads them.
from motion.rti_handler import SUCCESS_WINDOW_TICKS
from utility.filter_config import ALL_SIGNALS
from gui_processes import add_processes_card   # System Info: processes / threads / cores

shared_data.setup(joints=6)

# Populate the System Info shared strings. Nothing else in the stack ever wrote them, so the
# System Info tab read them back empty and showed "---" for every field. The GUI is the natural
# producer: it runs on the box at normal priority and already uses psutil, so this stays well
# clear of RTI's RT loop. Platform/CPU cannot change without a reboot -> publish once, here.
# Memory is refreshed on a slow timer further down (it moves, but not fast).
system_info_core.publish_static(shared_data)

JOINTS = 6

_sys_cfg = load_system_config(SYSTEM_XML, ROBOTS_DIR)
# Times shown in the box's chosen zone (config/system.xml <display_timezone>, the System Info tab's "Time" card)
import utility.display_time as display_time  # noqa: E402
display_time.set_zone(_sys_cfg.get("display_timezone"))
_xml_cfg = load_full_robot_config(
    str(_sys_cfg['robot_xml_path']),
    grippers_dir=GRIPPERS_DIR,
    active_gripper=_sys_cfg['active_gripper'],
)

from utility.process_utils import setup_process
# Joint numbers count from 1 in the client API since command protocol 4 (2026-11-22, review P1). Taken from the client
# THIS process has loaded: script mode re-reads this file at every page load while the client module stays as first
# imported, so a page loaded before the service restart must keep the old numbering with the old client (it would jog
# the joint next to the one pressed). J<n> here is index n-1 + _JOINT_BASE.
from robotclient.version import PROTOCOL_VERSION as _CLIENT_PROTOCOL  # noqa: E402
_JOINT_BASE = 1 if _CLIENT_PROTOCOL >= 4 else 0

setup_process(core=1, rt=False)   # GUI: own core, normal scheduling (only RTI is RT)


# RTI process liveness tracking — compared each GUI refresh tick (gui_status_bar_core.rti_alive): this page's memory
# of the last loop tick seen and of the consecutive refreshes with no tick change
_status_liveness = status_bar_core.new_liveness()

# How THIS dashboard shows what a readout means. The part cores (gui_*_core.py) give a meaning with each status —
# gui_page_core's ok / warning / fault / off — and never a colour.
_STATUS_COLOUR = {"ok": "positive", "warning": "orange", "fault": "negative", "off": "grey"}

# Refresh rates — tables and plots run on SEPARATE timers so each can be tuned
# without affecting the other. Tables only need ~10 Hz to be readable (faster
# just makes the numbers jitter); plots benefit from a higher rate for smooth
# scrolling. Plot buffer sizing + rebuild cadence derive from PLOT_REFRESH_HZ.
TABLE_REFRESH_HZ = 10
TABLE_REFRESH_S  = 1.0 / TABLE_REFRESH_HZ
PLOT_REFRESH_HZ  = 20
PLOT_REFRESH_S   = 1.0 / PLOT_REFRESH_HZ

# This page's refresh timing (the RT Diagnostics tab's GUI Loop card): gui_rt_diagnostics_core.tick_start / tick_end
# around update_tables.
_gui_timing = rt_diagnostics_core.new_timing()
_GUI_EMA_ALPHA = rt_diagnostics_core.EMA_ALPHA   # the Plots loop's rate is smoothed the same way

# ─── Activity Log: gui_activity_tab.py (2026-10-15) ────────────────────────────
_ACTIVITY_LOG_SOURCES = {"RTI": str(ACTIVITY_RTI_LOG), "EXEC": str(ACTIVITY_EXEC_LOG),
                         "REC": str(ACTIVITY_REC_LOG)}      # the recorder's captures (2026-10-16)


def fmt(x, decimals=3):
    """Format a float; returns '---' for non-finite values."""
    if not math.isfinite(x):
        return "---"
    return f"{x:.{decimals}f}"


# ─── Angles toggle (2026-10-21, user): rad or deg on every tab ─────────────────
# Display only. Shared memory, the API and every computation stay in radians; what the dashboard SHOWS converts. One
# factor serves an angle and all its derivatives alike (rad, rad/s, rad/s², rad/s³ -> deg, deg/s, ...). Per PAGE, like
# the Plots tab's Units toggle: NiceGUI 3's script mode runs this file once per page load, so each open browser page
# has its own choice, and a reload starts in radians again.
# Switched in the status bar (_set_angle_unit, next to update_tables). The unit and the conversions are the page
# core's (gui_page_core.py: _page["angle_unit"], angle / angle_tcp / angle_label); _page is made just below, before
# anything calls these.


def _ang(x):
    """An angle, angular speed, acceleration or jerk (stored in rad...) in the display unit."""
    return page_core.angle(_page, x)


def _ang_tcp(x, i):
    """Component i of a TCP 6-vector [x, y, z, rx, ry, rz] (pose, twist, acceleration) in the display unit: the
    three rotation components convert, x / y / z (metres) never do."""
    return page_core.angle_tcp(_page, x, i)


def _ang_label(text):
    """A unit label in the display unit: 'Speed (rad/s)' -> 'Speed (deg/s)'. Only for labels whose 'rad' is a unit."""
    return page_core.angle_label(_page, text)


# ─────────────────────────────────────────────────────────────
# Command channel to command_executor
# ─────────────────────────────────────────────────────────────
# Commands go through command_executor's validated TCP JSON protocol (via a
# RobotClient), not a raw ZMQ push to RTI — so RTI has ONE arbitrated command
# source, not two. See TODO/gui_executor_migration_plan.md.
#
# RobotClient calls block on the executor ack and raise on rejection/timeout,
# which a UI handler must not do. So handlers just _exec(fn) and return: one
# background worker owns the client, runs submissions in order, reconnects if
# the executor restarts, and never lets an error escape. Failures are logged by
# the sender and surfaced to the user as a toast, drained by a ui.timer below.
#
# The channel, the toast queue and the idle clock are this page's CORE (gui_page_core.py, 2026-12-18: the same rules
# for a GUI with another look). One per page load: each NiceGUI script-mode page has its own sender connection, so
# without an idle release a single click would own the robot until the executor's 30 s timeout — long enough to make
# every script started after "Clear Errors, Enable" fail with CONTROL_HELD (three times in one session, 2026-09-30).
# See gui_command_sender.auto_release_due() for exactly when it lets go.
_page = page_core.new_page()


def _page_sender():
    """Recover this page's executor channel even if an old socket disconnects after reconnect."""
    return page_core.page_sender(_page)


def _exec(fn, label=""):
    """Submit a RobotClient call to the executor. Non-blocking; never raises into the UI."""
    page_core.send(_page, fn, label)


# ─────────────────────────────────────────────────────────────
# Control ownership (TODO/control_arbitration_plan.md §4.3)
# ─────────────────────────────────────────────────────────────
# The executor decides who holds control, per TCP CONNECTION. NiceGUI runs this script for each
# browser page, so each page has its own sender/RobotClient and its own control view. A page that
# claims control frees it after 5 s idle; another page appears as another client to the executor.
# That is display-level only — the executor enforces regardless of what is greyed here.
#
# Written by _refresh_control_state() on a timer (page_core.refresh_control), read by handlers. Stale by up to the
# timer period, which is fine: a wrong guess here costs a refused command and a toast, never motion.
_ctl_view = _page["control"]          # {"holder", "mine", "other"}: the core's own dict, updated in place


async def handle_take_control():
    """Take control from whoever holds it — a deliberate act, so it asks first.

    Taking control does NOT stop what the previous holder already queued: ownership gates
    NEW commands only. The dialog says so, because "take control" reads as "and stop them".
    """
    # What the dialog says is status_bar_core.takeover_question: the holder's label is a client's own name, shown as
    # plain text in the Markdown below (review G9, 2026-11-20 — raw HTML in a name passed through), and whether the
    # control box will ask (takeover approval).
    question = status_bar_core.takeover_question(_page, shared_data)
    with ui.dialog() as dlg, ui.card().classes("max-w-xl"):
        ui.label("Take control?").classes("text-lg font-bold")
        ui.markdown(question["text"]).classes("text-sm")
        with ui.row().classes("gap-2 justify-end w-full mt-2"):
            ui.button("Cancel", on_click=lambda: dlg.submit(False)).props("outline")
            ui.button("Take control", on_click=lambda: dlg.submit(True)).props("color=orange")
    if not await dlg:
        return
    ui.notify(question["waiting"], type="info")
    # Own thread, NOT the ordered queue: this can block for the whole confirmation window,
    # and Disable / jog-stop must never sit behind it (page_core.take_control).
    page_core.take_control(_page)


def handle_release_control():
    status_bar_core.release_control(_page)


def _speed_override_through_program(percent):
    """Send the speed override through a RUNNING block program (blockly/runs.py: its runner sends it over the program's
    own connection — the program holds control, a raise from this page would be refused). False when none runs, or
    block programs are not available: the page then sends it itself."""
    try:
        from blockly import runs
        runs.set_speed_override(percent)
        return True
    except Exception:   # noqa: BLE001 — RunError (no program runs), or no block programs on this robot
        return False


def _block_program_running():
    """A block program runs right now (blockly/runs.py); False when block programs are not available."""
    try:
        from blockly import runs
        return bool(runs.running())
    except Exception:   # noqa: BLE001 — no block programs on this robot
        return False


def handle_speed_override(value):
    """The speed override's presets and slider: what is sent, and which way, is gui_speed_override_core's."""
    speed_override_core.set_override(_page, value, through_program=_speed_override_through_program)


# The top row's commands: each is gui_status_bar_core's (what it sends, and that Disable is never held back).
def handle_enable():       status_bar_core.enable(_page)
def handle_disable():      status_bar_core.disable(_page)
def handle_home():         status_bar_core.home(_page)
def handle_enter_exec():   status_bar_core.enter_exec(_page)
def handle_exit_exec():    status_bar_core.exit_exec(_page)


# Named poses (2026-11-30, robotics/named_poses.py, TODO/named_poses_plan.md): the top row's "Go to". The list is the
# robot XML's, read like the rest of this page (_xml_cfg); the move itself is the executor's move_to_named_pose, at
# status_bar_core.GO_TO_SPEED_PCT (20 % of the joint speed limits: a pose move from the dashboard is never a fast one).


def _named_poses_deg():
    return status_bar_core.named_poses(_xml_cfg)


async def handle_go_to_pose(name):
    """Move the arm to a named pose: asks first (the target in degrees), then EXEC if needed + the move at
    status_bar_core.GO_TO_SPEED_PCT. Needs the arm homed, as every absolute move does."""
    poses = _named_poses_deg()
    refusal = status_bar_core.go_to_refusal(shared_data, poses, name)
    if refusal:
        message, kind = refusal
        if kind == "negative":
            ui.notify(message, type=kind, timeout=10000)       # not homed: the note stays 10 s
        else:
            ui.notify(message, type=kind)
        return
    title, text = status_bar_core.go_to_question(name, poses[name])
    if not await _fw_confirm(title, text, ok_text="MOVE", color="primary"):
        return
    status_bar_core.go_to_pose(_page, name)

def handle_clear_errors():
    """Signal RTI to wipe the error latch. Any still-active errors re-latch next tick.

    Also sent through command_executor, whose clear_errors is the only thing that clears a
    MOTION ABORT (a failed queued move stops the program until cleared). The shared-memory
    write stays: it works even when the executor is down, which is the point of it. RTI may
    therefore see two clears in a row — harmless, the second only restarts the settle wait.
    Both, in that order, and not as a person's action for the idle clock: status_bar_core.clear_errors.
    """
    status_bar_core.clear_errors(_page, shared_data)

def handle_reset_loop_stats():
    """Signal RTI to zero the since-start loop-timing peaks (max period/exec/jitter,
    overrun count) and the rolling p95/p99 window. The p95/p99 values themselves
    don't need this to stay meaningful (they're always a rolling last-500-tick
    window) — this is for the "since start" peaks, which otherwise persist across
    RTI restarts (same shared-memory segment, re-attached not recreated). gui_rt_diagnostics_core.reset_loop_stats."""
    rt_diagnostics_core.reset_loop_stats(shared_data)


def handle_reload_filters():
    """Rebuild the signal filters from config/filters.xml — hot reload, no restart, no re-home. Edit the tau/type
    in the XML, click this, see it live (gui_filters_core.reload)."""
    filters_core.reload(_page)
    ui.notify(filters_core.RELOADING_MESSAGE, type="info")

_sw_estop_btn = None  # set after UI is built

async def handle_limp_toggle():
    """SAFETY_STOP: drive every motor with NOTHING (Position=None, Speed=None,
    Current=0), or release back to IDLE.

    Distinct from SW E-STOP and from disable(): both of those leave a velocity-0
    hold that still resists motion. This removes all authority, so the arm hangs
    on its own mechanics and WILL fall. Hence the dialog — a button this
    destructive must not be a single click.

    Its purpose is diagnostic: with every motor commanded by nothing, anything
    still moving or buzzing is the driver's own firmware rather than the runtime.
    """
    if status_bar_core.motors_are_off(shared_data):
        status_bar_core.restore_motors(_page)
        return

    with ui.dialog() as dlg, ui.card().classes("max-w-xl"):
        ui.label("Cut all motor authority?").classes("text-lg font-bold text-red-700")
        ui.markdown(
            "Every joint will be commanded with **Position=None, Speed=None, "
            "Current=0** — no position loop, no velocity loop, no holding torque.\n\n"
            "**THE ARM WILL GO LIMP AND FALL UNDER ITS OWN WEIGHT.**\n\n"
            "This is not the E-Stop and not Disable — both of those keep a "
            "velocity-0 hold that resists motion. This removes it entirely.\n\n"
            "Support the arm, or make sure it is resting somewhere it can drop "
            "safely, before continuing."
        ).classes("text-sm")
        with ui.row().classes("gap-2 justify-end w-full mt-2"):
            ui.button("Cancel", on_click=lambda: dlg.submit(False)).props("outline")
            ui.button("THE ARM IS SUPPORTED — CUT POWER",
                      on_click=lambda: dlg.submit(True)).props("color=red")
    if not await dlg:
        return
    status_bar_core.cut_motors(_page)


def handle_sw_estop_toggle():
    """Toggle software e-stop. Assert if inactive, release if active."""
    active = status_bar_core.toggle_sw_estop(shared_data)      # straight to shared memory: no executor needed
    if _sw_estop_btn is not None:
        _sw_estop_btn.props("color=orange" if active else "color=red size=sm")
        _sw_estop_btn.text = status_bar_core.sw_estop_text(active)

# ─────────────────────────────────────────────────────────────
# Column definitions
# ─────────────────────────────────────────────────────────────
motor_columns = [
    {'name': 'joint', 'label': 'Joint',    'field': 'joint'},
    {'name': 'pos',   'label': 'Position', 'field': 'pos'},
    {'name': 'spd',   'label': 'Speed',    'field': 'spd'},
    {'name': 'cur',   'label': 'Current',  'field': 'cur'},
    {'name': 'err',   'label': 'Error',    'field': 'err'},
    {'name': 'HW',    'label': 'HW Ver',   'field': 'HW'},
    {'name': 'SW',    'label': 'SW Ver',   'field': 'SW'},
    {'name': 'SN',    'label': 'Serial',   'field': 'SN'},
    {'name': 'idle',  'label': 'When idle', 'field': 'idle'},
    {'name': 'board', 'label': 'Board ID', 'field': 'board'},
]

# What RTI actually PUT ON THE WIRE this tick, in motor space — the literal ints handed to
# Send_data_pack_1 / Send_data_pack_PD. Distinct from motor_columns above, which is what the
# driver reports BACK. "—" means the channel was not commanded (data_pack_1 omits it), which
# is not the same as a commanded 0.
sent_columns = [
    {'name': 'joint', 'label': 'Joint',            'field': 'joint'},
    {'name': 'spos',  'label': 'Position (ticks)', 'field': 'spos'},
    {'name': 'sspd',  'label': 'Speed (ticks/s)',  'field': 'sspd'},
    {'name': 'scur',  'label': 'Current (mA)',     'field': 'scur'},
]

info_columns = [
    {'name': 'joint', 'label': 'Joint',     'field': 'joint'},
    {'name': 'temp',  'label': 'Temp (°C)', 'field': 'temp'},
    {'name': 'volt',  'label': 'Voltage',   'field': 'volt'},
    {'name': 'kt',    'label': 'Kt (Nm/A)', 'field': 'kt'},
    {'name': 'kt_src', 'label': 'Kt from',  'field': 'kt_src'},
]


IDLE_TOOLTIP = ("What the drive does when it is idle (disabled, Idle, a watchdog trip), as the drive reports it: "
                "brake = its windings are shorted, so it resists being turned and slows to a stop, but it does not "
                "hold a position; coast = it turns freely. --- = not read yet, or firmware before 109.")


error_columns = [
    {'name': 'joint', 'label': 'Joint',      'field': 'joint'},
    {'name': 'temp',  'label': 'Temp',       'field': 'temp'},
    {'name': 'enc',   'label': 'Encoder',    'field': 'enc'},
    {'name': 'vbus',  'label': 'VBUS',       'field': 'vbus'},
    {'name': 'drv',   'label': 'Driver',     'field': 'drv'},
    {'name': 'vel',   'label': 'Velocity',   'field': 'vel'},
    {'name': 'cur',   'label': 'Current',    'field': 'cur'},
    {'name': 'estop', 'label': 'EStop',      'field': 'estop'},
    {'name': 'wd',    'label': 'Watchdog',   'field': 'wd'},
    {'name': 'cal',   'label': 'Calibrated', 'field': 'cal'},
]

gripper_columns = [
    {'name': 'pos',      'label': 'Position',   'field': 'pos'},
    {'name': 'cur',      'label': 'Current',    'field': 'cur'},
    {'name': 'act',      'label': 'Active',     'field': 'act'},
    {'name': 'action',   'label': 'Action',     'field': 'action'},
    {'name': 'obj',      'label': 'Object',     'field': 'obj'},
    # The GRIPPER MECHANISM's calibration (stroke/endstop sweep — what the Calibrate button runs).
    # Distinct from the motor driver's own 'Motor Calibrated' flag in the gripper motor table.
    {'name': 'cal',      'label': 'Gripper Calibrated', 'field': 'cal'},
    {'name': 'temp_err', 'label': 'Temp Err',   'field': 'temp_err'},
    {'name': 'timeout',  'label': 'Timeout',    'field': 'timeout'},
    {'name': 'err',      'label': 'Error',      'field': 'err'},
    {'name': 'estop',    'label': 'EStop',      'field': 'estop'},
]

joint_columns = [
    {'name': 'j',        'label': 'Joint',          'field': 'j'},
    {'name': 'homed',    'label': 'Homed',           'field': 'homed'},
    {'name': 'pos',      'label': 'Position (rad)',  'field': 'pos'},
    {'name': 'spd',      'label': 'Speed (rad/s)',   'field': 'spd'},
    {'name': 'trq',      'label': 'Torque (Nm)',     'field': 'trq'},
    {'name': 'acc',      'label': 'Accel (rad/s²)',  'field': 'acc'},
    {'name': 'jrk',      'label': 'Jerk (rad/s³)',   'field': 'jrk'},
    {'name': 'pos_cmd',  'label': 'Pos Cmd (rad)',   'field': 'pos_cmd'},
    {'name': 'spd_cmd',  'label': 'Spd Cmd (rad/s)', 'field': 'spd_cmd'},
    {'name': 'trq_cmd',  'label': 'Trq Cmd',         'field': 'trq_cmd'},
    {'name': 'trq_ext',  'label': 'Ext Torque',      'field': 'trq_ext'},
]

tcp_columns = [
    {'name': 'axis',      'label': 'Axis',       'field': 'axis'},
    {'name': 'pose',      'label': 'Pose (m / rad)',        'field': 'pose'},
    {'name': 'spd',       'label': 'Speed (m/s / rad/s)',   'field': 'spd'},
    {'name': 'force_ext', 'label': 'F External',  'field': 'force_ext'},
    {'name': 'pose_cmd',  'label': 'Pose Cmd (m / rad)',    'field': 'pose_cmd'},
    {'name': 'spd_cmd',   'label': 'Spd Cmd (m/s / rad/s)', 'field': 'spd_cmd'},
]

rti_columns = [
    {'name': 'node',     'label': 'Node',     'field': 'node'},
    {'name': 'scan',     'label': 'Scan',     'field': 'scan'},
    {'name': 'err_cnt',  'label': 'Errors',   'field': 'err_cnt'},
    {'name': 'old_data', 'label': 'Old Data', 'field': 'old_data'},
    {'name': 'conn_err', 'label': 'Conn Err', 'field': 'conn_err'},
]

pid_columns = [
    {'name': 'joint',    'label': 'Joint',          'field': 'joint'},
    {'name': 'KPP',      'label': 'KPP (Pos P)',    'field': 'KPP'},
    {'name': 'KPV',      'label': 'KPV (Vel P)',    'field': 'KPV'},
    {'name': 'KIV',      'label': 'KIV (Vel I)',    'field': 'KIV'},
    {'name': 'KPIQ',     'label': 'KPIQ (Cur P)',   'field': 'KPIQ'},
    {'name': 'KIIQ',     'label': 'KIIQ (Cur I)',   'field': 'KIIQ'},
    {'name': 'KP',       'label': 'KP (Imp P)',     'field': 'KP'},
    {'name': 'KD',       'label': 'KD (Imp D)',     'field': 'KD'},
    {'name': 'Ilim',     'label': 'Iq Limit (mA)',  'field': 'Ilim'},
    {'name': 'vel_lim',  'label': 'Vel Limit (t/s)','field': 'vel_lim'},
    {'name': 'vlim',     'label': 'V Limit (mV)',   'field': 'vlim'},
]

# ─────────────────────────────────────────────────────────────
# STATUS BAR  (always visible, top of page)
# ─────────────────────────────────────────────────────────────
with ui.card().classes("w-full mb-2"):
    with ui.row().classes("items-center gap-3 flex-wrap px-3 py-2"):
        ui.label("Status").classes("font-bold text-sm text-gray-500 uppercase tracking-wide")
        robot_mode_badge  = ui.badge("MODE: ---")
        robot_state_badge = ui.badge("STATE: ---").props("color=blue outline")
        homed_badge       = ui.badge("NOT HOMED").props("color=orange outline")
        # The active gripper (2026-11-19, the user): config/system.xml's <active_gripper> as this page was built — every
        # gripper swap restarts the dashboard, so it is the one in force. "none" = no gripper.
        tool_badge        = ui.badge(f"TOOL: {_sys_cfg.get('active_gripper') or 'none'}").props(
            "color=grey-8 outline").tooltip(
            "The active gripper / tool: config/system.xml <active_gripper>. Change it in the Gripper tab "
            "(Change gripper); the dashboard restarts after a change.")
        # Shown only while RTI runs the SIMULATED robot (tools/sim_run.py; RTI writes sim_mode at start, 2026-10-13).
        sim_badge         = ui.badge("SIMULATION").props("color=purple").tooltip(
            "RTI runs the SIMULATED robot (tools/sim_run.py): simulated drives on a virtual CAN bus — no arm moves, "
            "and the I/O is simulated too")
        sim_badge.visible = False
        error_badge       = ui.badge("ERR: 0").props("color=grey outline")
        safety_badge      = ui.badge("SAFETY: OK").props("color=positive outline")
        rti_process_badge = ui.badge("RTI: ---").props("color=grey outline")
        robot_can_badge   = ui.badge("ROBOT: ---").props("color=grey outline")
        # Self-collision: is the worker watching, and how close is the arm to where a jog stops (gui_self_collision.py)
        try:
            from gui_self_collision import add_self_collision_badge
            add_self_collision_badge(shared_data, _sys_cfg["self_collision"], int(_sys_cfg["joint_num"]))
        except Exception:
            logger.exception("self-collision badge unavailable")
        # Who holds control. Shown on every tab: the failure it prevents is a colleague's
        # script and this dashboard both believing they are driving.
        control_badge     = ui.badge("CONTROL: ---").props("color=grey outline")
        # The session motion settings every queued move starts from (review P8, 2026-11-22): robot-wide, reset when
        # control passes to another client or is released — shown so a slow (or fast) leftover is never a surprise.
        motion_settings_lbl = ui.label("").classes("text-xs text-gray-500")
        # The speed override (2026-12-23, TODO/speed_override_plan.md): every queued move at a share of its planned
        # speed, the one in progress included. On every tab, orange below 100 %. What it shows and sends is
        # gui_speed_override_core; never greyed (slower is always allowed — a raise while another client holds control
        # is refused by the robot, shown as a toast). The presets are sized for a finger; the slider sends on release.
        with ui.button("SPEED: --- %", icon="speed").props("color=grey outline size=sm") as _override_btn:
            _override_btn.tooltip("Speed override: slows every queued move, the one in progress included. "
                                  "100 % = as programmed. Not jogging, RTI streaming or homing.")
            with ui.menu():
                with ui.column().classes("p-3 gap-3"):
                    ui.label("Speed override — queued moves, the running one too").classes("text-sm text-gray-600")
                    with ui.row().classes("gap-2"):
                        for _preset in speed_override_core.PRESETS:
                            ui.button(f"{_preset} %", on_click=lambda p=_preset: handle_speed_override(p)
                                      ).props("size=lg outline color=primary")
                    _override_slider = ui.slider(min=speed_override_core.MIN_PCT, max=speed_override_core.MAX_PCT,
                                                 value=100).props("label-always").classes("w-72 mt-6")
                    _override_slider.on("change", lambda e: handle_speed_override(e.args))
                    _override_rate_lbl = ui.label("").classes("text-xs text-gray-500")
        _take_btn = ui.button("Take control", icon="pan_tool", on_click=handle_take_control) \
            .props("color=orange size=sm")
        _take_btn.set_visibility(False)
        _release_btn = ui.button("Release", icon="lock_open", on_click=handle_release_control) \
            .props("color=grey outline size=sm")
        _release_btn.set_visibility(False)
        _release_btn.tooltip("Free the robot now instead of waiting for the 30 s idle timeout.")
        # A running block program (blockly/), on every tab: its name (click: the Blocks tab) and a Stop for it.
        try:
            from blockly.nicegui_tab import add_program_badge
            add_program_badge(open_blocks=lambda: tabs.set_value('Blocks'))
        except Exception:
            logger.exception("block program badge unavailable")
        ui.separator().props("vertical")
        # FIXED widths (2026-10-17): the text changes with every command (a - jog's is one character longer, jog_stop
        # much shorter) — a label that grew and shrank re-wrapped this row, the page jumped and a held jog button slid
        # out from under the pointer (its mouseleave stops the jog). A long command is cut with '…'.
        robot_cmd_label = ui.label("CMD: ---").classes("font-mono text-sm text-gray-500 w-64 truncate")
        recipe_label    = ui.label("Recipe: ---").classes("font-mono text-sm text-gray-500 w-44 truncate")
        ui.separator().props("vertical")
        _sw_estop_btn = ui.button("SW E-STOP", icon="emergency", on_click=handle_sw_estop_toggle).props("color=red size=sm")
        ui.separator().props("vertical")
        _limp_btn = ui.button("MOTORS OFF", icon="power_settings_new",
                              on_click=lambda: handle_limp_toggle()).props("color=deep-orange size=sm")
        ui.separator().props("vertical")

        def _handle_grav_comp_toggle():
            # the robot's state, not this page's (2026-11-18, review G4: the button always started "ON" and toggled a
            # page flag — after a reload, or on a second page, a click sent the same state again)
            enabled = status_bar_core.toggle_gravity_comp(_page, shared_data)
            _grav_comp_btn.props(f"color={'positive' if enabled else 'grey'}")
            _grav_comp_btn.set_text(status_bar_core.switch("Grav Comp", enabled)["text"])
        _grav_comp_btn = ui.button("Grav Comp ON", icon="downhill_skiing",
                                   on_click=_handle_grav_comp_toggle).props("color=positive outline size=sm")

        # Inertia / Coriolis feedforward on the commanded motion (2026-10-10, utility/mode_dispatch._add_dynamics_ff):
        # two switches, starting as system.xml <dynamics_feedforward> says (ON as shipped). The buttons read the ROBOT's
        # state (synced in _refresh_status_bar), so they stay right when a script toggles them; a click asks for the
        # opposite of it (status_bar_core.toggle_inertia_comp / toggle_coriolis_comp).
        _inertia_btn = ui.button("Inertia OFF", icon="speed",
                                 on_click=lambda: status_bar_core.toggle_inertia_comp(_page, shared_data)
                                 ).props("color=grey outline size=sm")
        _inertia_btn.tooltip("Inertia feedforward M(q)·q̈ on the commanded motion — EXEC, JOG, RTI position/velocity. "
                             "Not in freedrive, holds, homing or RTI torque commands. Start state: system.xml <dynamics_feedforward>.")
        _coriolis_btn = ui.button("Coriolis OFF", icon="sync_alt",
                                  on_click=lambda: status_bar_core.toggle_coriolis_comp(_page, shared_data)
                                  ).props("color=grey outline size=sm")
        _coriolis_btn.tooltip("Coriolis / centripetal feedforward C(q, q̇)·q̇ on the commanded motion — same modes as "
                              "Inertia. Start state: system.xml <dynamics_feedforward>.")

        # Friction (utility/friction_model.py): NO buttons (2026-10-17, user, after measuring both on the arm — the
        # feedforward does not improve the moves (api_tests/66), freedrive compensation is ~0.04-0.10 Nm with its 0.7
        # share). The model is used by the external-torque estimate, always; the robot's friction_ff / friction_comp
        # commands still switch the two (OFF at every start). docs/friction_compensation.md.
        _owned_btns = [_grav_comp_btn, _inertia_btn, _coriolis_btn]   # greyed while someone else holds control (see below)

        ui.separator().props("vertical")
        # Runtime payload (utility/payload.py, 2026-10-04): the part the gripper holds — mass + centre of mass in
        # the TOOL frame (mm here, metres on the wire). An OWNED command: the gravity model and the freedrive
        # walls' dynamics change with it. The live label shows what RTI has (shared memory), not the fields.
        with ui.row().classes("items-center gap-1"):
            _pl_mass = ui.number("Payload kg", value=0.0, min=0.0, step=0.05, format="%.3f").props("dense outlined").classes("w-28")
            _pl_x = ui.number("COM x mm", value=0.0, step=1, format="%.0f").props("dense outlined").classes("w-24")
            _pl_y = ui.number("y mm", value=0.0, step=1, format="%.0f").props("dense outlined").classes("w-20")
            _pl_z = ui.number("z mm", value=0.0, step=1, format="%.0f").props("dense outlined").classes("w-20")

            def _apply_payload():
                ui.notify(status_bar_core.set_payload(_page, _pl_mass.value, (_pl_x.value, _pl_y.value, _pl_z.value)),
                          type="info")

            _pl_btn = ui.button("Apply", icon="fitness_center", on_click=_apply_payload).props("size=sm outline") \
                .tooltip("Declare the part the gripper holds (tool frame: +z out of the flange). 0 = gripper alone. "
                         "Refused above the robot XML's <max_payload_kg>. Not persisted — 0 after every RTI start.")
            _pl_live = ui.label("RTI: 0.000 kg").classes("text-xs text-gray-500 font-mono") \
                .tooltip("What RTI's gravity model carries right now (shared memory payload_mass / payload_com_*)")
        _owned_btns.append(_pl_btn)

        ui.separator().props("vertical")

        # Physical confirmation for a FORCED control takeover (arbitration plan 4.4).
        # Reads its initial state from shared memory rather than assuming, so the button
        # never shows OFF while the robot is actually enforcing it.
        _fc_state = [status_bar_core.force_confirm_enabled(shared_data)]

        def _handle_force_confirm_toggle():
            _fc_state[0] = not _fc_state[0]
            on = _fc_state[0]
            message, kind = status_bar_core.set_force_confirm(_page, on)
            _fc_btn.props(f"color={'positive' if on else 'grey'}")
            _fc_btn.set_text(status_bar_core.force_confirm_label(on))
            ui.notify(message, type=kind)

        _fc_btn = ui.button(status_bar_core.force_confirm_label(_fc_state[0]), icon="touch_app",
                            on_click=_handle_force_confirm_toggle) \
            .props(f"color={'positive' if _fc_state[0] else 'grey'} outline size=sm")
        _fc_btn.tooltip("Click to switch. The ? next to it explains what it does.")
        with ui.icon("help_outline").classes("text-gray-400 cursor-help text-sm"):
            with ui.tooltip().classes("max-w-sm"), ui.column().classes("gap-1 py-1"):
                ui.label("Takeover approval: can someone take the robot away from a program "
                         "that is using it?").classes("font-semibold")
                ui.label("Only one program or PC controls the robot at a time (this dashboard, "
                         "a script, a remote PC). Another one can take control away from it — "
                         "\"Take control\", e.g. to rescue a stuck script.")
                ui.label("ON: someone AT THE ROBOT must agree. The control box shows who is "
                         "asking; HOLD B2 for 1 s to allow, PRESS B1 to refuse. No answer in "
                         "20 s = refused.")
                ui.label("OFF: any program or PC on the network takes control at once — "
                         "nobody at the robot is asked.")
                ui.label("Never affected: taking a robot nobody controls, and Stop, Disable, "
                         "Clear Errors, E-stop — those always work for everyone.") \
                    .classes("italic")
                ui.label("Anyone may switch it ON; only whoever controls the robot (or anyone, "
                         "when nobody does) may switch it OFF.").classes("italic")

        ui.separator().props("vertical")
        _owned_btns.append(ui.button("Enable",      icon="power",       on_click=handle_enable).props("color=positive outline size=sm"))
        # Disable is NEVER greyed: it is ALWAYS_OPEN in the executor, and "lock the queue,
        # never lock the stop" applies to the display too. Same for Clear Errors, SW E-STOP
        # and MOTORS OFF — none of them is in _owned_btns.
        ui.button("Disable",     icon="power_off",      on_click=handle_disable).props("color=grey outline size=sm")
        _owned_btns.append(ui.button("Home",        icon="home",        on_click=handle_home).props("color=primary outline size=sm"))
        _owned_btns.append(ui.button("Enter EXEC",  icon="play_circle", on_click=handle_enter_exec).props("color=secondary outline size=sm"))
        _owned_btns.append(ui.button("Exit EXEC",   icon="stop_circle", on_click=handle_exit_exec).props("color=grey outline size=sm"))
        _pose_names = list(_named_poses_deg())
        if _pose_names:
            # the robot XML's named poses (2026-11-30): pick one, Go to asks first, then moves at GO_TO_SPEED_PCT
            _pose_pick = ui.select(_pose_names, value=_pose_names[0]).props("dense outlined options-dense") \
                .classes("w-36").tooltip("A named pose of this robot (standby: where it waits; park: where it rests "
                                         "switched off; dh_reference; master: the calibration screws)")
            _owned_btns.append(ui.button("Go to", icon="near_me",
                                         on_click=lambda: handle_go_to_pose(_pose_pick.value))
                               .props("color=primary outline size=sm"))
        ui.button("Clear Errors", icon="cancel",        on_click=handle_clear_errors).props("color=negative outline size=sm")
        ui.separator().props("vertical")
        # Display only (the page's angle unit): not an owned command, so never greyed.
        ui.label("Angles").classes("text-sm text-gray-500")
        ui.toggle({'rad': 'rad', 'deg': 'deg'}, value=_page["angle_unit"],
                  on_change=lambda e: _set_angle_unit(e.value)).props("dense") \
            .tooltip("Show angles, angular speeds, accelerations and jerks in radians or degrees, on every tab "
                     "(tables, plots, their CSV, Plan Preview, jog speeds). Display only: nothing sent to the robot "
                     "changes. Back to radians when the page reloads.")

# ─────────────────────────────────────────────────────────────
# JOG CONTROLS
# ─────────────────────────────────────────────────────────────
# Read live jog config from shared memory so a fresh GUI tab reflects whatever
# RTI currently has — XML defaults at boot, or whatever the user last set.
# RTI writes these via JogHandler._mirror_all_to_shared_memory + set_* methods.
# This page's jog state (gui_jog_core.new_jog): those settings — with the XML-equivalent defaults while RTI has not
# started and shared memory reads 0, so the GUI is usable in isolation — and whether this page holds a jog. Starting
# a jog is gated by who holds control (jog_core.start). The release path (jog_core.stop) must ALWAYS go through, and
# this is why the card is dimmed with opacity and not pointer-events:none — a card that stopped receiving the mouse-up
# because control changed hands mid-press would leave the arm jogging with no way for its own button to end it.
_jog = jog_core.new_jog(shared_data, _JOINT_BASE)


def _left_button(e):
    """A mouse event from the LEFT button (a right press opened the context menu and its release never came: the jog
    ran on — 2026-11-18 review G3)."""
    return jog_core.left_button(e)


# The held jog's keep-alive from the browser (2026-11-18 review G3; gui_jog_keepalive.py): every element with the
# class rcb-jog keeps its jog alive while pressed.
try:
    from gui_jog_keepalive import install as _install_jog_keepalive
    _install_jog_keepalive(_exec)
except Exception:                                   # noqa: BLE001 — a page without it still jogs (no dead-man)
    logger.exception("the jog keep-alive unavailable")

with ui.card().classes("w-full mb-2") as _jog_card:
    with ui.row().classes("items-center gap-3 flex-wrap px-3 py-2"):
        ui.label("Jog").classes("font-bold text-sm text-gray-500 uppercase tracking-wide")
        ui.button("Enter JOG", icon="open_with", on_click=lambda: jog_core.enter(_page)
                  ).props("color=primary outline size=sm")
        ui.button("Exit JOG", icon="close", on_click=lambda: jog_core.leave(_page)
                  ).props("color=grey outline size=sm")
        ui.separator().props("vertical")
        ui.label("Speed:").classes("text-sm text-gray-500")
        _speed_init = int(round(_jog['speed_pct'] * 100))
        _jog_speed_slider = ui.slider(min=1, max=100, value=_speed_init).classes("w-36")
        _jog_speed_label  = ui.label(f"{_speed_init}%").classes("text-sm font-mono w-8")

        def _on_jog_speed(e):
            jog_core.set_speed(_jog, e.args)
            _jog_speed_label.set_text(jog_core.speed_text(e.args))
            _refresh_jog_speed_labels()
        _jog_speed_slider.on('update:model-value', _on_jog_speed)

        ui.separator().props("vertical")
        ui.label("Accel:").classes("text-sm text-gray-500")
        _accel_init = int(round(_jog['accel_time'] * 100))
        _jog_accel_slider = ui.slider(min=5, max=400, value=_accel_init).classes("w-36")
        _jog_accel_label  = ui.label(f"{_jog['accel_time']:.2f}s").classes("text-sm font-mono w-12")

        def _on_jog_accel(e):
            _jog_accel_label.set_text(jog_core.accel_text(e.args))
            jog_core.set_accel(_page, _jog, e.args)
        _jog_accel_slider.on('update:model-value', _on_jog_accel)

        ui.separator().props("vertical")
        ui.label("Profile:").classes("text-sm text-gray-500")

        def _on_jog_profile(e):
            jog_core.set_profile(_page, _jog, e.value)
        _jog_profile_toggle = ui.toggle({'trapezoidal': 'TRAPEZOIDAL', 'scurve': 'S-CURVE'},
                                        value=_jog['profile'], on_change=_on_jog_profile)

        with ui.row().classes("items-center gap-2") as _jog_jerk_row:
            ui.separator().props("vertical")
            ui.label("Jerk:").classes("text-sm text-gray-500")
            _jerk_init = int(round(_jog['jerk_factor'] * 10))
            _jog_jerk_slider = ui.slider(min=5, max=200, value=_jerk_init).classes("w-28")
            _jog_jerk_label  = ui.label(f"{_jog['jerk_factor']:.1f}×").classes("text-sm font-mono w-8")
        _jog_jerk_row.bind_visibility_from(_jog_profile_toggle, 'value', value='scurve')

        def _on_jog_jerk(e):
            _jog_jerk_label.set_text(jog_core.jerk_text(e.args))
            jog_core.set_jerk_factor(_page, _jog, e.args)
        _jog_jerk_slider.on('update:model-value', _on_jog_jerk)

        ui.separator().props("vertical")
        ui.label("Control:").classes("text-sm text-gray-500")

        def _on_jog_control_mode(e):
            refusal = jog_core.set_control_mode(_page, _jog, shared_data, e.value)
            if refusal:
                # PD without gravity compensation: RTI refuses it too (robotics/jog.py); said here so that the toggle
                # does not stay on 'pd' (2026-12-15)
                ui.notify(refusal, type="warning")
                e.sender.set_value('pid')
        ui.toggle(['pid', 'pd'], value=_jog['control_mode'], on_change=_on_jog_control_mode)

    _jog_buttons = []  # list of {'neg': btn, 'pos': btn} — used by update_tables() for block indicators

    # Whether a jog button is currently held is this page's jog state (_jog["pressed"], gui_jog_core). It lets
    # mouseleave act as a drag-off safety only when a button was actually pressed, instead of
    # firing jog_stop every time the cursor passes over a button.
    def _jog_button_down(joint_idx, direction):
        jog_core.button_down(_page, _jog, joint_idx, direction)

    def _jog_button_up():
        jog_core.button_up(_page, _jog)

    _jog_max_vel_rad   = [float(v) for v in _xml_cfg['joint_velocity_limit']]
    _jog_ticks_per_rad = jog_core.ticks_per_rad(_xml_cfg, JOINTS)
    _jog_speed_labels = []

    def _refresh_jog_speed_labels():
        texts = jog_core.speed_texts(_jog, _jog_max_vel_rad, _jog_ticks_per_rad, _ang, _ang_label)
        for lbl, text in zip(_jog_speed_labels, texts):
            lbl.set_text(text)

    with ui.row().classes("gap-6 px-3 pb-3 flex-wrap"):
        for _ji in range(6):
            with ui.column().classes("items-start gap-0"):
                with ui.row().classes("items-center gap-1"):
                    ui.label(f"J{_ji + 1}").classes("text-sm font-mono text-gray-500 w-5")
                    _neg = ui.button("◄").props("size=sm flat dense").classes("rcb-jog")
                    _pos = ui.button("►").props("size=sm flat dense").classes("rcb-jog")
                    _neg.on('mousedown',  lambda e, j=_ji: _left_button(e) and _jog_button_down(j, -1), ['button'])
                    _neg.on('mouseup',    lambda e: _jog_button_up())
                    _neg.on('mouseleave', lambda e: _jog_button_up())
                    _pos.on('mousedown',  lambda e, j=_ji: _left_button(e) and _jog_button_down(j, +1), ['button'])
                    _pos.on('mouseup',    lambda e: _jog_button_up())
                    _pos.on('mouseleave', lambda e: _jog_button_up())
                    _jog_buttons.append({'neg': _neg, 'pos': _pos})
                _jog_speed_labels.append(
                    ui.label("").classes("text-xs font-mono text-gray-400 pl-6")
                )
    _refresh_jog_speed_labels()

    # The joysticks (gui_jog_core.joystick_move / joystick_end: the dead zone, the percent, the gate on who holds
    # control — and the stop that is never gated). A joystick held at a FIXED deflection sends no move events but the
    # joint keeps jogging, so "no recent command" is not "idle" for it: the idle release sees it as active
    # (_jog["joystick"]).
    def _joystick_end(e):
        jog_core.joystick_end(_page, _jog)

    def _on_joystick_move(e, joint_idx):
        jog_core.joystick_move(_page, _jog, e.x, joint_idx)   # e.x: nipplejs vector component, -1.0 … +1.0

    ui.separator()
    with ui.row().classes("gap-5 px-3 pt-1 pb-3 flex-wrap"):
        for _ji in range(6):
            with ui.column().classes("items-center gap-1"):
                ui.label(f"J{_ji + 1}").classes("text-xs font-mono text-gray-500")
                ui.joystick(
                    color='#1976D2',
                    size=46,
                    mode='static',
                    lockX=True,
                    on_move=lambda e, j=_ji: _on_joystick_move(e, j),
                    on_end=_joystick_end,
                    throttle=0.05,
                ).style("width:90px; height:90px;").classes("rcb-jog")
                ui.label("← speed →").classes("text-xs text-gray-400")

    # The Cartesian step jog (2026-12-25, gui_cart_step_core.py, TODO/cartesian_step_jog_and_limits_plan.md): one
    # press = ONE small straight-line step of the tool through EXEC (move_linear_rel_world / _rel_tool), refused while
    # the last one has not finished. A HELD button repeats the step (2026-12-26, gui_cart_step_hold.py: the browser
    # says down / still down / up; the core makes step after step, each one a checked move that stops). These buttons
    # do NOT carry rcb-jog (there is no held jog to keep alive in the executor; Stop is the page's own). They are
    # owned buttons: greyed while another client holds control.
    _cart_step = cart_step_core.new_step()
    # The robot XML's software limits (rad): a joint already outside them is named before a step is sent (the planner
    # refuses every straight-line move from such a pose, and that refusal cancels motion until Clear errors).
    _cart_step_limits = ([float(_v) for _v in _xml_cfg["software_joint_limit_negative"][:JOINTS]],
                         [float(_v) for _v in _xml_cfg["software_joint_limit_positive"][:JOINTS]])

    def _cart_step_press(axis, sign, turn):
        cart_step_core.press(_page, _cart_step, shared_data, axis, sign, turn,
                             program_running=_block_program_running, limits=_cart_step_limits)

    # The continuous Cartesian jog (2026-12-30, gui_cart_jog_core.py, TODO/continuous_cartesian_jog_plan.md): the SAME
    # twelve buttons with a switch. "Continuous": hold = the tool moves along the axis in JOG mode (entered by
    # itself), release = jog_stop; the browser's keep-alives become jog_alive (the executor's dead-man). "Step": as
    # before. A release goes to both: whichever holds the button lets go.
    _cart_jog = cart_jog_core.new_jog()

    def _cart_step_down(e):
        button = cart_step_core.button_from(e.args)
        if button is None:
            return
        if _cart_jog["kind"] == "continuous":
            cart_jog_core.down(_page, _cart_jog, shared_data, _jog, _cart_step, *button,
                               program_running=_block_program_running)
        else:
            cart_step_core.hold_down(_page, _cart_step, shared_data, *button,
                                     program_running=_block_program_running, limits=_cart_step_limits)

    def _cart_step_alive(e):
        button = cart_step_core.button_from(e.args)
        if button is not None and not cart_jog_core.alive(_page, _cart_jog, *button):
            cart_step_core.hold_alive(_page, _cart_step, *button)

    def _cart_step_up(e):
        cart_step_core.hold_up(_cart_step)
        cart_jog_core.up(_page, _cart_jog)

    # Without the browser's half a button is a plain click again: one press = one step, no repeat, and no continuous
    # jog (it needs the release and the keep-alives).
    try:
        import gui_cart_step_hold as _cart_step_hold
        _cart_step_hold.install(_cart_step_down, _cart_step_alive, _cart_step_up)
    except Exception:                               # noqa: BLE001
        _cart_step_hold = None  # type: ignore[assignment]
        _cart_jog["kind"] = "step"
        logger.exception("the Cartesian buttons' hold unavailable")

    _cart_jog_limits = _xml_cfg.get("jog_tool_limits")      # the jog's top tool speed (m/s, rad/s), for the card

    def _on_cart_step_speed(e):
        got = cart_step_core.set_speed(_cart_step, e.args)
        if got is not None:
            _cart_step_speed_lbl.set_text(f"{got:g}%")

    ui.separator()
    with ui.row().classes("items-center gap-3 flex-wrap px-3 pt-2"):
        ui.label("Cartesian").classes("font-bold text-sm text-gray-500 uppercase tracking-wide")
        _cart_kind = ui.toggle({"continuous": "Continuous", "step": "Step"}, value=_cart_jog["kind"],
                               on_change=lambda e: cart_jog_core.set_kind(_page, _cart_jog, e.value)).props("size=sm")
        _cart_kind.set_visibility(_cart_step_hold is not None)
        ui.toggle(list(cart_step_core.FRAMES), value=_cart_step["frame"],
                  on_change=lambda e: cart_step_core.set_frame(_cart_step, e.value)).props("size=sm")
        with ui.row().classes("items-center gap-3 flex-wrap") as _cart_jog_row:
            ui.separator().props("vertical")
            ui.label("Speed:").classes("text-sm text-gray-500")
            _cart_jog_speed_lbl = ui.label(cart_jog_core.speed_text(_jog, _cart_jog_limits)
                                           ).classes("text-sm font-mono")
            ui.label("hold = the tool moves, release = stop; the Jog speed slider; through JOG mode (entered by "
                     "itself)").classes("text-xs text-gray-400")
        _cart_jog_row.bind_visibility_from(_cart_kind, 'value', value='continuous')
        with ui.row().classes("items-center gap-3 flex-wrap") as _cart_step_row:
            ui.separator().props("vertical")
            ui.toggle({_s: f"{_s:g} mm" for _s in cart_step_core.STEPS_MM}, value=_cart_step["mm"],
                      on_change=lambda e: cart_step_core.set_size(_cart_step, False, e.value)).props("size=sm")
            ui.toggle({_s: f"{_s:g} deg" for _s in cart_step_core.STEPS_DEG}, value=_cart_step["deg"],
                      on_change=lambda e: cart_step_core.set_size(_cart_step, True, e.value)).props("size=sm")
            ui.separator().props("vertical")
            ui.label("Speed:").classes("text-sm text-gray-500")
            _cart_step_speed = ui.slider(min=cart_step_core.MIN_SPEED_PCT, max=cart_step_core.MAX_SPEED_PCT,
                                         value=_cart_step["speed"]).classes("w-28")
            _cart_step_speed_lbl = ui.label(f"{_cart_step['speed']:g}%").classes("text-sm font-mono w-8")
            _cart_step_speed.on('update:model-value', _on_cart_step_speed)
            ui.label("one press = one step, hold = step after step; through EXEC mode (entered by itself)"
                     ).classes("text-xs text-gray-400")
        _cart_step_row.bind_visibility_from(_cart_kind, 'value', value='step')
    with ui.row().classes("items-center gap-4 px-3 pb-3 flex-wrap"):
        for _turn in (False, True):
            for _ai, _axis in enumerate(cart_step_core.AXES):
                _name = f"R{_axis.lower()}" if _turn else _axis
                with ui.row().classes("items-center gap-1"):
                    for _sign, _mark in ((-1, "-"), (+1, "+")):
                        _step_btn = ui.button(f"{_name}{_mark}").props("outline size=md no-caps")
                        if _cart_step_hold is not None:
                            _step_btn.classes(_cart_step_hold.button_class(_turn, _ai, _sign))
                        else:
                            _step_btn.on_click(lambda a=_ai, g=_sign, t=_turn: _cart_step_press(a, g, t))
                        _owned_btns.append(_step_btn)
        _cart_step_last = ui.label("").classes("text-xs font-mono text-gray-500")

# Another arm plugged in than the one RTI started with (2026-11-28, gui_runtime_restart.py): a banner on every page with
# "Restart the runtime…" — RTI loads each drive's Kt and runs its start-up checks only at start. In a try (review G8).
try:
    from gui_page_lifecycle import Guarded as _BannerGuard  # noqa: E402
    from gui_runtime_restart import add_arm_changed_banner  # noqa: E402
    ui.timer(1.0, _BannerGuard(add_arm_changed_banner(shared_data, JOINTS), "the arm-changed banner", logger))
except Exception:
    logger.exception("arm-changed banner unavailable")

# The factory login password still set (2026-12-09, gui_password.py, utility/box_password.py): a banner on every page
# with "Change the password…" — the image's boxes all start with the same one and SSH password login on. In a try.
try:
    from gui_page_lifecycle import Guarded as _BannerGuard  # noqa: E402
    from gui_password import add_password_banner  # noqa: E402
    ui.timer(2.0, _BannerGuard(add_password_banner(), "the password banner", logger))
except Exception:
    logger.exception("password banner unavailable")

# ─────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────
with ui.tabs().classes("w-full") as tabs:
    tab_joints  = ui.tab('Joints & TCP',   icon='timeline')
    tab_motor   = ui.tab('Motor',          icon='electric_bolt')
    tab_gripper = ui.tab('Gripper',        icon='back_hand')
    tab_diag    = ui.tab('RT Diagnostics', icon='speed')
    tab_power   = ui.tab('Power & CB',     icon='bolt')
    tab_io      = ui.tab('I/O',            icon='device_hub')
    tab_sysinfo = ui.tab('System Info',    icon='computer')
    tab_errors  = ui.tab('Errors',         icon='error')
    tab_safety  = ui.tab('Safety',         icon='health_and_safety')  # checks + live margins (gui_safety_tab.py)
    tab_activity = ui.tab('Activity Log',  icon='history')
    tab_logs    = ui.tab('Logs',           icon='article')     # the log files + support bundle (gui_logs_tab.py)
    tab_incidents = ui.tab('Recordings',   icon='video_library')  # captures + incident dumps (gui_incidents_tab.py)
    tab_camera  = ui.tab('Camera',         icon='videocam')   # the gripper's camera (gui_camera_tab.py, 2026-11-24)
    tab_pid     = ui.tab('PID Config',     icon='tune')
    tab_filters = ui.tab('Tune Filters',   icon='graphic_eq')
    tab_preview = ui.tab('Plan Preview',   icon='play_circle')
    tab_plots   = ui.tab('Plots',          icon='show_chart')
    tab_firmware = ui.tab('Firmware',      icon='memory')
    tab_drive_params = ui.tab('Drive parameters', icon='settings_input_component')   # gui_drive_params_tab.py
    tab_loop_tuner = ui.tab('Loop tuner', icon='ssid_chart')   # a joint's control loops seen and tuned (gui_loop_tuner.py)
    tab_pd_gains = ui.tab('PD gains',     icon='compress')    # stiffness / damping slid while the arm holds in PD (gui_pd_tab.py)
    tab_first_run = ui.tab('First run',    icon='fact_check')  # the first-run check (gui_first_run_tab.py)
    tab_mastering = ui.tab('Mastering',    icon='straighten')  # each joint's home offset per arm (gui_mastering_tab.py)
    tab_walls   = ui.tab('Walls',          icon='fence')     # TEMPORARY freedrive wall tuner (gui_walls_tab.py)
    tab_j5_test = ui.tab('J5 test',        icon='pan_tool')  # TEMPORARY J5 push test panel (gui_j5_test_tab.py)
    tab_blocks  = ui.tab('Blocks',         icon='extension')  # block programming (blockly/); no panel, see below
tabs.set_value('Joints & TCP')

with ui.tab_panels(tabs, value=tab_joints).classes("w-full"):

    # ─── Joints & TCP ───────────────────────────────────────
    with ui.tab_panel(tab_joints):
        ui.label("Joint Data").classes("text-sm font-semibold mt-2 mb-1 text-gray-600 uppercase tracking-wide")
        joint_table = ui.table(columns=joint_columns, rows=[]).classes("w-full")

        ui.separator().classes("my-3")
        ui.label("TCP Pose & Forces").classes("text-sm font-semibold mb-1 text-gray-600 uppercase tracking-wide")
        tcp_table = ui.table(columns=tcp_columns, rows=[]).classes("w-full")

    # ─── Motor ──────────────────────────────────────────────
    with ui.tab_panel(tab_motor):
        with ui.row().classes("gap-4 mb-3 flex-wrap"):
            motor_conn_badges = []
            motor_err_badges  = []
            for _i in range(JOINTS):
                with ui.column().classes("items-center gap-1"):
                    ui.label(f"J{_i+1}").classes("text-xs font-bold text-gray-500")
                    _cb = ui.badge("CONNECTED").props("color=positive")
                    _eb = ui.badge("NO ERRORS").props("color=positive outline")
                    motor_conn_badges.append(_cb)
                    motor_err_badges.append(_eb)

        ui.label("Motor Telemetry").classes("text-sm font-semibold mt-2 mb-1 text-gray-600 uppercase tracking-wide")
        motor_table = ui.table(columns=motor_columns, rows=[]).classes("w-full")

        ui.separator().classes("my-3")
        with ui.row().classes("items-center gap-3 mb-1"):
            ui.label("CAN Commands Sent").classes("text-sm font-semibold text-gray-600 uppercase tracking-wide")
            sent_mode_badge = ui.badge("—").props("color=grey outline")
        ui.label("Exactly what RTI put on the wire this tick, in motor space (after rad→ticks / "
                 "Nm→mA and int truncation). '—' = channel not commanded, which is different "
                 "from a commanded 0. Arm joints on the dispatch path only — homing does its "
                 "own sends and the gripper has its own path.").classes("text-xs text-gray-400 mb-1")
        sent_table = ui.table(columns=sent_columns, rows=[]).classes("w-full")

        ui.separator().classes("my-3")
        ui.label("Temperature / Voltage / Kt").classes("text-sm font-semibold mb-1 text-gray-600 uppercase tracking-wide")
        info_table = ui.table(columns=info_columns, rows=[]).classes("w-full")

        ui.separator().classes("my-3")
        ui.label("Error Flags").classes("text-sm font-semibold mb-1 text-gray-600 uppercase tracking-wide")
        error_table = ui.table(columns=error_columns, rows=[]).classes("w-full")

    # ─── Gripper ────────────────────────────────────────────
    with ui.tab_panel(tab_gripper):
        with ui.row().classes("items-center gap-3 mb-3"):
            gripper_conn_badge = ui.badge("GRIPPER: UNKNOWN").props("color=grey")
            gripper_mode_badge = ui.badge("MODE: ---").props("color=grey outline")
            gripper_err_badge  = ui.badge("NO ERRORS").props("color=positive outline")
            gripper_err_badge.set_visibility(False)

        # ─── Gripper Command (firmware mode) ────────────────────
        # In firmware mode, RTI sends Send_gripper_data_pack every tick with
        # activate forced to 1. To take the firmware path offline, flip the
        # mode toggle to MOTOR. The action flag below toggles movement vs hold.
        # This page's sliders, its last command and the Mode toggle's bookkeeping; what each control sends is
        # gui_gripper_core's (Stop holds the jaws where they are, Idle releases them, a toggle set from code sends
        # nothing: review G7).
        _gripper = gripper_core.new_gripper()

        def _gr_move(pos):
            gripper_core.move(_page, _gripper, shared_data, pos)

        def _gr_idle():
            gripper_core.idle(_page, _gripper)

        def _gr_stop():
            gripper_core.stop(_page, _gripper, shared_data)

        def _on_gripper_ctrl_mode(e):
            gripper_core.set_mode(_page, _gripper, e.value, time.monotonic())

        with ui.card().classes("w-full mb-3"):
            with ui.row().classes("items-center gap-3 flex-wrap px-3 py-2"):
                ui.label("Gripper Command").classes("font-bold text-sm text-gray-500 uppercase tracking-wide")
                ui.label("Mode:").classes("text-sm text-gray-500")
                gripper_ctrl_mode_toggle = ui.toggle(['motor', 'firmware'], value='motor',
                                                    on_change=_on_gripper_ctrl_mode)
                ui.separator().props("vertical")
                ui.button("Open",  icon="open_in_full",  on_click=lambda: _gr_move(0)  ).props("color=primary outline size=sm")
                ui.button("Close", icon="close_fullscreen",on_click=lambda: _gr_move(255)).props("color=primary outline size=sm")
                ui.button("Goto",  icon="play_arrow",    on_click=lambda: gripper_core.goto(_page, _gripper, shared_data)).props("color=primary outline size=sm")
                ui.button("Stop",  icon="stop",          on_click=_gr_stop      ).props("color=warning outline size=sm") \
                    .tooltip("Halt in place — holds the jaws where they are (still gripping)")
                ui.button("Idle",  icon="power_settings_new", on_click=_gr_idle ).props("color=warning outline size=sm") \
                    .tooltip("Release — no active command. Limp on SSG48, velocity-0 hold on MSG")
                ui.separator().props("vertical")
                ui.button("Calibrate", icon="straighten", on_click=lambda: gripper_core.calibrate(_page)).props("color=secondary outline size=sm")

            with ui.row().classes("items-center gap-3 flex-wrap px-3 pb-1"):
                ui.label("Status:").classes("text-sm text-gray-500")
                gripper_status_label = ui.label("---").classes("text-sm font-mono font-bold")

            with ui.row().classes("items-center gap-3 flex-wrap px-3 pb-3"):
                ui.label("Pos:").classes("text-sm text-gray-500")
                _gr_pos_slider = ui.slider(min=0, max=255, value=0).classes("w-40")
                _gr_pos_label  = ui.label("0").classes("text-sm font-mono w-10")
                def _on_gr_pos(e):
                    _gr_pos_label.set_text(gripper_core.set_slider(_gripper, "position", e.args))
                _gr_pos_slider.on('update:model-value', _on_gr_pos)

                ui.separator().props("vertical")
                ui.label("Spd:").classes("text-sm text-gray-500")
                _gr_spd_slider = ui.slider(min=0, max=255, value=100).classes("w-40")
                _gr_spd_label  = ui.label("100").classes("text-sm font-mono w-10")
                def _on_gr_spd(e):
                    _gr_spd_label.set_text(gripper_core.set_slider(_gripper, "speed", e.args))
                _gr_spd_slider.on('update:model-value', _on_gr_spd)

                ui.separator().props("vertical")
                ui.label("Cur (mA):").classes("text-sm text-gray-500")
                _gr_cur_slider = ui.slider(min=1, max=1500, value=200).classes("w-40")   # set_gripper: 1 mA up (2026-10-24)
                _gr_cur_label  = ui.label("200").classes("text-sm font-mono w-12")
                def _on_gr_cur(e):
                    _gr_cur_label.set_text(gripper_core.set_slider(_gripper, "current", e.args))
                _gr_cur_slider.on('update:model-value', _on_gr_cur)


        ui.label("Gripper Status").classes("text-sm font-semibold mt-2 mb-1 text-gray-600 uppercase tracking-wide")
        gripper_table = ui.table(columns=gripper_columns, rows=[]).classes("w-full")

        # Change the gripper while the arm keeps its homing (gui_gripper_change.py, 2026-11-17); built in a try
        try:
            from gui_gripper_change import add_change_card, homing_end_pose

            def _chg_pose_deg(steps):
                pose = homing_end_pose(steps)
                return None if pose is None else [None if v is None else math.degrees(v) for v in pose]
            _grip_raw_c = _xml_cfg.get('gripper_CAN_gripper', 0)
            add_change_card(shared_data, _exec, not (isinstance(_grip_raw_c, float) and math.isnan(_grip_raw_c))
                            and int(_grip_raw_c) == 1, current=str(_xml_cfg.get('gripper_name') or ""),
                            # 2026-11-18: Change gripper first moves to the pose a homing ends in (the user)
                            pose_deg=_chg_pose_deg(_xml_cfg.get('homing_sequence')))
        except Exception:
            logger.exception("the Change-gripper card unavailable")

        ui.separator().classes("my-3")
        ui.label("Gripper Motor Health").classes("text-sm font-semibold mb-1 text-gray-600 uppercase tracking-wide")
        with ui.grid(columns=2).classes("gap-x-8 gap-y-1 font-mono text-sm mt-1 mb-2"):
            ui.label("Position (ticks)"); grp_motor_pos_lbl    = ui.label("---")
            ui.label("Speed (ticks/s)"); grp_motor_spd_lbl    = ui.label("---")
            ui.label("Current (mA)");    grp_motor_cur_lbl    = ui.label("---")
            ui.label("Temperature (°C)"); grp_motor_temp_lbl  = ui.label("---")
            ui.label("Voltage");          grp_motor_volt_lbl  = ui.label("---")
            ui.label("Kt (Nm/A)");        grp_motor_kt_lbl    = ui.label("---")
            ui.label("HW Version");       grp_motor_hw_lbl    = ui.label("---")
            ui.label("SW Version");       grp_motor_sw_lbl    = ui.label("---")
            ui.label("Serial");           grp_motor_sn_lbl    = ui.label("---")
            ui.label("When idle").tooltip(IDLE_TOOLTIP); grp_motor_idle_lbl = ui.label("---")
            ui.label("Board ID");         grp_motor_board_lbl = ui.label("---")
            # the gripper drive's tool id against the gripper XML's, and its Store button (gui_gripper_tool.py,
            # 2026-11-17); built in a try: a failure must not break the page
            ui.label("Tool ID")
            try:
                from gui_gripper_tool import add_tool_cell
                grp_tool_cell = add_tool_cell(exec_fn=_exec)
            except Exception:
                logger.exception("gripper tool ID line unavailable")
                grp_tool_cell = None

        ui.label("Gripper Motor Error Flags").classes("text-sm font-semibold mb-1 text-gray-600 uppercase tracking-wide")
        grp_motor_err_columns = [
            {'name': 'temp',  'label': 'Temp',     'field': 'temp'},
            {'name': 'enc',   'label': 'Encoder',  'field': 'enc'},
            {'name': 'vbus',  'label': 'VBUS',     'field': 'vbus'},
            {'name': 'drv',   'label': 'Driver',   'field': 'drv'},
            {'name': 'vel',   'label': 'Velocity', 'field': 'vel'},
            {'name': 'cur',   'label': 'Current',  'field': 'cur'},
            {'name': 'estop', 'label': 'EStop',    'field': 'estop'},
            {'name': 'wd',    'label': 'Watchdog', 'field': 'wd'},
            # The MOTOR DRIVER's own calibration (commutation/encoder, factory-level) — not the
            # gripper mechanism's stroke calibration shown as 'Gripper Calibrated' in the status table.
            {'name': 'cal',   'label': 'Motor Calibrated','field': 'cal'},
        ]
        grp_motor_err_table = ui.table(columns=grp_motor_err_columns, rows=[]).classes("w-full mb-3")

        ui.separator().classes("my-3")
        ui.label("Gripper Joint (SI units)").classes("text-sm font-semibold mb-1 text-gray-600 uppercase tracking-wide")
        with ui.grid(columns=4).classes("gap-3 font-mono text-sm mt-1"):
            ui.label("").classes("font-bold")
            ui.label("Position (m)").classes("font-bold")
            ui.label("Speed (m/s)").classes("font-bold")
            ui.label("Force (N)").classes("font-bold")

            ui.label("Actual")
            grp_pos_actual_lbl = ui.label("---")
            grp_spd_actual_lbl = ui.label("---")
            grp_frc_actual_lbl = ui.label("---")

            ui.label("Target")
            grp_pos_target_lbl = ui.label("---")
            grp_spd_target_lbl = ui.label("---")
            grp_frc_target_lbl = ui.label("---")

            ui.label("Commanded")
            grp_pos_cmd_lbl = ui.label("---")
            grp_spd_cmd_lbl = ui.label("---")
            grp_frc_cmd_lbl = ui.label("---")

        # The jaws where the collision check puts them: the CAD, live from the gripper's report (gui_jaw_view.py)
        try:
            from gui_jaw_view import add_jaw_view
            add_jaw_view(shared_data, _xml_cfg, int(_sys_cfg["joint_num"]))
        except Exception:
            logger.exception("jaw view unavailable")

    # ─── RT Diagnostics ─────────────────────────────────────
    with ui.tab_panel(tab_diag):
        with ui.card().classes("w-full mb-3"):
            ui.label("Loop Health").classes("text-sm font-semibold mb-2 text-gray-600 uppercase tracking-wide")
            with ui.row().classes("gap-6 font-mono text-sm flex-wrap"):
                ts_label                = ui.label("Timestamp: ---")
                tick_label              = ui.label("Tick: ---")
                gripper_connected_label = ui.label("Gripper: ---")
                hall_index_label        = ui.label("Hall: ---")
                additional_pin2_label   = ui.label("Pin2: ---")
                edge_detect_label       = ui.label("Edge: ---")

            with ui.row().classes("gap-6 font-mono text-sm flex-wrap mt-1"):
                safety_violation_label = ui.label("Safety violation: NO")
                error_active_label     = ui.label("Error active: 0")
                can_error_nodes_label  = ui.label("CAN nodes in error: 0")
                can_old_data_label     = ui.label("CAN old-data flags: 0")

            ui.separator().classes("my-2")
            ui.label("Timing").classes("text-sm font-semibold text-gray-600 uppercase tracking-wide")
            # p95/p99 are a rolling window over the last ~500 ticks (always fresh,
            # never need a manual reset). "Peak" is since-start and can be zeroed
            # with the button below — see handle_reset_loop_stats.
            with ui.grid(columns=6).classes("gap-x-6 gap-y-1 font-mono text-sm mt-1"):
                ui.label("").classes("font-bold")
                ui.label("Current").classes("font-bold")
                ui.label("EMA avg").classes("font-bold")
                ui.label("p95").classes("font-bold")
                ui.label("p99").classes("font-bold")
                ui.label("Peak").classes("font-bold")

                ui.label("Period (ms)")
                period_cur_label  = ui.label("—")
                period_avg_label  = ui.label("—")
                period_p95_label  = ui.label("—")
                period_p99_label  = ui.label("—")
                period_peak_label = ui.label("—")

                # Informational mirror of the Period row above — the ms figures stay the
                # authority. Only Current/EMA are inverted: 1/period flips a percentile's
                # tail (p99 period is the SLOW tail, so its Hz is the 1st percentile), and
                # 1/peak-period is the LOWEST rate, not a peak. Showing those under p95/p99/
                # Peak headers would read backwards, so they stay blank — same choice the
                # GUI Loop panel below already makes.
                ui.label("Rate (Hz)")
                rate_cur_label    = ui.label("—")
                rate_avg_label    = ui.label("—")
                ui.label("")
                ui.label("")
                ui.label("")

                ui.label("Exec (ms)")
                exec_cur_label    = ui.label("—")
                exec_avg_label    = ui.label("—")
                exec_p95_label    = ui.label("—")
                exec_p99_label    = ui.label("—")
                exec_peak_label   = ui.label("—")

                ui.label("Jitter (µs)")
                jitter_cur_label  = ui.label("—")
                jitter_avg_label  = ui.label("—")
                ui.label("")
                ui.label("")
                jitter_peak_label = ui.label("—")

                ui.label("Overruns")
                overrun_label     = ui.label("0")
                ui.label("")
                ui.label("")
                ui.label("")
                ui.label("")

                # How far behind the CAN bus this loop is running. Healthy = a few ms; 100 ms+
                # means RTI is controlling on stale measurements (no PID tuning fixes that).
                with ui.row().classes("items-center gap-1 no-wrap"):
                    ui.label("CAN age (ms)")
                    with ui.icon("help_outline").classes("text-gray-400 cursor-help text-sm"):
                        # Plain labels rather than ui.html/ui.markdown: their signatures have
                        # changed across NiceGUI versions (3.3 made ui.html's `sanitize` a
                        # required kwarg), and a tooltip is not worth a version dependency.
                        with ui.tooltip().classes("max-w-sm"), ui.column().classes("gap-1 py-1"):
                            ui.label("How long the CAN frames waited for RTI's read.") \
                                .classes("font-semibold")
                            ui.label(
                                "With the read first (the default since 2026-10-12) the commands leave early, the "
                                "replies come back early and wait longer for the next read: ~0.3 ms more here than "
                                "in the old order is MARGIN for the last joints, not older data. How old the data "
                                "is when it reaches the motors is the Loop delay row (3.8 vs 7.8 ms).")
                            ui.label(
                                "Each tick RTI drains the CAN socket. Every frame carries a "
                                "kernel arrival timestamp, so this is how long the oldest frame "
                                "sat in the buffer before RTI read it — how far behind the bus "
                                "the loop is running.")
                            ui.label("Current = worst frame this tick · min = best this tick · "
                                     "Peak = worst since reset").classes("italic")
                            ui.label("HEALTHY: under one tick (<4 ms).").classes("font-semibold")
                            ui.label(
                                "Draining once per tick means a frame arriving just after a "
                                "drain waits for the next one, so 0–4 ms is the floor, not a "
                                "fault. A spread between min and Current is normal and good.")
                            ui.label("BAD: min ≈ Current, both tens of ms.").classes("font-semibold")
                            ui.label(
                                "That is uniform staleness = a receive backlog. RTI is acting "
                                "on the past: commanded-vs-actual looks phase-shifted, errors "
                                "latch on stale state, and no amount of PID tuning fixes it.")
                            ui.label(
                                "Reads 0 on a silent bus (no frames to age) — CAN_LOST and "
                                "CAN_STALE cover that case instead.").classes("italic")
                # 6 cells to match the grid: name | Current | (min in the EMA col) | p95 | p99 | Peak
                can_age_label      = ui.label("—")
                can_age_min_label  = ui.label("—")
                ui.label("")
                ui.label("")
                can_age_peak_label = ui.label("—")

            # The control loop's delay per joint, ON REQUEST (2026-10-25): the button runs tools/loop_delay.py, which
            # records the bus with candump and RTI's read times from its trace — RTI does nothing for it. Until then RTI
            # measured it live (utility/loop_delay_meter.py) and its socket-filter switches stalled the tick now and then.
            async def _measure_loop_delay():
                loop_delay_button.disable()
                loop_delay_label.text = f"measuring for {rt_diagnostics_core.LOOP_DELAY_S} s ..."
                try:
                    res = await rt_diagnostics_core.measure_loop_delay()
                finally:
                    loop_delay_button.enable()
                loop_delay_label.text = rt_diagnostics_core.loop_delay_text(res)

            with ui.row().classes("items-center gap-1 no-wrap mt-2 font-mono text-sm"):
                ui.label("Loop delay (ms)")
                with ui.icon("help_outline").classes("text-gray-400 cursor-help text-sm"):
                    with ui.tooltip().classes("max-w-md"), ui.column().classes("gap-1 py-1"):
                        ui.label("How old a joint's measurement is when the command computed from it reaches "
                                 "the drive.").classes("font-semibold")
                        ui.label(
                            "Per joint: from the moment the joint's CAN reply (its position, speed, current) "
                            "arrives to the moment the CAN command RTI computed from that reply leaves. Measured "
                            f"when you press Measure, never on its own: for {rt_diagnostics_core.LOOP_DELAY_S} s a separate process "
                            "records the CAN bus (candump: the replies and our commands with the kernel's times) "
                            "and RTI's CAN read times from its trace; median / max over those ticks. RTI does "
                            "nothing for it (tools/loop_delay.py; the same from a terminal).")
                        ui.label("Until 2026-10-25 RTI measured this live and switched a CAN socket filter "
                                 "inside its tick; that call waits for the kernel's network lock, so a network "
                                 "change elsewhere (a Wi-Fi reconnect) stalled the loop 8-44 ms now and then "
                                 "(LOOP_CRITICAL).").classes("italic")
                        ui.label("Normal tick order: ~7.8 ms. The reply arrives while RTI sleeps, is read in "
                                 "the next tick, used by the tick after that, and that command leaves only when "
                                 "RTI sleeps again — about two ticks.")
                        ui.label("Option B (read first, send early — the default since 2026-10-12, system.xml "
                                 "<can_read_first>): ~3.8 ms, about one tick: the reply is read at the start of "
                                 "the next tick and the command computed from it leaves right away.")
                        ui.label(
                            "What it matters for: loops OUR software closes on the measured state — the "
                            "haptic walls in freedrive, a PC's own force / impedance control in hard RTI. "
                            "The drives close their position loops themselves, so path tracking does not "
                            "depend on it (measured: 66 / 68 unchanged with option B).").classes("italic")
                        ui.label("A max one tick (~4 ms) above the median = a reply that came after RTI's read "
                                 "now and then; often = load on the Pi.")
                loop_delay_button = ui.button(f"Measure ({rt_diagnostics_core.LOOP_DELAY_S} s)", icon="timer",
                                              on_click=_measure_loop_delay).props("color=grey outline size=sm")
                loop_delay_order_label = ui.label("—").classes("text-gray-500 ml-2")
            loop_delay_label = ui.label("not measured — press Measure").classes("font-mono text-sm")

            with ui.row().classes("mt-2 gap-2"):
                ui.button("Reset Loop Stats (peaks)", icon="restart_alt",
                          on_click=handle_reset_loop_stats).props("color=grey outline size=sm")
                ui.button("Reload Filters", icon="tune",
                          on_click=handle_reload_filters).props("color=grey outline size=sm")

        # ── RTI mode (external PC streaming) ───────────────────
        # Reads rti_substate / control_success_rate / rti_consecutive_misses, all written
        # every tick by motion/rti_handler.py. Inactive most of the time — the whole card
        # dims to grey when no PC is paired so it is not permanent noise.
        with ui.card().classes("w-full mt-3"):
            with ui.row().classes("items-center gap-3 mb-2"):
                ui.label("RTI Mode (external control)") \
                    .classes("text-sm font-semibold text-gray-600 uppercase tracking-wide")
                rti_substate_badge = ui.badge("NO PC PAIRED").props("color=grey outline")
                with ui.icon("help_outline").classes("text-gray-400 cursor-help text-sm"):
                    with ui.tooltip().classes("max-w-sm"), ui.column().classes("gap-1 py-1"):
                        ui.label("Live health of the UDP link to the controlling PC.") \
                            .classes("font-semibold")
                        ui.label("Two numbers, deliberately measuring different things:")
                        ui.label("Misses = ticks since the last command. Reacts on the NEXT "
                                 "tick. This is what actually stops the robot when it exceeds "
                                 "the budget. Watch this one.").classes("font-semibold")
                        ui.label(
                            f"Success = fraction of the last {SUCCESS_WINDOW_TICKS} ticks that "
                            "carried a command. A deliberately damped gauge — a shorter window "
                            "could not carry its own thresholds (at 25 samples, two dropped "
                            "packets would read as 'unreliable'). It reports; it never stops "
                            "anything.")
                        ui.label("Only meaningful in robot-clocked mode.").classes("italic")
                        ui.label(
                            "In PC-clocked mode the PC sends at its own rate, so a healthy "
                            "100 Hz stream against a 250 Hz loop reads ~40% by design. Read "
                            "Misses instead.").classes("italic")
            with ui.row().classes("gap-6 font-mono text-sm flex-wrap"):
                rti_success_label      = ui.label("Success: —")
                rti_misses_label       = ui.label("Misses: —")
                rti_worst_misses_label = ui.label("Worst run: —")
            with ui.row().classes("gap-6 font-mono text-sm flex-wrap mt-1"):
                rti_bw_tx_label    = ui.label("TX: —")
                rti_bw_rx_label    = ui.label("RX: —")
                rti_bw_total_label = ui.label("Total: —")
                rti_discard_label  = ui.label("Discarded: —")
                with ui.icon("help_outline").classes("text-gray-400 cursor-help text-sm"):
                    with ui.tooltip().classes("max-w-sm"), ui.column().classes("gap-1 py-1"):
                        ui.label("UDP link bandwidth, averaged over 1 second.") \
                            .classes("font-semibold")
                        ui.label("TX = robot → PC state packets. Scales directly with the "
                                 "active data recipe — switching from 'standard' to 'full' "
                                 "multiplies it several times over. This is the number to "
                                 "check before putting RTI on WiFi.")
                        ui.label("RX = PC → robot commands. Fixed 101 bytes per packet.")
                        ui.label("Discarded = command packets thrown away because a newer "
                                 "one had already arrived in the same tick.").classes("font-semibold")
                        ui.label(
                            "Only the newest setpoint per tick can be applied. A PC sending "
                            "faster than the loop ticks loses the rest — and NOTHING else "
                            "shows it: success rate still reads 100% (a command did arrive) "
                            "and misses still read 0. A 500 Hz sender against this 250 Hz "
                            "loop reads ~50% here and perfect everywhere else.")
                        ui.label("Nonzero in robot-clocked mode means the PC is "
                                 "double-sending.").classes("italic")

        with ui.card().classes("w-full"):
            ui.label("CAN Node Status").classes("text-sm font-semibold mb-2 text-gray-600 uppercase tracking-wide")
            rti_table = ui.table(columns=rti_columns, rows=[]).classes("w-full")
            ui.separator().classes("my-2")
            received_ids_label       = ui.label("Received IDs: []").classes("font-mono text-sm")
            latest_commands_id_label = ui.label("Latest Commands: []").classes("font-mono text-sm")

        with ui.card().classes("w-full mt-3"):
            ui.label("GUI Loop").classes("text-sm font-semibold mb-2 text-gray-600 uppercase tracking-wide")
            with ui.grid(columns=4).classes("gap-x-6 gap-y-1 font-mono text-sm mt-1"):
                ui.label("").classes("font-bold")
                ui.label("Current").classes("font-bold")
                ui.label("EMA avg").classes("font-bold")
                ui.label("Peak").classes("font-bold")

                ui.label("Period (ms)")
                gui_period_cur_label  = ui.label("—")
                gui_period_avg_label  = ui.label("—")
                gui_period_peak_label = ui.label("—")

                ui.label("Exec (ms)")
                gui_exec_cur_label    = ui.label("—")
                gui_exec_avg_label    = ui.label("—")
                gui_exec_peak_label   = ui.label("—")

                ui.label("Rate (Hz)")
                gui_fps_cur_label     = ui.label("—")
                gui_fps_avg_label     = ui.label("—")
                ui.label("")

    # ─── Power & Control Board ──────────────────────────────
    with ui.tab_panel(tab_power):
        with ui.row().classes("gap-4 items-start flex-wrap"):
            with ui.card().classes("flex-1"):
                ui.label("Electrical").classes("text-sm font-semibold mb-2 text-gray-600 uppercase tracking-wide")
                with ui.grid(columns=2).classes("gap-x-6 gap-y-1 font-mono text-sm"):
                    ui.label("VBUS 1");    cb_vbus1_label   = ui.label("--- mV")
                    ui.label("VBUS 2");    cb_vbus2_label   = ui.label("--- mV")
                    ui.label("Current");   cb_current_label = ui.label("--- mA")
                    ui.label("Power");     cb_power_label   = ui.label("--- W")

            with ui.card().classes("flex-1"):
                ui.label("States").classes("text-sm font-semibold mb-2 text-gray-600 uppercase tracking-wide")
                with ui.grid(columns=2).classes("gap-x-6 gap-y-1 font-mono text-sm"):
                    ui.label("Relay");        cb_relay_label     = ui.label("---")
                    ui.label("Precharge");    cb_precharge_label = ui.label("---")
                    ui.label("Brake Res.");   cb_brake_label     = ui.label("---")
                    ui.label("CB Error");     cb_error_label     = ui.label("---")

            with ui.card().classes("flex-1"):
                ui.label("Versions").classes("text-sm font-semibold mb-2 text-gray-600 uppercase tracking-wide")
                with ui.grid(columns=2).classes("gap-x-6 gap-y-1 font-mono text-sm"):
                    ui.label("HW Version");  cb_hw_label    = ui.label("---")
                    ui.label("SW Version");  cb_sw_label    = ui.label("---")
                    ui.label("Batch Date");  cb_batch_label = ui.label("---")
                    ui.label("Serial No.");  cb_sn_label    = ui.label("---")
                    # Declared in config/system.xml (the board does not report it): what the E-stop policy assumes.
                    from hardware.control_box import describe as _describe_pcb
                    ui.label("PCB (config)"); ui.label(f"v{_sys_cfg.get('pcb_version', 1)}").tooltip(_describe_pcb(_sys_cfg.get('pcb_version', 1)))

    # ─── I/O ────────────────────────────────────────────────
    with ui.tab_panel(tab_io):
        with ui.row().classes("gap-4 items-start flex-wrap"):

            with ui.card().classes("flex-1 min-w-48"):
                ui.label("Inputs").classes("text-sm font-semibold mb-2 text-gray-600 uppercase tracking-wide")
                with ui.grid(columns=2).classes("gap-x-4 gap-y-2 font-mono text-sm items-center"):
                    ui.label("Isolated In 1"); io_in1_badge  = ui.badge("LOW").props("color=grey outline")
                    ui.label("Isolated In 2"); io_in2_badge  = ui.badge("LOW").props("color=grey outline")
                    ui.label("Isolated In 3"); io_in3_badge  = ui.badge("LOW").props("color=grey outline")
                    ui.label("E-Stop 1");      io_estop1_badge = ui.badge("OK").props("color=positive outline")
                    ui.label("E-Stop 2");      io_estop2_badge = ui.badge("OK").props("color=positive outline")

            with ui.card().classes("flex-1 min-w-48"):
                ui.label("Outputs").classes("text-sm font-semibold mb-2 text-gray-600 uppercase tracking-wide")
                with ui.grid(columns=2).classes("gap-x-4 gap-y-2 font-mono text-sm items-center"):
                    ui.label("Isolated Out 1"); io_out1_badge = ui.badge("LOW").props("color=grey outline")
                    ui.label("Isolated Out 2"); io_out2_badge = ui.badge("LOW").props("color=grey outline")
                    ui.label("Isolated Out 3"); io_out3_badge = ui.badge("LOW").props("color=grey outline")

            with ui.card().classes("flex-1 min-w-48"):
                ui.label("General GPIO").classes("text-sm font-semibold mb-2 text-gray-600 uppercase tracking-wide")
                with ui.grid(columns=2).classes("gap-x-4 gap-y-2 font-mono text-sm items-center"):
                    ui.label("GPIO 1"); io_gpio1_badge = ui.badge("LOW").props("color=grey outline")
                    ui.label("GPIO 2"); io_gpio2_badge = ui.badge("LOW").props("color=grey outline")
                    ui.label("GPIO 3"); io_gpio3_badge = ui.badge("LOW").props("color=grey outline")
                    ui.label("GPIO 4"); io_gpio4_badge = ui.badge("LOW").props("color=grey outline")

            with ui.card().classes("flex-1 min-w-48"):
                ui.label("Buttons & LEDs").classes("text-sm font-semibold mb-2 text-gray-600 uppercase tracking-wide")
                with ui.grid(columns=2).classes("gap-x-4 gap-y-2 font-mono text-sm items-center"):
                    ui.label("Button 1"); io_btn1_badge = ui.badge("OFF").props("color=grey outline")
                    ui.label("Button 2"); io_btn2_badge = ui.badge("OFF").props("color=grey outline")
                    ui.label("LED 1");    io_led1_badge = ui.badge("OFF").props("color=grey outline")
                    ui.label("LED 2");    io_led2_badge = ui.badge("OFF").props("color=grey outline")

            # The Hall sensor check (gui_hall_check.py, robotics/hall_check.py, 2026-10-13)
            refresh_hall_card = None
            try:
                from gui_hall_check import add_hall_check_card
                from robotics.hall_check import hall_joint_index
                refresh_hall_card = add_hall_check_card(
                    shared_data, lambda fn, label: _page_sender().submit(fn, label),
                    hall_joint_index(_xml_cfg["has_hall_sensor"], int(_sys_cfg["joint_num"])))
            except Exception:
                logger.exception("Hall sensor check card unavailable")

    # ─── System Info ────────────────────────────────────────
    with ui.tab_panel(tab_sysinfo):
        # The health summary first (utility/health.py, gui_health_card.py, 2026-10-15): one level per component
        try:
            from gui_health_card import add_health_card
            from utility.health import assess as _assess_health
            add_health_card(assess_fn=lambda: _assess_health(shared_data, int(_sys_cfg["joint_num"]),
                                                             float(_xml_cfg.get('delta_t') or 0.004),
                                                             has_gripper=_gui_has_can_gripper()),
                            is_visible=lambda: _active_tab_name(tabs.value) == 'System Info')
        except Exception:
            logger.exception("health card unavailable")
        with ui.row().classes("gap-4 items-start flex-wrap mb-3"):
            with ui.card().classes("flex-1 min-w-64"):
                ui.label("Platform").classes("text-sm font-semibold mb-2 text-gray-600 uppercase tracking-wide")
                with ui.grid(columns=2).classes("gap-x-6 gap-y-1 font-mono text-sm"):
                    ui.label("Model");        sysinfo_pi_model_lbl   = ui.label("---")
                    ui.label("Release");      sysinfo_release_lbl    = ui.label("---")
                    ui.label("Kernel");       sysinfo_kernel_lbl     = ui.label("---")
                    ui.label("Distro");       sysinfo_distro_lbl     = ui.label("---")
                    ui.label("Version");      sysinfo_distro_ver_lbl = ui.label("---")

            with ui.card().classes("flex-1 min-w-48"):
                ui.label("CPU").classes("text-sm font-semibold mb-2 text-gray-600 uppercase tracking-wide")
                with ui.grid(columns=2).classes("gap-x-6 gap-y-1 font-mono text-sm"):
                    ui.label("Processor");    sysinfo_cpu_proc_lbl = ui.label("---")
                    ui.label("Architecture"); sysinfo_cpu_arch_lbl = ui.label("---")
                    ui.label("Core Count");   sysinfo_cpu_cnt_lbl  = ui.label("---")

            with ui.card().classes("flex-1 min-w-48"):
                ui.label("Memory").classes("text-sm font-semibold mb-2 text-gray-600 uppercase tracking-wide")
                with ui.grid(columns=2).classes("gap-x-6 gap-y-1 font-mono text-sm"):
                    ui.label("Total");        sysinfo_mem_size_lbl  = ui.label("---")
                    ui.label("Used");         sysinfo_mem_used_lbl  = ui.label("---")
                    ui.label("Usage");        sysinfo_mem_usage_lbl = ui.label("---")

            # The zone times are shown in, and whether the robot's clock is right (gui_time_card.py, 2026-10-09)
            try:
                from gui_time_card import add_time_card
                add_time_card(str(SYSTEM_XML))
            except Exception:
                logger.exception("time card unavailable")

            with ui.card().classes("flex-1 min-w-48"):
                ui.label("Disk").classes("text-sm font-semibold mb-2 text-gray-600 uppercase tracking-wide")
                with ui.grid(columns=2).classes("gap-x-6 gap-y-1 font-mono text-sm"):
                    ui.label("Device");       sysinfo_disk_device_lbl = ui.label("---")
                    ui.label("Total");        sysinfo_disk_size_lbl   = ui.label("---")
                    ui.label("Used");         sysinfo_disk_used_lbl   = ui.label("---")
                    ui.label("Usage");        sysinfo_disk_usage_lbl  = ui.label("---")

        with ui.card().classes("w-full"):
            ui.label("Control Board Strings").classes("text-sm font-semibold mb-2 text-gray-600 uppercase tracking-wide")
            with ui.grid(columns=2).classes("gap-x-6 gap-y-1 font-mono text-sm"):
                ui.label("CB Command");       sysinfo_cb_cmd_lbl  = ui.label("---")
                ui.label("CB Status");        sysinfo_cb_stat_lbl = ui.label("---")
                ui.label("CB Current Error"); sysinfo_cb_err_lbl  = ui.label("---")

        # ─── Processes, threads and the core plan (gui_processes.py, 2026-10-13) ──────
        # Reads LIVE kernel state; refreshed at 1 Hz only while this tab is active (refresh_processes()).
        # Built in a try like its neighbours (review G8): a failure must not break the page.
        try:
            refresh_process_card = add_processes_card()
        except Exception:
            logger.exception("processes card unavailable")
            ui.label("Processes card unavailable — see logs/gui.log").classes("text-negative")

            def refresh_process_card():
                return None

        # Restart the runtime (gui_runtime_restart.py, 2026-11-28): after plugging in another arm or flashing drives
        try:
            from gui_runtime_restart import add_restart_button
            with ui.card().classes("w-full"):
                ui.label("Runtime").classes("text-sm font-semibold mb-1 text-gray-600 uppercase tracking-wide")
                ui.label("Restart RTI after plugging in another arm or flashing drives: it loads the drives connected "
                         "now (their torque constants, the robot XML's settings, its start-up checks). The arm goes "
                         "limp ~0.1 s after RTI stops (park it); homing is cleared.").classes("text-xs text-gray-500")
                add_restart_button(shared_data, who="dashboard (System Info)")
        except Exception:
            logger.exception("runtime restart card unavailable")

        # Which arm homing recognised, the learned arms, rename / forget / accept (gui_homing_arms.py, 2026-10-09)
        try:
            from gui_homing_arms import add_homing_arms_card
            add_homing_arms_card(shared_data, _xml_cfg, int(_sys_cfg["joint_num"]))
        except Exception:
            logger.exception("homing arms card unavailable")

        # Every part's version: the runtime, the OS, the description package, the box, each drive
        # (utility/versions.py, gui_versions_card.py, 2026-10-21). Built in a try: a failure must not break the page.
        try:
            from gui_versions_card import add_versions_card
            from utility.versions import report as _versions_report
            # The visibility check is guarded: _active_tab_name is defined further down this script, and a card module
            # cached by a running dashboard may still call it while the page is being built.
            add_versions_card(lambda: _versions_report(shared_data, int(_sys_cfg["joint_num"]), _gui_has_can_gripper(),
                                                       _sys_cfg.get('pcb_version', 1)),
                              is_visible=lambda: ('_active_tab_name' in globals()
                                                  and _active_tab_name(tabs.value) == 'System Info'))
        except Exception:
            logger.exception("versions card unavailable")

        # Update the runtime from a release bundle: check online or upload a file; each update's report and Go back
        # (gui_update_card.py, updater/rcb_update.py, 2026-12-09). Built in a try: a failure must not break the page.
        try:
            from gui_update_card import add_update_card
            add_update_card(shared_data)
        except Exception:
            logger.exception("update card unavailable")

        # Save this box's own files (calibration, settings, programs) to the computer, and put a save back after a new
        # card (gui_box_save.py, updater/rcb_update.py save / restore, 2026-12-10). In a try.
        try:
            from gui_box_save import add_box_save_card
            add_box_save_card(shared_data)
        except Exception:
            logger.exception("save / restore card unavailable")

        # The login password: factory or not, and its change (gui_password.py, 2026-12-09). In a try.
        try:
            from gui_password import add_password_card
            add_password_card()
        except Exception:
            logger.exception("password card unavailable")

        # The network: the Ethernet address (automatic or a fixed one, tried 2 minutes before it is kept) and the
        # box's own Wi-Fi hotspot (gui_network_card.py, utility/ethernet.py, utility/hotspot.py, 2026-12-10). In a try.
        try:
            from gui_network_card import add_network_card
            add_network_card(is_visible=lambda: ('_active_tab_name' in globals()
                                                 and _active_tab_name(tabs.value) == 'System Info'))
        except Exception:
            logger.exception("network card unavailable")

        # Sound through the motors: the four sounds on / off, the playing drive, Identify (gui_sound_card.py,
        # utility/sound.py, 2026-11-17). Built in a try: a failure must not break the page.
        try:
            from gui_sound_card import add_sound_card
            _grip_raw = _xml_cfg.get('gripper_CAN_gripper', 0)          # (_gui_has_can_gripper is defined later)
            add_sound_card(_sys_cfg.get("sound") or {}, int(_sys_cfg["joint_num"]),
                           not (isinstance(_grip_raw, float) and math.isnan(_grip_raw)) and int(_grip_raw) == 1,
                           exec_fn=_exec, poll_fn=lambda fn, label: _page_sender().submit(fn, label=label))
        except Exception:
            logger.exception("sound card unavailable")

    # ─── Errors ───────────────────────────────────────────────
    with ui.tab_panel(tab_errors):
        with ui.card().classes("w-full"):
            ui.label("Active Errors").classes("text-sm font-semibold mb-2 text-gray-600 uppercase tracking-wide")
            errors_container = ui.column().classes("w-full gap-1 font-mono text-sm")
            with errors_container:
                errors_no_errors_label = ui.label("No active errors.").classes("text-positive")

    # ─── Activity Log (gui_activity_tab.py, 2026-10-15) ─────────
    # The event history (logs/activity_rti.log + logs/activity_exec.log), merged by time; everything shown, filters
    # narrow it. Separate from the Errors tab, which is the live error latch. docs/logging.md "The activity log".
    with ui.tab_panel(tab_activity):
        with ui.card().classes("w-full"):
            ui.label("Activity Log").classes("text-sm font-semibold mb-1 text-gray-600 uppercase tracking-wide")
            try:
                from gui_activity_tab import add_activity_tab
                add_activity_tab(is_visible=lambda: _active_tab_name(tabs.value) == 'Activity Log',
                                 sources=_ACTIVITY_LOG_SOURCES, fmt_time=display_time.fmt_precise)
            except Exception:
                logger.exception("Activity Log tab unavailable")
                ui.label("Activity Log tab unavailable — see logs/gui.log").classes("text-negative")

    # ─── Logs (the log files, the support bundle; gui_logs_tab.py, 2026-10-15) ───
    with ui.tab_panel(tab_logs):
        try:
            from gui_logs_tab import add_logs_tab
            add_logs_tab(is_visible=lambda: _active_tab_name(tabs.value) == 'Logs',
                         robot_fn=lambda: _robot_snapshot(),        # defined further down
                         fmt_time=display_time.fmt_precise,      # one time format in every tab
                         zone_name=display_time.zone_name,
                         # runtime log levels (2026-10-15): RTI + the executor through set_log_level
                         level_fn=lambda name, level: _page_sender().submit(
                             lambda r, n=name, lv=level: r.set_log_level(n, lv), label="set_log_level"))
        except Exception:
            logger.exception("Logs tab unavailable")
            ui.label("Logs tab unavailable — see logs/gui.log").classes("text-negative")

    # ─── Recordings: sub-tabs Captures (on request) and Incidents (around a fault); gui_incidents_tab.py ───
    with ui.tab_panel(tab_incidents):
        try:
            from gui_incidents_tab import add_incidents_tab
            add_incidents_tab(is_visible=lambda: _active_tab_name(tabs.value) == 'Recordings',
                              fmt_time=display_time.fmt_precise,
                              capture_fn=lambda seconds, name: _page_sender().submit(
                                  lambda r, s=seconds, n=name: r.capture_telemetry(s, n), label="capture_telemetry"),
                              stop_fn=lambda: _page_sender().submit(lambda r: r.stop_capture(), label="stop_capture"),
                              joint_num=int(_sys_cfg["joint_num"]))
        except Exception:
            logger.exception("Recordings tab unavailable")
            ui.label("Recordings tab unavailable — see logs/gui.log").classes("text-negative")
        try:                                     # a drive's own recording of its fault (gui_drive_captures.py, 2026-11-17)
            from gui_drive_captures import add_drive_captures_card
            add_drive_captures_card()
        except Exception:
            logger.exception("Drive captures card unavailable")

    # ─── Camera: the camera server's preview, status and settings (gui_camera_tab.py, TODO/camera_plan.md) ───
    with ui.tab_panel(tab_camera):
        try:
            from gui_camera_tab import add_camera_tab
            add_camera_tab(is_visible=lambda: _active_tab_name(tabs.value) == 'Camera')
        except Exception:
            logger.exception("Camera tab unavailable")
            ui.label("Camera tab unavailable — see logs/gui.log").classes("text-negative")

    # ─── PID Config ───────────────────────────────────────────
    with ui.tab_panel(tab_pid):
        with ui.card().classes("w-full mb-3"):
            ui.label("Joint Motors").classes("text-sm font-semibold mb-2 text-gray-600 uppercase tracking-wide")
            ui.label("Updated at startup and on motor reconnect.").classes("text-xs text-gray-400 mb-2")
            pid_table = ui.table(columns=pid_columns, rows=[]).classes("w-full")

        with ui.card().classes("w-full"):
            ui.label("Gripper").classes("text-sm font-semibold mb-2 text-gray-600 uppercase tracking-wide")
            ui.label("Updated at startup and on gripper reconnect.").classes("text-xs text-gray-400 mb-2")
            gripper_pid_table = ui.table(columns=pid_columns, rows=[]).classes("w-full")

        # ─── Interactive PID Tuner ────────────────────────────
        import types as _types

        _pts = _types.SimpleNamespace(**{k: 0.0 for k, *_ in pid_config_core.GAINS})
        # The drive's speed estimate (parameters 50 / 51, joints only; 2026-12-05): sent by set_pid_gains only when
        # changed from what was loaded — the drive's value comes from RTI's parameter read, which can be older than the
        # gains' (what RTI last sent), so an untouched estimate is never re-sent.
        _pts.speed_est_kind, _pts.speed_est = pid_config_core.ESTIMATE_DEFAULT

        with ui.card().classes("w-full mt-3"):
            ui.label("Tune Joint").classes("text-sm font-semibold mb-1 text-gray-600 uppercase tracking-wide")
            ui.label("Changes are sent live to the motor driver over CAN.").classes("text-xs text-gray-400 mb-3")

            # The arm's joints only (2026-12-05): set_pid_gains refuses the gripper's drive (the executor's check since
            # 2026-10-24), so a "Gripper" choice here always failed. The gripper's gains: the Drive parameters tab
            # (saved to its gripper XML).
            _pid_joint_options = {i: f"J{i+1}" for i in range(JOINTS)}
            _pid_joint_sel = ui.select(
                options=_pid_joint_options,
                value=0,
                label="Joint",
            ).classes("w-40 mb-3")

            _pid_fields = {}
            with ui.grid(columns=4).classes("gap-x-6 gap-y-4 w-full"):
                for _key, _lbl, _shm, _min, _max, _step, _fmt in pid_config_core.GAINS:
                    with ui.column().classes("gap-1"):
                        ui.label(_lbl).classes("text-xs text-gray-500 font-mono")
                        _num = ui.number(
                            min=_min, max=_max, step=_step, format=_fmt,
                        ).classes("w-full font-mono text-sm").bind_value(_pts, _key)
                        _sld = ui.slider(
                            min=_min, max=_max, step=_step,
                        ).classes("w-full").bind_value(_pts, _key)
                        _pid_fields[_key] = (_num, _sld)
                with ui.column().classes("gap-1"):
                    ui.label("Speed est. kind").classes("text-xs text-gray-500 font-mono")
                    from utility.drive_params import SPEED_EST_KINDS, SPEED_EST_MAX_HZ, SPEED_EST_MIN_HZ
                    _est_kind_sel = ui.select({k: f"{k} {v}" for k, v in SPEED_EST_KINDS.items()}) \
                        .classes("w-full font-mono text-sm").bind_value(_pts, "speed_est_kind")
                with ui.column().classes("gap-1"):
                    ui.label("Speed est. Hz").classes("text-xs text-gray-500 font-mono")
                    _est_hz_num = ui.number(min=SPEED_EST_MIN_HZ, max=SPEED_EST_MAX_HZ, step=1, format="%.0f") \
                        .classes("w-full font-mono text-sm").bind_value(_pts, "speed_est")

            # The fields are loaded FOR a joint; Apply sends them only to that joint (pid_config_core.new_tuner).
            _pid_loaded = pid_config_core.new_tuner()

            def _set_limit_bounds(ji):
                """Each limit field's max = the selected joint's robot XML value (2026-12-05)."""
                for _key, _v in pid_config_core.limit_bounds(_xml_cfg, ji).items():
                    _num, _sld = _pid_fields[_key]
                    _num.max = _v
                    _sld._props["max"] = _v
                    _sld.update()

            def _show_pid(loaded):
                """Put loaded values in the tuner's fields."""
                for _key, _value in loaded["gains"].items():
                    setattr(_pts, _key, _value)
                _pts.speed_est_kind, _pts.speed_est = loaded["estimate"]

            def _load_pid_from_robot():
                ji = _pid_joint_sel.value
                _set_limit_bounds(ji)
                _show_pid(pid_config_core.load_from_robot(shared_data, _xml_cfg, _pid_loaded, ji))

            ui.timer(0, _load_pid_from_robot, once=True)
            _pid_joint_sel.on_value_change(lambda e: _load_pid_from_robot())

            def _load_default_pid():
                ji = _pid_joint_sel.value
                _set_limit_bounds(ji)
                _show_pid(pid_config_core.load_default(shared_data, _xml_cfg, _pid_loaded, ji))

            def _apply_pid_to_joint():
                ji = _pid_joint_sel.value
                gains = {_key: getattr(_pts, _key) for _key, *_ in pid_config_core.GAINS}
                res = pid_config_core.apply(_page, _pid_loaded, ji, _JOINT_BASE, gains,
                                            (int(_pts.speed_est_kind), float(_pts.speed_est)))
                if res["result"] == "not_loaded":
                    _load_pid_from_robot()
                    ui.notify(res["message"], type="warning", timeout=8000)
                elif res["result"] == "no_limit":
                    ui.notify(res["message"], type="negative", timeout=10000)
                elif res["read_back"]:
                    # read the drive back, so the card below shows what it holds now
                    ui.timer(pid_config_core.READ_BACK_S,
                             lambda: pid_config_core.read_back(_page, ji, _JOINT_BASE), once=True)

            with ui.row().classes("gap-3 mt-4"):
                ui.button("Load from Robot", icon="download", on_click=_load_pid_from_robot).props("color=primary outline size=sm")
                ui.button("Load Default", icon="settings_backup_restore", on_click=_load_default_pid).props("color=secondary outline size=sm")
                ui.button("Apply to Joint", icon="send", on_click=_apply_pid_to_joint).props("color=positive size=sm")

        # ─── What else shapes the selected joint's loops (gui_loop_overview.py, 2026-12-05; read-only) ───
        try:
            from gui_loop_overview import add_loop_overview_card
            add_loop_overview_card(shared_data, JOINTS, _xml_cfg,
                                   poll_fn=lambda fn, label: _page_sender().submit(fn, label=label),
                                   is_visible=lambda: _active_tab_name(tabs.value) == 'PID Config',
                                   selected_joint=lambda: _pid_joint_sel.value)
        except Exception:
            logger.exception("PID Config: the loop overview card is unavailable")
            ui.label("The loop overview is unavailable — see logs/gui.log").classes("text-negative")

    # ─── Tune Filters ─────────────────────────────────────────
    with ui.tab_panel(tab_filters):
        _FILT_PATH = CONFIG_DIR / 'filters.xml'

        _filt_ctl = {}          # signal -> dict of controls
        _filt_overrides = {}    # signal -> list of raw <joint> elements (preserved on save)
        _filt_status = None     # set after the UI is built

        def _filt_sync_visibility(sig):
            """Show only the params the chosen filter type actually uses."""
            c = _filt_ctl[sig]
            used = filters_core.params_used(c['type'].value)
            c['tau'].set_visibility(used["tau"])
            c['window'].set_visibility(used["window"])
            c['poly'].set_visibility(used["poly"])
            c['hint'].text = used["hint"]

        def _filt_load_form():
            vals, overrides = filters_core.read_file(_FILT_PATH)
            _filt_overrides.clear()
            _filt_overrides.update(overrides)
            for sig, v in vals.items():
                if sig not in _filt_ctl:
                    continue
                c = _filt_ctl[sig]
                shown = filters_core.form_values(v, len(overrides.get(sig, [])))
                c['type'].value = shown["type"]
                c['tau'].value = shown["tau"]
                c['window'].value = shown["window"]
                c['poly'].value = shown["poly"]
                c['ovr'].text = shown["overrides"]
                _filt_sync_visibility(sig)
            if _filt_status:
                _filt_status.text = filters_core.loaded_status(_FILT_PATH)

        def _filt_apply():
            """Write the <filters> block back (keeping the file's doc header) and ask RTI
            to hot-reload. No restart, no re-home."""
            form = {sig: {name: c[name].value for name in ('type', 'tau', 'window', 'poly')}
                    for sig, c in _filt_ctl.items()}
            res = filters_core.apply(_page, _FILT_PATH, form, _filt_overrides)
            _filt_status.text = res["status"]
            ui.notify(res["message"], type='positive' if res["ok"] else 'negative')

        ui.label('Signal Filters').classes('text-lg font-semibold mb-1')
        ui.label('Edit and apply live — RTI rebuilds its filters on the next tick. '
                 'No restart and no re-home. Filter state resets on reload, so expect a '
                 'brief transient.').classes('text-sm text-gray-500 mb-3')

        with ui.card().classes('w-full mb-3'):
            ui.label('Rule that matters').classes('text-sm font-semibold')
            ui.label('A signal needs as many filter POLES as it has DIFFERENTIATIONS. Each '
                     'derivative amplifies noise; each 1-pole stage removes one octave of it. '
                     'No amount of tau tuning replaces a missing pole — that is why jerk '
                     '(2 differentiations) needs a 2-pole filter and a single ema can never '
                     'clean it.').classes('text-xs text-gray-500')
            with ui.grid(columns=2).classes('gap-x-6 gap-y-0 mt-2'):
                for _k, _d in filters_core.KIND_INFO.items():
                    ui.label(_k).classes('text-xs font-mono font-semibold')
                    ui.label(_d).classes('text-xs text-gray-500')

        for _sig in ALL_SIGNALS:
            _field, _why = filters_core.SIGNAL_INFO.get(_sig, ('', ''))
            with ui.card().classes('w-full mb-2'):
                with ui.row().classes('items-center gap-3 w-full flex-wrap'):
                    with ui.column().classes('gap-0'):
                        ui.label(_sig).classes('text-sm font-mono font-semibold')
                        ui.label(_field).classes('text-xs text-gray-500')
                    _t = ui.select(list(FILTER_KINDS), value='none', label='type') \
                        .props('dense outlined').classes('w-36') \
                        .on_value_change(lambda _e, s=_sig: _filt_sync_visibility(s))
                    _tau = ui.number(label='tau (s)', value=0.0246, format='%.4f', step=0.005,
                                     min=0.0001).props('dense outlined').classes('w-32')
                    _win = ui.number(label='window (odd)', value=5, step=2, min=3) \
                        .props('dense outlined').classes('w-32')
                    _poly = ui.number(label='poly', value=2, step=1, min=1) \
                        .props('dense outlined').classes('w-24')
                    with ui.column().classes('gap-0'):
                        _hint = ui.label('').classes('text-xs text-gray-500')
                        _ovr = ui.label('').classes('text-xs text-orange-500')
                ui.label(_why).classes('text-xs text-gray-400')
                _filt_ctl[_sig] = {'type': _t, 'tau': _tau, 'window': _win,
                                   'poly': _poly, 'hint': _hint, 'ovr': _ovr}

        with ui.row().classes('items-center gap-3 mt-2'):
            ui.button('Apply & Reload', icon='send', on_click=_filt_apply) \
                .props('color=positive size=sm')
            ui.button('Reload from file', icon='refresh', on_click=_filt_load_form) \
                .props('color=secondary outline size=sm')
            _filt_status = ui.label('').classes('text-xs text-gray-500')

        ui.label('Per-joint overrides are edited in config/filters.xml directly (see the '
                 'tutorial in that file). They are shown above and preserved when you save '
                 'from here.').classes('text-xs text-gray-400 mt-2')
        _filt_load_form()

    # ─── Offline Plan Preview ─────────────────────────────────
    with ui.tab_panel(tab_preview):
        # Built in a try like its neighbours (review G8): a corrupt preview file took every page load down.
        _preview_set_units = lambda: None                      # noqa: E731 — replaced by the tab's redraw below
        try:
            from robotclient.dry_run_preview_ui import add_dry_run_preview

            # Follows the Angles toggle and returns its redraw (_set_angle_unit). NiceGUI 3's script mode runs this
            # FILE again at every page load but keeps the modules it imported as they were first imported, so until
            # the GUI process restarts a page load can meet the Plan Preview from before angle_unit existed: then it
            # is built as before (radians, returns None) instead of the whole page failing on an unexpected keyword.
            import inspect as _inspect
            _preview_kw = ({'angle_unit': lambda: _page["angle_unit"]}
                           if 'angle_unit' in _inspect.signature(add_dry_run_preview).parameters else {})
            _preview_set_units = add_dry_run_preview(
                is_visible=lambda: _active_tab_name(tabs.value) == 'Plan Preview', **_preview_kw) or (lambda: None)
        except Exception:
            logger.exception("Plan Preview tab unavailable")
            ui.label("Plan Preview tab unavailable — see logs/gui.log").classes("text-negative")

    # ─── Walls (TEMPORARY freedrive joint-wall tuner, gui_walls_tab.py) ───
    with ui.tab_panel(tab_walls):
        try:                                              # like its neighbours (review G8)
            from gui_walls_tab import add_walls_tab
            add_walls_tab(_exec, shared_data, JOINTS, is_visible=lambda: _active_tab_name(tabs.value) == 'Walls',
                          poll_fn=lambda fn, label: _page_sender().submit(fn, label=label))   # not "activity"
        except Exception:
            logger.exception("Walls tab unavailable")
            ui.label("Walls tab unavailable — see logs/gui.log").classes("text-negative")

    # ─── Safety (2026-12-13: every check's reaction, switchable ones switched; per joint now / peak / limit) ───
    with ui.tab_panel(tab_safety):
        try:
            from gui_safety_tab import add_safety_tab
            add_safety_tab(shared_data, exec_fn=_exec, is_visible=lambda: _active_tab_name(tabs.value) == 'Safety',
                           fmt_time=display_time.fmt_precise)
        except Exception:
            logger.exception("Safety tab unavailable")
            ui.label("Safety tab unavailable — see logs/gui.log").classes("text-negative")

    # ─── J5 test (TEMPORARY, 2026-12-10: 104 / 58 / the hold / three safety checks + a live push count) ───
    with ui.tab_panel(tab_j5_test):
        try:
            from gui_j5_test_tab import add_j5_test_tab
            add_j5_test_tab(shared_data, exec_fn=_exec,
                            poll_fn=lambda fn, label: _page_sender().submit(fn, label=label),
                            is_visible=lambda: _active_tab_name(tabs.value) == 'J5 test')
        except Exception:
            logger.exception("J5 test tab unavailable")
            ui.label("J5 test tab unavailable — see logs/gui.log").classes("text-negative")

    # ─── Drive parameters (every drive's parameters, read on demand; gui_drive_params_tab.py, 2026-11-16) ───
    with ui.tab_panel(tab_drive_params):
        try:
            from gui_drive_params_tab import add_drive_params_tab
            _grip_raw = _xml_cfg.get('gripper_CAN_gripper', 0)          # (_gui_has_can_gripper is defined later)
            add_drive_params_tab(shared_data, JOINTS,
                                 not (isinstance(_grip_raw, float) and math.isnan(_grip_raw)) and int(_grip_raw) == 1,
                                 _xml_cfg,
                                 poll_fn=lambda fn, label: _page_sender().submit(fn, label=label),
                                 is_visible=lambda: _active_tab_name(tabs.value) == 'Drive parameters',
                                 exec_fn=_exec,
                                 toast_fn=lambda text, level="positive": page_core.toast(_page, text, level))
        except Exception:
            logger.exception("Drive parameters tab unavailable")
            ui.label("Drive parameters tab unavailable — see logs/gui.log").classes("text-negative")

    # ─── Loop tuner (one joint's control loops seen and tuned on the arm; gui_loop_tuner.py, 2026-11-30) ───
    # The same page as tools/loop_tuner.py (port 8083). Its state is ONE model per process (get_model): a page load
    # builds the page again and shows what was measured before; the model talks to the executor as a client of its
    # own ("loop tuner"), like a program — not through this page's sender.
    with ui.tab_panel(tab_loop_tuner):
        try:
            from gui_loop_tuner import add_loop_tuner, get_model
            add_loop_tuner(get_model(_xml_cfg, joint_num=JOINTS, shared=shared_data),
                           is_visible=lambda: _active_tab_name(tabs.value) == 'Loop tuner')
        except Exception:
            logger.exception("Loop tuner tab unavailable")
            ui.label("Loop tuner tab unavailable — see logs/gui.log").classes("text-negative")

    # ─── PD gains (each joint's stiffness and damping slid while the arm holds in PD; gui_pd_tab.py, 2026-12-16) ───
    # One model per process, on the loop tuner's robot connection (a tuner test and a PD hold never run together).
    with ui.tab_panel(tab_pd_gains):
        try:
            from gui_pd_tab import add_pd_tab, get_model as get_pd_model
            add_pd_tab(get_pd_model(_xml_cfg, JOINTS, shared_data),
                       is_visible=lambda: _active_tab_name(tabs.value) == 'PD gains')
        except Exception:
            logger.exception("PD gains tab unavailable")
            ui.label("PD gains tab unavailable — see logs/gui.log").classes("text-negative")

    # ─── First run (the first-run check: tools/first_run.py as a child process; gui_first_run_tab.py, 2026-10-27) ───
    with ui.tab_panel(tab_first_run):
        try:
            from gui_first_run_tab import add_first_run_tab
            add_first_run_tab(is_visible=lambda: _active_tab_name(tabs.value) == 'First run')
        except Exception:
            logger.exception("First run tab unavailable")
            ui.label("First run tab unavailable — see logs/gui.log").classes("text-negative")

    # ─── Mastering (each joint's home offset on THIS arm, from its calibration screw; gui_mastering_tab.py, 2026-11-28) ───
    with ui.tab_panel(tab_mastering):
        try:
            from gui_mastering_tab import add_mastering_tab
            _mastering = add_mastering_tab(shared_data, _xml_cfg, JOINTS,
                                           is_visible=lambda: _active_tab_name(tabs.value) == 'Mastering',
                                           exec_fn=_exec)      # J5's freedrive wall off during a J6 face reading (2026-11-29)
        except Exception:
            _mastering = None
            logger.exception("Mastering tab unavailable")
            ui.label("Mastering tab unavailable — see logs/gui.log").classes("text-negative")
        # Each drive's motor angle: calibrated or not, and the button that does it (gui_motor_angle.py, 2026-12-07)
        try:
            from gui_motor_angle import add_motor_angle_card, get_model as _motor_angle_model
            _grip_raw = _xml_cfg.get('gripper_CAN_gripper', 0)          # (_gui_has_can_gripper is defined later)
            add_motor_angle_card(_motor_angle_model(_xml_cfg, JOINTS, shared_data), shared_data,
                                 not (isinstance(_grip_raw, float) and math.isnan(_grip_raw)) and int(_grip_raw) == 1,
                                 is_visible=lambda: _active_tab_name(tabs.value) == 'Mastering')
        except Exception:
            logger.exception("Motor angle card unavailable")
            ui.label("Motor angle card unavailable — see logs/gui.log").classes("text-negative")
        # TEMPORARY (2026-11-29, the user: removed once the joint limits are decided): the stop survey — each joint
        # pushed by hand onto its mechanical stops, read per arm (gui_stop_survey.py, robotics/stop_survey.py).
        try:
            from gui_stop_survey import add_stop_survey
            add_stop_survey(shared_data, _xml_cfg, JOINTS,
                            is_visible=lambda: _active_tab_name(tabs.value) == 'Mastering', exec_fn=_exec,
                            face_ticked=lambda: _mastering is not None and any(
                                cb.value for j, cb in _mastering["ticks"].items()
                                if (_mastering["refs"][j] or {}).get("by") == "face"))
        except Exception:
            logger.exception("Stop survey unavailable")
            ui.label("Stop survey unavailable — see logs/gui.log").classes("text-negative")

    # ─── Plots ────────────────────────────────────────────────
    with ui.tab_panel(tab_plots):
        # What the tab samples, keeps and works out — the history, the toolbar's choices, the window, each chart's
        # traces and y range, the TCP path, the CSV — is gui_plots_core.py, in one dict per page (_plot). Two rates
        # are in play: RTI's loop time (delta_t, from the robot XML) scales the x axis, which is in ticks, and turns
        # the windows' seconds into ticks; this page's plot timer (PLOT_REFRESH_HZ) is how often a sample is taken.
        # What stays here is the look: the chart options, the themes, the colours, the sizes.
        _plot = plots_core.new_state(_xml_cfg.get('delta_t'), PLOT_REFRESH_HZ, JOINTS)
        _plot_ylock_btns = {}          # key -> the 'Y: Auto/Lock' button (label updates)

        # Modern, colourblind-friendlier joint palette (tuned to read well on
        # both dark and light backgrounds).
        _JCOLORS = ['#4f9dff', '#39d98a', '#ffd166', '#ff6b6b', '#21d4d4', '#c77dff']
        # The event markers' colours, by kind: a mode change blue, an error red, an E-stop amber.
        _EVENT_COLOUR = {plots_core.EVENT_MODE: '#5470c6', plots_core.EVENT_ERROR: '#ee6666',
                         plots_core.EVENT_ESTOP: '#d48806'}

        def _shade(hex_color, amount, lighten):
            """Blend a #rrggbb toward white (lighten) or black by `amount` (0..1).

            Used for the filtered overlay: it keeps each joint's hue (so you still know
            WHICH joint a trace belongs to) while separating it from the raw line, which
            plain same-colour dash-dot did not do well enough. Direction is theme-aware —
            lightening on a light background would wash the line out instead of standing
            it apart.
            """
            r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
            t = 255 if lighten else 0
            r, g, b = (round(c + (t - c) * amount) for c in (r, g, b))
            return f'#{r:02x}{g:02x}{b:02x}'

        def _refresh_chip_labels():
            for _chips in _plot_cbs.values():
                for _i, _chip in enumerate(_chips):
                    _chip.text = plots_core.trace_label(_plot, _i)

        # Two chart themes. The toolbar toggles between them; everything visual
        # is data here (no hardcoded dark) so adding/tweaking a theme is trivial.
        _PLOT_THEMES = {
            'dark':  {'bg': '#11151c', 'text': '#c8d0da', 'grid': '#2a3340',
                      'axis': '#3a4554', 'card': 'background-color:#11151c'},
            'light': {'bg': '#ffffff', 'text': '#4b5563', 'grid': '#eef1f5',
                      'axis': '#cbd5e1', 'card': 'background-color:#ffffff'},
        }
        _plot_theme = ['light']       # current theme key
        _plot_cards = []              # chart card wrappers (tinted on theme switch)

        # Collapse/expand per chart (gui_plots_core.toggle_collapse). Collapsing hides a chart's body (chart +
        # chips) down to just its header bar; the still-open charts grow to use
        # the freed vertical space.
        _chart_cards    = {}          # key -> card wrapper (hidden for joint-only charts in motor mode)
        _chart_bodies   = {}          # key -> body column (hidden when collapsed)
        _chart_els      = {}          # key -> the ui.echart element
        _collapse_btns  = {}          # key -> collapse/expand icon button
        _card_title_lbls = {}         # key -> header title label (theme-tinted)
        _cmd_note_lbls   = {}         # key -> "channel not commanded" note beside the title
        # Chart heights by number of open charts (1 big / 2 medium / 3 default).
        _CHART_H = {0: '256px', 1: '560px', 2: '384px', 3: '256px', 4: '220px',
                    5: '200px', 6: '190px'}

        def _echart_opts(title, ylabel):
            _th = _PLOT_THEMES[_plot_theme[0]]
            return {
                'animation': False,
                'backgroundColor': _th['bg'],
                # Title is rendered in the CARD HEADER (so it stays visible when
                # the chart is collapsed), not inside the chart.
                'tooltip': {
                    'trigger': 'axis',
                    'axisPointer': {'type': 'cross', 'animation': False,
                                    'label': {'precision': 4}},
                },
                # Title lives in the card header now; legend top-centre so it
                # doesn't collide with the toolbox icons in the top-right.
                'legend': {
                    'data': [plots_core.trace_label(_plot, i) for i in range(JOINTS)],
                    'top': 6, 'left': 'center',
                    'textStyle': {'color': _th['text']},
                    'inactiveColor': _th['axis'],
                },
                'grid': {'left': '8%', 'right': '3%', 'top': 34, 'bottom': 42},
                # Zoom/pan. Active only while paused — the live loop drives
                # xAxis.min/max each frame and overrides it while running.
                #   X inside: drag to PAN, wheel to ZOOM (the natural combo).
                #   X slider: draggable scrollbar at the bottom.
                'dataZoom': [
                    {'type': 'inside', 'xAxisIndex': 0, 'filterMode': 'none',
                     'zoomOnMouseWheel': True, 'moveOnMouseMove': True,
                     'moveOnMouseWheel': False},
                    {'type': 'slider', 'xAxisIndex': 0, 'height': 14, 'bottom': 4,
                     'filterMode': 'none', 'borderColor': _th['axis'],
                     'textStyle': {'color': _th['text']}},
                ],
                # Toolbox: drag a rectangle to box-zoom a region (both axes),
                # plus a one-click reset. The icons sit top-right of the chart.
                'toolbox': {
                    'right': 8, 'top': 2, 'itemSize': 13,
                    'iconStyle': {'borderColor': _th['text']},
                    'feature': {
                        'dataZoom': {'yAxisIndex': 'none',
                                     'title': {'zoom': 'Box zoom', 'back': 'Undo zoom'}},
                        'restore': {'title': 'Reset'},
                    },
                },
                'xAxis': {
                    'type': 'value',
                    'name': 'tick', 'nameLocation': 'end', 'nameGap': 8,
                    'nameTextStyle': {'color': _th['text']},
                    'axisLabel': {'formatter': '{value}', 'interval': 'auto',
                                  'color': _th['text']},
                    'axisLine': {'lineStyle': {'color': _th['axis']}},
                    'splitLine': {'lineStyle': {'color': _th['grid']}},
                    'splitNumber': 10,
                    'min': 0, 'max': _plot["window"],
                },
                'yAxis': {'type': 'value', 'name': ylabel, 'nameLocation': 'end',
                          'nameGap': 12,   # lift the unit label above the axis top
                          'nameTextStyle': {'color': _th['text'], 'align': 'left'},
                          'axisLabel': {'color': _th['text']},
                          'axisLine': {'lineStyle': {'color': _th['axis']}},
                          'splitLine': {'lineStyle': {'color': _th['grid']}}},
                # Series layout (fixed count so ECharts never re-inits on merge):
                #   [0 .. JOINTS-1]          measured  J1..J6  (solid)
                #   [JOINTS .. 2*JOINTS-1]   commanded J1..J6  (dashed, same colors)
                #   [2*JOINTS .. 3*JOINTS-1] target    J1..J6  (dotted, same colors)
                #   [3*JOINTS .. 4*JOINTS-1] filtered  J1..J6  (dash-dot, same colors)
                #   [4*JOINTS]               invisible carrier that holds event markLines
                'series': [
                    {
                        'name': plots_core.trace_label(_plot, i),
                        'type': 'line', 'data': [],
                        # symbol hidden normally, but shown as a dot at the hovered
                        # point (synced across all 3 charts via connect()).
                        'smooth': False, 'symbol': 'circle', 'symbolSize': 7,
                        'showSymbol': False,
                        'itemStyle': {'color': _JCOLORS[i]},
                        'lineStyle': {'width': 1.5},
                    }
                    for i in range(JOINTS)
                ] + [
                    {
                        'name': f'{plots_core.trace_label(_plot, i)} cmd',
                        'type': 'line', 'data': [],
                        'smooth': False, 'symbol': 'circle', 'symbolSize': 6,
                        'showSymbol': False,
                        'itemStyle': {'color': _JCOLORS[i]},
                        'lineStyle': {'width': 1.2, 'type': 'dashed', 'opacity': 0.9},
                    }
                    for i in range(JOINTS)
                ] + [
                    {
                        'name': f'{plots_core.trace_label(_plot, i)} target',
                        'type': 'line', 'data': [],
                        'smooth': False, 'symbol': 'circle', 'symbolSize': 6,
                        'showSymbol': False,
                        'itemStyle': {'color': _JCOLORS[i]},
                        'lineStyle': {'width': 1.2, 'type': 'dotted', 'opacity': 0.95},
                    }
                    for i in range(JOINTS)
                ] + [
                    {
                        'name': f'{plots_core.trace_label(_plot, i)} filt',
                        'type': 'line', 'data': [],
                        'smooth': False, 'symbol': 'circle', 'symbolSize': 6,
                        'showSymbol': False,
                        # Shaded variant of the joint colour: same hue (so the joint is still
                        # identifiable) but clearly separated from its raw trace.
                        'itemStyle': {'color': _shade(_JCOLORS[i], 0.45,
                                                      _plot_theme[0] == 'dark')},
                        # dash-dot ("line dot line dot"): dash 9, gap 4, dot 2, gap 4.
                        'lineStyle': {'width': 1.8, 'type': [9, 4, 2, 4], 'opacity': 1.0},
                    }
                    for i in range(JOINTS)
                ] + [
                    {
                        'name': '_events', 'type': 'line', 'data': [],
                        'silent': True,
                        'markLine': {'symbol': 'none', 'data': []},
                    }
                ],
            }

        def _path_echart_opts():
            _th = _PLOT_THEMES[_plot_theme[0]]
            _xlbl, _ylbl = plots_core.path_axis_labels(_plot["path_mode"])
            return {
                'animation': False,
                'backgroundColor': _th['bg'],
                'tooltip': {'trigger': 'axis', 'axisPointer': {'type': 'cross', 'animation': False}},
                'legend': {
                    'data': ['Actual', 'Commanded', 'Target'],
                    'top': 6, 'left': 'center',
                    'textStyle': {'color': _th['text']},
                    'inactiveColor': _th['axis'],
                },
                'grid': {'left': '9%', 'right': '5%', 'top': 38, 'bottom': 52},
                'dataZoom': [
                    {'type': 'inside', 'filterMode': 'none', 'zoomOnMouseWheel': True,
                     'moveOnMouseMove': True, 'moveOnMouseWheel': False},
                    {'type': 'slider', 'height': 14, 'bottom': 8, 'filterMode': 'none',
                     'borderColor': _th['axis'], 'textStyle': {'color': _th['text']}},
                ],
                'toolbox': {
                    'right': 8, 'top': 2, 'itemSize': 13,
                    'iconStyle': {'borderColor': _th['text']},
                    'feature': {
                        'dataZoom': {'yAxisIndex': 'none',
                                     'title': {'zoom': 'Box zoom', 'back': 'Undo zoom'}},
                        'restore': {'title': 'Reset'},
                    },
                },
                'xAxis': {
                    'type': 'value', 'name': f'{_xlbl} (m)', 'scale': True,
                    'nameLocation': 'end', 'nameGap': 8,
                    'nameTextStyle': {'color': _th['text']},
                    'axisLabel': {'color': _th['text']},
                    'axisLine': {'lineStyle': {'color': _th['axis']}},
                    'splitLine': {'lineStyle': {'color': _th['grid']}},
                },
                'yAxis': {
                    'type': 'value', 'name': f'{_ylbl} (m)', 'scale': True,
                    'nameLocation': 'end', 'nameGap': 12,
                    'nameTextStyle': {'color': _th['text']},
                    'axisLabel': {'color': _th['text']},
                    'axisLine': {'lineStyle': {'color': _th['axis']}},
                    'splitLine': {'lineStyle': {'color': _th['grid']}},
                },
                'series': [
                    {'name': 'Actual', 'type': 'line', 'data': [], 'showSymbol': False,
                     'symbol': 'circle', 'symbolSize': 5,
                     'itemStyle': {'color': _JCOLORS[0]},
                     'lineStyle': {'width': 1.8}},
                    {'name': 'Commanded', 'type': 'line', 'data': [], 'showSymbol': False,
                     'symbol': 'circle', 'symbolSize': 5,
                     'itemStyle': {'color': _JCOLORS[3]},
                     'lineStyle': {'width': 1.4, 'type': 'dashed', 'opacity': 0.9}},
                    {'name': 'Target', 'type': 'line', 'data': [], 'showSymbol': False,
                     'symbol': 'circle', 'symbolSize': 5,
                     'itemStyle': {'color': _JCOLORS[1]},
                     'lineStyle': {'width': 1.4, 'type': 'dotted', 'opacity': 0.95}},
                ],
            }

        def _set_path_mode(mode):
            plots_core.set_path_mode(_plot, mode)
            _path_chart.options.clear()
            _path_chart.options.update(_path_echart_opts())
            _path_chart.update()

        _plot_cbs = {k: [] for k in plots_core.KEYS}

        def _pause_toggle():
            _paused = plots_core.toggle_pause(_plot)
            _pause_btn.text = 'Resume' if _paused else 'Pause'
            _pause_btn.props(f"color={'positive' if _paused else 'orange'} outline size=sm")
            if _paused:
                # Freeze: hint that the charts are now zoomable/pannable.
                _pause_hint.set_visibility(True)
            else:
                # Resume: clear any zoom so the live loop's window isn't constrained.
                _pause_hint.set_visibility(False)
                for _c in (pos_chart, spd_chart, acc_chart, cur_chart):
                    _c.run_chart_method('dispatchAction',
                                        {'type': 'dataZoom', 'start': 0, 'end': 100})

        def _set_window(label):
            plots_core.set_window(_plot, label)
            # Next frame already redraws the whole window at the new span.

        def _relabel_charts(relayout=True):
            """Re-title charts + Y axes for the current units, and start the history
            afresh so old-unit samples don't mix with new-unit ones.

            relayout=False (the Angles toggle, clicked on any tab): the chart sizes stay as they are —
            resizing a chart the browser has not mounted yet wedges the Plots tab (the NOTE under the
            chart cards), and an angle switch changes no chart's visibility."""
            plots_core.clear_history(_plot)
            _refresh_chip_labels()
            for _key, _chart in _charts.items():
                # A chart not part of the current units (hidden) keeps its home labels, so it
                # re-appears correctly titled when the units switch back; angles in the Angles toggle's unit.
                _title, _ylabel = plots_core.chart_labels(_plot, _page, _key)
                _card_title_lbls[_key].text = _title
                _chart.options.clear()
                _chart.options.update(_echart_opts(_title, _ylabel))
                _chart.update()
            if relayout:
                _relayout_charts()

        def _set_theme(theme):
            """Switch chart theme (dark/light). Rebuilds each chart's options from
            _echart_opts so all colours update, preserving current titles/labels,
            and tints the surrounding cards to match."""
            _plot_theme[0] = theme
            _th = _PLOT_THEMES[theme]
            for _key, _chart in _charts.items():
                _title, _ylabel = plots_core.chart_labels(_plot, _page, _key)
                # EChart.options is read-only - mutate the existing dict in place
                # (clear + repopulate) rather than reassigning it.
                _chart.options.clear()
                _chart.options.update(_echart_opts(_title, _ylabel))
                _chart.update()
                _card_title_lbls[_key].style(f"color:{_th['text']}")   # re-tint header
            for _card in _plot_cards:
                _card.style(replace=_th['card'])   # replace, not append
            _path_chart.options.clear()
            _path_chart.options.update(_path_echart_opts())
            _path_chart.update()

        def _set_units(unit):
            # Target / filtered have no motor-units trace (gui_plots_core.set_unit switches them off there);
            # Commanded exists in every unit and says which it is: in motor units the literal CAN payload.
            _switches = plots_core.set_unit(_plot, unit)
            if _switches["overlays_off"]:
                _tgt_switch.value = False
                _filt_switch.value = False
            _cmd_switch.text = _switches["cmd_text"]
            _cmd_switch.set_enabled(True)
            _tgt_switch.set_enabled(_switches["tgt_enabled"])
            _filt_switch.set_enabled(_switches["filt_enabled"])
            _relabel_charts()

        with ui.row().classes("items-center gap-4 mb-2"):
            _pause_btn = ui.button('Pause', icon='pause',
                                   on_click=_pause_toggle).props('color=orange outline size=sm')
            ui.separator().props('vertical')
            ui.label('Units:').classes('text-sm text-gray-500')
            ui.toggle({'motor': 'Motor', 'joint': 'Joint', 'tcp': 'TCP'}, value='motor',
                      on_change=lambda e: _set_units(e.value)).props('dense')
            ui.separator().props('vertical')
            ui.label('Window:').classes('text-sm text-gray-500')
            ui.toggle(list(_plot["windows"]), value=f'{plots_core.DEFAULT_WINDOW_S} s',
                      on_change=lambda e: _set_window(e.value)).props('dense')
            ui.separator().props('vertical')
            ui.label('Theme:').classes('text-sm text-gray-500')
            ui.toggle({'dark': 'Dark', 'light': 'Light'}, value='light',
                      on_change=lambda e: _set_theme(e.value)).props('dense')
            ui.separator().props('vertical')
            ui.switch('Actual', value=True,
                      on_change=lambda e: plots_core.show(_plot, 'actual', e.value)) \
                .props('dense').tooltip('Show actual/measured solid traces')
            # Commanded/target overlays - only meaningful in Joint/TCP units, so
            # they start disabled (default unit is motor) and _set_units enables them.
            # Label/enabled state must match the DEFAULT unit here: _set_units() only runs on a
            # unit CHANGE, so anything set up wrong at build time stays wrong until the user
            # toggles units and back. This overlay is valid in every unit (motor = the CAN
            # payload, joint/TCP = the commanded value), so it starts enabled.
            _cmd_switch = ui.switch(plots_core.cmd_label(_plot["unit"]),
                                    value=False,
                                    on_change=lambda e: plots_core.show(_plot, 'cmd', e.value)) \
                .props('dense').tooltip('Overlay commanded (dashed). In Motor units this is '
                                        'what was actually sent over CAN (motor_*_sent)')
            _tgt_switch = ui.switch('Target', value=False,
                                    on_change=lambda e: plots_core.show(_plot, 'tgt', e.value)) \
                .props('dense').tooltip('Overlay target (dotted) - Joint/TCP only')
            _tgt_switch.set_enabled(False)
            _filt_switch = ui.switch('Filtered', value=False,
                                     on_change=lambda e: plots_core.show(_plot, 'filt', e.value)) \
                .props('dense').tooltip('Overlay filtered signals (dash-dot) - Joint/TCP only')
            _filt_switch.set_enabled(False)
            ui.switch('Events', value=True,
                      on_change=lambda e: plots_core.show(_plot, 'events', e.value)) \
                .props('dense').tooltip('Vertical markers on mode / error / E-stop changes')
            ui.separator().props('vertical')
            ui.button('Snapshot', icon='photo_camera', on_click=lambda: ui.timer(0, _take_snapshot, once=True)).props('color=primary outline size=sm')
            ui.button('CSV', icon='download', on_click=lambda: ui.timer(0, _export_csv, once=True)).props('color=primary outline size=sm')
            ui.separator().props('vertical')
            # Live plot refresh rate (measured, not the nominal PLOT_REFRESH_HZ).
            plot_fps_label = ui.label('FPS: —').classes('text-sm font-mono text-gray-500')
            _pause_hint = ui.label('⏸ paused — scroll to zoom, drag to pan').classes('text-xs text-orange-500')
            _pause_hint.set_visibility(False)

        def _set_all_joints(key, on):
            plots_core.set_all_joints(_plot, key, on)
            for _i, _chip in enumerate(_plot_cbs[key]):
                _chip.style(replace=_chip_style(_JCOLORS[_i], on))

        def _toggle_ylock(key, chart):
            """Lock the Y axis to the current view (stops autoscale jitter)."""
            _plot_ylock_btns[key].text = plots_core.toggle_ylock(_plot, key)

        def _chip_style(color, on):
            """Inline style for a joint chip: filled in the joint's colour when
            selected, faint outline when off."""
            if on:
                return (f'background-color:{color};color:#0b0e13;'
                        'border:1px solid transparent;font-weight:600;'
                        'border-radius:9999px;padding:1px 10px;cursor:pointer;'
                        'font-size:12px;line-height:18px;')
            return (f'background-color:transparent;color:{color};'
                    f'border:1px solid {color};opacity:0.55;'
                    'border-radius:9999px;padding:1px 10px;cursor:pointer;'
                    'font-size:12px;line-height:18px;')

        def _mk_chip_toggle(key, i, chip):
            def _h():
                chip.style(replace=_chip_style(_JCOLORS[i], plots_core.toggle_joint(_plot, key, i)))
            return _h

        def _checkbox_row(label_text, chart, key):
            with ui.row().classes('items-center gap-2 mb-1 mt-1'):
                ui.label(label_text).classes('text-xs font-semibold text-gray-500 w-14')
                for _i in range(JOINTS):
                    _chip = ui.label(f'J{_i+1}').style(_chip_style(_JCOLORS[_i], True))
                    _chip.on('click', _mk_chip_toggle(key, _i, _chip))
                    _plot_cbs[key].append(_chip)
                ui.separator().props('vertical')
                ui.button('All', on_click=lambda k=key: _set_all_joints(k, True)).props('flat dense size=sm')
                ui.button('None', on_click=lambda k=key: _set_all_joints(k, False)).props('flat dense size=sm')
                _plot_ylock_btns[key] = ui.button('Y: Auto', on_click=lambda k=key, c=chart: _toggle_ylock(k, c)).props('flat dense size=sm')

        def _relayout_charts():
            """Resize open charts to share the vertical space: fewer open ->
            taller each. Collapsed charts show only their header bar."""
            _visible_keys, _open = plots_core.layout(_plot)
            _h = _CHART_H.get(len(_open), '256px')
            for _k in plots_core.KEYS:
                if _k not in _visible_keys:
                    _chart_cards[_k].set_visibility(False)
                    _chart_bodies[_k].set_visibility(False)
                    _collapse_btns[_k].set_visibility(False)
                    continue
                _chart_cards[_k].set_visibility(True)
                _collapse_btns[_k].set_visibility(True)
                _collapsed = _plot["collapsed"][_k]
                _chart_bodies[_k].set_visibility(not _collapsed)
                _collapse_btns[_k].props(f"icon={'add' if _collapsed else 'remove'}")
                if not _collapsed:
                    _chart_els[_k].style(replace=f'width:100%;height:{_h};')
            _path_card.set_visibility(_plot["unit"] == 'tcp')
            # ECharts must be told to re-fit after its container resizes.
            for _k in _open:
                try:
                    _chart_els[_k].run_chart_method('resize')
                except Exception:
                    pass   # chart not mounted yet — harmless, it sizes on render

        def _toggle_collapse(key):
            plots_core.toggle_collapse(_plot, key)
            _relayout_charts()

        def _chart_card(title, ylabel, key):
            """Chart wrapped in a rounded card with a header (title + collapse
            button). Collapsing hides the body; open charts grow via _relayout."""
            _th = _PLOT_THEMES[_plot_theme[0]]
            _card = ui.card().classes('w-full mb-3 rounded-xl shadow-md')
            _card.style(replace=_th['card'])
            _plot_cards.append(_card)
            _chart_cards[key] = _card
            with _card:
                with ui.row().classes('items-center justify-between w-full'):
                    with ui.row().classes('items-center gap-2 no-wrap'):
                        _card_title_lbls[key] = ui.label(title) \
                            .classes('text-sm font-semibold').style(f"color:{_th['text']}")
                        # Shown when an overlay is ON but that channel carries nothing — an
                        # empty trace otherwise looks identical to "overlay off" or "no data".
                        _cmd_note_lbls[key] = ui.label('') \
                            .classes('text-xs text-orange-500 italic') \
                            .tooltip('This channel carried no value on the CAN wire, so there '
                                     'is nothing to draw — not the same as a commanded 0. '
                                     'data_pack_1 omits unset channels: holding under gravity '
                                     'compensation, for example, sends Current only and leaves '
                                     'Position and Speed unset. Enable and jog (or run EXEC) '
                                     'and all three appear.')
                    _collapse_btns[key] = ui.button(
                        on_click=lambda k=key: _toggle_collapse(k)) \
                        .props('icon=remove flat dense round size=sm') \
                        .tooltip('Collapse / expand this chart')
                _body = ui.column().classes('w-full gap-0')
                _chart_bodies[key] = _body
                with _body:
                    _chart = ui.echart(_echart_opts(title, ylabel)).classes('w-full').style('height:256px;')
                    _chart_els[key] = _chart
                    _checkbox_row(f'{key.upper()}:', _chart, key)
            return _chart

        pos_chart = _chart_card('Motor Position', 'ticks', 'pos')
        spd_chart = _chart_card('Motor Speed', 'ticks/s', 'spd')
        acc_chart = _chart_card('Joint Acceleration', 'rad/s^2', 'acc')
        cur_chart = _chart_card('Motor Current', 'mA', 'cur')
        jerk_chart  = _chart_card('Joint Jerk', 'rad/s^3', 'jerk')
        etrq_chart  = _chart_card('External Joint Torque', 'Nm', 'etrq')
        fext_chart  = _chart_card('TCP External Wrench (World)', 'N / Nm', 'fext')
        ftool_chart = _chart_card('TCP External Wrench (Tool)', 'N / Nm', 'ftool')
        _charts = {'pos': pos_chart, 'spd': spd_chart, 'acc': acc_chart, 'cur': cur_chart,
                   'jerk': jerk_chart, 'etrq': etrq_chart,
                   'fext': fext_chart, 'ftool': ftool_chart}
        # Charts that don't exist in the default (motor) unit start hidden; _relayout_charts
        # shows/hides them per gui_plots_core.keys_for_unit on every unit switch.
        for _k0 in ('acc', 'jerk', 'etrq', 'fext', 'ftool'):
            _chart_cards[_k0].set_visibility(False)
            _chart_bodies[_k0].set_visibility(False)
            _collapse_btns[_k0].set_visibility(False)

        _path_card = ui.card().classes('w-full mb-3 rounded-xl shadow-md')
        _path_card.style(replace=_PLOT_THEMES[_plot_theme[0]]['card'])
        _plot_cards.append(_path_card)
        with _path_card:
            with ui.row().classes('items-center justify-between w-full'):
                ui.label('TCP Path').classes('text-sm font-semibold').style(f"color:{_PLOT_THEMES[_plot_theme[0]]['text']}")
                ui.toggle({'xy': 'XY', 'xz': 'XZ', 'yz': 'YZ', 'iso': 'XYZ'},
                          value='xy', on_change=lambda e: _set_path_mode(e.value)).props('dense')
            _path_chart = ui.echart(_path_echart_opts()).classes('w-full').style('height:520px;')
        _path_card.set_visibility(False)
        # NOTE: do NOT call _relayout_charts() here — the charts aren't mounted in
        # the browser yet, and run_chart_method('resize') on an unmounted chart
        # wedges the render (blank Plots tab). Charts are created at the correct
        # The motor view starts with 3 visible charts at 256px; acceleration is
        # shown for Joint/TCP modes, while torque/current is hidden for TCP.
        # _relayout_charts only runs on a user collapse/expand, when mounted.

        async def _take_snapshot():
            # Export with the current theme's background so dark charts don't
            # come out on a white page.
            _opts = {'type': 'png', 'pixelRatio': 2,
                     'backgroundColor': _PLOT_THEMES[_plot_theme[0]]['bg']}
            _shots = []
            for _key in plots_core.keys_for_unit(_plot["unit"]):
                _url = await _charts[_key].run_chart_method('getDataURL', _opts)
                _shots.append((plots_core.SNAPSHOT_TITLES[_key], _url))
            with ui.dialog().props('maximized') as _dlg, ui.card().classes('w-full h-full overflow-auto'):
                with ui.row().classes('items-center justify-between w-full mb-2'):
                    ui.label('Plot Snapshot').classes('text-lg font-semibold')
                    ui.button('Close', icon='close', on_click=_dlg.close).props('flat color=grey size=sm')
                for _title, _url in _shots:
                    with ui.row().classes('items-center justify-between w-full mt-2'):
                        ui.label(_title).classes('text-sm font-semibold text-gray-600 uppercase tracking-wide')
                        ui.button('Download', icon='download', on_click=lambda u=_url, t=_title: ui.download(u, f'snapshot_{t.lower()}.png')).props('flat size=sm color=primary')
                    ui.image(_url).classes('w-full')
            _dlg.open()

        def _export_csv():
            """Dump the plot history to a CSV the browser downloads: one row per sample, every chart of the current
            units for every joint (gui_plots_core.csv_text)."""
            ui.download(plots_core.csv_text(_plot, _page).encode('utf-8'),
                        plots_core.csv_name(_plot, time.time()))

    # ─── Firmware ───────────────────────────────────────────
    # Motor-driver firmware updates over CAN. See docs/firmware_flashing.md.
    #
    # This tab NEVER opens a CAN socket. gui_firmware_core.py runs the flasher
    # (tools/flash_motor_firmware.py) as a child process and the tab shows what it reports, which keeps
    # "only RTI transmits during normal operation" intact and keeps ONE flashing
    # implementation — the thing this tab runs is the thing you test from a
    # terminal. The handover itself is RTI's FLASHING mode: RTI stays alive and
    # keeps ticking (E-stop, IO, telemetry) but stops transmitting.

    with ui.tab_panel(tab_firmware):
        with ui.row().classes("gap-4 items-start flex-wrap w-full"):

            with ui.card().classes("flex-1 min-w-96"):
                ui.label("1 · Prepare").classes(
                    "text-sm font-semibold mb-2 text-gray-600 uppercase tracking-wide")
                ui.label("Flashing reboots a driver and it LOSES TORQUE while it "
                         "happens. Park the arm so it can go limp safely, confirm "
                         "it, then hand over the bus.").classes("text-xs text-orange-700 mb-2")
                with ui.grid(columns=2).classes("gap-x-6 gap-y-1 font-mono text-sm"):
                    ui.label("Mode");          fw_mode_label    = ui.label("---")
                    ui.label("Homed");         fw_homed_label   = ui.label("---")
                    ui.label("Gravity load");  fw_gravity_label = ui.label("--- Nm")
                    ui.label("Park pose");     fw_parkpose_label = ui.label("---")

                # Gravity is shown, NOT enforced. It says how hard the motors are
                # working, not whether the arm is resting on something — and PAR6's
                # own standby pose reads 1.80 Nm, so the old 1.0 Nm gate refused
                # the correct answer. A human decides now.
                ui.label("Gravity load is information, not a gate — a parked arm "
                         "can still read a real torque.").classes("text-xs text-gray-500")

                with ui.row().classes("gap-2 mt-2 items-center"):
                    fw_park_btn = ui.button("Move to park pose",
                                            on_click=lambda: handle_fw_move_to_park()) \
                        .props("outline color=primary")
                    fw_park_hint = ui.label("").classes("text-xs text-gray-500")

                fw_parked_confirm = ui.checkbox(
                    "I confirm the arm is parked and can go limp safely") \
                    .classes("text-xs")
                fw_force = ui.checkbox(
                    "Override — arm is NOT parked but is physically supported") \
                    .classes("text-xs")
                ui.label("Override exists for a driver that lost its firmware and "
                         "cannot be commanded to move at all. It asserts you have "
                         "supported the arm by other means.") \
                    .classes("text-xs text-gray-500")

                with ui.row().classes("gap-2 mt-2"):
                    fw_enter_btn = ui.button("Hand over bus (enter FLASHING)",
                                             on_click=lambda: handle_fw_enter()) \
                        .props("color=orange")
                    fw_exit_btn = ui.button("Take bus back (exit to IDLE)",
                                            on_click=lambda: handle_fw_exit()).props("outline")

                ui.separator().classes("my-3")
                ui.label("Who is on the bus?").classes(
                    "text-xs font-semibold text-gray-600 uppercase tracking-wide")
                with ui.row().classes("gap-2 mt-1 items-center"):
                    fw_scan_passive_btn = ui.button(
                        "Passive scan", on_click=lambda: handle_fw_scan(False)) \
                        .props("outline dense")
                    fw_scan_active_btn = ui.button(
                        "Active scan", on_click=lambda: handle_fw_scan(True)) \
                        .props("outline dense color=orange")
                fw_scan_chips = ui.row().classes("gap-1 flex-wrap mt-2 items-center")
                with fw_scan_chips:
                    ui.label("not scanned").classes("text-xs text-gray-500")
                ui.label("Passive finds boards already sitting in a bootloader and "
                         "touches nothing else — that is how you find a board left "
                         "behind by an interrupted flash. Active REBOOTS every motor "
                         "on the bus to ask, and takes ~20 s because a driver needs "
                         "~8 s to reach its bootloader.").classes("text-xs text-gray-500")

            with ui.card().classes("flex-1 min-w-96"):
                ui.label("2 · Firmware source").classes(
                    "text-sm font-semibold mb-2 text-gray-600 uppercase tracking-wide")
                fw_source = ui.radio({"file": "Local path",
                                      "upload": "Upload .bin",
                                      "github": "GitHub release"},
                                     value="file",
                                     on_change=lambda: _fw_sync_source()) \
                    .props("inline dense").classes("text-sm")

                with ui.column().classes("w-full gap-1") as fw_file_box:
                    fw_file = ui.input("Firmware .bin (path on the Pi)") \
                        .classes("w-full").props("dense")

                with ui.column().classes("w-full gap-1") as fw_upload_box:
                    ui.upload(on_upload=lambda e: handle_fw_upload(e),
                              auto_upload=True, max_files=1) \
                        .props("accept=.bin flat dense").classes("w-full")
                    fw_upload_label = ui.label("no file uploaded yet") \
                        .classes("text-xs font-mono text-gray-500")
                    ui.label("Saved under temp_data/firmware/uploads/ so the exact "
                             "image can be re-flashed from the CLI.") \
                        .classes("text-xs text-gray-500")

                with ui.column().classes("w-full gap-1") as fw_github_box:
                    _fw_products = firmware_core.product_options()
                    fw_product = ui.select(_fw_products, label="Driver",
                                           value=next(iter(_fw_products), None)) \
                        .props("dense").classes("w-full")
                    with ui.row().classes("gap-2 items-end w-full"):
                        fw_version = ui.select({firmware_core.LATEST: "Latest release"},
                                               value=firmware_core.LATEST, label="Version") \
                            .props("dense").classes("flex-1")
                        fw_fetch_btn = ui.button(
                            "Fetch", on_click=lambda: handle_fw_fetch_releases()) \
                            .props("outline dense")
                    fw_github_note = ui.label(
                        "Fetch lists published releases. The image is downloaded, "
                        "sha256-verified and cached by the flasher itself.") \
                        .classes("text-xs text-gray-500")

                # The radio defaults to "file", so the other two start hidden.
                # Set inline rather than by calling _fw_sync_source(): this block
                # runs at import, and that handler is defined further down.
                fw_upload_box.set_visibility(False)
                fw_github_box.set_visibility(False)

                with ui.row().classes("gap-2 mt-2 items-center"):
                    fw_erase = ui.checkbox("Erase first", value=True).classes("text-xs")
                    fw_validate_btn = ui.button(
                        "Validate", on_click=lambda: handle_fw_validate()) \
                        .props("outline dense")

            with ui.card().classes("flex-1 min-w-96"):
                ui.label("3 · Flash").classes(
                    "text-sm font-semibold mb-2 text-gray-600 uppercase tracking-wide")
                with ui.row().classes("gap-2 items-center"):
                    fw_node = ui.number("Bootloader ID", value=0, min=0, max=13, step=1) \
                        .classes("w-36")
                    fw_node_role = ui.label("").classes("text-xs text-gray-500")
                fw_app_node = ui.number("App node ID (blank = same)",
                                        value=None, min=0, max=13, step=1) \
                    .classes("w-full").props("dense")
                ui.label("Two IDs because they address different things: the app node "
                         "receives the reboot-to-bootloader command, the bootloader ID "
                         "receives the flash. They match unless a board came back on a "
                         "different id.").classes("text-xs text-gray-500")
                with ui.row().classes("gap-2 mt-2"):
                    fw_flash_btn = ui.button("FLASH THIS NODE",
                                             on_click=lambda: handle_fw_flash()) \
                        .props("color=red")
                    fw_cancel_btn = ui.button("Cancel",
                                              on_click=lambda: handle_fw_cancel()) \
                        .props("outline color=red")
                fw_progress = ui.linear_progress(value=0.0, show_value=False) \
                    .classes("w-full mt-2")
                fw_stage_label = ui.label("idle").classes("text-xs font-mono")

        # ─── 4 · Update whole robot ──────────────────────────────────────
        # Card 3 flashes ONE node with ONE file. That cannot express a real
        # robot: PAR6 is six stepfoc joints plus a spectral-bldc gripper, so
        # updating "the robot" is never one image. The unit here is a VERSION —
        # each node's product comes from its <driver_type>, and every node gets
        # the image that belongs to it.
        with ui.card().classes("w-full mt-2"):
            with ui.row().classes("items-center gap-3 w-full"):
                ui.label("4 · Update whole robot").classes(
                    "text-sm font-semibold text-gray-600 uppercase tracking-wide")
                ui.label("every declared node, each with its own driver's image") \
                    .classes("text-xs text-gray-500")

            with ui.row().classes("gap-4 items-end flex-wrap w-full mt-1"):
                fwr_source = ui.radio({"github": "GitHub release",
                                       "dir": "Local folder"},
                                      value="github",
                                      on_change=lambda: _fwr_sync_source()) \
                    .props("inline dense").classes("text-sm")
                with ui.row().classes("gap-2 items-end") as fwr_github_box:
                    fwr_version = ui.select({firmware_core.LATEST: "Latest release"},
                                            value=firmware_core.LATEST, label="Target version") \
                        .props("dense").classes("w-56")
                    ui.button("Fetch versions",
                              on_click=lambda: handle_fwr_fetch()).props("outline dense")
                with ui.row().classes("gap-2 items-end") as fwr_dir_box:
                    fwr_dir = ui.input("Folder with one .bin per driver",
                                       value="/home/robot/Desktop") \
                        .props("dense").classes("w-96")
                # Radio defaults to github; set inline because this block runs at
                # import and _fwr_sync_source is defined further down.
                fwr_dir_box.set_visibility(False)
                ui.button("Check", on_click=lambda: handle_fwr_preflight()) \
                    .props("outline dense")

            fwr_table = ui.column().classes("w-full mt-2 font-mono text-xs gap-0")
            with fwr_table:
                ui.label("Press Check to resolve images and read what each node "
                         "is running.").classes("text-gray-500")

            fwr_preflight = ui.column().classes("w-full mt-1 text-xs gap-0")

            with ui.row().classes("gap-3 items-center mt-2"):
                fwr_go_btn = ui.button("UPDATE ALL NODES",
                                       on_click=lambda: handle_fwr_update()) \
                    .props("color=red")
                fwr_from = ui.number("Resume from node", value=0, min=0, max=13,
                                     step=1).classes("w-40").props("dense")
                fwr_est = ui.label("").classes("text-xs text-gray-500")
            # Nothing has been resolved yet, so there is nothing safe to run.
            # Check must pass before this becomes clickable.
            fwr_go_btn.set_enabled(False)
            ui.label("Resume-from exists because a failure part-way leaves MIXED "
                     "firmware. Re-flashing the nodes that already succeeded "
                     "burns erase cycles for nothing.") \
                .classes("text-xs text-gray-500")

        with ui.card().classes("w-full mt-2"):
            ui.label("Log").classes(
                "text-sm font-semibold mb-1 text-gray-600 uppercase tracking-wide")
            fw_log = ui.log(max_lines=400).classes("w-full h-56 text-xs font-mono")
            ui.markdown(
                "**After flashing:** take the bus back, confirm the Motor tab shows "
                "the new SW version, then **restart the runtime** (below: it re-sends "
                "the robot XML's settings to the flashed drives and reads their torque "
                "constants) and **re-home**. A flash that fails part-way is not a brick — "
                "the board waits in its bootloader; flash it again."
            ).classes("text-xs text-gray-500")
            try:
                from gui_runtime_restart import add_restart_button
                add_restart_button(shared_data, who="dashboard (Firmware tab)",
                                   label="Restart the runtime after flashing…")
            except Exception:
                logger.exception("firmware tab: restart button unavailable")

# ─── Blocks (block programming, blockly/nicegui_tab.py) ───
# An iframe AFTER the panels, not inside one: the panels' keep-alive would reload it on every tab switch.
# Guarded: the dashboard must start even if the block editor cannot.
try:
    from blockly.nicegui_tab import add_blockly_tab
    add_blockly_tab(app, tabs, 'Blocks')
    try:
        from blockly.nicegui_tab import add_runs_card
        add_runs_card(tabs, 'Blocks', display_time.fmt_precise)     # the program run history (2026-10-15)
    except Exception:
        logger.exception("program runs card unavailable")
except Exception:
    logger.exception("Blocks tab unavailable")


# ─────────────────────────────────────────────────────────────
# FIRMWARE TAB — the widgets' side of gui_firmware_core.py
# ─────────────────────────────────────────────────────────────
# The tab owns no CAN socket and no flashing logic: gui_firmware_core.py runs the flasher as a child process and says
# what it reports and what each button may do; here that goes onto the widgets, the dialogs and the tab's log.
# The flasher session (the running subprocess, and `starting` — claimed synchronously, covering the gap before the
# subprocess exists; see firmware_core.claim) lives in a MODULE since review G5 (2026-11-20): this script runs again
# at every page load, and its globals made each page think no flash was running (gui_firmware_session.py).
from gui_firmware_session import SESSION as _fw_session   # noqa: E402

_fw_state = firmware_core.new_state()      # this page's memory of RTI's tick (is RTI alive?)
_FW_TEXT_CLASS = {"ok": "text-green-700", "warning": "text-orange-600 font-bold", "fault": "text-red-600 font-bold",
                  "off": "text-gray-500", None: "text-gray-700"}        # what a readout or a preflight line MEANS
_FW_QUESTION_COLOUR = {None: "primary", "warning": "orange", "fault": "red"}    # a question's confirming button


def _fw_busy():
    """Is a firmware operation running OR about to be — on ANY page? Both halves are needed: the process alone misses
    the window between the guard and the subprocess spawn."""
    return _fw_session.busy()


def _fw_log(line):
    fw_log.push(f"{display_time.fmt(time.time(), '%H:%M:%S')}  {line}")


def _fw_bus_ours():
    """(ok, reason): may the flasher transmit now? RTI granted FLASHING, or RTI is not running at all."""
    return firmware_core.bus_ours(shared_data, _fw_state)


def _fw_sync_source():
    """Show only the source box the radio selects."""
    source = fw_source.value
    fw_file_box.set_visibility(source == "file")
    fw_upload_box.set_visibility(source == "upload")
    fw_github_box.set_visibility(source == "github")
    fw_validate_btn.set_enabled(firmware_core.can_validate(source))


async def handle_fw_upload(event):
    """Persist an uploaded .bin and point the flasher at it. Review G5 (2026-11-20): NiceGUI 3 hands the upload as
    `event.file` (its name, an async read()); every upload failed on `event.content` / `event.name` (NiceGUI 2)."""
    try:
        f = getattr(event, "file", None)
        if f is not None:
            name, data = f.name, await f.read()
        else:                                            # an older NiceGUI
            name, data = event.name, event.content.read()
    except Exception as exc:
        saved = firmware_core.upload_failed(exc)
    else:
        saved = firmware_core.save_upload(name, data)
    if not saved["ok"]:
        _fw_log(saved["log"])
        ui.notify(saved["message"], type="negative", timeout=10000)
        return
    fw_file.value = saved["path"]
    fw_upload_label.set_text(saved["label"])
    _fw_log(saved["log"])
    ui.notify(saved["message"], type="positive")


async def handle_fw_fetch_releases():
    """Populate the version picker from GitHub, falling back to the local cache."""
    product = fw_product.value
    if not product:
        ui.notify(firmware_core.NO_DRIVER_TEXT, type="warning")
        return
    fw_fetch_btn.disable()
    fw_github_note.set_text(firmware_core.FETCHING_TEXT)
    try:
        found = await firmware_core.release_options(product)
        if found["options"] is not None:
            fw_version.set_options(found["options"], value=found["value"])
        fw_github_note.set_text(found["note"])
        _fw_log(found["log"])
    finally:
        fw_fetch_btn.enable()


def _fw_source_args():
    """(cli_args, description) for the selected source, or (None, why-not)."""
    return firmware_core.source_args(fw_source.value, fw_product.value, fw_version.value, fw_file.value)


async def _fw_confirm(title, body, ok_text="Continue", color="orange"):
    with ui.dialog() as dialog, ui.card().classes("max-w-lg"):
        ui.label(title).classes("font-bold text-base")
        ui.label(body).classes("text-sm whitespace-pre-wrap")
        with ui.row().classes("gap-2 justify-end w-full mt-2"):
            ui.button("Cancel", on_click=lambda: dialog.submit(False)).props("outline")
            ui.button(ok_text, on_click=lambda: dialog.submit(True)) \
                .props(f"color={color}")
    return bool(await dialog)


async def _fw_ask(question):
    """Ask one of firmware_core's questions; True when the person confirms."""
    return await _fw_confirm(question["title"], question["body"], ok_text=question["ok_text"],
                             color=_FW_QUESTION_COLOUR[question["level"]])


def _fw_show_boards(boards):
    fw_scan_chips.clear()
    with fw_scan_chips:
        if not boards:
            ui.label(firmware_core.NO_BOARDS_TEXT).classes("text-xs text-gray-500")
            return
        for board in boards:
            ui.chip(firmware_core.board_label(board)).props("dense color=orange text-color=white")


async def handle_fw_scan(active):
    ok, reason = _fw_bus_ours()
    if not ok:
        ui.notify(reason, type="negative", timeout=10000)
        return
    scan = firmware_core.scan_request(active)
    if scan["question"] and not await _fw_ask(scan["question"]):
        return
    await _fw_run_cli(scan["args"], scan["label"])


async def handle_fw_move_to_park():
    """Send the arm to its park pose so it can safely lose torque. firmware_core.park_request says when it may:
    the move needs the robot ENABLED and HOMED; when it cannot be used, the override is the answer."""
    park = firmware_core.park_request(shared_data, _xml_cfg)
    if park["result"] == "no_pose":
        ui.notify(park["message"], type="warning", timeout=10000)
        return
    if park["result"] == "not_homed":
        ui.notify(park["message"], type="negative", timeout=12000)
        return
    if not await _fw_ask(park["question"]):
        return
    _fw_log(park["log"])
    firmware_core.move_to_park(_page, park["pose"])
    ui.notify(firmware_core.PARK_SENT_TEXT, type="info", timeout=8000)


async def handle_fw_enter():
    """Enter FLASHING. Requires an explicit claim about the arm (firmware_core.enter_request): there is no automatic
    park test, and the override asks first."""
    worst, _limit, _ok = firmware_core.park_state(shared_data, _sys_cfg, JOINTS)
    force = bool(fw_force.value)
    parked = bool(fw_parked_confirm.value)
    enter = firmware_core.enter_request(parked, force, worst, _sys_cfg)
    if enter["result"] == "refused":
        ui.notify(enter["message"], type="negative", timeout=10000)
        return
    if enter["result"] == "ask" and not await _fw_ask(enter["question"]):
        return
    _fw_log(enter["log"])
    firmware_core.enter_flashing(_page, parked, force)


def handle_fw_exit():
    _fw_log(firmware_core.EXIT_LOG)
    firmware_core.exit_flashing(_page)


def _fw_show_event(event):
    """One thing the flasher reported (firmware_core.line_event), onto the widgets."""
    kind = event["kind"]
    if kind == "log":
        _fw_log(event["text"])
    elif kind == "boards":
        _fw_show_boards(event["boards"])
    elif kind == "progress":
        fw_progress.set_value(event["fraction"])
        fw_stage_label.set_text(event["text"])
    elif kind == "result":
        _fw_log(event["log"])
        fw_stage_label.set_text(event["stage"])
        ui.notify(event["message"], type="positive" if event["ok"] else "negative", timeout=10000)
    elif kind == "error":
        _fw_log(event["log"])
        ui.notify(event["message"], type="negative", timeout=10000)


async def _fw_run_cli(args, label):
    """Run the flasher and show what it reports. One at a time for the whole dashboard (every page, every browser):
    firmware_core.claim takes the slot before any await, firmware_core.run_cli gives it back."""
    if not firmware_core.claim(_fw_session):
        ui.notify(firmware_core.BUSY_TEXT, type="warning")
        return
    _fw_set_busy(True)
    fw_progress.set_value(0.0)
    fw_stage_label.set_text(firmware_core.starting_text(label))
    _fw_log(firmware_core.command_line(args))
    try:
        await firmware_core.run_cli(_fw_session, args, _fw_show_event)
    finally:
        _fw_set_busy(False)


async def handle_fw_validate():
    validate = firmware_core.validate_request(fw_file.value)
    if validate is None:
        ui.notify(firmware_core.NO_FILE_TEXT, type="warning")
        return
    await _fw_run_cli(validate["args"], validate["label"])


async def handle_fw_flash():
    ok, reason = _fw_bus_ours()
    if not ok:
        ui.notify(reason, type="negative", timeout=10000)
        return
    image_args, described = _fw_source_args()
    if image_args is None:
        ui.notify(described, type="warning")
        return
    flash = firmware_core.flash_request(fw_node.value, fw_app_node.value, fw_erase.value, image_args, described)
    if not await _fw_ask(flash["question"]):
        return
    await _fw_run_cli(flash["args"], flash["label"])


def _fwr_sync_source():
    fwr_github_box.set_visibility(fwr_source.value == "github")
    fwr_dir_box.set_visibility(fwr_source.value == "dir")


def _fwr_source_args():
    """The flasher's source flags for a whole-robot update, or (None, why-not)."""
    return firmware_core.robot_source_args(fwr_source.value, fwr_dir.value, fwr_version.value)


async def handle_fwr_fetch():
    """Version list for a whole-robot update: only tags EVERY product has (firmware_core.robot_version_options)."""
    found = await firmware_core.robot_version_options()
    if found["options"] is not None:
        fwr_version.set_options(found["options"], value=firmware_core.LATEST)
    _fw_log(found["log"])
    if found["result"] == "none_common":
        ui.notify(found["message"], type="warning", timeout=12000)
    elif found["result"] == "failed":
        ui.notify(found["message"], type="negative", timeout=10000)


def _fwr_render(preflight):
    """Draw a preflight (firmware_core.preflight): the inventory, its verdict lines, and whether Update may be
    pressed."""
    fwr_table.clear()
    with fwr_table:
        ui.label(firmware_core.INVENTORY_HEADER) \
            .classes("text-gray-500")
        for line in preflight["rows"]:
            ui.label(line)
    fwr_preflight.clear()
    with fwr_preflight:
        for line, status in preflight["lines"]:
            ui.label(line).classes(_FW_TEXT_CLASS[status])
    fwr_go_btn.set_enabled(bool(preflight["ok"]) and not _fw_busy())


async def handle_fwr_preflight():
    """Resolve images and read the inventory WITHOUT flashing (firmware_core.preflight)."""
    image_args, described = _fwr_source_args()
    if image_args is None:
        ui.notify(described, type="warning")
        return
    ok, reason = _fw_bus_ours()
    if not ok:
        _fwr_render(firmware_core.blocked_preflight(reason))
        return
    _fw_log(firmware_core.preflight_log(described))
    preflight = await firmware_core.preflight(image_args, fwr_from.value)
    if preflight["estimate"]:
        fwr_est.set_text(preflight["estimate"])
    if preflight["log"] is not None:
        _fw_log(preflight["log"])
    _fwr_render(preflight)


async def handle_fwr_update():
    ok, reason = _fw_bus_ours()
    if not ok:
        ui.notify(reason, type="negative", timeout=10000)
        return
    image_args, described = _fwr_source_args()
    if image_args is None:
        ui.notify(described, type="warning")
        return
    update = firmware_core.update_request(image_args, described, fwr_from.value)
    if not await _fw_ask(update["question"]):
        return
    await _fw_run_cli(update["args"], update["label"])


def handle_fw_cancel():
    """Interrupt the running flasher — it explains the recoverable state. Any page can cancel it (review G5)."""
    if not firmware_core.cancel(_fw_session, _fw_log):
        ui.notify(firmware_core.NOTHING_RUNNING_TEXT, type="info")


def _fw_set_busy(busy):
    """One child at a time owns the bus, so every action locks out the others."""
    for button in (fw_flash_btn, fw_scan_passive_btn, fw_scan_active_btn,
                   fw_validate_btn, fw_enter_btn, fw_exit_btn, fw_park_btn):
        button.set_enabled(not busy)
    if busy:
        # The whole-robot button is re-armed only by a fresh preflight, never by
        # simply going idle — the inventory it was enabled against is stale once
        # anything else has touched the bus.
        fwr_go_btn.set_enabled(False)
    if not busy:
        # refresh_firmware_tab re-applies the real gating (mode, bus ownership)
        # on its next pass; this only lifts the blanket lock.
        fw_validate_btn.set_enabled(firmware_core.can_validate(fw_source.value))


def refresh_firmware_tab():
    """Live park verdict + mode badge. Cheap, but only while the tab is open."""
    if _active_tab_name(tabs.value) != 'Firmware':
        return
    v = firmware_core.values(shared_data, _fw_state, _sys_cfg, _xml_cfg, JOINTS, _fw_busy(), fw_source.value)
    fw_mode_label.set_text(v["mode"])
    fw_mode_label.classes(replace="font-mono " + _FW_TEXT_CLASS[v["mode_status"]])
    fw_parkpose_label.set_text(v["park_pose"])
    fw_gravity_label.set_text(v["gravity"])
    fw_homed_label.set_text(v["homed"])
    fw_homed_label.classes(replace="font-mono " + _FW_TEXT_CLASS[v["homed_status"]])
    fw_park_btn.set_enabled(v["can_park"])
    fw_park_hint.set_text(v["park_hint"])
    fw_flash_btn.set_enabled(v["can_flash"])
    fw_scan_passive_btn.set_enabled(v["can_scan"])
    fw_scan_active_btn.set_enabled(v["can_scan"])
    fw_validate_btn.set_enabled(v["can_validate"])
    fw_enter_btn.set_enabled(v["can_enter"])
    fw_exit_btn.set_enabled(v["can_exit"])
    fw_cancel_btn.set_visibility(v["cancel_shown"])
    fw_node_role.set_text(firmware_core.node_role(fw_node.value))


# Leaving the page must not leave a flasher transmitting on the bus.
if not _fw_session.shutdown_hooked:                # once per dashboard process, not per page load (review G5)
    app.on_shutdown(_fw_session.kill)
    _fw_session.shutdown_hooked = True


# ─────────────────────────────────────────────────────────────
# UPDATE FUNCTION
# ─────────────────────────────────────────────────────────────
def _active_tab_name(value):
    """Normalise tabs.value (None | str | ui.tab) to the tab's name string."""
    if value is None:
        return 'Joints & TCP'
    if isinstance(value, str):
        return value
    return getattr(value, '_props', {}).get('name', 'Joints & TCP')


def _gui_has_can_gripper() -> bool:
    raw = _xml_cfg.get('gripper_CAN_gripper', 0)
    return not (isinstance(raw, float) and math.isnan(raw)) and int(raw) == 1


def _robot_snapshot() -> dict:
    """The robot's state for the support bundle's info.txt (gui_logs_tab.py); None for a block not set up."""
    def read(block, how="get"):
        return getattr(block, how)() if block is not None else None
    snap = {"robot_state": read(shared_data.robot_state), "robot_mode": read(shared_data.robot_mode),
            "homed": read(shared_data.homed_state), "errors": read(shared_data.error_state, "get_json")}
    try:            # every part's version, the drives' included (utility/versions.py, 2026-10-21)
        from utility.versions import report as _versions_report
        snap["versions"] = _versions_report(shared_data, int(_sys_cfg["joint_num"]), _gui_has_can_gripper(),
                                            _sys_cfg.get('pcb_version', 1))
    except Exception:
        logger.exception("versions for the support bundle unavailable")
    return snap


def _set_angle_unit(unit):
    """The status bar's Angles toggle: every angle readout re-labelled and shown in `unit` ('rad' | 'deg') from now
    on. The plots start afresh (_relabel_charts clears their buffers: the two units never share a chart)."""
    page_core.set_angle_unit(_page, unit)
    joint_table.columns = [{**c, 'label': _ang_label(c['label'])} for c in joint_columns]
    joint_table.update()
    tcp_table.columns = [{**c, 'label': _ang_label(c['label'])} for c in tcp_columns]
    tcp_table.update()
    _refresh_jog_speed_labels()
    _relabel_charts(relayout=False)
    _preview_set_units()


def _status_props(status, tail=" outline"):
    """A badge's props for what its readout MEANS (ok / warning / fault / off): this dashboard's colours."""
    return f"color={_STATUS_COLOUR[status]}{tail}"


def _refresh_status_bar():
    """The status bar's readouts. What each shows and means is gui_status_bar_core.values; the widgets and the colours
    are here. Returns the values: the tabs' refreshes need the mode, the error count and the safety violation."""
    sb = status_bar_core.values(shared_data, _status_liveness)
    # RTI process liveness: stopped or frozen once loop_tick has not advanced for 3 consecutive refreshes (~300 ms).
    rti_process_badge.text = sb["rti"]["text"]
    rti_process_badge.props(_status_props(sb["rti"]["status"]))

    # MOTORS OFF is a toggle, so it has to say which way it will go. Reading the
    # mode (rather than tracking a local flag) keeps it honest when something
    # else — an error, another browser — changes the mode underneath us.
    _limp_btn.text = sb["motors_off"]["text"]
    _limp_btn.props(f"color={'positive' if sb['motors_off']['on'] else 'deep-orange'} size=sm")
    # SW E-STOP and Grav Comp (2026-11-18, review G4): the robot's state on every page. The E-stop's label was per page
    # and never synced: page A asserted it, page B (or A after a reload) still read "SW E-STOP", and pressing it there
    # RELEASED the E-stop. The toggle reads shared memory, so the label now says what a press does.
    if _sw_estop_btn is not None and _sw_estop_btn.text != sb["sw_estop"]["text"]:
        _sw_estop_btn.text = sb["sw_estop"]["text"]
        _sw_estop_btn.props("color=orange" if sb["sw_estop"]["on"] else "color=red size=sm")
    # Grav Comp and the inertia / Coriolis feedforward buttons: the robot's real state (a script may toggle them).
    for _btn, _key in ((_grav_comp_btn, "gravity_comp"), (_inertia_btn, "inertia_comp"),
                       (_coriolis_btn, "coriolis_comp")):
        if _btn.text != sb[_key]["text"]:
            _btn.set_text(sb[_key]["text"])
            _btn.props(f"color={'positive' if sb[_key]['on'] else 'grey'} outline size=sm")

    # ── Robot CAN connection ──────────────────────────────────
    robot_can_badge.text = sb["can"]["text"]
    robot_can_badge.props(_status_props(sb["can"]["status"]))

    robot_mode_badge.text = sb["mode"]["text"]
    _pl_live.text = sb["payload"]["text"]
    robot_mode_badge.props(_status_props(sb["mode"]["status"], tail=""))
    robot_state_badge.text = sb["state"]["text"]
    homed_badge.text = sb["homed"]["text"]
    homed_badge.props(_status_props(sb["homed"]["status"]))
    sim_badge.visible = sb["simulation"]
    error_badge.text = sb["errors"]["text"]
    error_badge.props(_status_props(sb["errors"]["status"]))
    safety_badge.text = sb["safety"]["text"]
    safety_badge.props(_status_props(sb["safety"]["status"]))
    robot_cmd_label.text = sb["command"]["text"]
    recipe_label.text = sb["recipe"]["text"]
    return sb


def _refresh_jog_blocked(mode):
    """Turn a jog direction button yellow when the JogHandler has blocked it at a soft limit (gui_jog_core.blocked:
    only meaningful in JOG mode, reset to default in all other modes). props(remove="color") is required to actually
    clear a previously set color=warning; omitting color from the props string leaves the old value in place in NiceGUI."""
    for _ji, _blocked in enumerate(jog_core.blocked(shared_data, mode)):
        if _blocked == -1:
            _jog_buttons[_ji]['neg'].props("color=warning")
            _jog_buttons[_ji]['pos'].props(remove="color")
        elif _blocked == 1:
            _jog_buttons[_ji]['neg'].props(remove="color")
            _jog_buttons[_ji]['pos'].props("color=warning")
        else:
            _jog_buttons[_ji]['neg'].props(remove="color")
            _jog_buttons[_ji]['pos'].props(remove="color")


def _error_props(status):
    """An error badge's props: filled when it is a fault, outlined otherwise."""
    return _status_props(status, tail="" if status == "fault" else " outline")


_PACK_COLOUR = {"pd": "purple", "pid": "primary", None: "grey"}      # which command pack RTI sent (Motor tab)


def _refresh_motor():
    """The Motor tab's readouts. What each shows and means is gui_motor_core.values; the widgets and the colours are
    here."""
    m = motor_core.values(shared_data, JOINTS)
    motor_table.rows = m["telemetry"]
    motor_table.update()

    # What was actually sent this tick. NaN = channel not commanded -> shown as '—'.
    sent_table.rows = m["sent"]
    sent_table.update()
    sent_mode_badge.text = m["pack"]["text"]
    sent_mode_badge.props(f"color={_PACK_COLOUR[m['pack']['kind']]} outline")

    info_table.rows = m["info"]
    info_table.update()

    error_table.rows = m["errors"]
    error_table.update()

    for _i, _drive in enumerate(m["drives"]):
        motor_conn_badges[_i].text = _drive["text"]
        motor_conn_badges[_i].props(_status_props(_drive["status"], tail=""))
        if _drive["errors"]["visible"]:
            motor_err_badges[_i].text = _drive["errors"]["text"]
            motor_err_badges[_i].props(_error_props(_drive["errors"]["status"]))
            motor_err_badges[_i].set_visibility(True)
        else:
            motor_err_badges[_i].set_visibility(False)


_GRIPPER_MODE_COLOUR = {"motor": "blue", "firmware": "purple", None: "grey"}
_GRIPPER_STATE_CLASS = {"off": "text-gray-500", "object": "text-orange-600", "at_position": "text-green-600",
                        "moving": "text-blue-600", "idle": "text-gray-700"}


def _refresh_gripper():
    """The Gripper tab's readouts. What each shows and means is gui_gripper_core.values; the widgets and the colours
    are here."""
    g = gripper_core.values(shared_data, _gripper, fmt)
    gripper_table.rows = [g["status_row"]]
    gripper_table.update()

    _drive = g["motor"]
    grp_motor_pos_lbl.text  = _drive["position"]
    grp_motor_spd_lbl.text  = _drive["speed"]
    grp_motor_cur_lbl.text  = _drive["current"]
    grp_motor_temp_lbl.text = _drive["temperature"]
    grp_motor_volt_lbl.text = _drive["voltage"]
    grp_motor_kt_lbl.text   = _drive["kt"]
    grp_motor_hw_lbl.text   = _drive["hw_version"]
    grp_motor_sw_lbl.text   = _drive["sw_version"]
    grp_motor_sn_lbl.text   = _drive["serial"]
    grp_motor_idle_lbl.text = _drive["idle"]
    grp_motor_board_lbl.text = _drive["board"]
    if grp_tool_cell is not None:
        grp_tool_cell["update"](g["tool"])

    grp_motor_err_table.rows = [g["motor_errors_row"]]
    grp_motor_err_table.update()
    _jaws = g["joint"]
    grp_pos_actual_lbl.text = _jaws["position"]
    grp_spd_actual_lbl.text = _jaws["speed"]
    grp_frc_actual_lbl.text = _jaws["force"]
    grp_pos_target_lbl.text = _jaws["position_target"]
    grp_spd_target_lbl.text = _jaws["speed_target"]
    grp_frc_target_lbl.text = _jaws["force_target"]
    grp_pos_cmd_lbl.text    = _jaws["position_commanded"]
    grp_spd_cmd_lbl.text    = _jaws["speed_commanded"]
    grp_frc_cmd_lbl.text    = _jaws["force_commanded"]

    gripper_conn_badge.text = g["connection"]["text"]
    gripper_conn_badge.props(_status_props(g["connection"]["status"], tail=""))

    gripper_mode_badge.text = g["mode"]["text"]
    gripper_mode_badge.props(f"color={_GRIPPER_MODE_COLOUR[g['mode']['mode']]} outline")

    # Reflect the robot's mode in the toggle without sending anything (review G7, 2026-11-19: set_value fires the
    # change handler — the flag tells it apart); not within the confirmation time of a click (the robot's answer may
    # not be in shared memory yet: the click would be undone) — gui_gripper_core.mode_sync_due.
    if gripper_core.mode_sync_due(_gripper, gripper_ctrl_mode_toggle.value, g["mode"]["toggle"], time.monotonic()):
        _gripper["syncing"] = True
        try:
            gripper_ctrl_mode_toggle.set_value(g["mode"]["toggle"])
        finally:
            _gripper["syncing"] = False

    # The command status line: motion / object detection, from the gripper's own report and this page's last command.
    gripper_status_label.text = g["command"]["text"]
    gripper_status_label.classes(replace=f"text-sm font-mono font-bold {_GRIPPER_STATE_CLASS[g['command']['state']]}")

    if g["errors"]["visible"]:
        gripper_err_badge.text = g["errors"]["text"]
        gripper_err_badge.props(_error_props(g["errors"]["status"]))
        gripper_err_badge.set_visibility(True)
    else:
        gripper_err_badge.set_visibility(False)


_RTI_SUBSTATE_COLOUR = {"unpaired": "grey", "connected": "blue", "control_active": "positive", "stopping": "warning",
                        "stopped_error": "negative", "unknown": "grey"}      # the link to a streaming PC
_TEXT_STATUS_CLASS = {"ok": "text-green-500", "warning": "text-orange-500", "fault": "text-red-500",
                      "off": "text-gray-400"}
_LED_COLOUR = {"ok": "warning", "off": "grey"}      # a lit LED is drawn amber (I/O tab)


def _text_class(status, plain="text-gray-600"):
    """A readout text's colour class for what it MEANS; `plain` for a number without a level."""
    return _TEXT_STATUS_CLASS.get(status, plain)


def _refresh_rt_diagnostics(safety_violation, error_count):
    """The RT Diagnostics tab's readouts. What each shows and means is gui_rt_diagnostics_core.values; the widgets
    and the colours are here. The two arguments are the status bar's."""
    d = rt_diagnostics_core.values(shared_data, _gui_timing, safety_violation, error_count, _xml_cfg.get('delta_t'))
    health, loop, link, gui = d["health"], d["loop"], d["rti_mode"], d["gui"]
    ts_label.text                = health["timestamp"]
    tick_label.text              = health["tick"]
    gripper_connected_label.text = health["gripper"]
    hall_index_label.text        = health["hall"]
    additional_pin2_label.text   = health["pin2"]
    edge_detect_label.text       = health["edge"]
    safety_violation_label.text  = health["safety_violation"]
    error_active_label.text      = health["error_active"]
    can_error_nodes_label.text   = health["can_error_nodes"]
    can_old_data_label.text      = health["can_old_data"]

    period_cur_label.text   = loop["period"]["current"]
    period_avg_label.text   = loop["period"]["average"]
    period_p95_label.text   = loop["period"]["p95"]
    period_p99_label.text   = loop["period"]["p99"]
    period_peak_label.text  = loop["period"]["peak"]
    rate_cur_label.text     = loop["rate"]["current"]
    rate_avg_label.text     = loop["rate"]["average"]
    exec_cur_label.text     = loop["exec"]["current"]
    exec_avg_label.text     = loop["exec"]["average"]
    exec_p95_label.text     = loop["exec"]["p95"]
    exec_p99_label.text     = loop["exec"]["p99"]
    exec_peak_label.text    = loop["exec"]["peak"]
    jitter_cur_label.text   = loop["jitter"]["current"]
    jitter_avg_label.text   = loop["jitter"]["average"]
    jitter_peak_label.text  = loop["jitter"]["peak"]
    overrun_label.text      = loop["overruns"]
    can_age_label.text      = loop["can_age"]["current"]
    # The "EMA avg" column holds this tick's MINIMUM for the CAN age: minimum near current means every frame is
    # stale (a real backlog); a small minimum with a large current means one frame class is old.
    can_age_min_label.text  = loop["can_age"]["minimum"]
    can_age_peak_label.text = loop["can_age"]["peak"]
    loop_delay_order_label.text = loop["order"]
    # Colour the live value: green = current, amber = drifting, red = acting on the past.
    can_age_label.classes(replace='font-mono ' + _text_class(loop["can_age"]["status"]))

    # ── RTI mode panel ────────────────────────────────────
    rti_substate_badge.text = link["substate"]["text"]
    rti_substate_badge.props(f"color={_RTI_SUBSTATE_COLOUR[link['substate']['state']]} outline")
    rti_bw_tx_label.text    = link["bandwidth"]["tx"]
    rti_bw_rx_label.text    = link["bandwidth"]["rx"]
    rti_bw_total_label.text = link["bandwidth"]["total"]
    rti_discard_label.text  = link["discarded"]["text"]
    for _l in (rti_bw_tx_label, rti_bw_rx_label, rti_bw_total_label):
        _l.classes(replace='font-mono text-sm ' + _text_class(link["bandwidth"]["status"]))
    rti_discard_label.classes(replace='font-mono text-sm ' + _text_class(link["discarded"]["status"]))

    if not link["paired"]:
        # Nothing paired: the numbers are blanked rather than showing a stale last session.
        rti_success_label.text      = link["success"]["text"]
        rti_misses_label.text       = link["misses"]["text"]
        rti_worst_misses_label.text = link["worst"]["text"]
        for _l in (rti_success_label, rti_misses_label, rti_worst_misses_label):
            _l.classes(replace='font-mono text-sm ' + _text_class(link["success"]["status"]))
    else:
        rti_success_label.text = link["success"]["text"]
        rti_success_label.classes(replace='font-mono text-sm ' + _text_class(link["success"]["status"]))
        rti_misses_label.text = link["misses"]["text"]
        rti_misses_label.classes(replace='font-mono text-sm ' + _text_class(link["misses"]["status"]))
        rti_worst_misses_label.text = link["worst"]["text"]
        rti_worst_misses_label.classes(replace='font-mono text-sm '
                                       + _text_class(link["worst"]["status"], plain="text-gray-500"))

    rti_table.rows = d["nodes"]
    rti_table.update()
    received_ids_label.text       = d["received_ids"]
    latest_commands_id_label.text = d["latest_commands"]

    gui_period_cur_label.text  = gui["period"]["current"]
    gui_period_avg_label.text  = gui["period"]["average"]
    gui_period_peak_label.text = gui["period"]["peak"]
    gui_exec_cur_label.text    = gui["exec"]["current"]
    gui_exec_avg_label.text    = gui["exec"]["average"]
    gui_exec_peak_label.text   = gui["exec"]["peak"]
    gui_fps_cur_label.text     = gui["rate"]["current"]
    gui_fps_avg_label.text     = gui["rate"]["average"]


def _refresh_power():
    """The Power & CB tab's readouts: gui_power_core.values; the widgets are here."""
    p = power_core.values(shared_data)
    cb_vbus1_label.text     = p["vbus1"]
    cb_vbus2_label.text     = p["vbus2"]
    cb_current_label.text   = p["current"]
    cb_power_label.text     = p["power"]
    cb_relay_label.text     = p["relay"]
    cb_precharge_label.text = p["precharge"]
    cb_brake_label.text     = p["brake_resistor"]
    cb_error_label.text     = p["error"]
    cb_hw_label.text        = p["hardware_version"]
    cb_sw_label.text        = p["software_version"]
    cb_batch_label.text     = p["batch_date"]
    cb_sn_label.text        = p["serial_number"]


def _refresh_io():
    """The I/O tab's readouts. What each signal shows and means is gui_io_core.values; the widgets and the colours
    are here (a lit LED is amber). The Hall sensor check card refreshes itself (gui_hall_check.py)."""
    io = io_core.values(shared_data)
    for name, badge in (("in1", io_in1_badge), ("in2", io_in2_badge), ("in3", io_in3_badge),
                        ("estop1", io_estop1_badge), ("estop2", io_estop2_badge),
                        ("out1", io_out1_badge), ("out2", io_out2_badge), ("out3", io_out3_badge),
                        ("gpio1", io_gpio1_badge), ("gpio2", io_gpio2_badge), ("gpio3", io_gpio3_badge),
                        ("gpio4", io_gpio4_badge), ("button1", io_btn1_badge), ("button2", io_btn2_badge)):
        badge.text = io[name]["text"]
        badge.props(_status_props(io[name]["status"]))

    if refresh_hall_card is not None:
        refresh_hall_card()

    for name, badge in (("led1", io_led1_badge), ("led2", io_led2_badge)):
        badge.text = io[name]["text"]
        badge.props(f"color={_LED_COLOUR[io[name]['status']]} outline")


def _refresh_system_info():
    """The System Info tab's own texts: gui_system_info_core.values; the widgets are here. (Its cards refresh
    themselves.)"""
    s = system_info_core.values(shared_data)
    for name, lbl in (
        ("pi_model",         sysinfo_pi_model_lbl),
        ("platform_release", sysinfo_release_lbl),
        ("kernel_version",   sysinfo_kernel_lbl),
        ("distro_name",      sysinfo_distro_lbl),
        ("distro_version",   sysinfo_distro_ver_lbl),
        ("cpu_processor",    sysinfo_cpu_proc_lbl),
        ("cpu_architecture", sysinfo_cpu_arch_lbl),
        ("cpu_count",        sysinfo_cpu_cnt_lbl),
        ("memory_size",      sysinfo_mem_size_lbl),
        ("memory_used",      sysinfo_mem_used_lbl),
        ("memory_usage",     sysinfo_mem_usage_lbl),
        ("disk_device",      sysinfo_disk_device_lbl),
        ("disk_size",        sysinfo_disk_size_lbl),
        ("disk_used",        sysinfo_disk_used_lbl),
        ("disk_usage",       sysinfo_disk_usage_lbl),
        ("cb_command",       sysinfo_cb_cmd_lbl),
        ("cb_status",        sysinfo_cb_stat_lbl),
        ("cb_current_error", sysinfo_cb_err_lbl),
    ):
        lbl.text = s[name]


def _refresh_errors():
    """The Errors tab: one block per latched key (2026-10-15, the message standard): number, code and title; where;
    when; then the catalog's cause / effect / fix. The lines are gui_errors_core.values; the widgets and the colours
    are here."""
    e = errors_core.values(shared_data, display_time.fmt_precise)
    errors_container.clear()
    with errors_container:
        if e["none"]:
            ui.label(e["text"]).classes("text-positive")
        else:
            for err in e["errors"]:
                color = "text-warning" if err["status"] == "warning" else "text-negative"
                with ui.column().classes("gap-0 mb-2"):
                    ui.label(err["headline"]).classes(f"{color} font-semibold")
                    ui.label(err["detail"]).classes("text-xs text-gray-500")
                    for note in err["notes"]:
                        ui.label(note).classes("text-xs whitespace-normal")


def _refresh_pid_config():
    """The PID Config tab's two tables: the gains every drive runs (gui_pid_config_core.values)."""
    v = pid_config_core.values(shared_data, JOINTS)
    pid_table.rows = v["joints"]
    pid_table.update()
    gripper_pid_table.rows = v["gripper"]
    gripper_pid_table.update()


def _refresh_speed_override():
    """The speed override's chip, on every tab: the robot's value (gui_speed_override_core.values), orange and filled
    below 100 %. The widgets are touched only when the value changed; the slider follows the robot, so that a change
    made by a program or another page shows here too."""
    so = speed_override_core.values(shared_data)
    _override_rate_lbl.text = f"playing at {so['rate_pct']:.0f} % right now"
    if _override_btn.text == so["text"]:
        return
    _override_btn.set_text(so["text"])
    _override_btn.props(f"color={_STATUS_COLOUR[so['status']] if so['reduced'] else 'grey'}")
    _override_btn.props(remove="outline") if so["reduced"] else _override_btn.props(add="outline")
    _override_slider.set_value(so["percent"])


def _refresh_cart_step():
    """The Cartesian buttons' result line, touched only when it changed: the continuous jog's (gui_cart_jog_core:
    moving / stopped by itself and why / why not started) or the step's (gui_cart_step_core: moving / done / why
    not), by the card's switch. And the continuous jog's speed in mm/s and deg/s, which follows the Jog card's speed
    slider."""
    text = (cart_jog_core.refresh(shared_data, _cart_jog) if _cart_jog["kind"] == "continuous"
            else _cart_step["last"])
    if _cart_step_last.text != text:
        _cart_step_last.set_text(text)
    speed = cart_jog_core.speed_text(_jog, _cart_jog_limits)
    if _cart_jog_speed_lbl.text != speed:
        _cart_jog_speed_lbl.set_text(speed)


def update_tables():
    rt_diagnostics_core.tick_start(_gui_timing, time.monotonic())
    _refresh_speed_override()
    _refresh_cart_step()

    # ── RTI process liveness, the status bar and the jog buttons' blocked directions: their own refreshes ──
    _status = _refresh_status_bar()
    mode = _status["mode"]["name"]
    err_val = _status["errors"]["count"]
    safety_violation = _status["safety"]["violation"]
    _refresh_jog_blocked(mode)

    # Only refresh elements for the tab the user is actually viewing.
    # tabs.value may be None, a string, or a ui.tab object (when initialised via
    # `ui.tab_panels(tabs, value=tab_joints)`). Normalise to the tab's name string
    # so the `== 'Joints & TCP'` comparisons below actually match on first render.
    _tv = tabs.value
    if _tv is None:
        _tab = 'Joints & TCP'
    elif isinstance(_tv, str):
        _tab = _tv
    else:
        _tab = getattr(_tv, '_props', {}).get('name', 'Joints & TCP')

    # ── Joints & TCP tab ──────────────────────────────────────
    if _tab == 'Joints & TCP':
        joint_table.rows, tcp_table.rows = joint_tcp_rows(
            shared_data, JOINTS, fmt, _ang, _ang_tcp)
        joint_table.update()
        tcp_table.update()

    # ── Motor tab ─────────────────────────────────────────────
    if _tab == 'Motor':
        _refresh_motor()

    # ── Gripper tab ───────────────────────────────────────────
    if _tab == 'Gripper':
        _refresh_gripper()

    # ── RT Diagnostics tab ────────────────────────────────────
    if _tab == 'RT Diagnostics':
        _refresh_rt_diagnostics(safety_violation, err_val)

    # ── Power & CB tab ────────────────────────────────────────
    if _tab == 'Power & CB':
        _refresh_power()

    # ── I/O tab ───────────────────────────────────────────────
    if _tab == 'I/O':
        _refresh_io()

    # ── System Info tab ───────────────────────────────────────
    if _tab == 'System Info':
        _refresh_system_info()

    # ── PID Config tab ────────────────────────────────────────
    if _tab == 'PID Config':
        _refresh_pid_config()

    # ── Errors tab ────────────────────────────────────────────
    if _tab == 'Errors':
        _refresh_errors()

    # ── GUI exec time (measured after all tab updates) ────────
    rt_diagnostics_core.tick_end(_gui_timing, time.monotonic())


# ─────────────────────────────────────────────────────────────
# LIVE PLOTS  (own timer, PLOT_REFRESH_HZ — independent of the tables)
# ─────────────────────────────────────────────────────────────
def refresh_plots():
    """Sample into the Plots tab's history and update the live charts (gui_plots_core.py: the sampling, the window,
    the traces, the y range, the TCP path). Runs on its own PLOT_REFRESH_HZ timer so plot smoothness is decoupled
    from the (slower) table refresh."""
    # The real plot-loop period, for the FPS readout.
    plots_core.frame_period(_plot, time.monotonic(), _GUI_EMA_ALPHA)

    # Always sample — even when the tab is hidden — so history stays continuous; in the selected units. Then the
    # mode / error / E-stop changes, for the vertical markers.
    _tick = plots_core.sample(_plot, shared_data, _page)
    plots_core.watch_events(_plot, shared_data, _tick)

    # Only push to the browser when the Plots tab is visible and not paused.
    if _active_tab_name(tabs.value) != 'Plots':
        return
    plot_fps_label.text = plots_core.fps_text(_plot)
    if _plot["paused"]:
        return

    # Push the WHOLE windowed slice each frame via a single setOption merge.
    # We deliberately do NOT use appendData: appendData streams into a fixed
    # coordinate system, and changing xAxis min/max on the same frame forces
    # ECharts to re-render the canvas → the flicker that scaled with frame rate.
    # Replacing series.data on a merge scrolls smoothly (animation is off) and
    # keeps the browser-side series naturally bounded — no separate trim needed.
    _frame = plots_core.frame(_plot, _tick)

    # Event markLines for the carrier series: only those inside the window.
    _ml = [
        {'xAxis': t, 'lineStyle': {'color': _EVENT_COLOUR[kind], 'type': 'dashed', 'width': 1},
         'label': {'formatter': lbl, 'fontSize': 9, 'color': _EVENT_COLOUR[kind], 'rotate': 90,
                   'position': 'insideEndTop'}}
        for (t, lbl, kind) in _frame["markers"]
    ]

    for _key, _chart in _charts.items():
        if _key not in plots_core.keys_for_unit(_plot["unit"]):
            continue
        if _plot["collapsed"][_key]:
            continue   # collapsed chart is hidden — skip its push entirely
        # An overlay that is ON but carries only None (channel not transmitted) draws nothing,
        # which is indistinguishable from the overlay being off. Say so explicitly instead.
        _cmd_note_lbls[_key].text = plots_core.cmd_note(_plot, _key, _frame["on"])
        # measured (solid), commanded (dashed), target (dotted), filtered (dash-dot), one per joint each: an
        # unselected joint or a trace that is off sends an empty series (~0 bytes) instead of the full window —
        # what makes plotting fewer joints actually cut CPU/network load, not just hide them.
        _series = [{'data': _points} for _points in plots_core.chart_points(_plot, _key, _frame)]
        # carrier series [4*JOINTS] holds the event markLines
        _series.append({'data': [], 'markLine': {'symbol': 'none', 'data': _ml}})
        _ymin, _ymax = plots_core.y_range(_plot, _key, _frame)
        _chart.run_chart_method('setOption', {
            'series': _series,
            'xAxis': {'min': _frame["win_min"], 'max': _frame["win_max"]},
            'yAxis': {'min': _ymin, 'max': _ymax},
        })

    if _plot["unit"] == 'tcp':
        _on, _win_min = _frame["on"], _frame["win_min"]
        _actual_path = plots_core.path_points(_plot, _plot["data"]["pos"], _win_min) if _on["actual"] else []
        _cmd_path = plots_core.path_points(_plot, _plot["cmd"]["pos"], _win_min) if _on["cmd"] else []
        _tgt_path = plots_core.path_points(_plot, _plot["tgt"]["pos"], _win_min) if _on["tgt"] else []
        _xmin, _xmax, _ymin, _ymax = plots_core.path_bounds([_actual_path, _cmd_path, _tgt_path])
        _path_chart.run_chart_method('setOption', {
            'series': [
                {'data': _actual_path},
                {'data': _cmd_path},
                {'data': _tgt_path},
            ],
            'xAxis': {'min': _xmin, 'max': _xmax},
            'yAxis': {'min': _ymin, 'max': _ymax},
        })


# ─────────────────────────────────────────────────────────────
# AUTO REFRESH
# ─────────────────────────────────────────────────────────────
def refresh_processes():
    """1 Hz refresh of the processes / threads / core-plan card (gui_processes.py). Reads only while the System Info
    tab is active — cpu_percent() wants ~1 s between samples. (The Plots tab's "TEMP" copy of the table, a leftover of a
    tuning session that read hundreds of /proc files a second there, is gone — review G8, 2026-11-21.)"""
    if _active_tab_name(tabs.value) == 'System Info':
        refresh_process_card()


_plot_connected = [False]   # one-shot guard: connect the charts only once

async def _connect_plot_crosshair():
    """Link the 3 plot charts so the crosshair + tooltip sync across all of them
    (hover one -> a shared vertical line + each chart's own tooltip on all three
    at the same tick). Uses ECharts' native connect(): tag each instance with a
    shared `group` and connect it.

    MUST run while the Plots tab is active — ui.tab_panels only mounts the
    visible tab, so the chart DOM/instances don't exist until then. Called from
    the tab-change handler; the guard makes it a one-shot."""
    if _plot_connected[0]:
        return
    ok = await ui.run_javascript('''
        try {
            const mod = await import("nicegui-echart");
            const ec = mod.echarts || mod.default || mod;
            if (!ec || !ec.connect || !ec.getInstanceByDom) return false;
            // Find every mounted ECharts instance on the page (the Plots tab is
            // active now, so its 3 charts exist), group + connect them.
            const insts = Array.from(document.querySelectorAll("div"))
                .map(d => ec.getInstanceByDom(d)).filter(Boolean);
            if (insts.length < 2) return false;
            insts.forEach(c => { c.group = "plots"; });
            ec.connect("plots");
            return true;
        } catch (e) { return false; }
    ''', timeout=5.0)
    if ok:
        _plot_connected[0] = True


async def _on_connect():
    await asyncio.sleep(0.3)   # let the browser finish mounting Vue components
    _page_sender()             # a browser that dropped mid-jog reconnects with a fresh channel
    update_tables()


def _on_disconnect():
    """Stop a lost page's jog via the executor's per-connection cleanup.

    Its sender is page-local in NiceGUI script mode. Aborting closes only this
    page's TCP connection, and the executor stops a jog only when that connection
    sent the latest jog command. Other pages' jogs and ordinary queued programmes
    keep their own connections.
    """
    _lost_joint_jog, _lost_cart_jog = jog_core.let_go(_jog), cart_jog_core.let_go(_cart_jog)
    page_core.browser_lost(_page, _lost_joint_jog or _lost_cart_jog)


def _on_delete():
    """The page is gone for good — NiceGUI deletes a client 3 s after its browser left without coming back (a closed
    tab, a reload): retire its executor channel. Its thread and connection used to stay for the rest of the dashboard,
    one more per page load (review G6, 2026-11-21). retire() lets a move this page queued run to its end first.
    A page that never connected: its timers still wait for the browser and hold the page — woken for THIS page's
    client (G6, 2026-11-22). All of it: page_core.page_deleted."""
    page_core.page_deleted(_page, _PAGE_CLIENT)

async def _on_tab_change():
    # The Plots charts only mount when their tab is shown, so link the synced
    # crosshair the first time the user opens Plots (one-shot, guarded inside).
    if _active_tab_name(tabs.value) == 'Plots':
        await asyncio.sleep(0.25)   # let the tab's charts mount
        await _connect_plot_crosshair()


def _motion_settings_text(st):
    """The session's motion settings for the status bar (review P8): from the status the executor pushes to this
    page's connection; a dash before this page has one (it connects with its first command)."""
    return status_bar_core.motion_settings_text(page_core.motion_settings(_page, st))


def _refresh_control_state():
    """Mirror the executor's control holder into the status bar. Only touches the UI when
    something changed — a 0.5 s timer that rewrote every prop every tick would flood the
    websocket for no visible effect."""
    # page_core.refresh_control: who holds control (into _ctl_view), and control handed back once the dashboard has
    # been idle — never mid-jog (buttons AND the joystick), mid-programme or during a live RTI session, and only what
    # THIS connection actually holds. What the bar then shows: status_bar_core.control_values.
    st, changed = page_core.refresh_control(_page, shared_data,
                                           jog_active=jog_core.held(_jog) or cart_jog_core.held(_cart_jog))
    motion_settings_lbl.text = _motion_settings_text(st)
    if not changed:
        return
    control = status_bar_core.control_values(st)
    control_badge.text = control["text"]
    control_badge.props(_status_props(control["status"], tail=" outline" if control["status"] == "off" else ""))
    _take_btn.set_visibility(control["can_take"])
    _release_btn.set_visibility(control["can_release"])
    for b in _owned_btns:
        b.props(add="disable") if control["locked"] else b.props(remove="disable")
    if control["locked"]:
        _jog_card.classes(add="opacity-50")
    else:
        _jog_card.classes(remove="opacity-50")


def _drain_exec_toasts():
    """Surface command failures the background sender queued (runs in the UI context, so
    ui.notify is legal here — the sender thread cannot call it directly)."""
    for message, kind in page_core.pending_toasts(_page):
        ui.notify(message, type=kind)


tabs.on_value_change(_on_tab_change)
_PAGE_CLIENT = ui.context.client                    # this page's client (its delete hook wakes its waiters, G6)
ui.context.client.on_connect(_on_connect)
ui.context.client.on_disconnect(_on_disconnect)
ui.context.client.on_delete(_on_delete)
# The 10 Hz refresh through a guard (gui_page_lifecycle.Guarded, review G8): one failure — a missing shared-memory key —
# was a traceback ten times a second; now its first one, then a line a minute with a count.
from gui_page_lifecycle import Guarded, freeze_once  # noqa: E402
import gui_page_lifecycle as _page_lifecycle  # noqa: E402
# A full collection after pages went, on the APP's timer, registered once per process (G6, 2026-11-21: without it a
# closed page's memory was never freed); getattr: a dashboard not restarted since holds the older module. Not in script
# mode's PREFLIGHT run (the script once before the server starts, same process): a timer made then never runs, and the
# once-per-process flag set then kept every page from starting it (found on the live dashboard, 2026-11-21).
from nicegui import core as _nicegui_core  # noqa: E402
if not _nicegui_core.is_script_mode_preflight():
    getattr(_page_lifecycle, "start_collector", lambda timer: False)(app.timer)
_update_tables_guarded = Guarded(update_tables, "the tables refresh", logger)
ui.timer(TABLE_REFRESH_S, _update_tables_guarded)   # tables/status — calm, readable
ui.timer(PLOT_REFRESH_S, refresh_plots)    # plots — smooth, independent rate
ui.timer(1.0, refresh_processes)           # slow panel (System Info tab)
ui.timer(0.5, refresh_firmware_tab)        # park verdict + mode badge (Firmware tab)
ui.timer(0.3, _drain_exec_toasts)          # command failures from the sender thread
ui.timer(0.5, _refresh_control_state)       # who holds control (status bar, greyed controls)
# Homing's question (2026-11-16, user: "pause and ask"): a joint homed off its usual spot -> a dialog on every page.
# Built in a try like the tab builders (review G8): a failure must not take the whole page down.
try:
    from gui_homing_question import add_homing_question  # noqa: E402
    ui.timer(0.5, add_homing_question(shared_data, JOINTS, _exec))
except Exception:
    logger.exception("homing question dialog unavailable")
# Memory and disk move, but slowly — 5 s is plenty, and it keeps the shared strings fresh for any
# other consumer too. Platform/CPU/disk-device are published once at startup (they cannot change
# without a reboot). Both calls are cheap: one virtual_memory() and one statvfs.
def _publish_slow_system_info():
    system_info_core.publish_slow(shared_data)


ui.timer(system_info_core.PUBLISH_SLOW_S, _publish_slow_system_info)

# Populate rows/labels synchronously so the very first page render already
# contains data — otherwise the default Joints & TCP tab shows as empty until
# the first websocket tick or a tab switch. Guarded: a failure here must not fail the page load.
_update_tables_guarded()

# Move everything allocated so far (libraries, UI tree, charts, config, shared-memory wrappers) into the GC's
# permanent generation so it never re-scans them — ONCE per dashboard process (gui_page_lifecycle.freeze_once,
# review G6, 2026-11-21): at every page load it pinned every page for good (frozen objects are never collected).
freeze_once()

ui.run(reload=False, port=8081)
