#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
command_executor.py — EXEC-mode command hub.

Rewritten 2026-07-01 for EXEC mode (see TODO/exec_mode_implementation_checklist.md,
executive_mode_plan.md). The previous version (a blocking, one-command-at-a-time string
forwarder) is preserved at legacy/command_executor_pre_exec_rewrite.py.

Responsibilities:
  - TCP server (port 29000) speaking newline-delimited JSON: {"id","cmd","args"}.
  - Immediate commands served locally: data queries from shared memory; robot-control /
    mode commands forwarded to RTI on ZMQ_CMD_SOCKET in RTI's existing wire format.
  - Queued motion commands (`move_joints`/`move_linear`/`delay`) → in-process motion queue →
    TrajectoryPlanner thread → ZMQ trajectory batches to RTI's ExecHandler.
  - Checkpoint listener: RTI (and the planner, on errors) push completion/error status on
    ZMQ_EXEC_STATUS_SOCKET; we route each back to the TCP client that owns the command id.
  - Async by default: queued commands get {"status":"queued"} immediately; {"status":
    "complete"} follows when RTI finishes the motion.

Not on this path: the live GUI and Supervisor talk directly to RTI over ZMQ_CMD_SOCKET;
they do not go through this process. The executor↔RTI wire format is unchanged.

License: GNU General Public License v3.0
Contact: petar@source-robotics.com
"""

import collections
import ipaddress
import json
import logging
logger = logging.getLogger("exec")  # docs/logging.md "Logger names"
log_control = logging.getLogger("exec.control")  # docs/logging.md "Logger names"
log_forward = logging.getLogger("exec.forward")  # docs/logging.md "Logger names"
log_status = logging.getLogger("exec.status")  # docs/logging.md "Logger names"
log_stop = logging.getLogger("exec.stop")  # docs/logging.md "Logger names"
log_tcp = logging.getLogger("exec.tcp")  # docs/logging.md "Logger names"
import math
import socket
import struct
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
import itertools
import threading
import time
from queue import Queue, Full
from xml.etree.ElementTree import ParseError as _XMLParseError  # nosec B405 — only the exception type (reload_zones catches it); nothing is parsed here

import numpy as np
import zmq

from project_paths import HIGH_LEVEL_LOG, SYSTEM_XML, ROBOTS_DIR, GRIPPERS_DIR, CELLS_DIR, DATA_RECIPE_DIR, FILTER_CONFIG_PATH, PROJECT_ROOT, TEMP_DATA_DIR
from utility.code_version import describe as describe_code
from utility.config_write import edit_lock, write_atomic, write_backup   # review D10 / G6
from data.shared_memory_index import (
    ISOLATED_INPUT_1, ISOLATED_INPUT_2, ISOLATED_INPUT_3,
    ISOLATED_OUTPUT_1, ISOLATED_OUTPUT_2, ISOLATED_OUTPUT_3,
    BUTTON1, BUTTON2,
)
from utility.logger_setup import setup_logging
from utility.process_utils import setup_process
from utility.RTI_utils import generate_short_id
from config.networking import (
    TELEMETRY_PORT,
    TELEMETRY_TCP_PORT,
    ZMQ_CMD_SOCKET,
    ZMQ_EXEC_STATUS_SOCKET,
    parse_telemetry_destination,
)
import config.xml_parser as read_XML2
from config.xml_parser.system import STOP_KINDS, stop_kind_percent
from communication.protocol import (IMMEDIATE, POSE_COMMANDS, QUEUED, RENUMBERED_COMMANDS, kind_of, validate, is_owned,
                                    canonical_command)
from motion.trajectory_planner import TrajectoryPlanner
from motion.cartesian_paths import pose_from_xyz_rpy
from utility.kinematics_backend import POSE_CONVENTION, pose_angles
from motion.reachability import find_reachable_clear, make_starts
from utility.zones import reach_reply, zones_summary
from utility.filter_config import build_filter_banks, parse_filter_config
from utility import pd_gains
from utility.payload import check_payload
from utility.haptic_walls import (damping_ratio_window, effective_inertia_range, joint_drive_torque,
                                  make_effective_inertia, resolve_joint_walls, wall_dynamics_limits, walls_public)
from motion.exec_commands import (
    DEFAULT_PROFILE, MotionOptions, QueuedCommand, blend_problem, normalize_profile_name, normalize_ik_solver_name,
    profile_option_problem, option_notes,
)
from motion.ik_config import DEFAULT_FK_JACOBIAN_BACKEND
from robotics.cart_jog_path import AXES as JOG_AXES, FRAMES as JOG_FRAMES    # jog_cartesian's axis and frame names
from utility.activity_log import get_exec_activity_logger, log_activity, note_origin, origin_of
from utility.error_catalog import entry as catalog_entry
from utility.health import assess as assess_health
from utility.hardware_report import snapshot as hardware_snapshot
from hardware import firmware_support
from utility.versions import PROTOCOLS, report as versions_report, runtime_version
from utility.sim_mode import can_interface as sim_can_interface
from hardware.can_health import read_can_link_stats
from utility.incident_dump import CAPTURE_MAX_S, CAPTURE_MIN_S, safe_capture_name
from utility.trace_ring import recorder_alive
from utility.logger_setup import apply_log_level

# ========================================================================== #
# Setup
# ========================================================================== #
DEBUG = True
setup_logging(str(HIGH_LEVEL_LOG), log_to_console=DEBUG)
from config.cpu_cores import GENERAL_CPU_CORES  # noqa: E402
setup_process(core=GENERAL_CPU_CORES, rt=False)  # HIGH_LEVEL: the general cores, normal scheduling — off the CAN
                                                 # core since 2026-10-12 (a planning burst must not stall CAN)

# Activity log — separate mechanism from the above (see TODO/activity_log_design.md).
_exec_activity_logger = get_exec_activity_logger()


def _fmt_command(name, args):
    """Raw, untouched command call text for the activity log's `command` field."""
    return f"{name}({', '.join(map(str, args))})" if args else str(name)


def _log_exec_reject(cid, code, message=None, command=None):
    log_activity(_exec_activity_logger, "EXEC", "warning", code, id=cid, command=command, message=message)

TCP_PORT = 29000
# Which hosts may open a TCP command session on port 29000. This is the ONLY thing this set
# gates — RTI's UDP state stream is unicast to whatever address the PC's TCP socket reports
# (RTIClient.connect -> robot.local_ip()), so the return path follows the real connection and
# needs no entry here. A rejected connection logs its source IP, so a wrong entry names its
# own fix rather than failing silently.
#
# DO NOT COMMIT YOUR OWN MACHINE'S ADDRESS HERE. This is an access-control list in a public
# repository: every entry tells anyone already on the network which source IPs are trusted,
# which is exactly what they would need to spoof. Add your control PC locally and keep it out
# of git — e.g. `git update-index --skip-worktree command_executor.py` while you work, or set
# it from the environment:
#
#     RCB_ALLOWED_IPS=192.168.0.42 python3 command_executor.py
import os as _os

ALLOWED_IPS = {
    "192.168.0.179",
    "192.168.1.101",
    "127.0.0.1",
}
# Extra hosts for this machine only, comma-separated. Additive on purpose: it can widen the
# allowlist for a test session without a source edit that might get committed by accident.
ALLOWED_IPS |= {ip.strip() for ip in _os.environ.get("RCB_ALLOWED_IPS", "").split(",")
                if ip.strip()}

# RCB_ALLOWED_IPS="*" turns the IP check OFF: any machine that can reach port 29000 may
# connect. This is what industrial arms commonly do — they do not authenticate a control
# client, and their protocols typically have no rejection status for an unauthorized
# caller. They rely on network isolation plus EXCLUSIVE CONTROL OWNERSHIP, and
# the second half is the one that actually prevents two parties fighting over the arm.
#
# Reachable only through the environment, deliberately never as a value in this file: an
# allowlist that ships wide open is one bad merge from being everyone else's default, and
# this file is tracked in a public repo.
ALLOW_ANY_IP = "*" in ALLOWED_IPS
ALLOWED_IPS.discard("*")
STATUS_POLL_HZ = 50.0   # how often the watcher checks shared memory (pushes only on change)
EXEC_HEARTBEAT_HZ = 50.0  # liveness counter rate for RTI's EXEC-link watchdog (Phase 5)

MOTION_QUEUE_MAXSIZE = 256       # plan §12 decision 8 — reject rather than grow unbounded

motion_queue = Queue(maxsize=MOTION_QUEUE_MAXSIZE)   # motion commands → planner

# Digital IO — pin 1-3 (client-facing, 1-indexed) -> shared-memory gpio_states index.
# RTI reads/writes these every tick (write_all_outputs / update_gpio) regardless of
# mode; the executor only touches shared memory, never GPIO/lgpio directly.
_DIGITAL_OUTPUT_PINS = {1: ISOLATED_OUTPUT_1, 2: ISOLATED_OUTPUT_2, 3: ISOLATED_OUTPUT_3}
_DIGITAL_INPUT_PINS  = {1: ISOLATED_INPUT_1,  2: ISOLATED_INPUT_2,  3: ISOLATED_INPUT_3}

_COMPLETION_POLICY_NAMES = ("commanded", "settled", "strict")
_COMPLETION_POLICY_SET = set(_COMPLETION_POLICY_NAMES)

_motion_defaults = MotionOptions(
    profile=DEFAULT_PROFILE,
    speed=100.0,
    blend=0.0,
    blend_mode="exact_velocity",
    ik_solver="pinocchio",
    completion_policy="settled",
)
_defaults_lock = threading.Lock()
# The session settings the executor starts with (review P8, 2026-11-22): set_joint_speed / set_blending / set_profile /
# set_ik_solver / set_completion_policy are robot-wide and outlived the program that set them, shown nowhere, and reset
# only by an executor restart (a gripper swap does one) — a program tried at 10 % ran at 100 % after a swap. Now they go
# back to these whenever control passes to a different client or is released (the user: "a"), and get_motion_settings()
# and the status show them.
_MOTION_START = _motion_defaults
_settings_owner = None          # the connection whose session settings are in force (under _owner_lock)
_seq_lock = threading.Lock()
_next_seq = 1

# ========================================================================== #
# Robot config + shared memory (planner limits, immediate-command reads)
# ========================================================================== #
# Load the robot config first (carries the joint count), then attach shared memory.
_sys = read_XML2.load_system_config(SYSTEM_XML, ROBOTS_DIR)
cfg = read_XML2.load_full_robot_config(
    str(_sys['robot_xml_path']), grippers_dir=GRIPPERS_DIR,
    active_gripper=_sys['active_gripper'])
JOINT_NUM = int(cfg['joint_num'])
_can_gripper_raw = cfg.get('gripper_CAN_gripper', 0)          # as RTI reads it (NaN = none)
_HAS_CAN_GRIPPER = not (isinstance(_can_gripper_raw, float) and np.isnan(_can_gripper_raw)) and int(_can_gripper_raw) == 1
TICK_S = float(cfg['delta_t'])        # RTI's tick (s), published in the status (tick_s)
# Safety zones of the active cell (config/cells/<active_cell>.xml; utility/zones.py). A bad cell file
# RAISES here: running without the zones the operator configured would be silently disarming them.
_GRIPPER_XML = GRIPPERS_DIR / f"{_sys['active_gripper']}.xml"
try:
    _zone_setup = read_XML2.load_zone_setup(SYSTEM_XML, CELLS_DIR, _GRIPPER_XML)
except (ValueError, FileNotFoundError) as _e:
    logger.critical(f"safety zones: {_e} — fix the cell file (or empty <active_cell>), then restart")
    raise
# Velocity and acceleration come from the ROBOT XML — <exec_limits> per joint, which is EXEC's
# own share of the hardware ceiling in <joint_*_limit>.
#
# Two corrections live in these two lines, in order:
#
# 1. Acceleration used to be recomputed here as `MAX_VEL / 0.5`, from before the XML carried an
#    acceleration limit at all. Once that field existed there were two independent sources for
#    one number: RTI read the XML, EXEC recomputed, and they matched only because the XML values
#    had been DERIVED with this same formula. Lowering the XML limit to soften the arm would
#    have softened RTI and silently done nothing to EXEC — the mode actually in use.
#
# 2. Reading the shared <joint_*_limit> then made the opposite mistake: on 2026-08-06 the
#    ceiling was opened up to tune the RTI limiter, and every queued EXEC move silently became
#    ~3.3x punchier as a side effect. <exec_limits> holds EXEC's pre-liberal values, so the mode
#    being TUNED and the mode being USED no longer move together.
#
# Still correct for a robot XML with no <exec_limits>: xml_parser falls back to the ceiling,
# which is exactly what this read before. See test_rti_mode.py sections 44 and 48.
MAX_VEL   = np.asarray(cfg['exec_velocity_limit'], dtype=np.float64)[:JOINT_NUM]
MAX_ACCEL = np.asarray(cfg['exec_acceleration_limit'], dtype=np.float64)[:JOINT_NUM]
# Jerk closes the last instance of the same pattern: motion/planner_pipeline.py computed it as
# `acceleration * RUCKIG_JERK_FACTOR` in consumer code, so EXEC ran at 28.8 rad/s^3 on joint 0
# while the robot XML declared 16000 and nothing pointed at the disagreement. Now stated in
# <exec_limits><jerk>. Read only by profile='ruckig' and ruckig_corner blending — no other
# profile bounds jerk (trapezoid/toppra STEP acceleration; quintic/s_curve have a fixed shape).
MAX_JERK  = np.asarray(cfg['exec_jerk_limit'], dtype=np.float64)[:JOINT_NUM]


_self_collision_model = None      # set by _build_robot_model() when <self_collision> is enabled


def _build_self_collision(robot):
    """A SelfCollisionModel of the arm + the active gripper on `robot`'s DH chain (its OWN Pinocchio model and data:
    one per thread that uses it). Raises when the geometry files cannot be loaded."""
    from utility.self_collision import SelfCollisionModel, load_geometry
    rg, tg = load_geometry(ROBOTS_DIR, GRIPPERS_DIR, cfg)
    return SelfCollisionModel(robot, rg, tg, _sys["self_collision"],
                              cfg["self_collision"]["pairs"] + cfg["gripper_collision"]["pairs"])


def _build_robot_model():
    global _self_collision_model
    try:
        from utility.robot_factory import create_robot
        from utility.pinocchio_attach import attach_pinocchio
        robot = create_robot(_sys["active_robot"], gripper_name=cfg.get("gripper_name", ""))
    except Exception:
        logger.exception(
            "could not construct planner robot model; move_pose will be unavailable")
        return None

    try:
        attach_pinocchio(robot)
        logger.info("Pinocchio helpers attached to planner robot model")
        # Self-collision (TODO/self_collision_plan.md): the convex pieces of the arm + the active gripper, checked on every
        # planned path. ENABLED and unloadable = an error at start (the cell-file rule), never a silent "no check".
        _self_collision_model = None
        if _sys["self_collision"]["enabled"]:
            try:
                _self_collision_model = _build_self_collision(robot)
            except Exception as _e:
                logger.critical(f"self-collision: {_e} — fix the geometry files named in the robot / gripper XML, "
                                 f"or set <self_collision><enabled>0</enabled>, then restart")
                raise SystemExit(2)
    except Exception:
        logger.exception(
            "Pinocchio attach failed for planner robot model; "
            "move_pose with ik_solver='pinocchio' will be unavailable")
    return robot


ROBOT_MODEL = None

from data import shared_data
shared_data.setup(joints=JOINT_NUM)

# ========================================================================== #
# Shared state (thread-safe helpers)
# ========================================================================== #
_planner = None                 # TrajectoryPlanner, set in main()

active_clients = {}             # conn -> conn (a set; keyed by CONNECTION, not IP)
_clients_lock = threading.Lock()

# ====================================================================================== #
# Control ownership — TODO/control_arbitration_plan.md §4
#
# Industrial arms commonly refuse a second control client or allow one control connection, and
# authenticate nobody. What they enforce is EXCLUSIVITY, and that is the half that
# actually stops two parties fighting over an arm — which is why this matters more once the
# IP allowlist is off.
#
# Identity is the TCP CONNECTION, not the IP: two operators behind one NAT, or two scripts
# on one workstation, are different clients and must be told apart. (`active_clients` was
# keyed by IP and is now keyed by connection for the same reason.)
#
# THE RULE, non-negotiable: lock the queue, never lock the stop. See protocol.ALWAYS_OPEN.
# ====================================================================================== #
CONTROL_IDLE_TIMEOUT_S = 30.0   # released after this long with no owned command AND an
                                 # empty queue. Without it the dashboard — which holds a
                                 # persistent connection — would own the robot forever after
                                 # one button press, and every PC would have to force-take.
_owner_lock = threading.Lock()
# A change of control and the reset of the session settings after it are ONE step (review G1, 2026-12-20): the reset
# runs outside _owner_lock (it sends to RTI, and PD's way back waits for RTI's answers), and a new holder's claim — with
# the setting it sent right after — could land in between: the old holder's reset then undid the new holder's setting.
# Every claim and release holds this through its reset. Lock order: this first, then _owner_lock / _defaults_lock /
# _pd_lock / _rti_send_lock. stop / disable claim nothing (ALWAYS_OPEN): they never wait for it.
_session_lock = threading.RLock()
# A takeover also waits for the old holder's command that is being carried out (2026-12-20, what G1 left): it passed the
# ownership gate before the takeover, and its setting reached RTI after the reset — in force for the new holder. The gate
# counts it in under _owner_lock, so a takeover either sees it here or it is refused. Bounded: a longer one (a gripper
# change) is not waited out, and one that waits for _session_lock itself cannot lock the two up.
TAKEOVER_WAIT_S = 1.5            # longer than an answer from RTI takes at most (RTI_ANSWER_TIMEOUT_S)
_owner_done = threading.Condition(_owner_lock)
_owned_running: dict = {}       # connection -> its owned commands being carried out (under _owner_lock)
_owner_conn = None              # the owning connection object, or None
_owner_label = None             # "ip:port", for humans and for the refusal message
_owner_since = 0.0
_owner_last = 0.0               # last owned command from the holder
# Both on time.monotonic() (review D11, 2026-11-20): on the wall clock an NTP step expired the holder at once (a step
# forward) or kept a silent holder for the length of the step (a step back).


def _client_label(conn):
    """The connection's IDENTITY ("ip:port") — what control ownership compares. Unique per connection."""
    try:
        ip, port = conn.getpeername()[:2]
        return f"{ip}:{port}"
    except OSError:
        return "unknown"


# The name each client gives itself (2026-10-15): the robotclient sends "client" with every message — "dashboard",
# "blocks", "pick_place.py on lab-pc". A client that sends none (an older robotclient, a raw socket) stays "ip:port".
_client_names: dict[object, str] = {}   # connection -> the name it gave

# Each connection's robotclient version and command protocol, as it sends them with every message (2026-10-21,
# versioning V3): (version, protocol), None for a client that sends none (an older robotclient, a raw socket).
# Logged once per connection; get_versions lists the connected clients with them.
_client_versions: dict[object, tuple] = {}


def _note_client_version(conn, msg):
    """Record a message's client version + protocol for its connection; log the first sighting (and a change), with a
    WARNING when the client speaks another command protocol than this executor (its own connect check refuses that
    unless the script allowed it)."""
    if "client_version" not in msg and "protocol" not in msg:
        return
    seen = (str(msg.get("client_version"))[:20], msg.get("protocol"))
    if _client_versions.get(conn) == seen:
        return
    _client_versions[conn] = seen
    if seen[1] != PROTOCOLS["commands"]:
        log_tcp.warning(f"client {_client_origin(conn)}: robotclient {seen[0]} speaks command protocol {seen[1]}, "
                        f"this executor {PROTOCOLS['commands']} (runtime {RUNTIME_VERSION})")
    else:
        log_tcp.info(f"client {_client_origin(conn)}: robotclient {seen[0]}, command protocol {seen[1]}")


def _connected_clients():
    """[{client, version, protocol}] of every connected client, for get_versions (versioning V3)."""
    with _clients_lock:
        conns = list(active_clients.values())
    out = []
    for conn in conns:
        version, protocol = _client_versions.get(conn, (None, None))
        out.append({"client": _client_origin(conn), "version": version, "protocol": protocol})
    return out


def _client_origin(conn):
    """Who a connection is, for people: "dashboard (127.0.0.1)", "pick_place.py on lab-pc (192.168.0.50)", or
    "192.168.0.50:51234" for a client without a name. The activity log's `origin`."""
    name = _client_names.get(conn)
    if not name:
        return _client_label(conn)
    try:
        return f"{name} ({conn.getpeername()[0]})"
    except OSError:
        return name


# rti['rti_substate'] (motion/rti_handler.py SUBSTATE_CODE): 0 unpaired, 1 connected, 2 control_active,
# 3 stopping_clean, 4 stopping_error. 2 and up means a PC is DRIVING the arm right now.
_RTI_DRIVING_MIN = 2.0
_RTI_MODES = ("RTI", "SOFT_RTI")


def _rti_driving():
    """True while a PC holds an RTI/SOFT_RTI control session (or it is winding down).

    THE MODE CHECK IS ESSENTIAL. `rti_substate` is published by the RTI handler ONLY while it is
    stepping, so after a link-loss stop — the robot leaves RTI for ACTIVE_ERROR — shared memory
    keeps the last value it wrote: 4 (stopping_error), for minutes, until the next RTI session.
    The first version of this rule read that stale 4 as "still driving": the executor never
    expired the dashboard's ownership, and every script after a link loss was refused
    CONTROL_HELD (found 2026-09-30 by the loss test that caused it). Sub-state only means
    something while the robot is IN an RTI mode.

    An RTI session streams setpoints over UDP/TCP, OUTSIDE this executor: for its whole length the
    executor sees no owned command at all, so the idle rule below would expire the holder in the
    middle of a stream. Then anyone could claim, and `set_mode` / `enter_exec_mode` would pull the
    mode out from under the live stream; the streamer's own cleanup (`enter_idle_mode`) would be
    refused CONTROL_HELD. Never raises: if shared memory cannot be read, fall back to the timer.
    """
    try:
        if shared_data.robot_mode.get() not in _RTI_MODES:
            return False
        return float(shared_data.rti["rti_substate"][0]) >= _RTI_DRIVING_MIN
    except Exception:
        return False


def _owner_stale_locked():
    """Has the holder gone idle? Call with _owner_lock held."""
    if _owner_conn is None:
        return False
    # A non-empty queue means the holder is still mid-programme even if it has not spoken
    # for a while — never time out underneath a running sequence. Same for a live RTI session,
    # and (review C2, 2026-11-20) while the holder's moves still run: the planner empties the
    # queue within milliseconds, so the queue alone let control expire 30 s into a long program
    # and another client take it with no force and no button.
    if not motion_queue.empty() or _rti_driving() or _has_moves(_owner_conn):
        return False
    return (time.monotonic() - _owner_last) > CONTROL_IDLE_TIMEOUT_S


def control_holder():
    """Label of the current holder, or None. Resolves an expired claim as it reads."""
    with _owner_lock:
        if _owner_conn is None or _owner_stale_locked():
            return None
        return _owner_label


def _motion_settings(opts=None) -> dict:
    """The session motion settings a program can read (review P8, 2026-11-22): speed % and blend % (set_joint_speed,
    set_blending), the profile, the IK solver, the completion policy — and how the drives follow a program, as RTI has
    it (set_exec_control_mode, 2026-12-16)."""
    o = _get_motion_defaults() if opts is None else opts
    return {"speed": float(o.speed), "blend": float(o.blend), "profile": o.profile, "ik_solver": o.ik_solver,
            "completion_policy": o.completion_policy, "control_mode": "pd" if _exec_in_pd() else "pid"}


# ---- PD control in programs and the joints' stiffness (2026-12-16, TODO/pd_mode_plan.md section 7) ------------------
# set_exec_control_mode and set_joint_stiffness are a program's settings, like the ones above: once control passes to
# another client or is released, programs run in PID again and the joints a program made softer or stiffer get the robot
# XML's gains back. Not while a program or a PC still drives the arm (a forced takeover leaves the old one running):
# then as soon as it has ended, status_watcher asks again (_pd_settings_back).
_pd_lock = threading.RLock()            # taken before the abort gate, never inside it
_soft_joints: set = set()               # joints (from 0) whose gains set_joint_stiffness changed
_pd_back: dict = {"mode": False, "joints": set(), "why": "", "next": 0.0}    # what still has to go back
PD_BACK_RETRY_S = 0.5


def _exec_in_pd() -> bool:
    return int(shared_data.rti['exec_control_mode'][0]) == 1


def _program_runs() -> bool:
    """A queued command is not finished, or RTI still plays, settles, holds a pause or brakes (the commands of a stopped
    or failed program are forgotten here before the arm is at rest)."""
    with _pending_lock:
        if pending_client:
            return True
    return any(float(shared_data.rti[k][0]) > 0.0
               for k in ("exec_samples_remaining", "exec_settling", "exec_paused", "exec_stopping"))


def _set_exec_control(mode, cid):
    """Programs in "pid" or "pd": None = taken, else {"code", "message"}. Not while a program runs, and no move is queued
    meanwhile (the abort gate). PD -> PID holds the arm where it IS, off the last target by what friction left: the next
    move must start there, not at the planner's last end point."""
    if (mode == "pd") == _exec_in_pd():
        return None
    with _abort_gate():
        if _program_runs():
            return {"code": "REJECTED", "message": "set_exec_control_mode: a program is running or paused. Change it once "
                                                   "its moves are done (wait_idle()) or stopped"}
        refusal = ask_rti(f"exec_control_mode:{mode}", cid)
        if refusal is None and mode == "pid" and _planner is not None:
            _planner.note_exec_exit()
    return refusal


def _exec_start_joints():
    """Where a move starts when the planner has no end point of its own (rad): the measured pose — in PD the commanded
    one, the pose EXEC holds: the measured one is off it by what friction leaves, and a move from there would be refused
    as a jump (EXEC_DISCONTINUITY) or creep."""
    held = _exec_in_pd() and shared_data.robot_mode.get() == "EXEC"
    return shared_data.joint['joint_position_commanded' if held else 'joint_position'][:JOINT_NUM]


# The stiffness and damping a joint has by default: the robot XML's <KP> / <KD>, kept up to date when they are saved.
_pd_default = {k: [math.nan if v is None else float(v) for v in cfg[k][:JOINT_NUM]] for k in ("motor_KP", "motor_KD")}


def _pd_settings_back(why=None):
    """The control mode and the stiffness of the program that had control, back to the start values: now, or when nothing
    drives the arm any more. `why`: control has passed on; None: status_watcher's check."""
    with _pd_lock:
        if why is not None:
            _pd_back["mode"] = _pd_back["mode"] or _exec_in_pd()
            _pd_back["joints"] |= _soft_joints
            _soft_joints.clear()
            _pd_back["why"], _pd_back["next"] = why, 0.0
        if not (_pd_back["mode"] or _pd_back["joints"]) or time.monotonic() < _pd_back["next"]:
            return
        if (_program_runs() or _rti_driving() or not _rti_alive() or _pid_gains_busy() is not None
                or shared_data.robot_mode.get() == "FLASHING"):
            return
        _pd_back["next"] = time.monotonic() + PD_BACK_RETRY_S
        if _pd_back["mode"]:                       # PID first: the softened joints still rest where they are then
            if _set_exec_control("pid", None) is not None:
                return
            _pd_back["mode"] = False
            log_control.info("programs run in PID control again (%s)", _pd_back["why"])
        for i in sorted(_pd_back["joints"]):
            if ask_rti({"msg": "set_pid_gains", "joint": i, "KP": _pd_default["motor_KP"][i],
                        "KD": _pd_default["motor_KD"][i]}, None) is not None:
                return
            _pd_back["joints"].discard(i)
            log_control.info("J%d has its default stiffness again (%s)", i + 1, _pd_back["why"])


def _pd_back_before_a_move():
    """The settings of the program before may still wait for its stop to end (its client disconnected mid-move): a move
    queued now would run with them, and they would wait for this whole program. So wait for the stop, at most as long as
    a stop takes. An old program that still PLAYS (a forced takeover without a stop()) is not waited for."""
    if not (_pd_back["mode"] or _pd_back["joints"]):
        return
    _pd_back["next"] = 0.0
    end = time.monotonic() + STOP_CONFIRM_MAX_S
    while True:
        _pd_settings_back()
        if (not (_pd_back["mode"] or _pd_back["joints"]) or not float(shared_data.rti["exec_stopping"][0]) > 0.0
                or time.monotonic() > end):
            return
        time.sleep(0.02)


def _handle_set_exec_control_mode(args, cid, conn):
    """set_exec_control_mode pid | pd — how the drives follow programs (EXEC), until control passes on. Refused while a
    program runs or is paused, and "pd" while gravity compensation is off (RTI)."""
    command = _fmt_command("set_exec_control_mode", args)
    try:
        if len(args) != 1:
            raise ValueError(f"one of {', '.join(_JOG_CONTROL_MODES)}")
        mode = _arg_jog_control_mode(args[0])
    except ValueError as e:
        return _bad_args(cid, conn, command, f"set_exec_control_mode: {list(args)} — expected {e}")
    with _pd_lock:
        refusal = _set_exec_control(mode, cid)
        if refusal is None:
            _pd_back["mode"] = False
    _reply_answer(conn, cid, command, refusal)


def _pd_facts():
    """utility/pd_gains.facts of this robot, with the default gains as saved last and the torque constants RTI converts
    with (each drive's own): a stiffness in Nm/rad is that on THIS arm."""
    return pd_gains.facts({**cfg, **_pd_default}, JOINT_NUM, motor_kt=shared_data.motor["motor_Kt"])


def _handle_set_joint_stiffness(args, cid, conn):
    """set_joint_stiffness joint stiffness [damping] — one joint's PD gains in Nm/rad and Nm s/rad, until control passes
    on; no stiffness: its default's. Answers with both as set. The raw numbers: set_pid_gains KP / KD."""
    command = _fmt_command("set_joint_stiffness", args)
    k, d = (list(args) + [None, None])[1:3]
    busy = _pid_gains_busy()
    why = None if busy is None else f"not while {busy} runs — it sends the joint's whole drive configuration"
    try:
        f = _pd_facts()
    except ValueError as e:
        f, why = {}, str(e)
    if why is not None:
        _log_exec_reject(cid, "REJECTED", f"set_joint_stiffness: {why}", command=command)
        return reply(conn, {"id": cid, "status": "error", "code": "REJECTED", "message": f"set_joint_stiffness: {why}"})
    try:
        if not 1 <= len(args) <= 3:
            raise ValueError("a joint, its stiffness (Nm/rad) and, if wanted, its damping (Nm s/rad)")
        i = _arg_joint_number(args[0])
        if k is None and d is not None:
            raise ValueError("a damping comes with a stiffness")
        if any(isinstance(v, (bool, str)) for v in (k, d)):
            raise ValueError("numbers")
        if k is None:
            stiffness, damping = float(f["k"][i]), float(f["d"][i])
            kp, kd = _pd_default["motor_KP"][i], _pd_default["motor_KD"][i]
        else:
            stiffness, damping = pd_gains.checked(f, i, float(k), None if d is None else float(d))
            kp, kd = pd_gains.drive_gains(f, i, stiffness, damping)
    except (TypeError, ValueError) as e:
        return _bad_args(cid, conn, command, f"set_joint_stiffness: {list(args)} — expected {e}")
    with _pd_lock:
        refusal = ask_rti({"msg": "set_pid_gains", "joint": i, "KP": kp, "KD": kd}, cid)
        if refusal is None:
            _pd_back["joints"].discard(i)
            (_soft_joints.discard if k is None else _soft_joints.add)(i)
    _reply_answer(conn, cid, command, refusal, {"stiffness": round(stiffness, 4), "damping": round(damping, 4)})


def _reset_motion_settings(why):
    """Back to the settings the executor starts with — the planner's speed / blend, and RTI's completion policy when it
    differs. Called outside _owner_lock (it sends to RTI)."""
    global _motion_defaults
    with _defaults_lock:
        old = _motion_defaults
        _motion_defaults = _MOTION_START
    if _planner is not None:        # None until main() builds it (and in the nets that drive the executor without it)
        _planner.set_speed(_MOTION_START.speed)
        _planner.set_blend(_MOTION_START.blend)
    if old.completion_policy != _MOTION_START.completion_policy:
        send_to_rti(f"exec_completion_policy:{_MOTION_START.completion_policy}", None, "TCP")
    _pd_settings_back(why)
    if _motion_settings(old) != _motion_settings(_MOTION_START):
        log_control.info("session motion settings back to the start values (%s): %s", why, _motion_settings())


def _handle_get_motion_settings(args, cid, conn):
    """get_motion_settings — the session's speed, blend, profile, IK solver, completion policy and control mode (review
    P8, 2026-11-22). Open to every client; moves nothing."""
    reply(conn, {"id": cid, "status": "ok", "data": _motion_settings()})


def _handle_get_named_poses(args, cid, conn):
    """get_named_poses — the robot's named poses, {name: [deg, one per joint]} in robotics/named_poses.ORDER (standby,
    park, dh_reference, master, then any other <pose>), from the robot XML read at start (2026-11-30). Open to every
    client; moves nothing. move_to_named_pose() is the client's: this table + move_joints."""
    from robotics.named_poses import named_poses_deg
    reply(conn, {"id": cid, "status": "ok", "data": named_poses_deg(cfg)})


def _owned_command_done(conn):
    """One owned command of `conn` is over (dispatch: it was counted in by _claim_control(running=True))."""
    with _owner_done:
        left = _owned_running.get(conn, 0) - 1
        if left > 0:
            _owned_running[conn] = left
        else:
            _owned_running.pop(conn, None)
        _owner_done.notify_all()


def _claim_control(conn, force=False, running=False):
    """Take or refresh ownership. Returns (ok, message_if_refused). A client that loses control here (a forced or an
    idle takeover) has its collision-detection change undone (2026-10-24), outside the owner lock: that sends to RTI.
    Under _session_lock (review G1): a release's reset in progress is waited for, and this claim's own reset is over
    before the next claim — the new holder's first setting comes after it.
    `running`: the claim is an owned command's own; it counts as being carried out until _owned_command_done(conn)."""
    global _owner_conn, _owner_label, _owner_since, _owner_last, _settings_owner
    with _session_lock:
        lost = None
        reset = False
        with _owner_lock:
            if _owner_conn is not None and _owner_conn is not conn:
                if not force and not _owner_stale_locked():
                    held = time.monotonic() - _owner_since
                    return False, (f"control is held by {_client_origin(_owner_conn)} (for {held:.0f}s). "
                                   f"It frees automatically after "
                                   f"{CONTROL_IDLE_TIMEOUT_S:.0f}s idle, or call "
                                   f"take_control(force=True) to take it now.")
                log_control.warning("%s TOOK control from %s (%s)", _client_origin(conn),
                                    _client_origin(_owner_conn), "forced" if force else "previous holder idle")
                lost = _owner_conn
            if _owner_conn is not conn:
                _owner_conn = conn
                _owner_label = _client_label(conn)
                _owner_since = time.monotonic()
                log_control.info("control acquired by %s", _client_origin(conn))
                # another client's session settings stop here (review P8); the same client taking control again
                # keeps its
                reset = _settings_owner is not None and _settings_owner is not conn
                _settings_owner = conn
            _owner_last = time.monotonic()
            if running:
                _owned_running[conn] = _owned_running.get(conn, 0) + 1
            if lost is not None and not _owner_done.wait_for(lambda: lost not in _owned_running, TAKEOVER_WAIT_S):
                log_control.warning("a command of %s was still being carried out %.1f s after the takeover: what it sets "
                                    "may come after the reset", _client_origin(lost), TAKEOVER_WAIT_S)
        _restore_collision(lost, "control taken over")
        if reset:                                   # outside the owner lock: it may send to RTI
            _reset_motion_settings(f"control passed to {_client_origin(conn)}")
        return True, None


# --- Physical confirmation for a FORCED takeover (arbitration plan 4.4) -----------------
FORCE_CONFIRM_TIMEOUT_S = 20.0   # a typical physical-access window
_FORCE_POLL_S = 0.05


# Which box button does what. Matches render.confirm_view's existing convention — B2
# confirms, B1 cancels — so the same button never means "proceed" on one safety prompt and
# "cancel" on another. If the physical layout makes it awkward, swap these two names AND the
# footer text in supervisor/ui/app.py render() ("hold B2=ALLOW  B1=DENY") — the supervisor
# does not import this module, so the screen will not follow on its own.
# test_rti_command_wiring.py fails if the two disagree.
_BTN_ALLOW = BUTTON2
_BTN_DENY = BUTTON1
FORCE_ALLOW_HOLD_S = 1.0   # ALLOW is a deliberate HOLD; DENY is an instant press.


def _button_pressed(idx=None):
    """True while that control-box button is held.

    ⚠️ INVERTED IN SHARED MEMORY. supervisor.py writes `0 if is_pressed else 1`, so 0 means
    PRESSED. Reading this the obvious way round grants on release, or grants continuously
    while nobody is touching it.
    """
    return int(shared_data.gpio_states[_BTN_ALLOW if idx is None else idx]) == 0


def _force_confirm_required():
    return float(shared_data.rti["force_confirm_enabled"][0]) >= 0.5


# ONE takeover prompt at a time. The OLED, the shared-memory flags and the buttons are a single
# physical resource: with two requests waiting at once, one press would satisfy BOTH loops, the
# screen could show a different requester from the one the operator meant to allow, and the
# first request to finish would clear the other's prompt. A second request is refused at once
# (CONFIRM_BUSY) rather than queued: an operator cannot meaningfully approve a request that is
# not the one on the screen.
_confirm_lock = threading.Lock()


def _await_physical_confirm(who, timeout=FORCE_CONFIRM_TIMEOUT_S, alive=None):
    """Block until someone at the control box ALLOWS or DENIES a forced takeover.

    Returns (ok, why). Industrial arms commonly need a physical action at the robot before one
    session can take control from another (a button on the arm, a pendant's enabling device).
    This is that gate, on
    the hardware we have.

        HOLD  B2 for FORCE_ALLOW_HOLD_S   -> allowed
        PRESS B1                          -> denied, immediately
        neither within `timeout`          -> refused

    DESIGN POINTS THAT ARE NOT OBVIOUS:

    1. **ALLOW is a hold, DENY is a tap.** Handing the arm to another machine should take a
       deliberate act; refusing should take the least effort there is. A brush against the
       box must never be able to grant control, and must always be able to refuse it.

    2. **Each button needs a release→press EDGE, not a level.** Someone leaning on a button,
       or one wedged by tape, would otherwise pre-authorise (or pre-refuse) every request the
       instant it arrived. So a button only counts once it has been seen UP during this wait.

    3. **That edge requirement is also what makes this FAIL CLOSED.** supervisor.py writes
       the buttons into shared memory at ~50 Hz. If the supervisor is dead the values never
       change, no edge can occur, and the request times out and is refused — with no
       heartbeat or liveness check needed. Failing closed is safe here precisely because it
       cannot strand anyone: `stop`/`pause`/`disable`/`clear_errors` are never gated, and an
       idle holder frees control after CONTROL_IDLE_TIMEOUT_S regardless.

    4. **Deny is checked BEFORE allow on every poll.** If both are somehow down on the same
       tick, the answer is no.

    `alive()`, if given, is polled each tick: when the requester has gone away the prompt is
    withdrawn at once instead of asking an operator to approve a request nobody is waiting on.

    This blocks for up to `timeout`, so it must NOT run on the requester's connection thread —
    see _handle_take_control, which runs it on a helper thread. On the connection thread it
    stalls every later command from that same client, including its own stop.
    """
    rti = shared_data.rti
    # monotonic, not time.time(): the Pi's wall clock can STEP when NTP syncs, and a backwards
    # step would stretch this window past the client's timeout — granting control to a caller
    # that has already given up. CLOCK_MONOTONIC is system-wide on Linux, so the supervisor
    # (data_sources.force_confirm) reads the same deadline off the same clock.
    deadline = time.monotonic() + timeout
    rti["force_confirm_pending"][0] = 1.0
    rti["force_confirm_deadline"][0] = deadline
    shared_data.force_confirm_who.set(str(who))
    log_control.warning("%s is requesting a FORCED takeover — waiting at the control box "
                    "(hold B2 = allow, B1 = deny, %.0f s)", who, timeout)
    try:
        allow_armed = not _button_pressed(_BTN_ALLOW)   # seen UP at least once this wait
        deny_armed = not _button_pressed(_BTN_DENY)
        held_since = None
        while time.monotonic() < deadline:
            if alive is not None and not alive():
                return False, "the requesting client disconnected before anyone answered."
            deny = _button_pressed(_BTN_DENY)
            if not deny:
                deny_armed = True
            elif deny_armed:
                log_control.warning("takeover DENIED at the control box for %s", who)
                return False, ("DENIED at the control box — someone there refused this "
                               "takeover.")

            allow = _button_pressed(_BTN_ALLOW)
            if not allow:
                allow_armed = True
                held_since = None
            elif allow_armed:
                now = time.monotonic()
                if held_since is None:
                    held_since = now
                elif now - held_since >= FORCE_ALLOW_HOLD_S:
                    log_control.warning("takeover ALLOWED at the control box for %s", who)
                    return True, None
            time.sleep(_FORCE_POLL_S)
        if not allow_armed:
            return False, ("the ALLOW button was already held down when the request arrived, "
                           "so no deliberate hold could be registered. Release it and retry. "
                           "(If the supervisor process is not running the buttons cannot be "
                           "read at all, and a forced takeover is refused by design.)")
        return False, (f"no response at the control box within {timeout:.0f}s — forced "
                       f"takeover refused. Someone there must hold B2 to allow it.")
    finally:
        rti["force_confirm_pending"][0] = 0.0
        rti["force_confirm_deadline"][0] = 0.0
        shared_data.force_confirm_who.set("")


def _release_control(conn, why):
    """Give up ownership if `conn` holds it. Safe to call for a non-holder. The reset after it is part of the release
    (_session_lock, review G1): a claim waits for it, so it never undoes the next holder's settings."""
    global _owner_conn, _owner_label, _settings_owner
    with _session_lock:
        with _owner_lock:
            if _owner_conn is not conn:
                return False
            log_control.info("control released by %s (%s)", _client_origin(conn), why)
            _owner_conn = None
            _owner_label = None
            _settings_owner = None
        _restore_collision(conn, why)           # outside the owner lock: it sends to RTI
        _reset_motion_settings(f"control released by {_client_origin(conn)}: {why}")   # review P8 (the user: "a")
        return True
pending_client = {}             # str(command id) -> conn (queued commands awaiting completion; review C15: the id as
                                # text, as the planner reports it back — a numeric id was never completed)
_pending_lock = threading.Lock()
# An id used again after its command was dropped unfinished (a Stop, an error, its client gone — 2026-12-20, the review's
# optional step of G2): the dropped command's last report may still be on its way, and it completed the NEW command,
# which had not run yet. The new one is queued under a name of its own ("7~1"); its client only ever sees its own id.
# robotclient never uses an id twice, so this is for raw JSON clients, which like to count from 1. Under _pending_lock.
DROPPED_IDS_KEPT = 2000
_dropped_ids: collections.OrderedDict[str, None] = collections.OrderedDict()   # ids dropped with their command unfinished, the oldest first
_client_ids: dict[str, str] = {}   # queued name -> the client's id, for the commands queued under a name of their own
_renamed = itertools.count(1)


def _forget_pending(name):
    """`name` awaits no completion any more, but its report may still come. Call with _pending_lock held.
    -> the client's own id."""
    pending_client.pop(name, None)
    cid = _client_ids.pop(name, name)
    for used in (name, cid):
        _dropped_ids[used] = None
        _dropped_ids.move_to_end(used)
    while len(_dropped_ids) > DROPPED_IDS_KEPT:
        _dropped_ids.popitem(last=False)
    return cid


def _has_moves(conn):
    """Does `conn` have queued commands still awaiting completion? Takes _pending_lock: never call it with _pending_lock
    held. Inside _owner_lock is fine (review C2): no path takes _owner_lock while holding _pending_lock."""
    with _pending_lock:
        return any(c is conn for c in pending_client.values())

# One send lock PER CONNECTION (2026-11-18 review B5): one global lock let a client that stopped reading (a suspended
# PC, Ctrl-Z) block every reply to everyone — and, through the stop path's replies, a Stop itself.
_conn_send_locks: dict = {}
_conn_send_locks_lock = threading.Lock()
CLIENT_SEND_TIMEOUT_S = 2           # a send to a client that does not read for this long fails: it is disconnected
CLIENT_USER_TIMEOUT_MS = 10000      # TCP_USER_TIMEOUT: unacknowledged data for this long = the peer is gone


def _send_lock(conn):
    with _conn_send_locks_lock:
        lock = _conn_send_locks.get(conn)
        if lock is None:
            lock = _conn_send_locks[conn] = threading.Lock()
        return lock
_rti_send_lock = threading.Lock()      # ZMQ PUSH socket is not thread-safe

_rti_ctx = zmq.Context.instance()
_rti_sock = _rti_ctx.socket(zmq.PUSH)
_rti_sock.setsockopt(zmq.LINGER, 200)
# Only to a RUNNING RTI (2026-11-18 review B6): without IMMEDIATE the socket queued what was sent while RTI was down (a
# respawn) and delivered it when RTI came back — an Enable answered "RTI did not answer" ran seconds later. Now such a
# send fails after RTI_SEND_TIMEOUT_MS (never blocking a stop for longer) and the caller says RTI is not running.
RTI_SEND_TIMEOUT_MS = 200
_rti_sock.setsockopt(zmq.IMMEDIATE, 1)
_rti_sock.setsockopt(zmq.SNDTIMEO, RTI_SEND_TIMEOUT_MS)
_rti_sock.connect(ZMQ_CMD_SOCKET)


def reply(conn, obj):
    """Send one newline-delimited JSON object to a client (thread-safe). An error reply carries its catalog
    "number", "title" and "fix" next to its "code" (2026-10-15, utility/error_catalog.py; docs/error_codes.md) —
    what a program's exception shows its user (robotclient.exceptions.CommandRejected)."""
    if conn is None:
        return
    if obj.get("status") == "error" and obj.get("code") and "number" not in obj:
        cat = catalog_entry(obj["code"])
        if cat is not None:
            obj = {**obj, "number": cat["number"], "title": cat["title"], "fix": cat["fix"]}
    try:
        with _send_lock(conn):
            conn.sendall((json.dumps(obj) + "\n").encode())
    except Exception as e:
        # a half-sent line breaks the stream for good: the client is disconnected (its handler cleans up) instead of
        # holding a send that never ends (CLIENT_SEND_TIMEOUT_S, 2026-11-18 review B5)
        log_tcp.error(f"send to client failed: {e} — disconnecting it")
        try:
            conn.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass


def send_to_rti(msg_str, cid, source, answer=None):
    """Forward a command to RTI in its existing wire format: {"msg","id","source"} — plus "origin", who sent it
    (2026-10-15), so RTI's activity entries for the command name the client too. `answer`: the token RTI answers with
    (ask_rti, 2026-10-25); None = no answer wanted (the executor's own messages: a disconnect's stop, ...)."""
    out = {"msg": msg_str, "id": cid, "source": source, "origin": origin_of(cid)}
    if answer is not None:
        out["answer"] = answer
    return _send_rti_string(json.dumps(out), msg_str, cid)


def _send_rti_string(text, what, cid):
    """One message on RTI's command socket. -> True when sent; False when RTI is not running (logged)."""
    with _rti_send_lock:
        try:
            _rti_sock.send_string(text)
        except zmq.Again:
            log_forward.error(f"'{what}' (id={cid}) NOT sent: RTI is not running (no connection to it)")
            return False
    log_forward.info(f"forwarded '{what}' (id={cid})")
    return True


def send_payload_to_rti(payload, cid, source, answer=None):
    """Forward a full command dict (not just a msg string) to RTI, merging id/source in.

    Needed by set_pid_gains, whose RTI handler reads its joint + gain fields off the command
    dict rather than parsing a colon string. `payload` must carry the "msg" key itself.
    `answer`: as send_to_rti's.
    """
    extra = {} if answer is None else {"answer": answer}
    out = json.dumps({**payload, "id": cid, "source": source, "origin": origin_of(cid), **extra})
    return _send_rti_string(out, payload.get("msg"), cid)


# ========================================================================== #
# RTI's answer (2026-10-25; user: "Every command passed to RTI", no answer within 1 s -> "An error: RTI_NOT_RUNNING",
# RTI's log-only refusals -> "One new code RTI_REFUSED + reason"). A command the executor passes to RTI carries an
# "answer" token; RTI answers at the end of the tick it took the command in — ok, or the first refusal recorded meanwhile
# (its code and reason) — on ZMQ_EXEC_STATUS_SOCKET, which the checkpoint listener hands to deliver_rti_answer(). The
# client's reply is that answer: before, it was "ok" as soon as the command was sent, and RTI's refusal reached only the
# activity log. RTI takes one command per tick, so the wait is about a tick (4-8 ms).
# ========================================================================== #
RTI_ANSWER_TIMEOUT_S = 1.0
# The codes RTI can refuse each command with — what its handlers record (RTI.py _answer_refusal / _refused,
# rti_handler._refuse_setting) and MODE_REJECTED where the command asks for a mode change. Read by the documentation
# (tools/sync_runtime._handler_codes) and test_docstrings J next to each handler's own codes; test_rti_answers derives
# them from RTI's handlers and fails when this table disagrees. Every command here can also answer RTI_NOT_RUNNING (no
# answer in time, ask_rti) and, from a handler that raised, INTERNAL. Commands that RTI never refuses are absent.
RTI_ANSWER_CODES = {
    "accept_homing_reference": ("RTI_REFUSED",),
    "apply_mastering": ("RTI_REFUSED",),
    "beep": ("RTI_REFUSED",),
    "begin_gripper_change": ("RTI_REFUSED",),
    "calibrate_gripper": ("RTI_REFUSED",),
    "enable": ("ENABLE_REJECTED",),
    "end_gripper_change": ("RTI_REFUSED",),
    "enter_exec_mode": ("MODE_REJECTED",),
    "enter_flashing_mode": ("MODE_REJECTED",),
    "enter_jog_mode": ("MODE_REJECTED",),
    "free_joint": ("FREE_JOINT_REFUSED",),
    "hall_check": ("HALL_CHECK_REFUSED",),
    "home": ("MODE_REJECTED",),
    "identify_arm": ("RTI_REFUSED",),
    "jog": ("RTI_REFUSED",),                    # a malformed jog or one outside JOG (review C20 / F10, 2026-11-22)
    "jog_cartesian": ("RTI_REFUSED",),          # outside JOG, not homed, or what the jog handler refuses (2026-12-30)
    "joint_test": ("JOINT_TEST_REFUSED",),
    "pause": ("RTI_REFUSED",),                  # an unknown stop kind (2026-12-11; the executor checks it first)
    "play_sound": ("RTI_REFUSED",),
    "play_tune": ("RTI_REFUSED",),
    "read_drive_parameters": ("RTI_REFUSED",),
    "read_encoder_table": ("RTI_REFUSED",),
    "start_drive_capture": ("RTI_REFUSED",),
    "reload_filters": ("RTI_REFUSED",),
    "reload_recipes": ("RTI_REFUSED",),
    "reload_zones": ("RTI_REFUSED",),
    "rti_claim": ("RTI_REFUSED",),
    "rti_connect": ("MODE_REJECTED", "RTI_REFUSED"),
    "rti_release": ("RTI_REFUSED",),
    "rti_set_command_timeout": ("RTI_REFUSED",),
    "rti_set_control_mode": ("RTI_REFUSED",),   # while a PC drives the arm; "pd" with gravity compensation off
    "rti_set_dynamics_ff": ("RTI_REFUSED",),
    "rti_set_gravity_comp": ("RTI_REFUSED",),   # off while position commands are in PD
    "rti_set_lowpass": ("RTI_REFUSED",),
    "rti_set_min_duration": ("RTI_REFUSED",),
    "rti_set_pace": ("RTI_REFUSED",),
    "rti_set_servo_generator": ("RTI_REFUSED",),
    "rti_set_state_rate": ("RTI_REFUSED",),
    "rti_set_tcp_vel_limit": ("RTI_REFUSED",),
    "rti_set_vel_scale": ("RTI_REFUSED",),
    "safety_stop": ("MODE_REJECTED",),
    "save_drive_config": ("RTI_REFUSED",),
    "set_can_read_first": ("RTI_REFUSED",),
    "set_collision_detection": ("RTI_REFUSED",),
    "set_exec_control_mode": ("RTI_REFUSED",),  # while a program runs; "pd" with gravity compensation off
    "set_joint_stiffness": ("RTI_REFUSED",),    # in FLASHING, as set_pid_gains
    "set_safety_check": ("RTI_REFUSED",),
    "set_completion_policy":("RTI_REFUSED",),
    "set_gravity_comp": ("RTI_REFUSED",),       # off while jogs are in PD (2026-12-15)
    "set_gripper": ("RTI_REFUSED",),
    "set_gripper_ctrl_mode": ("RTI_REFUSED",),
    "set_jog_accel": ("RTI_REFUSED",),          # not one number (review C20 / F10, 2026-11-22)
    "set_jog_control_mode": ("RTI_REFUSED",),
    "set_jog_jerk_factor": ("RTI_REFUSED",),    # not a number (review C20 / F10, 2026-11-22)
    "set_jog_profile": ("RTI_REFUSED",),
    "set_joint_wall": ("RTI_REFUSED",),
    "set_log_level": ("RTI_REFUSED",),
    "set_payload": ("RTI_REFUSED",),
    "set_pid_gains": ("RTI_REFUSED",),          # in FLASHING (review C4, 2026-11-20)
    "set_recipe": ("RTI_REFUSED",),
    "set_telemetry_destination": ("RTI_REFUSED",),
    "set_telemetry_format": ("RTI_REFUSED",),
    "subscribe_telemetry": ("RTI_REFUSED",),
    "unsubscribe_telemetry": ("RTI_REFUSED",),
    "set_sound": ("RTI_REFUSED",),
    "set_speed_override": ("RTI_REFUSED",),     # a value RTI does not take (the executor checks it first)
    "stop": ("RTI_REFUSED",),
    "store_gripper_tool_id": ("RTI_REFUSED",),
    "suspend_joint_wall": ("RTI_REFUSED",),
    "write_drive_parameter": ("RTI_REFUSED",),
    "write_encoder_table": ("RTI_REFUSED",),
}
_answer_seq = itertools.count(1)
_ANSWER_PREFIX = f"{_os.getpid()}-"        # a token of an executor that restarted is never mistaken for a new one
_answers: dict = {}                         # token -> [threading.Event, the answer dict or None]
_answers_lock = threading.Lock()


def _ask_rti(message, cid):
    """Send one command to RTI with an answer token: `message` is RTI's colon string, or a payload dict carrying "msg"
    (send_payload_to_rti). -> the waiter for _rti_answer(); register first, so an answer can never come too early."""
    token = f"{_ANSWER_PREFIX}{next(_answer_seq)}"
    waiter = [threading.Event(), None, token]
    with _answers_lock:
        _answers[token] = waiter
    sent = (send_payload_to_rti(message, cid, "TCP", answer=token) if isinstance(message, dict)
            else send_to_rti(message, cid, "TCP", answer=token))
    if sent is False:                  # RTI not running: answered at once, nothing left to run later (review B6)
        waiter[1] = {"status": "error", "code": "RTI_NOT_RUNNING",
                     "message": "RTI is not running: the command was not sent to it"}
        waiter[0].set()
    return waiter


def _rti_answer(waiter):
    """Wait for RTI's answer to a command sent by _ask_rti: None = accepted; else {"code", "message"} — RTI's refusal,
    or RTI_NOT_RUNNING when nothing came within RTI_ANSWER_TIMEOUT_S."""
    try:
        if not waiter[0].wait(RTI_ANSWER_TIMEOUT_S):
            return {"code": "RTI_NOT_RUNNING",
                    "message": f"RTI did not answer within {RTI_ANSWER_TIMEOUT_S:g} s — it is not running or not "
                               f"responding; the command may not have taken effect"}
    finally:
        with _answers_lock:
            _answers.pop(waiter[2], None)
    answer = waiter[1] or {}
    if answer.get("status") == "ok":
        return None
    return {"code": str(answer.get("code") or "RTI_REFUSED"), "message": str(answer.get("message") or "")}


def ask_rti(message, cid):
    """Send one command to RTI and wait for its answer: None = accepted, else {"code", "message"}."""
    return _rti_answer(_ask_rti(message, cid))


def deliver_rti_answer(answer):
    """The checkpoint listener's hand-off: RTI's answer {"answer": token, "status", ...} to the command waiting for it.
    False when nobody waits (it came after RTI_ANSWER_TIMEOUT_S): dropped."""
    with _answers_lock:
        waiter = _answers.get(answer.get("answer"))
    if waiter is None:
        logger.info(f"RTI's answer {answer.get('answer')} came after the wait ended: {answer.get('status')}")
        return False
    waiter[1] = answer
    waiter[0].set()
    return True


def _reply_answer(conn, cid, command, refusal, data=None):
    """Reply with RTI's verdict: ok (with `data`) and the activity log's CMD_EXECUTED, or the refusal (logged as a
    rejected command). -> True when accepted."""
    if refusal is not None:
        _log_exec_reject(cid, refusal["code"], refusal["message"], command=command)
        reply(conn, {"id": cid, "status": "error", "code": refusal["code"], "message": refusal["message"]})
        return False
    out = {"id": cid, "status": "ok"}
    if data is not None:
        out["data"] = data
    reply(conn, out)
    log_activity(_exec_activity_logger, "EXEC", "info", "CMD_EXECUTED", id=cid, command=command)
    return True


def _answered(conn, cid, command, *messages, data=None):
    """Pass `messages` to RTI one at a time, each waiting for RTI's answer, and reply with the outcome: ok (with
    `data`), or the first refusal (the rest not sent). -> True when RTI accepted every one."""
    for message in messages:
        refusal = ask_rti(message, cid)
        if refusal is not None:
            return _reply_answer(conn, cid, command, refusal)
    return _reply_answer(conn, cid, command, None, data)


def _next_command_seq():
    global _next_seq
    with _seq_lock:
        seq = _next_seq
        _next_seq += 1
    return seq


def _get_motion_defaults():
    with _defaults_lock:
        return _motion_defaults


def _set_motion_defaults(**updates):
    global _motion_defaults
    with _defaults_lock:
        _motion_defaults = MotionOptions.from_dict(updates, _motion_defaults)
        return _motion_defaults


# Options a client may NOT set per command. Keep this in sync with what the planner actually
# consumes — a stale entry here is just as bad as the silent-drop bug it mirrors.
#
# `accel` used to sit here as "not wired yet". It IS wired (trajectory_planner scales the
# acceleration limit by it), but the blacklist was never updated, so every client call carrying
# accel= was REJECTED at this boundary and the feature was unreachable. The offline tests missed
# it because they call _plan_move_joints() directly and never cross this line. Removed 2026-07-13.
#
# `completion_policy` stays: it is a session setting, not a per-move one, and set_completion_policy()
# is the deliberate way to change it.
_UNSUPPORTED_PER_COMMAND_OPTIONS = {
    "completion_policy": "use set_completion_policy() instead of a per-command option",
}


def _reject_unsupported_per_command_options(option_overrides):
    bad = sorted(set(option_overrides or {}) & set(_UNSUPPORTED_PER_COMMAND_OPTIONS))
    if not bad:
        return
    details = "; ".join(f"{key}: {_UNSUPPORTED_PER_COMMAND_OPTIONS[key]}" for key in bad)
    raise ValueError(details)

_CURVE_COMMANDS = ("move_arc", "move_circle", "move_spline")     # and their relative forms (prefix match)
_POSE_ARG_COMMANDS = ("move_pose", "move_linear", "move_linear_rel_world", "move_linear_rel_tool")


def _queued_args_problem(cmd, args):
    """Why a queued move's values cannot be planned, or None (review M8 / F14, 2026-11-22): too few values, or one that
    is no finite number, failed only while planning — PLAN_FAIL, and the program aborted. Refused here (BAD_ARGS),
    nothing queued. More values than needed are ignored, as the planner always did. The curves and delay check their
    own values in the planner (BAD_ARGUMENTS / INVALID_DURATION)."""
    if cmd == "move_joints":
        need, what = JOINT_NUM, f"{JOINT_NUM} joint angles in degrees"
    elif cmd in _POSE_ARG_COMMANDS:
        need, what = 6, "a pose: x, y, z in metres and rx, ry, rz"
    else:
        return None
    if not isinstance(args, (list, tuple)) or len(args) < need:
        got = f"{len(args)} value(s)" if isinstance(args, (list, tuple)) else repr(args)
        return f"{cmd} needs {what}; got {got}"
    for v in args[:need]:
        try:
            ok = not isinstance(v, bool) and math.isfinite(float(v))
        except (TypeError, ValueError):
            ok = False
        if not ok:
            return f"{cmd}: {v!r} is not a finite number ({what})"
    return None


def _build_queued_command(cid, cmd, args, option_overrides):
    _reject_unsupported_per_command_options(option_overrides)
    defaults = _get_motion_defaults()
    if cmd.startswith(_CURVE_COMMANDS) and "blend" not in (option_overrides or {}):
        # A curve takes no blend yet; the session's default (set_blending) is for the other moves (2026-10-24: it made
        # every curve fail CURVE_BLEND_UNSUPPORTED). A blend asked for on the curve itself is still refused.
        defaults = replace(defaults, blend=0.0)
    options = MotionOptions.from_dict(option_overrides, defaults)
    problem = blend_problem(cmd, options)      # review M2 (2026-11-19): a blend the profile cannot do -> BAD_OPTIONS
    if problem is None:
        problem = profile_option_problem(cmd, options)    # review M8 / F14 (2026-11-22): jerk / ramp_fraction
    if problem is not None:
        raise ValueError(problem)
    return QueuedCommand.build(cid, _next_command_seq(), cmd, args, options)


def _ik_solver_status_fields():
    """(engine, fk/jacobian backend) for status, honestly labeled and INDEPENDENT.
    `default_ik_solver` is the IK ENGINE (pinocchio DLS vs roboticstoolbox ik_LM);
    `default_fk_jacobian_backend` is which library computes the per-sample FK/Jacobian
    (fast pinocchio by default, regardless of engine — see motion/ik_config.py)."""
    raw = _get_motion_defaults().ik_solver
    try:
        engine = normalize_ik_solver_name(raw)
    except ValueError:
        engine = raw
    return engine, DEFAULT_FK_JACOBIAN_BACKEND


_recipes_cache = {"at": float("-inf"), "names": []}
RECIPES_REREAD_S = 1.0


def _recipe_names_cached():
    """_recipe_names() for the status, re-read at most every RECIPES_REREAD_S (review §6, 2026-11-22: the watcher builds
    the status 50 times a second and globbed the folder every time). A dropped-in recipe shows within a second."""
    now = time.monotonic()
    if now - _recipes_cache["at"] >= RECIPES_REREAD_S:
        _recipes_cache["names"], _recipes_cache["at"] = _recipe_names(), now
    return _recipes_cache["names"]


def _recipe_names():
    """Telemetry recipes present on disk, for status(). [] if the directory is unreadable.

    Globbed rather than cached: recipes are hot-reloadable (drop an XML in and hit reload),
    so a list captured at startup would go stale and advertise names `set_recipe` would then
    refuse. Status is push-on-change, not per-tick, so a 5-entry glob costs nothing here —
    it would not be acceptable on RTI's hot path.

    RTI validates `set_recipe` against ITS OWN live RecipeManager too. Since 2026-10-13 the
    executor also refuses a name that is not on disk (UNKNOWN_RECIPE): RTI's refusal is only a
    log line, and the client was answered "ok" for a typo that changed nothing (api_tests/72).
    """
    try:
        from project_paths import DATA_RECIPE_DIR
        return sorted(p.stem for p in DATA_RECIPE_DIR.glob("*.xml"))
    except Exception:
        return []


def _error_list():
    """The latched error list as RTI published it (error_state's JSON), [] when clean or unreadable — read ONCE per status
    (review §6, 2026-11-22: _error_keys and _error_details each parsed it, twice per watcher pass)."""
    try:
        data = shared_data.error_state.get_json()
    except Exception:
        return []
    return data if isinstance(data, list) else []


def _error_details(data=None):
    """The latched errors with what a program needs to show its user (2026-10-15): [{"key", "number", "title",
    "level", "since"}], newest last; [] when clean. The catalog's number and title by the key's code (a "J3:" / "Z_x:"
    prefix stripped); `since` the epoch time it latched. Never raises (a status push must not fail on it). `data`: the
    list _error_list() read (read here when None)."""
    try:
        data = _error_list() if data is None else data
        if data in (None, "NONE", []):
            return []
        out = []
        for e in data:
            if not isinstance(e, dict) or "key" not in e:
                continue
            cat = catalog_entry(e["key"]) or {}
            out.append({"key": e["key"], "number": cat.get("number"), "title": cat.get("title", ""),
                        "level": e.get("level", "error"), "since": e.get("timestamp")})
        return out
    except Exception:
        return []


def _error_keys(data=None):
    """Active error keys from shared memory, e.g. ["RTI_LINK_LOST"]. [] when clean.

    error_state is a SharedString holding the JSON the GUI's Errors tab renders; we forward
    only the keys, which are self-describing and compact. Never raises — a status push must
    not fail because an error report was malformed. `data`: the list _error_list() read (read here when None).
    """
    try:
        data = _error_list() if data is None else data
        if data in (None, "NONE", []):
            return []
        return [e["key"] for e in data if isinstance(e, dict) and "key" in e]
    except Exception:
        return []


def _homing_question():
    """Homing's open question (2026-11-16, user: "pause and ask"): {"J6": 2.42} = the joints that homed off where this
    arm's joint always homes and how far (deg; homing holds the arm until accept_homing_reference or a stop), or
    None. RTI's rti['homing_question'] (robotics/homing/controller.py)."""
    q = shared_data.rti.get("homing_question")
    if q is None or float(q[0]) < 0.5:
        return None
    return {f"J{j + 1}": round(float(d), 2) for j, d in enumerate(q[1:1 + JOINT_NUM]) if d == d}


def _planner_status():
    engine, backend = _ik_solver_status_fields()
    if _planner is None:
        return {
            "executing_seq": 0,
            "completed_seq": 0,
            "queue_depth": motion_queue.qsize(),
            "active_command": None,
            "current_profile": _get_motion_defaults().profile,
            "default_ik_solver": engine,
            "default_fk_jacobian_backend": backend,
            "last_error": None,
            "last_diagnostic": None,
        }
    planner_status = _planner.status_snapshot()
    planner_status["default_ik_solver"] = engine
    planner_status["default_fk_jacobian_backend"] = backend
    return planner_status


def read_live_state():
    mode = shared_data.robot_mode.get()
    state = shared_data.robot_state.get()
    homed = shared_data.homed_state.get() == "HOMED"
    return mode, state, homed


# ========================================================================== #
# Immediate command handling
#
# One dispatch table, one handler signature (args, cid, conn). Adding a new
# immediate command (digital IO, gripper, ...) means adding one function here and
# one line in IMMEDIATE_HANDLERS — mirrors the MODE_HANDLERS pattern in
# utility/mode_dispatch.py. _forward_to_rti() covers the common "just forward and
# ack ok" shape shared by enable/disable/home/clear_errors/pause/resume/
# enter_exec_mode, so those don't need one-off functions.
# ========================================================================== #
# RTI's loop tick as the status watcher last saw it change (2026-10-24): with RTI stopped, get_joints / get_pose /
# get_digital_input answered the last values in shared memory, with no sign they were old.
RTI_STALE_S = 0.5
# "moved": the tick changed since this process first looked — what shared memory holds is this RTI run's, not a
# value left by the last one (2026-11-21)
_rti_tick = {"value": None, "at": 0.0, "moved": False}


def _note_rti_tick():
    tick = int(shared_data.rti["loop_tick"][0])
    if tick != _rti_tick["value"]:
        if _rti_tick["value"] is not None:
            _rti_tick["moved"] = True
        _rti_tick["value"], _rti_tick["at"] = tick, time.monotonic()


def _rti_alive():
    """False once RTI's loop has not ticked for RTI_STALE_S (the status watcher notes the tick at 50 Hz); True before
    the watcher's first look (unknown). The status field `rti_alive` (review C16, 2026-11-20)."""
    return _rti_tick["value"] is None or time.monotonic() - _rti_tick["at"] <= RTI_STALE_S


def _measured_values_stale():
    """Why the measured values in shared memory are stale, or None. Unknown before the status watcher's first look."""
    if not _rti_alive():
        return f"RTI is not running: its loop has not ticked for over {RTI_STALE_S:g} s, so the values would be stale"
    if shared_data.robot_mode.get() == "FLASHING":
        return "the robot is in flashing mode: RTI reads no drive, so the values would be stale"
    return None


def _refuse_stale(cid, conn, command):
    """Answer RTI_NOT_RUNNING and return True when the measured values are stale."""
    why = _measured_values_stale()
    if why is None:
        return False
    _log_exec_reject(cid, "RTI_NOT_RUNNING", why, command=command)
    reply(conn, {"id": cid, "status": "error", "code": "RTI_NOT_RUNNING", "message": why})
    return True


def _handle_get_joints(args, cid, conn):
    if _refuse_stale(cid, conn, "get_joints"):
        return
    data = np.rad2deg(shared_data.joint['joint_position'][:JOINT_NUM]).tolist()
    reply(conn, {"id": cid, "status": "ok", "data": data})


def _handle_get_pose(args, cid, conn):
    if _refuse_stale(cid, conn, "get_pose"):
        return
    # The angles from the measured MATRIX with this process's own converter (2026-10-21), not RTI's 6-vector: what
    # get_pose returns is then always what move_pose / move_linear / is_reachable here parse, whichever RTI runs
    # (RTI's 6-vector is for the dashboard and telemetry). R = Rx(rx) Ry(ry) Rz(rz), utility/kinematics_backend.py.
    T = np.asarray(shared_data.tcp['robot_pose_matrix'][:16], dtype=np.float64).reshape(4, 4)
    data = [float(v) for v in T[:3, 3]] + [float(v) for v in pose_angles(T)]
    reply(conn, {"id": cid, "status": "ok", "data": data})


def _handle_get_status(args, cid, conn):
    mode, state, homed = read_live_state()
    planner = _planner_status()
    reply(conn, {"id": cid, "status": "ok", "data": {
        "mode": mode, "state": state, "homed": homed,
        # False once RTI's loop has stopped ticking (review C16, 2026-11-20): mode, state and every measured value
        # here are then the last ones RTI wrote, not live.
        "rti_alive": _rti_alive(),
        "homing_question": _homing_question(),
        # The session motion settings in force (review P8, 2026-11-22): get_motion_settings()'s answer.
        "motion_settings": _motion_settings(),
        # The pose angles this executor parses and returns (2026-10-21: "xyz-mobile" = R = Rx(rx) Ry(ry) Rz(rz)). A block
        # program refuses an executor without it — one from before the change would read its points another way.
        "pose_angles": POSE_CONVENTION,
        # The runtime this executor runs (the VERSION file, read once at start; 2026-10-21). get_versions has the rest.
        "runtime_version": RUNTIME_VERSION,
        # The protocols' versions (versioning V3): commands, rti, telemetry — the client checks them at connect.
        "protocols": dict(PROTOCOLS),
        "error_active": int(shared_data.rti['error_active'][0]),
        "safety_violation": int(shared_data.rti['safety_violation'][0]),
        "software_estop": int(shared_data.rti['software_estop'][0]),
        "exec_paused": int(shared_data.rti['exec_paused'][0]),
        "exec_settling": int(shared_data.rti['exec_settling'][0]),
        "exec_stopping": int(shared_data.rti['exec_stopping'][0]),
        # The speed override asked for (percent, set_speed_override) and the rate programs play at right now (0 =
        # stopped .. 1 = as planned): they differ while the rate ramps and during a pause or a stop.
        "speed_override": _speed_override_now(),
        "exec_rate": float(shared_data.rti['exec_rate'][0]),
        "exec_completion_policy": _COMPLETION_POLICY_NAMES[
            min(max(int(shared_data.rti['exec_completion_policy_idx'][0]), 0),
                len(_COMPLETION_POLICY_NAMES) - 1)],
        "planner": planner,
        "joints": np.rad2deg(shared_data.joint['joint_position'][:JOINT_NUM]).tolist(),
    }})


# is_reachable runs in the CLIENT's thread, so it gets its OWN robot model: pinocchio keeps one
# scratch buffer per model, and two threads sharing one returned wrong poses on 3880 of 80000 calls.
# Built on first use (0.15 s); the lock covers several clients asking at once. Its self-collision model
# (2026-10-07: a solution that self-collides is skipped for a clear branch) is its own for the same reason.
_reach = {"model": None, "starts": None, "lo": None, "hi": None, "sc": None, "sc_error": None}
_reach_lock = threading.Lock()


def _reach_model():
    """Build the is_reachable model on first use. The caller holds _reach_lock."""
    if _reach["model"] is None:
        global _self_collision_model
        planner_sc = _self_collision_model          # _build_robot_model() rebinds it; the planner's stays the planner's
        try:
            _reach["model"] = _build_robot_model()
        except SystemExit:
            # Its start-up refusal (raise SystemExit(2): self-collision on, the geometry unloadable) stops the executor
            # at start; here, in a client's thread, it ended the thread and dropped the connection (2026-10-24).
            _self_collision_model = planner_sc
            _reach["sc_error"] = "the self-collision geometry files cannot be loaded (changed since the start?)"
            logger.error(f"is_reachable: {_reach['sc_error']}")
            return None
        _self_collision_model = planner_sc
        _reach["lo"] = np.asarray(cfg['software_joint_limit_negative'], dtype=np.float64)[:JOINT_NUM]
        _reach["hi"] = np.asarray(cfg['software_joint_limit_positive'], dtype=np.float64)[:JOINT_NUM]
        _reach["starts"] = make_starts(_reach["lo"], _reach["hi"])
        if _reach["model"] is not None and _sys["self_collision"]["enabled"]:
            try:
                _reach["sc"] = _build_self_collision(_reach["model"])
            except Exception as e:                  # loadable at start, so a file changed since: refuse, never "no check"
                _reach["sc_error"] = str(e)
                logger.error(f"is_reachable: no self-collision model ({e})")
    return _reach["model"]


def _handle_is_reachable(args, cid, conn):
    try:
        vals = [float(v) for v in (args or [])]
    except (TypeError, ValueError):
        vals = []
    if len(vals) not in (6, 6 + JOINT_NUM) or not np.all(np.isfinite(vals)):
        msg = (f"is_reachable needs [x, y, z, rx, ry, rz] (m, rad), optionally followed by "
               f"{JOINT_NUM} 'near' joint angles (deg)")
        _log_exec_reject(cid, "BAD_ARGS", msg, command=_fmt_command("is_reachable", args))
        return reply(conn, {"id": cid, "status": "error", "code": "BAD_ARGS", "message": msg})
    near = (np.deg2rad(vals[6:]) if len(vals) > 6
            else np.asarray(shared_data.joint['joint_position'][:JOINT_NUM], dtype=np.float64).copy())
    with _reach_lock:
        _reach_model()
        if _reach["model"] is None and _reach["sc_error"] is None:
            msg = "no robot model (see the executor log)"
            _log_exec_reject(cid, "NO_ROBOT_MODEL", msg, command="is_reachable")
            return reply(conn, {"id": cid, "status": "error", "code": "NO_ROBOT_MODEL", "message": msg})
        if _reach["sc_error"] is not None:
            msg = f"self-collision checking is on but its model could not be built: {_reach['sc_error']}"
            _log_exec_reject(cid, "SELF_COLLISION_MODEL", msg, command="is_reachable")
            return reply(conn, {"id": cid, "status": "error", "code": "SELF_COLLISION_MODEL", "message": msg})
        target = pose_from_xyz_rpy(vals[:6]).A
        q, pair = find_reachable_clear(_reach["model"], target, near, _reach["lo"], _reach["hi"], _reach["starts"],
                                       _reach["sc"])
        collides = None if pair is None else _reach["sc"].describe(*pair)
    reply(conn, {"id": cid, "status": "ok", "data": reach_reply(
        None if q is None else np.rad2deg(q).tolist(), target.ravel().tolist(), _zone_setup, collides)})


def _handle_get_zones(args, cid, conn):
    """The zones in force (for scripts and the GUI). A read: open to every client."""
    reply(conn, {"id": cid, "status": "ok", "data": zones_summary(_zone_setup)})


def _handle_reload_zones(args, cid, conn):
    """Re-read <active_cell> and the cell file, and apply them here (planner, is_reachable) and in
    RTI (safety monitor) — no restart, so no re-home. A bad file is REFUSED and the zones in force stay
    as they were: a reload must never leave the robot with fewer zones than the operator believes."""
    global _zone_setup
    try:
        setup = read_XML2.load_zone_setup(SYSTEM_XML, CELLS_DIR, _GRIPPER_XML)
    except (ValueError, OSError, _XMLParseError) as e:   # + a malformed XML / an unreadable file (2026-10-24: they
        # escaped to handle_client, which closed the connection instead of answering)
        _log_exec_reject(cid, "ZONE_CONFIG", str(e), command="reload_zones")
        return reply(conn, {"id": cid, "status": "error", "code": "ZONE_CONFIG",
                            "message": f"{e} — the zones in force are unchanged"})
    # The parsed, validated setup travels WITH the command (2026-10-04): RTI rebuilds its zones from it
    # (config.xml_parser.zone_setup_from_wire) and reads no file in its loop.
    refusal = ask_rti({"msg": "reload_zones", "setup": zones_summary(setup)}, cid)
    if refusal is None:
        # Taken here only once RTI took them, before the reply (review C20 / 13, 2026-11-22): the planner planned with
        # zones RTI had refused, so the two judged moves by different zones).
        _zone_setup = setup
        if _planner is not None:
            _planner.set_zones(setup["zones"], setup["tool_spheres"])
    if _reply_answer(conn, cid, "reload_zones", refusal, zones_summary(setup)):
        logger.info(f"zones reloaded: cell '{setup['cell']}', "
                    f"{sum(z['enabled'] for z in setup['zones'])} of {len(setup['zones'])} zones enabled")


def _handle_reload_filters(args, cid, conn):
    """reload_filters — parse config/filters.xml HERE and hand RTI the spec table (2026-10-04): RTI builds its
    banks from the table and reads no file in its loop (review S4). The table is built once here too, so an
    invalid combination (a median with an even window, an ema without tau, ...) is REFUSED (FILTER_CONFIG) and
    the filters in force stay — RTI validates again before swapping."""
    try:
        config = parse_filter_config(FILTER_CONFIG_PATH, JOINT_NUM)
        build_filter_banks(config, JOINT_NUM, float(cfg["delta_t"]))
    except Exception as e:                      # ET.ParseError, ValueError, KeyError, OSError: all "fix the file"
        _log_exec_reject(cid, "FILTER_CONFIG", str(e), command="reload_filters")
        return reply(conn, {"id": cid, "status": "error", "code": "FILTER_CONFIG",
                            "message": f"{FILTER_CONFIG_PATH.name}: {e} — the filters in force are unchanged"})
    kinds = {sig: sorted({sp.get("kind", "none") for sp in specs}) for sig, specs in config.items()}
    if _answered(conn, cid, "reload_filters", {"msg": "reload_filters", "config": config}, data={"signals": kinds}):
        logger.info(f"filters parsed, RTI rebuilt them: {kinds}")


def _handle_reload_recipes(args, cid, conn):
    """reload_recipes — read data_recipe/*.xml HERE and hand RTI the texts (2026-10-04): RTI parses them from
    memory (RecipeManager.reload_from_texts) and never scans the directory in its loop. Unreadable directory ->
    refused (RECIPE_DIR); a bad file inside is skipped by RTI with a log line, as reload() always did."""
    try:
        if not DATA_RECIPE_DIR.is_dir():           # a glob of a missing folder raises nothing (2026-10-24: "ok")
            raise FileNotFoundError(f"no recipe folder {DATA_RECIPE_DIR}")
        files = sorted(DATA_RECIPE_DIR.glob("*.xml"))
        texts = {f.name: f.read_text(encoding="utf-8", errors="replace") for f in files}
    except OSError as e:
        _log_exec_reject(cid, "RECIPE_DIR", str(e), command="reload_recipes")
        return reply(conn, {"id": cid, "status": "error", "code": "RECIPE_DIR", "message": str(e)})
    if _answered(conn, cid, "reload_recipes", {"msg": "reload_recipes", "recipes": texts},
                 data={"files": sorted(texts)}):
        logger.info(f"{len(texts)} recipe file(s) read, RTI reloaded them: {sorted(texts)}")


def _handle_set_payload(args, cid, conn):
    """set_payload [mass_kg, [x, y, z]] — the part the gripper holds (utility/payload.py). Bounds checked here
    (and again in RTI): 0 <= mass <= the robot XML's <max_payload_kg>, |COM| <= 0.5 m. OWNED: it changes the
    gravity model and the walls' dynamics. The reply carries what was asked; status()["payload"] shows what RTI
    applied (shared memory), which lags this reply by a tick or two."""
    mass = args[0] if isinstance(args, (list, tuple)) and len(args) >= 1 else None
    com = args[1] if isinstance(args, (list, tuple)) and len(args) >= 2 else (0.0, 0.0, 0.0)
    if isinstance(args, (list, tuple)) and len(args) == 4:          # set_payload [m, x, y, z] also accepted
        com = args[1:4]
    ok, why = check_payload(mass, com, float(cfg['safety']['max_payload_kg']))
    if not ok:
        _log_exec_reject(cid, "PAYLOAD_LIMIT", why, command=_fmt_command("set_payload", list(args) if isinstance(args, (list, tuple)) else []))
        return reply(conn, {"id": cid, "status": "error", "code": "PAYLOAD_LIMIT", "message": why})
    payload = {"msg": "set_payload", "mass": float(mass), "com": [float(v) for v in com]}
    _answered(conn, cid, _fmt_command("set_payload", [payload["mass"], payload["com"]]), payload,
              data={"mass": payload["mass"], "com": payload["com"],
                    "max_payload_kg": float(cfg['safety']['max_payload_kg'])})


# --- diagnostics (2026-10-15; docs/logging.md "Runtime log levels", "Health", "Captures") -------------------------
def _other_process_logger(name):
    """A logger of a process set_log_level does not reach (2026-10-24: "ok", and nothing changed)."""
    n = str(name or "").strip()
    return any(n == p or n.startswith(p + ".") for p in ("sup", "gui", "sc", "rec", "cam"))


def _handle_set_log_level(args, cid, conn):
    """set_log_level [name, level] — one logger's level in the executor AND in RTI (forwarded), no restart. Open to
    every client (it moves nothing). The names: utility/logger_setup.NAMES (+ toppra / can); the levels DEBUG / INFO /
    WARNING / ERROR. Not persisted. The GUI's and the supervisor's loggers are their own processes' (the Logs tab sets
    the GUI's itself)."""
    name = args[0] if isinstance(args, (list, tuple)) and len(args) >= 1 else None
    level = args[1] if isinstance(args, (list, tuple)) and len(args) >= 2 else None
    ok, why = apply_log_level(name, level) if not _other_process_logger(name) else (False, (
        f"{str(name).strip()!r} logs in another process (the supervisor, the dashboard, the self-collision worker or "
        f"the recorder); set_log_level sets the executor's and RTI's loggers"))
    if not ok:
        _log_exec_reject(cid, "BAD_ARGS", why, command=_fmt_command("set_log_level", [name, level]))
        return reply(conn, {"id": cid, "status": "error", "code": "BAD_ARGS", "message": why})
    name, level = str(name).strip(), str(level).strip().upper()
    log_control.info("log level %s -> %s (%s)", name, level, _client_origin(conn))
    # RTI applies the same to its own copy of the logger
    _answered(conn, cid, _fmt_command("set_log_level", [name, level]), f"set_log_level:{name}:{level}",
              data={"name": name, "level": level})


_capture_request_str = None


def _capture_request():
    """The shared string the recorder reads capture requests from (made on the first capture)."""
    global _capture_request_str
    if _capture_request_str is None:
        _capture_request_str = shared_data.SharedString("capture_request", 1024)
    return _capture_request_str


def _handle_capture_telemetry(args, cid, conn):
    """capture_telemetry [seconds, name] — the recorder (recorder.py, its own process since 2026-10-16) records RTI's
    per-tick channels from its before-window (system.xml <recorder before_s>, 5 s by default) before this request to
    `seconds` (1-60) after it into temp_data/captures/<UTC>_<name>.npz
    (the Recordings tab > Captures lists and plots it). RTI does nothing for it: it writes its shared-memory trace every tick anyway.
    The request goes to shared memory (capture_request) with the tick it was asked at. Refused (CAPTURE_REFUSED) when
    no recorder runs. The recorder's activity log says CAPTURE_STARTED / CAPTURE_SAVED (or CAPTURE_REFUSED: one is
    already running)."""
    seconds = args[0] if isinstance(args, (list, tuple)) and len(args) >= 1 else 10.0
    name = args[1] if isinstance(args, (list, tuple)) and len(args) >= 2 else ""
    try:
        seconds = float(seconds)
    except (TypeError, ValueError):
        seconds = float("nan")
    if not (CAPTURE_MIN_S <= seconds <= CAPTURE_MAX_S):
        why = f"the length must be {CAPTURE_MIN_S:g} to {CAPTURE_MAX_S:g} s, not {args[0]!r}"
        _log_exec_reject(cid, "BAD_ARGS", why, command=_fmt_command("capture_telemetry", [seconds, name]))
        return reply(conn, {"id": cid, "status": "error", "code": "BAD_ARGS", "message": why})
    name = safe_capture_name(name)
    if not recorder_alive():
        why = "the recorder is not running (recorder.py; the supervisor restarts it) — nothing was recorded"
        _log_exec_reject(cid, "CAPTURE_REFUSED", why, command=_fmt_command("capture_telemetry", [seconds, name]))
        return reply(conn, {"id": cid, "status": "error", "code": "CAPTURE_REFUSED", "message": why})
    _capture_request().set_json({"seq": str(time.time_ns()), "seconds": seconds, "name": name,
                                 "request_tick": int(shared_data.rti["loop_tick"][0]), "id": cid,
                                 "origin": origin_of(cid)})
    reply(conn, {"id": cid, "status": "ok", "data": {"seconds": seconds, "name": name,
                                                     "folder": str(TEMP_DATA_DIR / "captures")}})
    log_activity(_exec_activity_logger, "EXEC", "info", "CMD_EXECUTED", id=cid,
                 command=_fmt_command("capture_telemetry", [seconds, name]))


def _handle_stop_capture(args, cid, conn):
    """stop_capture — end the running capture now; the recorder saves what it has (CAPTURE_SAVED "stopped early"), or
    says CAPTURE_REFUSED when none runs. Refused here when no recorder runs. 2026-10-16."""
    if not recorder_alive():
        why = "the recorder is not running (recorder.py; the supervisor restarts it)"
        _log_exec_reject(cid, "CAPTURE_REFUSED", why, command="stop_capture")
        return reply(conn, {"id": cid, "status": "error", "code": "CAPTURE_REFUSED", "message": why})
    _capture_request().set_json({"seq": str(time.time_ns()), "action": "stop", "id": cid, "origin": origin_of(cid)})
    reply(conn, {"id": cid, "status": "ok"})
    log_activity(_exec_activity_logger, "EXEC", "info", "CMD_EXECUTED", id=cid, command="stop_capture")


def _handle_get_health(args, cid, conn):
    """get_health — the robot's health summary (utility/health.py): one level and one line per component (the control
    loop, CAN, the drives, the gripper, errors, homing, the executor, the self-collision worker, the processes, disk,
    memory, the CPU temperature, the clock). Open to every client; ~60 ms (it watches the counters advance)."""
    reply(conn, {"id": cid, "status": "ok", "data": assess_health(shared_data, JOINT_NUM, TICK_S, has_gripper=_HAS_CAN_GRIPPER)})


def _handle_get_hardware(args, cid, conn):
    """get_hardware — what the hardware reports (utility/hardware_report.py, 2026-10-18; the first-run check's data):
    per drive its CAN id, scan / live answer, firmware, hardware, serial, supply voltage, temperature, fault flags; the
    gripper's; CAN ids answering that this robot does not use; the CAN interface's counters (`ip`, ~5 ms); the E-stop
    channels, buttons, isolated inputs / outputs. args [0] skips the CAN counters (a poll). Open to every client;
    moves nothing."""
    link = read_can_link_stats(sim_can_interface()) if not args or bool(args[0]) else None
    reply(conn, {"id": cid, "status": "ok", "data": hardware_snapshot(
        shared_data, JOINT_NUM, _HAS_CAN_GRIPPER, _sys["pcb_version"], can_link=link,
        driver_types=cfg.get("motor_driver_type"), gripper_driver_type=cfg.get("gripper_driver_type"))})


_DRIVE_PARAM_STATES = {0: "not read", 1: "read", 2: "unknown", 3: "no answer", 4: "asked"}
_DRIVE_READ_STATES = {0: "idle", 1: "reading", 2: "done"}


def _drive_nodes():
    """The drives' names and CAN nodes: J1..J<n>, then the gripper (a CAN gripper only)."""
    return [(f"J{i + 1}", i) for i in range(JOINT_NUM)] + ([("gripper", JOINT_NUM)] if _HAS_CAN_GRIPPER else [])


def _arg_drive(v):
    """A drive: 1..JOINT_NUM for a joint, JOINT_NUM + 1 for the CAN gripper -> its CAN node (0-based)."""
    n = len(_drive_nodes())
    if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= n:
        raise ValueError(f"a drive 1..{n} ({JOINT_NUM + 1} = the gripper)" if _HAS_CAN_GRIPPER else f"a joint 1..{n}")
    return v - 1


def _handle_read_drive_parameters(args, cid, conn):
    """read_drive_parameters [drive] — read every parameter of one drive (1..JOINT_NUM, JOINT_NUM + 1 = the CAN
    gripper) or of all (no argument): RTI asks one parameter every other poll slot (utility/drive_params.py; ~5 s for
    all, under 1 s for one), the frames per tick unchanged. get_drive_parameters reports the progress and the values.
    Open to every client, any mode; moves nothing, changes nothing (2026-11-16)."""
    if len(args) > 1:
        msg = f"read_drive_parameters takes at most one drive, got {len(args)} arguments"
        _log_exec_reject(cid, "BAD_ARGS", msg, command="read_drive_parameters")
        return reply(conn, {"id": cid, "status": "error", "code": "BAD_ARGS", "message": msg})
    try:
        node = _arg_drive(args[0]) if args else -1
    except ValueError as e:
        msg = f"read_drive_parameters: {args[0]!r} — expected {e}"
        _log_exec_reject(cid, "BAD_ARGS", msg, command="read_drive_parameters")
        return reply(conn, {"id": cid, "status": "error", "code": "BAD_ARGS", "message": msg})
    _answered(conn, cid, _fmt_command("read_drive_parameters", args), f"read_params:{node}")


def _handle_get_drive_parameters(args, cid, conn):
    """get_drive_parameters [drive] — what the last read found (shared memory, utility/drive_params.py): the read's
    progress, and per drive when its read finished and each parameter's number, name, value and state (read / not read
    / unknown to its firmware / no answer / asked). Open to every client; moves nothing (2026-11-16)."""
    from utility.drive_params import SLOTS, catalogue
    try:
        only = _arg_drive(args[0]) if args else None
    except ValueError as e:
        msg = f"get_drive_parameters: {args[0]!r} — expected {e}"
        _log_exec_reject(cid, "BAD_ARGS", msg, command="get_drive_parameters")
        return reply(conn, {"id": cid, "status": "error", "code": "BAD_ARGS", "message": msg})
    rti = shared_data.rti
    vals, states, prog, times = (rti["drive_params"], rti["drive_params_state"], rti["drive_params_read"],
                                 rti["drive_params_time"])
    names = catalogue()
    reading = int(prog[3])
    drives = {}
    for label, node in _drive_nodes():
        if only is not None and node != only:
            continue
        t = float(times[node])
        drives[label] = {
            "read_utc": (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t)) if t > 0 else None),
            "parameters": [{"number": num, "name": name,
                            "value": (float(vals[node * SLOTS + num]) if int(states[node * SLOTS + num]) == 1
                                      else None),
                            "state": _DRIVE_PARAM_STATES.get(int(states[node * SLOTS + num]), "not read")}
                           for num, name in names.items()]}
    label_of = {node: label for label, node in _drive_nodes()}
    reply(conn, {"id": cid, "status": "ok", "data": {
        "read": {"state": _DRIVE_READ_STATES.get(int(prog[0]), "idle"), "done": int(prog[1]), "total": int(prog[2]),
                 "drive": label_of.get(reading) if reading >= 0 else None},
        "drives": drives}})


_drive_capture_seq = [0]        # the number given to each on-demand drive capture (start_drive_capture)


def _handle_start_drive_capture(args, cid, conn):
    """start_drive_capture drive [signals, divider, trigger, level, pretrigger, timeout_s] — ONE capture inside a
    drive, at its control loop's rate (utility/drive_capture.py request(); 2026-11-30, TODO/gains_tuning_plan.md T0):
    three signals (SIGNAL_TABLE names; the first is the trigger's channel), control loops per sample, the trigger
    ("now", or "rising" / "falling" through `level`, in the first signal's raw int16 units), samples kept from before
    it, and how long to wait for the trigger. RTI sets it up and reads it out paced in the poll slot (the frames per
    tick unchanged; ~4 s for 1024 samples); get_drive_capture reports the state and the samples. That drive's own
    fault capture is off meanwhile. Open to every client, any mode; moves nothing. -> {request}."""
    from utility.drive_capture import LENGTH, SIGNAL_TABLE, TRIGGER_NAMES
    cmd = "start_drive_capture"
    if not 1 <= len(args) <= 7:
        return _bad_args(cid, conn, cmd, f"{cmd} takes a drive and up to six settings, got {len(args)} argument(s)")
    signals = args[1] if len(args) > 1 and args[1] is not None else ["iq_setpoint", "iq", "velocity_16"]
    divider = args[2] if len(args) > 2 and args[2] is not None else 1
    trigger = args[3] if len(args) > 3 and args[3] is not None else "now"
    level = args[4] if len(args) > 4 and args[4] is not None else 0
    pretrigger = args[5] if len(args) > 5 and args[5] is not None else 0
    timeout_s = args[6] if len(args) > 6 and args[6] is not None else 10.0

    def whole(v, lo, hi):
        return not isinstance(v, bool) and isinstance(v, int) and lo <= v <= hi

    try:
        node = _arg_drive(args[0])
    except ValueError as e:
        return _bad_args(cid, conn, cmd, f"{cmd}: {args[0]!r} — expected {e}")
    if (not isinstance(signals, (list, tuple)) or len(signals) != 3
            or not all(isinstance(x, str) and x in SIGNAL_TABLE for x in signals)):
        return _bad_args(cid, conn, cmd, f"{cmd}: signals {signals!r} — expected three of {', '.join(SIGNAL_TABLE)}")
    if not whole(divider, 1, 65535):
        return _bad_args(cid, conn, cmd, f"{cmd}: divider {divider!r} — expected a whole number 1..65535")
    if not isinstance(trigger, str) or trigger not in TRIGGER_NAMES:
        return _bad_args(cid, conn, cmd, f"{cmd}: trigger {trigger!r} — expected one of {', '.join(TRIGGER_NAMES)}")
    if not whole(level, -32768, 32767):
        return _bad_args(cid, conn, cmd, f"{cmd}: level {level!r} — expected a whole number -32768..32767")
    if not whole(pretrigger, 0, LENGTH - 1):
        return _bad_args(cid, conn, cmd, f"{cmd}: pretrigger {pretrigger!r} — expected a whole number 0..{LENGTH - 1}")
    if (isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or timeout_s != timeout_s
            or not 0.1 <= timeout_s <= 120.0):
        return _bad_args(cid, conn, cmd, f"{cmd}: timeout {timeout_s!r} — expected 0.1..120 seconds")
    _drive_capture_seq[0] = (_drive_capture_seq[0] % 1_000_000) + 1
    req = _drive_capture_seq[0]
    ids = [SIGNAL_TABLE[x][0] for x in signals]
    _answered(conn, cid, _fmt_command(cmd, args),
              f"drive_capture:{node}:{ids[0]}:{ids[1]}:{ids[2]}:{divider}:{TRIGGER_NAMES[trigger]}:{level}:"
              f"{pretrigger}:{int(round(timeout_s * 1000))}:{req}", data={"request": req})


def _handle_get_drive_capture(args, cid, conn):
    """get_drive_capture — the on-demand capture as RTI published it (shared memory; utility/drive_capture.py
    scope_report): its state (idle / arming / waiting / reading / done / timeout / failed), the request's number, the
    drive, and — when it is done — the three channels in their units with each sample's time (0 at the trigger). Open
    to every client; moves nothing (2026-11-30)."""
    from utility.drive_capture import scope_report
    if args:
        return _bad_args(cid, conn, "get_drive_capture", f"get_drive_capture takes no argument, got {len(args)}")
    rep = scope_report(shared_data.rti["drive_scope"], shared_data.rti["drive_scope_meta"])
    label_of = {node: label for label, node in _drive_nodes()}
    rep["drive"] = label_of.get(rep.pop("node"), None) if rep["state"] != "idle" else None
    ended = rep.pop("ended")
    rep["ended_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ended)) if ended > 0 else None
    reply(conn, {"id": cid, "status": "ok", "data": rep})


_encoder_table_seq = [0]        # the number given to each encoder table write / read


def _encoder_table_request():
    _encoder_table_seq[0] = (_encoder_table_seq[0] % 1_000_000) + 1
    return _encoder_table_seq[0]


def _handle_write_encoder_table(args, cid, conn):
    """write_encoder_table drive entries — an encoder table (128 whole numbers, 1/16 count of the motor shaft) into a
    joint drive's RAM: written, read back, taken by the drive, the table in force compared (utility/encoder_table.py;
    drive firmware 112; 2026-12-10). Only with the arm disabled (the rule; RTI checks again). RTI does it paced in the
    poll slot, about 1 s; get_encoder_table reports the outcome. Kept by the drive only after save_drive_config.
    -> {request}."""
    from utility.encoder_table import problem
    cmd = "write_encoder_table"
    if len(args) != 2:
        return _bad_args(cid, conn, cmd, f"{cmd} needs a drive and the entries, got {len(args)} argument(s)")
    try:
        node = _arg_drive(args[0])
    except ValueError as e:
        return _bad_args(cid, conn, cmd, f"{cmd}: {args[0]!r} — expected {e}")
    if node >= JOINT_NUM:
        return _bad_args(cid, conn, cmd, f"{cmd}: an encoder table is written to a joint's drive only")
    why = problem(args[1])
    if why:
        return _bad_args(cid, conn, cmd, f"{cmd}: {why}")
    req = _encoder_table_request()
    entries = ",".join(str(int(v)) for v in args[1])
    _answered(conn, cid, f"{cmd}({args[0]}, {len(args[1])} entries)", f"encoder_table:write:{node}:{req}:{entries}",
              data={"request": req})


def _handle_read_encoder_table(args, cid, conn):
    """read_encoder_table drive — read the encoder table in force in a drive, and whether it was written by a host and
    is in use (utility/encoder_table.py; 2026-12-10). RTI reads it paced in the poll slot, under 1 s; get_encoder_table
    reports it. Open to every client, any mode; moves nothing, changes nothing. -> {request}."""
    cmd = "read_encoder_table"
    if len(args) != 1:
        return _bad_args(cid, conn, cmd, f"{cmd} needs one drive, got {len(args)} argument(s)")
    try:
        node = _arg_drive(args[0])
    except ValueError as e:
        return _bad_args(cid, conn, cmd, f"{cmd}: {args[0]!r} — expected {e}")
    req = _encoder_table_request()
    _answered(conn, cid, _fmt_command(cmd, args), f"encoder_table:read:{node}:{req}", data={"request": req})


def _handle_get_encoder_table(args, cid, conn):
    """get_encoder_table — the last encoder table write or read as RTI published it (shared memory;
    utility/encoder_table.py report): its state (idle / running / done / refused / mismatch / failed), the request's
    number, the drive, what it was (write / read), the drive's parameter 102 in a number and in words, whether the
    table is a host's and in use, and the 128 entries read from the drive. Open to every client; moves nothing
    (2026-12-10)."""
    from utility.encoder_table import report
    if args:
        return _bad_args(cid, conn, "get_encoder_table", f"get_encoder_table takes no argument, got {len(args)}")
    rep = report(shared_data.rti["encoder_table"], shared_data.rti["encoder_table_meta"])
    label_of = {node: label for label, node in _drive_nodes()}
    rep["drive"] = label_of.get(rep.pop("node"), None) if rep["state"] != "idle" else None
    ended = rep.pop("ended")
    rep["ended_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ended)) if ended > 0 else None
    reply(conn, {"id": cid, "status": "ok", "data": rep})


def _arg_number_value(number, value):
    """(number, value) checks of the writes: a whole parameter number, a finite numeric value."""
    if isinstance(number, bool) or not isinstance(number, int):
        raise ValueError("a whole parameter number")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value or value in (float("inf"),
                                                                                                     float("-inf")):
        raise ValueError("a finite number")
    return number, value


def _bad_args(cid, conn, command, msg):
    _log_exec_reject(cid, "BAD_ARGS", msg, command=command)
    return reply(conn, {"id": cid, "status": "error", "code": "BAD_ARGS", "message": msg})


def _handle_write_drive_parameter(args, cid, conn):
    """write_drive_parameter drive number value — one drive-only parameter (utility/drive_params.DRIVE_EDITABLE) into
    the drive's RAM, read back after; only with the arm disabled (the rule; RTI checks again). Kept by the drive only
    after save_drive_config (2026-11-16)."""
    from utility.drive_params import DRIVE_EDITABLE, JOINTS_ONLY
    if len(args) != 3:
        return _bad_args(cid, conn, "write_drive_parameter", f"write_drive_parameter needs drive, number, value; got "
                                                             f"{len(args)} argument(s)")
    try:
        node = _arg_drive(args[0])
        number, value = _arg_number_value(args[1], args[2])
    except ValueError as e:
        return _bad_args(cid, conn, "write_drive_parameter", f"write_drive_parameter: {list(args)} — expected {e}")
    if number not in DRIVE_EDITABLE:
        return _bad_args(cid, conn, "write_drive_parameter", f"parameter {number} is not one written to a drive here "
                                                             f"(the gains and limits RTI sends: set_pid_gains / "
                                                             f"save_drive_parameter_to_xml; the rest is read-only)")
    if number in JOINTS_ONLY and node < JOINT_NUM:          # T8 (2026-12-01): RTI sends a joint's speed estimate
        return _bad_args(cid, conn, "write_drive_parameter", f"parameter {number} of a joint is sent by RTI from the "
                                                             f"robot XML: set_pid_gains (speed_est / speed_est_kind) "
                                                             f"changes it, save_drive_parameter_to_xml keeps it")
    if float(value) != int(value) or not -2 ** 31 <= int(value) < 2 ** 31:
        return _bad_args(cid, conn, "write_drive_parameter", f"parameter {number} takes a whole number, not {value!r}")
    _answered(conn, cid, _fmt_command("write_drive_parameter", args), f"write_param:{node}:{number}:{int(value)}")


def _handle_save_drive_config(args, cid, conn):
    """save_drive_config drive — the drive stores its WHOLE working config in its flash (one save command: what RTI sent
    too); only with the arm disabled; it does not answer for up to ~1 s meanwhile (2026-11-16)."""
    if len(args) != 1:
        return _bad_args(cid, conn, "save_drive_config", f"save_drive_config needs one drive, got {len(args)}")
    try:
        node = _arg_drive(args[0])
    except ValueError as e:
        return _bad_args(cid, conn, "save_drive_config", f"save_drive_config: {args[0]!r} — expected {e}")
    _answered(conn, cid, _fmt_command("save_drive_config", args), f"save_drive:{node}")


def _handle_save_drive_parameter_to_xml(args, cid, conn):
    """save_drive_parameter_to_xml drive number value — one of the gains / limits RTI sends (8-17; 51, a joint's speed
    estimate, since T8 2026-12-01; 50, its kind, since 2026-12-03) into the robot XML's joint (or the gripper XML),
    editing only that number in the
    text (every comment kept), after a copy of the file in temp_data/xml_backups/ (never over another copy, review G6);
    the file is parsed again and put back unless that one value changed and the robot's start-up check finds no new
    error (_saved_xml_problem, review G4 / G5 2026-12-20: ANY failure after the write puts it back). 15-17 are saved as
    whole numbers: one that rounds to 0 is refused (15 / 16: RTI would not start; 17: 0 = no voltage limit). The next
    start uses it (set_pid_gains applies a joint's live). Any mode (2026-11-16)."""
    from utility.drive_params import (JOINTS_ONLY, XML_KEYS, XML_TAGS, joints_only_problem, xml_set_value,
                                      xml_text)
    if len(args) != 3:
        return _bad_args(cid, conn, "save_drive_parameter_to_xml", f"save_drive_parameter_to_xml needs drive, number, "
                                                                   f"value; got {len(args)} argument(s)")
    try:
        node = _arg_drive(args[0])
        number, value = _arg_number_value(args[1], args[2])
    except ValueError as e:
        return _bad_args(cid, conn, "save_drive_parameter_to_xml", f"save_drive_parameter_to_xml: {list(args)} — "
                                                                   f"expected {e}")
    if number not in XML_TAGS:
        return _bad_args(cid, conn, "save_drive_parameter_to_xml", f"parameter {number} is not one RTI sends from the "
                                                                   f"XML (8-17, 50, 51)")
    if number in JOINTS_ONLY and node >= JOINT_NUM:
        return _bad_args(cid, conn, "save_drive_parameter_to_xml", f"parameter {number}: RTI sends it to the joints "
                                                                   f"only — the gripper XML has no place for it")
    why = joints_only_problem(number, value) if number in JOINTS_ONLY else None
    if why:
        return _bad_args(cid, conn, "save_drive_parameter_to_xml", f"parameter {number}: {value!r} — {why}")
    if value < 0 or (number in (15, 16) and value <= 0):
        return _bad_args(cid, conn, "save_drive_parameter_to_xml", f"parameter {number}: {value!r} — expected "
                                                                   f"{'above 0' if number in (15, 16) else '0 or more'}")
    # What the XML will hold (review G4, 2026-12-20): 15-17 are written as whole numbers, and a fraction rounded to 0 —
    # a velocity limit or Ilim the robot refuses to start with, or a voltage limit that means NO limit — was saved.
    written = xml_text(number, value)
    if number in (15, 16) and float(written) <= 0:
        return _bad_args(cid, conn, "save_drive_parameter_to_xml", f"parameter {number}: {value!r} is written as a "
                                                                   f"whole number, {written} — expected 1 or more")
    if number == 17 and value != 0 and float(written) == 0:
        return _bad_args(cid, conn, "save_drive_parameter_to_xml", f"parameter 17: {value!r} is written as a whole "
                                                                   f"number of mV, 0, which means no limit (the supply "
                                                                   f"voltage) — give 0 for that, or 1 mV or more")
    gripper = node >= JOINT_NUM
    path = _GRIPPER_XML if gripper else Path(str(_sys['robot_xml_path']))
    key = f"{'gripper' if gripper else 'motor'}_{XML_KEYS[number]}"
    try:
        with edit_lock(path):                          # one edit at a time across processes (review D10)
            # Review C8 (2026-11-20): compared with the file as it is NOW, not with the configuration this executor
            # started with — a second save was refused "<the first key> changed too" until the executor restarted.
            before_cfg = read_XML2.load_full_robot_config(str(_sys['robot_xml_path']), grippers_dir=GRIPPERS_DIR,
                                                          active_gripper=_sys['active_gripper'])
            before_text = path.read_text()
            after_text = xml_set_value(before_text, XML_TAGS[number], written, joint_id=None if gripper else node)
            backup = write_backup(TEMP_DATA_DIR / "xml_backups", path.stem,
                                  time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()), before_text)       # review G6
            write_atomic(path, after_text)
            problem = _saved_xml_problem(before_cfg, key, None if gripper else node, float(written))
            if problem:
                # Review G5 (2026-12-20): ANY failure after the write puts the file back — a re-read that raised left
                # the new value in the file while the answer said "not saved".
                try:
                    write_atomic(path, before_text)
                    back = "the file is back as it was"
                except OSError as e:
                    back = f"AND putting the file back failed ({e}): {backup.name} in temp_data/xml_backups/ holds it"
                return reply(conn, {"id": cid, "status": "error", "code": "INTERNAL",
                                    "message": f"save_drive_parameter_to_xml: not saved, {problem} ({back})"})
    except (OSError, ValueError) as e:
        return reply(conn, {"id": cid, "status": "error", "code": "INTERNAL",
                            "message": f"save_drive_parameter_to_xml: not saved: {e}"})
    if key in _pd_default:                             # what set_joint_stiffness goes back to
        with _pd_lock:
            _pd_default[key][node] = float(xml_text(number, value))
    log_tcp.info("saved %s = %s to %s (backup %s) — the next start uses it", key, xml_text(number, value), path.name,
                 backup.name)
    reply(conn, {"id": cid, "status": "ok", "data": {"file": path.name, "key": key, "value": float(xml_text(number,
                                                                                                         value)),
                                                     "backup": backup.name}})


def _gripper_change_refused(command, args, cid, conn):
    """The executor's own checks of begin_gripper_change: no arguments (any tool, with or without a drive, since P2b
    2026-11-18 — RTI checks the rest). -> True when it replied (refused)."""
    if args:
        _bad_args(cid, conn, command, f"{command} takes no arguments")
        return True
    return False


def _handle_begin_gripper_change(args, cid, conn):
    """begin_gripper_change -> RTI's gripper_change:1 (the Change-gripper mode, TODO/live_gripper_swap_plan.md P1,
    2026-11-17): the arm disabled and holding its homing while the gripper is swapped. RTI checks the rest."""
    if not _gripper_change_refused("begin_gripper_change", args, cid, conn):
        _answered(conn, cid, "begin_gripper_change", "gripper_change:1")


def _gripper_tool_ids():
    """{tool id: [gripper file names]} of the gripper XMLs that declare a <tool_id> (the proposal while changing)."""
    import xml.etree.ElementTree as _ET  # nosec B405 — our own gripper files
    out = {}
    for path in sorted(Path(GRIPPERS_DIR).glob("*.xml")):
        try:
            text = (_ET.parse(path).getroot().findtext("tool_id") or "").strip()     # nosec B314 — our own files
        except (OSError, _ET.ParseError):
            continue
        if text.isdigit():
            out.setdefault(int(text), []).append(path.stem)
    return out


_TOOL_FILES = None          # read once, when the first status needs a proposal


def _gripper_proposal(drive_id):
    """The gripper files whose <tool_id> is the fitted drive's (none for 0 / unknown)."""
    global _TOOL_FILES
    if drive_id is None or drive_id <= 0:
        return []
    if _TOOL_FILES is None:
        _TOOL_FILES = _gripper_tool_ids()
    return list(_TOOL_FILES.get(int(drive_id), []))


def _arg_gripper_file(v):
    """A gripper file's name (grippers/<name>.xml exists), or ValueError."""
    if not isinstance(v, str) or not v or "/" in v or "\\" in v or v.startswith(".") \
            or not (Path(GRIPPERS_DIR) / f"{v}.xml").is_file():
        raise ValueError(f"{v!r} is not a gripper file in grippers/")
    return v


def _save_active_gripper(name):
    """config/system.xml's <active_gripper> = name: only that value edited (comments kept), a backup first, the file
    read again and put back unless it reads the new name. -> (None or why not, the text before or None)."""
    import re as _re
    path = Path(SYSTEM_XML)
    try:
        with edit_lock(path):                          # the read, the edit and the check as one (review D10)
            before = path.read_text()
            why = _write_active_gripper(path, name, before, _re)
    except OSError as e:
        return f"system.xml not changed: {e}", None
    return why, (None if why else before)


def _write_active_gripper(path, name, before, _re):
    """_save_active_gripper's write: -> None or why not (the file as it was)."""
    try:
        if len(_re.findall(r"<active_gripper>[^<]*</active_gripper>", before)) != 1:
            return "system.xml has not exactly one <active_gripper>"
        after = _re.sub(r"<active_gripper>[^<]*</active_gripper>", f"<active_gripper>{name}</active_gripper>", before)
        write_backup(TEMP_DATA_DIR / "xml_backups", "system", time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()),
                     before)                           # never over another copy (review G6, 2026-12-20)
        write_atomic(path, after)                      # under _save_active_gripper's edit lock (review D10)
        read_XML2.load_system_config(SYSTEM_XML, ROBOTS_DIR)            # the file still parses as a whole
        # its own <active_gripper> (2026-11-18: not the parser's answer, which a test's RCB_ACTIVE_GRIPPER replaces)
        if (read_XML2.ET.parse(str(path)).getroot().findtext("active_gripper") or "").strip() != name:  # nosec B314
            write_atomic(path, before)                 # put back (the lock is held: never _put_back_system_xml here)
            return "system.xml did not read back the new gripper (it is back as it was)"
    except (OSError, ValueError, KeyError, read_XML2.ET.ParseError) as e:
        return f"system.xml not changed: {e}"
    return None


def _put_back_system_xml(before):
    """system.xml back to `before` (a temporary file, then a rename), under its edit lock (review D10 — never call it
    while holding that lock). -> None or why not."""
    path = Path(SYSTEM_XML)
    try:
        with edit_lock(path):
            write_atomic(path, before)
    except OSError as e:
        return str(e)
    return None


# Set when another gripper was applied in RTI (or its apply failed): this process still holds the old gripper's model
# until it restarts, so enable and queued moves are refused (2026-11-18 review A3). The text says why.
_gripper_swap_pending = None


def _restart_for_gripper(delay_s=1.0):
    """The executor, the self-collision worker and the dashboard restart with the new <active_gripper>
    (tools/restart_gui_and_executor.sh --with-self-collision, detached: it signals this process too; the supervisor
    respawns them; RTI is untouched and keeps the arm and its homing). After `delay_s`, so the reply goes out first."""
    import subprocess  # nosec B404 — our own restart script, no shell input from outside
    script = PROJECT_ROOT / "tools" / "restart_gui_and_executor.sh"
    log = TEMP_DATA_DIR / "gripper_swap_restart.log"
    cmd = f"sleep {float(delay_s):g}; exec bash {script} --with-self-collision"
    with open(log, "w") as out:
        subprocess.Popen(["bash", "-c", cmd], stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         start_new_session=True, cwd=str(PROJECT_ROOT))  # nosec B603 B607 — our own script


def _handle_end_gripper_change(args, cid, conn):
    """end_gripper_change [gripper [removed]] -> RTI's gripper_change:0[:<gripper>:<0/1>]: ends the Change-gripper
    mode once the gripper answers. `gripper`: another gripper file -> RTI applies it live (P2a,
    TODO/live_gripper_swap_plan.md), then system.xml's <active_gripper> is saved and the executor, the self-collision
    worker and the dashboard restart with it (RTI keeps the arm and its homing) — see _swap_gripper for the order and
    the failures (GRIPPER_SWAP_FAILED). `removed`: the gripper left the flange -> J5 + J6 not homed (J6's Hall magnet is
    on the gripper side). Replies {"gripper", "restart"} after the outcome."""
    if len(args) > 2:
        return _bad_args(cid, conn, "end_gripper_change", "end_gripper_change takes gripper and removed")
    # any tool, with or without a drive (P2b, 2026-11-18): RTI decides whether a drive must answer
    name = args[0] if args else None
    removed = args[1] if len(args) > 1 else False
    try:
        name = None if name is None else _arg_gripper_file(name)
        if not isinstance(removed, bool) and removed not in (0, 1):
            raise ValueError(f"removed is True / False, not {removed!r}")
    except ValueError as e:
        return _bad_args(cid, conn, "end_gripper_change", f"end_gripper_change: {e}")
    if name is None or name == cfg.get("gripper_name"):
        _answered(conn, cid, "end_gripper_change", f"gripper_change:0:{name or ''}:{1 if removed else 0}",
                  data={"gripper": cfg.get("gripper_name"), "restart": False})
        return
    _reply_answer(conn, cid, "end_gripper_change", _swap_gripper(name, removed, cid),
                  {"gripper": name, "restart": True})


def _swap_gripper(name, removed, cid):
    """Another gripper (P2a; the order since 2026-11-18, review A3): system.xml saved FIRST, so it never disagrees with
    what RTI runs across a restart; then RTI applies it (a refusal puts the old file back); then the executor, the
    self-collision worker and the dashboard restart with it. From the apply on, enable and queued moves are refused
    here (_gripper_swap_pending). -> None, or the refusal {"code", "message"} naming the step that failed."""
    global _gripper_swap_pending
    why, before = _save_active_gripper(name)
    if why:
        return {"code": "GRIPPER_SWAP_FAILED", "message": f"{name} not applied, nothing changed: {why}"}
    refusal = ask_rti(f"gripper_change:0:{name}:{1 if removed else 0}", cid)
    state = float(shared_data.rti["gripper_change"][0])
    if refusal is not None and refusal["code"] == "RTI_NOT_RUNNING" and state < 0.5:
        refusal = None                                # its answer was lost, but RTI ended the change: applied
    if refusal is not None:
        undo = _put_back_system_xml(before)
        refusal = dict(refusal)
        refusal["message"] += (" (system.xml is back as it was)" if undo is None else
                               f" (system.xml still names {name} and could not be put back: {undo} — fix it before "
                               f"the next restart)")
        return refusal
    deadline = time.monotonic() + 1.0                 # RTI applies it over three ticks, then ends the change
    while time.monotonic() < deadline and 0.5 <= state < 1.5:
        time.sleep(0.01)
        state = float(shared_data.rti["gripper_change"][0])
    if state >= 0.5:
        failed = state >= 1.5
        _gripper_swap_pending = (f"applying {name} failed in RTI — restart the robot service" if failed else
                                 f"RTI did not finish applying {name} within 1 s — restart the robot service")
        log_tcp.error("end_gripper_change: %s; system.xml names %s", _gripper_swap_pending, name)
        return {"code": "GRIPPER_SWAP_FAILED",
                "message": f"{_gripper_swap_pending} (RTI.log says why; system.xml already names {name}, the gripper "
                           f"fitted). The arm cannot be enabled until then."}
    _gripper_swap_pending = (f"the gripper was changed to {name}: the executor restarts with it — connect again in a "
                             f"few seconds")
    try:
        _restart_for_gripper()
    except OSError as e:
        _gripper_swap_pending = (f"{name} was applied and saved, but the executor's restart did not start ({e}) — "
                                 f"restart the robot service")
        log_tcp.error("end_gripper_change: %s", _gripper_swap_pending)
        return {"code": "GRIPPER_SWAP_FAILED", "message": _gripper_swap_pending + ". Until then enable and moves are "
                                                                                  "refused."}
    log_tcp.info("end_gripper_change: %s applied in RTI and saved in system.xml; the executor, the self-collision "
                 "worker and the dashboard restart now", name)
    return None


def _handle_store_gripper_tool_id(args, cid, conn):
    """store_gripper_tool_id — store the active gripper XML's <tool_id> in the gripper's drive (its parameter 1 and a
    flash save; utility/drive_checks.py, 2026-11-17). The arm disabled (the rule; RTI checks again, and that the drive's
    flash can keep it). Replies {"tool_id": n, "tool": its name}."""
    from utility.drive_checks import tool_name
    if args:
        return _bad_args(cid, conn, "store_gripper_tool_id", "store_gripper_tool_id takes no arguments")
    if not _HAS_CAN_GRIPPER:
        msg = "no CAN gripper: a tool id is stored in a gripper's drive"
        _log_exec_reject(cid, "NO_GRIPPER", msg, command="store_gripper_tool_id")
        return reply(conn, {"id": cid, "status": "error", "code": "NO_GRIPPER", "message": msg})
    tool = cfg.get("gripper_tool_id")
    if tool is None:
        return _bad_args(cid, conn, "store_gripper_tool_id",
                         f"the gripper XML ({cfg.get('gripper_name')}) declares no <tool_id> to store")
    _answered(conn, cid, "store_gripper_tool_id", f"tool_id:{tool}", data={"tool_id": tool, "tool": tool_name(tool)})


def _handle_identify_arm(args, cid, conn):
    """identify_arm — this arm plays a short tune through one motor ("which arm is this?"; utility/sound.py,
    2026-11-17). RTI refuses when <sound><identify> is off or the drives do not hold (motors off, flashing,
    starting). Open to every client."""
    _answered(conn, cid, "identify_arm", "sound:identify")


def mastering_offsets(store_path=None, arms_path=None):
    """(each arm joint's home offset as the next homing of the CONNECTED arm takes it — rad, the arm's label) or (None,
    why): the arm named by its drives' board ids in shared memory (the arm table, robotics/homing_arms), its saved
    values from the Mastering tab's store (robotics/mastering.offset_for, per tool for J5 / J6) — the same choice
    RTI's homing makes (HomingArms.mastered_offset)."""
    import robotics.homing_arms as ha
    import robotics.mastering as ms
    table = ha.load_table(str(arms_path or TEMP_DATA_DIR / "homing_arms.json"))
    ids, cal = shared_data.motor["motor_board_id"], shared_data.motor["motor_calibration_id"]
    boards = {j: ha.board_text(int(ids[j])) for j in range(JOINT_NUM)}
    cals = {j: int(cal[j]) or None for j in range(JOINT_NUM)}
    rec = ha.recognise_boards(table, boards, cals)
    arm = next((a for a in table["arms"] if a["id"] == rec["arm"]), None) if rec["kind"] == "known" else None
    if arm is None or not arm.get("uid"):
        return None, f"no known arm: {rec['text']}"
    store = ms.load_store(str(store_path or TEMP_DATA_DIR / "mastering.json"))
    per_tool = ms.per_tool_joints(cfg, JOINT_NUM)
    keys = [ms.joint_key(j, per_tool, str(cfg.get("gripper_name") or "")) for j in range(JOINT_NUM)]
    files = [float(cfg["home_offset"][j]) for j in range(JOINT_NUM)]
    return ms.offsets_now(store, arm["uid"], keys, files), ha.arm_label(arm)


def _handle_apply_mastering(args, cid, conn):
    """apply_mastering — the connected arm's saved home offsets applied NOW (2026-11-29, the user: "applied once we
    press save on that mastering tab ... at once in idle"): mastering_offsets() -> RTI's apply_home_offsets, which
    re-sets the references of the joints whose offset changes (homed and still; IDLE only — COMMAND_RULES). Replies
    {"arm", "changed": {"J6": [from_rad, to_rad], ...}} (from = rti['home_offset_used'] before)."""
    if args:
        return _bad_args(cid, conn, "apply_mastering", f"apply_mastering takes no arguments, got {len(args)}")
    offsets, label = mastering_offsets()
    if offsets is None:
        _log_exec_reject(cid, "REJECTED", f"apply_mastering: {label}", command="apply_mastering")
        return reply(conn, {"id": cid, "status": "error", "code": "REJECTED",
                            "message": f"Not applied: {label} — home the arm (System Info > Arms (homing) learns it)"})
    used = [float(v) for v in shared_data.rti["home_offset_used"][:JOINT_NUM]]
    changed = {f"J{j + 1}": [used[j], offsets[j]] for j in range(JOINT_NUM) if abs(offsets[j] - used[j]) > 1e-9}
    _answered(conn, cid, "apply_mastering", {"msg": "apply_home_offsets", "offsets": offsets},
              data={"arm": label, "changed": changed})


def _tune_text(cid, conn, command, notes):
    """A tune's text for RTI's sound:tune: message, or None after a BAD_ARGS reply (utility/sound.tune_events'
    checks)."""
    from utility.sound import encode, tune_events
    try:
        return encode(tune_events(notes))
    except ValueError as e:
        _bad_args(cid, conn, command, f"{command}: {e}")
        return None


def _handle_beep(args, cid, conn):
    """beep [freq_hz [duration_s]] — one tone through the playing motor (880 Hz, 0.2 s by default; 20-3000 Hz,
    0.02-5 s), on the d axis (utility/sound.PROGRAMS_AXIS). A program's sound: <sound><programs> (2026-11-17)."""
    if len(args) > 2:
        return _bad_args(cid, conn, "beep", f"beep takes freq_hz and duration_s, got {len(args)} arguments")
    freq = args[0] if args else 880.0
    dur = args[1] if len(args) > 1 else 0.2
    tune = _tune_text(cid, conn, "beep", [(freq, dur)])
    if tune is not None:
        _answered(conn, cid, _fmt_command("beep", args), f"sound:tune:{tune}")


def _handle_play_tune(args, cid, conn):
    """play_tune notes — up to 30 [note or Hz, seconds] (a note name such as "A4", 0 = a rest); the drive plays them
    in order with its own timing. A program's sound: <sound><programs> (2026-11-17)."""
    notes = args[0] if len(args) == 1 and isinstance(args[0], list) else args
    tune = _tune_text(cid, conn, "play_tune", notes)
    if tune is not None:
        _answered(conn, cid, "play_tune", f"sound:tune:{tune}")


def _handle_play_sound(args, cid, conn):
    """play_sound name — a tune of the robot's library (utility/sound.TUNES) as a program's sound (<sound><programs>):
    on the robot's sound axis at rest, on d in EXEC / JOG / RTI / SOFT_RTI (RTI decides; 2026-11-17)."""
    from utility.sound import TUNES
    if len(args) != 1 or not isinstance(args[0], str) or args[0] not in TUNES:
        return _bad_args(cid, conn, "play_sound", f"play_sound takes one tune name: {', '.join(TUNES)}")
    _answered(conn, cid, "play_sound", f"sound:play:{args[0]}")


def _sound_drive_problem(d):
    """None when `d` is a joint's drive (1 for J1 .. JOINT_NUM), else why not. Only a JOINT's drive plays (2026-11-24,
    the user): the CAN gripper's runs in controller mode 7 and the firmware plays sound only in modes 1-4 — a
    <sound><node> left on it silenced every robot sound (2026-11-22 .. 24)."""
    if (isinstance(d, bool) or not isinstance(d, (int, float)) or d != d or d in (float("inf"), float("-inf"))
            or d != int(d)):
        return f"set_sound: drive is 1-{JOINT_NUM} (1 is J1), not {d!r}"
    if _HAS_CAN_GRIPPER and d == JOINT_NUM + 1:
        return (f"set_sound: the gripper's drive plays no sound (it runs in controller mode 7; sounds play in modes "
                f"1-4) — choose a joint, drive 1-{JOINT_NUM}")
    if not 1 <= d <= JOINT_NUM:
        return f"set_sound: drive is 1-{JOINT_NUM} (1 is J1), not {d!r}"
    return None


def _handle_set_sound(args, cid, conn):
    """set_sound {setting: value, ...} — the sound's settings (utility/sound.py SETTINGS): saved in config/system.xml's
    <sound> (only those values edited, every comment kept; the edited text must read back the values before it is
    written; a copy in temp_data/xml_backups/ first), then passed to RTI (2026-11-17)."""
    from config.xml_parser.system import _parse_sound
    from utility.sound import SETTINGS, SWITCHES, TUNE_SETTINGS, TUNES, set_values_in_block, sound_text
    if not isinstance(args, dict) or not args:
        return _bad_args(cid, conn, "set_sound", "set_sound needs settings by name, for example {'error': 0}")
    # The drive that plays is `drive` since command protocol 4 (2026-11-22, review P1, the user: "drive sounds ok"):
    # 1 for J1 up to the last joint, one more for a CAN gripper — like the drive-parameter commands. It was `node`,
    # counted from 0; system.xml's <sound><node> and RTI keep the 0-based node, converted here.
    n_drives = JOINT_NUM                               # joints only: _sound_drive_problem (2026-11-24)
    if "node" in args:
        return _bad_args(cid, conn, "set_sound", f"set_sound: 'node' is 'drive' since command protocol 4 — 1 for J1 up "
                                                 f"to {n_drives} (the last joint)")
    if "drive" in args:
        problem = _sound_drive_problem(args["drive"])
        if problem:
            return _bad_args(cid, conn, "set_sound", problem)
        args = {("node" if k == "drive" else k): (int(v) - 1 if k == "drive" else v) for k, v in args.items()}
    # RTI also clamps each drive's tone current to that drive's own current limit (2026-11-22). Higher caps wait for
    # a listening test and a temperature check per joint (the user, 2026-11-22).
    bounds = {"current_ma": (10, 1000), "node": (0, n_drives - 1), "limit_mv": (500, 6000)}
    for key, value in args.items():
        if key not in SETTINGS:
            return _bad_args(cid, conn, "set_sound", f"set_sound: {key!r} is not a sound setting ({', '.join(SETTINGS)})")
        if key in SWITCHES:
            ok = value in (0, 1) and not isinstance(value, float)
            why = "0 or 1 (or True / False)"
        elif key == "axis":
            ok, why = value in ("d", "q"), "'d' or 'q'"
        elif key in TUNE_SETTINGS:
            ok, why = isinstance(value, str) and value in TUNES, f"a tune of the library ({', '.join(TUNES)})"
        else:
            lo, hi = bounds[key]
            ok = (not isinstance(value, bool) and isinstance(value, (int, float)) and lo <= value <= hi
                  and (key != "node" or value == int(value)))
            why = f"{lo}-{hi}"
        if not ok:
            return _bad_args(cid, conn, "set_sound", f"set_sound: {key} is {why}, not {value!r}")
    texts = {k: sound_text(k, v) for k, v in args.items()}
    path = Path(SYSTEM_XML)
    try:
        with edit_lock(path):                          # one edit at a time across processes (review D10)
            before = path.read_text()
            after = set_values_in_block(before, "sound", texts)
            got = _parse_sound(read_XML2.ET.fromstring(after).find("sound"))     # nosec B314 — our own file
            if any(sound_text(k, got[k]) != v for k, v in texts.items()):
                raise ValueError("the edited <sound> block does not read back the values")
            write_backup(TEMP_DATA_DIR / "xml_backups", "system", time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()),
                         before)                       # never over another copy (review G6, 2026-12-20)
            write_atomic(path, after)
    except (OSError, ValueError, read_XML2.ET.ParseError) as e:
        return reply(conn, {"id": cid, "status": "error", "code": "INTERNAL",
                            "message": f"set_sound: not saved (system.xml unchanged): {e}"})
    log_tcp.info("sound settings saved in system.xml: %s", texts)
    _answered(conn, cid, "set_sound", f"sound_set:{','.join(f'{k}={v}' for k, v in texts.items())}")


def _saved_xml_problem(before_cfg, key, joint, value):
    """After save_drive_parameter_to_xml wrote its value: None, or why the file must go back (review G4 / G5,
    2026-12-20) — it does not read back (ANY exception: an I/O error, a parse error), something besides `key`'s entry
    changed or it does not hold `value` (_xml_change_problem), or it brings an ERROR the robot's start-up check did not
    report before (validate_robot_config, the check RTI runs at start: RTI would refuse to start). A new WARNING does
    not refuse the save (RTI starts with it); it is logged."""
    try:
        new_cfg = read_XML2.load_full_robot_config(str(_sys['robot_xml_path']), grippers_dir=GRIPPERS_DIR,
                                                   active_gripper=_sys['active_gripper'])
        problem = _xml_change_problem(before_cfg, new_cfg, key, joint, value)
        if problem:
            return problem
        _ok, issues = read_XML2.validate_robot_config(new_cfg)
        if not issues:
            return None
        _was_ok, before = read_XML2.validate_robot_config(before_cfg)
        new = [i for i in issues if i not in before]
        errors = [i.removeprefix("[ERROR] ") for i in new if i.startswith("[ERROR]")]
        if errors:
            return "the robot would not start with it: " + "; ".join(errors)
        for warning in new:
            log_tcp.warning("save_drive_parameter_to_xml: %s = %s saved, with a new warning at the next start: %s", key,
                            value, warning.removeprefix("[WARNING] "))
    except Exception as e:                     # noqa: BLE001 — any failure after the write: the file goes back
        return f"the file could not be checked after the edit ({type(e).__name__}: {e})"
    return None


def _xml_change_problem(old_cfg, new_cfg, key, joint, value):
    """None when the re-parsed configuration differs from `old_cfg` — the file as it was just before this edit (review
    C8, 2026-11-20; it was the configuration this executor started with) — only in `key` (its `joint`'s entry, or the
    gripper's) and holds `value` there; else what differs."""
    def same(a, b):
        try:
            return bool(np.array_equal(np.asarray(a, dtype=float), np.asarray(b, dtype=float), equal_nan=True))
        except (TypeError, ValueError):
            return a == b
    got = new_cfg.get(key)
    got = got[joint] if joint is not None else got
    if not np.isclose(float(got), value):
        return f"{key} reads {got} after the edit, not {value}"
    for k in old_cfg:
        if k.startswith("_") or k == key:
            continue
        if not same(old_cfg[k], new_cfg.get(k)):
            return f"{k} changed too"
    if joint is not None:
        old_v = np.array(old_cfg[key], dtype=float)
        new_v = np.array(new_cfg[key], dtype=float)
        old_v[joint] = new_v[joint]
        if not np.array_equal(old_v, new_v, equal_nan=True):
            return f"another joint's {key} changed too"
    return None


# The runtime's version (the VERSION file), read once: the executor reports the code it started with.
RUNTIME_VERSION = runtime_version(PROJECT_ROOT)


def _handle_get_versions(args, cid, conn):
    """get_versions — every part's version (utility/versions.py, 2026-10-21): the runtime (the VERSION file, its
    branch and commit), Python, the OS, the description package, the control box (the PCB revision configured in
    system.xml next to what the board reports) and per drive the firmware / hardware / serial it reports. Open to
    every client; moves nothing. + the connected clients with their robotclient version and protocol (V3)."""
    data = versions_report(shared_data, JOINT_NUM, _HAS_CAN_GRIPPER, _sys["pcb_version"])
    data["clients"] = _connected_clients()
    reply(conn, {"id": cid, "status": "ok", "data": data})


# Freedrive joint walls (utility/haptic_walls.py JOINT WALLS, docs/safety_zones.md §2b). The executor keeps the
# LIVE specs (the robot XML at start-up, then set_joint_wall) and resolves them exactly as RTI does — the same
# function and inputs, the inertia from its own model (is_reachable's, same samples and seed as RTI). set_joint_wall
# forwards ALL specs, so one Apply also re-syncs an RTI that restarted (RTI starts from the robot XML).
_walls = {"specs": [read_XML2.wall_spec(s) for s in cfg['freedrive_walls'][:JOINT_NUM]], "inertia": None,
          "inertia_max": None, "fn": None}
_walls["saved"] = [dict(s) for s in _walls["specs"]]
_walls_lock = threading.Lock()
_HAS_ENDSTOP = np.nan_to_num(np.asarray(cfg['has_hall_sensor'], dtype=float), nan=0.0)[:JOINT_NUM] < 0.5


def _resolve_walls(specs):
    if _walls["inertia"] is None:
        with _reach_lock:
            model = _reach_model()
            _walls["fn"] = make_effective_inertia(model) if model is not None else None
            rng = effective_inertia_range(_walls["fn"], cfg['software_joint_limit_negative'],
                                          cfg['software_joint_limit_positive'])
            if rng is not None:
                _walls["inertia"], _walls["inertia_max"] = rng
    return resolve_joint_walls(specs, _zone_setup["haptic"], cfg['software_joint_limit_negative'],
                               cfg['software_joint_limit_positive'], cfg['joint_limit_negative'],
                               cfg['joint_limit_positive'], _HAS_ENDSTOP, _walls["inertia"], _walls["inertia_max"])


def _walls_reply(specs):
    walls = walls_public(_resolve_walls(specs))
    drive = joint_drive_torque(cfg)
    # The pose-dependent scale at the arm's MEASURED pose — max(1, I(q)/I_lightest), what RTI multiplies stiffness
    # and damping by right now for an ADAPTIVE joint (a fixed one stays at 1; utility/haptic_walls.py JOINT WALLS).
    # Callers hold _walls_lock, which also serialises _walls["fn"] (one Pinocchio Data).
    here = np.ones(JOINT_NUM)
    if _walls["fn"] is not None and _walls["inertia"] is not None:
        ieff = np.zeros(JOINT_NUM)
        _walls["fn"](np.asarray(shared_data.joint['joint_position'][:JOINT_NUM], dtype=np.float64).copy(), ieff)
        here = np.maximum(1.0, ieff / _walls["inertia"])
    for w, spec, saved in zip(walls, specs, _walls["saved"]):
        w["unsaved"] = spec != saved
        w["drive_torque_nm"] = float(drive[w["joint"] - 1])      # what the drive can give (display only)
        w["scale_here"] = float(here[w["joint"] - 1])
    hp = _zone_setup["haptic"]
    return {"walls": walls, "robot_xml": Path(str(_sys['robot_xml_path'])).name,
            "policy": {k: hp[k] for k in ("enabled", "joint_walls", "stiffness", "damping", "velocity_tau",
                                          "joint_max_torque", "joint_breakthrough")}}


def _check_wall_change(raw, current):
    """A client's change to one joint's wall spec, merged onto `current`. Returns (spec, None) or (None, why).
    Stricter than wall_spec (which falls back with a warning for the XML): a client gets an error instead."""
    if not isinstance(raw, dict):
        return None, "the wall spec must be an object, e.g. {\"frequency_hz\": 8.0}"
    unknown = sorted(set(raw) - set(read_XML2.WALL_SPEC_AUTO))
    if unknown:
        return None, f"unknown wall field(s) {unknown}; known: {sorted(read_XML2.WALL_SPEC_AUTO)}"
    spec = dict(current)
    auto = lambda v: v is None or str(v).strip().lower() == "auto"
    if "at" in raw:
        if not (auto(raw["at"]) or raw["at"] in ("soft", "hard")):
            return None, f"at must be soft, hard or auto, got {raw['at']!r}"
        spec["at"] = None if auto(raw["at"]) else raw["at"]
    if "freedrive" in raw:
        if raw["freedrive"] not in ("warn", "stop"):
            return None, f"freedrive must be warn or stop, got {raw['freedrive']!r}"
        spec["freedrive"] = raw["freedrive"]
    if "scaling" in raw:
        if not (auto(raw["scaling"]) or raw["scaling"] in read_XML2.WALL_SCALINGS):
            return None, f"scaling must be adaptive, fixed or auto, got {raw['scaling']!r}"
        spec["scaling"] = None if auto(raw["scaling"]) else raw["scaling"]
    ceiling = float(_zone_setup["haptic"]["joint_max_torque"])
    lo_bt, hi_bt = read_XML2._HAPTIC_BOUNDS["joint_breakthrough"]
    rules = {"frequency_hz": (lambda v: v > 0.0, "> 0"),
             "damping_ratio": (lambda v: v > 0.0, "> 0"),
             "filter_ms": (lambda v: 0.0 <= v <= read_XML2.WALL_FILTER_MAX_MS,
                           f"in [0, {read_XML2.WALL_FILTER_MAX_MS:g}] ms (the stability table's filters)"),
             "max_torque_nm": (lambda v: 0.0 < v <= ceiling, f"in (0, {ceiling:g}] (the <haptic_walls> ceiling)"),
             "breakthrough_deg": (lambda v: lo_bt <= v <= hi_bt, f"in [{lo_bt:g}, {hi_bt:g}]")}
    for key, (ok, rng) in rules.items():
        if key not in raw:
            continue
        if auto(raw[key]):
            spec[key] = None
            continue
        try:
            v = float(raw[key])
        except (TypeError, ValueError):
            return None, f"{key} must be a number or auto, got {raw[key]!r}"
        if np.isfinite(v):
            v = float(f"{v:.4g}")          # 4 significant digits: what the robot XML will hold (sliders send noise)
        if not (np.isfinite(v) and ok(v)):
            return None, f"{key} must be {rng}, got {raw[key]!r}"
        spec[key] = v
    return spec, None


def _handle_get_joint_walls(args, cid, conn):
    """The freedrive joint walls in force (live specs, resolved values, stable ranges). A read."""
    with _walls_lock:
        data = _walls_reply(_walls["specs"])
    reply(conn, {"id": cid, "status": "ok", "data": data})


def _handle_set_joint_wall(args, cid, conn):
    """set_joint_wall [joint (1-based), {field: value | "auto"}] — change one joint's freedrive wall LIVE (not saved;
    save_joint_walls writes the robot XML). A stiffness/damping outside the stable table for that joint is REFUSED
    (WALL_UNSTABLE, with the stable range) — an unstable wall buzzes and moves the arm on its own."""
    joint = args[0] if len(args) >= 1 else None
    if not (len(args) == 2 and isinstance(joint, int) and 1 <= joint <= JOINT_NUM):
        msg = f"set_joint_wall needs [joint 1..{JOINT_NUM}, {{field: value}}]"
        _log_exec_reject(cid, "BAD_ARGS", msg, command=_fmt_command("set_joint_wall", args))
        return reply(conn, {"id": cid, "status": "error", "code": "BAD_ARGS", "message": msg})
    j = joint - 1
    with _walls_lock:
        spec, why = _check_wall_change(args[1], _walls["specs"][j])
        if spec is None:
            _log_exec_reject(cid, "BAD_ARGS", why, command=_fmt_command("set_joint_wall", args))
            return reply(conn, {"id": cid, "status": "error", "code": "BAD_ARGS", "message": why})
        specs = [dict(s) for s in _walls["specs"]]
        specs[j] = spec
        w = _resolve_walls(specs)[j]
        why = None
        if spec["at"] == "hard" and _HAS_ENDSTOP[j]:
            why = f"J{joint} has an endstop: its hard limit IS the endstop, a wall there never engages — use soft"
        elif spec["breakthrough_deg"] is not None and spec["breakthrough_deg"] * np.pi / 180.0 > w["bt_max"] + 1e-9:
            why = (f"J{joint}: breakthrough {spec['breakthrough_deg']:g} deg is past its endstop — at most "
                   f"{np.degrees(w['bt_max']):.1f} deg past the wall")
        if why:
            why += " — nothing changed"
            _log_exec_reject(cid, "BAD_ARGS", why, command=_fmt_command("set_joint_wall", args))
            return reply(conn, {"id": cid, "status": "error", "code": "BAD_ARGS", "message": why})
        if w["note"]:
            hp = _zone_setup["haptic"]
            f_auto, _, _ = wall_dynamics_limits(hp)
            f_req = f_auto if spec["frequency_hz"] is None else spec["frequency_hz"]
            tau_req = float(hp["velocity_tau"]) if spec["filter_ms"] is None else spec["filter_ms"] / 1000.0
            zwin = damping_ratio_window(f_req, tau_req)
            at = f" with a {1000 * tau_req:g} ms filter"
            msg = (f"J{joint}: at {f_req:.3g} Hz{at} the damping ratio must be {zwin[0]:.3g}..{zwin[1]:.3g}" if zwin
                   else f"J{joint}: {f_req:.3g} Hz is above the stable maximum "
                        f"{wall_dynamics_limits(hp, tau_req)[2]:.3g} Hz{at}") + " — nothing changed"
            _log_exec_reject(cid, "WALL_UNSTABLE", msg, command=_fmt_command("set_joint_wall", args))
            return reply(conn, {"id": cid, "status": "error", "code": "WALL_UNSTABLE", "message": msg})
        if not w["enabled"]:
            msg = (f"J{joint} has no freedrive wall (joint walls off in <haptic_walls>, or no inertia from the "
                   f"model) — nothing changed")
            _log_exec_reject(cid, "WALL_OFF", msg, command=_fmt_command("set_joint_wall", args))
            return reply(conn, {"id": cid, "status": "error", "code": "WALL_OFF", "message": msg})
        before = _walls["specs"]
        _walls["specs"] = specs
        waiter = _ask_rti({"msg": "set_joint_walls", "specs": specs}, cid)      # answered outside the walls lock
        data = _walls_reply(specs)
    if _reply_answer(conn, cid, "set_joint_wall", _rti_answer(waiter), data):
        logger.info(f"J{joint} freedrive wall set live: {spec}")
    else:
        # RTI did not take it: the executor keeps what RTI holds (review C20 / 13, 2026-11-22 — the refused wall stayed
        # here, and the next save_joint_walls wrote it to the robot XML). Unless a newer change came meanwhile.
        with _walls_lock:
            if _walls["specs"] is specs:
                _walls["specs"] = before


def _handle_save_joint_walls(args, cid, conn):
    """Write the live freedrive wall specs into the robot XML (<freedrive_wall> per joint)."""
    path = Path(str(_sys['robot_xml_path']))
    with _walls_lock:
        try:
            n = read_XML2.write_freedrive_walls(path, _walls["specs"])
        except (OSError, ValueError, read_XML2.ET.ParseError) as e:
            msg = f"could not write {path.name}: {e}"
            _log_exec_reject(cid, "SAVE_FAILED", msg, command="save_joint_walls")
            return reply(conn, {"id": cid, "status": "error", "code": "SAVE_FAILED", "message": msg})
        _walls["saved"] = [dict(s) for s in _walls["specs"]]
        data = _walls_reply(_walls["specs"])
    logger.info(f"freedrive walls saved to {path.name} ({n} joints)")
    reply(conn, {"id": cid, "status": "ok", "data": data})
    log_activity(_exec_activity_logger, "EXEC", "info", "CMD_EXECUTED", id=cid, command="save_joint_walls")


def _handle_set_joint_speed(args, cid, conn):
    """The session's default speed in percent, above 0 and at most 100: 1 is 1 % (command protocol 2, 2026-10-24 —
    a value <= 1 was a fraction, so asking for "1 %" ran at 100 %). MotionOptions checks it."""
    try:
        _set_motion_defaults(speed=float(args[0]) if args else 100.0)
    except (TypeError, ValueError) as e:
        _log_exec_reject(cid, "BAD_ARGS", str(e), command=_fmt_command("set_joint_speed", args))
        return reply(conn, {"id": cid, "status": "error", "code": "BAD_ARGS", "message": str(e)})
    _planner.set_speed(_get_motion_defaults().speed)
    reply(conn, {"id": cid, "status": "ok"})
    log_activity(_exec_activity_logger, "EXEC", "info", "CMD_EXECUTED", id=cid,
                 command=_fmt_command("set_joint_speed", args))


def _handle_set_blending(args, cid, conn):
    try:
        pct = float(args[0]) if args else 0.0
        if not (math.isfinite(pct) and pct >= 0.0):
            raise ValueError(f"the blend must be a number of 0 or more; got {args[0]!r}")
    except (TypeError, ValueError) as e:
        _log_exec_reject(cid, "BAD_ARGS", str(e), command=_fmt_command("set_blending", args))
        return reply(conn, {"id": cid, "status": "error", "code": "BAD_ARGS", "message": str(e)})
    _set_motion_defaults(blend=pct)
    _planner.set_blend(pct)
    reply(conn, {"id": cid, "status": "ok"})
    log_activity(_exec_activity_logger, "EXEC", "info", "CMD_EXECUTED", id=cid,
                 command=_fmt_command("set_blending", args))


def _handle_set_profile(args, cid, conn):
    if not args:
        _log_exec_reject(cid, "BAD_ARGS", "set_profile needs [profile]", command="set_profile")
        return reply(conn, {"id": cid, "status": "error", "code": "BAD_ARGS",
                            "message": "set_profile needs [profile]"})
    try:
        profile = normalize_profile_name(args[0])
    except ValueError as e:
        _log_exec_reject(cid, "BAD_PROFILE", str(e), command=_fmt_command("set_profile", args))
        return reply(conn, {"id": cid, "status": "error", "code": "BAD_PROFILE",
                            "message": str(e)})
    _set_motion_defaults(profile=profile)
    reply(conn, {"id": cid, "status": "ok", "data": {"profile": profile}})
    log_activity(_exec_activity_logger, "EXEC", "info", "CMD_EXECUTED", id=cid,
                 command=_fmt_command("set_profile", args))


def _handle_set_ik_solver(args, cid, conn):
    if not args:
        _log_exec_reject(cid, "BAD_ARGS", "set_ik_solver needs [solver]", command="set_ik_solver")
        return reply(conn, {"id": cid, "status": "error", "code": "BAD_ARGS",
                            "message": "set_ik_solver needs [solver]"})
    try:
        solver = normalize_ik_solver_name(args[0])
    except ValueError as e:
        _log_exec_reject(cid, "BAD_IK_SOLVER", str(e), command=_fmt_command("set_ik_solver", args))
        return reply(conn, {"id": cid, "status": "error", "code": "BAD_IK_SOLVER",
                            "message": str(e)})
    _set_motion_defaults(ik_solver=solver)
    reply(conn, {"id": cid, "status": "ok", "data": {"ik_solver": solver}})
    log_activity(_exec_activity_logger, "EXEC", "info", "CMD_EXECUTED", id=cid,
                 command=_fmt_command("set_ik_solver", args))


def _handle_set_completion_policy(args, cid, conn):
    if not args:
        _log_exec_reject(cid, "BAD_ARGS", "set_completion_policy needs [policy]", command="set_completion_policy")
        return reply(conn, {"id": cid, "status": "error", "code": "BAD_ARGS",
                            "message": "set_completion_policy needs [policy]"})
    policy = str(args[0]).strip().lower()
    if policy not in _COMPLETION_POLICY_SET:
        _log_exec_reject(cid, "BAD_POLICY", "policy must be commanded, settled, or strict",
                          command=_fmt_command("set_completion_policy", args))
        return reply(conn, {"id": cid, "status": "error", "code": "BAD_POLICY",
                            "message": "policy must be commanded, settled, or strict"})
    _set_motion_defaults(completion_policy=policy)
    _answered(conn, cid, _fmt_command("set_completion_policy", args), f"exec_completion_policy:{policy}")


def _handle_clear_errors(args, cid, conn):
    """Clear RTI's error latch AND the motion abort: one recovery path for both. The abort is cleared only once RTI
    took the clear, before the reply (review C20 / 13, 2026-11-22: a refused clear left motion un-aborted here while
    RTI kept its errors)."""
    refusal = ask_rti("clear_errors", cid)
    if refusal is None and _planner is not None:
        _planner.clear_abort()
    _reply_answer(conn, cid, "clear_errors", refusal)


# Commands that take RTI out of EXEC (RTI.py: disable -> IDLE, home -> HOMING, the rest by name).
# `stop` is deliberately absent: it cancels the program itself (flush + STOPPED), no abort.
# Reached today by disable, enter_idle_mode and safety_stop. home, enter_jog_mode, enter_flashing_mode,
# rti_connect and rti_claim are refused in EXEC by their own rule (REJECTED, before this check, 2026-10-23); they
# stay listed so a rule widened later still aborts the program first (review §6, 2026-11-23).
_LEAVES_EXEC = frozenset({"disable", "home", "enter_idle_mode", "enter_jog_mode", "safety_stop",
                          "enter_flashing_mode", "rti_connect", "rti_claim"})


def _abort_gate():
    """The planner's abort gate (TrajectoryPlanner.abort_gate): held across an event that empties the queue AND the
    pending-client failures it causes, and across a queued command's check -> register -> queue -> ack — so a command
    is either refused at its ack, or queued and acknowledged before the event drops it (2026-10-13). A no-op before
    main() builds the planner."""
    return _planner.abort_gate if _planner is not None else nullcontext()


def _on_exec_exit(reason):
    """RTI has left (or is about to leave) EXEC.

    1. Whatever moves the arm next is not EXEC, so the next EXEC move must start from the
       MEASURED position, not the planner's last endpoint (note_exec_exit).
    2. A program still in flight cannot continue: ExecHandler.exit() discards RTI's buffered
       trajectory without reporting it, so without this its clients waited out their full
       timeout for moves that were never going to run. Abort it — the same latch as a failed
       move, cleared by clear_errors.
    """
    if _planner is None:
        return
    _planner.note_exec_exit()
    failed = []
    with _abort_gate():
        with _pending_lock:
            busy = bool(pending_client)
        if busy:
            msg = f"the program was interrupted: {reason}"
            _planner.interrupt("ABORTED", msg)
            failed = _take_pending()
    if busy:                                   # replied outside the gate (2026-11-18 review B5)
        _reply_failed(failed, "ABORTED", msg + " — clear errors to run motion again")
        log_activity(_exec_activity_logger, "EXEC", "error", "MOTION_ABORTED", message=msg)


# A Stop in EXEC (2026-10-14, user: the arm stays in EXEC, holding): RTI brakes along the path, drops the program up
# to the planner's fence and confirms through rti['exec_stop_seq'] — PAR6 from full speed within ~1.25 s (J1's smooth
# stop; measured 1.18 s on 2026-12-12; most joints within 0.8 s). Not confirmed in STOP_CONFIRM_S (an RTI from before 2026-10-14, a lost fence): the old stop, IDLE.
# While RTI still reports braking (exec_stopping, a slower stop than PAR6's) it is waited for, up to STOP_CONFIRM_MAX_S —
# below the client's 5 s answer time.
STOP_CONFIRM_S = 1.5
STOP_CONFIRM_MAX_S = 4.0
# The stop kinds a client may ask for (2026-12-11, TODO/smooth_stop_plan.md D4): "smooth" / "quick", or since
# 2026-12-12 (the plan's §10) a percent between them, 0 = smooth .. 100 = quick; stop() / pause() with no kind take
# system.xml's <stop_kind>.


def _stop_kind_arg(args, command):
    """stop / pause's optional argument: [] -> None (system.xml's <stop_kind>); ["smooth"] / ["quick"] -> the word; a
    percent 0-100 (a JSON number or its text) -> its text for RTI ("50"); a ValueError with the message for BAD_ARGS
    otherwise (another word, a bool, NaN, outside 0-100, more than one argument, a number too big for a float, named
    settings — an object — instead of a list: review V5, 2026-12-20)."""
    if not args:
        return None
    if not isinstance(args, (list, tuple)):
        raise ValueError(f"{command}: the stop kind must be smooth, quick or a percent 0-100 between them (0 = smooth, "
                         f"100 = quick), or none for the robot's default — in a list; got {args!r}")
    if len(args) == 1:
        try:
            percent = stop_kind_percent(args[0])
        except ValueError:
            percent = None
        if percent is not None:
            word = args[0].strip().lower() if isinstance(args[0], str) else None
            return word if word in STOP_KINDS else f"{percent:.10g}"
    raise ValueError(f"{command}: the stop kind must be smooth, quick or a percent 0-100 between them (0 = smooth, "
                     f"100 = quick), or none for the robot's default; got {', '.join(repr(a) for a in args)}")


def _handle_stop(args, cid, conn):
    """stop [kind]. A stop is never refused (2026-12-11): an unknown kind stops with system.xml's <stop_kind>, and the
    answer is BAD_ARGS once the stop is sent. Whatever the argument (review V5, 2026-12-20: an object or a number too
    big for a float left through handle_immediate's guard with BAD_ARGS and NO stop)."""
    try:
        kind, bad = _stop_kind_arg(args, "stop"), None
    except Exception as exc:                   # noqa: BLE001 — any argument: the stop goes out all the same
        kind, bad = None, f"{exc} — the arm stopped with the robot's default kind"
    answers = [_rti_answer(w) for w in _stop_motion(cid, ask=True, kind=kind)]       # every waiter collected
    if bad is not None:
        return _bad_args(cid, conn, "stop", bad)
    _reply_answer(conn, cid, "stop", next((a for a in answers if a is not None), None))


def _handle_pause(args, cid, conn):
    """pause [kind] -> exec_pause[:kind] (2026-12-11): RTI's ExecHandler brakes along the path, smooth, quick or a
    percent between them (2026-12-12)."""
    try:
        kind = _stop_kind_arg(args, "pause")
    except ValueError as exc:
        return _bad_args(cid, conn, "pause", str(exc))
    _answered(conn, cid, "pause" if kind is None else f"pause {kind}",
              "exec_pause" if kind is None else f"exec_pause:{kind}")


SPEED_OVERRIDE_MIN_PCT = 1.0        # ExecHandler.OVERRIDE_MIN: below it the arm all but stands still — that is pause()


def _speed_override_now():
    """The speed override in force, percent (RTI's value; 100 before RTI has written one)."""
    pct = float(shared_data.rti["exec_speed_override"][0])
    return pct if pct > 0.0 else 100.0


def _handle_set_speed_override(args, cid, conn):
    """set_speed_override <percent> -> exec_speed_override:<percent> (2026-12-23, TODO/speed_override_plan.md): the
    rate programs play at, 1 to 100 % of what was planned; RTI's ExecHandler ramps to it along the path and keeps it
    until it is set again. LOWERING it is open to every client, like pause(): slower is safer. RAISING it changes how
    the control holder's program moves, so only the holder may (anyone while nobody holds control), like resume() —
    which is why the command is in ALWAYS_OPEN and the rule is here: the gate sees a command's name, not its value."""
    command = _fmt_command("set_speed_override", args)
    if len(args) != 1:
        return _bad_args(cid, conn, command, f"set_speed_override takes one value, the percent; got {len(args)}")
    try:
        if isinstance(args[0], (bool, str)):
            raise ValueError
        pct = float(args[0])
        if not (math.isfinite(pct) and SPEED_OVERRIDE_MIN_PCT <= pct <= 100.0):
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        return _bad_args(cid, conn, command,
                         f"the speed override is a percent from {SPEED_OVERRIDE_MIN_PCT:g} to 100, got {args[0]!r} "
                         f"(to stand still: pause())")
    now = _speed_override_now()
    if pct > now + 1e-6:                   # RTI's value went through a fraction and back: the same value is no raise
        holder = control_holder()
        if holder is not None and holder != _client_label(conn):
            why = (f"cannot raise the speed override from {now:g} % to {pct:g} % while {holder} holds control. "
                   f"Lowering it is always allowed; raising it is the holder's.")
            _log_exec_reject(cid, "CONTROL_HELD", why, command=command)
            return reply(conn, {"id": cid, "status": "error", "code": "CONTROL_HELD",
                                "message": why, "holder": holder})
    # The status watcher pushes the new value to every client (push-on-change).
    _answered(conn, cid, command, f"exec_speed_override:{pct!r}", data={"speed_override": pct})


def _stop_motion(cid, ask=False, kind=None):
    """stop()'s work: the queued motion dropped and failed STOPPED, the gripper held, the arm braked (EXEC: along the
    path, smooth, quick or a percent between — `kind`, None = system.xml's <stop_kind> —, then held; elsewhere IDLE).
    Also a disconnect's (_stop_if_left_moving). With `ask` (stop()) RTI answers each message: -> their waiters (_rti_answer), sent inside
    the abort gate, waited for by the caller outside it."""
    in_exec = shared_data.robot_mode.get() == "EXEC"
    waiters = []
    with _abort_gate():                    # a command being queued right now lands before this, never after
        _planner.flush()                   # drop queued motion + reset endpoint; a new stop epoch + its fence to RTI
        failed = _take_pending()           # replied AFTER RTI was told (2026-11-18 review B5): a client that does not
        epoch = _planner.epoch             # read must never delay the stop
        # The gripper stops too (2026-10-24, user: a stop "should freeze it also"): RTI holds the jaws where they are.
        # In EXEC: brake along the path, drop the program up to the fence, hold there (still in EXEC). Elsewhere
        # (JOG, RTI, ...): IDLE as before.
        exec_stop = f"exec_stop:{epoch}" if kind is None else f"exec_stop:{epoch}:{kind}"
        for message in ("gripper_hold", exec_stop if in_exec else "set_mode:IDLE"):
            if ask:
                waiters.append(_ask_rti(message, cid))
            else:
                send_to_rti(message, cid, "TCP")
    _reply_failed(failed, "STOPPED", "motion stopped")
    if in_exec:
        _confirm_exec_stop(epoch, cid)
    return waiters


def _stop_if_left_moving(conn, who):
    """The control holder disconnected with its moves still running: stop the arm (2026-10-24, user: "Stop the arm" —
    its queued moves played to the end with nobody connected). A program that wants its moves to finish calls
    wait_idle() before disconnecting. Called before the holder's control is released."""
    with _owner_lock:
        holder = _owner_conn is conn
    running = _has_moves(conn)
    if not (holder and running):
        return
    why = f"{who} disconnected with its moves still running: the arm stops"
    log_stop.warning(why)
    log_activity(_exec_activity_logger, "EXEC", "warning", "STOPPED_ON_DISCONNECT", message=why)
    _stop_motion(None)


# TCP keepalive on every client connection (2026-10-24): a network that dies silently (a cable pulled, no reset) was
# noticed only when a send failed — minutes of retransmission, or never with nothing to send — and the dead
# connection kept control. Probes after 5 s idle, every 2 s, 3 lost: a dead peer is found in about 11 s.
KEEPALIVE_IDLE_S, KEEPALIVE_INTERVAL_S, KEEPALIVE_PROBES = 5, 2, 3


def _keepalive(sock):
    # a send that cannot go out in CLIENT_SEND_TIMEOUT_S fails (reply() then disconnects the client); data the peer
    # does not acknowledge for CLIENT_USER_TIMEOUT_MS ends the connection — keepalive probes are not sent while data
    # is outstanding (2026-11-18 review B5)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDTIMEO, struct.pack("ll", CLIENT_SEND_TIMEOUT_S, 0))
    if hasattr(socket, "TCP_USER_TIMEOUT"):
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_USER_TIMEOUT, CLIENT_USER_TIMEOUT_MS)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    for opt, value in (("TCP_KEEPIDLE", KEEPALIVE_IDLE_S), ("TCP_KEEPINTVL", KEEPALIVE_INTERVAL_S),
                       ("TCP_KEEPCNT", KEEPALIVE_PROBES)):
        if hasattr(socket, opt):            # Linux; elsewhere the system's own timing
            sock.setsockopt(socket.IPPROTO_TCP, getattr(socket, opt), value)


def _confirm_exec_stop(epoch, cid):
    """Wait (outside abort_gate: a disable / another Stop must not wait on it) until RTI reports the stop of `epoch`
    complete, then start the next move from the commanded point the arm holds. True when it completed or the robot
    left EXEC meanwhile (an error took the program with it); False after the fallback to IDLE. STOP_CONFIRM_S, longer
    while RTI still reports braking (exec_stopping), never past STOP_CONFIRM_MAX_S."""
    start = time.monotonic()
    while True:
        if shared_data.rti['exec_stop_seq'][0] >= epoch:
            _planner.set_hold_start(shared_data.joint['joint_position_commanded'][:JOINT_NUM])
            return True
        if shared_data.robot_mode.get() != "EXEC":
            return True
        waited = time.monotonic() - start
        if waited >= STOP_CONFIRM_MAX_S or (waited >= STOP_CONFIRM_S and not shared_data.rti['exec_stopping'][0]):
            break
        time.sleep(0.004)
    msg = (f"RTI did not confirm the stop within {waited:.1f} s (an RTI started before 2026-10-14, or its fence was "
           f"lost) — switched to IDLE instead")
    log_stop.error(f"{msg}")
    log_activity(_exec_activity_logger, "EXEC", "error", "STOP_FALLBACK", id=cid, message=msg)
    send_to_rti("set_mode:IDLE", cid, "TCP")
    return False


def _handle_set_digital_output(args, cid, conn):
    if len(args) < 2:
        _log_exec_reject(cid, "BAD_ARGS", "set_digital_output needs [pin, value]", command="set_digital_output")
        return reply(conn, {"id": cid, "status": "error", "code": "BAD_ARGS",
                            "message": "set_digital_output needs [pin, value]"})
    try:
        idx = _DIGITAL_OUTPUT_PINS.get(_whole_number(args[0]))
    except (TypeError, ValueError):          # a raw client's "one": BAD_PIN, not a dropped connection (2026-10-24)
        idx = None
    if idx is None:
        _log_exec_reject(cid, "BAD_PIN", f"output pin must be 1-3, got {args[0]}",
                          command=_fmt_command("set_digital_output", args))
        return reply(conn, {"id": cid, "status": "error", "code": "BAD_PIN",
                            "message": f"output pin must be 1-3, got {args[0]}"})
    try:
        on = _arg_switch(args[1]) == "1"     # strict (2026-10-24): a raw JSON "false" switched the output ON
    except ValueError as e:
        msg = f"set_digital_output: value {args[1]!r} — expected {e}"
        _log_exec_reject(cid, "BAD_ARGS", msg, command=_fmt_command("set_digital_output", args))
        return reply(conn, {"id": cid, "status": "error", "code": "BAD_ARGS", "message": msg})
    # No RTI command needed — write_all_outputs() reads this shared-memory array and
    # writes the physical pin every tick, same as any other RTI-owned IO.
    shared_data.gpio_states[idx] = 1 if on else 0
    reply(conn, {"id": cid, "status": "ok"})
    log_activity(_exec_activity_logger, "EXEC", "info", "CMD_EXECUTED", id=cid,
                 command=_fmt_command("set_digital_output", args))


def _handle_get_digital_input(args, cid, conn):
    if not args:
        _log_exec_reject(cid, "BAD_ARGS", "get_digital_input needs [pin]", command="get_digital_input")
        return reply(conn, {"id": cid, "status": "error", "code": "BAD_ARGS",
                            "message": "get_digital_input needs [pin]"})
    try:
        idx = _DIGITAL_INPUT_PINS.get(_whole_number(args[0]))
    except (TypeError, ValueError):
        idx = None
    if idx is None:
        _log_exec_reject(cid, "BAD_PIN", f"input pin must be 1-3, got {args[0]}",
                          command=_fmt_command("get_digital_input", args))
        return reply(conn, {"id": cid, "status": "error", "code": "BAD_PIN",
                            "message": f"input pin must be 1-3, got {args[0]}"})
    if _refuse_stale(cid, conn, _fmt_command("get_digital_input", args)):
        return
    reply(conn, {"id": cid, "status": "ok", "data": bool(shared_data.gpio_states[idx])})


def _forward_to_rti(rti_msg, cmd_name=None):
    """Build a handler that forwards a FIXED rti_msg to RTI as-is and acks ok."""
    display_name = cmd_name or rti_msg
    def handler(args, cid, conn):
        _answered(conn, cid, display_name, rti_msg)
    return handler


def _handle_enter_flashing_mode(args, cid, conn):
    """Enter FLASHING so an external flasher can own the CAN bus.

    Motors go limp here, and nothing on the robot can tell whether the pose
    survives that — so entry needs an explicit human claim:

      args: []              -> no assertion. RTI REFUSES. Deliberate: the
                               do-nothing call must not be the one that gets in.
      args: [False]         -> ":PARKED"  operator parked it and confirmed
      args: [True]          -> ":FORCE"   operator asserts it is supported
                               WITHOUT parking (a driver that lost its firmware
                               cannot be moved to park at all)

    Both claims open the gate; they are distinguished so the log records which
    was made. Anything but true / false (or 1 / 0) is refused, BAD_ARGS (command
    protocol 4, 2026-11-22, review P8: a raw client's "yes" or 2 was logged as
    "operator confirmed PARKED" — a claim nobody made).
    """
    if not args:                            # RTI refuses it: MODE_REJECTED (no claim that the arm is safe limp)
        _answered(conn, cid, "enter_flashing_mode (NO ASSERTION)", "set_mode:FLASHING")
        return
    # Strict: true / false (or 1 / 0) only — never truthiness (bool("nonsense") is True) and never a fallback.
    try:
        force = _arg_switch(args[0]) == "1"
    except ValueError:
        return _bad_args(cid, conn, "enter_flashing_mode",
                         f"enter_flashing_mode: {args[0]!r} is not true or false — false: the arm is parked; true: "
                         f"it is supported without parking")
    _answered(conn, cid, "enter_flashing_mode " + ("(FORCED, NOT PARKED)" if force else "(operator confirmed PARKED)"),
              "set_mode:FLASHING:FORCE" if force else "set_mode:FLASHING:PARKED")


# Value checks for _forward_fmt (2026-10-13, api_tests/72 against the simulated robot). Each takes the argument and
# returns the text RTI gets, or raises ValueError with what it should be. Before them only the COUNT was checked: a
# switch took any value but "1" as OFF (a JSON `true` from a non-Python client switched gravity compensation OFF), and
# `jog_accel "abc"` was answered "ok" and then raised inside RTI (logged CRITICAL, the setting never applied).
def _whole_number(v):
    """A whole number (2.0 is 2) — a fraction is refused, never truncated (command protocol 4, 2026-11-22, review P8:
    joint_test(2.7) ran J2, an input pin 1.9 read pin 1). Raises ValueError (or TypeError)."""
    if isinstance(v, bool):
        raise ValueError("a whole number, not true / false")
    f = float(v)
    if not (math.isfinite(f) and f == int(f)):
        raise ValueError(f"a whole number, not {v!r}")
    return int(f)


def _declared_protocol(msg) -> int:
    """The command protocol a message declares ("protocol"), 0 when none or unreadable."""
    try:
        return int(msg.get("protocol", 0))
    except (TypeError, ValueError):
        return 0


def _arg_switch(v):
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, (int, float)) and v in (0, 1):
        return str(int(v))
    if isinstance(v, str) and v.strip() in ("0", "1"):
        return v.strip()
    raise ValueError("0 or 1 (or true / false)")


def _arg_positive(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise ValueError("a positive number") from None
    if not (math.isfinite(f) and f > 0):
        raise ValueError("a positive number")
    return repr(f)


# The RTI setters' values (2026-10-24, findings triage rti 4-6): RTI refused a bad value only in its own log while the
# client got "ok" — and rti_set_tcp_vel_limit turned a negative value or NaN into no cap at all (max(0.0, nan) is 0.0).
def _finite_or_raise(v, what):
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise ValueError(what) from None
    if not math.isfinite(f):
        raise ValueError(what)
    return f


def _arg_nonneg(v):
    """A finite number of 0 or more."""
    f = _finite_or_raise(v, "a number of 0 or more")
    if f < 0:
        raise ValueError("a number of 0 or more")
    return repr(f)


def _arg_unit_share(v):
    """rti_set_vel_scale's share of the RTI speed limit: a PERCENT above 0 and at most 100 since command protocol 4
    (2026-11-22, review P8: it was the one fraction 0-1 among percents); RTI keeps its fraction, passed on / 100."""
    f = _finite_or_raise(v, "a percent above 0 and at most 100")
    if not 0 < f <= 100:
        raise ValueError("a percent above 0 and at most 100")
    return repr(f / 100.0)


def _arg_opt_finite(v):
    """Empty (keep the current value) or a finite number: rti_set_servo_generator's gain and lookaheads."""
    if v is None or (isinstance(v, str) and not v.strip()):
        return ""
    return repr(_finite_or_raise(v, "a finite number, or empty"))


def _arg_opt_rate(v):
    """rti_connect's command rate: empty (hard RTI) or a rate in Hz above 0. RTI paired a bad rate as hard RTI."""
    if v is None or (isinstance(v, str) and not v.strip()):
        return ""
    f = _finite_or_raise(v, "a rate in Hz above 0, or empty")
    if f <= 0:
        raise ValueError("a rate in Hz above 0, or empty")
    return repr(f)


def _arg_name(v):
    """A name: text, not empty, without ':' (RTI's wire format splits on it)."""
    s = "" if v is None else str(v).strip()
    if not s or ":" in s:
        raise ValueError("a name (text without ':')")
    return s


def _arg_ipv4(v):
    """The PC's IPv4 address (rti_connect; RTI's wire format splits on ':')."""
    try:
        return str(ipaddress.IPv4Address(str(v).strip()))
    except ValueError:
        raise ValueError("the PC's IPv4 address") from None


def _arg_transport(v):
    """rti_connect's transport: empty (UDP), "udp" or "tcp"."""
    s = "" if v is None else str(v).strip().lower()
    if s not in ("", "udp", "tcp"):
        raise ValueError('"udp", "tcp" or empty')
    return s


def _arg_byte(v):
    """A gripper position or speed: a whole number 0-255 (2026-10-24: set_gripper sent `& 0xFF`, so 256 was 0)."""
    f = _finite_or_raise(v, "a whole number 0-255")
    if not (f == int(f) and 0 <= int(f) <= 255):
        raise ValueError("a whole number 0-255")
    return str(int(f))


def _arg_gripper_current(v):
    """set_gripper's current: a whole number of mA, 1 to the gripper XML's <Ilim> (2026-10-24: -1 reached the drive as
    65535 mA — the firmware takes it as its current limit)."""
    cap = int(cfg.get('gripper_Ilim') or 0)
    f = _finite_or_raise(v, f"a current of 1-{cap} mA")
    if not (f == int(f) and 1 <= int(f) <= cap):
        raise ValueError(f"a current of 1-{cap} mA (the gripper XML's <Ilim>)")
    return str(int(f))


def _arg_one_of(*allowed):
    def check(v):
        if str(v).strip() not in allowed:
            raise ValueError("one of " + ", ".join(allowed))
        return str(v).strip()
    return check


def _arg_telemetry_destination(v):
    """set_telemetry_destination's address: an IPv4 address or "broadcast" (config/networking, 2026-11-26). One that
    every device on the network receives (broadcast, a subnet's broadcast address, a multicast group) is accepted with
    a WARNING in this log (2026-12-03: the broadcast took a 2.4 GHz Wi-Fi network down) — checked here because the
    check opens a socket, which RTI never does in its tick."""
    from config.networking import (TELEMETRY_REACH_WARNING, parse_telemetry_destination,
                                   telemetry_reaches_every_device)
    dest = parse_telemetry_destination(v)
    if telemetry_reaches_every_device(dest):
        logger.warning(TELEMETRY_REACH_WARNING, dest)
    return dest


# --- The UDP telemetry follows the reader that asked for it (2026-12-03, user: "build it") ---------------------------
# subscribe_telemetry: the stream goes to the ASKING connection's own address — taken from the connection, never from
# an argument, so it can only ever be one machine (no broadcast, no multicast: docs/udp_telemetry_format.md 1.1) — for
# as long as that connection lives. When the reader unsubscribes, disconnects or dies (the keepalive above notices a
# pulled cable in ~11 s), the stream goes back to system.xml's <telemetry destination>, the robot itself as shipped.
# One reader at a time: RTI has one destination, so a second reader is REFUSED and told who has the stream (the
# user's choice; a running recording is never cut by someone starting a plot). No control of the robot is needed —
# monitoring is never exclusive (communication/protocol.py ALWAYS_OPEN). set_telemetry_destination (any address, the
# control holder's command) overrides: accepted by RTI, it ends the subscription.
_TELEMETRY_START = str(_sys["telemetry"]["destination"])    # what RTI starts with and what the stream goes back to
_telemetry_by = None                    # the connection the UDP telemetry follows, or None
_telemetry_to = None                    # its address: what RTI's destination must be while it is followed
_telemetry_lock = threading.Lock()      # guards the two above; never held while WAITING for RTI's answer (the
                                        # status watcher's re-send, no answer wanted, goes out under it: review V7)
TELEMETRY_KEEP_S = 1.0                  # at most one re-send per this long when RTI's destination is not the reader's


def _telemetry_reader():
    """(connection, address) of the reader the UDP telemetry follows, or (None, None)."""
    with _telemetry_lock:
        return _telemetry_by, _telemetry_to


def _handle_subscribe_telemetry(args, cid, conn):
    """subscribe_telemetry() — the UDP telemetry to this connection's own address until it unsubscribes or leaves.
    Refused (REJECTED, naming the reader) while ANOTHER live connection has the stream; asking again is fine. The
    claim is made before RTI is asked, so two readers asking at once cannot both win; RTI refusing gives it back."""
    global _telemetry_by, _telemetry_to
    command = _fmt_command("subscribe_telemetry", args)
    if args:
        msg = f"subscribe_telemetry takes no argument, got {len(args)}: the address is this connection's own"
        _log_exec_reject(cid, "BAD_ARGS", msg, command=command)
        return reply(conn, {"id": cid, "status": "error", "code": "BAD_ARGS", "message": msg})
    try:
        dest = parse_telemetry_destination(conn.getpeername()[0])
    except (OSError, ValueError) as e:
        msg = f"subscribe_telemetry: this connection's address cannot be read ({e})"
        _log_exec_reject(cid, "REJECTED", msg, command=command)
        return reply(conn, {"id": cid, "status": "error", "code": "REJECTED", "message": msg})
    with _telemetry_lock:
        was = (_telemetry_by, _telemetry_to)
        with _clients_lock:
            held = was[0] is not None and was[0] is not conn and was[0] in active_clients
        if not held:
            _telemetry_by, _telemetry_to = conn, dest
    if held:
        msg = (f"subscribe_telemetry: the UDP telemetry already goes to {_client_origin(was[0])} — one reader at a "
               f"time. The recorder link (TCP port {TELEMETRY_TCP_PORT}) is a second way to read every packet")
        _log_exec_reject(cid, "REJECTED", msg, command=command)
        return reply(conn, {"id": cid, "status": "error", "code": "REJECTED", "message": msg})
    if _answered(conn, cid, command, f"set_telemetry_destination:{dest}",
                 data={"destination": dest, "port": TELEMETRY_PORT}):
        if was[0] is not conn:
            log_tcp.info("the UDP telemetry follows %s: %s:%d until it leaves", _client_origin(conn), dest,
                         TELEMETRY_PORT)
        return
    with _telemetry_lock:                       # RTI refused (not running, ...): nothing follows this connection
        if _telemetry_by is conn:
            _telemetry_by, _telemetry_to = (None, None) if was[0] is not conn else was


def _handle_unsubscribe_telemetry(args, cid, conn):
    """unsubscribe_telemetry() — the reader gives the stream back: system.xml's destination again. From a connection
    the stream does not follow: ok, nothing changes (a reader's close() after someone else took the stream)."""
    global _telemetry_by, _telemetry_to
    command = _fmt_command("unsubscribe_telemetry", args)
    if args:
        msg = f"unsubscribe_telemetry takes no argument, got {len(args)}"
        _log_exec_reject(cid, "BAD_ARGS", msg, command=command)
        return reply(conn, {"id": cid, "status": "error", "code": "BAD_ARGS", "message": msg})
    with _telemetry_lock:
        mine = _telemetry_by is conn
        was = (_telemetry_by, _telemetry_to)
        if mine:
            _telemetry_by, _telemetry_to = None, None
    if not mine:
        return _reply_answer(conn, cid, command, None)
    if _answered(conn, cid, command, f"set_telemetry_destination:{_TELEMETRY_START}"):
        log_tcp.info("the UDP telemetry goes back to %s: %s unsubscribed", _TELEMETRY_START, _client_origin(conn))
        return
    with _telemetry_lock:                       # RTI refused: the stream still follows this reader
        if _telemetry_by is None:
            _telemetry_by, _telemetry_to = was


def _handle_set_telemetry_destination(args, cid, conn):
    """set_telemetry_destination <address> — checked (_arg_telemetry_destination), passed to RTI, answered with RTI's
    verdict, as before. It OVERRIDES a reader's subscription: accepted, the stream no longer follows that reader, and
    its leaving changes nothing. The subscription is set aside BEFORE RTI is asked (the status watcher re-sends a
    followed reader's address) and put back when RTI refuses."""
    global _telemetry_by, _telemetry_to
    if len(args) != 1:
        msg = f"set_telemetry_destination needs 1 arg(s), got {len(args)}"
        _log_exec_reject(cid, "BAD_ARGS", msg, command="set_telemetry_destination")
        return reply(conn, {"id": cid, "status": "error", "code": "BAD_ARGS", "message": msg})
    try:
        dest = _arg_telemetry_destination(args[0])
    except ValueError as e:
        msg = f"set_telemetry_destination: {list(args)} — expected {e}"
        _log_exec_reject(cid, "BAD_ARGS", msg, command="set_telemetry_destination")
        return reply(conn, {"id": cid, "status": "error", "code": "BAD_ARGS", "message": msg})
    with _telemetry_lock:
        was = (_telemetry_by, _telemetry_to)
        _telemetry_by, _telemetry_to = None, None
    if _answered(conn, cid, _fmt_command("set_telemetry_destination", list(args)), f"set_telemetry_destination:{dest}"):
        if was[0] is not None:
            log_tcp.warning("the UDP telemetry no longer follows %s: set_telemetry_destination(%s) by %s",
                            _client_origin(was[0]), dest, _client_origin(conn))
        return
    with _telemetry_lock:
        if _telemetry_by is None:
            _telemetry_by, _telemetry_to = was


def _restore_telemetry(conn, why):
    """The reader the UDP telemetry followed has gone: back to system.xml's destination (RTI logs the change). Safe
    for any connection; -> True when it was the reader. The executor's own message: nobody waits for RTI's answer."""
    global _telemetry_by, _telemetry_to
    with _telemetry_lock:
        if conn is None or _telemetry_by is not conn:
            return False
        _telemetry_by, _telemetry_to = None, None
    send_to_rti(f"set_telemetry_destination:{_TELEMETRY_START}", None, "TCP")
    log_tcp.info("the UDP telemetry goes back to %s: %s %s", _TELEMETRY_START, _client_origin(conn), why)
    return True


_telemetry_kept = [0.0]                  # time.monotonic() of the last re-send (the status watcher's thread only)


def _keep_telemetry_subscription(now=None):
    """Called by the status watcher: while a reader is followed and RTI runs, RTI's destination must be that reader's
    address. An RTI that restarted starts with system.xml's again — the reader is still connected, so its address is
    sent again (no answer wanted), at most once per TELEMETRY_KEEP_S. -> True when it re-sent."""
    conn, dest = _telemetry_reader()
    if conn is None or not _rti_alive():
        return False
    now = time.monotonic() if now is None else now
    if _telemetry_status().get("destination") in (None, dest) or now - _telemetry_kept[0] < TELEMETRY_KEEP_S:
        return False
    # Checked again and sent under the lock (review V7, 2026-12-20): the reader leaving, unsubscribing or an override
    # in between sends its own destination only after this one — before, this re-send could follow it, and RTI kept
    # streaming to a reader that had gone, with nobody left to send it back.
    with _telemetry_lock:
        if _telemetry_by is not conn or _telemetry_to != dest:
            return False
        _telemetry_kept[0] = now
        send_to_rti(f"set_telemetry_destination:{dest}", None, "TCP")
    log_tcp.info("the UDP telemetry follows %s again: %s (RTI had another destination)", _client_origin(conn), dest)
    return True


def _telemetry_status() -> dict:
    """RTI's packets as RTI last published them (shared_data.telemetry_status): {} before RTI has started."""
    try:
        return json.loads(shared_data.telemetry_status.get() or "{}")
    except ValueError:
        return {}


def _arg_recipe(v):
    if str(v).strip() not in _recipe_names():
        raise ValueError("a recipe on disk: " + ", ".join(_recipe_names()))
    return str(v).strip()


def _arg_free_joint(v):
    """free_joint's joint: 1..JOINT_NUM, or 0 = hold it again."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"a joint number 1-{JOINT_NUM}, or 0") from None
    if not (math.isfinite(f) and f == int(f) and 0 <= int(f) <= JOINT_NUM):
        raise ValueError(f"a joint number 1-{JOINT_NUM}, or 0")
    return str(int(f))


def _arg_joint_number(v):
    """A joint NUMBER as the API counts it since command protocol 4 (2026-11-22, review P1, the user: "all from 1"):
    1 for J1 up to the last joint, a whole number — returned as the 0-based index the robot's internals use. 0 is
    refused by name (it was J1 before protocol 4); a fraction is refused, never truncated."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"a joint number 1-{JOINT_NUM}") from None
    if math.isfinite(f) and f == 0:
        raise ValueError(f"a joint number 1-{JOINT_NUM} — joints count from 1 (1 is J1) since command protocol 4")
    if not (math.isfinite(f) and f == int(f) and 1 <= int(f) <= JOINT_NUM):
        raise ValueError(f"a joint number 1-{JOINT_NUM}")
    return int(f) - 1


def _arg_jog_joint(v):
    """jog's joint: 1 for J1 (protocol 4; it counted from 0 before), forwarded to RTI as its 0-based index
    (2026-10-24: a joint past the last was "ok" and RTI raised)."""
    return str(_arg_joint_number(v))


def _arg_whole(v):
    """A whole number (jog's direction: its sign counts)."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise ValueError("a whole number") from None
    if not (math.isfinite(f) and f == int(f)):
        raise ValueError("a whole number")
    return str(int(f))


def _arg_jog_percent(v):
    """jog's speed: percent of the joint's speed limit, 0 to 100 (command protocol 2, 2026-10-24: it was a fraction
    0-1). RTI's jog_set keeps its fraction, so it is passed on divided by 100. A NaN ran the joint at FULL speed until
    2026-10-24 (RTI's clamp max(0, min(1, nan)) is 1)."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise ValueError("a percent from 0 to 100") from None
    if not (math.isfinite(f) and 0.0 <= f <= 100.0):
        raise ValueError("a percent from 0 to 100")
    return repr(f / 100.0)


# Each joint's current limit as the drive has it now (2026-10-24): set_pid_gains changes it, and joint_test checked
# against the start-up value while RTI checks the live one — an "ok" here, refused silently there.
_live_ilim = [float(v) for v in cfg['motor_Ilim'][:JOINT_NUM]]
_JOINT_TEST_MAX_DEG = 15.0          # robotics/joint_test.py MAX_AMPLITUDE_DEG / MAX_SPEED_DPS / MIN_SPEED_DPS
_JOINT_TEST_MAX_DPS = 10.0
_JOINT_TEST_MIN_DPS = 0.5           # review D14 (2026-11-20): a tiny speed was a test of hours on the test current


def _handle_joint_test(args, cid, conn):
    """joint_test [joint, amplitude_deg, speed_dps, current_ma] — a small powered test move of one joint and back
    (robotics/joint_test.py, 2026-10-18); [0, ...] stops it. Each value checked here (BAD_ARGS, nothing sent): the
    joint 1..N, 0 < |amplitude| <= 15 deg, 0.5 <= speed <= 10 deg/s, 0 < current <= that joint's current limit."""
    def bad(msg):
        _log_exec_reject(cid, "BAD_ARGS", msg, command=_fmt_command("joint_test", args))
        return reply(conn, {"id": cid, "status": "error", "code": "BAD_ARGS", "message": msg})
    if len(args) != 4:
        return bad(f"joint_test needs [joint, amplitude_deg, speed_dps, current_ma], got {len(args)} arg(s)")
    try:
        j, a, v, c = _whole_number(args[0]), float(args[1]), float(args[2]), float(args[3])
    except (TypeError, ValueError):
        return bad(f"joint_test: {list(args)} — expected numbers")
    if not 0 <= j <= JOINT_NUM:
        return bad(f"joint_test: joint {j} — expected 1-{JOINT_NUM}, or 0 to stop")
    if j and not (all(math.isfinite(x) for x in (a, v, c)) and 0 < abs(a) <= _JOINT_TEST_MAX_DEG
                  and _JOINT_TEST_MIN_DPS <= v <= _JOINT_TEST_MAX_DPS and 0 < c <= _live_ilim[j - 1]):
        return bad(f"joint_test: amplitude 0-{_JOINT_TEST_MAX_DEG:g} deg, speed {_JOINT_TEST_MIN_DPS:g}-"
                   f"{_JOINT_TEST_MAX_DPS:g} deg/s, current up to J{j}'s limit ({_live_ilim[j - 1]:.0f} mA)")
    _answered(conn, cid, _fmt_command("joint_test", [j, a, v, c]), f"joint_test:{j}:{a!r}:{v!r}:{c!r}")


def _joint_test_status(rti):
    """status()["joint_test"] from rti['joint_test'] (robotics/joint_test.py RESULT_FIELDS)."""
    r = rti["joint_test"]
    out = {k: round(float(r[i]), 3) for i, k in enumerate(_JOINT_TEST_FIELDS)}
    out["joint"], out["seq"] = int(r[0]), int(r[7])
    out["state"] = _JOINT_TEST_STATES.get(int(r[1]), "idle")
    return out


_JOINT_TEST_FIELDS = ("joint", "state", "amplitude_deg", "moved_deg", "max_error_deg", "peak_current_ma",
                      "end_error_deg", "seq")
_JOINT_TEST_STATES = {0: "idle", 1: "running", 2: "done", 3: "fell_behind", 4: "stopped"}


# The client whose jog moves the arm (2026-10-24, user: a lost client's jog "should" stop): a jog has no time-out of
# its own, so a program that died mid-jog left the joint running to its limit. handle_client's cleanup sends jog_stop
# when this client disconnects while the robot is in JOG mode.
_jog_conn = None


# A held jog's dead-man (2026-11-18 review G3; user: "RTI + dashboard"). The dashboard sends jog_alive every 0.2 s
# while a jog button / joystick is pressed — from the BROWSER, so a lost release (a context menu, a tab switched) or a
# lost connection stops the alives; the status watcher then stops that connection's jog. A program's jog() sends no
# alives and is not watched (its jog runs until jog_stop or its disconnect, as before).
JOG_ALIVE_S = 0.6
# conn: the connection that sends alives; until: its last alive + JOG_ALIVE_S; jogging: its jog runs (a jog after the
# alives began, until its jog_stop) — only a running jog is watched (alives may go on a moment after a jog_stop the
# dashboard sent when the pointer left the button).
_jog_alive = {"conn": None, "until": 0.0, "jogging": False}
_jog_alive_lock = threading.Lock()


def _handle_jog_alive(args, cid, conn):
    """jog_alive — keep this connection's jog going JOG_ALIVE_S more; from the first one its jog is stopped when the
    alives stop (_check_jog_alive). Never forwarded to RTI."""
    if args:
        return _bad_args(cid, conn, "jog_alive", "jog_alive takes no arguments")
    with _jog_alive_lock:
        if _jog_alive["conn"] is not conn:
            _jog_alive.update(conn=conn, jogging=False)
        _jog_alive["until"] = time.monotonic() + JOG_ALIVE_S
    reply(conn, {"id": cid, "status": "ok"})


def _note_jog(conn, running):
    """A jog started (running) or stopped by `conn`: watched when `conn` sends alives."""
    with _jog_alive_lock:
        if _jog_alive["conn"] is conn:
            _jog_alive["jogging"] = running


def _forget_jog_alive(conn):
    """A gone connection: nothing to keep alive any more."""
    with _jog_alive_lock:
        if _jog_alive["conn"] is conn:
            _jog_alive.update(conn=None, jogging=False)


def _check_jog_alive():
    """The status watcher, every pass: a running watched jog whose alives stopped for JOG_ALIVE_S -> jog_stop (once)."""
    with _jog_alive_lock:
        conn = _jog_alive["conn"]
        if conn is None or time.monotonic() < _jog_alive["until"]:
            return
        jogging = _jog_alive["jogging"]
        _jog_alive.update(conn=None, jogging=False)
    if jogging and _jog_conn is conn and shared_data.robot_mode.get() == "JOG":
        send_to_rti("jog_stop", None, "TCP")
        log_stop.warning("a held jog was not kept alive for %.1f s (its button's release or its connection was lost): "
                         "jog stopped", JOG_ALIVE_S)


def _handle_jog_stop(args, cid, conn):
    """jog_stop -> RTI: the joint brakes to rest; this connection's jog is no longer watched."""
    _note_jog(conn, False)
    _answered(conn, cid, "jog_stop", "jog_stop")


def _handle_jog(args, cid, conn):
    """jog [joint, direction, speed %] -> RTI jog_set (each value checked: _arg_jog_joint, _arg_whole,
    _arg_jog_percent)."""
    global _jog_conn
    _jog_conn = conn
    _note_jog(conn, True)                     # watched when this connection sends alives (2026-11-18 review G3)
    return _forward_fmt("jog_set", "jog", 3, (_arg_jog_joint, _arg_whole, _arg_jog_percent))(args, cid, conn)


def _arg_jog_axis(v):
    """jog_cartesian's axis: a name the line tracker knows (robotics/cart_jog_path.AXES), in any case."""
    name = str(v).strip().lower()
    if name not in JOG_AXES:
        raise ValueError("one of " + ", ".join(JOG_AXES))
    return name


def _arg_jog_frame(v):
    """jog_cartesian's frame: "base" or "tool" (robotics/cart_jog_path.FRAMES), in any case."""
    name = str(v).strip().lower()
    if name not in JOG_FRAMES:
        raise ValueError("one of " + ", ".join(JOG_FRAMES))
    return name


def _handle_jog_cartesian(args, cid, conn):
    """jog_cartesian [axis, direction, speed %, frame] -> RTI jog_cartesian (each value checked: _arg_jog_axis,
    _arg_whole, _arg_jog_percent, _arg_jog_frame). This connection's jog from now on, as a joint jog: its dead-man
    (jog_alive) and its disconnect stop it."""
    global _jog_conn
    _jog_conn = conn
    _note_jog(conn, True)
    return _forward_fmt("jog_cartesian", "jog_cartesian", 4,
                        (_arg_jog_axis, _arg_whole, _arg_jog_percent, _arg_jog_frame))(args, cid, conn)


_JOG_PROFILES = ("trapezoidal", "scurve")       # robotics/jog.py _PROFILE_TO_IDX (pinned by test_exec_command_args)
_JOG_CONTROL_MODES = ("pid", "pd")              # robotics/jog.py _CONTROL_TO_IDX
# The jog's names in any case, with the usual spellings (2026-10-24: "SCurve" or "trapezoid" were BAD_ARGS, unlike
# set_profile's).
_JOG_PROFILE_SPELLINGS = {"trapezoidal": "trapezoidal", "trapezoid": "trapezoidal", "trap": "trapezoidal",
                          "scurve": "scurve", "s_curve": "scurve", "s-curve": "scurve"}


def _arg_jog_profile(v):
    name = _JOG_PROFILE_SPELLINGS.get(str(v).strip().lower())
    if name is None:
        raise ValueError("one of " + ", ".join(_JOG_PROFILES))
    return name


def _arg_jog_control_mode(v):
    name = str(v).strip().lower()
    if name not in _JOG_CONTROL_MODES:
        raise ValueError("one of " + ", ".join(_JOG_CONTROL_MODES))
    return name


def _forward_fmt(prefix, cmd_name, argc, checks=None):
    """Build a handler that forwards `prefix:arg0:arg1:...` to RTI (its colon-delimited wire
    format, e.g. jog_set:2:1:0.5). `argc` is the exact arg count; a mismatch is rejected, not
    forwarded, so a malformed call can never reach RTI as a truncated command. `checks`: one value
    check per argument (_arg_switch, ...) — a value it refuses is BAD_ARGS, never forwarded."""
    def handler(args, cid, conn):
        if len(args) != argc:
            msg = f"{cmd_name} needs {argc} arg(s), got {len(args)}"
            _log_exec_reject(cid, "BAD_ARGS", msg, command=cmd_name)
            return reply(conn, {"id": cid, "status": "error", "code": "BAD_ARGS", "message": msg})
        # The activity log names the command as the program sent it (2026-11-22, protocol 4): it showed RTI's converted
        # values — jog(1, -1, 20) appeared as jog(0, -1, 0.2), joint 0 at a fraction, contradicting the API.
        sent = list(args)
        if checks:
            try:
                args = [chk(a) for chk, a in zip(checks, args)]
            except ValueError as e:
                msg = f"{cmd_name}: {list(args)} — expected {e}"
                _log_exec_reject(cid, "BAD_ARGS", msg, command=cmd_name)
                return reply(conn, {"id": cid, "status": "error", "code": "BAD_ARGS", "message": msg})
        rti_msg = ":".join([prefix] + [str(a) for a in args])
        _answered(conn, cid, _fmt_command(cmd_name, sent), rti_msg)
    return handler


def _gripper_only(handler, cmd_name):
    """Refuse a gripper command on a robot without a CAN gripper (2026-10-24: answered "ok" and nothing happened)."""
    def checked(args, cid, conn):
        if not _HAS_CAN_GRIPPER:
            why = f"{cmd_name}: this robot has no CAN gripper (the active gripper XML's <CAN_gripper> is not 1)"
            _log_exec_reject(cid, "NO_GRIPPER", why, command=cmd_name)
            return reply(conn, {"id": cid, "status": "error", "code": "NO_GRIPPER", "message": why})
        return handler(args, cid, conn)
    return checked


_QUEUED_GRIPPER_COMMANDS = ("open_gripper", "close_gripper", "move_gripper")


def _queued_gripper_problem():
    """(code, why) when a queued gripper command cannot run, else None (2026-10-24): without a CAN gripper it waited
    out its 5 s on shared memory nothing writes; in motor mode RTI sends the gripper no target, so it failed after 5 s
    or "settled" at once on a stale position."""
    if not _HAS_CAN_GRIPPER:
        return "NO_GRIPPER", "this robot has no CAN gripper (the active gripper XML's <CAN_gripper> is not 1)"
    if int(shared_data.rti['gripper_ctrl_mode'][0]) == 1:
        return "GRIPPER_MOTOR_MODE", "the gripper is in motor mode: set_gripper_ctrl_mode(2) first"
    return None


def _gripper_status():
    g = shared_data.gripper
    return {"mode": {1: "motor", 2: "firmware"}.get(int(shared_data.rti['gripper_ctrl_mode'][0]), "unknown"),
            "calibrated": bool(int(g['gripper_calibrated'][0])), "position": int(g['gripper_position'][0]),
            "code": int(g['gripper_object_detection'][0]),
            # the Change-gripper mode (2026-11-17): the gripper is being swapped; "answering": its drive answers now
            "changing": bool(shared_data.rti["gripper_change"][0] >= 0.5),
            "answering": bool(shared_data.rti["CAN_gripper_connected"][0] >= 0.5),
            # the fitted drive's tool id and the gripper files that declare it (P2a: the proposal), the apply failed
            "tool_id": _gripper_drive_id(), "proposed": _gripper_proposal(_gripper_drive_id()),
            "apply_failed": bool(shared_data.rti["gripper_change"][0] >= 1.5)}


def _gripper_drive_id():
    """The fitted gripper drive's tool id as RTI publishes it (rti['gripper_tool'][0]), None while unknown."""
    v = float(shared_data.rti["gripper_tool"][0])
    return None if v < 0 else int(v)


def _hall_check_status(rti):
    """status()["hall_check"] from the shared memory RTI's robotics/hall_check.py writes (NaN / -1 -> None)."""
    pin = int(rti["hall_check_pin"][0])
    edges = [None if v != v else round(float(v), 2) for v in rti["hall_check_edge_deg"][:2]]
    return {"joint": int(rti["hall_check_joint"][0]), "pin": None if pin < 0 else pin,
            "changes": int(rti["hall_check_changes"][0]), "edge_deg": edges}


# Gains RTI's _handle_set_pid_gains reads off the command dict, per joint (or the gripper). speed_est (2026-12-01,
# TODO/gains_tuning_plan.md T8): the drive's speed estimate, Hz (parameter 51) — RTI sends it before the gains;
# speed_est_kind (2026-12-03): its kind (parameter 50: 0 average, 1 PLL, 2 direct PLL), sent with it.
_PID_GAIN_KEYS = ("KPP", "KPV", "KIV", "KPIQ", "KIIQ", "KP", "KD", "Ilim", "vel_lim", "vlim", "speed_est",
                  "speed_est_kind")


def _pid_gains_problem(args):
    """(joint, gains, None) for a valid set_pid_gains dict, else (None, {}, why). Checked here, not left to RTI
    (2026-10-13): RTI silently ignores a joint it does not have, so a wrong index was answered "ok" and changed
    nothing; an unknown gain name (a typo) was dropped the same way. 2026-10-24: the arm's joints only (RTI ignored the
    gripper's index after an "ok"), no negative gain, and the robot XML's Ilim / vel_lim are ceilings nobody exceeds
    (CLAUDE.md "Limits live in the robot XML"). 2026-12-05: the XML's voltage limit too — vlim was not checked, so a
    program could set any voltage. 0 asks for the supply voltage (a mode), so it is refused where the XML sets a limit;
    a joint whose XML says 0 (the supply voltage) takes any value. 1-5999 mV becomes 6000 in RTI, at most an XML limit
    (the XML loader holds a real limit at 6000 or more)."""
    if not isinstance(args, dict) or "joint" not in args:
        return None, {}, "set_pid_gains needs a dict with a 'joint' field and one or more gains"
    unknown = sorted(k for k in args if k != "joint" and k not in _PID_GAIN_KEYS)
    try:
        # the joint counts from 1 since command protocol 4 (2026-11-22, review P1); the robot's index from 0
        joint = _arg_joint_number(args["joint"])
    except ValueError as e:
        return None, {}, f"set_pid_gains: joint {args['joint']!r} — expected {e}"
    try:
        gains = {k: float(args[k]) for k in _PID_GAIN_KEYS if k in args}
    except (TypeError, ValueError):
        return None, {}, f"set_pid_gains: every gain must be a number ({args})"
    if not all(math.isfinite(v) for v in gains.values()):
        return None, {}, f"set_pid_gains: every gain must be a finite number ({gains})"
    if any(v < 0 for k, v in gains.items() if k not in ("Ilim", "vel_lim")):
        return None, {}, f"set_pid_gains: a gain cannot be negative ({gains})"
    for key, ceiling_key, unit in (("Ilim", "motor_Ilim", " mA"), ("vel_lim", "motor_velocity_limit", "")):
        ceiling = float(cfg[ceiling_key][joint])
        if key in gains and not 0 < gains[key] <= ceiling:
            return None, {}, (f"set_pid_gains: {key} {gains[key]:g}{unit} — more than 0 and at most J{joint + 1}'s "
                              f"limit in the robot XML ({ceiling:g}{unit})")
    vlim_ceiling = float(cfg["motor_voltage_limit"][joint]) if "vlim" in gains else 0.0
    if vlim_ceiling > 0 and not 0 < gains["vlim"] <= vlim_ceiling:
        return None, {}, (f"set_pid_gains: vlim {gains['vlim']:g} mV — more than 0 and at most J{joint + 1}'s limit in "
                          f"the robot XML ({vlim_ceiling:g} mV); 0 would be the supply voltage")
    if "speed_est" in gains:
        from utility.drive_params import SPEED_EST_MAX_HZ, SPEED_EST_MIN_HZ
        v = gains["speed_est"]
        if v != int(v) or not SPEED_EST_MIN_HZ <= v <= SPEED_EST_MAX_HZ:
            return None, {}, (f"set_pid_gains: speed_est {v:g} — the drive's speed estimate, a whole number of Hz from "
                              f"{SPEED_EST_MIN_HZ} to {SPEED_EST_MAX_HZ}")
    if "speed_est_kind" in gains:
        from utility.drive_params import joints_only_problem
        why = joints_only_problem(50, gains["speed_est_kind"])
        if why:
            return None, {}, f"set_pid_gains: speed_est_kind {gains['speed_est_kind']:g} — {why}"
    if unknown:
        return None, {}, f"set_pid_gains: unknown gain(s) {unknown} — known: {', '.join(_PID_GAIN_KEYS)}"
    if not gains:
        return None, {}, "set_pid_gains: no gain given"
    return joint, gains, None


def _pid_gains_busy():
    """What set_pid_gains must not interrupt, or None (2026-10-24). Every call re-sends the joint's whole drive
    configuration, its normal current limit included: never while homing (its stall detection relies on the homing
    current limit) or while the Hall check, a freed joint or a joint test holds a joint at its own, lowered limit."""
    if shared_data.robot_mode.get() == "HOMING":
        return "homing"
    if int(shared_data.rti["hall_check_joint"][0]) > 0:
        return "the Hall sensor check"
    if int(shared_data.rti["free_joint"][0]) > 0:
        return "a freed joint"
    if int(shared_data.rti["joint_test"][1]) == 1:
        return "a joint test"
    return None


def _handle_set_pid_gains(args, cid, conn):
    """set_pid_gains carries {joint, <gain>: value, ...} as a dict (RTI reads the fields off the
    command dict, not a colon string), so forward the dict whole via send_payload_to_rti."""
    joint, gains, msg = _pid_gains_problem(args)
    if msg is not None:
        _log_exec_reject(cid, "BAD_ARGS", msg, command="set_pid_gains")
        return reply(conn, {"id": cid, "status": "error", "code": "BAD_ARGS", "message": msg})
    busy = _pid_gains_busy()
    if busy is not None:
        msg = f"set_pid_gains: not while {busy} runs — it sets the joint's current limit"
        _log_exec_reject(cid, "REJECTED", msg, command="set_pid_gains")
        return reply(conn, {"id": cid, "status": "error", "code": "REJECTED", "message": msg})
    payload = {"msg": "set_pid_gains", "joint": joint, **gains}
    refusal = ask_rti(payload, cid)
    if refusal is None and "Ilim" in gains:
        _live_ilim[joint] = float(gains["Ilim"])          # joint_test checks against what the drive has now
    # The gains themselves in the activity log (2026-10-24: only the joint was recorded).
    _reply_answer(conn, cid, _fmt_command("set_pid_gains", [joint + 1, gains]), refusal)   # the joint as the API counts


def _bool_arg(args, cid, conn, command, *, required):
    """The one boolean argument of take_control / set_force_confirm, read strictly as every switch is (_arg_switch:
    true / false, 1 / 0, "1" / "0"). None after a BAD_ARGS reply. Until 2026-10-23 these read bool(args[0]): a raw
    JSON "false" was True — for take_control, a FORCED takeover (user: "Strict booleans")."""
    args = [] if args is None else args
    if not isinstance(args, (list, tuple)) or len(args) > 1 or (required and not args):
        why = f"{command} takes {'one argument' if required else 'at most one argument'}: true or false"
    else:
        try:
            return _arg_switch(args[0]) == "1" if args else False
        except ValueError:
            why = f"{command}: {args[0]!r} is not true or false (or 1 / 0)"
    _log_exec_reject(cid, "BAD_ARGS", why, command=command)
    reply(conn, {"id": cid, "status": "error", "code": "BAD_ARGS", "message": why})
    return None


def _handle_set_force_confirm(args, cid, conn):
    """set_force_confirm(enabled) — require a control-box button press for a FORCED takeover.

    Operator policy, so it lives in shared memory and the GUI owns the switch. Ships OFF: the
    feature changes who can take the arm, and that should be a deliberate choice rather than
    something that appears under an existing installation after an update.
    """
    on = _bool_arg(args, cid, conn, "set_force_confirm", required=True)
    if on is None:
        return
    # Raising protection: anyone, always. Lowering it: only the control holder (or nobody
    # holding). Without that asymmetry the gate is one command deep — a remote client would
    # simply disable it and then force-take, and the button would never be asked for.
    if not on:
        holder = control_holder()
        if holder is not None and holder != _client_label(conn):
            why = (f"cannot disable the takeover confirmation while {holder} holds control. "
                   f"Raising protection is always allowed; lowering it is not.")
            _log_exec_reject(cid, "CONTROL_HELD", why, command="set_force_confirm(False)")
            return reply(conn, {"id": cid, "status": "error", "code": "CONTROL_HELD",
                                "message": why, "holder": holder})
    shared_data.rti["force_confirm_enabled"][0] = 1.0 if on else 0.0
    log_control.warning("forced-takeover button confirmation %s", "ENABLED" if on else "DISABLED")
    _broadcast_status(current_status())
    reply(conn, {"id": cid, "status": "ok", "data": {"force_confirm": on}})


def _complete_takeover(cid, conn, force):
    """Claim control for `conn` and reply. Shared by the immediate and the confirmed path."""
    got, why = _claim_control(conn, force=force)
    if not got:
        return reply(conn, {"id": cid, "status": "error", "code": "CONTROL_HELD",
                            "message": why, "holder": control_holder()})
    if conn not in active_clients:
        # The requester hung up between the button press and this claim. handle_client has
        # already run its release, so without this the arm would sit owned by a dead socket
        # until the idle timeout.
        _release_control(conn, "requester disconnected during takeover")
        return
    _broadcast_status(current_status())     # everyone sees the new holder at once
    reply(conn, {"id": cid, "status": "ok", "data": {"holder": control_holder()}})


def _confirmed_takeover_worker(cid, conn):
    """Wait at the control box, then complete or refuse. Runs on its own thread.

    Every path must end in exactly one reply — the client is blocked on this id — so the whole
    body is guarded: an unexpected exception becomes an error reply, not a 30 s silence.
    """
    try:
        ok, why = _await_physical_confirm(_client_label(conn),
                                          alive=lambda: conn in active_clients)
        if not ok:
            _log_exec_reject(cid, "CONFIRM_REQUIRED", why, command="take_control(force)")
            return reply(conn, {"id": cid, "status": "error", "code": "CONFIRM_REQUIRED",
                                "message": why, "holder": control_holder()})
        _complete_takeover(cid, conn, force=True)
    except Exception as exc:
        log_control.exception("confirmed takeover crashed")
        reply(conn, {"id": cid, "status": "error", "code": "INTERNAL",
                     "message": f"takeover failed: {exc}"})
    finally:
        _confirm_lock.release()


def _handle_take_control(args, cid, conn):
    """take_control([force]) — claim control explicitly, optionally taking it from a holder.

    Normally unnecessary: ownership attaches on the first owned command. This exists for the
    deliberate takeover — a wedged session, or an operator who needs the arm now — and for a
    client that wants to reserve control before it starts issuing commands.
    """
    force = _bool_arg(args, cid, conn, "take_control", required=False)
    if force is None:
        return
    # Only a takeover FROM ANOTHER, LIVE HOLDER needs physical confirmation. Forcing an unheld robot
    # is just a claim, and gating that would make the feature an obstacle rather than a guard; nor
    # does the holder's own forced take (it holds control already — 2026-10-23).
    if force and _force_confirm_required() and control_holder() not in (None, _client_label(conn)):
        if not _confirm_lock.acquire(blocking=False):
            msg = ("another takeover request is already waiting at the control box — "
                   "answer or wait it out, then retry.")
            _log_exec_reject(cid, "CONFIRM_BUSY", msg, command="take_control(force)")
            return reply(conn, {"id": cid, "status": "error", "code": "CONFIRM_BUSY",
                                "message": msg, "holder": control_holder()})
        # The wait is up to 20 s. handle_client reads and dispatches ONE command at a time, so
        # waiting HERE would leave every later command from this client unread — including its
        # own disable/stop. That is the GUI's exact situation: one connection carries both the
        # takeover and the Disable button. So the wait goes on its own thread and this handler
        # returns; the worker sends the reply.
        try:
            threading.Thread(target=_confirmed_takeover_worker, args=(cid, conn),
                             name="takeover-confirm", daemon=True).start()
        except Exception:
            _confirm_lock.release()    # the worker owns the release; it never started
            raise
        return
    _complete_takeover(cid, conn, force)


RTI_STOP_WAIT_S = 2.0       # the longest rti_connect waits for a stopping RTI session (braking + its 0.5 s hold)


def _rti_stopping():
    """True while an RTI session brakes to rest or holds after its stop (sub-state 3 / 4, in an RTI mode)."""
    try:
        return (shared_data.robot_mode.get() in _RTI_MODES
                and float(shared_data.rti["rti_substate"][0]) >= _RTI_DRIVING_MIN + 1.0)
    except (KeyError, IndexError, TypeError, ValueError):
        return False


def _handle_rti_connect(args, cid, conn):
    """rti_connect [pc_ip, rate or "", transport] — refused while a PC drives the arm (2026-10-24: it dropped the
    claim and held the measured pose at once, a hard stop from speed) and from the other RTI mode (RTI refused that
    mode change, but the pairing changed anyway). The protocol rule already limits it to IDLE / RTI / SOFT_RTI."""
    # The mode follows the rate as the forwarder reads it (review C20 / 16, 2026-11-22): a JSON null rate was SOFT_RTI
    # here (str(None) is "None") and hard RTI when forwarded. A rate it cannot read is refused there (BAD_ARGS).
    try:
        rate = _arg_opt_rate(args[1]) if len(args) >= 2 else ""
    except ValueError:
        rate = ""
    want = "SOFT_RTI" if rate else "RTI"
    # A session that is stopping (after rti_release(), RTIClient.stop() or a lost link) ends by itself within its
    # braking + hold: wait for it rather than refuse (2026-10-25: api_tests/41 re-paired right after a release and was
    # refused). Only control that is still ACTIVE refuses at once.
    deadline = time.monotonic() + RTI_STOP_WAIT_S
    while _rti_stopping() and time.monotonic() < deadline:
        time.sleep(0.01)
    mode = shared_data.robot_mode.get()
    why = None
    if _rti_stopping():
        why = f"the RTI session is still stopping after {RTI_STOP_WAIT_S:g} s: try again once it has stopped"
    elif _rti_driving():
        why = "a PC is driving the arm (an RTI session's control is active): rti_release() first"
    elif mode in _RTI_MODES and mode != want:
        why = f"the robot is in {mode}; rti_connect for {want} needs IDLE: rti_disconnect() first"
    if why is not None:
        _log_exec_reject(cid, "REJECTED", why, command=_fmt_command("rti_connect", args))
        return reply(conn, {"id": cid, "status": "error", "code": "REJECTED", "message": why})
    return _forward_fmt("rti_connect", "rti_connect", 3, (_arg_ipv4, _arg_opt_rate, _arg_transport))(args, cid, conn)


_GRAVITY_STILL_RAD_S = math.radians(float(_sys["safety_monitor"].get("hold_still_dps", 0.5)))


def _handle_set_gravity_comp(args, cid, conn):
    """set_gravity_comp [on] — refused while a joint is commanded to move or a PC drives the arm in RTI (2026-10-24,
    user: "Refuse while moving / torque"): the switch acts at once, so mid-move the position loops had to catch the
    weight, and in an RTI torque stream nothing caught it. RTI does not publish the stream type, so every RTI session
    with control counts; a PC uses rti_set_gravity_comp for its own session."""
    moving = bool(np.any(np.abs(shared_data.joint['joint_speed_commanded'][:JOINT_NUM]) > _GRAVITY_STILL_RAD_S))
    why = ("a joint is commanded to move: switch it with the arm at rest" if moving else
           "a PC drives the arm in RTI: use rti_set_gravity_comp() for the session" if _rti_driving() else None)
    if why is not None:
        _log_exec_reject(cid, "REJECTED", f"set_gravity_comp: {why}", command=_fmt_command("set_gravity_comp", args))
        return reply(conn, {"id": cid, "status": "error", "code": "REJECTED", "message": f"set_gravity_comp: {why}"})
    return _forward_fmt("gravity_comp", "set_gravity_comp", 1, (_arg_switch,))(args, cid, conn)


# Collision detection (2026-10-24, user: "Back when the client leaves"): a change lasts while the client that made it
# holds control; when it releases control, loses it or disconnects, the reaction returns to system.xml's start value —
# a program that switched it off and crashed left every later program and the jogging unchecked until RTI restarted.
_COLLISION_START = str(_sys["safety_monitor"].get("collision", "warn"))
_COLLISION_MONITOR_ON = bool(_sys["safety_monitor"].get("enabled", 1))
_collision_by = None         # the connection whose change is in force, until it leaves


def _collision_checkable():
    """None when collision detection can check something, else why not: the monitor is switched off in system.xml, or
    the robot XML has no <collision_torque_nm> / <contact_torque_nm> above 0 (the monitor then checks nothing)."""
    if not _COLLISION_MONITOR_ON:
        return "the safety monitor is off in system.xml (<safety_monitor><enabled>)"
    nm = [float(v or 0) for v in (cfg.get('collision_torque_nm') or [])] + \
         [float(v or 0) for v in (cfg.get('contact_torque_nm') or [])]
    if not any(v > 0 for v in nm):
        return "the robot XML gives no joint a <collision_torque_nm> or <contact_torque_nm>"
    return None


def _handle_set_collision_detection(args, cid, conn):
    """set_collision_detection ["off" | "warn" | "stop"] — "warn" / "stop" refused when nothing can be checked
    (2026-10-24: "ok", and the robot then reported "off"). Its client's change is undone when it leaves."""
    global _collision_by
    word = str(args[0]).strip().lower() if len(args) == 1 else None
    why = _collision_checkable() if word in ("warn", "stop") else None
    if why is not None:
        _log_exec_reject(cid, "REJECTED", f"set_collision_detection: {why}",
                         command=_fmt_command("set_collision_detection", args))
        return reply(conn, {"id": cid, "status": "error", "code": "REJECTED",
                            "message": f"set_collision_detection: nothing can be checked — {why}"})
    _forward_fmt("collision_detection", "set_collision_detection", 1, (_arg_one_of("off", "warn", "stop"),))(
        args, cid, conn)
    if word in ("off", "warn", "stop"):
        _collision_by = None if word == _COLLISION_START else conn


def _restore_collision(conn, why):
    """The client that changed collision detection left control: back to the start value (RTI logs the change)."""
    global _collision_by
    if conn is None or _collision_by is not conn:
        return
    _collision_by = None
    send_to_rti(f"collision_detection:{_COLLISION_START}", None, "TCP")
    log_control.warning("collision detection back to %r: %s (%s)", _COLLISION_START, why, _client_origin(conn))


# Three of the safety monitor's checks, each "stop" or "warn" until RTI restarts (2026-12-10, the user: the dashboard's
# J5 test panel — pushing J5 by hand in the position hold without OVERSPEED / OUT_OF_RANGE / JOINT_SWING ending it). NOT
# undone when the client leaves control: the dashboard lets go of control 5 s after its last click.
SAFETY_CHECKS = ("overspeed", "joint_limit", "joint_swing")


def _handle_set_safety_check(args, cid, conn):
    """set_safety_check <overspeed | joint_limit | joint_swing> <warn | stop> — refused while system.xml switches the
    safety monitor off (nothing is checked then)."""
    if not _COLLISION_MONITOR_ON:
        why = "the safety monitor is off in system.xml (<safety_monitor><enabled>)"
        _log_exec_reject(cid, "REJECTED", f"set_safety_check: {why}", command=_fmt_command("set_safety_check", args))
        return reply(conn, {"id": cid, "status": "error", "code": "REJECTED",
                            "message": f"set_safety_check: nothing is checked — {why}"})
    return _forward_fmt("safety_check", "set_safety_check", 2,
                        (_arg_one_of(*SAFETY_CHECKS), _arg_one_of("warn", "stop")))(args, cid, conn)


def _handle_release_control(args, cid, conn):
    """release_control() — give up control. Refused while the caller holds control with its own moves still running
    (review C14, 2026-11-20, user: refuse): released, they played on with nobody responsible for them, and the
    stop-on-disconnect rule (2026-10-24) no longer applied. Otherwise always allowed."""
    with _owner_lock:
        holder = _owner_conn is conn
    if holder and _has_moves(conn):
        why = ("release_control: your moves are still running — wait for them (wait_idle()) or stop them (stop()) "
               "first, then release control")
        _log_exec_reject(cid, "REJECTED", why, command="release_control()")
        return reply(conn, {"id": cid, "status": "error", "code": "REJECTED", "message": why})
    released = _release_control(conn, "explicit release")
    if released:
        _broadcast_status(current_status())
    reply(conn, {"id": cid, "status": "ok", "data": {"released": released,
                                                     "holder": control_holder()}})


IMMEDIATE_HANDLERS = {
    "get_joints":       _handle_get_joints,
    "get_pose":         _handle_get_pose,
    "get_status":       _handle_get_status,
    "get_health":       _handle_get_health,            # diagnostics (2026-10-15)
    "get_hardware":     _handle_get_hardware,          # the first-run check's data (2026-10-18)
    "read_drive_parameters": _handle_read_drive_parameters,   # every drive's parameters (2026-11-16)
    "get_drive_parameters": _handle_get_drive_parameters,
    "start_drive_capture": _handle_start_drive_capture,       # one capture inside a drive, on demand (2026-11-30)
    "get_drive_capture": _handle_get_drive_capture,
    "write_encoder_table": _handle_write_encoder_table,       # a joint drive's encoder table (2026-12-10)
    "read_encoder_table": _handle_read_encoder_table,
    "get_encoder_table": _handle_get_encoder_table,
    "write_drive_parameter": _handle_write_drive_parameter,
    "save_drive_config":    _handle_save_drive_config,
    "save_drive_parameter_to_xml": _handle_save_drive_parameter_to_xml,
    "store_gripper_tool_id": _handle_store_gripper_tool_id,   # the gripper drive's tool id (2026-11-17)
    "begin_gripper_change": _handle_begin_gripper_change,     # the Change-gripper mode (2026-11-17)
    "end_gripper_change": _handle_end_gripper_change,
    "identify_arm":     _handle_identify_arm,        # sound through the motors (utility/sound.py, 2026-11-17)
    "beep":             _handle_beep,
    "play_tune":        _handle_play_tune,
    "play_sound":       _handle_play_sound,
    "set_sound":        _handle_set_sound,
    "get_versions":     _handle_get_versions,          # every part's version (2026-10-21)
    "get_motion_settings": _handle_get_motion_settings,  # the session's motion settings (review P8, 2026-11-22)
    "get_named_poses":  _handle_get_named_poses,       # standby, park, dh_reference, master (2026-11-30)
    "set_log_level":    _handle_set_log_level,
    "capture_telemetry": _handle_capture_telemetry,
    "stop_capture": _handle_stop_capture,
    "is_reachable":     _handle_is_reachable,
    "get_zones":        _handle_get_zones,
    "reload_zones":     _handle_reload_zones,
    "reload_filters":   _handle_reload_filters,
    "set_payload":      _handle_set_payload,
    "get_joint_walls":  _handle_get_joint_walls,
    "set_joint_wall":   _handle_set_joint_wall,
    "save_joint_walls": _handle_save_joint_walls,
    "set_joint_speed":  _handle_set_joint_speed,
    "set_blending":     _handle_set_blending,
    "set_profile":      _handle_set_profile,
    "set_ik_solver":   _handle_set_ik_solver,
    "set_completion_policy": _handle_set_completion_policy,
    "stop":             _handle_stop,
    "enable":           _forward_to_rti("enable", "enable"),
    "disable":          _forward_to_rti("disable", "disable"),
    "home":             _forward_to_rti("home", "home"),
    "accept_homing_reference": _forward_to_rti("homing_answer:accept", "accept_homing_reference"),
    "clear_errors":     _handle_clear_errors,
    "enter_exec_mode":  _forward_to_rti("set_mode:EXEC", "enter_exec_mode"),
    # pause/resume route to exec_pause/exec_resume: straight to the ExecHandler
    # instance (RTI.py MODE_HANDLERS lookup), not a mode transition or a generic
    # "pause" RTI never actually handled.
    "pause":            _handle_pause,          # + an optional stop kind (2026-12-11)
    "resume":           _forward_to_rti("exec_resume", "resume"),
    "set_speed_override": _handle_set_speed_override,   # the rate programs play at (2026-12-23)
    "set_digital_output": _handle_set_digital_output,
    "get_digital_input":  _handle_get_digital_input,
    # --- jog + live config (GUI migration Phase 1; see TODO/gui_executor_migration_plan.md) ---
    "enter_jog_mode":   _forward_to_rti("set_mode:JOG", "enter_jog_mode"),
    "enter_idle_mode":  _forward_to_rti("set_mode:IDLE", "enter_idle_mode"),
    # Firmware flashing. enter takes one optional arg: force=True appends :FORCE,
    # which bypasses RTI's parked-pose check for an operator who has physically
    # supported the arm. Exit is a plain return to IDLE.
    "safety_stop":         _forward_to_rti("set_mode:SAFETY_STOP", "safety_stop"),
    "release_safety_stop": _forward_to_rti("set_mode:IDLE", "release_safety_stop"),
    "enter_flashing_mode": _handle_enter_flashing_mode,
    "exit_flashing_mode":  _forward_to_rti("set_mode:IDLE", "exit_flashing_mode"),
    "jog":          _handle_jog,
    "jog_cartesian":    _handle_jog_cartesian,
    "jog_stop":         _handle_jog_stop,
    "jog_alive":        _handle_jog_alive,
    "set_jog_accel":        _forward_fmt("jog_accel", "set_jog_accel", 1, (_arg_positive,)),
    "set_jog_profile":      _forward_fmt("jog_profile", "set_jog_profile", 1, (_arg_jog_profile,)),
    "set_jog_jerk_factor":  _forward_fmt("jog_jerk_factor", "set_jog_jerk_factor", 1, (_arg_positive,)),
    "set_jog_control_mode": _forward_fmt("jog_control_mode", "set_jog_control_mode", 1, (_arg_jog_control_mode,)),
    "set_gravity_comp":     _handle_set_gravity_comp,      # refused while moving / an RTI session drives
    "set_friction_comp":    _forward_fmt("friction_comp", "set_friction_comp", 1, (_arg_switch,)),
    "set_inertia_comp":     _forward_fmt("inertia_comp", "set_inertia_comp", 1, (_arg_switch,)),
    "set_can_read_first":   _forward_fmt("can_read_first", "set_can_read_first", 1, (_arg_switch,)),   # TODO/can_tx_timing_plan.md option B
    "hall_check":       _forward_fmt("hall_check", "hall_check", 1, (_arg_switch,)),   # robotics/hall_check.py (IDLE only: COMMAND_RULES)
    "free_joint":       _forward_fmt("free_joint", "free_joint", 1, (_arg_free_joint,)),  # robotics/free_joint.py (IDLE only)
    # One joint's freedrive wall off for 5 s (utility/joint_wall_suspend.py, IDLE only); the same joint check: 1..N, 0
    "suspend_joint_wall": _forward_fmt("suspend_joint_wall", "suspend_joint_wall", 1, (_arg_free_joint,)),
    "apply_mastering":  _handle_apply_mastering,        # the saved home offsets at once (IDLE; the Mastering tab's Save)
    "joint_test":       _handle_joint_test,             # robotics/joint_test.py (IDLE + ENABLED)
    "set_coriolis_comp":    _forward_fmt("coriolis_comp", "set_coriolis_comp", 1, (_arg_switch,)),
    "set_friction_ff":      _forward_fmt("friction_ff", "set_friction_ff", 1, (_arg_switch,)),   # utility/friction_model.py
    # collision detection's reaction (utility/safety_monitor.py; a PC program that pushes on purpose): while its client
    # holds control, then back to system.xml's start value (2026-10-24)
    "set_collision_detection": _handle_set_collision_detection,
    # OVERSPEED / OUT_OF_RANGE / JOINT_SWING: stop or warn until RTI restarts (the J5 test panel, 2026-12-10)
    "set_safety_check": _handle_set_safety_check,
    "set_pid_gains":   _handle_set_pid_gains,
    "set_exec_control_mode": _handle_set_exec_control_mode,     # programs in PID or PD (2026-12-16)
    "set_joint_stiffness": _handle_set_joint_stiffness,         # a joint's PD gains in Nm/rad
    # --- RTI mode handshake (TODO/RTI_mode_plan.md §4d). The UDP setpoint stream
    # bypasses this process entirely and goes straight to RTI's socket; only the
    # session lifecycle is arbitrated here. rti_connect carries the PC's IP because
    # the robot cannot discover it before UDP starts.
    # Arity 3: pc_ip, the optional command rate, and the transport. An empty rate means
    # hard RTI; a number means SOFT_RTI and sizes the timeout. Transport is "udp" (default,
    # every existing caller) or "tcp". _forward_fmt validates EXACT arity, so the client
    # always sends all three fields rather than a variable-length call — a variable-length
    # rti_connect is how SOFT_RTI was made unreachable on its first hardware run.
    "rti_connect":      _handle_rti_connect,       # checked (2026-10-24): the IP, the rate, the transport
    "rti_claim":        _forward_to_rti("rti_claim", "rti_claim"),
    "rti_release":      _forward_to_rti("rti_release", "rti_release"),
    "rti_disconnect":   _forward_to_rti("rti_disconnect", "rti_disconnect"),
    # Strict switches (2026-10-24): RTI reads only "1" as on, so a raw JSON "true" switched these protections OFF.
    "rti_set_rate_limiter":     _forward_fmt("rti_set_rate_limiter", "rti_set_rate_limiter", 1, (_arg_switch,)),
    "rti_set_gravity_comp":     _forward_fmt("rti_set_gravity_comp", "rti_set_gravity_comp", 1, (_arg_switch,)),
    "rti_set_control_mode":     _forward_fmt("rti_set_control_mode", "rti_set_control_mode", 1, (_arg_jog_control_mode,)),
    # Values checked here (2026-10-24); RTI checks them again (and refuses what depends on its session, in its log).
    "rti_set_dynamics_ff":      _forward_fmt("rti_set_dynamics_ff", "rti_set_dynamics_ff", 1, (_arg_name,)),
    "rti_set_tcp_vel_limit":    _forward_fmt("rti_set_tcp_vel_limit", "rti_set_tcp_vel_limit", 1, (_arg_nonneg,)),
    "rti_set_command_timeout":  _forward_fmt("rti_set_command_timeout", "rti_set_command_timeout", 1, (_arg_positive,)),
    "rti_set_vel_scale":        _forward_fmt("rti_set_vel_scale", "rti_set_vel_scale", 1, (_arg_unit_share,)),
    "rti_set_servo_generator":  _forward_fmt("rti_set_servo_generator", "rti_set_servo_generator", 4,
                                             (_arg_name, _arg_opt_finite, _arg_opt_finite, _arg_opt_finite)),
    "rti_set_pace":             _forward_fmt("rti_set_pace", "rti_set_pace", 1, (_arg_nonneg,)),
    "rti_set_state_rate":       _forward_fmt("rti_set_state_rate", "rti_set_state_rate", 1, (_arg_nonneg,)),  # 0: every tick
    "reload_recipes":           _handle_reload_recipes,     # reads the files here, RTI parses from memory
    "take_control":             _handle_take_control,
    "release_control":          _handle_release_control,
    "set_force_confirm":        _handle_set_force_confirm,
    "rti_set_min_duration":     _forward_fmt("rti_set_min_duration", "rti_set_min_duration", 1, (_arg_nonneg,)),
    "set_recipe":               _forward_fmt("set_recipe", "set_recipe", 1, (_arg_recipe,)),
    "set_telemetry_format":     _forward_fmt("set_telemetry_format", "set_telemetry_format", 1,
                                             (_arg_one_of("text", "binary"),)),
    # Where the UDP telemetry goes: any address (the control holder), or the asking reader's own for as long as it
    # is connected (anyone: a read) — one reader at a time (2026-12-03)
    "set_telemetry_destination": _handle_set_telemetry_destination,
    "subscribe_telemetry":       _handle_subscribe_telemetry,
    "unsubscribe_telemetry":     _handle_unsubscribe_telemetry,
    "rti_set_start_pose_check": _forward_fmt("rti_set_start_pose_check",
                                             "rti_set_start_pose_check", 1, (_arg_switch,)),
    "rti_set_lowpass":  _forward_fmt("rti_set_lowpass", "rti_set_lowpass", 1, (_arg_nonneg,)),
    # The gripper's commands: refused without a CAN gripper; set_gripper's values checked (2026-10-24)
    "calibrate_gripper": _gripper_only(_forward_to_rti("gripper_calibrate", "calibrate_gripper"), "calibrate_gripper"),
    "set_gripper_ctrl_mode": _gripper_only(_forward_fmt("gripper_ctrl_mode", "set_gripper_ctrl_mode", 1,
                                                        (_arg_one_of("1", "2"),)), "set_gripper_ctrl_mode"),
    "set_gripper":       _gripper_only(_forward_fmt("gripper_set", "set_gripper", 4,
                                                    (_arg_byte, _arg_byte, _arg_gripper_current, _arg_switch)),
                                       "set_gripper"),
}


def handle_immediate(cmd, msg, cid, conn):
    handler = IMMEDIATE_HANDLERS.get(cmd)
    if handler is None:
        _log_exec_reject(cid, "UNHANDLED", f"immediate command '{cmd}' not handled", command=cmd)
        return reply(conn, {"id": cid, "status": "error", "code": "UNHANDLED",
                            "message": f"immediate command '{cmd}' not handled"})
    args = msg.get("args", []) or []
    # One guard for every handler (2026-10-24): an exception used to leave dispatch into handle_client, which dropped
    # the connection — and with it control — instead of answering (a raw client's text where a number belongs).
    try:
        handler(args, cid, conn)
    except (TypeError, ValueError, IndexError, KeyError, OverflowError) as e:
        # OverflowError (review C20 / 17, 2026-11-22): int(float("inf")) in a whole-number argument answered INTERNAL
        # with a traceback in the log.
        why = f"{cmd}: an argument could not be read ({type(e).__name__}: {e})"
        _log_exec_reject(cid, "BAD_ARGS", why, command=_fmt_command(cmd, args if isinstance(args, list) else [args]))
        reply(conn, {"id": cid, "status": "error", "code": "BAD_ARGS", "message": why})
    except Exception as e:                     # noqa: BLE001 — answered and logged; the connection stays
        logger.exception(f"{cmd} failed")
        why = f"{cmd} failed on the robot ({type(e).__name__}: {e})"
        _log_exec_reject(cid, "INTERNAL", why, command=cmd)
        reply(conn, {"id": cid, "status": "error", "code": "INTERNAL", "message": why})


def _fail_pending(code, message):
    """Fail every queued command still awaiting completion (used on stop/error)."""
    _reply_failed(_take_pending(), code, message)


def _take_pending():
    """Every queued command still awaiting completion, forgotten: [(cid, conn)] for _reply_failed (2026-11-18 review
    B5: the replies go out after RTI was told, and never under _pending_lock — a client that does not read blocked
    every other one)."""
    with _pending_lock:
        return [(_forget_pending(name), conn) for name, conn in list(pending_client.items())]


def _reply_failed(taken, code, message):
    for cid, conn in taken:
        reply(conn, {"id": cid, "status": "error", "code": code, "message": message})


# ========================================================================== #
# Checkpoint listener — routes RTI/planner status back to the owning client
# ========================================================================== #
class _LoopErrors:
    """A background loop's unexpected errors (review D11, 2026-11-20): the first logged with its traceback, later ones
    at most one line a minute with the count — and the loop goes on. Call note() inside the except block.

    Why: the status watcher and the checkpoint listener are daemon threads with no top-level guard. One exception ended
    either silently: no queued move ever completed again (clients wait out their timeout), RTI's answers stopped, and a
    dead watcher stops noting RTI's tick, so every queued command would be refused RTI_NOT_RUNNING (review C16)."""

    LOG_EVERY_S = 60.0

    def __init__(self, log, what):
        self.log = log
        self.what = what
        self.count = 0
        self.logged_at = None

    def note(self):
        self.count += 1
        now = time.monotonic()
        if self.logged_at is None:
            self.log.exception(f"{self.what} failed — carrying on (further failures: at most one line a minute)")
            self.logged_at = now
        elif now - self.logged_at >= self.LOG_EVERY_S:
            self.log.error(f"{self.what} has failed {self.count} time(s) so far; the latest:", exc_info=True)
            self.logged_at = now


def checkpoint_listener():
    ctx = zmq.Context.instance()
    sock = ctx.socket(zmq.PULL)
    sock.bind(ZMQ_EXEC_STATUS_SOCKET)
    logger.info(f"checkpoint listener bound to {ZMQ_EXEC_STATUS_SOCKET}")
    errors = _LoopErrors(logger, "the checkpoint listener's routing")

    while True:
        try:
            status = sock.recv_json()
        except Exception as e:
            logger.error(f"checkpoint recv error: {e}")
            continue
        try:
            _route_checkpoint(status)
        except Exception:                      # noqa: BLE001 — logged; the listener must outlive any one message
            errors.note()


def _route_checkpoint(status):
    """One message from RTI's status socket: an answer to a command passed to RTI, or a queued command's checkpoint
    routed to the client that sent it."""
    if "answer" in status:             # RTI's answer to a command passed to it (2026-10-25)
        deliver_rti_answer(status)
        return
    cid = status.get("checkpoint_id")
    with _pending_lock:
        conn = pending_client.pop(cid, None)
        cid = _client_ids.pop(cid, cid)         # queued under a name of its own: back to the client's id
    if conn is None:
        logger.info(f"status for unknown/closed id={cid}: {status.get('status')}")
        return

    out = {"id": cid, "status": status.get("status", "complete")}
    if status.get("status") == "error":
        out["code"] = status.get("code", "EXEC_ERROR")
        out["message"] = status.get("message", "")
    # Gripper completions carry the settle reason (the gripper's status code: 1/2 = an
    # object stopped the jaws, 3 = reached the target with nothing there).
    # Forwarded verbatim so the client can tell a successful pick from a
    # gripper that closed on air. Absent for every non-gripper command.
    if "gripper_object" in status:
        out["gripper_object"] = status["gripper_object"]
    reply(conn, out)
    logger.info(f"routed {out['status']} for id={cid}")


# ========================================================================== #
# Status watcher — pushes {"type":"status",...} to all clients on state change
# (Option B: discrete status events on the one TCP socket — NOT a firehose).
# ========================================================================== #
def current_status():
    """Read the robot's discrete control state from shared memory."""
    mode, state, homed = read_live_state()
    policy_idx = int(shared_data.rti["exec_completion_policy_idx"][0])
    if policy_idx < 0 or policy_idx >= len(_COMPLETION_POLICY_NAMES):
        policy_idx = 1
    errors_now = _error_list()          # once per status, for "errors" and "error_details" (review §6)
    evt = {
        "type": "status",
        # The runtime and the protocols' versions (versioning V3). In EVERY status message, the snapshot a client gets
        # on connect included: RobotClient.connect checks "protocols" there before anything else is sent. Constants,
        # so they never trigger a push of their own.
        "runtime_version": RUNTIME_VERSION,
        "protocols": dict(PROTOCOLS),
        # Who holds control, or None. Published on the status stream rather than in shared
        # memory: shm needs a coordinated restart of every process plus a re-home, and this
        # event already reaches the GUI and every connected client.
        "control_holder": control_holder(),
        "force_confirm": bool(float(shared_data.rti["force_confirm_enabled"][0]) >= 0.5),
        "force_confirm_pending": bool(float(shared_data.rti["force_confirm_pending"][0]) >= 0.5),
        "mode": mode,
        "state": state,
        "homed": homed,
        # False once RTI's loop has stopped ticking (review C16, 2026-11-20): the fields here are then the last ones
        # RTI wrote, not live. A change pushes a status event like any other field.
        "rti_alive": _rti_alive(),
        # Homing's open question (2026-11-16): {"J6": 2.42} or None — homing holds the arm until it is answered
        "homing_question": _homing_question(),
        # The session motion settings in force (review P8, 2026-11-22): a change (a setter, a handover) is pushed.
        "motion_settings": _motion_settings(),
        "err": int(shared_data.rti["error_active"][0]),
        # The error KEYS, not just the 0/1 flag. Without these a remote PC can see THAT
        # something went wrong but never WHAT: every hard error forces ACTIVE_ERROR, which
        # looks identical from outside — an E-stop, a CAN dropout, a motor overtemp and an
        # RTI command timeout all present as "the robot stopped talking". A named error
        # field in the published state is what makes them distinguishable.
        # Push-on-change, so this costs nothing while nothing is wrong.
        "errors": _error_keys(errors_now),
        # ...and for each one the catalog's number and title, its level and when it latched (2026-10-15): a program
        # shows "2103 Drive watchdog tripped (J3:WATCHDOG)" instead of a bare key; robot.errors() returns this list.
        "error_details": _error_details(errors_now),
        # Why queued motion is being refused, if it is: {cid, code, message} of the failure that
        # aborted the program, or None. Cleared by clear_errors.
        "motion_aborted": _planner.abort_info() if _planner is not None else None,
        "safety": int(shared_data.rti["safety_violation"][0]),
        "estop": int(shared_data.rti["software_estop"][0]),
        "exec_paused": int(shared_data.rti["exec_paused"][0]),
        "exec_settling": int(shared_data.rti["exec_settling"][0]),
        "exec_stopping": int(shared_data.rti["exec_stopping"][0]),
        # The speed override asked for, percent. (The rate in force is in get_status: it changes every tick while it
        # ramps, and this status is pushed on every change.)
        "speed_override": _speed_override_now(),
        "exec_completion_policy": _COMPLETION_POLICY_NAMES[policy_idx],
        # Which telemetry recipe the state stream is carrying, and what else is available.
        # `set_recipe` refuses an unknown name, so a PC needs a way to discover the valid
        # ones rather than guessing — and knowing the ACTIVE one is what tells a remote
        # operator why a tag they expected is missing from their packets.
        "recipe": shared_data.active_recipe.get(),
        "recipes": _recipe_names_cached(),
        # RTI's packets (2026-11-26): format (text / binary), the UDP destination and port, the recorder link's TCP
        # port and who is connected to it ("ip:port" or ""), and how many links it dropped for falling behind.
        "telemetry": _telemetry_status(),
        # The two freedrive switches (IDLE): gravity comp (the arm floats) and friction compensation on top of it.
        "gravity_comp": bool(shared_data.rti["gravity_comp_enabled"][0] > 0.5),
        "friction_comp": bool(shared_data.rti["friction_comp_enabled"][0] > 0.5),
        # Inertia / Coriolis feedforward on the commanded motion (start state: system.xml <dynamics_feedforward>, ON).
        "inertia_comp": bool(shared_data.rti["inertia_comp_enabled"][0] > 0.5),
        "coriolis_comp": bool(shared_data.rti["coriolis_comp_enabled"][0] > 0.5),
        # Friction feedforward on the commanded speed in PID control (start state: system.xml
        # <dynamics_feedforward><friction>, OFF); PD control always has it.
        "friction_ff": bool(shared_data.rti["friction_ff_enabled"][0] > 0.5),
        # Collision detection's reaction in force: "off" | "warn" | "stop" (system.xml <safety_monitor><collision> at
        # RTI's start; set_collision_detection changes it until RTI restarts; "off" also when nothing can be checked).
        # "off" also while system.xml switches the safety monitor off: then nothing is checked (2026-10-24).
        "collision_detection": (("off", "warn", "stop")[min(2, max(0, int(shared_data.rti["collision_mode"][0])))]
                                if _COLLISION_MONITOR_ON else "off"),
        # OVERSPEED (where the robot drives the arm), OUT_OF_RANGE and JOINT_SWING in force: "off" | "warn" | "stop"
        # (system.xml <safety_monitor> at RTI's start; set_safety_check changes one until RTI restarts; all "off" while
        # the safety monitor is off).
        "safety_checks": {k: (("off", "warn", "stop")[min(2, max(0, int(shared_data.rti[f"{k}_mode"][0])))]
                              if _COLLISION_MONITOR_ON else "off") for k in SAFETY_CHECKS},
        # RTI's CAN tick order: True = read first, send early (option B; start state system.xml <can_read_first>, ON),
        # False = the old order — also while homing, which always uses it (set_can_read_first switches it).
        "can_read_first": bool(shared_data.rti["can_read_first"][0] > 0.5),
        # The Hall sensor check (hall_check; robotics/hall_check.py): joint = the limp joint's number, 0 = off; pin =
        # its Hall pin, None until read; changes = pin changes seen; edge_deg = its angle at the last change to 0 / 1.
        "hall_check": _hall_check_status(shared_data.rti),
        # The joint freed for hand turning (free_joint; robotics/free_joint.py, 2026-10-18): its number, 0 = none.
        "free_joint": int(shared_data.rti["free_joint"][0]),
        # The joint whose freedrive wall is suspended (suspend_joint_wall; utility/joint_wall_suspend.py, 2026-11-29):
        # its number, 0 = none.
        "joint_wall_suspended": int(shared_data.rti["joint_wall_suspended"][0]),
        # A test move (joint_test; robotics/joint_test.py): joint, state (idle / running / done / fell_behind /
        # stopped), amplitude_deg, moved_deg, max_error_deg, peak_current_ma, end_error_deg, seq (finished tests).
        "joint_test": _joint_test_status(shared_data.rti),
        # The declared payload RTI's gravity model carries (set_payload; 0 after every RTI start).
        # RTI's tick length (s): an RTI client computes the robot's time from the state packets' `tick` with it
        # (RTIClient.control, 2026-10-11) — the robot's clock, not the PC's, as industrial streaming interfaces do.
        "tick_s": TICK_S,
        "payload": {"mass": float(shared_data.rti["payload_mass"][0]),
                    "com": [float(shared_data.rti["payload_com_x"][0]), float(shared_data.rti["payload_com_y"][0]),
                            float(shared_data.rti["payload_com_z"][0])]},
        # The gripper (2026-10-24; None without a CAN gripper): its control mode ("motor" / "firmware"), whether the jaws
        # are calibrated, their position (0 open .. 255 closed) and the gripper's code (0 moving, 1 / 2 an object while
        # closing / opening since command protocol 3, 3 at the target).
        "gripper": _gripper_status() if _HAS_CAN_GRIPPER else None,
    }
    evt.update(_planner_status())
    return evt


# The drives' firmware against what this runtime supports (versioning V4, hardware/firmware_support.py). RTI reads the
# versions at its start (selfcheck, tick 8); the status watcher looks at them every pass and logs once per CHANGE of the
# reported set — a drive outside the range is a WARNING, never a stop (the first-run check fails it).
_fw_seen = None


def _check_drive_firmware():
    global _fw_seen
    # Only what THIS RTI run reported (2026-11-21): the executor starts with RTI, and until RTI ticks shared memory
    # holds the last run's versions — after a simulator run its drives' 103, warned as "too old" for every drive.
    if not (_rti_tick["moved"] and _rti_alive()):
        return
    reported =[int(shared_data.motor["SOFTWARE_VERSION"][i]) for i in range(JOINT_NUM)]
    names = [f"J{i + 1}" for i in range(JOINT_NUM)]
    types = list(cfg.get("motor_driver_type") or [])[:JOINT_NUM]
    types += [None] * (JOINT_NUM - len(types))
    if _HAS_CAN_GRIPPER:
        reported.append(int(shared_data.gripper["gripper_motor_sw_version"][0]))
        names.append("gripper")
        types.append(cfg.get("gripper_driver_type"))
    seen = tuple(reported)
    if seen == _fw_seen:
        return
    _fw_seen = seen
    for name, driver_type, fw in zip(names, types, reported):
        verdict = firmware_support.check(driver_type, fw)
        if verdict in ("too_old", "too_new"):
            log_status.warning(f"{name}: drive firmware {fw} is outside what this runtime supports for {driver_type} "
                               f"drives ({firmware_support.range_text(driver_type)}); update it: the dashboard's "
                               f"Firmware tab, 'Update robot'")
        elif verdict == "undeclared":
            log_status.warning(f"{name}: drive firmware {fw}, but the robot / gripper XML declares no driver type this "
                               f"runtime knows ({driver_type!r}) — its firmware cannot be checked")


def _broadcast_status(evt):
    with _clients_lock:
        conns = list(active_clients.values())
    for conn in conns:
        reply(conn, evt)


def status_watcher():
    """Edge-triggered: compare status to the last sent; push to all clients on change."""
    period = 1.0 / STATUS_POLL_HZ
    last = None
    last_mode = None
    fw_check_failed = False
    errors = _LoopErrors(log_status, "the status watcher")    # review D11: never ends the thread
    log_status.info(f"watcher running ({STATUS_POLL_HZ:.0f} Hz check, push-on-change)")
    while True:
        # The supervisor's hang check (review I4, 2026-11-22): this loop's beat. exec_heartbeat is a thread of its own
        # that beats while this one is stuck (a client's send, a lock).
        shared_data.rti["exec_watch_beat"][0] += 1.0
        try:
            _note_rti_tick()
            evt = current_status()
            mode = evt.get("mode")
            if last_mode == "EXEC" and mode != "EXEC":
                # RTI-initiated exits (an error, E-stop, link loss) land in ACTIVE_ERROR, which
                # holds until clear_errors — far longer than one watcher period, so none is missed.
                errs = evt.get("errors") or []
                _on_exec_exit(f"robot left EXEC (now {mode}" + (f", errors: {errs}" if errs else "") + ")")
                evt = current_status()                  # publish the abort in this same push
            last_mode = mode
            if evt != last:
                last = evt
                _broadcast_status(evt)
        except Exception:                           # noqa: BLE001 — logged; the status stream must go on
            errors.note()
        try:
            _keep_telemetry_subscription()          # a followed reader keeps its stream over an RTI restart
        except Exception as e:                      # noqa: BLE001 — never the status stream
            log_status.error(f"telemetry subscription check failed: {e}")
        try:
            _check_jog_alive()                      # a held jog's dead-man (2026-11-18 review G3)
        except Exception as e:                      # noqa: BLE001 — never the status stream
            log_status.error(f"jog keep-alive check failed: {e}")
        try:
            _pd_settings_back()                     # a program's PD settings, once nothing drives the arm any more
        except Exception as e:                      # noqa: BLE001 — never the status stream
            log_status.error(f"going back to PID / the default stiffness failed: {e}")
        try:
            _check_drive_firmware()                 # logs once per change of the reported firmware (V4)
        except Exception as e:                      # noqa: BLE001 — a log line must never stop the status stream
            if not fw_check_failed:
                log_status.error(f"firmware check failed (not retried in the log): {e}")
            fw_check_failed = True
        time.sleep(period)


def executor_heartbeat():
    """Monotonic liveness counter for RTI's EXEC-link watchdog (Phase 5).

    Runs on its OWN thread — deliberately not piggybacked on status_watcher (whose
    _broadcast_status can block on a slow client) or the planner (which is busy for the whole
    duration of a long TOPPRA solve). This loop touches nothing but the counter and sleep, so it
    keeps ticking through any legitimate planner work and stalls ONLY if the whole process
    dies/wedges — which is exactly the condition RTI must detect. See
    TODO/gui_executor_migration_plan.md Phase 5.
    """
    period = 1.0 / EXEC_HEARTBEAT_HZ
    while True:
        shared_data.rti["exec_heartbeat"][0] += 1.0
        time.sleep(period)


# ========================================================================== #
# Per-client TCP handling
# ========================================================================== #
MAX_MESSAGE_BYTES = 16 * 1024 * 1024   # one message (a line) at most; a 100 000-point spline is ~12 MB (review D11)


class _MessageTooLong(Exception):
    """A client sent more than MAX_MESSAGE_BYTES without a newline (review D11): the framing is lost."""


def _read_lines(conn):
    """Yield decoded newline-delimited messages from a blocking socket.

    Review D11 (2026-11-20): bounded — more than MAX_MESSAGE_BYTES without a newline raises _MessageTooLong (the buffer
    grew without limit) — and linear: a bytearray searched only where new bytes arrived (the old `bytes +=` plus a
    scan of the whole buffer per 4 KB chunk was quadratic in a long message). Bytes that are not UTF-8 are replaced, so
    the line fails as BAD_JSON instead of raising out of the reader (which dropped the connection)."""
    buf = bytearray()
    while True:
        data = conn.recv(4096)
        if not data:
            return
        start = len(buf)                   # the bytes before hold no newline: search only the new ones
        buf += data
        nl = buf.find(b"\n", start)
        while nl >= 0:
            line = bytes(buf[:nl]).strip()
            del buf[:nl + 1]
            if line:
                yield line.decode("utf-8", errors="replace")
            nl = buf.find(b"\n")
        if len(buf) > MAX_MESSAGE_BYTES:
            raise _MessageTooLong(len(buf))


def _message_shape_problem(msg):
    """(code, why) when a parsed message has the wrong shape, else None (review D11, 2026-11-20). Each of these raised
    inside dispatch() and dropped the connection — which stops that client's running moves (stop-on-disconnect)."""
    if not isinstance(msg, dict):
        return "BAD_JSON", f"a message must be a JSON object ({{...}}), not a {type(msg).__name__}"
    cid = msg.get("id")
    if cid is not None and not isinstance(cid, (str, int, float)):
        return "BAD_JSON", '"id" must be text or a number'
    if not isinstance(msg.get("cmd"), (str, type(None))):
        return "BAD_JSON", '"cmd" must be text'
    args = msg.get("args")
    if args and not isinstance(args, (list, dict)):    # an object: set_pid_gains / set_sound take settings by name
        return "BAD_ARGS", f'"args" must be a list (or an object of named settings), not a {type(args).__name__}'
    return None


def _dispatch_guarded(msg, conn):
    """dispatch() behind the shape check and one guard (review D11, 2026-11-20): a wrong-shaped message is refused, and
    an unexpected error in any handler answers INTERNAL with the connection kept — as handle_immediate's own guard
    does since 2026-10-24. Before, both left through handle_client, which closed the connection."""
    problem = _message_shape_problem(msg)
    if problem is not None:
        code, why = problem
        cid = msg.get("id") if isinstance(msg, dict) and isinstance(msg.get("id"), (str, int, float)) else None
        _log_exec_reject(cid, code, why, command="(a malformed message)")
        return reply(conn, {"id": cid, "status": "error", "code": code, "message": why})
    try:
        dispatch(msg, conn)
    except Exception as e:                     # noqa: BLE001 — answered and logged; the connection stays
        logger.exception(f"{msg.get('cmd')} failed in dispatch")
        why = f"{msg.get('cmd')} failed on the robot ({type(e).__name__}: {e})"
        _log_exec_reject(msg.get("id"), "INTERNAL", why, command=str(msg.get("cmd")))
        reply(conn, {"id": msg.get("id"), "status": "error", "code": "INTERNAL", "message": why})


def dispatch(msg, conn):
    cid = msg.get("id") or generate_short_id()
    if msg.get("client"):                  # the client's own name; kept per connection (2026-10-15)
        _client_names[conn] = str(msg["client"])[:60]
    _note_client_version(conn, msg)        # its robotclient version + protocol (2026-10-21)
    note_origin(cid, _client_origin(conn))
    cmd = canonical_command(msg.get("cmd"))     # an old name of a command is that command (protocol.COMMAND_ALIASES)
    args = msg.get("args", []) or []

    if kind_of(cmd) is None:
        _log_exec_reject(cid, "UNKNOWN_CMD", f"unknown command '{cmd}'", command=_fmt_command(cmd, args))
        return reply(conn, {"id": cid, "status": "error", "code": "UNKNOWN_CMD",
                            "message": f"unknown command '{cmd}'"})

    # Pose angles changed their meaning on 2026-10-21: a client that declares no command protocol may be from before
    # then, and its angles would turn the tool elsewhere. Refused, not guessed (communication/protocol.POSE_COMMANDS).
    if cmd in POSE_COMMANDS and "protocol" not in msg:
        why = (f"{cmd}: this client declares no command protocol version (a robotclient from before 0.9.0, or raw "
               f"JSON without \"protocol\"); pose angles changed their meaning in 0.9.0")
        _log_exec_reject(cid, "CLIENT_TOO_OLD", why, command=_fmt_command(cmd, args))
        return reply(conn, {"id": cid, "status": "error", "code": "CLIENT_TOO_OLD", "message": why})
    # Joint numbers count from 1 since protocol 4 (2026-11-22, review P1): an older client's jog(1, ...) means J2.
    if cmd in RENUMBERED_COMMANDS and _declared_protocol(msg) < 4:
        why = (f"{cmd}: this client speaks command protocol {msg.get('protocol', 'none')}; since protocol 4 joint "
               f"numbers count from 1 (1 is J1), set_sound's 'node' is 'drive' and rti_set_vel_scale is a percent — "
               f"update the client (raw JSON: send \"protocol\": 4)")
        _log_exec_reject(cid, "CLIENT_TOO_OLD", why, command=_fmt_command(cmd, args))
        return reply(conn, {"id": cid, "status": "error", "code": "CLIENT_TOO_OLD", "message": why})

    mode, state, homed = read_live_state()
    ok, reason = validate(cmd, mode, state, homed)
    if ok and _gripper_swap_pending is not None and (cmd == "enable" or kind_of(cmd) != IMMEDIATE):
        ok, reason = False, f"{cmd}: {_gripper_swap_pending}"   # this process holds the old gripper (review A3)
    if not ok:
        _log_exec_reject(cid, "REJECTED", reason, command=_fmt_command(cmd, args))
        return reply(conn, {"id": cid, "status": "error", "code": "REJECTED",
                            "message": reason})

    # CONTROL OWNERSHIP. One gate, immediately after validation, because dispatch() is the
    # only path every command takes — putting it anywhere else means a command can be added
    # later that skips it. Ownership attaches on the first OWNED command rather than needing
    # an explicit claim, so a single-client setup behaves exactly as it always did.
    if not is_owned(cmd):
        return _carry_out(cmd, args, msg, cid, conn, mode)
    got, why = _claim_control(conn, running=True)
    if not got:
        _log_exec_reject(cid, "CONTROL_HELD", why, command=_fmt_command(cmd, args))
        return reply(conn, {"id": cid, "status": "error", "code": "CONTROL_HELD",
                            "message": why, "holder": control_holder()})
    try:
        _carry_out(cmd, args, msg, cid, conn, mode)
    finally:
        _owned_command_done(conn)


def _carry_out(cmd, args, msg, cid, conn, mode):
    """dispatch()'s last step: a command that passed every check is handled now, or queued."""
    if kind_of(cmd) == IMMEDIATE:
        if cmd in _LEAVES_EXEC and mode == "EXEC":
            # Synchronous, not left to status_watcher: a script can leave EXEC and come back
            # within one watcher period, and the watcher would never see it.
            _on_exec_exit(f"'{cmd}' was sent before the program finished")
        handle_immediate(cmd, msg, cid, conn)
    else:  # QUEUED
        _pd_back_before_a_move()           # the last program's PD settings: not this one's
        with _abort_gate():                # check -> register -> queue -> ack: no failure / Stop / interrupt between
            _submit_queued(cmd, args, msg, cid, conn)


def _submit_queued(cmd, args, msg, cid, conn):
    """A queued command's check -> register -> queue -> ack. _carry_out() holds _abort_gate() around it."""
    if not _rti_alive():
        # Review C16 (2026-11-20): with RTI's loop stopped a queued command was accepted and the client waited out its
        # timeout (120 s) for a completion nothing would send. Refused at once.
        why = (f"RTI is not running: its loop has not ticked for over {RTI_STALE_S:g} s, so nothing would play "
               f"this command")
        _log_exec_reject(cid, "RTI_NOT_RUNNING", why, command=_fmt_command(cmd, args))
        return reply(conn, {"id": cid, "status": "error", "code": "RTI_NOT_RUNNING", "message": why})
    if cmd in _QUEUED_GRIPPER_COMMANDS:
        problem = _queued_gripper_problem()
        if problem is not None:
            _log_exec_reject(cid, problem[0], problem[1], command=_fmt_command(cmd, args))
            return reply(conn, {"id": cid, "status": "error", "code": problem[0], "message": problem[1]})
    problem = _queued_args_problem(cmd, args)
    if problem is not None:
        _log_exec_reject(cid, "BAD_ARGS", problem, command=_fmt_command(cmd, args))
        return reply(conn, {"id": cid, "status": "error", "code": "BAD_ARGS", "message": problem})
    aborted = _planner.abort_info() if _planner is not None else None
    if aborted is not None:
        why = (f"motion is aborted: command {aborted['cid']} failed ({aborted['code']})"
               if aborted.get("cid") else f"motion is aborted: {aborted['message']}")
        why += " — clear errors (clear_errors / the Clear Errors button) to run motion again"
        _log_exec_reject(cid, "MOTION_ABORTED", why, command=_fmt_command(cmd, args))
        return reply(conn, {"id": cid, "status": "error", "code": "MOTION_ABORTED",
                            "message": why})
    try:
        queued = _build_queued_command(cid, cmd, args, msg.get("options", {}) or {})
        if _planner is not None:          # the stop epoch it is queued in (under abort_gate: a Stop cannot fall between)
            queued = replace(queued, epoch=_planner.epoch)
    except (TypeError, ValueError) as e:
        _log_exec_reject(cid, "BAD_OPTIONS", str(e), command=_fmt_command(cmd, args))
        return reply(conn, {"id": cid, "status": "error", "code": "BAD_OPTIONS",
                            "message": str(e)})
    # Register BEFORE queueing. The planner can fail a command within a millisecond of
    # picking it up (a JOINT_LIMIT target is refused before any planning), and an error for
    # an id not yet registered is dropped as "unknown" — the client then hangs until its
    # timeout. A rejected (full-queue) command is unregistered again below.
    # Keyed by the id AS TEXT (review C15, 2026-11-20): the planner reports str(id) back (exec_commands), so a raw JSON
    # client's numeric id was acknowledged and then never completed or failed. Its completion carries the id as text.
    # An id still in use by a queued command is refused (review G2, 2026-12-20): 7 and "7", or the same id from another
    # session, replaced the first command's entry — its completion went to the wrong waiter or nowhere, and a QUEUE_FULL
    # refusal of the second unregistered the FIRST (still queued, then no completion and no stop on a disconnect).
    name = str(cid)
    with _pending_lock:
        in_use = name in pending_client or name in _client_ids.values()
        if not in_use:
            if name in _dropped_ids:           # a late report of the dropped command must not complete this one
                name = f"{cid}~{next(_renamed)}"
                _client_ids[name] = str(cid)
                queued = replace(queued, id=name)
            pending_client[name] = conn
    if name != str(cid):
        note_origin(name, _client_origin(conn))    # the planner's and RTI's log lines carry this name
    if in_use:
        why = (f"command id {cid!r} is still in use by a queued command that has not finished: give each queued "
               f"command an id of its own (robotclient does)")
        _log_exec_reject(cid, "REJECTED", why, command=_fmt_command(cmd, args))
        return reply(conn, {"id": cid, "status": "error", "code": "REJECTED", "message": why})
    try:
        motion_queue.put_nowait(queued)
    except Full:
        with _pending_lock:
            pending_client.pop(name, None)
            _client_ids.pop(name, None)
        _log_exec_reject(cid, "QUEUE_FULL", f"motion queue full (max {MOTION_QUEUE_MAXSIZE})",
                          command=_fmt_command(cmd, args))
        return reply(conn, {"id": cid, "status": "error", "code": "QUEUE_FULL",
                            "message": f"motion queue full (max {MOTION_QUEUE_MAXSIZE})"})
    ack = {"id": cid, "status": "queued", "seq": queued.seq}
    notes = [n for n in [_speed_cap_note(cmd, queued.options)]
             + option_notes(cmd, queued.options, msg.get("options", {}) or {}) if n]
    note = "; ".join(notes) or None    # the leftovers batch (2026-11-23): a setting that will not act as asked
    if note:
        ack["note"] = note
    reply(conn, ack)
    log_activity(_exec_activity_logger, "EXEC", "info", "CMD_QUEUED", id=cid,
                 command=_fmt_command(cmd, args), message=note)


def _speed_cap_note(cmd, options):
    """A Cartesian move asked faster than the planner's cap for its kind: said in the reply's "note" and the activity
    log (review M7, 2026-11-22: speed=100 ran at 20 % with nothing saying so). None otherwise. Neither kind has a cap
    now (TrajectoryPlanner.CARTESIAN_MOVE_MAX_SPEED_SCALE, straight lines, since 2027-01-01, and
    CARTESIAN_CURVE_MAX_SPEED_SCALE, arcs, circles and splines, since 2027-01-02, are 1.0): no note unless one is set
    lower again."""
    if cmd.startswith("move_linear"):
        cap = 100.0 * TrajectoryPlanner.CARTESIAN_MOVE_MAX_SPEED_SCALE
    elif cmd.startswith(("move_arc", "move_circle", "move_spline")):
        cap = 100.0 * TrajectoryPlanner.CARTESIAN_CURVE_MAX_SPEED_SCALE
    else:
        return None
    asked = 100.0 if options.speed is None else float(options.speed)
    if asked <= cap + 1e-9:
        return None
    return f"speed {asked:g} % is capped to {cap:g} %: this kind of Cartesian move runs at most {cap:g} % for now"


def handle_client(conn, addr):
    ip, port = addr
    with _clients_lock:
        # Keyed by CONNECTION, not IP: two operators behind one NAT, or two scripts on one
        # workstation, are different clients. Keying by IP also silently dropped the earlier
        # connection's entry when the same host reconnected.
        active_clients[conn] = conn
    log_tcp.info(f"client connected {ip}:{port}")
    try:
        _keepalive(conn)
        reply(conn, current_status())   # snapshot so the client isn't blind until first change (inside the try: a
        for line in _read_lines(conn):  # failure here still closes and forgets the connection, 2026-10-24)
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as e:
                reply(conn, {"status": "error", "code": "BAD_JSON", "message": str(e)})
                continue
            _dispatch_guarded(msg, conn)
    except _MessageTooLong as e:
        why = (f"a message of over {MAX_MESSAGE_BYTES // (1024 * 1024)} MB without a newline ({e} bytes so far) — "
               f"the connection is closed")
        log_tcp.warning(f"{ip}:{port}: {why}")
        reply(conn, {"status": "error", "code": "BAD_JSON", "message": why})
    except ConnectionResetError:
        log_tcp.info(f"{ip}:{port} reset")
    except Exception as e:
        log_tcp.error(f"{ip}:{port} handler error: {e}")
    finally:
        with _clients_lock:
            active_clients.pop(conn, None)
        _stop_if_left_moving(conn, f"{ip}:{port}")
        # A dropped TCP connection must never hold the robot hostage.
        _release_control(conn, "disconnected")
        _restore_telemetry(conn, "disconnected")   # the UDP telemetry does not outlive its reader (2026-12-03)
        global _jog_conn
        _forget_jog_alive(conn)                # (its jog is stopped just below)
        if _jog_conn is conn:                  # its jog must not outlive it (2026-10-24)
            _jog_conn = None
            if shared_data.robot_mode.get() == "JOG":
                send_to_rti("jog_stop", None, "TCP")
                log_tcp.warning(f"{ip}:{port} disconnected while jogging: jog stopped")
        _client_names.pop(conn, None)          # after the release, so its log line still names the client
        _client_versions.pop(conn, None)
        with _conn_send_locks_lock:
            _conn_send_locks.pop(conn, None)
        # Drop any of this client's pending completions.
        with _pending_lock:
            for name in [c for c, cn in pending_client.items() if cn is conn]:
                _forget_pending(name)
        conn.close()
        log_tcp.info(f"{ip}:{port} disconnected")


def tcp_server(host="0.0.0.0", port=TCP_PORT):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((host, port))
        s.listen(5)
        log_tcp.info(f"server listening on {host}:{port}")
        if ALLOW_ANY_IP:
            log_tcp.warning("IP ACCESS LIST DISABLED (RCB_ALLOWED_IPS=*) — any machine "
                            "that can reach %s:%d may connect. Exclusive control ownership, "
                            "not the IP list, is what stops two parties commanding at once.",
                            host, port)
        while True:
            # 2026-11-18 (review D3): one bad connection never ends the executor — a reset from a refused IP raised out of
            # sendall (no except), and accept / the thread start were unguarded; every other thread is a daemon, so the
            # executor exited (and was respawned without its state).
            try:
                conn, addr = s.accept()
            except OSError as e:
                log_tcp.warning(f"accept failed ({e}) — listening on")
                time.sleep(0.05)
                continue
            try:
                ip, _ = addr
                if not ALLOW_ANY_IP and ip not in ALLOWED_IPS:
                    log_tcp.warning(f"rejected connection from {ip}")
                    try:
                        conn.sendall(b'{"status":"error","code":"FORBIDDEN"}\n')
                    except OSError:
                        pass
                    finally:
                        conn.close()
                    continue
                threading.Thread(target=handle_client, args=(conn, addr), daemon=True).start()
            except (OSError, RuntimeError) as e:
                log_tcp.warning(f"a connection from {addr} could not be served ({e}) — listening on")
                try:
                    conn.close()
                except OSError:
                    pass


# ========================================================================== #
# Main
# ========================================================================== #
def main():
    global _planner, ROBOT_MODEL
    # Which commit this executor runs (2026-10-13; tools/arm_smoke.py records it).
    logger.info(f"code: {describe_code(PROJECT_ROOT)}")
    if ROBOT_MODEL is None:
        ROBOT_MODEL = _build_robot_model()
    _planner = TrajectoryPlanner(
        motion_queue, JOINT_NUM, MAX_VEL, MAX_ACCEL,
        # Only profile='ruckig' and ruckig_corner blending bound jerk; the rest ignore it.
        # It used to be derived inside the planner as `acceleration * 3.0`, which meant the
        # <joint_jerk_limit> the XML gained on 2026-08-02 was never read by EXEC at all.
        max_jerk=MAX_JERK,
        dt=float(cfg.get('delta_t', 0.01)),
        read_current_joints=_exec_start_joints,
        read_gripper_status=lambda: int(shared_data.gripper['gripper_object_detection'][0]),
        read_gripper_position=lambda: int(shared_data.gripper['gripper_position'][0]),
        # Trajectory samples RTI still has buffered. The rolling buffer holds a blended
        # move's braking tail back so a later command can be spliced in, and reads this
        # to know when RTI is about to run dry and the tail MUST go out
        # (TODO/blending_design.md §6). Written every RTI tick by ExecHandler.
        read_exec_runway=lambda: float(shared_data.rti['exec_samples_remaining'][0]),
        # The rate RTI plays a program at (0 in a pause, the speed override while one plays): the planner's wait
        # for RTI to take a batch counts only the time in which it could. A stopped RTI: every second counts.
        read_exec_rate=lambda: float(shared_data.rti['exec_rate'][0]) if _rti_alive() else 1.0,
        robot=ROBOT_MODEL,
        # Software joint limits from the robot XML — the same numbers RTI and JOG hold the arm
        # to. Passed explicitly so the check survives a robot model that failed to build.
        joint_limits=(cfg['software_joint_limit_negative'], cfg['software_joint_limit_positive']),
        zones=_zone_setup["zones"], tool_spheres=_zone_setup["tool_spheres"],
        gripper_current_limit_ma=cfg.get('gripper_Ilim'),    # the gripper XML's <Ilim>: no gripper command above it
        # The tool's caps on the straight-line moves, from the robot XML's <exec_tool_limits> (0 = no cap).
        tool_speed_limit=cfg['exec_tool_limits']['speed'],
        tool_turning_speed_limit=cfg['exec_tool_limits']['turning_speed'],
    )
    _planner.set_self_collision(_self_collision_model)
    _planner.start()

    threading.Thread(target=checkpoint_listener, daemon=True).start()
    threading.Thread(target=status_watcher, daemon=True).start()
    threading.Thread(target=executor_heartbeat, daemon=True).start()
    logger.info(f"command hub ready — {JOINT_NUM} joints, "
                 f"vmax={np.round(MAX_VEL, 2).tolist()} rad/s, "
                 f"amax={np.round(MAX_ACCEL, 2).tolist()} rad/s^2 (from robot XML); "
                 f"linear moves' tool caps: {cfg['exec_tool_limits']['speed']:g} m/s, "
                 f"{cfg['exec_tool_limits']['turning_speed']:g} rad/s (0 = none)")
    tcp_server()


if __name__ == "__main__":
    main()
