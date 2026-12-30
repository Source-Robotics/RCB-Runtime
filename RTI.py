#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Filename: RTI.py
Author: Petar Crnjak
Company: Source Robotics
Created: 13.5.2025
Description:
    The robot's real-time loop (RTI): every tick (4 ms on PAR6) it reads the drives over CAN, runs the error pass
    and the safety monitor, runs the handler of the current mode (IDLE, HOMING, EXEC, JOG, RTI, SOFT_RTI, ...) and
    sends the drives their commands. It owns the shared memory the other processes read, takes its commands from
    the executor over ZMQ, and runs under autorun.service at real-time priority (SCHED_FIFO 99) on its own core.
    Its version is the runtime's (the VERSION file; the start-up log line names the code).

License: GNU General Public License v3.0
Contact: petar@source-robotics.com
"""

import os
# BEFORE anything imports numpy: OpenBLAS starts its worker threads at import. In RTI they were 3 extra threads
# at NORMAL priority on core 0 that the RT loop would have to wait on for any BLAS call large enough to be
# split (2026-10-01). RTI's linear algebra is 6x6 — one thread is always right. setdefault: overridable.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
# BEFORE anything imports data.shared_data (review I3, 2026-11-20): RTI owns the shared memory layout — it alone may
# recreate a segment of another size and resets the one-shot signals; every other process refuses a layout it does
# not share. shared_data reads (and removes) this at its import, so no process RTI starts inherits it.
os.environ["RCB_SHM_OWNER"] = "1"
import math
import time
import signal
import atexit
import faulthandler
import traceback   # used by the command-handler guard in the superloop
import json
# These used to arrive through `from utility.RTI_utils import *` (2026-10-03, refactor Phase 2). Until 2026-10-15
# RTI.py also imported data_init's module LOGGER and logged through it (RTI.log labelled those lines
# `utility.data_init`); RTI now has its own named loggers, defined after `import logging` below.
from utility.data_init import initialize_robot_data, process_gripper_joint_data, process_joint_data
from utility.signal_processing import reset_rolling_stats, update_rolling_percentiles, update_rt_loop_stats, pace_deadline
from utility.RTI_utils import print_heartbeat
from project_paths import RTI_LOG, SYSTEM_XML, ROBOTS_DIR, TEMP_DATA_DIR, DATA_RECIPE_DIR, GRIPPERS_DIR, CRITICAL_LOG, FILTER_CONFIG_PATH, FLASH_PERFORMED_MARKER, CELLS_DIR, PROJECT_ROOT
from utility.code_version import describe as describe_code
from utility import sim_mode
import logging
logger = logging.getLogger("rti")  # docs/logging.md "Logger names"
log_can = logging.getLogger("rti.can")  # docs/logging.md "Logger names"
log_dynamics = logging.getLogger("rti.dynamics")  # docs/logging.md "Logger names"
log_errors = logging.getLogger("rti.errors")  # docs/logging.md "Logger names"
log_exec = logging.getLogger("rti.exec")  # docs/logging.md "Logger names"
log_filters = logging.getLogger("filters")  # docs/logging.md "Logger names"
log_flash = logging.getLogger("rti.flash")  # docs/logging.md "Logger names"
log_gripper = logging.getLogger("rti.gripper")  # docs/logging.md "Logger names"
log_handler = logging.getLogger("rti.handler")  # docs/logging.md "Logger names"
log_homing = logging.getLogger("rti.homing")  # docs/logging.md "Logger names"
log_loop = logging.getLogger("rti.loop")  # docs/logging.md "Logger names"
log_mode = logging.getLogger("rti.mode")  # docs/logging.md "Logger names"
log_recipe = logging.getLogger("rti.recipe")  # docs/logging.md "Logger names"
log_safety = logging.getLogger("rti.safety")  # docs/logging.md "Logger names"
log_startup = logging.getLogger("rti.startup")  # docs/logging.md "Logger names"
import sys
import numpy as np
from utility.robot_factory import create_robot
import threading
import zmq
from queue import Queue, Empty
from utility.logger_setup import setup_logging, apply_log_level
from utility.fault_details import fault_detail
import config.xml_parser as read_XML2
from config.xml_parser.system import stop_kind_percent
from utility.selfcheck import run_selfcheck
from utility.state_machine import RobotMode, request_mode_change, request_enable, MAINTENANCE_MODES
from utility.error_checks import (
    process_errors_tick, send_clear_errors, request_clear, ExecLinkWatchdog,
    LoopDegradationMonitor, brake_before_hold,
    CLEAR_ERROR_SETTLE_TICKS, CLEAR_ERROR_SEND_REPEATS, BOOT_CLEAR_TICK,
)
from utility.activity_log import get_rti_activity_logger, log_activity, note_origin
from utility.trace_ring import TraceWriter, mark_clean_stop, mode_names
from data.trace_channels import trace_sources
from utility.binary_packet import BinaryPacker
from communication.telemetry_link import TelemetryLink
from config.networking import (TELEMETRY_PORT, TELEMETRY_REACH_WARNING, parse_telemetry_destination,
                               telemetry_reaches_every_device)
from robotics.hall_check import HallCheck, hall_joint_index
from robotics.free_joint import FreeJoint
from robotics.cart_jog_path import LineTracker
from utility.joint_wall_suspend import TIMEOUT_S as WALL_SUSPEND_S, WallSuspend, walls_in_force
from robotics.joint_test import JointTest
from robotics.limit_restore import RestoreResend
from robotics.homing import HomingController, _update_home_reference
from robotics.mastering import plan_apply as plan_mastering_apply
from robotics.homing_arms import HomingArms
from motion.rti_handler import RTIModeHandler
from communication.rti_protocol import CLOCK_ROBOT, CMD_SIZE

# ==========================================================================
# System and Configuration
# ==========================================================================
from config.system_config import lock_memory, locked_mb, setup_realtime_process
from utility.gc_pauses import GcPauseMonitor, freeze_startup
from hardware.can_hardware import start_can_interface, place_can_path, FirstFrameWait, FastCanReader
from config.cpu_cores import CAN_CPU_CORE, GENERAL_CPU_CORES
from utility.can_reply_monitor import CanReplyMonitor

# ==========================================================================
# Hardware
# ==========================================================================
from hardware.gpio_handler import (
    initialize_gpio, check_estop_active, write_all_outputs, read_inputs_into_shared, configure_estop,
    estop_channel_fault, outputs_off_at_exit
)
from hardware.motor_setup import setup_motor_system
from hardware.can_hardware import scan_can_bus, initialize_can_communication
# init_rti_receive_socket is now an alias inside config/networking.py

# ==========================================================================
# Networking
# ==========================================================================
from config.networking import RT_CPU_CORE, zmq_listener, zmq_answer_sender_setup, udp_socket_receive_setup, udp_socket_send_setup, broadcast_udp_telemetry, drain_rti_udp, RTI_PORT_SENDER, init_rti_tcp_listener, accept_rti_tcp, drain_rti_tcp, send_rti_tcp, drain_rti_tcp_backlog
from communication.can_message_handlers import receive_and_process_can_messages, handle_polling_and_overrides, update_can_connection_status, drain_can_discard
from communication.can_message_handlers import send_gripper_commands, load_motor_configs, load_gripper_configs, handle_motor_reconnect, write_motor_config_to_shared, write_gripper_config_to_shared, GRIPPER_IDLE_PACK_REPEATS
from communication.can_message_handlers import send_brake_on_idle, fetch_board_ids, board_ids_of, reask_board_ids
from communication.can_message_handlers import (send_speed_estimates, send_current_gains_both_axes,
                                                speed_estimate_frames, send_setpoint_run_on, PARAM_SETPOINT_RUN_ON,
                                                send_pd_speed_limits, PARAM_PD_SPEED_LIMIT)
from utility.drive_params import ParamRead, catalogue as drive_param_catalogue
from utility import motor_angle
from utility.drive_capture import DriveCapture
from utility import encoder_table
# Loaded here, at start: the drive checks import it inside functions that first run IN a tick (250 / 3000 and a gripper
# change) — a first import there read and compiled files in the loop (review D16, 2026-11-22).
import utility.drive_checks  # noqa: E402,F401
from utility import reconnect_check
from utility import drive_speed_limit
from utility.sound import SoundPlayer
from utility.safety_monitor import COLLISION_MODES
from utility.kt_init import resolve_and_preload_kt
from utility.tick_types import TickContext
from utility.mode_dispatch import build_mode_dispatch, dispatch_step, take_command_errors as _dispatch_errors
from utility.kinematics_backend import set_kinematics_backend
from utility.pinocchio_attach import attach_pinocchio

# ==========================================================================
# Shared data setup — joint count driven by active robot in config/system.xml
# NOTE: load_system_config is a lightweight parse (two small XMLs only).
#       It runs before shared_data.setup() so the joint count is always correct.
# ==========================================================================
_sys = read_XML2.load_system_config(SYSTEM_XML, ROBOTS_DIR)
from data import shared_data
shared_data.setup(joints=_sys['joint_num'])
shared_data.forget_drive_identity()          # the last run's drive versions are not this run's (2026-11-21)
from data.update_shared_data import (update_motor_and_gripper_data, update_joint_and_tcp_data, update_joint_state,
                                     update_tcp_pose, update_joint_rest)
from utility.filter_config import build_filter_banks, load_filter_banks
from utility.payload import PayloadModel, apply_payload_command
from hardware.control_box import capabilities as pcb_capabilities, describe as describe_pcb
from utility.signal_filters import describe_bank
from data.data_recipe import RecipeManager, build_payload

# ==========================================================================
# System configuration (RT scheduling, CPU affinity, system info)
#
# NOTE: setup_realtime_process used to run here, BEFORE setup_logging()
# attached the file handler — so its info/warning messages disappeared.
# It's been moved to right after setup_logging() (just below this block);
# keeping the section header so the call site is easy to find by greppers
# accustomed to the old layout.
# ==========================================================================

# ==========================================================================
# Heartbeat terminal debug output
# Enable:   RTI_HEARTBEAT=1 python RTI.py
# Interval: RTI_HEARTBEAT_INTERVAL=200 (ticks between prints, default 100)
# ==========================================================================
_HB_ENABLED  = os.environ.get("RTI_HEARTBEAT", "0") == "1" # TRUE
_HB_INTERVAL = int(os.environ.get("RTI_HEARTBEAT_INTERVAL", "100"))

# ==========================================================================
# Optional RTI section profiler
# Enable:   RTI_PROFILE=1 python3 RTI.py
# Interval: RTI_PROFILE_INTERVAL=500 (ticks per report, default 500)
# ==========================================================================
_PROFILE_ENABLED  = os.environ.get("RTI_PROFILE", "0") == "1"
_PROFILE_INTERVAL = int(os.environ.get("RTI_PROFILE_INTERVAL", "500"))
_PROFILE_TOP      = int(os.environ.get("RTI_PROFILE_TOP", "12"))
_profile_sum      = {}
_profile_max      = {}
# ==========================================================================
# Loop state — every piece of mutable state the superloop and its command handlers share
# ==========================================================================
class LoopState:
    """One holder, `st`, for the state the RTI superloop and its ZMQ command handlers mutate.

    Until 2026-10-03 (refactor Phase 3, step 1) these were 39 module globals, written by the loop and by 14
    handlers through `global` statements; nothing showed in one place what state the loop carries. Now every
    such name is an attribute here, assigned at exactly the same points, in the same order, as before. Read-only
    configuration (joint_num, Motor, shared_data, the handlers table, ...) stays a module global on purpose.

    __slots__ so that a typo, or a new piece of state nobody listed, fails loudly at its first assignment
    instead of silently becoming a new global: NEW LOOP STATE IS ADDED HERE. Attribute access costs ~15 ns more
    than a module global; the loop makes ~40 such accesses per tick.
    """
    __slots__ = (
        "next_tick_deadline",            # absolute pacing: when the next tick is due (perf_counter seconds)
        # profiler / overrun tracer
        "_profile_count", "_profile_loop_sum", "_overrun_trace_count",
        # gripper gains and limits (the values currently loaded; set_pid_gains rewrites them)
        "gripper_KPP", "gripper_KPV", "gripper_KIV", "gripper_KPIQ", "gripper_KIIQ", "gripper_KP", "gripper_KD", "gripper_Ilim", "gripper_velocity_limit", "gripper_voltage_limit",
        # gripper firmware calibration + ownership
        "_gripper_calibrate_pending", "_gripper_calibrate_running", "_gripper_calibrate_ticks", "_gripper_was_owned",
        # filters, CAN bookkeeping, start-up
        "filter_banks", "received_ids", "latest_commands_id", "startup_selfcheck", "startup_motor_reconfig", "loop_execution_time", "prev_time",
        # mode and pending mode request (handlers write, the loop consumes)
        "current_mode", "pending_mode_request", "pending_mode_force", "pending_mode_assertion", "pending_mode_rate_hz",
        "command_id", "pending_mode_request_id",          # the activity log's command ids (2026-10-15)
        "answer_token", "answer_id", "answer_refusal",    # the answer to the executor's command (2026-10-25)
        # errors
        "latched_errors", "error_metadata", "clear_error_countdown", "homing_failures",
        # loop statistics ring
        "_loop_stats_buf_pos", "_loop_stats_buf_count",
        # RTI link (pairing / transport)
        "rti_pc_ip", "rti_transport", "rti_tcp_conn",
        # freedrive walls
        "_joint_walls", "_wall_haptic",
        # RTI's packets (2026-11-26): the format, the UDP destination, the recorder link's drops already logged
        "telemetry_binary", "telemetry_dest", "telemetry_drops_logged",
    )


st = LoopState()


def main():
    """RTI: configure the system, build the robot, the CAN bus, the motors, the shared data and the mode handlers, then
    run the real-time superloop forever. Everything in here ran at module level until 2026-10-03 (refactor Phase 3,
    step 3): importing RTI.py started the robot, so nothing could import it — not even to read a handler. The body is
    moved verbatim: the section banners are the same, the order is the same, the command handlers are the same
    functions (now closures over this scope), and `st` (LoopState) holds the loop's mutable state as before. One
    measurable difference: the superloop reads its ~40 names as function locals instead of module globals, which is
    faster, not slower. Startup sections as separate functions are a later step, if wanted."""


    st._profile_count    = 0
    st._profile_loop_sum = 0.0

    # ==========================================================================
    # Overrun tracer — names the section responsible for a slow tick.
    # Enable:    RTI_OVERRUN_TRACE=1 python3 RTI.py
    # Threshold: RTI_OVERRUN_TRACE_MS=4.0   (default: the tick budget, delta_t)
    #
    # RTI_PROFILE answers "where does the AVERAGE tick go" — it averages over 500
    # ticks, so a single 7 ms spike is smeared away and invisible. This answers the
    # other question: "what blew up on THAT tick". It keeps the current tick's
    # per-section times and dumps them, sorted, only when the tick exceeds the
    # threshold. Rare by construction, so the log stays readable.
    #
    # Overhead when enabled: the same ~22 perf_counter calls RTI_PROFILE already
    # does — 3.06 us/tick, 0.077% of a 4 ms tick. Zero when disabled (the mark
    # function returns immediately). Writes into a preallocated dict, so no
    # allocation once the section names are known.
    # ==========================================================================
    _OVERRUN_TRACE_ENABLED = os.environ.get("RTI_OVERRUN_TRACE", "0") == "1"
    _OVERRUN_TRACE_MS = float(os.environ.get("RTI_OVERRUN_TRACE_MS", "0")) / 1e3  # 0 => use delta_t
    _OVERRUN_TRACE_TOP = int(os.environ.get("RTI_OVERRUN_TRACE_TOP", "6"))
    _tick_sections = {}      # section -> seconds spent THIS tick (overwritten each tick)
    st._overrun_trace_count = 0

    # Marks must run if EITHER consumer is on.
    _MARKS_ON = _PROFILE_ENABLED or _OVERRUN_TRACE_ENABLED


    def _profile_mark(last_time, name):
        if not _MARKS_ON:
            return last_time
        now = time.perf_counter()
        dt = now - last_time
        if _PROFILE_ENABLED:
            _profile_sum[name] = _profile_sum.get(name, 0.0) + dt
            if dt > _profile_max.get(name, 0.0):
                _profile_max[name] = dt
        if _OVERRUN_TRACE_ENABLED:
            _tick_sections[name] = dt
        return now


    def _overrun_trace(loop_total, tick, mode):
        """Log the per-section breakdown of a tick that blew its budget.

        Reports the UNACCOUNTED remainder too: if the sections sum to far less than the
        tick took, the cost is in an unprofiled gap between marks, which is itself the
        finding (it says "add a mark here", not "this section is slow").
        """
        if not _OVERRUN_TRACE_ENABLED or not _tick_sections:
            return
        limit = _OVERRUN_TRACE_MS if _OVERRUN_TRACE_MS > 0 else delta_t
        if loop_total <= limit:
            return
        st._overrun_trace_count += 1
        ranked = sorted(_tick_sections.items(), key=lambda kv: kv[1], reverse=True)
        accounted = sum(_tick_sections.values())
        top = "  ".join(f"{n}={v * 1e3:.2f}ms" for n, v in ranked[:_OVERRUN_TRACE_TOP] if v > 0)
        log_loop.warning(
            f"[OVERRUN #{st._overrun_trace_count}] tick={int(tick)} mode={mode} "
            f"exec={loop_total * 1e3:.3f}ms (limit {limit * 1e3:.2f}ms) | "
            f"worst: {top} | unaccounted={(loop_total - accounted) * 1e3:.2f}ms"
        )


    def _profile_report(loop_total):
        if not _PROFILE_ENABLED:
            return

        st._profile_count += 1
        st._profile_loop_sum += loop_total
        if st._profile_count < _PROFILE_INTERVAL:
            return

        rows = []
        for name, total in _profile_sum.items():
            avg_ms = (total / st._profile_count) * 1e3
            max_ms = _profile_max.get(name, 0.0) * 1e3
            pct = (total / st._profile_loop_sum * 100.0) if st._profile_loop_sum > 0.0 else 0.0
            rows.append((total, name, avg_ms, max_ms, pct))
        rows.sort(reverse=True)

        sys.stdout.write(
            f"\n[RTI_PROFILE] last {st._profile_count} ticks "
            f"(avg exec {(st._profile_loop_sum / st._profile_count) * 1e3:.3f} ms)\n"
        )
        for _total, name, avg_ms, max_ms, pct in rows[:_PROFILE_TOP]:
            sys.stdout.write(
                f"  {name:<24s} avg={avg_ms:8.3f} ms  "
                f"max={max_ms:8.3f} ms  share={pct:5.1f}%\n"
            )
        sys.stdout.flush()

        _profile_sum.clear()
        _profile_max.clear()
        st._profile_count = 0
        st._profile_loop_sum = 0.0

    # ==========================================================================
    # Init gpio
    # ==========================================================================
    initialize_gpio()
    # Which PCB is fitted decides how many E-stop channels can be trusted (hardware/control_box.py, 2026-10-04).
    _pcb = pcb_capabilities(_sys.get('pcb_version', 1))
    configure_estop(_pcb['estop_channels'])

    # ==========================================================================
    # Setup logging
    # ==========================================================================
    # Logging if TRUE print to terminal and save to log file, If FALSE save to log file - only for this file.
    # queued=True (2026-10-03): the RT thread never writes a file — a logging call only enqueues; the listener
    # thread below does the I/O. One 18.4 ms tick (LOOP_CRITICAL) was a log write blocking on the SD card.
    _log_listener = setup_logging(str(RTI_LOG), log_to_console=True, critical_log_file=str(CRITICAL_LOG), queued=True)

    # Activity log — separate mechanism from the above (see TODO/activity_log_design.md).
    _rti_activity_logger = get_rti_activity_logger()

    # The simulated robot (utility/sim_mode.py, TODO/simulated_robot_plan.md, 2026-10-13): RCB_SIM=1 = the simulated
    # drives on the virtual bus instead of the arm, no real-time core, the real CAN chip left alone, logs and data under
    # temp_data/sim/. Refused while another RTI runs (the robot service) or without the virtual bus.
    _SIM = sim_mode.enabled()
    _CAN_IF = sim_mode.can_interface()
    # The dashboard's SIMULATION badge reads this (2026-10-13): until then the string said "ON" for ever — set once
    # when the segment was created — so the real robot's dashboard showed "SIM: ON".
    shared_data.sim_mode.set("ON" if _SIM else "OFF")
    if _SIM:
        _why = sim_mode.refuse_reason()
        if _why:
            print(f"[SIM] RTI refused: {_why}", file=sys.stderr, flush=True)
            sys.exit(2)

    # RT scheduling + CPU affinity. Runs AFTER setup_logging so the verified
    # RT-state line lands in RTI.log instead of disappearing.
    # enforce (2026-10-03): <realtime_required> in system.xml, default 1 — a control loop without SCHED_FIFO is
    # not the robot anyone tested; refusing is loud and safe (the arm never moves), as industrial real-time interfaces do.
    if not _SIM:
        setup_realtime_process(cpu_core=RT_CPU_CORE, priority=99, enforce=bool(_sys.get('realtime_required', 1)))
        # Keep the loop's memory in RAM (2026-10-16: a memory shortage dropped RTI's code pages and stalled it 194 s).
        # Never raises; without the service's LimitMEMLOCK it logs an ERROR and the loop runs as before. The result
        # goes to shared memory for the health summary (MB locked, NaN = locked but not measured; 0 = not locked;
        # -1 = simulation, not tried).
        _locked = lock_memory()
        shared_data.rti['memory_locked_mb'][0] = (locked_mb() or float('nan')) if _locked else 0.0
    else:
        shared_data.rti['memory_locked_mb'][0] = -1.0
    # The logging thread starts HERE, after the RT scheduling, so it inherits SCHED_FIFO 99 on core 3 like the
    # ZMQ listener thread does (2026-10-01): a Python thread at normal priority on another core can be preempted
    # while holding the GIL, and the loop would wait for it. At FIFO 99 on core 3 it only runs while the loop
    # sleeps; its file writes release the GIL, so a blocked write stalls the thread, not the loop. Stopped at exit
    # (atexit) so everything queued — including an uncaught exception's traceback — reaches the files.
    if _log_listener is not None:
        _log_listener.start()
        atexit.register(_log_listener.stop)
    # Logged only now, never before setup_logging: a root logging.info() with no handler makes Python install its
    # own stderr handler, and setup_logging then saw "already configured" and set up NOTHING — no RTI.log, INFO
    # dropped, writes unqueued in the RT thread — from 2026-10-04 17:52 until this fix (2026-10-05).
    log_startup.info(f"control box {describe_pcb(_sys.get('pcb_version', 1))}")
    # Which commit this RTI runs (2026-10-13; tools/arm_smoke.py records it) — read from the .git files, no subprocess.
    log_startup.info(f"code: {describe_code(PROJECT_ROOT)}")
    if _SIM:
        log_startup.warning(f"SIMULATION — the simulated drives on {_CAN_IF}, NOT the arm; no real-time core or "
                        f"priority; the I/O simulated (no real pin read or written); logs and data under "
                        f"{TEMP_DATA_DIR.parent}")
    # When a script crashes with exception we write the error to log file
    def handle_exception(exc_type, exc_value, exc_traceback):
        logger.critical("Uncaught exception", exc_info=(exc_type, exc_value, exc_traceback))
    sys.excepthook = handle_exception

    # ==========================================================================
    # Setup print format
    # ==========================================================================
    np.set_printoptions(suppress=True, precision=7, floatmode='fixed')

    # ==========================================================================
    # Setup networking
    # ==========================================================================
    # NOTE: Do NOT use ephemeral ports: 49152 to 65535
    # u sudo ss -tunap to check all ports currently in use

    # --- Create and start the thread
    command_queue = Queue()
    threading.Thread(target=zmq_listener, args=(command_queue,), daemon=True).start()

    # --- Setup ZMQ response sender
    # RTI's answers to the executor's commands (2026-10-25: ok, or why it refused) — to the executor's checkpoint
    # listener, the way the EXEC handler's checkpoints go (config/networking.zmq_answer_sender_setup).
    answer_socket = zmq_answer_sender_setup()

    # --- RTI socket receive ---
    RTI_socket_receive = udp_socket_receive_setup()

    # --- RTI socket sender: RTI and telemetry---
    RTI_socket_sender, telemetry_socket = udp_socket_send_setup()

    # Listening socket for the optional SOFT_RTI TCP transport. Bound at startup because it is
    # cheap and idle until a PC dials in; nothing accepts a connection unless rti_connect has
    # named an allowed IP and asked for "tcp".
    RTI_tcp_listener = init_rti_tcp_listener()
    # The recorder link (2026-11-26, communication/telemetry_link.py): a program connects to TELEMETRY_TCP_PORT and gets
    # every tick's packet over TCP. Bound at startup like the listener above; looked at every 25 ticks.
    telemetry_link = TelemetryLink()

    # ==========================================================================
    # Get robot data from XML
    # ==========================================================================
    xml_path    = str(_sys['robot_xml_path'])

    # Load all robot/gripper parameters in one call
    cfg = read_XML2.load_full_robot_config(xml_path, grippers_dir=GRIPPERS_DIR, active_gripper=_sys['active_gripper'])

    # Validate XML config — abort immediately if any required field is broken
    _cfg_ok, _cfg_issues = read_XML2.validate_robot_config(cfg)
    if not _cfg_ok:
        for _msg in _cfg_issues:
            log_startup.critical(f"{_msg}")
        raise SystemExit("RTI.py cannot start: robot XML has errors (see log above).")

    robot_name            = cfg['robot_name']
    joint_num             = cfg['joint_num']
    motor_kt              = cfg['motor_kt']
    motor_Ilim            = cfg['motor_Ilim']
    motor_voltage_limit   = cfg['motor_voltage_limit']   # mV, per joint (0 = use VBUS)
    motor_velocity_limit  = cfg['motor_velocity_limit']
    motor_KPP             = cfg['motor_KPP']
    motor_KPV             = cfg['motor_KPV']
    motor_KIV             = cfg['motor_KIV']
    motor_KIIQ            = cfg['motor_KIIQ']
    motor_KPIQ            = cfg['motor_KPIQ']
    motor_KP              = cfg['motor_KP']
    motor_KD              = cfg['motor_KD']
    # The drive's speed estimate in force, Hz per joint (parameter 51; robot XML <speed_estimate_hz>, NaN = not sent;
    # set_pid_gains' speed_est changes it). Sent BEFORE the gains at every start and reconnect (2026-12-01, T8).
    motor_speed_estimate_hz = [float(v) for v in cfg.get('motor_speed_estimate_hz', [float("nan")] * joint_num)]
    # ... and its KIND per joint (parameter 50: 0 average, 1 PLL, 2 direct PLL; robot XML <speed_estimate_kind>, NaN =
    # not sent; set_pid_gains' speed_est_kind changes it). Sent with the Hz, in the order speed_estimate_frames keeps
    # (2026-12-03, TODO/loop_tuning_reevaluation_2026-12-02.md 2.1: the drive powers up on 2; PAR6 J5 runs on 1).
    motor_speed_estimate_kind = [float(v) for v in cfg.get('motor_speed_estimate_kind', [float("nan")] * joint_num)]
    # How long each joint's drive lets its setpoint run on between two commands, ms (parameter 94, drive firmware 111;
    # robot XML <setpoint_run_on_ms>, NaN = not sent). The drive keeps it in RAM only: sent at every start and
    # reconnect (2026-12-10, TODO/top_speed_accel_plan.md).
    motor_setpoint_run_on_ms = [float(v) for v in cfg.get('motor_setpoint_run_on_ms', [float("nan")] * joint_num)]
    # Each joint drive's own speed limit in torque and PD modes (parameter 101, drive firmware 111), motor ticks/s:
    # the robot XML's <drive_pd_speed_limit>, and <drive_freedrive_speed_limit> while the arm is in freedrive (NaN =
    # not sent). RTI sends it at its start, after a reconnect and when freedrive starts or ends; its "in_force" list
    # is what each drive should hold now (2026-12-26, the user; utility/drive_speed_limit.py).
    _speed_limits = drive_speed_limit.new_state(
        cfg.get('motor_drive_pd_speed_limit', [float("nan")] * joint_num),
        cfg.get('motor_drive_freedrive_speed_limit', [float("nan")] * joint_num))
    motor_encoder         = cfg['motor_encoder']
    master_position       = cfg['master_position']
    gear_ratio            = cfg['gear_ratio']
    gear_efficiency       = cfg['gear_efficiency']
    motor_offset          = cfg['motor_offset']
    motor_dir             = cfg['motor_dir']
    motor_signs           = 1 - 2 * motor_dir  # 0→1, 1→−1

    gripper_kt            = cfg['gripper_kt']
    gripper_gear_r        = cfg['gripper_gear_r']
    st.gripper_Ilim          = cfg['gripper_Ilim']
    st.gripper_voltage_limit = cfg['gripper_voltage_limit']   # mV (0 = use VBUS)
    st.gripper_velocity_limit = cfg['gripper_velocity_limit']
    st.gripper_KPP           = cfg['gripper_KPP']
    st.gripper_KPV           = cfg['gripper_KPV']
    st.gripper_KIV           = cfg['gripper_KIV']
    st.gripper_KIIQ          = cfg['gripper_KIIQ']
    st.gripper_KPIQ          = cfg['gripper_KPIQ']
    st.gripper_KP            = cfg['gripper_KP']
    st.gripper_KD            = cfg['gripper_KD']

    delta_t               = cfg['delta_t']

    # Build homing controller from XML config
    homing_ctrl = HomingController.from_config(cfg, joint_num)
    homing_ctrl.question_timeout_s = _sys['homing_question_timeout_s']       # review D7: system.xml policy
    # 2026-10-09 (TODO/homing_plan.md H1): which arm is connected, and did every joint home where THIS arm's joint always
    # homes (a false stall / skipped belt fails homing). The table is read here; a worker thread off this core re-reads it
    # when a homing starts and writes it when one ends — the loop itself touches no file.
    # A joint homing to a Hall magnet is stored per gripper too (2026-11-18): J6's magnet sits in the gripper.
    _per_gripper = [int((g == g and int(g) != 0) or (h == h and int(h) != 0)) for g, h in   # NaN (missing) = 0
                    zip(cfg['home_offset_gripper_dependent'][:joint_num], cfg['has_hall_sensor'][:joint_num])]
    homing_ctrl.arm_check = HomingArms(
        TEMP_DATA_DIR / "homing_arms.json", cfg['gear_ratio'][:joint_num], _per_gripper,
        [2 ** int(b) for b in cfg['motor_encoder'][:joint_num]], cfg['gripper_name'], prefix=cfg['robot_name'],
        mastering_path=TEMP_DATA_DIR / "mastering.json")       # each arm's own home offsets (2026-11-28, Mastering tab)
    homing_ctrl.arm_check.start()
    if "home_offset_used" in shared_data.rti:                  # until a joint homes: the file's value (the tab reads it)
        shared_data.rti["home_offset_used"][:joint_num] = np.asarray(cfg['home_offset'][:joint_num], dtype=float)

    # Raw XML objects kept for set_single_value / save_robot_config calls
    _root_xml    = cfg['_root']
    _joints_xml  = cfg['_joints']
    _gripper_xml = cfg['_gripper_elem']

    # ==========================================================================
    # Setup Gripper
    # ==========================================================================

    name_of_the_gripper = cfg['gripper_name']  # read from system.xml -> grippers/<name>.xml
    _can_raw = cfg['gripper_CAN_gripper']
    active_CAN_gripper = 0 if (isinstance(_can_raw, float) and np.isnan(_can_raw)) else int(_can_raw)

    def _can_flag(raw):
        """A gripper XML's <CAN_gripper> as 0 / 1 (missing or NaN = 0: a tool without a drive)."""
        return 0 if raw is None or (isinstance(raw, float) and np.isnan(raw)) else int(int(raw) == 1)

    def _gripper_ctrl_mode_of(config, drive):
        """The gripper control mode for shared memory (0 = no gripper, 1 = motor, 2 = firmware): a drive's mode is its
        homing sequence's (firmware when it calibrates the gripper in firmware), motor otherwise."""
        if not drive:
            return 0
        for _step in config.get('homing_sequence', []):
            if _step.get('gripper_mode') is not None:
                return 2 if _step['gripper_mode'] == 'firmware' else 1
        return 1

    # Write gripper control mode to shared memory (0=no gripper, 1=motor, 2=firmware)
    shared_data.rti['gripper_ctrl_mode'][0] = _gripper_ctrl_mode_of(cfg, active_CAN_gripper)
    if active_CAN_gripper:
        shared_data.gripper['gripper_gear_r'][0] = gripper_gear_r

    # Firmware-mode gripper command state — updated by ZMQ "gripper_set:" commands
    # from the GUI. Sent every tick by send_gripper_commands when
    # gripper_ctrl_mode == 2 (activate is forced to 1 inside the sender).
    # position/speed are 0–255, current is mA, action is 0/1.
    _gripper_fw_state = {
        'position': 0, 'speed': 100, 'current': 200,
        'action': 0,
    }

    # The Change-gripper mode (TODO/live_gripper_swap_plan.md P1, 2026-11-17, user: the arm disabled and holding while
    # the gripper is unplugged and fitted again): its silence and faults are neither latched nor un-home the arm.
    _gripper_change = {"on": False, "errors_from": 0.0}
    GRIPPER_CHANGE_GRACE_TICKS = 250      # after the change: 1 s before the gripper's loss and faults count again
    # Another gripper applied live (P2a): parsed in the end command's tick, then one stage a tick (a tick over 12 ms
    # latches LOOP_CRITICAL; the parse is ~3-4 ms, the model ~3 ms): 1 settings + homing, 2 the tool model, 3 its
    # config sent + the change ended.
    # failed: the stage that raised (0 = none). A LATCH until RTI restarts (2026-11-18 review A2): the change stays on,
    # begin / end refused, so enabling stays refused on a half-applied gripper.
    _gripper_apply = {"stage": 0, "cfg": None, "link": None, "removed": False, "failed": 0}

    def _gripper_errors_active():
        """active_CAN_gripper for the error pass: 0 during the Change-gripper mode and its grace after it."""
        if not active_CAN_gripper or _gripper_change["on"]:
            return 0
        return 0 if shared_data.rti["loop_tick"][0] < _gripper_change["errors_from"] else active_CAN_gripper

    def _freeze_gripper(why):
        """Hold the jaws where they are (2026-10-24, user: a stop "should freeze it also"). The firmware-mode target
        becomes the measured jaw position, so a gripper still travelling to its last target stops there. Called on a
        stop (the executor's gripper_hold), a disable and an error latching. An idle gripper (action 0) stays idle; in
        motor mode RTI keeps no gripper target, so there is nothing to hold. A calibration (pending or sweeping) is
        cancelled: a full idle pack ends it (2026-11-18 review B7: it ran on through every stop for up to 30 s)."""
        if not active_CAN_gripper:
            return
        if st._gripper_calibrate_pending or st._gripper_calibrate_running:
            st._gripper_calibrate_pending = st._gripper_calibrate_running = False
            _gripper_fw_state['action'] = 0
            _gripper_fw_state['_idle_repeats'] = GRIPPER_IDLE_PACK_REPEATS
            log_gripper.info("the gripper's calibration cancelled (its jaws idle): %s", why)
            return
        if not int(_gripper_fw_state.get('action', 0)):
            return
        pos = max(0, min(255, int(round(float(shared_data.gripper['gripper_position'][0])))))
        if pos != int(_gripper_fw_state['position']):
            log_gripper.info("jaws held at %d (their target was %d): %s", pos, _gripper_fw_state['position'], why)
            _gripper_fw_state['position'] = pos

    _gripper_err_prev = [False]          # the error pass's last error_active: an error latching holds the jaws
    # Brake, then hold (2026-12-12, utility/error_checks.BRAKE_FIRST_KEYS): the brake an error latch runs in its moving
    # mode before ACTIVE_ERROR — brake_before_hold's state (ticks 0 none yet, > 0 braking in "mode", -1 done for this
    # latch; back to 0 once the errors are cleared).
    _error_brake = {"ticks": 0, "mode": None}

    def _brake_first(mode, latched):
        """The error pass's brake_first: True while `mode`'s handler brakes before the hold."""
        return brake_before_hold(_error_brake, mode, latched, MODE_HANDLERS.get(mode), delta_t)
    # Review C17 (2026-11-20): a drive that does not answer makes the start-up self-check (tick 8) wait its whole 0.4 s
    # — no command goes out meanwhile, so every HEALTHY drive's 100 ms watchdog trips after the start-up clear, and the
    # error list blamed all of them in exactly the case a builder is troubleshooting. A self-check that held the loop
    # past half the drive watchdog sends the start-up clear again two ticks later (after a tick of commands restarted
    # every timer); the drives' own faults are read from the settle after the LAST start-up clear.
    _late_boot_clear_tick = [-1]
    _driver_faults_after = [BOOT_CLEAR_TICK + CLEAR_ERROR_SETTLE_TICKS]
    # Calibrate state machine. After Send_gripper_calibrate fires, the bus must be
    # held with *empty* Send_gripper_data_pack() polls — resuming the full data
    # pack mid-calibration cancels it. Its end (2026-10-24, as homing's robotics/homing/gripper.py): the gripper's
    # calibrated bit, read only after the gripper's own <homing_calibration_wait_s> (the firmware keeps the old bit
    # while it recalibrates); it used to run out the 30 s and then resend the old target, so the jaws moved by
    # themselves. Before that change: we didn't try to auto-detect completion
    # The user interrupts the state by clicking Open/Close/Goto/Stop, which aborts the calibration via the
    # gripper_set handler. The hard timeout is a safety backstop only.
    st._gripper_calibrate_pending = False
    st._gripper_calibrate_running = False
    st._gripper_calibrate_ticks   = 0
    # Tracks the gripper CAN slot changing hands, so RTI can tell the firmware to release
    # when homing gives it back. See the handover block in the superloop.
    st._gripper_was_owned = False
    _GRIPPER_CALIBRATE_MAX_TICKS = max(1, round(30.0 / delta_t))  # safety timeout
    def _calibration_wait_ticks(c):
        """A gripper's <homing_calibration_wait_s> in ticks; 2 s when its file does not declare it. The parser gives NaN
        for a missing value and NaN is truthy, so `float(... or 2.0)` stayed NaN and round() raised: RTI could not
        start with any gripper but the one that declares it (found 2026-11-17 by test_gripper_apply)."""
        v = c.get('gripper_homing_calibration_wait_s')
        v = 2.0 if v is None or v != v else float(v)
        return max(1, round(v / delta_t))

    _GRIPPER_CALIBRATE_MIN_TICKS = _calibration_wait_ticks(cfg)


    # ==========================================================================
    # Setup robot
    # ==========================================================================
    robot = create_robot(robot_name, gripper_name=name_of_the_gripper)

    _kinematics_backend = os.environ.get("RTI_KINEMATICS_BACKEND", "auto").strip().lower()
    set_kinematics_backend(_kinematics_backend)
    if _kinematics_backend == "rtb":
        log_startup.info("Kinematics backend: robotics-toolbox")
    else:
        try:
            attach_pinocchio(robot)
            log_startup.info(f"Kinematics backend: {_kinematics_backend} (Pinocchio attached)")
        except Exception:
            if _kinematics_backend == "pinocchio":
                raise
            log_startup.exception(
                "Pinocchio attach failed; falling back to robotics-toolbox kinematics"
            )

    # ==========================================================================

    # ==========================================================================
    # Start / Restart CAN interface when starting this script
    # ==========================================================================
    if _SIM:
        log_startup.warning(f"{_CAN_IF}: no bring-up (bit rate, bus-off restart) and no CAN core placement — a "
                        f"virtual bus; the real can0 is left alone")
    else:
        start_can_interface()
        # The CAN chip's interrupt threads are created when can0 comes up: give them core 2 alone and keep interactive
        # programs on the general cores — on RTI's core they froze all CAN traffic while RTI's tick ran, on a shared
        # core they stalled under load (2026-10-12, api_tests/69, config/cpu_cores.py).
        place_can_path(CAN_CPU_CORE, GENERAL_CPU_CORES)
    communication1 = initialize_can_communication(bustype='socketcan', channel=_CAN_IF, bitrate=1000000)
    # TODO/can_tx_timing_plan.md option B (read first, send early): the waiter's state IS the switch — ON at start when
    # system.xml says <can_read_first>1 (the default since 2026-10-12, §9.11; below, once the meter exists),
    # `can_read_first:1|0` at runtime.
    first_frame_wait = FirstFrameWait(_CAN_IF)
    first_frame_wait.open()                 # here, once: never inside a tick (the runtime switch only flips it)
    # Option B's CAN read: python-can's receive without its per-frame select() and Message object, on the same socket
    # (hardware/can_hardware.FastCanReader, 2026-10-12).
    fast_can_reader = FastCanReader(communication1)
    # The control loop's delay per joint is measured on request OUTSIDE RTI (tools/loop_delay.py, 2026-10-25): the live
    # meter that sat here switched a CAN socket filter inside the tick, and setsockopt(CAN_RAW_FILTER) waits for the
    # kernel's network lock (rtnl_lock) whenever another process holds it — 8-44 ms single-tick stalls, LOOP_CRITICAL.
    # Never call a socket set-up (setsockopt of a CAN filter, bind, close) in the tick (utility/loop_delay.py).
    if _sys['can_read_first']:
        first_frame_wait.set_enabled(True)      # logs "[CAN] read-first ON"; a socket that cannot open: the old order
    else:
        log_can.info("read-first OFF at start (system.xml <can_read_first>0): the old tick order")

    # ==========================================================================
    # Motor objects, joint objects, filters, housekeeping — via motor_setup.py
    # ==========================================================================
    xml_config = {
        'motor_encoder':  motor_encoder,
        'master_position': master_position,
        'gear_ratio':     gear_ratio,
        'motor_offset':   motor_offset,
        'motor_dir':      motor_dir,
    }
    motor_system = setup_motor_system(joint_num, communication1, xml_config)

    Motor        = motor_system['Motor']
    Joint        = motor_system['Joint']

    # The limits IN FORCE per drive (2026-11-18, TODO/review_2026-11-18.md B2): every Send_Limits RTI makes is
    # recorded, and a reconnect reload re-sends that drive's last limits instead of the robot XML's — homing's reduced
    # current (and J3's approach / brake limits), a freed or Hall-checked joint's 0 mA, the joint test's current. A
    # dropout of 40-200 ms mid-homing gave the joint its full current against its endstop.
    _limits_in_force: dict = {}

    def _recording_limits(node, send):
        def send_limits(*args, **kwargs):
            vel = kwargs.get("Velocity_limit", args[0] if args else None)
            cur = kwargs.get("Current_limit", args[1] if len(args) > 1 else None)
            _limits_in_force[node] = (vel, cur)
            return send(*args, **kwargs)
        return send_limits

    for _node, _drive in enumerate(Motor):
        _drive.Send_Limits = _recording_limits(_node, _drive.Send_Limits)
    dummy_device = motor_system['dummy_device']

    # Selectable per-signal, per-joint filters (config/filters.xml, hot-reloadable). Replaces the
    # old hardcoded EMAs (joint_speed_filtered/alpha_Speed AND the TCP-accel EMA): joint_speed is now
    # RAW with joint_speed_filtered from filter_banks['speed'], and Cartesian acceleration is filtered
    # by filter_banks['tcp_accel']. The old motor_system['filters'] EMA-state arrays are left unused.
    st.filter_banks, _filter_src = load_filter_banks(FILTER_CONFIG_PATH, joint_num, delta_t)
    log_filters.info(f"loaded from {_filter_src}: " +
                ", ".join(f"{s}={describe_bank(b)}" for s, b in st.filter_banks.items()))

    st.received_ids       = motor_system['housekeeping']['received_ids']
    st.latest_commands_id = motor_system['housekeeping']['latest_commands_id']
    node_error_bits    = motor_system['housekeeping']['node_error_bits']

    motor_error_bytes  = motor_system['control']['motor_error_bytes']
    st.startup_selfcheck  = motor_system['housekeeping']['startup_selfcheck']
    st.loop_execution_time  = motor_system['housekeeping']['loop_execution_time']


    # Zero out shared memory housekeeping arrays
    shared_data.rti["scan_received_ids"][:]         = np.zeros(16, dtype=int)
    shared_data.rti["CAN_node_connection_error"][:] = np.zeros(16, dtype=int)
    shared_data.rti["old_data_warning"][:]          = np.zeros(16, dtype=int)
    shared_data.rti["homing_status"][:]             = 0
    shared_data.rti["joint_homed"][:]               = 0
    shared_data.rti["gravity_comp_enabled"][0]      = 1.0
    shared_data.rti["exec_control_mode"][0]         = 0      # programs in PID (ExecHandler.set_control_mode)
    # Runtime payload (utility/payload.py): the gripper alone at every start — a payload is a program's claim.
    _payload_model = PayloadModel(robot)
    for _k in ("payload_mass", "payload_com_x", "payload_com_y", "payload_com_z"):
        shared_data.rti[_k][0] = 0.0
    shared_data.rti["friction_comp_enabled"][0]     = 0.0   # operator switch: OFF at every start (utility/friction_comp.py)
    # inertia / Coriolis feedforward (utility/mode_dispatch.py _add_dynamics_ff): the start state from system.xml
    # <dynamics_feedforward> (2026-10-10, user: both ON by default)
    _dff = _sys.get("dynamics_feedforward", {"inertia": True, "coriolis": True})
    shared_data.rti["inertia_comp_enabled"][0]      = 1.0 if _dff.get("inertia", True) else 0.0
    shared_data.rti["coriolis_comp_enabled"][0]     = 1.0 if _dff.get("coriolis", True) else 0.0
    # friction feedforward (utility/mode_dispatch.py _add_friction_ff, 2026-10-17): always on in PD control (2026-12-16);
    # this switch is PID control's: OFF unless system.xml says <friction>1
    shared_data.rti["friction_ff_enabled"][0]       = 1.0 if _dff.get("friction", False) else 0.0
    log_dynamics.info(f"dynamics feedforward at start: inertia {'ON' if _dff.get('inertia', True) else 'off'}, "
                f"Coriolis {'ON' if _dff.get('coriolis', True) else 'off'}, friction "
                f"{'ON' if _dff.get('friction', False) else 'off'} in PID control (system.xml <dynamics_feedforward>), "
                f"always ON in PD")

    # ==========================================================================
    # Data queue. Allows us to save previous x points of data for safety, filtering, 
    # ==========================================================================
    # -1 index in deque is LATEST item and 0 is the OLDEST stored
    # range(16) because our CAN bus can handle 16 unique CAN nodes (0 - 15)
    # This one is critical data array that if not filled properly will cause errors
    # Initialize all structures at once
    robot_init_data = initialize_robot_data(joint_num)

    Motor_data             = robot_init_data["Motor_data"]
    Gripper_data           = robot_init_data["Gripper_data"]
    Motor_temperature_data = robot_init_data["Motor_temperature_data"]
    Motor_voltage_data     = robot_init_data["Motor_voltage_data"]
    Motor_errors_data      = robot_init_data["Motor_errors_data"]
    Motor_info_data        = robot_init_data["Motor_info_data"]
    Motor_Kt_data          = robot_init_data["Motor_Kt_data"]
    Joint_data             = robot_init_data["Joint_data"]
    # Every tick's values into a ring in shared memory, for recorder.py — the incident dumps and captures are made THERE,
    # with its own interpreter (utility/trace_ring.py, 2026-10-16: made in RTI's process they cost loop time). The same
    # arrays and names as the history entry (utility/data_init.process_joint_data); each keeps its identity for the run.
    # j_rx (2026-11-25): each joint's reply receive time on RTI's clock (data/shared_data.py motor_reply_time), for
    # recordings that pair joints with camera pictures on their true times. Since 2026-11-26 the trace carries every
    # telemetry tag (data/trace_channels.py: the first 35 channels are the ones listed here before), the seldom-changing
    # ones in a slow block refreshed a fifth per tick (TODO/p4_recording_plan.md 2B).
    _trace_fast, _trace_slow = trace_sources(shared_data, motor_error_bytes)
    trace = TraceWriter(_trace_fast, tick_s=delta_t, slow=_trace_slow)
    _gripper_target_arrays = (shared_data.gripper['gripper_position_target'],
                              shared_data.gripper['gripper_speed_target'],
                              shared_data.gripper['gripper_current_target'],
                              shared_data.gripper['gripper_action_target'])
    # RTI's packets (2026-11-26, TODO/p4_recording_plan.md 2B): ONE a tick (_state_payload), text or binary (system.xml
    # <telemetry format>, set_telemetry_format), to the paired PC, the UDP destination (<telemetry destination>,
    # set_telemetry_destination) and the recorder link. Binary packets are copied out of the trace row.
    binary_packer = BinaryPacker(trace.columns, mode_names())
    st.telemetry_binary = _sys["telemetry"]["format"] == "binary"
    st.telemetry_dest = (_sys["telemetry"]["destination"], TELEMETRY_PORT)
    st.telemetry_drops_logged = 0

    def _publish_telemetry_status():
        """The status string (shared_data.telemetry_status): at the start and when something in it changes."""
        telemetry_link.changed = False
        peer = telemetry_link.peer
        shared_data.telemetry_status.set(json.dumps({
            "format": "binary" if st.telemetry_binary else "text",
            "destination": st.telemetry_dest[0], "port": st.telemetry_dest[1],
            "tcp_port": telemetry_link.port, "tcp_peer": f"{peer[0]}:{peer[1]}" if peer else "",
            "tcp_drops": telemetry_link.drops}))
        if peer:
            log_recipe.info("recorder link: %s:%d connected (TCP %d)", peer[0], peer[1], telemetry_link.port)
        if telemetry_link.drops > st.telemetry_drops_logged:
            st.telemetry_drops_logged = telemetry_link.drops
            log_recipe.warning("recorder link dropped: the program stopped reading (%d MB queued); %d so far",
                               telemetry_link.max_backlog >> 20, telemetry_link.drops)

    _publish_telemetry_status()
    log_recipe.info("telemetry: %s packets to %s:%d over UDP; a recorder can connect over TCP %d",
                    "binary" if st.telemetry_binary else "text", st.telemetry_dest[0], st.telemetry_dest[1],
                    telemetry_link.port)
    # A destination every device on the network receives (broadcast, a subnet's broadcast address, multicast) is
    # someone's own choice — the default is the robot itself — and gets a WARNING: on 2026-12-03 the broadcast took a
    # 2.4 GHz Wi-Fi network down. Here, before the loop (the check opens a socket); a destination set while RTI runs is
    # checked by command_executor (_arg_telemetry_destination), never in the tick.
    if telemetry_reaches_every_device(st.telemetry_dest[0]):
        log_recipe.warning(TELEMETRY_REACH_WARNING, st.telemetry_dest[0])

    def _state_payload(recipe):
        """This tick's packet, built ONCE for every receiver (2026-11-26; in RTI mode the text was built twice). Binary:
        the recipe's tags copied out of the trace row just written (~4 us, any recipe); the packet's map is rebuilt
        when the recipe changes. Text: build_payload, as before."""
        if st.telemetry_binary:
            if trace.last is None:
                return None
            if binary_packer.recipe is not recipe:
                skipped = binary_packer.set_fields(recipe.fields, recipe)
                if skipped:
                    log_recipe.warning("recipe %s: %s not in RTI's trace — left out of the binary packets",
                                       recipe.name, ", ".join(skipped))
            return binary_packer.pack(trace.last)
        return build_payload(recipe, Joint_data, Gripper_data, motor_buffers, joint_num, trace=trace).encode()


    scheduled_state = {"step": 0,"joint_index": 0,"device_info_counter": 0}
    # Every drive's parameters, read on demand inside the poll slot (utility/drive_params.py, 2026-11-16; read_params)
    param_read = ParamRead(shared_data.rti["drive_params"], shared_data.rti["drive_params_state"],
                           shared_data.rti["drive_params_read"], shared_data.rti["drive_params_time"],
                           drive_param_catalogue())
    scheduled_state["params"] = param_read
    # A drive's own recording of its fault (utility/drive_capture.py, 2026-11-17): armed at start, read after a fault
    # ... and ONE capture on demand (2026-11-30, drive_capture:..., the executor's start_drive_capture): loop tuning
    drive_capture = DriveCapture(shared_data.rti["drive_capture"], shared_data.rti["drive_capture_meta"],
                                 shared_data.rti["node_error_bits"], range(joint_num + (1 if active_CAN_gripper else 0)),
                                 scope_samples=shared_data.rti["drive_scope"],
                                 scope_meta=shared_data.rti["drive_scope_meta"])
    scheduled_state["capture"] = drive_capture
    # A joint drive's encoder table written or read (utility/encoder_table.py, 2026-12-10; drive firmware 112;
    # encoder_table:..., the executor's write_encoder_table / read_encoder_table)
    table_job = encoder_table.TableJob(shared_data.rti["encoder_table"], shared_data.rti["encoder_table_meta"])
    scheduled_state["table"] = table_job
    # Sound through the motors (utility/sound.py, 2026-11-17): system.xml <sound>; homing done, an error, identify,
    # programs' tones — each switched on / off
    sound = SoundPlayer(_sys["sound"])
    # No tone above a drive's own current limit (2026-11-22)
    sound.max_ma = {i: float(motor_Ilim[i]) for i in range(joint_num)}
    if active_CAN_gripper:
        sound.max_ma[joint_num] = float(st.gripper_Ilim)
        sound.silent_nodes = {joint_num}     # the gripper's drive (mode 7) plays nothing (2026-11-24)
    scheduled_state["sound"] = sound
    PARAM_READ_AT_START_TICK = 1000      # 4 s in: after the start-up config re-sends (ticks 50 / 150 / 300)
    # Per node, the tick before which its silence is not latched as lost: a drive saving its config to flash (save_drive)
    # does not answer for up to ~1 s (2026-11-16)
    can_quiet_until = np.zeros(16)
    SAVE_QUIET_TICKS = 750               # 3 s

    def _read_params_at_start():
        """The start's read of every drive's parameters (once, at PARAM_READ_AT_START_TICK)."""
        param_read.start(range(joint_num + (1 if active_CAN_gripper else 0)))
        log_startup.info("reading every drive's parameters (%d requests, paced in the poll slot)",
                         int(shared_data.rti["drive_params_read"][2]))

    DRIVE_CHECKS_TICK = 3000             # 12 s in: the start-up read (from tick 1000, ~5 s) has finished
    TOOL_CHECK_TICKS = 250               # the gripper drive's tool id against its XML: about once a second (cold)
    _drive_check_found: list = []        # the start's drive-check keys, kept next to the tool check's (base warnings)
    _tool_state = {"state": None, "key": ()}

    def _apply_base_warnings():
        """The arm check's base warnings: the Kt warnings, the start's drive checks, the gripper's tool check."""
        _arm_check.set_base_warnings(tuple(_kt_warnings) + tuple(_drive_check_found) + _tool_state["key"])

    def _gripper_tool_check():
        """The gripper drive's tool id (its identity reply, about every 4 s) against the gripper XML's <tool_id>
        (utility/drive_checks.tool_check; user 2026-11-17: a mismatch is a stop). Published in rti['gripper_tool'];
        a change logged once; a mismatch kept in the base warnings, re-raised every tick: the arm cannot be enabled.
        Checked all along, so storing the id (or, later, another gripper fitted) clears or raises it within seconds."""
        if _gripper_change["on"]:                 # the drive may be unplugged or another one meanwhile:
            _did = getattr(Motor[joint_num], "tool_id", None)   # only its id published, for the proposal (P2a)
            shared_data.rti["gripper_tool"][0] = -1.0 if _did is None else float(_did)
            return
        from utility.drive_checks import TOOL_STATES, tool_check
        xml_id = cfg.get('gripper_tool_id')
        drive_id = getattr(Motor[joint_num], "tool_id", None)
        state, text = tool_check(xml_id, drive_id)
        out = shared_data.rti["gripper_tool"]
        out[0] = -1.0 if drive_id is None else float(drive_id)
        out[1] = -1.0 if xml_id is None else float(xml_id)
        out[2] = float(TOOL_STATES[state])
        if state == _tool_state["state"]:
            return
        _tool_state["state"] = state
        if state == "mismatch":
            log_startup.error("gripper tool id: %s — the arm cannot be enabled (GRIPPER_TOOL_MISMATCH)", text)
        elif state != "unknown":
            log_startup.info("gripper tool id: %s", text)
        key = ("GRIPPER:GRIPPER_TOOL_MISMATCH",) if state == "mismatch" else ()
        if key != _tool_state["key"]:
            _tool_state["key"] = key
            _apply_base_warnings()
    CAPTURE_ARM_TICK = 3100              # the drives' fault captures armed (utility/drive_capture.py)

    def _send_current_gains_both_axes(nodes):
        """The current gains in force to BOTH current loops of each joint in `nodes` (2026-11-30,
        TODO/gains_tuning_plan.md T0): parameters 11 / 12 set the d and the q loop alike, where the config burst's
        current-gains frame sets the q loop only. Paced through the capture queue, one frame in a free poll slot: no
        burst grows. Here when set_pid_gains CHANGES a joint's KPIQ / KIIQ; at the start (directly, before the loop)
        and after a reconnect (communication/can_message_handlers._reload_motor) since T8 (2026-12-01). Firmware 110."""
        for i in nodes:
            drive_capture.send_parameter(i, 11, float(motor_KPIQ[i]))
            drive_capture.send_parameter(i, 12, float(motor_KIIQ[i]))

    def _queue_speed_estimates_and_current_loops(nodes):
        """T8 (2026-12-01, the user): the speed estimate of every joint in `nodes` that has one, THEN both current loops'
        gains, all through the capture queue (one frame every other free poll slot, in this order: the estimates go
        out first, ~8 ms apart). After each pass of the tick-50 / 150 / 300 block — which sends the gains but not the
        estimate, and must not change — and when the start-up check finds a joint without them: a drive that powered
        up after the boot config would otherwise run its gains (J4 / J5: a 500 Hz current loop) on its own estimate,
        which oscillates. A drive that has them already gets the same values again (nothing changes). The estimate's
        kind (parameter 50, 2026-12-03) goes with its Hz, in speed_estimate_frames' order."""
        for i in nodes:
            hz, est_kind = motor_speed_estimate_hz[i], motor_speed_estimate_kind[i]
            for number, value in speed_estimate_frames(hz if math.isfinite(hz) else None,
                                                       est_kind if math.isfinite(est_kind) else None):
                drive_capture.send_parameter(i, number, value)
        _send_current_gains_both_axes(nodes)

    def _queue_setpoint_run_on(nodes):
        """The setpoint run-on time (parameter 94, robot XML <setpoint_run_on_ms>; 2026-12-10) of every joint in
        `nodes` that has one, through the capture queue (one frame every other free poll slot). After each pass of the
        tick-50 / 150 / 300 block — which does not send it, and must not change — and when the start-up check finds a
        joint without it: a drive that powered up after the boot config is at 0 (its setpoint stands still between
        RTI's commands). A drive that has it already gets the same value again (nothing changes)."""
        for i in nodes:
            ms = motor_setpoint_run_on_ms[i]
            if math.isfinite(ms):
                drive_capture.send_parameter(i, PARAM_SETPOINT_RUN_ON, int(ms))

    def _send_speed_limit(node, ticks_per_s):
        """One joint drive's own speed limit in torque and PD modes (parameter 101; 2026-12-26,
        utility/drive_speed_limit.py): one frame, at once. When freedrive starts or ends (one frame per joint in that
        tick, after the tick's commands left — a reconnect reload sends more), when a read-back finds another value,
        and when the start-up check does. NOT through the capture queue: a parameter read that runs (the dashboard's
        takes ~5 s) goes before that queue in the poll slot, and the end of freedrive must not wait for it."""
        Motor[node].Send_Parameter(PARAM_PD_SPEED_LIMIT, int(ticks_per_s))

    def _switch_speed_limits(freedrive, tick):
        """Freedrive has started or ended: each joint's drive is sent its own speed limit for the new state and read
        back (utility/drive_speed_limit.switch). One line in the log; a transition, never a normal tick."""
        drive_speed_limit.switch(_speed_limits, freedrive, tick, _send_speed_limit, not_before=DRIVE_CHECKS_TICK + 1)
        log_can.info("freedrive %s: the drives' own speed limit in torque and PD modes (parameter 101) %s: %s ticks/s",
                     "started" if freedrive else "ended",
                     "raised to the robot XML's <drive_freedrive_speed_limit>" if freedrive else
                     "back at the robot XML's <drive_pd_speed_limit>",
                     ", ".join(f"J{j + 1} {_speed_limits['in_force'][j]:.0f}" for j in _speed_limits["joints"]))

    _speed_limit_warned: set = set()     # the joints whose GAINS_MISMATCH_WARNING the check below raised

    def _check_speed_limits(tick):
        """The read-back of a freedrive switch (utility/drive_speed_limit.step). Another value: sent again, there.
        Still another after its last round: GAINS_MISMATCH_WARNING, until a later switch finds that drive right or
        RTI restarts. A warning another check raised for the same joint (the start-up check, the reconnect check)
        is not this one's: it stays. Called only while a switch is checked."""
        judged = drive_speed_limit.step(_speed_limits, tick, param_read, shared_data.rti["old_data_warning"],
                                        _send_speed_limit)
        if judged is None:
            return
        node, result, text = judged
        key = f"J{node + 1}:GAINS_MISMATCH_WARNING"
        if result == "again":
            log_can.warning("J%d: its drive does not hold the speed limit RTI sent when freedrive %s: %s — sent again",
                            node + 1, "started" if _speed_limits["freedrive"] else "ended", text)
        elif result == "wrong":
            log_can.warning("J%d: its drive still does not hold the speed limit RTI sent when freedrive %s, after %d "
                            "tries: %s", node + 1, "started" if _speed_limits["freedrive"] else "ended",
                            reconnect_check.ROUNDS, text)
            if key not in _drive_check_found:
                _speed_limit_warned.add(node)
                _drive_check_found.append(key)
                _apply_base_warnings()
        elif result == "unread":
            log_can.warning("J%d: its drive did not answer the read-back of its speed limit in torque and PD modes "
                            "(parameter 101): not checked; said once, the value is still sent at every switch",
                            node + 1)
        elif node in _speed_limit_warned:
            log_can.info("J%d: its drive holds the speed limit RTI sent again", node + 1)
            _speed_limit_warned.discard(node)
            if key in _drive_check_found:
                _drive_check_found.remove(key)
                _apply_base_warnings()

    SOUND_BOOT_TICK = 3200               # the boot chime: the robot is ready (after the drive checks at 3000)
    _sound_err_prev = [0.0]

    def _sound_holds():
        """The drives are in a closed loop (they can play): not booting, not flashing (no CAN), not motors off. A
        disabled arm and ACTIVE_ERROR hold at zero speed (utility/mode_dispatch: velocity-hold), so they play."""
        return st.current_mode not in (RobotMode.BOOTING, RobotMode.FLASHING, RobotMode.SAFETY_STOP)

    def _sound_axis():
        """The robot's own sounds' axis now: None = the settings' (q as shipped) at rest; d in EXEC / JOG / RTI /
        SOFT_RTI, where the contact / collision checks read the motor current (a q tone is a torque)."""
        return "d" if st.current_mode in COLLISION_MODES else None

    def _sound_boot():
        """The boot chime once the robot is ready (user 2026-11-17: "when ready"), unless an error is latched then —
        the error tune has marked that."""
        if float(shared_data.rti["error_active"][0]) < 0.5:
            sound.event("boot", _sound_holds(), _sound_axis())

    def _sound_on_error(mode_before):
        """The error tune when an error has just latched (error_active rising), if its switch is on. On d when the
        error came out of a move mode (2026-11-18 review B8): the error pass has already switched to ACTIVE_ERROR, so
        the mode now said "at rest" and a q tone — a joint torque — played while the hold braked the arm."""
        ea = float(shared_data.rti["error_active"][0])
        if ea >= 0.5 and _sound_err_prev[0] < 0.5:
            sound.event("error", _sound_holds(), "d" if mode_before in COLLISION_MODES else _sound_axis())
        _sound_err_prev[0] = ea

    def _jog_deadman():
        """A held jog's dead-man on the executor (2026-11-18 review B4). RTI watched the executor's heartbeat only in
        EXEC with samples buffered; a jog runs from one jog_set to one jog_stop, so an executor that hung or died
        while a jog button was held left the joint running to its soft limit. In JOG, the heartbeat stalled for
        EXEC_LINK_TIMEOUT_S with a jog wanted: its planned braking, as a released button's."""
        if st.current_mode != RobotMode.JOG or not _exec_link_watchdog.stale:
            return
        _jog = MODE_HANDLERS.get(RobotMode.JOG)
        if _jog is not None and getattr(_jog, "_want_on", False):
            _jog.stop_jog()
            log_mode.warning("jog stopped: the executor has not answered for %.1f s (hung or gone) — the joint brakes "
                             "as at a released button", EXEC_LINK_TIMEOUT_S)

    def _arm_captures_at_start():
        """Arm every drive's own recording of a fault (once; again after Clear Errors and after each read)."""
        drive_capture.arm(range(joint_num + (1 if active_CAN_gripper else 0)))
        log_startup.info("each drive records its next fault itself: current, speed and position error at 1562 Hz, "
                         "0.5 s before it (read and saved in temp_data/drive_captures/)")

    def _sent_to_drive(j):
        """{parameter: value} RTI sends drive `j` at its start and after a reconnect, as the drive should hold it
        (utility/drive_checks.sent_values): for the start-up check and the check after a reconnect. Its own speed
        limit in torque and PD modes is the one IN FORCE: the freedrive value while the arm is in freedrive."""
        from utility.drive_checks import BRAKE, sent_values
        if j == joint_num:
            return sent_values(st.gripper_KPP, st.gripper_KPV, st.gripper_KIV, st.gripper_KPIQ, st.gripper_KIIQ,
                               st.gripper_KP, st.gripper_KD, st.gripper_velocity_limit, st.gripper_Ilim,
                               st.gripper_voltage_limit)
        return sent_values(motor_KPP[j], motor_KPV[j], motor_KIV[j], motor_KPIQ[j], motor_KIIQ[j],
                           motor_KP[j], motor_KD[j], motor_velocity_limit[j], motor_Ilim[j],
                           motor_voltage_limit[j], brake=BRAKE,
                           speed_estimate=motor_speed_estimate_hz[j],
                           speed_estimate_kind=motor_speed_estimate_kind[j],
                           setpoint_run_on=motor_setpoint_run_on_ms[j],
                           pd_speed_limit=_speed_limits["in_force"][j])

    _reload_checks: dict = {}            # the drives that came back, until their settings are read back as sent

    def _sent_after_reconnect(j):
        """_sent_to_drive with the limits in force (a homing's, a freed joint's: the reload sends those) and the
        watchdog time."""
        from utility.drive_checks import CURRENT_LIMIT, VELOCITY_LIMIT, WATCHDOG_MS
        sent = _sent_to_drive(j)
        vel, cur = _limits_in_force.get(j, (None, None))
        if vel is not None and cur is not None:
            sent[VELOCITY_LIMIT], sent[CURRENT_LIMIT] = float(vel), float(cur)
        sent[WATCHDOG_MS] = float(_sys['drive_watchdog_ms'])
        return sent

    def _check_reloaded_drives(tick):
        """The settings of a drive that came back, read back and compared (utility/reconnect_check.py, 2026-12-16).
        Wrong: all of them sent again, by the same reconnect reload. Still wrong after its last round: the warning
        GAINS_MISMATCH_WARNING, until this drive is found right or RTI restarts. Called only while one is checked."""
        judged = reconnect_check.step(_reload_checks, tick, param_read, shared_data.rti["old_data_warning"],
                                      _sent_after_reconnect, homing=st.current_mode == RobotMode.HOMING)
        if judged is None:
            return
        node, result, text = judged
        label = f"J{node + 1}" if node < joint_num else "GRIPPER"
        key = f"{label}:GAINS_MISMATCH_WARNING"
        if result == "again":
            log_can.warning("%s: back, but its drive does not hold what RTI sent: %s — all its settings are sent again",
                            label, text)
            _reconnect_pending[node] = True
        elif result == "ok":
            log_can.info("%s: back, and its drive holds every setting RTI sent", label)
            if key in _drive_check_found:
                _drive_check_found.remove(key)
                _apply_base_warnings()
        elif result == "wrong":
            log_can.warning("%s: its drive still does not hold what RTI sent, after %d tries: %s", label,
                            reconnect_check.ROUNDS, text)
            if key not in _drive_check_found:
                _drive_check_found.append(key)
                _apply_base_warnings()
        else:
            log_can.warning("%s: back, but its settings could not all be checked: %s", label, text)

    def _drive_checks_at_start():
        """The start's drive checks (utility/drive_checks.py, 2026-11-17, user): each drive holds the gains and limits
        RTI sent (from the start-up read; when a homing ran meanwhile, all but the current limit — the homing sets its
        own; 2026-12-12, before: none), keeps the settings the robot XML expects in its own flash (2026-12-15), and
        is the product its XML's <driver_type> declares. Once, at DRIVE_CHECKS_TICK. A gains or settings mismatch is a
        warning; a product mismatch a hard error re-raised every tick (the arm cannot be enabled)."""
        from utility.drive_checks import (BRAKE_ON_IDLE, GAIN_NAMES, KEPT, PD_SPEED_LIMIT, SETPOINT_RUN_ON,
                                          SPEED_AND_CURRENT, gains_mismatches, kept_mismatches, kept_values,
                                          product_mismatch, without_homing_limit, without_missing_in_firmware)
        from utility.drive_params import READ, SLOTS, UNKNOWN
        vals, states = shared_data.rti["drive_params"], shared_data.rti["drive_params_state"]
        nodes = [(f"J{j + 1}", j, _sent_to_drive(j), cfg['motor_driver_type'][j]) for j in range(joint_num)]
        if active_CAN_gripper:
            nodes.append(("GRIPPER", joint_num, _sent_to_drive(joint_num), cfg.get('gripper_driver_type')))
        read_done = float(shared_data.rti["drive_params_read"][0]) == 2.0
        homing_ran = bool(np.any(shared_data.rti["homing_status"]))
        found = []
        # Review C9 (2026-11-21): a drive that answered no read and no identity passed both checks unjudged, and the
        # summary said it "holds what RTI sent" — now named as not checked
        unread, unnamed = [], []
        older = []                       # the drives whose firmware has no parameter 94 (before 111): not judged on it
        unkept = []                      # (2026-12-15) settings a drive keeps itself that it did not tell: not judged
        for label, node, sent, driver_type in nodes:
            if read_done:
                if homing_ran:                   # Home pressed in the first 12 s: the current limit may be the homing's
                    sent = without_homing_limit(sent)
                asked = len(sent)
                sent = without_missing_in_firmware(sent, [n for n in sent if int(states[node * SLOTS + n]) == UNKNOWN])
                if len(sent) < asked:
                    older.append(label)
                held = {n: float(vals[node * SLOTS + n]) for n in sent if int(states[node * SLOTS + n]) == READ}
                if len(held) < len(sent):
                    unread.append(f"{label} ({len(sent) - len(held)} of {len(sent)} values)")
                bad = gains_mismatches(sent, held)
                if bad:
                    found.append(f"{label}:GAINS_MISMATCH_WARNING")
                    log_startup.warning("%s: the drive holds %s — not what RTI sent (a config frame lost?)", label,
                                        "; ".join(f"{GAIN_NAMES[n]} {h:g} (sent {v:g})" for n, v, h in bad))
                    if any(n == BRAKE_ON_IDLE for n, _v, _h in bad):     # coasting when idle: J2 / J3 would drop
                        send_brake_on_idle(Motor, (node,))                 # (review D12) — sent again at once
                        log_startup.warning("%s: brake on idle sent again", label)
                    if node < joint_num and any(n in SPEED_AND_CURRENT for n, _v, _h in bad):
                        _queue_speed_estimates_and_current_loops((node,))  # T8: a fast current loop needs both
                        log_startup.warning("%s: the speed estimate and both current loops' gains sent again", label)
                    if node < joint_num and any(n == SETPOINT_RUN_ON for n, _v, _h in bad):
                        _queue_setpoint_run_on((node,))                    # parameter 94: its drive powered up late
                        log_startup.warning("%s: the setpoint run-on time sent again", label)
                    if node < joint_num and any(n == PD_SPEED_LIMIT for n, _v, _h in bad):
                        _send_speed_limit(node, _speed_limits["in_force"][node])   # parameter 101 (2026-12-26)
                        log_startup.warning("%s: its own speed limit in torque and PD modes sent again", label)
                # What the drive keeps in its own flash (firmware 112; 2026-12-15): compared, never written
                kept = kept_values(cfg, node) if node < joint_num else {}
                held = {n: float(vals[node * SLOTS + n]) for n in kept if int(states[node * SLOTS + n]) == READ}
                unkept.extend(f"{label} {KEPT[n][1]}" for n in kept if n not in held)
                bad = kept_mismatches(kept, held)
                if bad:
                    found.append(f"{label}:DRIVE_SETTING_WARNING")
                    log_startup.warning("%s: its drive does not keep what the robot XML expects: %s — a new or replaced "
                                        "drive? Set it and save it to the drive", label, "; ".join(bad))
            at = node * SLOTS + motor_angle.OFFSET               # its motor angle (2026-12-07, utility/motor_angle.py)
            moved = motor_angle.changed_at_start(_motor_angles, "gripper" if label == "GRIPPER" else label, _boards[node],
                                                 int(vals[at]) if read_done and int(states[at]) == READ else None)
            if moved:
                found.append(f"{label}:MOTOR_ANGLE_CHANGED_WARNING")
                log_startup.warning("%s: its motor angle: %s (parameter 61)", label, moved)
            product_id = getattr(Motor[node], "product_id", None)
            if product_id is None:
                unnamed.append(label)
            why = product_mismatch(driver_type, product_id)
            if why:
                found.append(f"{label}:DRIVE_PRODUCT_MISMATCH")
                log_startup.error("%s: %s — not the drive the robot XML describes: the arm cannot be enabled", label, why)
        if not read_done:
            log_startup.warning("the drives' gains were not checked: the start-up parameter read had not finished")
        if unread:
            log_startup.warning("not checked, the drive did not answer the start-up read of what RTI sent it: %s",
                                ", ".join(unread))
        if unkept:
            log_startup.info("not checked, the drive gave no answer or its firmware is older than 112: %s",
                             ", ".join(unkept))
        if unnamed:
            log_startup.warning("product not checked, the drive sent no identity reply: %s", ", ".join(unnamed))
        if older:
            log_startup.info("%s: this drive firmware has no setpoint run-on time (parameter 94, from firmware 111) — "
                             "the robot XML's <setpoint_run_on_ms> is not in force there, the setpoint stands still "
                             "between commands as before", ", ".join(older))
        products = ("every drive is the product its XML declares" if not unnamed else
                    f"every drive that identified itself is the product its XML declares ({', '.join(unnamed)} did "
                    f"not)")
        holds = ("" if not read_done else
                 " and holds what RTI sent" if not unread else
                 f" and holds what RTI sent, of what it answered ({', '.join(unread)} not read)")
        if holds and homing_ran:
            holds += " (not judged: the current limit — a homing ran during the read)"
        log_startup.info("drive checks at start: %s", ", ".join(found) if found else products + holds)
        _drive_check_found[:] = found
        if found:
            _apply_base_warnings()
    # Optional override function (set externally when needed)


    # ==========================================================================
    # Preload motor driver configs. NOTE this needs to be preloaded after
    # Every fatal error or disconnect because motor drivers might lose this data
    # Same goes for gripper configs if we have CAN gripper
    # ==========================================================================
    # Every drive's CAN watchdog: ONE value, system.xml <drive_watchdog_ms> (2026-10-13; the robot / gripper XML
    # <watchdog_rate> — 5000 ms, a bring-up value — is no longer read). A drive that hears no command or poll for this
    # long goes idle, so none keeps running RTI's last speed or torque once RTI is gone.
    motor_watchdog_rate   = [_sys['drive_watchdog_ms']] * joint_num
    gripper_watchdog_rate = _sys['drive_watchdog_ms']
    log_can.info(f"drive watchdog {_sys['drive_watchdog_ms']} ms on every drive (system.xml <drive_watchdog_ms>)")

    # ==========================================================================
    # Helpers that bundle load + write_to_shared for arm and gripper configs.
    # Called at startup, at the tick-50/150/300 reconfig, and from the
    # clear_errors / set_pid_gains command handlers.
    # num_repeats DEFAULT stays 4 solely for the tick-50/150/300 reconfig block,
    # which calls with no arguments and must not change (dirty fix for the
    # exec-time-doubling bug). Every other caller passes num_repeats=2 explicitly.
    # ==========================================================================
    def _reload_motor_config(num_repeats=4, motor_index=None, pace_s=0.0):
        load_motor_configs(Motor,
            joint_num=joint_num, watchdog_rate=motor_watchdog_rate,
            velocity_limit=motor_velocity_limit, current_limit=motor_Ilim,
            KP=motor_KP, KD=motor_KD, KPIQ=motor_KPIQ, KIIQ=motor_KIIQ,
            KPV=motor_KPV, KIV=motor_KIV, KPP=motor_KPP,
            watchdog_action="Idle", num_repeats=num_repeats, motor_index=motor_index,
            voltage_limit=motor_voltage_limit, pace_s=pace_s)
        write_motor_config_to_shared(
            shared_data, joint_num,
            KPP=motor_KPP, KPV=motor_KPV, KIV=motor_KIV,
            KPIQ=motor_KPIQ, KIIQ=motor_KIIQ, KP=motor_KP, KD=motor_KD,
            Ilim=motor_Ilim, velocity_limit=motor_velocity_limit,
            voltage_limit=motor_voltage_limit)

    def _reload_gripper_config(num_repeats=4, pace_s=0.0):
        if not active_CAN_gripper:
            return
        load_gripper_configs(Motor,
            joint_num=joint_num, watchdog_rate=gripper_watchdog_rate,
            velocity_limit=st.gripper_velocity_limit, current_limit=st.gripper_Ilim,
            KP=st.gripper_KP, KD=st.gripper_KD, KPIQ=st.gripper_KPIQ, KIIQ=st.gripper_KIIQ,
            KPV=st.gripper_KPV, KIV=st.gripper_KIV, KPP=st.gripper_KPP,
            watchdog_action="Idle", num_repeats=num_repeats,
            voltage_limit=st.gripper_voltage_limit, pace_s=pace_s)
        write_gripper_config_to_shared(
            shared_data,
            KPP=st.gripper_KPP, KPV=st.gripper_KPV, KIV=st.gripper_KIV,
            KPIQ=st.gripper_KPIQ, KIIQ=st.gripper_KIIQ, KP=st.gripper_KP, KD=st.gripper_KD,
            Ilim=st.gripper_Ilim, velocity_limit=st.gripper_velocity_limit,
            voltage_limit=st.gripper_voltage_limit)

    # Boot-only TX pacing. The CAN library swallows send failures, so overflowing
    # the socketcan TX queue (~270 frames of skb budget) silently DROPS frames.
    # The boot blast is ~196 back-to-back frames — arm (168) then gripper (28) —
    # enqueued in microseconds against a bus that drains ~10 frames/ms, and the
    # gripper's watchdog arming rides the tail: exactly the frames that die when
    # the queue tips over. 0.5 ms per message-type loop bounds the queue at ~a
    # dozen frames for ~16 ms of one-time pre-loop boot cost. The in-loop reloads
    # (reconnect, tick-50/150/300, PID apply) stay at pace_s=0 on purpose: a sleep
    # there blows the 4 ms tick, their bursts are ≤28 frames (cannot overflow),
    # and the full re-send passes are idempotent — a dropped tail cannot
    # un-configure an already-armed node.
    BOOT_CONFIG_PACE_S = 0.0005

    # T8 (2026-12-01, the user; TODO/gains_tuning_plan.md): each joint's speed estimate (robot XML <speed_estimate_hz>)
    # BEFORE its gains — a fast current loop on the drive's own estimate oscillates —, and after the config the current
    # gains to BOTH current loops (the config's frame sets the torque axis only). Twice, like the config's passes: no
    # frame is answered; the start-up drive check (DRIVE_CHECKS_TICK) reads them back. The estimate's kind (robot XML
    # <speed_estimate_kind>, parameter 50; 2026-12-03) goes with its Hz.
    for _pass in range(2):
        send_speed_estimates(Motor, range(joint_num), motor_speed_estimate_hz, motor_speed_estimate_kind)
        time.sleep(BOOT_CONFIG_PACE_S)
    _reload_motor_config(num_repeats=2, pace_s=BOOT_CONFIG_PACE_S)
    for _pass in range(2):
        send_current_gains_both_axes(Motor, range(joint_num), motor_KPIQ, motor_KIIQ)
        time.sleep(BOOT_CONFIG_PACE_S)

    def _estimate_text(j):
        """A joint's speed estimate as sent, for the log: 'J5 kind 1 100 Hz', '-' for what is not sent."""
        k, hz = motor_speed_estimate_kind[j], motor_speed_estimate_hz[j]
        return (f"J{j + 1} kind {f'{k:.0f}' if math.isfinite(k) else '-'} "
                f"{f'{hz:.0f} Hz' if math.isfinite(hz) else '- Hz'}")
    log_startup.info("speed estimate sent before the gains: %s (robot XML <speed_estimate_kind> 0 average / 1 PLL / 2 "
                     "direct PLL and <speed_estimate_hz>; '-' = not sent, the drive keeps its own); the current gains "
                     "on both current loops of every joint", ", ".join(_estimate_text(j) for j in range(joint_num)))
    # Every joint brakes when idle (2026-11-15): firmware 110 restores a SAVED brake-or-coast at power-up; RTI asserts
    # brake in RAM here and after each reconnect (send_brake_on_idle's docstring). A separate call, not part of
    # _reload_motor_config, whose tick-50/150/300 use must not change.
    send_brake_on_idle(Motor, range(joint_num))
    # Each joint's setpoint run-on time (robot XML <setpoint_run_on_ms>, the drive's parameter 94; 2026-12-10, the
    # user): a drive keeps it in RAM only and powers up at 0 — its setpoint then stands still between RTI's commands,
    # a staircase its loop follows (a 250 Hz line in the motor current). Twice, like the passes above: no frame is
    # answered; the start-up drive check reads it back. A separate call, as the brake's.
    for _pass in range(2):
        _run_on_sent = send_setpoint_run_on(Motor, range(joint_num), motor_setpoint_run_on_ms)
        time.sleep(BOOT_CONFIG_PACE_S)
    if _run_on_sent:
        log_startup.info("setpoint run-on time sent: %s (robot XML <setpoint_run_on_ms>, the drive's parameter 94; "
                         "'-' = not sent, the drive keeps its own)",
                         ", ".join(f"J{j + 1} {f'{ms:.0f} ms' if math.isfinite(ms) else '-'}"
                                   for j, ms in enumerate(motor_setpoint_run_on_ms)))
    # Each joint drive's own speed limit in torque and PD modes (robot XML <drive_pd_speed_limit>, the drive's
    # parameter 101; 2026-12-26, the user, utility/drive_speed_limit.py): RTI changes it when freedrive starts and
    # ends, so an RTI that stopped in the middle of freedrive left the freedrive value in the drives, and a drive
    # that never had it saved holds none. Twice, like the passes above; the start-up drive check reads it back.
    for _pass in range(2):
        _speed_limits_sent = send_pd_speed_limits(Motor, range(joint_num), _speed_limits["in_force"])
        time.sleep(BOOT_CONFIG_PACE_S)
    if _speed_limits_sent:
        log_startup.info("the drives' own speed limit in torque and PD modes sent: %s ticks/s (robot XML "
                         "<drive_pd_speed_limit>, the drive's parameter 101; '-' = not sent, the drive keeps its "
                         "own)%s",
                         ", ".join(f"J{j + 1} {f'{v:.0f}' if math.isfinite(v) else '-'}"
                                   for j, v in enumerate(_speed_limits["normal"])),
                         ("; in freedrive: " + ", ".join(f"J{j + 1} {_speed_limits['free'][j]:.0f}"
                                                         for j in _speed_limits["joints"])
                          + " (<drive_freedrive_speed_limit>)") if _speed_limits["joints"] else "")
    log_startup.info(f"brake when idle: sent to J1-J{joint_num} (in RAM; firmware before 107 ignores it)")

    # ==========================================================================
    # Preload gripper data (If CAN gripper is active)
    # ==========================================================================
    _reload_gripper_config(num_repeats=2, pace_s=BOOT_CONFIG_PACE_S)

    # ==========================================================================
    # Kt fetch from CAN bus (or fall back to XML values)
    # ==========================================================================
    # _kt_warnings: J{n}:KT_MISMATCH_WARNING for a drive whose Kt is outside <kt_tolerance> (2026-11-15) — passed to
    # the error system every tick below, so the warning shows for the whole run.
    motor_kt, gripper_kt, _kt_warnings = resolve_and_preload_kt(
        _sys, Motor, communication1, joint_num,
        motor_kt, gripper_kt, active_CAN_gripper,
        Motor_Kt_data, shared_data,
    )

    # ==========================================================================
    # The drives' board / calibration ids (2026-11-16, user: "swapping arms and the box detecting them"): the arm is
    # recognised by its boards BEFORE homing (robotics/homing_arms.recognise_boards); a drive replaced or recalibrated
    # = J{n}:DRIVE_CHANGED_WARNING until a homing stores it. Read again at each homing's start (a swapped drive's
    # reconnect asks for them: request_board_ids). The start's warnings for the error pass live in the arm check.
    # ==========================================================================
    _boards, _cals = fetch_board_ids(Motor, communication1, range(joint_num + (1 if active_CAN_gripper else 0)))
    if "start_board_id" in shared_data.rti:      # the dashboard's "a different arm is connected" banner (2026-11-28)
        shared_data.rti["start_board_id"][:joint_num] = [float(int(_boards[j], 16)) if _boards[j] else 0.0
                                                         for j in range(joint_num)]
    _motor_angles = motor_angle.load_store(os.path.join(str(TEMP_DATA_DIR), "motor_angle.json"))    # before the loop
    _arm_check = homing_ctrl.arm_check
    _by_boards = _arm_check.set_boards({j: _boards[j] for j in range(joint_num)},
                                       {j: _cals[j] for j in range(joint_num)})
    _arm_check.set_base_warnings(_kt_warnings)
    _arm_check.boards_provider = lambda: board_ids_of(Motor, range(joint_num))
    log_startup.info("drive boards: " + ", ".join(f"J{j + 1} {_boards[j] or '?'}" for j in range(joint_num))
                     + (f", gripper {_boards[joint_num] or '?'}" if active_CAN_gripper else "")
                     + f" — {_by_boards['text']}")
    for _j, _what, _old, _new in _by_boards["changed"]:
        log_startup.warning(f"J{_j + 1}: its drive's {_what} id changed: {_old} -> {_new} (still this arm: the other "
                            f"drives' boards match) — stored at the next homing; if it homes off its spot, homing asks")

    # The start-up clear (2026-10-05) is sent in the loop at tick BOOT_CLEAR_TICK since 2026-10-13: the drivers keep the
    # watchdog trip the LAST run's end left them (the Kt replies above carry err=1 from every node — before the clear,
    # the gripper latched GRIPPER_ERROR at tick 1 of every start), and with a 100 ms watchdog the set-up below trips
    # them again before tick 1, so a clear sent here would be undone before the loop starts.

    # ==========================================================================
    # Initialize the timer before the loop starts
    # ==========================================================================
    st.prev_time = time.perf_counter()
    st.next_tick_deadline = time.perf_counter()   # absolute pacing (pace_deadline): the first tick is due now + delta_t
    shared_data.rti["loop_tick"][0] = 0
    st.current_mode = RobotMode.BOOTING
    st.pending_mode_request = None
    # The id of the command being handled (its "id" field), and of the command that made the pending mode request
    # (2026-10-15): the activity log's RTI entries caused by a command carry its id, as the executor's do. A mode
    # change RTI makes on its own (start-up done, an error, homing finished) keeps a null id.
    st.command_id = None
    st.pending_mode_request_id = None
    # The command taken this tick when the executor asked for RTI's answer (its "answer" token, 2026-10-25): its id,
    # and the first refusal recorded while it is handled — (code, message), None = accepted. Answered at the end of
    # the tick (_send_answer, after the mode change it may have asked for). None when no answer was asked for.
    st.answer_token = st.answer_id = st.answer_refusal = None
    # Set alongside pending_mode_request by "set_mode:<MODE>:PARKED|FORCE". Only
    # maintenance modes (FLASHING) read these. There is no automatic test for "can
    # this pose survive losing torque", so entry requires an explicit operator
    # assertion; the assertion string is kept only so the log says which was made.
    st.pending_mode_force = False
    st.pending_mode_assertion = ""
    # SOFT_RTI only: the PC's command rate in Hz, used to size the command timeout on entry.
    st.pending_mode_rate_hz = None
    shared_data.robot_mode.set(st.current_mode)
    shared_data.robot_state.set("DISABLED")
    shared_data.homed_state.set("NOT HOMED")
    # Consume any flash marker left by a RUNTIME-DOWN flash. Starting RTI already
    # clears homing (the line above), so the marker has done its job — leaving it on
    # disk would fire on the next FLASHING exit and cost a re-home that nothing
    # earned. Best-effort: a marker we cannot delete is a spurious re-home later,
    # never a missed one.
    try:
        FLASH_PERFORMED_MARKER.unlink(missing_ok=True)
    except OSError:
        pass
    shared_data.error_state.set_json("NONE")
    shared_data.rti["error_active"][0] = 0
    shared_data.rti["safety_violation"][0] = 0
    shared_data.rti["software_estop"][0] = 0
    # RTI-mode telemetry. Written while EITHER RTI contract is active (RTI or SOFT_RTI),
    # and shared
    # memory survives an RTI.py restart — so without this, whatever the last session (or a
    # test harness) left behind would sit in the GUI looking live, forever. Zeroed here so a
    # fresh process always starts from "no PC paired".
    shared_data.rti["rti_substate"][0] = 0
    shared_data.rti["control_success_rate"][0] = 0
    # The telemetry recipe starts from "standard" with RTI (2026-10-24: every process's setup() reset it, so a
    # dashboard restart or a worker respawn switched a PC's recipe back mid-session; setup() now sets it only new).
    shared_data.active_recipe.set("standard")
    shared_data.rti["rti_consecutive_misses"][0] = 0
    shared_data.rti["rti_worst_consecutive_misses"][0] = 0
    shared_data.rti["rti_tx_bytes_per_s"][0] = 0
    shared_data.rti["rti_rx_bytes_per_s"][0] = 0
    shared_data.rti["rti_seq_rx_last"][0] = 0
    shared_data.rti["rti_discard_pct"][0] = 0
    # Self-collision fields (the worker writes them; zero so a stale run never looks live): no hit, no block, heartbeat 0.
    for _k in ("sc_heartbeat", "sc_hit", "sc_pair_a", "sc_pair_b", "sc_min_gap", "jog_session", "sc_ray_session", "sc_ray_free", "sc_ray_done"):
        shared_data.rti[_k][0] = 0
    shared_data.rti["sc_pair_gaps"][:] = np.inf                     # no pair within the margin (0 would mean contact)
    shared_data.rti["jog_dir"][:] = 0.0                             # no jog
    for _k in ("jog_line_start", "jog_line_twist", "jog_line_setup", "sc_line", "sc_line_speed"):
        shared_data.rti[_k][:] = 0.0                                # no Cartesian jog line, no answer for one
    st.startup_selfcheck = 0 # Flag to run startup selfcheck only once at startup
    st.startup_motor_reconfig = 0 # Counts reconfiguration passes (0→1→2→3 = done)

    # ==========================================================================
    # Graceful shutdown — cleanup shared memory on exit / SIGTERM
    # ==========================================================================
    atexit.register(shared_data.cleanup)
    # Every isolated output LOW as RTI ends (review D15, 2026-11-20): registered AFTER shared_data.cleanup, so it runs
    # BEFORE it (atexit is last-in, first-out); the SIGTERM handler below calls it first itself.
    atexit.register(outputs_off_at_exit)

    # 2026-10-06: a stop still hangs now and then until systemd's 90 s SIGKILL (10-03 09:43, 10-06 16:12 — the latter
    # with the two SIGTERMs' handlers NESTED and no "atexit reached"; nothing names where it waits). So the handler
    # arms faulthandler's C-level timer first: still alive SHUTDOWN_WATCHDOG_S later, every thread's Python stack goes
    # to stderr (logs/RTI.out.log) and the process _exits — it fires even if Python is deadlocked. A clean stop takes
    # under a second; a hung one now restarts in ~10 s instead of 90 and says where it hung.
    SHUTDOWN_WATCHDOG_S = 10.0

    def _handle_sigterm(_signum, _frame):
        faulthandler.dump_traceback_later(SHUTDOWN_WATCHDOG_S, exit=True)
        logger.info("SIGTERM received — shutting down gracefully.")
        outputs_off_at_exit()                      # the outputs LOW while shared memory is still there (review D15)
        mark_clean_stop()                          # the recorder: a stop, not a stall or a crash (review I5)
        shared_data.cleanup()
        logger.info("shared memory released — raising SystemExit.")   # breadcrumb (2026-10-03 hang)
        sys.exit(0)

    signal.signal(signal.SIGTERM, _handle_sigterm)
    # 2026-10-03: one service stop hung for 90 s after "SIGTERM received" with nothing logged after it (systemd then
    # SIGKILLed RTI). The breadcrumbs above/below say how far a shutdown got; and `kill -USR1 <pid>` makes a hung RTI
    # write every thread's Python stack to stderr (logs/RTI.out.log) — the standard library's faulthandler, no cost.
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    atexit.register(lambda: logger.info("atexit reached — interpreter shutting down."))

    # ==========================================================================
    # Error tracking state — latched faults, metadata, clear countdown
    # ==========================================================================

    # Holds all errors that have appeared since the last user-requested clear.
    # Errors only leave this set when the user calls "Clear Errors" from the GUI
    # or sends the "clear_errors" ZMQ command.
    st.latched_errors: set = set()
    st.error_metadata: dict = {}       # key → {"timestamp": float, "tick": int, "description": str, "level": str}
    # Homing failures the controller reported this tick, {key: reason} (2026-10-14): handed to the error pass, which
    # latches them as hard errors with the reason as their description; emptied right after.
    st.homing_failures: dict = {}
    st.clear_error_countdown: int = 0  # counts down to 0 each time a clear is requested

    # EXEC control-link watchdog (gui_executor_migration_plan.md Phase 5): trip if
    # command_executor's heartbeat stops advancing while EXEC motion is in flight.
    # Timeout must clear the ~20 ms heartbeat period plus scheduling jitter by a wide
    # margin (a false trip disables a working arm), yet stay well under operator-
    # confusion time. 0.5 s ≈ 25 missed heartbeats = unambiguously dead.
    EXEC_LINK_TIMEOUT_S = 0.5
    _exec_link_watchdog = ExecLinkWatchdog(max(1, int(round(EXEC_LINK_TIMEOUT_S / delta_t))))

    # Rolling p95/p99 loop-timing window (see utility/signal_processing.py
    # update_rolling_percentiles) — preallocated once, mutated in place every tick,
    # so this stays a zero-allocation hot-path structure like everything else here.
    LOOP_STATS_BUFFER_SIZE = 500   # ~2s of history at 250Hz (PAR6), ~5s at 100Hz
    LOOP_STATS_INTERVAL = 50       # recompute p95/p99 every 50 ticks (~10us when it fires)
    # Tick at which the "since start" peaks are auto-wiped a second time, so they
    # describe STEADY STATE rather than boot. Must land after the last boot
    # transient: startup_selfcheck (tick 8) and the multi-shot reconfig at ticks
    # 50/150/300, whose 4 passes x 168 frames are the biggest bursts RTI ever sends.
    # 350 clears tick 300 with ~50 ticks of slack. The discarded peaks are logged
    # once before the wipe, so a pathological boot is still recorded in RTI.log.
    LOOP_STATS_WARMUP_TICKS = 350
    # [0]=worst, [1]=best CAN frame age this tick. Preallocated: the RX loop writes into it every
    # tick, so it must not allocate.
    _can_age_buf = np.zeros(3, dtype=np.float64)        # + [2]: time.time() of the read (telemetry can_read_t)
    # The data replies the CAN read took from each joint this tick, and the warning when a joint's replies miss the
    # read too often (2026-10-12, utility/can_reply_monitor.py). The read in tick k holds the answers to tick k-1's
    # commands (they go out while RTI sleeps), so the monitor is told whether the PREVIOUS tick sent them.
    _can_reply_buf = [0] * joint_num
    can_reply_monitor = CanReplyMonitor(joint_num, delta_t)
    _can_sent_prev = False
    _can_sent_now = False         # option B reads before the first dispatch has set it
    Hall_index = additional_pin2 = Edge_detect = 0   # bound before the loop: _can_read() keeps them across ticks
    _bus_silent = False
    _profile_last = 0.0
    _loop_period_buf = np.zeros(LOOP_STATS_BUFFER_SIZE, dtype=np.float64)
    _loop_exec_buf = np.zeros(LOOP_STATS_BUFFER_SIZE, dtype=np.float64)
    st._loop_stats_buf_pos = 0
    st._loop_stats_buf_count = 0

    # RT loop health monitor. Warmup is derived, not guessed: the peaks are wiped at
    # LOOP_STATS_WARMUP_TICKS, and the rolling window then needs LOOP_STATS_BUFFER_SIZE
    # more ticks to refill with post-boot samples before p99 describes anything real.
    # Arming any earlier would trip on the boot transients the wipe exists to discard.
    _loop_monitor = LoopDegradationMonitor(
        delta_t=delta_t,
        warmup_ticks=LOOP_STATS_WARMUP_TICKS + LOOP_STATS_BUFFER_SIZE,
    )

    # Per-node old_data_warning state from the previous tick — used to detect reconnect edges.
    # Initialized to 0 so the first real stale→fresh transition fires correctly later.
    _prev_old_data_warning = np.zeros(joint_num + 1, dtype=int)
    # Reconnect STORM GUARD (communication/can_message_handlers.handle_motor_reconnect): a recovered node's config
    # reload is pending until served — one node per tick, each at most once per RECONNECT_RELOAD_COOLDOWN_S.
    RECONNECT_RELOAD_COOLDOWN_S = 2.0
    _reconnect_last_tick = np.full(joint_num + 1, -(10 ** 9), dtype=np.int64)
    _reconnect_pending = np.zeros(joint_num + 1, dtype=bool)
    _reconnect_cooldown_ticks = int(round(RECONNECT_RELOAD_COOLDOWN_S / delta_t))
    # What the drives were sent this tick, motor space (NaN = that channel was not sent): how the loop knows the arm is
    # in freedrive, for the drives' own speed limit (utility/drive_speed_limit.freedrive_sent, 2026-12-26)
    _motor_position_sent = shared_data.motor['motor_position_sent']
    _motor_speed_sent = shared_data.motor['motor_speed_sent']

    # ==========================================================================
    # Data recipe setup
    # ==========================================================================
    recipe_mgr = RecipeManager(DATA_RECIPE_DIR)

    # Hoisted out of the RT loop — build once, references are stable.
    # Passed to build_payload() every tick to route motor / motor-temp / motor-volt
    # tags to the right per-node deque dict.
    motor_buffers = {
        "data":        Motor_data,
        "temperature": Motor_temperature_data,
        "voltage":     Motor_voltage_data,
        "errors":      Motor_errors_data,
        "config":      shared_data.motor_config,
    }

    # ==========================================================================
    # Mode dispatch — build TickContext and MODE_HANDLERS once before the loop.
    # TickContext fields point to existing objects (no copies). Only
    # rti_udp_data and current_tick are reassigned per tick.
    # ==========================================================================
    ctx = TickContext(
        Motor=Motor,
        Joint=Joint,
        joint_num=joint_num,
        active_CAN_gripper=active_CAN_gripper,
        shared_data=shared_data,
        robot=robot,
        delta_t=delta_t,
        rti_udp_data=None,
        socket_sender=RTI_socket_sender,
        recipe=None,
        Joint_data=Joint_data,
        Gripper_data=Gripper_data,
        current_tick=0,
        motor_buffers=motor_buffers,
    )

    # The restore of a joint's live limits when one of the three below ends, sent again over a second while IDLE
    # (robotics/limit_restore.py, review D14, 2026-11-20) — one for all three: they never run together.
    limit_restore = RestoreResend(Motor, motor_velocity_limit, motor_Ilim)
    # The Hall sensor check (robotics/hall_check.py, 2026-10-13): the robot XML's <has_hall_sensor> joint, its live
    # limits (stop() restores them; PID apply edits these arrays in place).
    hall_check = HallCheck(Motor, hall_joint_index(cfg['has_hall_sensor'], joint_num), motor_velocity_limit, motor_Ilim,
                           ctx, shared_data.rti, shared_data.joint['joint_position'], log=log_homing.info,
                           restore=limit_restore)
    # One joint freed for hand turning (robotics/free_joint.py, 2026-10-18; the first-run check's S3) — the same live
    # limits as the Hall check; never both at once.
    free_joint = FreeJoint(Motor, joint_num, motor_velocity_limit, motor_Ilim, shared_data.rti, log=log_homing.info,
                           restore=limit_restore)
    # A small powered test move of one joint, homed or not (robotics/joint_test.py, 2026-10-18; the first-run check's
    # stage 3) — the same live limits; never beside the Hall check or a freed joint.
    joint_test = JointTest(Motor, Joint, joint_num, motor_velocity_limit, motor_Ilim, ctx, shared_data.rti, delta_t,
                           q_meas=shared_data.joint['joint_position'],
                           soft_lo=cfg['software_joint_limit_negative'], soft_hi=cfg['software_joint_limit_positive'],
                           log=log_homing.info, motor_data=Motor_data, restore=limit_restore,
                           done=lambda text: log_activity(_rti_activity_logger, "RTI", "info", "JOINT_TEST", message=text))

    # The Cartesian jog's line tracker (robotics/cart_jog_path.py, 2026-12-30): ONE, made here, before the loop. Its
    # forward kinematics are looked up at each call: a gripper swap re-attaches the model on `robot` (the tool point
    # moves with the new gripper). None without the compiled kinematics: the jog handler then refuses a Cartesian
    # jog by name.
    def _jog_fk(q):
        return robot.pinocchio_fkine_and_jacob0(q)

    jog_line_tracker = LineTracker(_jog_fk, joint_num) if hasattr(robot, "pinocchio_fkine_and_jacob0") else None
    log_startup.info("Cartesian jog: %s; 100 %% = %g m/s along a line, %g rad/s turning (robot XML "
                     "<jog_tool_limits>; 0 = refused)",
                     "its line tracker is set up" if jog_line_tracker is not None else
                     "NOT available (no compiled kinematics)",
                     cfg['jog_tool_limits']['speed'], cfg['jog_tool_limits']['turning_speed'])

    MODE_HANDLERS = build_mode_dispatch(
        joint_num=joint_num,
        homing_ctrl=homing_ctrl,
        load_motor_configs_fn=load_motor_configs,
        motor_config={
            'velocity_limit': motor_velocity_limit,
            'Ilim': motor_Ilim,
            'KPP': motor_KPP, 'KP': motor_KP, 'KD': motor_KD,
            'KPIQ': motor_KPIQ, 'KIIQ': motor_KIIQ,
            'KPV': motor_KPV, 'KIV': motor_KIV,
        },
        jog_config={
            'max_vel_rad':   cfg['joint_velocity_limit'],
            'delta_t':       delta_t,
            'limit_neg':     cfg['software_joint_limit_negative'],
            'limit_pos':     cfg['software_joint_limit_positive'],
            # XML defaults from config/system.xml::<jog_defaults>
            'accel_time':    _sys['jog_defaults']['accel_time'],
            # Physical ceiling from the robot XML — jog's accel_time slider is a
            # preference and must not be able to exceed it.
            'accel_limit':   cfg['joint_acceleration_limit'],
            'profile':       _sys['jog_defaults']['profile'],
            'jerk_factor':   _sys['jog_defaults']['jerk_factor'],
            'control_mode':  _sys['jog_defaults']['control_mode'],
            'speed_pct':     _sys['jog_defaults']['speed_pct'],
            # the collision worker's free length along the jog's ray limits the jog (exact stop at the jog margin)
            'self_collision': bool(_sys['self_collision']['enabled']),
            # the Cartesian jog (2026-12-30): RTI's line tracker, and what 100 % of the jog speed means for the
            # tool: the robot XML's <jog_tool_limits> (0 = that kind of Cartesian jog is refused)
            'line_tracker':    jog_line_tracker,
            'tool_speed':      cfg['jog_tool_limits']['speed'],
            'tool_turn_speed': cfg['jog_tool_limits']['turning_speed'],
        },
        motor_dynamics={
            'gear_ratio':      gear_ratio,
            'gear_efficiency': gear_efficiency,
            'motor_kt':        motor_kt,
            'motor_signs':     motor_signs,
        },
        shared_data=shared_data,
        # EXEC's controlled pause / stop (motion/exec_handler.py, 2026-10-13): brake along the planned path with a jerk
        # ramp, smooth or quick (the robot XML's <stop_limits>, 2026-12-11; TODO/smooth_stop_plan.md), the default kind
        # system.xml's <stop_kind>; speed back up at EXEC's own acceleration and jerk.
        exec_limits={
            'smooth_accel': cfg['stop_smooth_acceleration_limit'],
            'smooth_jerk':  cfg['stop_smooth_jerk_limit'],
            'quick_accel':  cfg['stop_quick_acceleration_limit'],
            'quick_jerk':   cfg['stop_quick_jerk_limit'],
            'resume_accel': cfg['exec_acceleration_limit'],
            'resume_jerk':  cfg['exec_jerk_limit'],
            'stop_kind':    _sys['stop_kind'],
            # the continuity check at a batch swap (2026-11-19, review S9): a batch may start one tick's travel away
            'jump_speed':   cfg['joint_velocity_limit'],
        },
    )
    _exec_handler = MODE_HANDLERS[RobotMode.EXEC]     # its error keys (EXEC_DISCONTINUITY) feed the error pass

    # RTI mode handler. Replaces the handle_idle placeholder build_mode_dispatch()
    # installs for RobotMode.RTI. Made here in main(), before the command handlers below, so
    # they can drive its pairing lifecycle (connect_pc / claim_control / ...), which is
    # separate from the enter(ctx)/exit(ctx) hooks dispatch calls on mode transitions.
    rti_handler = RTIModeHandler(
        joint_num=joint_num,
        clock_mode=CLOCK_ROBOT,
        delta_t=delta_t,
        # Phase 2 rate-limiter budgets, from <rti_limits> per joint — RTI's own share of the
        # hardware ceiling in <joint_*_limit>. Separate from EXEC's <exec_limits> so that opening
        # a limit up to tune this limiter does not silently make every queued EXEC move punchier
        # (which is exactly what happened on 2026-08-06).
        # All four are optional in the robot XML at every level: a missing <rti_limits> falls back
        # to the ceiling, and a missing ceiling gets a documented derivation from
        # config/xml_parser/robot.py — so these are never NaN. A NaN would silently disable clamping for
        # that joint, since every comparison against it is False.
        vel_limit=cfg['rti_velocity_limit'],
        accel_limit=cfg['rti_acceleration_limit'],
        jerk_limit=cfg['rti_jerk_limit'],
        torque_rate_limit=cfg['rti_torque_rate_limit'],
        # The soft joint limits. Already loaded and already handed to JogHandler — RTI simply
        # never asked for them, so nothing bounded an RTI command to the workspace.
        limit_neg=cfg['software_joint_limit_negative'],
        limit_pos=cfg['software_joint_limit_positive'],
        # TCP translational speed cap, from <safety><max_tcp_velocity> in the robot XML.
        # 0 (the shipped default) = disabled; joint velocity limits do not bound TCP speed
        # near singularities, which is what this exists for. Runtime: rti_set_tcp_vel_limit.
        tcp_vel_limit=cfg['safety']['max_tcp_velocity'],
        # Operator's ceiling on how far a streaming PC may widen the SOFT_RTI watchdog, from
        # <safety><max_soft_rti_timeout>. Hard RTI ignores it: its 40 ms can only be tightened.
        soft_timeout_ceiling=cfg['safety']['max_soft_rti_timeout'],
        # The controlled stop's limits (2026-12-11, the robot XML's <stop_limits>): a clean stop brakes smooth, an
        # error stop (link lost, a refused command) quick; a joint falls back to the RTI limits where the softer stop
        # would overspeed or pass its soft limit (rti_handler._choose_brake_limits).
        smooth_accel=cfg['stop_smooth_acceleration_limit'],
        smooth_jerk=cfg['stop_smooth_jerk_limit'],
        quick_accel=cfg['stop_quick_acceleration_limit'],
        quick_jerk=cfg['stop_quick_jerk_limit'],
        # RTI policy from <rti_defaults> in config/system.xml — see _parse_rti_defaults.
        # Robot-INDEPENDENT tuning; the per-joint physical limits above come from the robot XML.
        **{k: _sys['rti_defaults'][k] for k in (
            'command_timeout_s', 'stopping_hold_s', 'start_pose_tol_rad',
            'lowpass_cutoff_hz', 'success_window_ticks', 'success_warn', 'success_bad')},
    )
    MODE_HANDLERS[RobotMode.RTI] = rti_handler
    # ONE handler instance for both contracts. Not two: every safety layer the handler owns —
    # soft joint limits, brake-at-limits, the TCP velocity cap, gravity comp, start-pose
    # validation — is then shared by construction rather than by discipline. The contract
    # difference (timeout, generator, transport semantics) is applied by
    # rti_handler.apply_mode_contract() on mode entry, below.
    MODE_HANDLERS[RobotMode.SOFT_RTI] = rti_handler

    # Safety monitor — the independent check on what the arm ACTUALLY does, every tick, every mode
    # (utility/safety_monitor.py; TODO/safety_stack_research.md). Replaces run_safety_checks(), which
    # was never called. Reads FIXED views of the shared-memory arrays, so a tick allocates nothing.
    # Policy from <safety_monitor> in config/system.xml; robot numbers from the robot XML.
    from utility.safety_monitor import SafetyMonitor
    # Safety zones of the active cell (config/cells/<active_cell>.xml, docs/safety_zones.md). A bad cell
    # file STOPS RTI here, loudly: running without the zones the operator configured would silently
    # disarm them. Empty <active_cell> = no zones.
    _GRIPPER_XML = GRIPPERS_DIR / f"{_sys['active_gripper']}.xml"
    try:
        _zone_setup = read_XML2.load_zone_setup(SYSTEM_XML, CELLS_DIR, _GRIPPER_XML)
    except (ValueError, FileNotFoundError) as _e:
        log_safety.critical(f"safety zones: {_e} — fix the cell file (or empty <active_cell>), then restart")
        raise
    # Freedrive joint walls (utility/haptic_walls.py JOINT WALLS): per-joint specs from the robot XML
    # (<freedrive_wall>), resolved against the <haptic_walls> policy and each joint's smallest inertia. The live
    # specs change with set_joint_walls (dashboard Walls tab) and are re-resolved on reload_zones.
    from utility.haptic_walls import (HapticWalls, effective_inertia_range, make_effective_inertia, make_inverse_mass,
                                      resolve_joint_walls)
    # An endstop is what a joint WITHOUT a Hall sensor homes against. J6 (Hall) has none.
    _has_endstop = np.nan_to_num(np.asarray(cfg['has_hall_sensor'], dtype=float), nan=0.0)[:joint_num] < 0.5
    _wall_specs = [dict(s) for s in cfg['freedrive_walls'][:joint_num]]
    # Effective inertia each joint's wall pushes (other joints free), from a Pinocchio DYNAMICS model with its own Data
    # (used by this thread only): the per-tick pose-dependent scale, and its lightest/heaviest pose for the settings.
    _wall_inertia_fn = make_effective_inertia(robot)
    _wall_minv_fn = make_inverse_mass(robot)              # the zone walls' own (one Pinocchio Data per fn)
    _wall_inertia_range = effective_inertia_range(_wall_inertia_fn, cfg['software_joint_limit_negative'],
                                                  cfg['software_joint_limit_positive'])
    _wall_inertia, _wall_inertia_max = _wall_inertia_range if _wall_inertia_range is not None else (None, None)


    def _resolve_walls(haptic):
        return resolve_joint_walls(_wall_specs, haptic, cfg['software_joint_limit_negative'],
                                   cfg['software_joint_limit_positive'], cfg['joint_limit_negative'],
                                   cfg['joint_limit_positive'], _has_endstop, _wall_inertia, _wall_inertia_max)


    def _log_walls(walls, what):
        on = [w for w in walls if w['enabled']]
        log_safety.info(f"freedrive joint walls {what}: " + (", ".join(
            f"J{w['joint'] + 1} {w['at']} {np.degrees(w['lo']):.1f}/{np.degrees(w['hi']):.1f} deg "
            f"{w['f']:.2f} Hz zeta {w['zeta']:.2f} filter {1000 * w['tau']:g} ms ({np.radians(w['k']):.3g}..{np.radians(w['k']) * w['scale_max']:.3g} "
            f"Nm/deg {'by pose' if w.get('adaptive', True) else 'FIXED'}) max {w['tmax']:.2f} Nm "
            f"bt {np.degrees(w['bt']):.0f} deg {w['freedrive']}"
            for w in on) or "OFF"))
        for w in walls:
            if w['note']:
                log_safety.warning(f"J{w['joint'] + 1} freedrive wall: {w['note']}")


    # The external torque WHILE MOVING (2026-10-16, utility/momentum_observer.py): a momentum observer on the dynamics
    # model, minus the measured sliding friction; written to tcp['torque_external'] (and the TCP force from it) each
    # tick after the send. Without the model's terms: the static estimate (measured - gravity), as before.
    from utility.momentum_observer import MomentumObserver
    ext_observer = MomentumObserver(joint_num, friction_coulomb=cfg['friction_coulomb_nm'],
                                    friction_viscous=cfg['friction_viscous_nm_s'], friction_load=cfg['friction_load_per_nm'])
    log_dynamics.info(f"external torque: momentum observer, gain {ext_observer.gain:g}/s, friction "
                      + ext_observer.model.describe() + " Nm"
                      + ("" if getattr(robot, "pinocchio_momentum", None) is not None
                         else " — NO dynamics model: the static estimate (measured - gravity, right only at rest)"))
    st._wall_haptic = _zone_setup['haptic']
    st._joint_walls = _resolve_walls(st._wall_haptic)
    safety_monitor = SafetyMonitor(
        joint_num, delta_t,
        q_meas=shared_data.joint['joint_position'][:joint_num],
        q_cmd=shared_data.joint['joint_position_commanded'][:joint_num],
        v_filt=shared_data.joint['joint_speed_filtered'][:joint_num],
        tcp_v_filt=shared_data.tcp['TCP_speed_filtered'],
        homing_status=shared_data.rti['homing_status'][:joint_num],
        soft_lo=cfg['software_joint_limit_negative'], soft_hi=cfg['software_joint_limit_positive'],
        hard_lo=cfg['joint_limit_negative'], hard_hi=cfg['joint_limit_positive'],
        has_endstop=_has_endstop,
        vel_ceiling=cfg['joint_velocity_limit'],
        tolerance_rad=np.radians(cfg['safety']['joint_limit_tolerance_deg']),
        endstop_tolerance_rad=np.radians(cfg['safety']['endstop_tolerance_deg']),
        tracking_limit_rad=np.radians(np.nan_to_num(np.asarray(cfg['tracking_limit_deg'], dtype=float), nan=0.0)),
        tcp_limit=cfg['safety']['max_tcp_velocity'],
        policy=_sys['safety_monitor'],
        tcp_pose=shared_data.tcp['robot_pose_matrix'],
        zones=_zone_setup['zones'], tool_spheres=_zone_setup['tool_spheres'],
        haptic=_zone_setup['haptic'], joint_walls=st._joint_walls,
        i_meas=shared_data.motor['motor_current'][:joint_num],
        v_cmd=shared_data.joint['joint_speed_commanded'][:joint_num],
        hold_osc_ma=cfg['hold_oscillation_ma'],
        # the collision worker's fields (self_collision_worker.py): SELF_COLLISION is judged on them, never computed here
        sc={"hit": shared_data.rti["sc_hit"], "heartbeat": shared_data.rti["sc_heartbeat"], "pair_a": shared_data.rti["sc_pair_a"],
            "pair_b": shared_data.rti["sc_pair_b"], "gap": shared_data.rti["sc_min_gap"],
            "pair_gaps": shared_data.rti["sc_pair_gaps"]},
        sc_policy=_sys['self_collision'],
        # collision detection (2026-10-16): the observer's estimate against the robot XML's thresholds; the observer
        # itself so the check waits while it (re)starts
        t_ext=shared_data.tcp['torque_external'][:joint_num],
        contact_nm=cfg['contact_torque_nm'], collision_nm=cfg['collision_torque_nm'], ext_observer=ext_observer,
        # the command check (2026-10-27): the acceleration ceilings, and which commanded values the mode computed
        acc_ceiling=cfg['joint_acceleration_limit'], cmd_valid=shared_data.rti['command_valid'],
        # a joint swinging at full current (2026-12-08): against the current limit its drive holds now
        i_limit=shared_data.motor_config['cfg_Ilim'][:joint_num],
        pack_mode=shared_data.rti['motor_pack_mode_sent'],      # PD or PID this tick (2026-12-16)
        # the dashboard's Safety tab (2026-12-13, utility/safety_publish.py): what each check compares, acts at, peaked at
        publish={"value": shared_data.rti['safety_value'], "limit": shared_data.rti['safety_limit'],
                 "peak": shared_data.rti['safety_peak'], "mode": shared_data.rti['safety_mode'],
                 "reset": shared_data.rti['safety_peak_reset']},
    )
    sound.on_q_tune = safety_monitor.mute_hold_osc     # a q tune is no buzzing joint (review C19, 2026-11-22)
    # The supervisor's hang check (review I4, 2026-11-22; supervisor/hang_check.py): rti['process_hung'] [0] how many,
    # [1..6] seconds per program. RTI's own slot (1) is skipped: a stuck RTI runs no error pass, and a running one
    # is not stuck. One float compare per tick; the keys are built only while something is hung. Slot 6, the camera
    # server, since 2026-11-24 (TODO/camera_plan.md D1).
    _hung_flag = shared_data.rti['process_hung']
    _HUNG_KEYS = ((2, "P_EXECUTOR:PROCESS_HUNG_WARNING"), (3, "P_SELF_COLLISION:PROCESS_HUNG_WARNING"),
                  (4, "P_RECORDER:PROCESS_HUNG_WARNING"), (5, "P_DASHBOARD:PROCESS_HUNG_WARNING"),
                  (6, "P_CAMERA:PROCESS_HUNG_WARNING"))

    def _hung_keys():
        if _hung_flag[0] < 0.5:
            return ()
        return tuple(k for i, k in _HUNG_KEYS if _hung_flag[i] > 0.0)
    _COLLISION_MODE_CODE = {"off": 0.0, "warn": 1.0, "stop": 2.0}
    _COLLISION_MODE_NAME = {0: "off", 1: "warn", 2: "stop"}
    shared_data.rti['collision_mode'][0] = _COLLISION_MODE_CODE[
        safety_monitor.collision_mode if safety_monitor.check_collision else "off"]

    def _publish_check_modes():
        """The three switchable checks' modes in force -> shared memory (status(), the dashboard's J5 test panel)."""
        modes = safety_monitor.check_modes()
        shared_data.rti['overspeed_mode'][0] = _COLLISION_MODE_CODE[modes["overspeed"]]
        shared_data.rti['joint_limit_mode'][0] = _COLLISION_MODE_CODE[modes["joint_limit"]]
        shared_data.rti['joint_swing_mode'][0] = _COLLISION_MODE_CODE[modes["joint_swing"]]
    _publish_check_modes()                         # the start state: system.xml <safety_monitor>

    # Haptic zone walls for IDLE gravity-comp freedrive (utility/haptic_walls.py). The TCP Jacobian is not in
    # shared memory, so RTI keeps its own buffer, refreshed every tick by the measurement (with option B: in IDLE by
    # update_tcp_pose before the send, then by update_joint_rest after it).
    tcp_jacobian = np.zeros((6, joint_num))
    haptic_walls = HapticWalls(
        joint_num, delta_t, tcp_pose=shared_data.tcp['robot_pose_matrix'], tcp_twist_raw=shared_data.tcp['TCP_speed'],
        jacobian=tcp_jacobian, policy=_zone_setup['haptic'],
        zones=_zone_setup['zones'], tool_spheres=_zone_setup['tool_spheres'],
        q=shared_data.joint['joint_position'][:joint_num], qd_raw=shared_data.joint['joint_speed'][:joint_num],
        joint_walls=st._joint_walls, inertia_fn=_wall_inertia_fn, minv_fn=_wall_minv_fn)
    ctx.haptic_walls = haptic_walls
    # Friction compensation in freedrive (utility/friction_comp.py): the measured friction / gravity error per joint
    # (robot XML) and the <friction_comp> policy; only acts while the operator switch is ON.
    from utility.friction_comp import FrictionComp
    ctx.friction_comp = FrictionComp(joint_num, cfg['friction_static_nm'], cfg['gravity_error_nm'],
                                     _sys['friction_comp'], friction_sliding=cfg['friction_coulomb_nm'],
                                     friction_load=cfg['friction_load_per_nm'])
    # THE friction model (utility/friction_model.py, 2026-10-17): the friction feedforward on the commanded speed
    # (utility/mode_dispatch._add_friction_ff, behind rti['friction_ff_enabled']) reads it from ctx.
    from utility.friction_model import FrictionModel
    ctx.friction_model = FrictionModel.from_config(cfg, joint_num, ff_fraction=_dff.get("friction_fraction", 1.0))
    log_dynamics.info("friction model (robot XML, api_tests/77): " + ctx.friction_model.describe()
                      + f" Nm; feedforward gives back {ctx.friction_model.ff_fraction:g} of it")
    log_dynamics.info("friction compensation (freedrive, switch OFF at start): " + ", ".join(
        f"J{j + 1} {c:.3f} Nm" for j, c in enumerate(ctx.friction_comp.c)) +
        f" (fraction {ctx.friction_comp.fraction:g} of friction - gravity error; full beyond "
        f"{_sys['friction_comp']['band_dps']:g} deg/s, fading {_sys['friction_comp']['fade_start_dps']:g}-"
        f"{_sys['friction_comp']['fade_end_dps']:g} deg/s)")
    log_safety.info(f"haptic zone walls: {'ON' if haptic_walls.active else 'OFF'} "
                f"(k={haptic_walls.k:.0f} N/m, d={haptic_walls.d:.0f} N.s/m at 0.1 kg"
                f"{' x effective mass / 0.1 kg' if haptic_walls.mass_scaled else ''}, max {haptic_walls.f_max:.0f} N)")
    _log_walls(st._joint_walls, "ON at start-up")

    def _install_walls(suspended):
        """The resolved walls into the walls and the monitor, `suspended`'s (0-based, or None) switched off
        (utility/joint_wall_suspend.py). Cold: start-up of a suspension, its end, a live change, a reload."""
        walls = walls_in_force(st._joint_walls, suspended)
        haptic_walls.set_joint_walls(walls)
        safety_monitor.set_joint_walls(walls)

    # One joint's freedrive wall off for a few seconds (utility/joint_wall_suspend.py, 2026-11-29; the Mastering tab's
    # J6 face reading: J5 pressed onto its homing surface, past its soft limit).
    wall_suspend = WallSuspend(joint_num, _install_walls, shared_data.rti, int(round(WALL_SUSPEND_S / delta_t)),
                               log=log_safety.info)

    # Maintenance policy from <maintenance_defaults> in config/system.xml.

    # IP of the PC currently paired over TCP. drain_rti_udp() filters on it so a
    # stray sender cannot inject setpoints. None until rti_connect arrives, and the
    # UDP read is skipped entirely while unpaired.
    st.rti_pc_ip = None

    # --- SOFT_RTI TCP transport (optional; "udp" is the default and unchanged) ---
    st.rti_transport = "udp"          # set by _handle_rti_connect from the PC's request
    st.rti_tcp_conn = None            # the accepted stream, or None
    rti_tcp_rxbuf = bytearray()    # partial COMMAND frame carried between ticks


    class _TcpStateSender:
        """Adapter so the handler's single state-send line works over TCP unchanged.

        `rti_handler` does `ctx.socket_sender.sendto(payload, addr)` in exactly one place.
        Presenting that same shape here keeps the transport decision OUT of the handler: it
        should not know which transport it is on, and a second code path in there would be a
        second place to forget a fix. Swapping this object into ctx.socket_sender is the whole
        integration.
        """

        __slots__ = ("conn", "out", "failed")

        def __init__(self):
            self.conn = None
            self.out = bytearray()
            self.failed = False

        def sendto(self, data, addr):     # addr is ignored: TCP already knows its peer
            if self.conn is None:
                return
            if not send_rti_tcp(self.conn, self.out, data):
                self.failed = True        # backlog past the cap — the PC has stopped reading

        def reset(self, conn):
            self.conn = conn
            del self.out[:]
            self.failed = False


    rti_tcp_sender = _TcpStateSender()


    def _drop_rti_tcp(why):
        """Close the stream and clear every scrap of its state. One place, so a half-reset
        connection cannot survive into the next session and desynchronise its framing."""
        if st.rti_tcp_conn is not None:
            log_handler.info("TCP stream closed: %s", why)
            try:
                st.rti_tcp_conn.close()
            except OSError:
                pass
        st.rti_tcp_conn = None
        rti_tcp_sender.reset(None)
        del rti_tcp_rxbuf[:]
        # DELIBERATELY still "tcp". An earlier version reset this to "udp", which made a dropped
        # stream UNRECOVERABLE: the accept path is gated on the transport, so the PC could never
        # dial back in without re-issuing rti_connect, and meanwhile the robot was listening on
        # UDP for a PC that was not speaking it. Staying on tcp lets a reconnect be accepted on
        # the next tick. That is safe because the claim does NOT survive: no commands arrive
        # while the stream is down, so the command timeout drops control and the PC has to
        # re-claim — which is the honest sequence after losing the link.

    # ==========================================================================
    # RTI command dispatch — handlers for ZMQ commands (from command_executor,
    # GUI, or Supervisor). Keyed by the first colon-delimited segment of the
    # command string, e.g. "jog_set:2:1:0.5" dispatches on "jog_set". Handlers
    # live here (not a separate module) because they change main()'s own state
    # directly (`nonlocal`; the loop's state lives in main() since the refactor),
    # organized as one lookup table instead of a 130-line inline elif chain.
    # Extracted 2026-07-03 — pure reorganization, identical logic per command,
    # see TODO/exec_mode_implementation_checklist.md for the equivalence notes.
    # ==========================================================================

    # ==========================================================================
    # RTI's answer to a command from the executor (2026-10-25; user: "Every command passed to RTI"). The executor
    # adds an "answer" token and waits (up to 1 s, then RTI_NOT_RUNNING); RTI answers at the end of the tick it took
    # the command in: ok, or the FIRST refusal recorded meanwhile — a handler's (its activity code, or RTI_REFUSED with
    # the reason it logs), a setting rti_handler refused (on_refuse), or the mode change the command asked for
    # (MODE_REJECTED). The dashboard's and the supervisor's own commands carry no token and get no answer.
    # ==========================================================================
    def _answer_refusal(code, message):
        """The command taken this tick is refused: its answer (the first refusal wins). Nothing without a token."""
        if st.answer_token is not None and st.answer_refusal is None:
            st.answer_refusal = (str(code), str(message))

    def _refused(log, fmt, *args, level="warning", code="RTI_REFUSED"):
        """A command refused or ignored by its handler: the log line as before, and the refusal as its answer."""
        getattr(log, level)(fmt, *args)
        _answer_refusal(code, fmt % args if args else fmt)

    def _send_answer():
        """End of the tick: answer the command taken this tick (cold: one tick per command the executor sent)."""
        token, refusal = st.answer_token, st.answer_refusal
        st.answer_token = st.answer_id = st.answer_refusal = None
        answer = ({"answer": token, "status": "ok"} if refusal is None else
                  {"answer": token, "status": "error", "code": refusal[0], "message": refusal[1]})
        try:
            answer_socket.send_json(answer, zmq.NOBLOCK)
        except zmq.Again:
            log_handler.warning("answer to the executor not sent (it is not draining): it will report RTI_NOT_RUNNING")

    def _answer_unknown(cmd_msg):
        _answer_refusal("RTI_REFUSED", f"RTI does not know the command {cmd_msg!r}")

    def _answer_failed(cmd_msg):
        _answer_refusal("INTERNAL", f"RTI's handler for {cmd_msg!r} failed — the command was ignored "
                                    f"(RTI.log has the traceback)")

    def _answer_mode_rejected(current, requested, reason):
        _answer_refusal("MODE_REJECTED", f"{getattr(current, 'value', current)} → "
                                         f"{getattr(requested, 'value', requested)}: {reason}")

    rti_handler.on_refuse = lambda why: _answer_refusal("RTI_REFUSED", why)

    def _handle_enable(cmd_msg, cmd_dict):
        _errors_active = bool(shared_data.rti['error_active'][0])
        _safety_active = bool(shared_data.rti['safety_violation'][0])
        success, reason = request_enable(_errors_active, _safety_active)
        if success and _gripper_apply["failed"]:   # a failed live apply (2026-11-18 review A2)
            success, reason = False, "applying the gripper failed: restart the robot service"
        elif success and _gripper_change["on"]:    # the Change-gripper mode (P1, 2026-11-17)
            success, reason = False, "finish the gripper change first (end_gripper_change)"
        elif success and table_job.active and table_job.writing:
            # Review V3 (2026-12-20): a table is written only with the arm disabled, and the drive takes it in a later
            # step (parameter 102), seconds after the write was accepted — its reported position steps by the table's
            # value then. Enabled meanwhile, the arm would hold or move on a position that is about to jump.
            success, reason = False, (f"an encoder table is being written to J{table_job.node + 1}'s drive: enable "
                                      f"once it has ended (get_encoder_table)")
        _before = shared_data.robot_state.get()
        if success:
            shared_data.robot_state.set("ENABLED")
            if _before != "ENABLED":           # the activity log: the state change, with who asked (2026-10-15)
                log_activity(_rti_activity_logger, "RTI", "info", "STATE_CHANGE", id=st.command_id,
                             message="DISABLED → ENABLED")
        else:
            shared_data.robot_state.set(f"ENABLE_REJECTED:{reason}")
            log_activity(_rti_activity_logger, "RTI", "warning", "ENABLE_REJECTED", id=st.command_id, message=reason)
            _answer_refusal("ENABLE_REJECTED", reason)


    def _handle_disable(cmd_msg, cmd_dict):
        _before = shared_data.robot_state.get()
        shared_data.robot_state.set("DISABLED")
        if _before == "ENABLED":
            log_activity(_rti_activity_logger, "RTI", "info", "STATE_CHANGE", id=st.command_id,
                         message="ENABLED → DISABLED")
        _freeze_gripper("disable")
        sound.silence()                             # a playing tune stops too (the user, 2026-11-22: stop_sound (b))
        st.pending_mode_request = RobotMode.IDLE


    def _handle_gripper_hold(cmd_msg, cmd_dict):
        """gripper_hold — the executor's stop() (2026-10-24): the jaws stop where they are, and a playing tune stops
        (2026-11-22, the user: stop_sound (b))."""
        _freeze_gripper("stop")
        sound.silence()


    def _handle_home(cmd_msg, cmd_dict):
        st.pending_mode_request = RobotMode.HOMING


    def _handle_clear_errors(cmd_msg, cmd_dict):
        # Only what is latched now is wiped after the settle (review C3, 2026-11-20). While an error's brake runs, the
        # clear waits for it (review V2, 2026-12-20): the error pass carries it out once the brake is over and calls
        # _after_clear — before, the settle started here at once and could wipe the latch mid-brake, leaving the robot
        # DISABLED in its old mode without ever reaching ACTIVE_ERROR.
        if not request_clear(st.latched_errors, _error_brake["ticks"] > 0 and st.current_mode == _error_brake["mode"],
                             rearm=True):
            return
        # Review C4 (2026-11-20): in FLASHING (a maintenance mode) the latch is cleared WITHOUT the drives' CAN clear —
        # the bus stays quiet while a drive is flashed; the documented thing to press there must not break the flash.
        quiet = st.current_mode in MAINTENANCE_MODES
        if not quiet:
            send_clear_errors(shared_data, Motor, Motor_errors_data, joint_num, CLEAR_ERROR_SEND_REPEATS,
                              Gripper_data=Gripper_data, active_CAN_gripper=active_CAN_gripper)
        else:
            log_handler.info("clear_errors in %s: the latch only — no CAN clear to the drives (a quiet bus)",
                             st.current_mode)
        st.clear_error_countdown = CLEAR_ERROR_SETTLE_TICKS
        _after_clear(True)

    def _after_clear(rearm):
        """A Clear Errors carried out — RTI's command at once, or the error pass once a brake is over (on_clear). The
        command's clear arms the drives' fault captures again (a drive that rebooted lost it); the dashboard's signal
        alone does not, as before (the dashboard sends the command too)."""
        if rearm and st.current_mode not in MAINTENANCE_MODES and shared_data.rti["loop_tick"][0] > CAPTURE_ARM_TICK:
            drive_capture.rearm(range(joint_num + (1 if active_CAN_gripper else 0)))


    def _handle_gravity_comp(cmd_msg, cmd_dict):
        # Guard added by the 2026-07-03 dispatch-table extraction: the old
        # `elif cmd_msg.startswith("gravity_comp:")` guaranteed a colon before
        # this branch was ever entered. A plain-string dispatch key doesn't, so
        # this checks explicitly instead of indexing straight into parts[1].
        parts = cmd_msg.split(":", 1)
        if len(parts) != 2:
            return
        val = parts[1].strip()
        new_val = 1.0 if val == "1" else 0.0
        if new_val == 0.0:                          # PD has no integral: nothing else would hold the arm's weight
            in_pd = [what for what, on in (("jogs are", shared_data.rti['jog_control_mode'][0] == 1),
                                           ("programs are", shared_data.rti['exec_control_mode'][0] == 1),
                                           ("a PC's position commands are", rti_handler.control_mode == "pd")) if on]
            if in_pd:
                _refused(logger, "gravity_comp: %s set to PD control, which needs it to hold the arm's weight: switch "
                                 "to PID first", in_pd[0])
                return
        old_val = shared_data.rti['gravity_comp_enabled'][0]
        shared_data.rti['gravity_comp_enabled'][0] = new_val
        if new_val != old_val:
            log_activity(_rti_activity_logger, "RTI", "info", "COMPENSATION_CHANGED", id=st.command_id,
                         message=f"gravity comp: {'ON' if new_val else 'OFF'}")


    def _handle_friction_comp(cmd_msg, cmd_dict):
        """friction_comp:1|0 — the operator switch for friction compensation in freedrive (utility/friction_comp.py)."""
        parts = cmd_msg.split(":", 1)        # see _handle_gravity_comp for why this is guarded
        if len(parts) != 2:
            return
        new_val = 1.0 if parts[1].strip() == "1" else 0.0
        old_val = shared_data.rti['friction_comp_enabled'][0]
        shared_data.rti['friction_comp_enabled'][0] = new_val
        if new_val != old_val:
            log_activity(_rti_activity_logger, "RTI", "info", "COMPENSATION_CHANGED", id=st.command_id,
                         message=f"friction comp: {'ON' if new_val else 'OFF'}")
            log_dynamics.info(f"friction compensation {'ON' if new_val else 'OFF'} (freedrive)")


    def _handle_collision_detection(cmd_msg, cmd_dict):
        """collision_detection:<off|warn|stop> — collision detection's reaction until RTI restarts (2026-10-16): a PC
        program that pushes on purpose switches it off, and back. Start state: system.xml <safety_monitor><collision>.
        A switch to a weaker reaction is a WARNING in RTI.log (a protection switched off)."""
        parts = cmd_msg.split(":", 1)        # see _handle_gravity_comp for why this is guarded
        if len(parts) != 2 or parts[1].strip() not in _COLLISION_MODE_CODE:
            _refused(log_safety, f"collision_detection: {cmd_msg!r} is not off | warn | stop — ignored")
            return
        old = _COLLISION_MODE_NAME[int(shared_data.rti['collision_mode'][0])]
        new = safety_monitor.set_collision_mode(parts[1].strip())
        shared_data.rti['collision_mode'][0] = _COLLISION_MODE_CODE[new]
        if new != old:
            log_activity(_rti_activity_logger, "RTI", "info", "COLLISION_DETECTION_CHANGED", id=st.command_id,
                         message=f"collision detection: {old} -> {new}")
        (log_safety.warning if _COLLISION_MODE_CODE[new] < _COLLISION_MODE_CODE[old] else log_safety.info)(
            f"collision detection {old} -> {new}" + ("" if new == parts[1].strip()
                                                     else " (no thresholds or no estimate: nothing to check)"))


    def _handle_safety_check(cmd_msg, cmd_dict):
        """safety_check:<overspeed|joint_limit|joint_swing>:<warn|stop> — one of the safety monitor's checks between its
        stop and a warning only, until RTI restarts (2026-12-10, the user: the dashboard's J5 test panel, pushing J5 by
        hand in the position hold). Start state: system.xml <safety_monitor>. A switch to warn is a WARNING in
        RTI.log (a protection switched off)."""
        parts = cmd_msg.split(":")
        old = safety_monitor.check_modes().get(parts[1].strip()) if len(parts) == 3 else None
        new = safety_monitor.set_check_mode(parts[1].strip(), parts[2].strip()) if len(parts) == 3 else None
        if new is None:
            _refused(log_safety, f"safety_check: {cmd_msg!r} is not safety_check:<overspeed|joint_limit|joint_swing>:"
                                 f"<warn|stop> — ignored")
            return
        check = parts[1].strip()
        _publish_check_modes()
        if new != old:
            log_activity(_rti_activity_logger, "RTI", "info", "SAFETY_CHECK_CHANGED", id=st.command_id,
                         message=f"{check}: {old} -> {new}")
        (log_safety.warning if new != "stop" else log_safety.info)(
            f"safety check {check}: {old} -> {new}" + ("" if new == parts[2].strip()
                                                      else " (this monitor cannot see a swing: nothing to check)"))


    def _dynamics_switch(cmd_msg, key, label):
        """inertia_comp:1|0 / coriolis_comp:1|0 — the operator switches of the inertia and Coriolis feedforward on the
        commanded motion (EXEC, JOG, RTI / SOFT_RTI position and velocity commands; utility/mode_dispatch.py)."""
        parts = cmd_msg.split(":", 1)        # see _handle_gravity_comp for why this is guarded
        if len(parts) != 2:
            return
        new_val = 1.0 if parts[1].strip() == "1" else 0.0
        old_val = shared_data.rti[key][0]
        shared_data.rti[key][0] = new_val
        if new_val != old_val:
            log_activity(_rti_activity_logger, "RTI", "info", "COMPENSATION_CHANGED", id=st.command_id,
                         message=f"{label} comp: {'ON' if new_val else 'OFF'}")
            log_dynamics.info(f"{label} feedforward {'ON' if new_val else 'OFF'}")

    def _handle_inertia_comp(cmd_msg, cmd_dict):
        _dynamics_switch(cmd_msg, 'inertia_comp_enabled', "inertia")

    def _handle_friction_ff(cmd_msg, cmd_dict):
        """friction_ff:1|0 — the friction feedforward on the commanded speed (2026-10-17, utility/friction_model.py) in
        PID control; PD control always has it (2026-12-16)."""
        _dynamics_switch(cmd_msg, 'friction_ff_enabled', "friction (PID control)")

    def _handle_can_read_first(cmd_msg, cmd_dict):
        """can_read_first:1|0 — TODO/can_tx_timing_plan.md option B (2026-10-12; its start state is system.xml
        <can_read_first>, ON by default): the CAN read and the minimal measurement at the START of the tick, and after
        queueing the commands RTI sleeps until its first frame has left (hardware/can_hardware.FirstFrameWait); the rest
        after the send. The waiter's state IS the switch: a socket that cannot open leaves it OFF (the old order)."""
        parts = cmd_msg.split(":", 1)        # see _handle_gravity_comp for why this is guarded
        if len(parts) != 2:
            return
        if not first_frame_wait.set_enabled(parts[1].strip() == "1"):
            _answer_refusal("RTI_REFUSED", "read-first stays off: its socket did not open at RTI's start (RTI.log "
                                           "says why)")

    def _handle_coriolis_comp(cmd_msg, cmd_dict):
        _dynamics_switch(cmd_msg, 'coriolis_comp_enabled', "Coriolis")

    def _handle_hall_check(cmd_msg, cmd_dict):
        """hall_check:1|0 — the Hall sensor check (robotics/hall_check.py, 2026-10-13): the Hall-sensor joint (J6) limp,
        its Hall pin read every tick for the dashboard's I/O tab. Only in IDLE (enabled or not, homed or not); it stops
        itself before any mode change."""
        parts = cmd_msg.split(":", 1)        # see _handle_gravity_comp for why this is guarded
        if len(parts) != 2:
            return
        if parts[1].strip() == "1":
            why = ("a joint is free for hand turning (free_joint) or in a test move — stop that first"
                   if free_joint.active or joint_test.active else
                   hall_check.start(idle=st.current_mode == RobotMode.IDLE,
                                    mode_pending=st.pending_mode_request is not None,
                                    booting=st.startup_motor_reconfig < 3))
            if why:
                log_homing.warning(f"Hall check refused: {why}")
                log_activity(_rti_activity_logger, "RTI", "warning", "HALL_CHECK_REFUSED", id=st.command_id, message=why)
                _answer_refusal("HALL_CHECK_REFUSED", why)
            elif hall_check.active:
                log_activity(_rti_activity_logger, "RTI", "info", "HALL_CHECK", id=st.command_id,
                             message=f"J{hall_check.joint + 1} limp: Hall sensor check ON")
        elif hall_check.active:
            hall_check.stop("stopped by the operator")
            log_activity(_rti_activity_logger, "RTI", "info", "HALL_CHECK", id=st.command_id, message="Hall sensor check OFF")

    def _handle_free_joint(cmd_msg, cmd_dict):
        """free_joint:<n> — one joint limp for hand turning (robotics/free_joint.py, 2026-10-18; the first-run check's
        S3): n = 1..joint_num frees that joint (the same n again renews its 2-minute timeout), 0 holds it again. Only in
        IDLE (enabled or not, homed or not); it stops itself before any mode change."""
        parts = cmd_msg.split(":", 1)        # see _handle_gravity_comp for why this is guarded
        if len(parts) != 2:
            return
        try:
            n = int(parts[1].strip())
        except ValueError:
            return
        if n == 0:
            if free_joint.active:
                was = free_joint.joint + 1
                free_joint.stop("stopped by the operator")
                log_activity(_rti_activity_logger, "RTI", "info", "FREE_JOINT", id=st.command_id,
                             message=f"J{was} held again")
            return
        renewing = free_joint.joint == n - 1
        why = free_joint.start(n - 1, idle=st.current_mode == RobotMode.IDLE,
                               mode_pending=st.pending_mode_request is not None,
                               booting=st.startup_motor_reconfig < 3,
                               hall_check_active=hall_check.active or joint_test.active)
        if why:
            log_homing.warning(f"Free joint refused: {why}")
            log_activity(_rti_activity_logger, "RTI", "warning", "FREE_JOINT_REFUSED", id=st.command_id, message=why)
            _answer_refusal("FREE_JOINT_REFUSED", why)
        elif not renewing:
            log_activity(_rti_activity_logger, "RTI", "info", "FREE_JOINT", id=st.command_id,
                         message=f"J{n} free for hand turning (current limit 0)")

    def _handle_read_params(cmd_msg, cmd_dict):
        """read_params:<node> — read every parameter of drive <node> (0-based: the joints, then the gripper), or of all
        drives with -1 (utility/drive_params.py, 2026-11-16: the dashboard's Drive parameters tab, read_drive_parameters).
        Paced inside the poll slot — the frames per tick stay the same; a new read replaces one running. Any mode."""
        what = cmd_msg.split(":", 1)[1].strip() if ":" in cmd_msg else "-1"
        nodes_all = list(range(joint_num + (1 if active_CAN_gripper else 0)))
        try:
            node = int(what)
        except ValueError:
            node = -2
        if node != -1 and node not in nodes_all:
            _refused(log_handler, "read_params: %r is no drive here (0..%d, or -1 for all)", what, len(nodes_all) - 1)
            return
        param_read.start(nodes_all if node == -1 else [node])
        log_handler.info("reading the parameters of %s (%d requests, paced in the poll slot)",
                     "every drive" if node == -1 else f"node {node}", int(shared_data.rti["drive_params_read"][2]))

    _MAINTENANCE_NO_CAN = ("FLASHING keeps the bus quiet while a drive is flashed: nothing is sent to a drive now — "
                           "leave FLASHING first")

    def _drive_write_refusal(node):
        """Why a drive's parameter may not be written / saved now, or None (2026-11-16: the arm disabled, a drive here;
        review C4, 2026-11-20: never in a maintenance mode — FLASHING's quiet bus)."""
        if st.current_mode in MAINTENANCE_MODES:
            return _MAINTENANCE_NO_CAN
        if shared_data.robot_state.get() == "ENABLED":
            return "disable the arm first: a drive's parameters are written only while the arm is disabled"
        if node not in range(joint_num + (1 if active_CAN_gripper else 0)):
            return f"no drive {node} here"
        if node == joint_num and _gripper_change["on"]:
            # 2026-11-18 review A4: the drive fitted now may not be the one the gripper file describes, and a save
            # stores its whole working config; a save also ends the change's no-loss window for the gripper
            return "the gripper is being changed: end the change first (end_gripper_change)"
        return None

    def _handle_write_param(cmd_msg, cmd_dict):
        """write_param:<node>:<number>:<value> — write one drive-only parameter into the drive's RAM (utility/drive_params
        DRIVE_EDITABLE; 2026-11-16), then read it back. Only with the arm disabled; kept only after save_drive."""
        from utility.drive_params import DRIVE_EDITABLE, JOINTS_ONLY
        parts = cmd_msg.split(":")
        try:
            node, number, value = int(parts[1]), int(parts[2]), int(parts[3])
        except (IndexError, ValueError):
            _refused(log_handler, "write_param: %r is not <node>:<number>:<whole value>", cmd_msg)
            return
        why = _drive_write_refusal(node) or (None if number in DRIVE_EDITABLE else
                                              f"parameter {number} is not one the dashboard writes")
        if not why and number in JOINTS_ONLY and node < joint_num:          # T8 (2026-12-01); 50 since 2026-12-03
            why = (f"RTI sends the joints' parameter {number} from the robot XML: set_pid_gains (speed_est / "
                   "speed_est_kind) changes it, save_drive_parameter_to_xml keeps it")
        if why:
            _refused(log_handler, "write_param refused: %s", why)
            return
        Motor[node].Send_Parameter(number, value)
        param_read.add(node, [number])
        log_handler.info("parameter %d of node %d written: %d (in its RAM; read back now)", number, node, value)

    def _handle_drive_capture(cmd_msg, cmd_dict):
        """drive_capture:<node>:<a>:<b>:<c>:<divider>:<trigger>:<level>:<pretrigger>:<timeout ms>:<request> — ONE
        capture on demand inside drive <node> (utility/drive_capture.py request(); 2026-11-30, loop tuning): three
        signal numbers (a is the trigger's channel), control loops per sample, trigger 1 now / 3 rising / 4 falling
        through <level>, samples kept from before it; given up <timeout ms> + the recording's own time after now.
        Paced in the poll slot like a parameter read; that drive's fault capture is off meanwhile. Any mode but a
        maintenance one; moves nothing."""
        from utility.drive_capture import LENGTH as _CAP_LEN, LOOP_RATES as _CAP_RATES
        parts = cmd_msg.split(":")
        try:
            node, a, b, c, divider, trigger, level, pre, timeout_ms, req = (int(x) for x in parts[1:11])
        except ValueError:
            node = None
        if node is None or len(parts) != 11:
            _refused(log_handler, "drive_capture: %r is not <node>:<a>:<b>:<c>:<divider>:<trigger>:<level>:"
                                  "<pretrigger>:<timeout ms>:<request>", cmd_msg)
            return
        if st.current_mode in MAINTENANCE_MODES:
            _refused(log_handler, "drive_capture refused: %s", _MAINTENANCE_NO_CAN)
            return
        if node not in range(joint_num + (1 if active_CAN_gripper else 0)):
            _refused(log_handler, "drive_capture refused: no drive %d here", node)
            return
        if (not all(0 <= x <= 18 for x in (a, b, c)) or not 1 <= divider <= 65535 or trigger not in (1, 3, 4)
                or not -32768 <= level <= 32767 or not 0 <= pre < _CAP_LEN or not 0 < timeout_ms <= 120000):
            _refused(log_handler, "drive_capture refused: a value is out of range in %r", cmd_msg)
            return
        rate = _CAP_RATES.get(getattr(Motor[node], "product_id", None) or 1, 6250.0)
        ticks = int((timeout_ms / 1000.0 + _CAP_LEN * divider / rate) / delta_t) + 25
        why = drive_capture.request(node, (a, b, c), divider, trigger, level, pre, ticks, req)
        if why:
            _refused(log_handler, "drive_capture refused: %s", why)
            return
        log_handler.info("drive capture on node %d: signals %d / %d / %d, every %d loop(s), trigger %d at %d, %d "
                         "samples before it (request %d)", node, a, b, c, divider, trigger, level, pre, req)

    def _handle_encoder_table(cmd_msg, cmd_dict):
        """encoder_table:write:<node>:<request>:<128 entries, comma separated> — write an encoder table to joint drive
        <node>, read it back and have the drive take it (utility/encoder_table.py TableJob; drive firmware 112;
        2026-12-10). Only with the arm disabled: the joint must stand still, the reported position steps by the table's
        value at that angle. In the drive's RAM until save_drive.
        encoder_table:read:<node>:<request> — read the table in force in drive <node> and whether it is a host's and in
        use. Any mode but a maintenance one; changes nothing.
        Both paced in the poll slot like a parameter read; rti['encoder_table'] / rti['encoder_table_meta'] hold the
        outcome."""
        parts = cmd_msg.split(":")
        try:
            what, node, req = parts[1], int(parts[2]), int(parts[3])
            entries = [int(x) for x in parts[4].split(",")] if what == "write" else None
        except (IndexError, ValueError):
            what = None
        if what not in ("write", "read") or len(parts) != (5 if what == "write" else 4):
            _refused(log_handler, "encoder_table: %r is not write:<node>:<request>:<128 entries> or "
                                  "read:<node>:<request>", cmd_msg[:80])
            return
        if what == "write":
            why = _drive_write_refusal(node)
        elif st.current_mode in MAINTENANCE_MODES:
            why = _MAINTENANCE_NO_CAN
        else:
            why = None if node in range(joint_num + (1 if active_CAN_gripper else 0)) else f"no drive {node} here"
        if not why and what == "write":
            if node >= joint_num:
                why = "an encoder table is written to a joint's drive only"
            elif int(shared_data.motor["SOFTWARE_VERSION"][node]) < encoder_table.MIN_FIRMWARE:
                why = (f"J{node + 1}'s drive runs firmware {int(shared_data.motor['SOFTWARE_VERSION'][node])}: a table "
                       f"is written from firmware {encoder_table.MIN_FIRMWARE}")
            else:
                why = encoder_table.problem(entries)
        why = why or table_job.start(node, req, entries)
        if why:
            _refused(log_handler, "encoder_table %s refused: %s", what, why)
            return
        if what == "write":
            log_handler.info("encoder table of node %d: %d entries, %d to %d units, written and taken paced in the poll "
                             "slot (request %d)", node, len(entries), min(entries), max(entries), req)
        else:
            log_handler.info("encoder table of node %d: reading the table in force (request %d)", node, req)

    def _handle_gripper_change(cmd_msg, cmd_dict):
        """gripper_change:1 | gripper_change:0 — the Change-gripper mode (TODO/live_gripper_swap_plan.md P1, 2026-11-17,
        user: the arm disabled and holding while the gripper is swapped).
        1: in IDLE, the arm disabled — with any tool (P2b, 2026-11-18: also one without a drive, the Flange, to fit a
        gripper with one, and back). With a drive: the jaws go idle (they let go), a calibration stops, the
        gripper's homing is gone (gripper_homed 0); its silence is not latched (can_quiet_until) and its faults are not
        collected (_gripper_errors_active), so unplugging it does not un-home the arm. Meanwhile enabling, the
        gripper's commands and every mode but IDLE / SAFETY_STOP are refused; the reconnect path sends a re-plugged
        gripper its config by itself.
        0: while a fitted drive answers (CAN_gripper_connected) — not needed when the tool kept or applied has none,
        or the active one has none (RTI does not talk to node 6 then: the new drive's tool check and its loss count
        after the grace instead): its faults cleared, then GRIPPER_CHANGE_GRACE_TICKS before its loss and faults count
        again; its fault capture armed again."""
        want = cmd_msg.split(":", 1)[1].strip() if ":" in cmd_msg else ""
        if _gripper_apply["failed"]:
            _refused(log_gripper, "gripper change refused: applying the gripper failed in stage %d — restart the robot "
                                  "service", _gripper_apply["failed"])
            return
        if want == "1":
            if _gripper_change["on"]:
                why = "the gripper is already being changed"
            elif shared_data.robot_state.get() == "ENABLED":
                why = "disable the arm first: the gripper is changed with the arm disabled (its joints still hold)"
            elif st.current_mode != RobotMode.IDLE or st.pending_mode_request is not None:
                why = f"only in IDLE, not {getattr(st.current_mode, 'value', st.current_mode)}"
            else:
                why = None
            if why:
                _refused(log_gripper, "gripper change refused: %s", why)
                return
            if active_CAN_gripper:
                _gripper_fw_state['action'] = 0
                _gripper_fw_state['_idle_repeats'] = GRIPPER_IDLE_PACK_REPEATS
                st._gripper_calibrate_pending = st._gripper_calibrate_running = False
                can_quiet_until[joint_num] = float("inf")
            shared_data.gripper['gripper_homed'][0] = 0
            _gripper_change["on"] = True
            shared_data.rti["gripper_change"][0] = 1.0
            log_gripper.info("changing the gripper: its jaws idle, its silence and faults not counted, the arm keeps "
                             "its homing; enabling refused until the change ends")
            log_activity(_rti_activity_logger, "RTI", "info", "GRIPPER_CHANGE", id=st.command_id,
                         message="the gripper change began")
        elif want == "0" or want.startswith("0:"):
            # gripper_change:0[:<gripper>:<removed 0/1>] (P2a): another gripper's file applied live, and J5 / J6
            # un-homed when the gripper left the flange (its Hall magnet is on the gripper side; user 2026-11-17)
            # the name keeps its case (2026-11-18 review A1): the loop lowercases cmd_msg for the dispatch key, and
            # every gripper file name has capitals — so it is read from the message as sent
            raw = cmd_dict.get("msg", cmd_msg) if isinstance(cmd_dict, dict) else cmd_msg
            raw = raw if isinstance(raw, str) else cmd_msg
            rest = raw.split(":", 1)[1].strip().split(":")[1:] if ":" in raw else []
            name = rest[0] if rest and rest[0] else None
            removed = len(rest) > 1 and rest[1] == "1"
            if not _gripper_change["on"]:
                _refused(log_gripper, "gripper change: not changing the gripper")
                return
            if _gripper_apply["stage"]:
                _refused(log_gripper, "gripper change: a gripper is being applied")
                return
            if name is not None and name != cfg['gripper_name']:
                why = _gripper_apply_check(name, removed)
                if why:
                    _refused(log_gripper, "gripper change refused: %s", why)
                return
            if active_CAN_gripper and not shared_data.rti["CAN_gripper_connected"][0]:
                _refused(log_gripper, "gripper change: the gripper does not answer — plug it in (its drive on CAN "
                                      "node %d)", joint_num)
                return
            _gripper_change_end(removed)
        else:
            _refused(log_gripper, "gripper_change: %r is not gripper_change:1 / gripper_change:0", cmd_msg)

    def _gripper_change_end(removed):
        """The change ends (the gripper answers): its faults cleared, a 1 s grace, its capture armed. The gripper left
        the flange (`removed`): the whole arm is not homed — it homes again, and that homing re-learns
        the joints the gripper moves (J5's stop, J6's magnet) for this gripper without asking (2026-11-18, the user:
        "when changing gripper we just do the full home"; "Re-learn J5+J6 silently")."""
        tick = float(shared_data.rti["loop_tick"][0])
        _gripper_change["on"] = False
        _gripper_change["errors_from"] = tick + GRIPPER_CHANGE_GRACE_TICKS
        shared_data.rti["CAN_node_connection_error"][joint_num] = 0    # the gripper answers (2026-11-18 review A4)
        shared_data.rti["gripper_change"][0] = 0.0
        if active_CAN_gripper:                            # a tool without a drive: no node to clear or watch (P2b)
            for _ in range(CLEAR_ERROR_SEND_REPEATS):
                Motor[joint_num].Send_Clear_Error()
            can_quiet_until[joint_num] = tick + GRIPPER_CHANGE_GRACE_TICKS
            drive_capture.arm([joint_num])
        if removed:
            shared_data.rti["homing_status"][:] = 0
            shared_data.rti["joint_homed"][:] = 0                      # the Joints table too (review A10)
            shared_data.homed_state.set("NOT HOMED")
            # the joints the gripper moves: its Hall joints (J6's magnet) and the ones whose home offset the gripper XML
            # sets (J5's stop) — not every gripper-dependent flag (PAR6's J4 carries one that no gripper sets)
            hall = cfg.get('has_hall_sensor')
            moved = sorted({j for j in range(joint_num) if hall is not None and hall[j] == hall[j] and int(hall[j]) != 0}
                           | set(cfg.get('gripper_home_offset_joints') or ()))
            if homing_ctrl.arm_check is not None and moved:
                homing_ctrl.arm_check.mark_relearn(moved)
            log_gripper.warning("the gripper left the flange: the arm is not homed — home it again; %s re-learned for "
                                "%s on that homing", ", ".join(f"J{j + 1}" for j in moved)
                                or "nothing", cfg['gripper_name'])
        if active_CAN_gripper:
            log_gripper.info("the gripper change ended: the gripper answers; its faults cleared, counted again in "
                             "%.1f s", GRIPPER_CHANGE_GRACE_TICKS * delta_t)
        else:
            log_gripper.info("the gripper change ended: %s has no drive (nothing to answer)", cfg['gripper_name'])
        log_activity(_rti_activity_logger, "RTI", "info", "GRIPPER_CHANGE", id=st.command_id,
                     message=f"the gripper change ended ({cfg['gripper_name']}"
                             + (", the arm to home again" if removed else "") + ")")

    def _gripper_apply_check(name, removed):
        """End with ANOTHER gripper (P2a): parse its file in this tick (~3-4 ms) and check it against the fitted drive;
        None + the apply staged, or why not."""
        import re as _re

        from utility.drive_checks import product_mismatch, tool_name
        from utility.tool_link import tool_link_params_of
        if not _re.fullmatch(r"[A-Za-z0-9_.\-]+", name) or not (GRIPPERS_DIR / f"{name}.xml").is_file():
            return f"no gripper file {name!r} in grippers/"
        try:
            new = read_XML2.load_full_robot_config(str(_sys['robot_xml_path']), grippers_dir=GRIPPERS_DIR,
                                                   active_gripper=name)
            link = tool_link_params_of(GRIPPERS_DIR, name)
        except (OSError, ValueError, KeyError, TypeError, read_XML2.ET.ParseError) as e:
            return f"{name}: its file cannot be read ({e})"
        # P2b (2026-11-18): a tool without a drive is applied too. The fitted drive is checked only when RTI talks to
        # one now (the active tool has a drive) and the new file names one: it must answer, be the file's product and
        # carry its tool ID (or none). From a tool without a drive RTI hears no node 6 yet — the new drive's tool check
        # (_gripper_tool_check, re-armed in stage 3) and its loss after the grace speak instead.
        if _can_flag(new.get('gripper_CAN_gripper')) and active_CAN_gripper:
            if not shared_data.rti["CAN_gripper_connected"][0]:
                return f"{name}'s drive does not answer — plug it in (CAN node {joint_num})"
            why = product_mismatch(new.get('gripper_driver_type'), getattr(Motor[joint_num], "product_id", None))
            if why:
                return f"{name}: {why}"
            tid, drive_id = new.get('gripper_tool_id'), getattr(Motor[joint_num], "tool_id", None)
            if tid is not None and drive_id not in (None, 0) and int(drive_id) != int(tid):
                return (f"the fitted gripper's drive says tool ID {drive_id} ({tool_name(drive_id)}); {name} describes "
                        f"{tid} ({tool_name(tid)})")
        _gripper_apply.update(stage=1, cfg=new, link=link, removed=removed)
        log_gripper.info("applying %s (staged over 3 ticks)", name)
        return None

    def _run_gripper_apply_stage():
        """One stage of applying another gripper, guarded: a stage that raises never reaches the loop — the change stays
        on (enabling refused) and gripper_change becomes 2 (failed: restart the robot service)."""
        stage = _gripper_apply["stage"]
        try:
            _gripper_apply_step()
        except Exception:
            log_gripper.exception("applying the gripper failed in stage %d — the change stays on (enabling refused): "
                                  "restart the robot service", stage)
            _gripper_apply.update(stage=0, cfg=None, link=None, removed=False, failed=stage)
            shared_data.rti["gripper_change"][0] = 2.0          # 2 = the apply failed (the status says so)

    def _gripper_apply_step():
        """One stage a tick of applying another gripper (P2a; TODO/live_gripper_swap_plan.md "P2a design"; P2b: a tool
        with or without a drive — stage 1 switches active_CAN_gripper, so RTI talks to node 6 or stops)."""
        nonlocal gripper_kt, gripper_gear_r, homing_ctrl, name_of_the_gripper, _GRIPPER_CALIBRATE_MIN_TICKS
        nonlocal _payload_model, active_CAN_gripper
        new, stage = _gripper_apply["cfg"], _gripper_apply["stage"]
        if stage == 1:                                     # its settings and the homing controller
            drive = _can_flag(new.get('gripper_CAN_gripper'))
            if drive != active_CAN_gripper:
                active_CAN_gripper = drive
                ctx.active_CAN_gripper = drive
                if not drive:                              # node 6 is no one's now: nothing of it shown or counted
                    _gripper_fw_state['action'] = 0
                    shared_data.rti["CAN_gripper_connected"][0] = 0
                    shared_data.rti["CAN_node_connection_error"][joint_num] = 0
                if drive:
                    drive_capture.watch(joint_num)         # RTI may have started with a tool without a drive
                log_gripper.info("%s: %s", new['gripper_name'],
                                 "a tool with a drive — RTI talks to CAN node %d again" % joint_num if drive else
                                 "a tool without a drive — RTI stops talking to CAN node %d" % joint_num)
            shared_data.rti['gripper_ctrl_mode'][0] = _gripper_ctrl_mode_of(new, drive)
            st.gripper_Ilim, st.gripper_voltage_limit = new['gripper_Ilim'], new['gripper_voltage_limit']
            st.gripper_velocity_limit = new['gripper_velocity_limit']
            st.gripper_KPP, st.gripper_KPV, st.gripper_KIV = new['gripper_KPP'], new['gripper_KPV'], new['gripper_KIV']
            st.gripper_KIIQ, st.gripper_KPIQ = new['gripper_KIIQ'], new['gripper_KPIQ']
            st.gripper_KP, st.gripper_KD = new['gripper_KP'], new['gripper_KD']
            gripper_kt, gripper_gear_r = new['gripper_kt'], new['gripper_gear_r']
            name_of_the_gripper = new['gripper_name']
            _GRIPPER_CALIBRATE_MIN_TICKS = _calibration_wait_ticks(new)
            fresh = HomingController.from_config(new, joint_num)
            fresh.question_timeout_s = homing_ctrl.question_timeout_s           # review D7: the same policy
            fresh.arm_check = homing_ctrl.arm_check
            fresh.arm_check.gripper = new['gripper_name']
            homing_ctrl = fresh
            _hd = MODE_HANDLERS.get(RobotMode.HOMING)
            if _hd is not None:
                _hd._homing_ctrl = fresh
            cfg.clear()
            cfg.update(new)                                # in place: every closure reads cfg at call time
            g = shared_data.gripper
            g['gripper_gear_r'][0] = gripper_gear_r
            g['gripper_homed'][0] = 0
            g['gripper_homed_endstop_ticks'][0] = 0
            g['gripper_ticks_per_meter'][0] = 0
            g['gripper_stroke_m'][0] = float(new.get('gripper_stroke') or 0.0) / 1000.0
            g['gripper_motor_kt'][0] = gripper_kt
            g['gripper_motor_kt_source'][0] = 0          # the XML's until the new drive reports its own
            Motor_Kt_data[joint_num][-1]["Kt"] = gripper_kt
            _gripper_apply["stage"] = 2
        elif stage == 2:                                   # the tool model: link 6 in place, the models rebuilt
            from utility.payload import PayloadModel
            from utility.tool_link import LINK_ATTRS
            link = robot.links[joint_num - 1]
            for attr in LINK_ATTRS:
                setattr(link, attr, _gripper_apply["link"][attr])
            attach_pinocchio(robot)
            robot.__dict__.pop("_rcb_ik_chain", None)
            _payload_model = PayloadModel(robot)
            shared_data.rti["payload_mass"][0] = 0.0
            shared_data.rti["payload_com_x"][0] = shared_data.rti["payload_com_y"][0] = 0.0
            shared_data.rti["payload_com_z"][0] = 0.0
            haptic_walls.set_dynamics(make_effective_inertia(robot), make_inverse_mass(robot))
            _gripper_apply["stage"] = 3
        else:                                              # its config sent, the change ended
            _reload_gripper_config(num_repeats=2)
            _tool_state["state"] = None
            removed = _gripper_apply["removed"]
            _gripper_apply.update(stage=0, cfg=None, link=None, removed=False)
            log_gripper.info("%s applied: its settings, the tool model, the homing set-up; its config sent",
                             cfg['gripper_name'])
            _gripper_change_end(removed)

    def _handle_tool_id(cmd_msg, cmd_dict):
        """tool_id:<n> — store a tool id in the gripper drive (store_gripper_tool_id, 2026-11-17): its parameter 1, then
        the drive's flash save (its whole working config, as save_drive). Only with the arm disabled, a CAN gripper, and
        a drive whose flash keeps a second settings block (its identity flag; else the id is lost at power-off). The
        tool check (_gripper_tool_check) reads it back from the drive's next identity reply."""
        from utility.drive_checks import tool_name
        if st.current_mode in MAINTENANCE_MODES:        # review C4: a parameter write + a flash save — FLASHING's quiet bus
            _refused(log_handler, "tool_id refused: %s", _MAINTENANCE_NO_CAN)
            return
        try:
            tool = int(cmd_msg.split(":", 1)[1])
        except (IndexError, ValueError):
            tool = -1
        node = joint_num
        flags = getattr(Motor[node], "identity_flags", None) if active_CAN_gripper else None
        if not active_CAN_gripper:
            why = "no CAN gripper: its tool id lives in a gripper's drive"
        elif not 0 <= tool <= 255:
            why = f"{cmd_msg!r} is not tool_id:<0-255>"
        else:
            why = _drive_write_refusal(node)
            if why is None and not flags:
                why = "the gripper drive has not reported its identity yet — try again in a few seconds"
            elif why is None and not flags.get("settings_block2"):
                why = ("the gripper drive's flash keeps no second settings block (firmware 109+): the id would be lost "
                       "at power-off")
        if why:
            _refused(log_handler, "tool_id refused: %s", why)
            return
        Motor[node].Send_Tool_ID(tool)
        can_quiet_until[node] = shared_data.rti["loop_tick"][0] + SAVE_QUIET_TICKS
        Motor[node].Send_Save_config()
        log_handler.info("gripper drive: tool id %d (%s) stored, its flash saved (it may not answer for ~1 s)", tool,
                         tool_name(tool))

    def _handle_save_drive(cmd_msg, cmd_dict):
        """save_drive:<node> — the drive stores its WHOLE working config in its flash (one save command: the gains, limits,
        watchdog and brake RTI sent too), 2026-11-16. Only with the arm disabled. It does not answer for up to ~1 s
        while it saves: its loss is not latched for SAVE_QUIET_TICKS (can_quiet_until)."""
        try:
            node = int(cmd_msg.split(":", 1)[1])
        except (IndexError, ValueError):
            node = -1
        why = _drive_write_refusal(node)
        if why:
            _refused(log_handler, "save_drive refused: %s", why)
            return
        can_quiet_until[node] = shared_data.rti["loop_tick"][0] + SAVE_QUIET_TICKS
        Motor[node].Send_Save_config()
        log_handler.info("node %d saves its whole working config to its flash (it may not answer for ~1 s)", node)

    def _handle_sound(cmd_msg, cmd_dict):
        """sound:identify | sound:play:<name> | sound:tune:<hz,ms;...> — play through the motors (utility/sound.py,
        2026-11-17): identify (its switch: <sound><identify>; its chosen tune), a library tune or a program's raw tune
        (<sound><programs>; the raw tune always on d). Refused when its switch is off or the drives do not hold (motors
        off, flashing, starting — _sound_holds), an unknown name, or a malformed / out-of-range tune."""
        from utility.sound import PROGRAMS_AXIS, TUNES, decode, tune_ms
        parts = cmd_msg.split(":", 2)
        what = parts[1] if len(parts) > 1 else ""
        holds = _sound_holds()
        if what == "identify":
            why = sound.request("identify", sound.tune("identify"), holds, _sound_axis())
        elif what == "play":
            name = parts[2] if len(parts) > 2 else ""
            if name not in TUNES:
                _refused(log_handler, "sound: %r is not a tune of the library", name)
                return
            why = sound.request("programs", tune_ms(name), holds, _sound_axis())
        elif what == "tune":
            try:
                events = decode(parts[2] if len(parts) > 2 else "")
            except (ValueError, IndexError) as e:
                _refused(log_handler, "sound: a malformed tune (%s)", e)
                return
            why = sound.request("programs", events, holds, PROGRAMS_AXIS)
        else:
            _refused(log_handler, "sound: %r is not identify / play / tune", what)
            return
        if why:
            _refused(log_handler, "sound refused: %s", why)

    def _handle_sound_set(cmd_msg, cmd_dict):
        """sound_set:<key>=<value>,... — the sound's settings changed (the executor saved them in system.xml first);
        the next tune sends the playing drive its voltage cap and axis."""
        from utility.sound import SETTINGS, SWITCHES, TUNE_SETTINGS, TUNES
        changes = {}
        for item in (cmd_msg.split(":", 1)[1] if ":" in cmd_msg else "").split(","):
            key, _, value = item.partition("=")
            if key not in SETTINGS:
                _refused(log_handler, "sound_set: %r is not a sound setting", key)
                return
            if key in TUNE_SETTINGS:
                if value not in TUNES:
                    _refused(log_handler, "sound_set: %s=%r is not a tune of the library", key, value)
                    return
                changes[key] = value
                continue
            try:
                changes[key] = (value if key == "axis" else int(value) if key in SWITCHES + ("node",)
                                else float(value))
            except ValueError:
                _refused(log_handler, "sound_set: %s=%r", key, value)
                return
        sound.apply(changes)
        log_handler.info("sound settings: %s", sound.settings)

    def _handle_homing_answer(cmd_msg, cmd_dict):
        """homing_answer:accept — the answer to homing's question (2026-11-16, user: "pause and ask";
        robotics/homing/controller.py): a joint homed off where this arm's joint always homes, and homing holds the arm
        until someone answers. accept = this homing's spot becomes the joint's reference and homing goes on; the other
        answer is Stop (the homing ends, not homed). Refused when no question is waiting. ("rehome", re-homing the
        joint where it stood, was removed the same day: it wound J6's cables.)"""
        what = cmd_msg.split(":", 1)[1].strip() if ":" in cmd_msg else ""
        if what != "accept":
            _refused(log_homing, "homing_answer: %r is not an answer (accept, or stop the homing)", what)
            return
        why = (homing_ctrl.accept_answer() if st.current_mode == RobotMode.HOMING
               else "no homing question is waiting (the robot is not homing)")
        if why:
            _refused(log_homing, "homing answer refused: %s", why)

    def _handle_joint_test(cmd_msg, cmd_dict):
        """joint_test:<n>:<amplitude deg>:<speed deg/s>:<current mA> — a small powered test move of joint n and back,
        homed or not (robotics/joint_test.py, 2026-10-18; the first-run check's stage 3); n = 0 stops it. Only in IDLE
        and ENABLED; it stops itself before any mode change, on a disable, and when the joint falls behind."""
        parts = cmd_msg.split(":")
        try:
            n = int(parts[1])
            a, v, c = (float(x) for x in parts[2:5]) if n else (0.0, 0.0, 0.0)
        except (IndexError, ValueError):
            return
        if n == 0:
            if joint_test.active:
                joint_test.stop("stopped by the operator")
            return
        why = joint_test.start(n - 1, a, v, c, idle=st.current_mode == RobotMode.IDLE,
                               enabled=shared_data.robot_state.get() == "ENABLED",
                               mode_pending=st.pending_mode_request is not None,
                               booting=st.startup_motor_reconfig < 3,
                               other_active=hall_check.active or free_joint.active,
                               homed=bool(np.all(shared_data.rti['homing_status'][:joint_num] == 2)))
        if why:
            log_homing.warning(f"Joint test refused: {why}")
            log_activity(_rti_activity_logger, "RTI", "warning", "JOINT_TEST_REFUSED", id=st.command_id, message=why)
            _answer_refusal("JOINT_TEST_REFUSED", why)
        else:
            log_activity(_rti_activity_logger, "RTI", "info", "JOINT_TEST", id=st.command_id,
                         message=f"J{n} test move {a:+.1f} deg at {v:.1f} deg/s, {c:.0f} mA")


    def _handle_set_mode(cmd_msg, cmd_dict):
        parts = cmd_msg.split(":")  # see _handle_gravity_comp for why this is guarded
        if len(parts) < 2:
            return
        if parts[1].strip().upper() == "IDLE" and st.current_mode == RobotMode.EXEC:
            # IDLE while EXEC plays (the client's enter_idle_mode(); the stop's fallback): brake along the planned
            # path first, system.xml's <stop_kind> (2026-12-11; a stop already braking keeps its kind or gets
            # harder); the EXEC handler asks for IDLE itself once the arm is at rest (2026-10-13, user's choice:
            # braked along the path, as industrial arms commonly do — IDLE at speed was freedrive: the arm coasted).
            # A stop itself is exec_stop and stays in EXEC (2026-10-14).
            _exec = MODE_HANDLERS.get(RobotMode.EXEC)
            if _exec is not None:
                _exec.begin_stop()
                return
        st.pending_mode_request = parts[1].strip().upper()
        # Maintenance modes need an EXPLICIT operator assertion — there is no
        # automatic way to know the arm can survive going limp:
        #
        #   set_mode:FLASHING          -> refused, no assertion given
        #   set_mode:FLASHING:PARKED   -> operator moved it to the park pose and confirmed
        #   set_mode:FLASHING:FORCE    -> operator asserts it is supported WITHOUT parking
        #
        # PARKED and FORCE are equivalent to the gate; they are distinguished so the
        # log records which claim was made. Replaces a gravity-torque threshold that
        # could not do this job: PAR6's own standby pose measures 1.80 Nm against a
        # shipped 1.0 Nm limit, so the correct answer failed the check (2026-08-05).
        _assertion = parts[2].strip().upper() if len(parts) > 2 else ""
        st.pending_mode_force = _assertion in ("PARKED", "FORCE")
        st.pending_mode_assertion = _assertion
        # The same third field carries the PC's command rate for SOFT_RTI. Distinguished by the
        # mode, not by the value: FLASHING reads it as an operator assertion, SOFT_RTI as Hz.
        # A rate that will not parse is ignored rather than refused — the mode change is the
        # safety-relevant part, and the timeout simply keeps its previous value.
        st.pending_mode_rate_hz = None
        if st.pending_mode_request == "SOFT_RTI" and _assertion:
            try:
                st.pending_mode_rate_hz = float(_assertion)
            except ValueError:
                log_handler.warning("set_mode:SOFT_RTI rate %r is not a number — timeout "
                               "left unchanged", _assertion)


    def _handle_jog_set(cmd_msg, cmd_dict):
        # A malformed jog or one outside JOG is refused by name (review C20 / F10, 2026-11-22): it was answered "ok"
        # and ignored, and a bad number raised into the command guard.
        parts = cmd_msg.split(":")
        try:
            if len(parts) != 4:
                raise ValueError("needs joint:direction:speed")
            axis, direction, speed = int(parts[1]), int(parts[2]), float(parts[3])
        except ValueError as exc:
            _refused(logger, "jog_set: %s (%r)", exc, cmd_msg)
            return
        if st.current_mode != RobotMode.JOG:
            _refused(logger, "jog_set refused: the robot is in %s, not JOG", st.current_mode)
            return
        _jog = MODE_HANDLERS.get(RobotMode.JOG)
        if _jog is not None:
            _jog.set_jog(axis, direction, speed, cmd_id=st.command_id)


    def _handle_jog_cartesian(cmd_msg, cmd_dict):
        # jog_cartesian:axis:direction:speed:frame (2026-12-30): the TOOL along a straight line or turning about its
        # centre point (robotics/jog.py set_jog_cartesian). Refused by name: malformed, outside JOG, an arm that is
        # not homed (its pose means nothing, and the collision worker walks no line for it), and what the jog
        # handler itself refuses (no line tracker, self-collision checking off, an unknown axis or frame, a top
        # speed of 0). Direction 0 stops, as jog_stop does, homed or not.
        parts = cmd_msg.split(":")
        try:
            if len(parts) != 5:
                raise ValueError("needs axis:direction:speed:frame")
            axis, frame = parts[1].strip().lower(), parts[4].strip().lower()
            direction, speed = int(parts[2]), float(parts[3])
        except ValueError as exc:
            _refused(logger, "jog_cartesian: %s (%r)", exc, cmd_msg)
            return
        if st.current_mode != RobotMode.JOG:
            _refused(logger, "jog_cartesian refused: the robot is in %s, not JOG", st.current_mode)
            return
        if direction != 0 and not all(int(v) == 1 for v in shared_data.rti["joint_homed"][:joint_num]):
            _refused(logger, "jog_cartesian refused: the arm is not homed")
            return
        _jog = MODE_HANDLERS.get(RobotMode.JOG)
        if _jog is not None:
            why = _jog.set_jog_cartesian(axis, direction, speed, frame, cmd_id=st.command_id)
            if why:
                _refused(logger, "jog_cartesian refused: %s", why)


    def _handle_jog_stop(cmd_msg, cmd_dict):
        _jog = MODE_HANDLERS.get(RobotMode.JOG)
        if _jog is not None:
            _jog.stop_jog(cmd_id=st.command_id)


    def _handle_jog_accel(cmd_msg, cmd_dict):
        parts = cmd_msg.split(":")
        try:
            value = float(parts[1]) if len(parts) == 2 else None
        except ValueError:
            value = None
        if value is None:                          # review C20 / F10, 2026-11-22: it raised into the command guard
            _refused(logger, "jog_accel: not one number: %r", cmd_msg)
            return
        _jog = MODE_HANDLERS.get(RobotMode.JOG)
        if _jog is not None:
            _jog.set_accel_time(value)


    def _handle_jog_profile(cmd_msg, cmd_dict):
        parts = cmd_msg.split(":", 1)
        if len(parts) == 2:
            _jog = MODE_HANDLERS.get(RobotMode.JOG)
            if _jog is not None:
                try:
                    _jog.set_profile(parts[1].strip())
                except ValueError as exc:
                    _refused(logger, "jog_profile: %s", exc)


    def _handle_jog_jerk_factor(cmd_msg, cmd_dict):
        parts = cmd_msg.split(":", 1)
        try:
            value = float(parts[1]) if len(parts) == 2 else None
        except ValueError:
            value = None
        if value is None:                          # review C20 / F10, 2026-11-22: it raised into the command guard
            _refused(logger, "jog_jerk_factor: not a number: %r", cmd_msg)
            return
        _jog = MODE_HANDLERS.get(RobotMode.JOG)
        if _jog is not None:
            _jog.set_jerk_factor(value)


    def _handle_jog_control_mode(cmd_msg, cmd_dict):
        parts = cmd_msg.split(":", 1)
        if len(parts) == 2:
            _jog = MODE_HANDLERS.get(RobotMode.JOG)
            if _jog is not None:
                try:
                    _jog.set_control_mode(parts[1].strip())
                except ValueError as exc:
                    _refused(logger, "jog_control_mode: %s", exc)


    def _stop_kind_field(cmd_msg, index):
        """The stop kind in field <index> of a pause / stop command (2026-12-11, TODO/smooth_stop_plan.md D4): None
        when the field is missing or empty (system.xml's <stop_kind>), the text otherwise — "smooth" / "quick" or a
        percent between them ("50", 2026-12-12) — checked by the handler."""
        parts = cmd_msg.split(":")
        if len(parts) <= index:
            return None
        return parts[index].strip().lower() or None

    def _handle_exec_pause(cmd_msg, cmd_dict):
        """exec_pause[:<kind>] — the client's pause(): brake along the planned path, smooth, quick or a percent between
        them (none = system.xml's <stop_kind>), and hold. Another kind is refused and nothing changes."""
        _exec = MODE_HANDLERS.get(RobotMode.EXEC)
        if _exec is not None:
            try:
                _exec.pause(_stop_kind_field(cmd_msg, 1))
            except ValueError as exc:
                _refused(log_exec, "exec_pause: %s", exc)

    def _handle_exec_speed_override(cmd_msg, cmd_dict):
        """exec_speed_override:<percent> — the client's set_speed_override() (2026-12-23, TODO/speed_override_plan.md):
        the rate programs play at from now on, 1 to 100 % of what was planned, ramped along the path while one plays
        (ExecHandler.set_speed_override). Taken in every mode: it is kept for the next program. Anything else is
        refused and nothing changes."""
        _exec = MODE_HANDLERS.get(RobotMode.EXEC)
        if _exec is None:
            return _refused(log_exec, "exec_speed_override: this robot has no EXEC handler")
        parts = cmd_msg.split(":")
        try:
            _exec.set_speed_override(float(parts[1]) / 100.0 if len(parts) > 1 else None)
        except ValueError as exc:
            _refused(log_exec, "exec_speed_override: %s", exc)


    def _handle_exec_resume(cmd_msg, cmd_dict):
        _exec = MODE_HANDLERS.get(RobotMode.EXEC)
        if _exec is not None:
            _exec.resume()


    def _handle_exec_stop(cmd_msg, cmd_dict):
        """exec_stop:<epoch>[:<kind>] — the client's stop() (2026-10-14, user: the arm stays in EXEC, holding): brake
        along the planned path, smooth, quick or a percent between them (no kind = system.xml's <stop_kind>,
        2026-12-11; the percent 2026-12-12), drop the program up to the planner's fence of <epoch>, hold. Not in EXEC
        (the mode changed since the executor looked): IDLE, as a stop always did there. A stop is never refused:
        another kind stops with the default kind, answered RTI_REFUSED (the executor checks the kind first)."""
        parts = cmd_msg.split(":")
        try:
            epoch = int(parts[1])
        except (IndexError, ValueError):
            _refused(log_exec, "exec_stop without a valid epoch: %r", cmd_msg)
            return
        kind = _stop_kind_field(cmd_msg, 2)
        if kind is not None:
            try:
                stop_kind_percent(kind)
            except ValueError as exc:
                _refused(log_exec, "exec_stop: %s — stopped with the default", exc)
                kind = None
        _exec = MODE_HANDLERS.get(RobotMode.EXEC)
        if st.current_mode == RobotMode.EXEC and _exec is not None:
            _exec.begin_stop(epoch, kind)
        else:
            _handle_set_mode("set_mode:IDLE", cmd_dict)


    def _handle_exec_completion_policy(cmd_msg, cmd_dict):
        parts = cmd_msg.split(":", 1)
        if len(parts) != 2:
            return
        _exec = MODE_HANDLERS.get(RobotMode.EXEC)
        if _exec is not None:
            try:
                _exec.set_completion_policy(parts[1].strip())
            except ValueError as exc:
                _refused(log_exec, "exec_completion_policy: %s", exc)


    def _handle_exec_control_mode(cmd_msg, cmd_dict):
        """exec_control_mode:<pid|pd> — how the drives follow programs (ExecHandler.set_control_mode, 2026-12-16)."""
        parts = cmd_msg.split(":", 1)
        _exec = MODE_HANDLERS.get(RobotMode.EXEC)
        if len(parts) == 2 and _exec is not None:
            try:
                _exec.set_control_mode(parts[1].strip())
            except ValueError as exc:
                _refused(log_exec, "exec_control_mode: %s", exc)


    def _handle_gripper_set(cmd_msg, cmd_dict):
        # gripper_set:<position>:<speed>:<current>:<action>
        # position/speed: 0–255, current: mA, action: 0/1.
        # activate is always 1 in firmware mode (forced in send_gripper_commands).
        # A new gripper_set also aborts any in-progress calibration —
        # the user can see when the sweep is done, so an explicit
        # Open/Close/Goto/Stop is the cancel signal.
        parts = cmd_msg.split(":")
        if _gripper_change["on"]:
            _refused(log_gripper, "gripper_set refused: the gripper is being changed (end_gripper_change first)")
            return
        if not active_CAN_gripper:                 # review C20 / F10, 2026-11-22: answered "ok", nothing happened
            _refused(log_gripper, "gripper_set refused: this robot has no CAN gripper")
            return
        try:
            if len(parts) != 5:
                raise ValueError("needs position:speed:current:action")
            # Every field read before any is applied (a bad one left the others applied).
            position, speed, current, action = (int(v) for v in parts[1:5])
        except ValueError as exc:
            _refused(log_gripper, "gripper_set: bad payload %s (%r)", exc, cmd_msg)
            return
        _gripper_fw_state['position'] = position
        _gripper_fw_state['speed'] = speed
        _gripper_fw_state['current'] = current
        _gripper_fw_state['action'] = action
        if st._gripper_calibrate_running or st._gripper_calibrate_pending:
            log_gripper.info("calibrate aborted by gripper_set")
            st._gripper_calibrate_running = False
            st._gripper_calibrate_pending = False


    def _handle_gripper_calibrate(cmd_msg, cmd_dict):
        if _gripper_change["on"]:
            _refused(log_gripper, "gripper_calibrate refused: the gripper is being changed (end_gripper_change first)")
            return
        if active_CAN_gripper:
            st._gripper_calibrate_pending = True
            # No target after the calibration (2026-10-24): the old one was sent again once it ended, so the jaws
            # moved without a command. The firmware ends its calibration idle; empty polls keep it so.
            _gripper_fw_state['action'] = 0
            _gripper_fw_state['_idle_repeats'] = 0


    def _handle_gripper_ctrl_mode(cmd_msg, cmd_dict):
        # 1 = motor mode, 2 = firmware mode
        parts = cmd_msg.split(":", 1)  # see _handle_gravity_comp for why this is guarded
        if _gripper_change["on"]:
            _refused(log_gripper, "gripper_ctrl_mode refused: the gripper is being changed (end_gripper_change first)")
            return
        if len(parts) != 2 or not active_CAN_gripper:
            return
        try:
            _new_mode = int(parts[1].strip())
            if _new_mode in (1, 2):
                shared_data.rti['gripper_ctrl_mode'][0] = _new_mode
                # Stop any pending move when leaving firmware mode so the
                # gripper sits still on the next firmware re-entry.
                if _new_mode == 1:
                    _gripper_fw_state['action'] = 0
        except ValueError as exc:
            _refused(log_gripper, "gripper_ctrl_mode: bad payload %s", exc)


    def _handle_set_pid_gains(cmd_msg, cmd_dict):
        if st.current_mode in MAINTENANCE_MODES:        # review C4: its config reload is CAN frames — FLASHING's quiet bus
            _refused(log_handler, "set_pid_gains refused: %s", _MAINTENANCE_NO_CAN)
            return
        _joint = int(cmd_dict.get("joint", -1))
        if 0 <= _joint < joint_num:
            _iq_before = (float(motor_KPIQ[_joint]), float(motor_KIIQ[_joint]))
            if "KPP"     in cmd_dict: motor_KPP[_joint]            = float(cmd_dict["KPP"])
            if "KPV"     in cmd_dict: motor_KPV[_joint]            = float(cmd_dict["KPV"])
            if "KIV"     in cmd_dict: motor_KIV[_joint]            = float(cmd_dict["KIV"])
            if "KPIQ"    in cmd_dict: motor_KPIQ[_joint]           = float(cmd_dict["KPIQ"])
            if "KIIQ"    in cmd_dict: motor_KIIQ[_joint]           = float(cmd_dict["KIIQ"])
            if "KP"      in cmd_dict: motor_KP[_joint]             = float(cmd_dict["KP"])
            if "KD"      in cmd_dict: motor_KD[_joint]             = float(cmd_dict["KD"])
            if "Ilim"    in cmd_dict: motor_Ilim[_joint]           = float(cmd_dict["Ilim"])
            if "vel_lim" in cmd_dict: motor_velocity_limit[_joint] = float(cmd_dict["vel_lim"])
            if "vlim"    in cmd_dict: motor_voltage_limit[_joint]  = read_XML2.clamp_voltage_limit(
                                                                         cmd_dict["vlim"])
            if "speed_est" in cmd_dict: motor_speed_estimate_hz[_joint] = float(cmd_dict["speed_est"])
            if "speed_est_kind" in cmd_dict: motor_speed_estimate_kind[_joint] = float(cmd_dict["speed_est_kind"])
            # T8: the estimate in force BEFORE the config, in the same tick (a 500 Hz current loop and the estimate it
            # was tuned with arrive together; its Hz and kind — 2026-12-03 —, none when the joint has no estimate). The
            # kind may change with the arm enabled (the user, 2026-12-03): the firmware's switch is bumpless.
            send_speed_estimates(Motor, (_joint,), motor_speed_estimate_hz, motor_speed_estimate_kind)
            _reload_motor_config(num_repeats=2, motor_index=_joint)
            if (float(motor_KPIQ[_joint]), float(motor_KIIQ[_joint])) != _iq_before:
                _send_current_gains_both_axes((_joint,))     # changed current gains go to the d loop too (11 / 12)
        elif _joint == joint_num and active_CAN_gripper:
            if "KPP"     in cmd_dict: st.gripper_KPP            = float(cmd_dict["KPP"])
            if "KPV"     in cmd_dict: st.gripper_KPV            = float(cmd_dict["KPV"])
            if "KIV"     in cmd_dict: st.gripper_KIV            = float(cmd_dict["KIV"])
            if "KPIQ"    in cmd_dict: st.gripper_KPIQ           = float(cmd_dict["KPIQ"])
            if "KIIQ"    in cmd_dict: st.gripper_KIIQ           = float(cmd_dict["KIIQ"])
            if "KP"      in cmd_dict: st.gripper_KP             = float(cmd_dict["KP"])
            if "KD"      in cmd_dict: st.gripper_KD             = float(cmd_dict["KD"])
            if "Ilim"    in cmd_dict: st.gripper_Ilim           = float(cmd_dict["Ilim"])
            if "vel_lim" in cmd_dict: st.gripper_velocity_limit = float(cmd_dict["vel_lim"])
            if "vlim"    in cmd_dict: st.gripper_voltage_limit  = read_XML2.clamp_voltage_limit(
                                                                   cmd_dict["vlim"])
            _reload_gripper_config(num_repeats=2)


    # --- RTI mode (TODO/RTI_mode_plan.md §4d) ---------------------------------
    # These drive the handler's PAIRING lifecycle. They must never call enter()/exit(),
    # which belong to mode dispatch and take a TickContext.

    def _handle_rti_connect(cmd_msg, cmd_dict):
        """rti_connect:<pc_ip>[:<rate_hz>] — pair with a PC and request an RTI mode.

        The PC's IP is the one thing the robot cannot discover for itself (UDP has not
        started yet), so it rides the TCP handshake. State packets go to that IP on
        RTI_PORT_SENDER; commands are only accepted from that IP.

        WITH a rate, this requests RobotMode.SOFT_RTI and sizes the command timeout for that
        rate. Without one, RobotMode.RTI — the hard-real-time contract, unchanged, and the
        default so that every existing caller keeps exactly the behaviour it had.

        The rate is what distinguishes the two contracts because it is the honest
        discriminator: a PC that knows its own command rate is telling you it does not intend
        to close the loop every tick.
        """
        # current_mode is read-only here; the mode CHANGE still goes through the
        # superloop's request_mode_change(), which owns every gate.

        parts = cmd_msg.split(":")      # see _handle_gravity_comp for why this is guarded
        if len(parts) < 2 or not parts[1].strip():
            _refused(log_handler, "rti_connect missing pc_ip")
            return
        pc_ip = parts[1].strip()

        rate_hz = None
        if len(parts) > 2 and parts[2].strip():
            try:
                rate_hz = float(parts[2].strip())
            except ValueError:
                log_handler.warning("rti_connect rate %r is not a number — pairing as hard "
                               "RTI", parts[2])
                rate_hz = None
            else:
                if not np.isfinite(rate_hz) or rate_hz <= 0.0:
                    log_handler.warning("rti_connect rate %r is not a positive finite Hz — "
                                   "pairing as hard RTI", parts[2])
                    rate_hz = None

        # Transport is the OPTIONAL fourth field: rti_connect:<ip>:<rate>:<transport>. Absent
        # or unrecognised means "udp", so every caller that predates this keeps exactly the
        # behaviour it had. TCP is refused for hard RTI on purpose — head-of-line blocking
        # stalls the stream on any loss, which is precisely the contract RTI exists to make.
        want_transport = "udp"
        if len(parts) > 3 and parts[3].strip():
            req = parts[3].strip().lower()
            if req in ("udp", "tcp"):
                want_transport = req
            else:
                log_handler.warning("rti_connect transport %r is not udp/tcp — using udp",
                               parts[3])
        if want_transport == "tcp" and rate_hz is None:
            log_handler.warning("rti_connect: TCP is refused for hard RTI. A lost packet stalls "
                           "every packet behind it, which breaks the one guarantee hard RTI "
                           "makes. Using UDP; give a rate_hz for SOFT_RTI if you want TCP.")
            want_transport = "udp"
        if st.rti_tcp_conn is not None:
            try:
                st.rti_tcp_conn.close()
            except OSError:
                pass
            st.rti_tcp_conn = None
            rti_tcp_sender.reset(None)
            del rti_tcp_rxbuf[:]
        st.rti_transport = want_transport
        log_handler.info("Paired with %s over %s", pc_ip, st.rti_transport.upper())

        st.rti_pc_ip = pc_ip
        rti_handler.reset_safety_switches()      # the user, 2026-10-24: never inherited from an earlier session
        rti_handler.connect_pc((pc_ip, RTI_PORT_SENDER),
                               current_tick=int(shared_data.rti["loop_tick"][0]))
        _want = RobotMode.SOFT_RTI if rate_hz is not None else RobotMode.RTI

        # RE-PAIRING WITHOUT LEAVING THE MODE. The state machine rejects X -> X, correctly, so
        # the mode-change block below never runs and apply_mode_contract() never fires. A PC
        # that re-connects with a DIFFERENT rate would then keep the previous rate's timeout
        # and lose control on its first command gap. Apply the contract here instead: the mode
        # is already right, only the contract needs refreshing.
        if st.current_mode == _want:
            rti_handler.apply_mode_contract(soft=(_want == RobotMode.SOFT_RTI), rate_hz=rate_hz)
            st.pending_mode_rate_hz = None
            return

        st.pending_mode_rate_hz = rate_hz
        st.pending_mode_request = _want


    def _handle_rti_claim(cmd_msg, cmd_dict):
        """rti_claim — PC claims RT control (connected → control_active).

        Rejected while an error is latched: control must not begin before the error is
        explicitly recovered (plan §3 / §15).
        """
        if bool(shared_data.rti['error_active'][0]):
            _refused(log_handler, "rti_claim rejected — error latched, clear errors first")
            return
        # BOTH RTI contracts. Gating on RobotMode.RTI alone would make SOFT_RTI enterable but
        # unusable — the exact "a legal transition is not a reachable one" failure that made
        # FLASHING unreachable on 2026-08-04, arriving from the other direction.
        if st.current_mode not in (RobotMode.RTI, RobotMode.SOFT_RTI):
            _refused(log_handler, "rti_claim rejected — mode is %s, not an RTI mode",
                     getattr(st.current_mode, "value", st.current_mode))
            return
        if rti_handler.sub_state != 'connected':
            _refused(log_handler, "rti_claim rejected — the session is %s; a claim needs a paired PC and no claim "
                     "active", rti_handler.sub_state or "not paired (rti_connect() first)")
            return
        # Seed the rate limiter from the live arm, so its first output ramps from where the
        # robot actually is rather than from 0 rad.
        #
        # Can be REFUSED: with the rate limiter enabled there is no fallback planner, so a
        # missing ruckig or a robot XML without finite limits means control is not granted.
        # The handler logs why. Refusing before anything moves beats moving badly.
        if not rti_handler.claim_control(
                current_tick=int(shared_data.rti["loop_tick"][0]),
                measured_pos=shared_data.joint['joint_position'][:joint_num]):
            _refused(log_handler, "rti_claim rejected — the rate limiter cannot start (RTI.log says why)")


    def _handle_rti_set_rate_limiter(cmd_msg, cmd_dict):
        """rti_set_rate_limiter:<0|1> — accel/jerk/torque-rate clamping on incoming commands."""
        parts = cmd_msg.split(":", 1)
        if len(parts) == 2:
            rti_handler.set_rate_limiter(parts[1].strip() == "1")


    def _handle_rti_set_tcp_vel_limit(cmd_msg, cmd_dict):
        """rti_set_tcp_vel_limit:<m/s> — Cartesian speed cap on RTI commands. 0 disables."""
        parts = cmd_msg.split(":", 1)
        if len(parts) == 2:
            try:
                rti_handler.set_tcp_velocity_limit(float(parts[1].strip()))
            except ValueError:
                _refused(log_handler, "rti_set_tcp_vel_limit: not a number: %r", parts[1])


    def _handle_rti_set_command_timeout(cmd_msg, cmd_dict):
        """rti_set_command_timeout:<seconds> — command watchdog, sized for the PC's rate.

        Needed by every servo-mode option: at 20 Hz the 50 ms gap between two healthy commands
        is longer than the shipped 40 ms dead-link budget. Clamped in the handler.
        """
        parts = cmd_msg.split(":", 1)
        if len(parts) == 2:
            try:
                rti_handler.set_command_timeout(float(parts[1].strip()))
            except ValueError:
                _refused(log_handler, "rti_set_command_timeout: not a number: %r", parts[1])


    def _handle_rti_set_vel_scale(cmd_msg, cmd_dict):
        """rti_set_vel_scale:<fraction> — scale RTI joint velocity limits. 1.0 = the XML values."""
        parts = cmd_msg.split(":", 1)
        if len(parts) == 2:
            try:
                rti_handler.set_vel_scale(float(parts[1].strip()))
            except ValueError:
                _refused(log_handler, "rti_set_vel_scale: not a number: %r", parts[1])


    def _handle_rti_set_min_duration(cmd_msg, cmd_dict):
        """rti_set_min_duration:<multiple> — each plan lasts >= N command intervals. 0 = off.

        A minimum trajectory execution time. Must exceed 1 to have any effect:
        at 1x the plan's deceleration still runs. 1.5 is the suggested starting point.
        """
        parts = cmd_msg.split(":", 1)
        if len(parts) == 2:
            try:
                rti_handler.set_min_duration(float(parts[1].strip()))
            except ValueError:
                _refused(log_handler, "rti_set_min_duration: not a number: %r", parts[1])


    def _handle_reload_zones(cmd_msg, cmd_dict):
        """reload_zones — install the zone setup command_executor parsed and validated (cmd_dict["setup"], the
        JSON form of utility.zones.zones_summary; rebuilt here by config.xml_parser.zone_setup_from_wire).

        Since 2026-10-04 this reads NO file: the parse used to run in the tick (review S4 — file I/O is the
        unbounded part of a tick, the 18 ms LOOP_CRITICAL of 2026-10-03 was a file write). A message without a
        setup (an old sender) is refused and the zones in force stay, as they do for anything malformed.
        """
        wire = cmd_dict.get("setup") if isinstance(cmd_dict, dict) else None
        if not isinstance(wire, dict):
            _refused(log_safety, "reload_zones without a setup (send it through command_executor) — zones unchanged",
                     level="error")
            return
        try:
            setup = read_XML2.zone_setup_from_wire(wire)
        except (ValueError, KeyError, TypeError) as e:
            _refused(log_safety, f"reload_zones refused, zones unchanged: {e}", level="error")
            return
        safety_monitor.set_zones(setup['zones'], setup['tool_spheres'], haptic=setup['haptic'])
        haptic_walls.set_policy(setup['haptic'])
        haptic_walls.set_zones(setup['zones'], setup['tool_spheres'])
        st._wall_haptic = setup['haptic']
        st._joint_walls = _resolve_walls(st._wall_haptic)
        _install_walls(wall_suspend.joint)       # a suspended wall stays off (utility/joint_wall_suspend.py)
        log_safety.info(f"haptic walls reloaded: {'ON' if haptic_walls.active else 'OFF'} "
                    f"(k={haptic_walls.k:.0f} N/m, d={haptic_walls.d:.0f} N.s/m at 0.1 kg"
                    f"{' x effective mass / 0.1 kg' if haptic_walls.mass_scaled else ''}, max {haptic_walls.f_max:.0f} N)")
        _log_walls(st._joint_walls, "reloaded")


    def _handle_set_joint_walls(cmd_msg, cmd_dict):
        """set_joint_walls — the live per-joint freedrive wall specs (dashboard Walls tab, via command_executor,
        which validated them and refuses an unstable one). cmd_dict["specs"]: one wall_spec dict per joint, user
        units. Applied to the walls AND the monitor; every wall re-arms (never pushes on its own). Not saved: the
        robot XML is written only by save_joint_walls, so an RTI restart goes back to the file."""
        specs = cmd_dict.get("specs")
        if not isinstance(specs, list) or len(specs) != joint_num:
            _refused(log_safety, f"set_joint_walls: need {joint_num} specs, got {specs!r:.120}")
            return
        _wall_specs[:] = [read_XML2.wall_spec(s if isinstance(s, dict) else None, f"set_joint_walls J{i + 1}")
                          for i, s in enumerate(specs)]
        st._joint_walls = _resolve_walls(st._wall_haptic)
        _install_walls(wall_suspend.joint)       # a suspended wall stays off (utility/joint_wall_suspend.py)
        _log_walls(st._joint_walls, "set live")

    def _handle_suspend_joint_wall(cmd_msg, cmd_dict):
        """suspend_joint_wall:<n> — joint n's freedrive wall off for utility/joint_wall_suspend.TIMEOUT_S (2026-11-29;
        the Mastering tab's J6 face reading): n = 1..joint_num (the same n again renews it), 0 = back on now. Only in
        IDLE; back on by itself on leaving IDLE."""
        parts = cmd_msg.split(":", 1)        # see _handle_gravity_comp for why this is guarded
        try:
            n = int(parts[1].strip()) if len(parts) == 2 else None
        except ValueError:
            n = None
        if n is None:
            _refused(log_safety, "suspend_joint_wall: %r is no joint number", cmd_msg)
            return
        if n == 0:
            wall_suspend.stop("by the client")
            return
        why = wall_suspend.start(n - 1, st._joint_walls, idle=st.current_mode == RobotMode.IDLE,
                                 mode_pending=st.pending_mode_request is not None)
        if why:
            _refused(log_safety, "suspend_joint_wall refused: %s", why)


    def _handle_apply_home_offsets(cmd_msg, cmd_dict):
        """apply_home_offsets — this arm's saved home offsets applied NOW (2026-11-29, the user: "applied once we press
        save on that mastering tab ... at once in idle"). cmd_dict["offsets"]: one per arm joint (rad), from
        command_executor's apply_mastering (the store, as the next homing takes them). Only in IDLE; every joint whose
        offset changes must be homed and still (robotics/mastering.plan_apply), else nothing changes. Its reference is
        re-set with the latch it homed at (_update_home_reference(joint, master_position, offset) — what the next
        homing sets if it latches there): its angle shifts by the difference. Walls re-armed (the angles moved)."""
        offsets = cmd_dict.get("offsets") if isinstance(cmd_dict, dict) else None
        if not (isinstance(offsets, list) and len(offsets) == joint_num
                and all(isinstance(v, (int, float)) and math.isfinite(v) for v in offsets)):
            _refused(log_homing, "apply_home_offsets: need %d finite offsets, got %.120r", joint_num, offsets)
            return
        if st.current_mode != RobotMode.IDLE or st.pending_mode_request is not None:
            _refused(log_homing, "apply_home_offsets refused: only in IDLE — used from the next homing")
            return
        used = shared_data.rti["home_offset_used"]
        changed, why = plan_mastering_apply(offsets, used[:joint_num], cfg['home_offset'][:joint_num],
                                            [int(v) == 1 for v in shared_data.rti["joint_homed"][:joint_num]],
                                            shared_data.joint['joint_speed'][:joint_num])
        if why:
            _refused(log_homing, "apply_home_offsets refused: %s — nothing changed", why)
            return
        for j in changed:
            before = float(used[j])
            _update_home_reference(Joint[j], Joint[j].master_position, float(offsets[j]))
            used[j] = float(offsets[j])
            log_homing.info("J%d home offset applied now: %.4f -> %.4f rad (%+.3f deg; the latch it homed at kept, "
                            "its angle shifted by that)", j + 1, before, float(offsets[j]),
                            math.degrees(float(offsets[j]) - before))
        if changed:
            _install_walls(wall_suspend.joint)       # the angles moved: every wall re-armed (never pushes on its own)

    def _handle_reload_recipes(cmd_msg, cmd_dict):
        """reload_recipes — install the recipes from the file TEXTS command_executor read (cmd_dict["recipes"],
        {file name: xml}); RecipeManager.reload_from_texts parses them from memory (2026-10-04: this used to set a
        shared-memory signal and the tick then scanned data_recipe/ — file I/O in the loop, review S4). Without
        this, installing a recipe meant restarting RTI.py, which clears homing. ONE path: the GUI's button goes
        through the executor like every other command.
        """
        texts = cmd_dict.get("recipes") if isinstance(cmd_dict, dict) else None
        if not isinstance(texts, dict):
            _refused(log_recipe, "reload_recipes without the files' text (send it through command_executor) — recipes "
                     "unchanged", level="error")
            return
        recipe_mgr.reload_from_texts(texts)
        log_recipe.info(f"recipes reloaded from {len(texts)} file(s) sent by command_executor")


    def _handle_reload_filters(cmd_msg, cmd_dict):
        """reload_filters — rebuild the signal filter banks from the spec table command_executor parsed out of
        config/filters.xml (cmd_dict["config"], utility/filter_config.parse_filter_config's dict): no file is read
        here (2026-10-04; the tick used to parse the file on a shared-memory signal). Rebuilding resets each
        filter's state, so expect a brief (~one filter window) transient. An invalid table is refused and the
        banks in force stay.
        """
        config = cmd_dict.get("config") if isinstance(cmd_dict, dict) else None
        if not isinstance(config, dict):
            _refused(log_filters, "reload_filters without a spec table (send it through command_executor) — filters "
                     "unchanged", level="error")
            return
        try:
            banks = build_filter_banks(config, joint_num, delta_t)
        except (ValueError, KeyError, TypeError) as e:
            _refused(log_filters, f"reload refused, filters unchanged: {e}", level="error")
            return
        st.filter_banks = banks
        log_filters.info("hot-reloaded from the table command_executor parsed (config/filters.xml)")


    def _handle_set_payload(cmd_msg, cmd_dict):
        """set_payload — the part the gripper holds: {"mass": kg, "com": [x, y, z] m in the tool frame}
        (utility/payload.py, 2026-10-04). Combined with the gripper's body, the dynamics models rebuilt (~1 ms,
        no file I/O — a cold path, one late tick at most) and swapped in: gravity feedforward in every mode, the
        walls' effective inertia and inverse mass. Bounds: the robot XML's <max_payload_kg>, |COM| <= 0.5 m.
        """
        ok, msg = apply_payload_command(cmd_dict, _payload_model, haptic_walls, shared_data.rti, cfg['safety']['max_payload_kg'])
        if ok:
            log_dynamics.info(f"payload: {msg}")
            log_activity(_rti_activity_logger, "RTI", "info", "PAYLOAD_CHANGED", id=st.command_id, message=msg)
        else:
            _refused(log_dynamics, f"payload: set_payload refused: {msg}")


    def _handle_set_log_level(cmd_msg, cmd_dict):
        """set_log_level:<name>:<LEVEL> — one logger's level in THIS process (the executor set its own and forwarded
        it; utility/logger_setup.apply_log_level). Cold; not persisted."""
        parts = cmd_msg.split(":", 2)
        ok, text = apply_log_level(parts[1] if len(parts) > 1 else "", parts[2] if len(parts) > 2 else "")
        if ok:
            logger.info(f"log level: {text}")
        else:
            _refused(logger, f"log level: {text}")


    def _handle_rti_set_state_rate(cmd_msg, cmd_dict):
        """rti_set_state_rate:<hz> — how often to unicast the recipe payload. 0 = every tick.

        The state stream runs at the full loop rate regardless of the PC's command rate, so a
        5 Hz session still gets 250 packets/s. Matters most on the TCP transport, where state is
        20-40x the command traffic and is the direction that builds backpressure.
        """
        parts = cmd_msg.split(":", 1)
        if len(parts) == 2:
            try:
                rti_handler.set_state_rate(float(parts[1].strip()))
            except ValueError:
                _refused(log_handler, "rti_set_state_rate: not a number: %r", parts[1])


    def _handle_rti_set_pace(cmd_msg, cmd_dict):
        """rti_set_pace:<factor> — cap the generator at factor x the measured target speed.

        Self-tuning alternative to rti_set_vel_scale: the robot derives the cap from how fast
        the target is actually moving, so the operator need not know their travel speed.
        0 disables (the default).
        """
        parts = cmd_msg.split(":", 1)
        if len(parts) == 2:
            try:
                rti_handler.set_pace(float(parts[1].strip()))
            except ValueError:
                _refused(log_handler, "rti_set_pace: not a number: %r", parts[1])


    def _handle_rti_set_servo_generator(cmd_msg, cmd_dict):
        """rti_set_servo_generator:<name>[:<gain>[:<lookahead>]] — pick the position generator.

        "ruckig" (default, point-to-point planner) or "tracker" (servo-style tracking law for
        low-rate streams). Gain/lookahead are optional and only meaningful for the tracker;
        empty strings mean "leave it alone", so the name can be changed without retuning.
        """
        parts = cmd_msg.split(":")
        if len(parts) < 2:
            return
        gain = lookahead = self_lookahead = None
        try:
            if len(parts) > 2 and parts[2].strip():
                gain = float(parts[2].strip())
            if len(parts) > 3 and parts[3].strip():
                lookahead = float(parts[3].strip())
            if len(parts) > 4 and parts[4].strip():
                self_lookahead = float(parts[4].strip())
        except ValueError:
            _refused(log_handler, "rti_set_servo_generator: bad numeric payload: %r", cmd_msg)
            return
        rti_handler.set_servo_generator(parts[1].strip(), gain=gain, lookahead=lookahead,
                                        self_lookahead=self_lookahead)


    def _handle_rti_set_dynamics_ff(cmd_msg, cmd_dict):
        """rti_set_dynamics_ff:<off|stream> — inertia / Coriolis feedforward source for RTI / SOFT_RTI position
        streams (every RTI entry starts with motion/rti_handler.DYNAMICS_FF_DEFAULT, "stream", 2026-10-11)."""
        parts = cmd_msg.split(":", 1)
        if len(parts) == 2:
            rti_handler.set_dynamics_ff_source(parts[1].strip())


    def _handle_rti_set_control_mode(cmd_msg, cmd_dict):
        """rti_set_control_mode:<pid|pd> — how the drives follow the PC's position commands (2026-12-16)."""
        parts = cmd_msg.split(":", 1)
        if len(parts) == 2:
            rti_handler.set_control_mode(parts[1], gravity_on=bool(shared_data.rti['gravity_comp_enabled'][0]))


    def _handle_rti_set_gravity_comp(cmd_msg, cmd_dict):
        """rti_set_gravity_comp:<0|1> — gravity feedforward on RTI commands (default ON)."""
        parts = cmd_msg.split(":", 1)
        if len(parts) == 2:
            rti_handler.set_gravity_comp(parts[1].strip() == "1")


    def _handle_set_recipe(cmd_msg, cmd_dict):
        """set_recipe:<name> — choose which telemetry recipe the state stream carries.

        The recipe system exists so the controlling PC can decide what state it receives, but
        until 2026-08-07 only the GUI could set `active_recipe` — so the one process that most
        needs it could not. A remote PC had no way to ask for `diagnostics` (the recipe carrying
        rti_ok / rti_miss), which is the ONLY route to robot-side link quality over the network,
        since success rate and miss counters live in shared memory a remote host cannot read.

        Validated against the recipes actually on disk. An unknown name is REFUSED and logged
        rather than set: RecipeManager.get() silently falls back to a minimal recipe for an
        unknown name, so accepting a typo here would quietly strip the operator's telemetry down
        and look like the robot had stopped reporting.
        """
        parts = cmd_msg.split(":", 1)
        if len(parts) != 2:
            return
        name = parts[1].strip()
        known = recipe_mgr.names          # a @property, NOT a method — calling it raised
                                          # TypeError and killed the RT loop (see below)
        if name not in known:
            _refused(log_recipe, "set_recipe refused: %r is not a known recipe. Available: %s", name, ", ".join(known))
            return
        shared_data.active_recipe.set(name)
        log_recipe.info("Active recipe -> %s", name)


    def _handle_set_telemetry_format(cmd_msg, cmd_dict):
        """set_telemetry_format:<text|binary> — the format of every packet RTI sends (2026-11-26): the paired PC's, the
        UDP telemetry's and the recorder link's. Takes effect on the next tick; the status shows it."""
        parts = cmd_msg.split(":", 1)
        fmt = parts[1].strip().lower() if len(parts) == 2 else ""
        if fmt not in ("text", "binary"):
            _refused(log_recipe, "set_telemetry_format refused: %r is not text / binary", fmt)
            return
        st.telemetry_binary = fmt == "binary"
        binary_packer.recipe = None                   # the binary packet's map is rebuilt on its next tick
        _publish_telemetry_status()
        log_recipe.info("telemetry format -> %s", fmt)

    def _handle_set_telemetry_destination(cmd_msg, cmd_dict):
        """set_telemetry_destination:<IPv4 address|broadcast> — where the UDP telemetry goes (2026-11-26); system.xml's
        <telemetry destination> is the start value. A name is refused: RTI never resolves names in its tick."""
        parts = cmd_msg.split(":", 1)
        try:
            dest = parse_telemetry_destination(parts[1] if len(parts) == 2 else "")
        except ValueError as e:
            _refused(log_recipe, "set_telemetry_destination refused: %s", e)
            return
        st.telemetry_dest = (dest, TELEMETRY_PORT)
        _publish_telemetry_status()
        log_recipe.info("telemetry destination -> %s:%d", dest, TELEMETRY_PORT)

    def _handle_rti_set_start_pose_check(cmd_msg, cmd_dict):
        """rti_set_start_pose_check:<0|1> — validate the first setpoint after rti_claim."""
        parts = cmd_msg.split(":", 1)
        if len(parts) == 2:
            rti_handler.set_start_pose_check(parts[1].strip() == "1")


    def _handle_rti_set_lowpass(cmd_msg, cmd_dict):
        """rti_set_lowpass:<cutoff_hz> — command low-pass cutoff; 0 disables. Default OFF."""
        parts = cmd_msg.split(":", 1)
        if len(parts) != 2:
            return
        try:
            rti_handler.set_lowpass_filter(float(parts[1].strip()))
        except ValueError as exc:
            _refused(log_handler, "rti_set_lowpass: bad payload %s", exc)


    def _handle_rti_release(cmd_msg, cmd_dict):
        """rti_release — TCP fallback for a CLEAN stop.

        The primary path is UDP CMD_STOP inside the command packet; this exists for when
        the PC's UDP sender is already dead. If neither arrives the timeout covers it.
        """
        if not rti_handler.request_release():
            _refused(log_handler, "rti_release ignored — no claim is active (the session is %s)",
                     rti_handler.sub_state or "not paired")


    def _handle_rti_disconnect(cmd_msg, cmd_dict):
        """rti_disconnect — drop the pairing and return to IDLE."""

        rti_handler.disconnect()
        st.rti_pc_ip = None
        _drop_rti_tcp("unpaired")
        st.pending_mode_request = RobotMode.IDLE
        # Blank the telemetry as we unpair. step() is what normally publishes it, and step()
        # stops running the moment we leave RTI mode — so without this the GUI would keep
        # showing the finished session's success rate and miss counts as if they were live.
        shared_data.rti["rti_substate"][0] = 0
        shared_data.rti["control_success_rate"][0] = 0
        shared_data.rti["rti_consecutive_misses"][0] = 0
        shared_data.rti["rti_worst_consecutive_misses"][0] = 0
        shared_data.rti["rti_tx_bytes_per_s"][0] = 0
        shared_data.rti["rti_rx_bytes_per_s"][0] = 0
        shared_data.rti["rti_seq_rx_last"][0] = 0
        shared_data.rti["rti_discard_pct"][0] = 0


    def _rti_command_key(cmd_msg):
        """First colon-delimited segment — e.g. 'jog_set:2:1:0.5' -> 'jog_set'."""
        return cmd_msg.split(":", 1)[0]


    RTI_COMMAND_HANDLERS = {
        "enable":            _handle_enable,
        "disable":           _handle_disable,
        "home":              _handle_home,
        "clear_errors":      _handle_clear_errors,
        "gravity_comp":      _handle_gravity_comp,
        "friction_comp":     _handle_friction_comp,
        "collision_detection": _handle_collision_detection,
        "safety_check":      _handle_safety_check,
        "inertia_comp":      _handle_inertia_comp,
        "friction_ff":       _handle_friction_ff,
        "can_read_first":    _handle_can_read_first,
        "hall_check":        _handle_hall_check,
        "free_joint":        _handle_free_joint,
        "suspend_joint_wall": _handle_suspend_joint_wall,   # utility/joint_wall_suspend.py (2026-11-29)
        "apply_home_offsets": _handle_apply_home_offsets,   # the Mastering tab's Save, at once in IDLE (2026-11-29)
        "joint_test":        _handle_joint_test,
        "homing_answer":     _handle_homing_answer,
        "read_params":       _handle_read_params,
        "sound":             _handle_sound,
        "sound_set":         _handle_sound_set,
        "write_param":       _handle_write_param,
        "drive_capture":     _handle_drive_capture,          # one capture on demand (2026-11-30, loop tuning)
        "encoder_table":     _handle_encoder_table,          # a joint drive's encoder table (2026-12-10, firmware 112)
        "save_drive":        _handle_save_drive,
        "tool_id":           _handle_tool_id,
        "gripper_change":    _handle_gripper_change,
        "coriolis_comp":     _handle_coriolis_comp,
        "set_mode":          _handle_set_mode,
        "jog_set":           _handle_jog_set,
        "jog_cartesian":     _handle_jog_cartesian,          # the tool along a line / turning (2026-12-30)
        "jog_stop":          _handle_jog_stop,
        "jog_accel":         _handle_jog_accel,
        "jog_profile":       _handle_jog_profile,
        "jog_jerk_factor":   _handle_jog_jerk_factor,
        "jog_control_mode":  _handle_jog_control_mode,
        "exec_pause":        _handle_exec_pause,
        "exec_resume":       _handle_exec_resume,
        "exec_speed_override": _handle_exec_speed_override,
        "exec_stop":         _handle_exec_stop,
        "exec_completion_policy": _handle_exec_completion_policy,
        "exec_control_mode": _handle_exec_control_mode,
        "gripper_set":       _handle_gripper_set,
        "gripper_hold":      _handle_gripper_hold,
        "gripper_calibrate": _handle_gripper_calibrate,
        "gripper_ctrl_mode": _handle_gripper_ctrl_mode,
        "set_pid_gains":     _handle_set_pid_gains,
        "rti_connect":       _handle_rti_connect,
        "rti_claim":         _handle_rti_claim,
        "rti_release":       _handle_rti_release,
        "rti_disconnect":    _handle_rti_disconnect,
        "rti_set_rate_limiter":     _handle_rti_set_rate_limiter,
        "rti_set_gravity_comp":     _handle_rti_set_gravity_comp,
        "rti_set_control_mode":     _handle_rti_set_control_mode,
        "rti_set_dynamics_ff":      _handle_rti_set_dynamics_ff,
        "rti_set_tcp_vel_limit":    _handle_rti_set_tcp_vel_limit,
        "rti_set_command_timeout":  _handle_rti_set_command_timeout,
        "rti_set_vel_scale":        _handle_rti_set_vel_scale,
        "rti_set_servo_generator":  _handle_rti_set_servo_generator,
        "rti_set_pace":             _handle_rti_set_pace,
        "rti_set_state_rate":       _handle_rti_set_state_rate,
        "reload_recipes":           _handle_reload_recipes,
        "reload_filters":           _handle_reload_filters,
        "set_payload":              _handle_set_payload,
        "set_log_level":            _handle_set_log_level,    # diagnostics (2026-10-15)
        "reload_zones":             _handle_reload_zones,
        "set_joint_walls":          _handle_set_joint_walls,
        "rti_set_min_duration":     _handle_rti_set_min_duration,
        "set_recipe":               _handle_set_recipe,
        "set_telemetry_format":     _handle_set_telemetry_format,
        "set_telemetry_destination": _handle_set_telemetry_destination,
        "rti_set_start_pose_check": _handle_rti_set_start_pose_check,
        "rti_set_lowpass":          _handle_rti_set_lowpass,
    }

    # ==========================================================================
    # The tick's CAN read, its measurement and its safety pass, as functions (2026-10-12): option B runs them at the
    # START of the tick and before dispatch, the old order where they always were (TODO/can_tx_timing_plan.md §9).
    # Their bodies are the loop's own blocks, moved verbatim.
    # ==========================================================================
    def _can_read():
        """Drain and decode the CAN replies; the reply monitor; the connection status."""
        nonlocal Hall_index, additional_pin2, Edge_detect, _can_sent_prev, _profile_last
        # ==========================================================================
        # Mainloop CAN receive and fill queues
        # ==========================================================================
        if _bus_silent:
            # Someone else owns the bus. Drop everything on the floor rather than
            # decoding it — flash stream frames alias onto real motor node IDs.
            drain_can_discard(communication1)
        else:
            Hall_index, additional_pin2, Edge_detect, st.received_ids, st.latest_commands_id = receive_and_process_can_messages(
                communication1, Motor, Motor_data, Gripper_data,
                Motor_temperature_data, Motor_voltage_data,
                Motor_errors_data, Motor_info_data, Motor_Kt_data,
                joint_num, active_CAN_gripper,
                _tick_now,
                st.received_ids, st.latest_commands_id,
                node_error_bits=node_error_bits,
                frame_age_out=_can_age_buf,
                data_reply_count_out=_can_reply_buf,
                receive=fast_can_reader.receive_can_messages if _read_first else None,
                buffer_frame=table_job.on_frame,
            )
        can_reply_monitor.step(_can_reply_buf, _tick_now, _can_sent_prev and not _bus_silent)
        _can_sent_prev = _can_sent_now
        # [0]=worst, [1]=best age among the frames read this tick. Both published: the SPREAD is
        # what tells a real backlog (min ~= max, both large) from a single stale frame class
        # (min small, max large).
        shared_data.rti["can_frame_age"][0] = _can_age_buf[0]
        shared_data.rti["can_frame_age_min"][0] = _can_age_buf[1]
        if _can_age_buf[0] > shared_data.rti["can_frame_age_peak"][0]:
            shared_data.rti["can_frame_age_peak"][0] = _can_age_buf[0]
        shared_data.motor["HALL_INDEX"][0] = Hall_index
        shared_data.rti["received_ids"][:] = st.received_ids[:] #Update the shared memory
        shared_data.rti["latest_commands_id"][:] = st.latest_commands_id[:]  #Update the shared memory
        # Live per-node fault bit (mutated in place at the CAN decode) — arm joints + gripper.
        shared_data.rti["node_error_bits"][:] = node_error_bits[:]

        st.received_ids[:]       = 0   # reset in-place — no allocation
        st.latest_commands_id[:] = -1  # reset in-place — no allocation
        _profile_last = _profile_mark(_profile_last, "can_receive_process")

        # ==========================================================================
        # CAN connection Safety and debug stuff
        # ==========================================================================
        # Skipped while the bus is handed over: nodes are silent BY DESIGN in
        # FLASHING, so freshness counting would latch CAN_node_connection_error on
        # every joint within error_threshold ticks, force ACTIVE_ERROR, and kick us
        # straight back out of the mode. The counters are re-based on exit — see the
        # FLASHING teardown in the mode-change block above.
        if not _bus_silent:
            update_can_connection_status(
                Motor_data=Motor_data,
                Motor=Motor,
                shared_data=shared_data,
                joint_num=joint_num,
                active_CAN_gripper=active_CAN_gripper,
                warning_threshold = 10,
                error_threshold = 50, #Number of loop ticks
                quiet_until=can_quiet_until,      # a drive saving its config (save_drive, 2026-11-16)
            )
        _profile_last = _profile_mark(_profile_last, "can_connection_status")

    def _measure_motor():
        """The CAN deques -> motor[] + gripper[] (the measurement's first step)."""
        nonlocal _profile_last
        # ==========================================================================
        # Fill the latest data shared arrays (Motor level)
        #
        # ⚠️ These next three calls are an ORDERED PIPELINE — do not reorder them:
        #   motor[] (here) -> joint[]+tcp[] (reads motor[]) -> Joint_data append (feeds
        #   the accel/jerk finite differences with THIS tick's values, so it must come
        #   last or [-1] stops being the previous tick).
        # Reordering breaks them silently — stale-by-one-tick data, no exception.
        # See data/update_shared_data.py's module docstring.
        # ==========================================================================
        update_motor_and_gripper_data(
            shared_data=shared_data,
            Motor_data=Motor_data,
            Motor_temperature_data=Motor_temperature_data,
            Motor_voltage_data=Motor_voltage_data,
            Motor_info_data=Motor_info_data,
            Motor_errors_data=Motor_errors_data,
            Motor_Kt_data=Motor_Kt_data,
            Gripper_data=Gripper_data,
            motor_error_bytes=motor_error_bytes,
            joint_num=joint_num,
            active_CAN_gripper=active_CAN_gripper,
            gripper_kt=float(gripper_kt),
            gripper_speed_bank=st.filter_banks['gripper_speed'],
            Motor=Motor,
        )
        _profile_last = _profile_mark(_profile_last, "motor_gripper_shared")

    def _history_entry():
        """This tick's Joint_data entry (the measurement's last step; the finite differences read it next tick), and the
        same tick in the shared-memory trace (utility/trace_ring.py)."""
        nonlocal _profile_last
        _hist_t = time.perf_counter()
        # .value, not str(): RobotMode is a (str, Enum), and str() on it yields "RobotMode.IDLE" rather than the bare name
        _hist_mode = getattr(st.current_mode, "value", st.current_mode)
        _hist_period_ms = shared_data.rti["loop_period"][0] * 1e3
        # ==========================================================================
        # Fill queues for joint + TCP level
        # ========================================================================== 
        process_joint_data(Joint_data,
                           shared_data.joint['joint_position'],
                           shared_data.joint['joint_speed'],
                           shared_data.joint['joint_torque'],
                           shared_data.joint['joint_acceleration'],
                           shared_data.joint['joint_jerk'],
                           shared_data.joint['joint_speed_filtered'],
                           shared_data.joint['joint_torque_filtered'],
                           shared_data.joint['joint_acceleration_filtered'],
                           shared_data.joint['joint_jerk_filtered'],
                           shared_data.tcp['robot_pose'],
                           shared_data.tcp['robot_pose_matrix'],
                           shared_data.tcp['robot_pose_quaternion'],
                           shared_data.tcp['TCP_speed'],
                           shared_data.tcp['torque_external'],
                           shared_data.tcp['force_external'],
                           shared_data.tcp['TCP_speed_filtered'],
                           shared_data.tcp['TCP_acceleration_raw'],
                           shared_data.tcp['TCP_acceleration_filtered'],
                           shared_data.tcp['force_external_tool'],
                           shared_data.joint['joint_position_commanded'],
                           shared_data.joint['joint_speed_commanded'],
                           shared_data.joint['joint_acceleration_commanded'],
                           shared_data.joint['joint_torque_commanded'],
                           shared_data.tcp['TCP_pose_commanded'],
                           shared_data.tcp['TCP_speed_commanded'],
                           shared_data.joint['joint_position_target'],
                           shared_data.joint['joint_speed_target'],
                           shared_data.joint['joint_acceleration_target'],
                           shared_data.joint['joint_torque_target'],
                           shared_data.tcp['TCP_pose_target'],
                           shared_data.tcp['TCP_speed_target'],
                           _hist_t,
                           st.loop_execution_time,
                           _tick_now,
                           motor_error_bytes,
                           # RTI link diagnostics — read from shared memory rather than the
                           # handler so the value is whatever was published this tick, and so
                           # this call site does not care which mode is active. All zero
                           # outside RTI mode (RTI.py zeroes them at startup and on disconnect).
                           # inertia / Coriolis feedforward added this tick (0 when off; mode_dispatch._add_dynamics_ff)
                           torque_inertia=shared_data.joint['joint_inertia_torque'],
                           torque_coriolis=shared_data.joint['joint_coriolis_torque'],
                           rti_seq=shared_data.rti["rti_seq_rx_last"][0],
                           rti_ok=shared_data.rti["control_success_rate"][0],
                           rti_miss=shared_data.rti["rti_consecutive_misses"][0],
                           rti_state=shared_data.rti["rti_substate"][0],
                           mode=_hist_mode,
                           # MEASURED period, not delta_t — see the tag registry for why.
                           period_ms=_hist_period_ms,
                           # when this tick's CAN read ran (CLOCK_REALTIME, the clock candump stamps frames with)
                           can_read_t=_can_age_buf[2],
                        )
        # The firmware gripper's command state as the trace's g_pt / g_st / g_ct / g_at (2026-11-26): what RTI asks the
        # gripper for this tick; NaN outside firmware mode (the motor mode's targets are g_jpt / g_jst / g_jft)
        _fw = active_CAN_gripper and shared_data.rti['gripper_ctrl_mode'][0] == 2
        _gripper_target_arrays[0][0] = _gripper_fw_state['position'] if _fw else np.nan
        _gripper_target_arrays[1][0] = _gripper_fw_state['speed'] if _fw else np.nan
        _gripper_target_arrays[2][0] = _gripper_fw_state['current'] if _fw else np.nan
        _gripper_target_arrays[3][0] = _gripper_fw_state['action'] if _fw else np.nan
        # ...and the same tick into the shared-memory trace for recorder.py (one C call of these arrays, ~9 us)
        trace.write(_hist_t, st.loop_execution_time, _tick_now, shared_data.rti["rti_seq_rx_last"][0],
                    shared_data.rti["control_success_rate"][0], shared_data.rti["rti_consecutive_misses"][0],
                    shared_data.rti["rti_substate"][0], _hist_mode, _hist_period_ms, _can_age_buf[2])
        _profile_last = _profile_mark(_profile_last, "joint_history")

    def _measure():
        """The ordered measurement pipeline: motor[] -> joint[] + tcp[] -> the Joint_data history entry."""
        nonlocal _profile_last
        _measure_motor()
        # ==========================================================================
        # Fill the latest data shared arrays (Joint + TCP level) — via update_shared_data.py
        # ==========================================================================
        update_joint_and_tcp_data(
            shared_data=shared_data,
            Joint=Joint,
            Joint_data=Joint_data,
            filter_banks=st.filter_banks,
            joint_num=joint_num,
            delta_t=delta_t,
            gear_ratio=gear_ratio,
            gear_efficiency=gear_efficiency,
            motor_kt=motor_kt,
            motor_signs=motor_signs,
            robot=robot,
            jacobian_out=tcp_jacobian,
            observer=ext_observer,
        )
        _profile_last = _profile_mark(_profile_last, "joint_tcp_shared")
        _history_entry()

    def _measure_fast():
        """Option B, BEFORE the send (2026-10-12, TODO/can_tx_timing_plan.md §9.10): what this tick's commands need —
        motor[], the joint position, speed (raw + filtered) and gravity; in IDLE also the TCP pose, Jacobian and raw
        twist (the haptic walls). Nothing a handler or dispatch reads may come only from _measure_rest()
        (pinned by test_can_read_first)."""
        nonlocal _profile_last
        _measure_motor()
        update_joint_state(shared_data=shared_data, Joint=Joint, filter_banks=st.filter_banks, joint_num=joint_num,
                           gear_ratio=gear_ratio, gear_efficiency=gear_efficiency, motor_kt=motor_kt,
                           motor_signs=motor_signs, robot=robot)
        if st.current_mode == RobotMode.IDLE:      # the freedrive walls (handle_idle); on a tick that ENTERS IDLE they
            update_tcp_pose(shared_data=shared_data, robot=robot, jacobian_out=tcp_jacobian)   # use the last tick's
        _profile_last = _profile_mark(_profile_last, "measure_fast")

    def _measure_rest():
        """Option B, AFTER the send: the rest of the measurement, then this tick's history entry — which now pairs this
        tick's measurement with this tick's commands by itself."""
        nonlocal _profile_last
        update_joint_rest(shared_data=shared_data, Joint_data=Joint_data, filter_banks=st.filter_banks,
                          joint_num=joint_num, delta_t=delta_t, gear_ratio=gear_ratio, gear_efficiency=gear_efficiency,
                          motor_kt=motor_kt, motor_signs=motor_signs, robot=robot, jacobian_out=tcp_jacobian,
                          observer=ext_observer)
        _profile_last = _profile_mark(_profile_last, "joint_tcp_shared")
        _history_entry()

    def _fault_detail(key):
        """The measured value behind a key that latches THIS tick (utility/fault_details.py, 2026-10-15) — the error
        list's description and the activity entry's message. Cold: _update_error_metadata asks only for new keys."""
        return fault_detail(key, safety_monitor.details, shared_data.rti, shared_data.motor, shared_data.gripper,
                            Motor_data, Gripper_data, int(shared_data.rti["loop_tick"][0]), delta_t, joint_num)

    def _check_safety():
        """The EXEC link watchdog, the loop monitor, the safety monitor and the error pass (latches, mode)."""
        nonlocal _profile_last
        # ==========================================================================
        # Error checking — latched: each error is logged once when it appears and
        # stays latched until the user clears it. See utility/error_checks.py.
        # ==========================================================================
        # EXEC control-link watchdog: has command_executor's heartbeat stalled while EXEC motion
        # is in flight? Gated on EXEC + buffered samples so a dead/idle executor (nothing moving)
        # is never tripped — only a control link lost mid-motion. The heartbeat comes off the
        # executor's dedicated thread, so a long TOPPRA solve does NOT look like death.
        _exec_link_lost = _exec_link_watchdog.update(
            heartbeat=float(shared_data.rti["exec_heartbeat"][0]),
            tick=int(_tick_now),
            in_exec=(st.current_mode == RobotMode.EXEC),
            samples_remaining=float(shared_data.rti["exec_samples_remaining"][0]),
        )
        _jog_deadman()                             # a held jog brakes when the executor stalls (review B4)

        # RT loop health: LOOP_DEGRADED (warning, self-clearing) and LOOP_CRITICAL (hard,
        # latching → DISABLED + hold). Fed p99, so a slow burst only warns; critical = a sustained
        # loss (p99 > 1.5x for 1 s) or ONE stalled tick (> 3x). See error_checks.LOOP_ERROR_*.
        _loop_degraded, _loop_critical = _loop_monitor.update(
            p99_period=float(shared_data.rti["p99_loop_period"][0]),
            tick=int(_tick_now),
            period=float(shared_data.rti["loop_period"][0]),
        )
        if _gc_pauses.pending:                     # a garbage collection over 5 ms paused the loop: log it (rare, cold)
            _gc_pauses.flush(int(_tick_now))

        # A suspended freedrive wall (utility/joint_wall_suspend.py): back on after its timeout or on leaving IDLE —
        # before the monitor, which then checks the re-armed walls this tick.
        if wall_suspend.active:
            wall_suspend.tick(st.current_mode == RobotMode.IDLE and st.pending_mode_request is None)
        # Safety monitor BEFORE the error pass, so a trip latches — and disables the robot — this tick.
        _monitor_errors = safety_monitor.step(st.current_mode)
        if homing_ctrl.has_failures:                 # a failed homing: a latched error naming its reason (2026-10-14)
            st.homing_failures.update(homing_ctrl.take_failures())
        _profile_last = _profile_mark(_profile_last, "safety_monitor")

        _mode_before_errors = st.current_mode     # the error tune's axis (_sound_on_error)
        st.clear_error_countdown, st.latched_errors, st.error_metadata, st.current_mode = process_errors_tick(
            shared_data, Motor, Motor_errors_data, joint_num,
            st.clear_error_countdown, st.latched_errors, st.error_metadata,
            _gripper_errors_active(), st.current_mode, homing_ctrl,     # 0 while the gripper is being changed
            check_estop_active(),
            estop_channel_fault=estop_channel_fault(),   # after check_estop_active, which updates it (review D15)
            disk_low=shared_data.rti['disk_low'][0] >= 0.5,  # the supervisor's flag, every 30 s (review I6)
            process_hung=_hung_keys(),                       # the supervisor's hang check (review I4)
            Gripper_data=Gripper_data,
            exec_link_lost=_exec_link_lost,
            # RTI command watchdog. A KEY, not a direct error_active write — this
            # function owns that flag and recomputes it every tick.
            rti_link_lost=rti_handler.take_link_lost(),
            # The strict command checks' keys (J{i}:RTI_*_LIMIT), raised once the controlled stop is at rest.
            # + J{n}:COMMAND_NOT_A_NUMBER: a commanded position / speed that was not a number (review D5, 2026-11-20)
            rti_errors=rti_handler.take_command_errors() + _exec_handler.take_errors() + _dispatch_errors(),
            # J{i}:CAN_REPLY_MISSED_WARNING (warn-only) — a joint's replies missing RTI's read too often.
            can_warnings=can_reply_monitor.warnings,
            # J{n}:KT_MISMATCH_WARNING (the start's Kt check) + J{n}:DRIVE_CHANGED_WARNING (a drive replaced since
            # the arm's boards were stored; gone once a homing stores it), warn-only — one tuple the arm check
            # rebuilds only when it changes: an attribute read per tick.
            config_warnings=homing_ctrl.arm_check.config_warnings,
            # In simulation (utility/sim_mode) the loop has no real-time core or priority and shares two cores with the
            # simulator: a critically slow loop is reported as LOOP_DEGRADED, never latched — timing is not simulated.
            loop_degraded=_loop_degraded or (_SIM and _loop_critical),
            loop_critical=_loop_critical and not _SIM,
            monitor_errors=_monitor_errors,
            monitor_warnings=safety_monitor.warnings,
            # The settle after the start-up clear (sent at tick BOOT_CLEAR_TICK): a driver reports the watchdog trip the
            # last run's end and the set-up left it until the clear lands.
            driver_faults=_tick_now > _driver_faults_after[0],    # a late start-up clear moves it (review C17)
            homing_errors=st.homing_failures,
            # Brake, then hold (2026-12-12): a moving mode brakes at the quick stop before ACTIVE_ERROR when the arm still
            # follows its command; a Clear Errors waits until that brake is over.
            brake_first=_brake_first,
            clear_waits=_error_brake["ticks"] > 0 and st.current_mode == _error_brake["mode"],
            on_clear=_after_clear,                 # a Clear Errors that waited for the brake, carried out (review V2)
            detail_of=_fault_detail,
        )
        if st.homing_failures:
            st.homing_failures.clear()             # latched by the call above (the latch keeps them until Clear Errors)
        # Review C5 (2026-11-20): the error pass changed the mode (EXEC / JOG / RTI / SOFT_RTI -> ACTIVE_ERROR) without
        # the old handler's exit(), as a normal mode change calls it: EXEC's exec_paused / exec_stopping stayed 1 through
        # ACTIVE_ERROR and IDLE (a wait on them hung) and its batches stayed queued; a jog session or an RTI claim stayed
        # open. HOMING is left out: the error pass ends it itself (homing_ctrl.exit). The plain-function modes have none.
        if st.current_mode != _mode_before_errors and _mode_before_errors != RobotMode.HOMING:
            _err_old_handler = MODE_HANDLERS.get(_mode_before_errors)
            if _err_old_handler is not None and hasattr(_err_old_handler, 'exit'):
                _err_old_handler.exit(ctx)
        _err_now = bool(shared_data.rti['error_active'][0])
        if not _err_now and _error_brake["ticks"]:
            _error_brake["ticks"] = 0               # the errors are cleared: the next latch may brake again
        if _err_now and not _gripper_err_prev[0]:  # an error latched: the jaws stop where they are (2026-10-24)
            _freeze_gripper("an error latched")
            sound.silence()                         # and a playing tune stops; the error tune is queued after it
        _gripper_err_prev[0] = _err_now
        _sound_on_error(_mode_before_errors)       # the error tune when one has just latched (utility/sound.py)
        _profile_last = _profile_mark(_profile_last, "error_checks")

    # Python's garbage collector (2026-10-24, utility/gc_pauses.py). Every object start-up made is frozen, so a full
    # collection inside a tick no longer walks them: one such tick (~70 ms) latched LOOP_CRITICAL a few seconds after
    # every homing since 2026-10-22. The two collections freeze_startup() times run HERE, before the first tick; from
    # here on every collection over 5 ms is logged with its generation (the check sits in _check_safety).
    freeze_startup()
    _gc_pauses = GcPauseMonitor()
    _gc_pauses.install()

    # ==========================================================================
    # RTI superloop
    # ==========================================================================
    while True:

        shared_data.rti["loop_tick"][0]  = shared_data.rti["loop_tick"][0]  + 1
        _tick_now = shared_data.rti["loop_tick"][0]      # read once per tick; nothing changes it within a tick
        time1 = time.perf_counter()
        _profile_last = time1

        # ==========================================================================
        # Handle GPIO inputs and outputs
        # ==========================================================================
        read_inputs_into_shared()
        _profile_last = _profile_mark(_profile_last, "gpio_read")

        # ==========================================================================
        # RT loop timing stats
        # update_rt_loop_stats() is called at the TOP of the loop, before any work,
        # so loop_period measures wall-clock time from the previous tick's start to
        # this one's start.  loop_execution_time (measured at the BOTTOM of the loop
        # just before sleep) is how much of that budget was actually consumed.
        #
        # loop_stats_reset_signal: GUI/client sets to "1" to zero the "since start"
        # peaks below (max_loop_period/max_loop_execution_time/max_jitter/
        # overrun_count) — those persist in shared memory across RTI restarts (same
        # segment, re-attached not recreated) so a single old spike can silently
        # pollute them for hours otherwise. Checked before this tick's update so the
        # reset (and the rolling p95/p99 window reset alongside it) takes effect
        # starting this same tick, not one tick late.
        #
        # The same wipe also runs automatically at two boot ticks:
        #
        #   tick 2 — kills two lies that would otherwise last the whole run:
        #     (1) the peaks re-attached from shm, which belong to the PREVIOUS RTI
        #         run (a spike from days ago reads as if it happened this session);
        #     (2) tick 1's own sample — prev_time is captured before the Kt CAN fetch
        #         and the config loads, so tick 1's "period" is the entire boot
        #         sequence, not a tick. update_rt_loop_stats has no first-tick guard
        #         for the peaks: its avg_dur == 0 branch only re-seeds the EMAs,
        #         while the max_* comparisons and overrun_count run unconditionally.
        #     Tick 2 rather than tick 1 is deliberate — letting tick 1 record its
        #     garbage and then discarding it needs no special-casing of the updates.
        #
        #   LOOP_STATS_WARMUP_TICKS — kills the boot transients themselves (tick 8
        #     selfcheck, ticks 50/150/300 reconfig), so from here the peaks describe
        #     steady state. Logged once first: the discarded values are the only
        #     record of how ugly boot was, and without them a pathological boot would
        #     vanish silently.
        # ==========================================================================
        _stats_tick = _tick_now
        _stats_boot_wipe = _stats_tick == LOOP_STATS_WARMUP_TICKS
        _stats_warmup_wipe = _stats_tick == 2 or _stats_boot_wipe
        if _stats_warmup_wipe or shared_data.loop_stats_reset_signal.get() == "1":
            if _stats_boot_wipe:
                log_loop.info(
                    f"Boot peaks discarded at tick {int(LOOP_STATS_WARMUP_TICKS)} — "
                    f"period {shared_data.rti['max_loop_period'][0]*1e3:.3f} ms, "
                    f"exec {shared_data.rti['max_loop_execution_time'][0]*1e3:.3f} ms, "
                    f"jitter {shared_data.rti['max_jitter'][0]*1e6:.1f} us, "
                    f"{int(shared_data.rti['overrun_count'][0])} overruns. "
                    f"Stats from here describe steady state."
                )
            shared_data.rti["max_loop_period"][0] = 0.0
            shared_data.rti["max_loop_execution_time"][0] = 0.0
            shared_data.rti["max_jitter"][0] = 0.0
            shared_data.rti["overrun_count"][0] = 0.0
            shared_data.rti["can_frame_age_peak"][0] = 0.0
            st._loop_stats_buf_pos, st._loop_stats_buf_count = reset_rolling_stats()
            shared_data.loop_stats_reset_signal.set("0")
            if _stats_tick == 2:
                # Tick 1 seeded the EMAs with that boot-length sample too. Zeroing
                # avg_loop_duration makes update_rt_loop_stats re-seed all three from
                # tick 2's real sample, instead of decaying the garbage over ~60 ticks.
                shared_data.rti["avg_loop_duration"][0] = 0.0

        (st.prev_time,                                        # updated to time1 — becomes prev_time for the next tick
         shared_data.rti["loop_period"][0],                # time1 - prev_time  [s]  — actual wall-clock gap between tick starts; ideal = delta_t
         shared_data.rti["avg_loop_duration"][0],          # EMA(loop_period, α=0.05) — smoothed period; low α → smooth but slow to react
         shared_data.rti["avg_loop_execution_time"][0],    # EMA(loop_execution_time, α=0.05) — smoothed compute budget consumption
         shared_data.rti["jitter"][0],                     # |loop_period - delta_t|  [s]  — how far this tick deviated from nominal timing
         shared_data.rti["avg_jitter"][0],                 # EMA(jitter, α=0.05) — smoothed jitter;  errors if jitter causes >20 missed packets
         shared_data.rti["max_loop_period"][0],            # max(loop_period) since start [s]  — worst-case tick gap ever seen
         shared_data.rti["max_loop_execution_time"][0],    # max(loop_execution_time) since start [s]  — worst-case compute time;  budget ≈ 300 µs
         shared_data.rti["max_jitter"][0],                 # max(jitter) since start [s]  — single worst deviation from nominal period
         shared_data.rti["overrun_count"][0],              # cumulative ticks where loop_execution_time > delta_t — should stay 0 on a healthy RT system
        ) = update_rt_loop_stats(
            time1, st.prev_time, st.loop_execution_time, delta_t,
            shared_data.rti["avg_loop_duration"][0],
            shared_data.rti["avg_loop_execution_time"][0],
            shared_data.rti["avg_jitter"][0],
            shared_data.rti["max_loop_period"][0],
            shared_data.rti["max_loop_execution_time"][0],
            shared_data.rti["max_jitter"][0],
            shared_data.rti["overrun_count"][0],
            alpha=0.05,
        )

        # Rolling p95/p99 window — always reflects only the last LOOP_STATS_BUFFER_SIZE
        # ticks, so unlike the "since start" peaks above it never needs a manual
        # reset to stay meaningful. Sampled from the exact same loop_period/
        # loop_execution_time values update_rt_loop_stats just used, so both stay
        # in sync.
        (st._loop_stats_buf_pos, st._loop_stats_buf_count,
         shared_data.rti["p95_loop_period"][0],
         shared_data.rti["p99_loop_period"][0],
         shared_data.rti["p95_loop_execution_time"][0],
         shared_data.rti["p99_loop_execution_time"][0],
        ) = update_rolling_percentiles(
            _loop_period_buf, _loop_exec_buf, st._loop_stats_buf_pos, st._loop_stats_buf_count,
            shared_data.rti["loop_period"][0], st.loop_execution_time,
            _tick_now,
            shared_data.rti["p95_loop_period"][0],
            shared_data.rti["p99_loop_period"][0],
            shared_data.rti["p95_loop_execution_time"][0],
            shared_data.rti["p99_loop_execution_time"][0],
            stats_interval=LOOP_STATS_INTERVAL,
        )
        _profile_last = _profile_mark(_profile_last, "timing_stats")

        # ==========================================================================
        # Start-up clear (2026-10-05; here, at tick BOOT_CLEAR_TICK, since 2026-10-13)
        # ==========================================================================
        # The drivers start with a watchdog trip: the last run's end left one, and the ~0.5 s of set-up between the
        # config preload and tick 1 (the joint walls' inertia search) trips them again with a 100 ms watchdog. A
        # command only restarts a drive's watchdog timer, only a clear removes a trip — so the clear goes out after tick
        # 1's commands restarted every timer. One clear to every driver; the loop ignores what the drivers REPORT until
        # the settle after it is over (driver_faults in the error pass). Connection losses, the E-stop, the monitor and
        # every system error are read from tick 1.
        # Every drive's parameters, read once at start (2026-11-16, user: "get them during the first boot to have them on
        # hand"): after the start-up config re-sends (ticks 50 / 150 / 300, untouched) so it shows what each drive holds
        # once RTI has configured it; paced in the poll slot like any read (~5 s, the frames per tick unchanged).
        if _tick_now == PARAM_READ_AT_START_TICK:
            _read_params_at_start()
        if _tick_now == DRIVE_CHECKS_TICK:
            _drive_checks_at_start()
        if active_CAN_gripper and _tick_now % TOOL_CHECK_TICKS == 0:
            _gripper_tool_check()
        if _gripper_apply["stage"]:                  # another gripper applied live, one stage a tick (P2a)
            _run_gripper_apply_stage()
        if _tick_now == CAPTURE_ARM_TICK:
            _arm_captures_at_start()
        if _tick_now == SOUND_BOOT_TICK:
            _sound_boot()
        if _tick_now == BOOT_CLEAR_TICK or _tick_now == _late_boot_clear_tick[0]:
            send_clear_errors(shared_data, Motor, Motor_errors_data, joint_num, CLEAR_ERROR_SEND_REPEATS,
                              Gripper_data=Gripper_data, active_CAN_gripper=active_CAN_gripper, all_motors=True)
            if _tick_now != BOOT_CLEAR_TICK:                  # the late one (review C17)
                _driver_faults_after[0] = _tick_now + CLEAR_ERROR_SETTLE_TICKS
            log_errors.info("start-up clear sent to every driver at tick %d; their own faults are read from "
                         "tick %d.", _tick_now, _driver_faults_after[0] + 1)

        # ==========================================================================
        # Run selfcheck (only once at startup)
        # ==========================================================================
        if st.startup_selfcheck == 0 and _tick_now == 8:
            _selfcheck_t0 = time.monotonic()
            scan_ids = scan_can_bus(communication=communication1)
            shared_data.rti["scan_received_ids"][:] = scan_ids
            run_selfcheck(
                Motor=Motor,
                communication=communication1,
                joint_num=joint_num,
                active_CAN_gripper=active_CAN_gripper,
                shared_data=shared_data,
                scan_received_ids=scan_ids,
            )
            _selfcheck_ms = 1e3 * (time.monotonic() - _selfcheck_t0)
            if _selfcheck_ms >= 0.5 * float(_sys['drive_watchdog_ms']):          # review C17
                _late_boot_clear_tick[0] = _tick_now + 2
                log_errors.warning("the start-up self-check held the loop %.0f ms (a drive did not answer; the drive "
                                   "watchdog is %d ms): the start-up clear goes out again at tick %d, so the healthy "
                                   "drives' watchdog trips are not blamed on them", _selfcheck_ms,
                                   int(_sys['drive_watchdog_ms']), _late_boot_clear_tick[0])

            st.startup_selfcheck = 1
            st.pending_mode_request = RobotMode.IDLE  # selfcheck done → transition out of BOOTING
        _profile_last = _profile_mark(_profile_last, "startup_selfcheck")

        # ==========================================================================
        # Multi-shot motor reconfiguration at ticks 50 / 150 / 300 
        # Its a dirty fix for weird BUG caused our exec time to be double until we home the robot?????
        # Multiple passes cover motors with different boot times.
        # ==========================================================================
        _tick = _tick_now
        if st.startup_motor_reconfig < 3 and _tick in (50, 150, 300):
            _reload_motor_config()
            _reload_gripper_config()
            st.startup_motor_reconfig += 1
        # T8 (2026-12-01, the user): NOT part of the block above (which stays exactly as it is) — after each of its
        # passes, every joint's speed estimate and then both current loops' gains, queued (paced).
        if _tick in (50, 150, 300):
            _queue_speed_estimates_and_current_loops(range(joint_num))
            _queue_setpoint_run_on(range(joint_num))     # parameter 94 (2026-12-10), queued after them

        # ==========================================================================
        # OPTION B — read first, send early (TODO/can_tx_timing_plan.md §9; system.xml <can_read_first>, ON by default).
        # The CAN read and the measurement run HERE, at the tick's start: they collect the replies to the previous
        # tick's commands, which left right after its dispatch (the waiter below), so this tick's commands are
        # computed from them — about a tick fresher — and leave ~0.3 ms after dispatch instead of when RTI sleeps.
        # HOMING keeps the old order (user, 2026-10-12): it sends its own frames, which the waiter does not watch.
        # Off: the same functions run where they always did (below), the old order exactly.
        # ==========================================================================
        _read_first = first_frame_wait.enabled and st.current_mode != RobotMode.HOMING
        if _read_first:
            _bus_silent = (st.current_mode == RobotMode.FLASHING)
            _can_sent_prev = _can_sent_now       # this read collects the replies to the LAST dispatch's commands
            _can_read()
            _measure_fast()

        # ==========================================================================
        # ZMQ Check for new commands and send confirmations
        # ========================================================================== 
        try:
            command = command_queue.get_nowait() # Try to remove one element from command_queue
            #TODO
                # If we are executing command already and somehow we get something in the queue here
                # ignore it and report that we got some trash somehow.
                # If we are executing some command and receive ESTOP, stop program...
                # they have higher priority and will overwrite the current command

            # The dashboard's "CMD:" display (256 bytes). Truncated, never raising: this runs BEFORE the isolated
            # handler call below, and a long command (set_joint_walls, ~1.1 kB) used to raise here and kill RTI.
            shared_data.robot_command.set_truncated(command)

            # Route mode-change commands to the state machine
            _handler = _cmd_msg = _cmd_dict = None
            try:
                _cmd_dict = json.loads(command)
                _cmd_msg = _cmd_dict.get("msg", "").lower()
                _handler = RTI_COMMAND_HANDLERS.get(_rti_command_key(_cmd_msg))
                st.answer_token = _cmd_dict.get("answer")      # the executor waits for RTI's answer (2026-10-25)
                st.answer_id, st.answer_refusal = _cmd_dict.get("id"), None
            except (json.JSONDecodeError, AttributeError):
                pass  # Non-JSON or unexpected format — not a mode command
            if _handler is None and st.answer_token is not None:
                _answer_unknown(_cmd_msg)                       # the messages are built outside the loop body
            if _handler is not None:
                # THE HANDLER CALL IS ISOLATED, and this is a safety property rather than
                # tidiness. Before 2026-08-21 an exception in ANY of the ~30 command handlers
                # propagated straight out of the superloop and killed RTI.py — the real-time
                # controller — leaving the arm to its watchdog. It was not hypothetical: a
                # one-character bug in set_recipe (calling a @property) crashed the runtime the
                # first time anything called that command.
                #
                # A bad command must cost the command, never the loop. Logged CRITICAL with the
                # offending message and a full traceback so it is loud rather than silent —
                # swallowing it quietly would be its own failure mode.
                _mode_request_before = st.pending_mode_request
                st.command_id = _cmd_dict.get("id")
                note_origin(st.command_id, _cmd_dict.get("origin"))   # who sent it: its activity entries name them
                try:
                    _handler(_cmd_msg, _cmd_dict)
                except Exception:
                    logger.critical("Command handler RAISED on %r — command IGNORED, the "
                                    "control loop continues.\n%s",
                                    _cmd_msg, traceback.format_exc())
                    _answer_failed(_cmd_msg)
                if st.pending_mode_request is not None and st.pending_mode_request is not _mode_request_before:
                    st.pending_mode_request_id = st.command_id      # this command asked for the mode change
                st.command_id = None



        except Empty:
            pass  # No command, keep loop going
        _profile_last = _profile_mark(_profile_last, "zmq_commands")

        # ==========================================================================
        # Try to read RTI UDP interface
        # ==========================================================================

        # sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1024 * 1024) # set large receive buffer???
        # When full, new packets are dropped by the OS???
        # NOTE: ordering can get confused with UDP; drain_rti_udp returns only the latest valid packet
        #
        # Only read while a PC is paired: rti_pc_ip is set by rti_connect and is the IP
        # filter, so an unpaired robot accepts no setpoints at all. allowed_port=None
        # accepts any source port — the PC's send port is ephemeral unless it explicitly
        # binds EXPECTED_REMOTE_PORT.
        rti_udp_count = 0
        if st.rti_pc_ip is None or st.rti_transport != "tcp" or st.rti_tcp_conn is not None:
            # Nothing is waiting to be accepted into a session right now, so REAP whatever is
            # sitting in the listener's queue. Skipping this lets probes accumulate until the
            # backlog fills and the port stops answering — see drain_rti_tcp_backlog.
            drain_rti_tcp_backlog(RTI_tcp_listener)
        if st.rti_pc_ip is None:
            rti_udp_data = None
        elif st.rti_transport == "tcp":
            # Accept at most one stream, only from the paired IP. Non-blocking, so a tick with
            # nobody dialling in costs one failed syscall.
            if st.rti_tcp_conn is None:
                _conn, _addr = accept_rti_tcp(RTI_tcp_listener, st.rti_pc_ip)
                if _conn is not None:
                    st.rti_tcp_conn = _conn
                    rti_tcp_sender.reset(_conn)
                    del rti_tcp_rxbuf[:]
                    log_handler.info("TCP stream accepted from %s", _addr[0])
            if st.rti_tcp_conn is None:
                rti_udp_data = None
            else:
                rti_udp_data, rti_udp_count = drain_rti_tcp(
                    st.rti_tcp_conn, rti_tcp_rxbuf, CMD_SIZE)
                if rti_udp_count < 0:
                    # An ORDERLY close (process exit, socket closed) is a real disconnect signal
                    # that UDP cannot give us, and we act on it immediately.
                    #
                    # BUT NOT EVERY DEATH IS ORDERLY. A yanked cable or a hard-crashed PC sends
                    # no FIN, so the socket stays open and TCP looks exactly like UDP silence —
                    # SO_KEEPALIVE below reaps it eventually, and the handler's command timeout
                    # is what actually stops the arm. Do not read this branch as "TCP always
                    # detects disconnects"; it detects the polite ones.
                    _drop_rti_tcp("peer closed the stream")
                    rti_udp_data, rti_udp_count = None, 0
                elif rti_tcp_sender.failed:
                    _drop_rti_tcp("PC stopped reading; state backlog past the cap")
                    rti_udp_data, rti_udp_count = None, 0
        else:
            rti_udp_data, rti_udp_count = drain_rti_udp(
                RTI_socket_receive, allowed_ip=st.rti_pc_ip, allowed_port=None)
            # No log line per packet (2026-10-24): set_log_level("rti.handler", "DEBUG") turned one on for every
            # streaming tick, inside the loop — up to 250 records a second through RTI's bounded log queue.

        # Update per-tick TickContext fields (attribute swap, no allocation)
        # The handler sends its state packet through ctx.socket_sender.sendto() and must not
        # know which transport that is — see _TcpStateSender.
        ctx.socket_sender = rti_tcp_sender if st.rti_transport == "tcp" else RTI_socket_sender
        ctx.rti_udp_data = rti_udp_data
        ctx.rti_udp_count = rti_udp_count
        ctx.current_tick = int(_tick_now)
        # Resolved here rather than at the telemetry block below because RTI mode's
        # handler serialises its own state packet during dispatch, which runs first.
        # recipe_mgr.get() is a cached name comparison, so this is the same one
        # resolution per tick it always was — the tick's one packet (_state_payload) uses it.
        ctx.recipe = recipe_mgr.get(shared_data.active_recipe.get())
        _profile_last = _profile_mark(_profile_last, "udp_rx_context")

        # The Hall sensor check (robotics/hall_check.py): read the joint's pin; stop it — the joint's limits restored —
        # BEFORE a mode change takes effect (homing sends its own limits on entry) or once the robot left IDLE.
        if hall_check.active:
            hall_check.tick(st.current_mode == RobotMode.IDLE and st.pending_mode_request is None)
        # A joint freed for hand turning (robotics/free_joint.py): held again the same way, and after its timeout.
        if free_joint.active:
            free_joint.tick(st.current_mode == RobotMode.IDLE and st.pending_mode_request is None)
        # A test move (robotics/joint_test.py): this tick's command for its joint, or stopped — before dispatch.
        if joint_test.active:
            joint_test.tick(st.current_mode == RobotMode.IDLE and st.pending_mode_request is None
                            and shared_data.robot_state.get() == "ENABLED")
        # The restore of the three's last joint, sent again over a second — only while IDLE (review D14).
        if limit_restore.pending:
            limit_restore.tick(st.current_mode == RobotMode.IDLE and st.pending_mode_request is None)

        # ==========================================================================
        # Perform robot state and mode management
        # ==========================================================================
        if st.pending_mode_request is not None:
            _errors_active = bool(shared_data.rti['error_active'][0])
            _robot_enabled = shared_data.robot_state.get() == "ENABLED"
            _homed = shared_data.homed_state.get() == "HOMED"
            # Can the arm survive losing torque? Nothing on the robot can answer
            # that, so a HUMAN must assert it — see _handle_set_mode.
            #
            # This used to be inferred from joint_gravity_torque against
            # <flash_park_max_gravity_nm>. That was a proxy, and a wrong one: PAR6's
            # own standby pose (`qs`) measures 1.80 Nm against the shipped 1.0 Nm
            # limit, so the arm's designated resting pose FAILED the gate while a
            # pose the model knew nothing about could pass it. Gravity torque says
            # how hard the motors are working, not whether the arm is resting on
            # something. The number is still published for the operator to see; it
            # just no longer decides.
            _park_ok = bool(st.pending_mode_force)
            _asked = str(getattr(st.pending_mode_request, "value", st.pending_mode_request)).upper()
            if _gripper_change["on"] and _asked not in ("IDLE", "SAFETY_STOP"):     # the Change-gripper mode (P1)
                success, new_mode, reason = False, st.current_mode, "finish the gripper change first (end_gripper_change)"
            else:
                success, new_mode, reason = request_mode_change(
                    st.current_mode, st.pending_mode_request,
                    robot_enabled=_robot_enabled,
                    homed=_homed,
                    errors_active=_errors_active,
                    park_ok=_park_ok,
                )
            if success:
                # Record WHICH claim the operator made to get in here. If an arm
                # ever falls during maintenance, this line is the evidence for
                # whether it was parked first or overridden.
                if new_mode in MAINTENANCE_MODES:
                    _worst_gravity = float(np.max(np.abs(
                        shared_data.joint['joint_gravity_torque'][:joint_num])))
                    if st.pending_mode_assertion == "FORCE":
                        log_flash.warning(
                            f"Entering {new_mode} via FORCE — operator "
                            f"asserts the arm is supported WITHOUT parking "
                            f"(gravity {_worst_gravity:.2f} Nm).")
                    else:
                        log_flash.info(
                            f"Entering {new_mode} — operator confirmed "
                            f"the arm is PARKED (gravity {_worst_gravity:.2f} Nm).")

                # Exit old mode handler (e.g. homing restores motor configs)
                _old_handler = MODE_HANDLERS.get(st.current_mode)
                if _old_handler is not None and hasattr(_old_handler, 'exit'):
                    _old_handler.exit(ctx)

                # Leaving FLASHING: re-base the CAN freshness clock. Nodes were
                # silent for the whole flash (deliberately — we stopped polling), so
                # tick_diff is now thousands of ticks and update_can_connection_status
                # would latch a disconnect error on every node before any of them got
                # a chance to answer. Stamping "last heard from" to now gives them the
                # normal error_threshold window to come back; anything that genuinely
                # stays dead is still caught 50 ticks later.
                if st.current_mode == RobotMode.FLASHING:
                    _now_tick = _tick_now
                    for _i in range(joint_num + active_CAN_gripper):
                        Motor_data[_i][-1]["tick"] = _now_tick
                    log_flash.info("CAN freshness re-based on FLASHING exit")

                    # A flash REBOOTS the driver, and the encoders are on the motors,
                    # so the flashed joint's position reference is gone. Nothing else
                    # invalidates it here: FLASHING's whole point is that RTI keeps
                    # running, and an RTI restart is what normally clears homing. The
                    # marker is dropped by the flasher only on a SUCCESSFUL flash, so
                    # a scan-only session does not cost a re-home.
                    # Cleared for the WHOLE robot rather than per joint: one flag to
                    # reason about, and it matches what an RTI restart already does.
                    try:
                        if FLASH_PERFORMED_MARKER.exists():
                            FLASH_PERFORMED_MARKER.unlink()
                            shared_data.homed_state.set("NOT HOMED")
                            shared_data.rti["homing_status"][:] = 0
                            shared_data.rti["joint_homed"][:] = 0
                            log_flash.error("Firmware was flashed — "
                                          "HOMING INVALIDATED. Re-home before moving.")
                            log_activity(_rti_activity_logger, "RTI", "warning", "HOMING_INVALIDATED",
                                         message="firmware was flashed")
                    except OSError as _err:
                        # Never let housekeeping take the loop down; fail LOUD and
                        # unhomed rather than silently keeping a stale reference.
                        shared_data.homed_state.set("NOT HOMED")
                        shared_data.rti["homing_status"][:] = 0
                        shared_data.rti["joint_homed"][:] = 0
                        log_flash.error(f"Could not read the flash marker "
                                      f"({_err}) — clearing homing anyway.")

                _from_mode = st.current_mode
                st.current_mode = new_mode
                shared_data.robot_mode.set(st.current_mode)
                log_mode.info(f"→ {st.current_mode}")
                log_activity(_rti_activity_logger, "RTI", "info", "MODE_CHANGE", id=st.pending_mode_request_id,
                             message=f"{_from_mode} → {st.current_mode}")
                if (_from_mode == RobotMode.HOMING and new_mode == RobotMode.IDLE
                        and shared_data.homed_state.get() == "HOMED"):
                    sound.event("homing_done", _sound_holds(), _sound_axis())   # the homing chime (utility/sound.py)
                if new_mode in COLLISION_MODES:
                    sound.silence_torque()    # a q tone still playing is a joint torque (2026-11-18 review S1)

                if new_mode == RobotMode.SAFETY_STOP:
                    # The motors off hold the jaws too (2026-10-24: the user's "freeze it also" named safety_stop()).
                    _freeze_gripper("motors off")

                # Apply the streaming contract BEFORE enter(). Both RTI modes share one
                # handler, so the mode is the only thing that says which contract this session
                # runs under — timeout, generator, pacing. Set before enter() so claim_control()
                # seeds the limiter with the settings that will actually be used.
                if new_mode in (RobotMode.RTI, RobotMode.SOFT_RTI):
                    rti_handler.apply_mode_contract(
                        soft=(new_mode == RobotMode.SOFT_RTI),
                        rate_hz=st.pending_mode_rate_hz,
                    )

                # Enter new mode handler
                _new_handler = MODE_HANDLERS.get(new_mode)
                if _new_handler is not None and hasattr(_new_handler, 'enter'):
                    _new_handler.enter(ctx)
            else:
                log_mode.warning(f"Request '{st.pending_mode_request}' rejected: {reason}")
                log_activity(_rti_activity_logger, "RTI", "warning", "MODE_REJECTED", id=st.pending_mode_request_id,
                             message=f"{st.current_mode} → {st.pending_mode_request}: {reason}")
                # ...answered as refused, unless the arm is already in the mode asked for (enter_exec_mode() in EXEC,
                # safety_stop() while stopped): that request wanted nothing that is not already so — ok, as before.
                if st.pending_mode_request_id is not None and st.pending_mode_request_id == st.answer_id \
                        and st.pending_mode_request != st.current_mode:
                    _answer_mode_rejected(st.current_mode, st.pending_mode_request, reason)
            st.pending_mode_request = None
            st.pending_mode_request_id = None
            st.pending_mode_force = False
            st.pending_mode_assertion = ""
            st.pending_mode_rate_hz = None
        if st.answer_token is not None:          # the executor asked: ok, or the first refusal (this tick's command)
            _send_answer()
        _profile_last = _profile_mark(_profile_last, "mode_state")


        # ==========================================================================
        # Mode dispatch — each handler sends its own CAN commands
        # ==========================================================================
        shared_data.rti["can_read_first"][0] = _read_first
        rti_handler.defer_state = True          # the state packet after the measurement, in both orders (flush_state,
                                                # below: the packet is built once a tick, 2026-11-26)
        if first_frame_wait.enabled:
            first_frame_wait.prepare()           # stale echoes out BEFORE this tick's commands are queued
        _tick_result = dispatch_step(MODE_HANDLERS.get(st.current_mode), ctx)
        # Every mode but HOMING / FLASHING (they send their own way, or nothing) just sent each joint a data command.
        _can_sent_now = st.current_mode != RobotMode.HOMING and st.current_mode != RobotMode.FLASHING
        if first_frame_wait.enabled:
            # Option B's wait (option A's waiter): sleep until J1's command has left, so the joints' exchange runs
            # during this tick.
            if _can_sent_now:
                first_frame_wait.wait()
            else:
                first_frame_wait.skip()

        if _tick_result.pending_mode is not None:
            st.pending_mode_request = _tick_result.pending_mode
        _profile_last = _profile_mark(_profile_last, "mode_dispatch")

        # FLASHING hands the bus to an external flasher process. RTI must put NOTHING
        # on can0 while it holds: the handler returning SELF_MANAGED covers the
        # dispatch send, gripper_owned covers the gripper block below, and this flag
        # covers the two remaining transmitters (telemetry polling, reconnect config
        # reloads). See utility/state_machine.py MAINTENANCE_MODES.
        _bus_silent = (st.current_mode == RobotMode.FLASHING)

        if _tick_result.gripper_owned:
            st._gripper_was_owned = True
        else:
            if st._gripper_was_owned:
                # HANDOVER: homing (or FLASHING) just gave the gripper CAN slot back.
                #
                # Homing sends its own full packs — _send_idle REPLAYS the last
                # <gripper_move> every tick to hold the jaws through later phases — so the
                # firmware can be left with action_status=1 holding a position that RTI
                # never issued and does not know about. Empty polls cannot correct that:
                # only a len==5 frame assigns action_status.
                #
                # So force idle and let the announcement below transmit it. Homing ends with
                # the arm in IDLE, and this makes the gripper match: no active command on
                # either. It also repairs Stop, which would otherwise do nothing until the
                # operator had issued one Open/Close to arm the handshake.
                st._gripper_was_owned = False
                _gripper_fw_state['action'] = 0
                _gripper_fw_state['_idle_repeats'] = GRIPPER_IDLE_PACK_REPEATS
            if st._gripper_calibrate_pending and active_CAN_gripper:
                Motor[joint_num].Send_gripper_calibrate()
                log_gripper.info("firmware calibrate sent")
                st._gripper_calibrate_pending = False
                st._gripper_calibrate_running = True
                st._gripper_calibrate_ticks   = 0
            elif st._gripper_calibrate_running and active_CAN_gripper:
                # Empty poll — keeps the watchdog alive without overwriting the
                # calibration command in firmware. Stays in this state until the
                # user clicks Open/Close/Goto/Stop (which aborts via gripper_set)
                # or the safety timeout fires.
                Motor[joint_num].Send_gripper_data_pack()
                st._gripper_calibrate_ticks += 1
                if (st._gripper_calibrate_ticks >= _GRIPPER_CALIBRATE_MIN_TICKS
                        and int(getattr(Motor[joint_num], 'gripper_calibrated', 0) or 0) == 1):
                    log_gripper.info("firmware calibration done after %.1f s",
                                     st._gripper_calibrate_ticks * delta_t)
                    st._gripper_calibrate_running = False
                elif st._gripper_calibrate_ticks > _GRIPPER_CALIBRATE_MAX_TICKS:
                    log_gripper.warning("firmware calibration timed out")
                    st._gripper_calibrate_running = False
            else:
                send_gripper_commands(
                    Motor, dummy_device, active_CAN_gripper, joint_num,
                    ctrl_mode=int(shared_data.rti['gripper_ctrl_mode'][0]),
                    gripper_state=_gripper_fw_state,
                    calibrated=bool(shared_data.gripper['gripper_calibrated'][0]),
                )
        _profile_last = _profile_mark(_profile_last, "gripper_send")
        if not _bus_silent:
            handle_polling_and_overrides(Motor, scheduled_state, joint_num, active_CAN_gripper)
        _profile_last = _profile_mark(_profile_last, "polling_overrides")

        # ==========================================================================
        # Secondary data send; NOTE when sending these commands drivers do not respond anything!
        # ==========================================================================
        _profile_last = _profile_mark(_profile_last, "secondary_send")


        if not _read_first:
            _can_read()

        # ==========================================================================
        # Motor reconnect config reload — see communication/can_message_handlers.py
        # ==========================================================================
        # Also skipped while silent — a config reload is a burst of CAN sends, and
        # it would fire on every node the moment flashing made them look stale.
        if not _bus_silent:
            _reloaded_node = handle_motor_reconnect(
                shared_data=shared_data,
                Motor=Motor,
                joint_num=joint_num,
                active_CAN_gripper=active_CAN_gripper,
                startup_selfcheck=st.startup_selfcheck,
                prev_old_data_warning=_prev_old_data_warning,
                reload_last_tick=_reconnect_last_tick,
                reload_pending=_reconnect_pending,
                cooldown_ticks=_reconnect_cooldown_ticks,
                motor_watchdog_rate=motor_watchdog_rate,
                gripper_watchdog_rate=gripper_watchdog_rate,
                motor_velocity_limit=motor_velocity_limit,
                motor_Ilim=motor_Ilim,
                motor_voltage_limit=motor_voltage_limit,
                motor_KPP=motor_KPP, motor_KP=motor_KP, motor_KD=motor_KD,
                motor_KPIQ=motor_KPIQ, motor_KIIQ=motor_KIIQ,
                motor_KPV=motor_KPV, motor_KIV=motor_KIV,
                gripper_velocity_limit=st.gripper_velocity_limit,
                gripper_Ilim=st.gripper_Ilim,
                gripper_voltage_limit=st.gripper_voltage_limit,
                gripper_KP=st.gripper_KP, gripper_KD=st.gripper_KD,
                gripper_KPIQ=st.gripper_KPIQ, gripper_KIIQ=st.gripper_KIIQ,
                gripper_KPV=st.gripper_KPV, gripper_KIV=st.gripper_KIV,
                gripper_KPP=st.gripper_KPP,
                limits_in_force=_limits_in_force,
                motor_speed_estimate_hz=motor_speed_estimate_hz,
                motor_speed_estimate_kind=motor_speed_estimate_kind,
                motor_setpoint_run_on_ms=motor_setpoint_run_on_ms,
                motor_pd_speed_limit=_speed_limits["in_force"],
            )
            # a drive that came back: its settings read back, sent again if one is missing (2026-12-16)
            if _reloaded_node is not None:
                reconnect_check.reloaded(_reload_checks, _reloaded_node, _tick_now, not_before=DRIVE_CHECKS_TICK + 1)
            if _reload_checks:
                _check_reloaded_drives(_tick_now)
            # Freedrive started or ended: the drives' own speed limit in torque and PD modes follows it, and each
            # switch is read back (2026-12-26, utility/drive_speed_limit.py). After the commands of this tick left.
            if _speed_limits["joints"]:
                if drive_speed_limit.freedrive_sent(st.current_mode == RobotMode.IDLE, _motor_position_sent,
                                                    _motor_speed_sent) != _speed_limits["freedrive"]:
                    _switch_speed_limits(not _speed_limits["freedrive"], _tick_now)
                if _speed_limits["checks"]:
                    _check_speed_limits(_tick_now)
            # a drive whose board-id request was lost (a full CAN queue after the arm was unplugged, 2026-11-28) is
            # asked again every 2 s — the arm check, mastering and the dashboard's arm-changed banner need its id
            reask_board_ids(shared_data, Motor, joint_num, active_CAN_gripper)
        _profile_last = _profile_mark(_profile_last, "motor_reconnect")

        if _read_first:
            # Option B: the rest of the measurement and the history entry now, after the commands left; then the RTI
            # state packet (this tick's measurement with this tick's command).
            _measure_rest()
        else:
            _measure()

        if active_CAN_gripper:
            process_gripper_joint_data(
                Gripper_data, joint_num,
                shared_data.gripper['gripper_joint_position'][0],
                shared_data.gripper['gripper_joint_speed'][0],
                shared_data.gripper['gripper_joint_force'][0],
                shared_data.gripper['gripper_joint_position_target'][0],
                shared_data.gripper['gripper_joint_speed_target'][0],
                shared_data.gripper['gripper_joint_force_target'][0],
                shared_data.gripper['gripper_joint_position_commanded'][0],
                shared_data.gripper['gripper_joint_speed_commanded'][0],
                shared_data.gripper['gripper_joint_force_commanded'][0],
            ) 
        _profile_last = _profile_mark(_profile_last, "gripper_history")
        # This tick's packet, built ONCE (2026-11-26) after the whole measurement and the gripper's entry: the paired
        # PC's state packet now (both tick orders: the handler only marks it), the UDP telemetry and the recorder link
        # below — the same bytes.
        ctx.payload = _state_payload(ctx.recipe)
        rti_handler.flush_state(ctx)
        _profile_last = _profile_mark(_profile_last, "state_packet")



        _check_safety()        # both orders here, after the send (user, 2026-10-12: a trip acts on the next tick's commands)

        # ==========================================================================
        # Send UDP data — recipe-driven, switchable configuration via .xml
        # ==========================================================================
        # Recipe and filter reloads arrive as commands carrying the parsed data (reload_recipes / reload_filters,
        # 2026-10-04) — the loop reads no file for them; the two shared-memory signals are no longer polled.
        # The packet built once this tick (_state_payload, after the measurement, 2026-11-26): the UDP telemetry and the
        # recorder link get the bytes the paired PC got.
        if ctx.payload is not None:
            broadcast_udp_telemetry(telemetry_socket, ctx.payload, st.telemetry_dest)
        telemetry_link.tick(ctx.current_tick, ctx.payload)
        if telemetry_link.changed:
            _publish_telemetry_status()
        _profile_last = _profile_mark(_profile_last, "telemetry")



        # ==========================================================================
        # Write all outputs (apply computed commands to hardware)
        # ==========================================================================
        write_all_outputs()
        _profile_last = _profile_mark(_profile_last, "gpio_write")

        # ==========================================================================
        # Terminal heartbeat
        # Enable:   RTI_HEARTBEAT=1 python3 RTI.py
        # Interval: RTI_HEARTBEAT=1 RTI_HEARTBEAT_INTERVAL=50 python3 RTI.py
        # ==========================================================================
        if _HB_ENABLED and int(_tick_now) % _HB_INTERVAL == 0:
            print_heartbeat(shared_data)
        _profile_last = _profile_mark(_profile_last, "heartbeat")

        # ==========================================================================
        # Sleep for the rest of the loop
        # ==========================================================================
        shared_data.rti["timestamp"][0] = time.perf_counter()
        st.loop_execution_time = shared_data.rti["timestamp"][0] - time1
        shared_data.rti["loop_execution_time"][0] = st.loop_execution_time
        _profile_last = _profile_mark(_profile_last, "timing_finalize")
        _profile_report(st.loop_execution_time)
        # Names the section responsible when THIS tick blew its budget (RTI_OVERRUN_TRACE=1).
        # No-op unless enabled, and only logs on an actual overrun.
        _overrun_trace(st.loop_execution_time, _tick_now, st.current_mode)

        # Absolute-deadline pacing (2026-10-04): the next tick is due at the previous deadline + delta_t, so the
        # average period is exactly delta_t (it was 4.024 ms with "delta_t - work"); a stall re-bases, never a
        # catch-up burst. utility/signal_processing.pace_deadline, net test_loop_pacing.
        st.next_tick_deadline, sleep_time = pace_deadline(st.next_tick_deadline, time.perf_counter(), delta_t)

        if sleep_time > 0:
            time.sleep(sleep_time)


if __name__ == "__main__":
    main()
