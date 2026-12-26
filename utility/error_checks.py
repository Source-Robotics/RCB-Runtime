#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Filename: error_checks.py
Author: Petar Crnjak
Company: Source Robotics
Description:
    RTI error checking — called once per loop tick.

    Uses latched error tracking: once an error appears it stays in the set until
    the user explicitly calls clear_errors(). Logging is edge-triggered on
    appearance only — no log spam while the error persists.

    Usage: RTI calls process_errors_tick(...) once per tick (its error pass). It runs a pending Clear Errors
    (clear_errors, after the drives' settle period), checks every source (check_errors), latches new errors,
    writes error_active and the error lists into the shared memory, and returns the mode to continue in
    (a hard error takes the robot to ACTIVE_ERROR; KEEP_MODE_ON_ERROR modes stay; for BRAKE_FIRST_KEYS a moving mode
    first brakes at the quick stop — brake_before_hold, 2026-12-12).

    Architecture — where each safety concern lives (updated 2026-09-30)
    ------------------------------------------------------------------
    Prevention          Each motion source keeps the arm inside the soft limits: EXEC refuses the move
                        (planner JOINT_LIMIT), JOG stops, RTI clamps/brakes. Per mode, never latches.
    safety_monitor.py   Detection on the MEASURED state, every tick, every mode: OUT_OF_RANGE,
                        BEYOND_ENDSTOP, HARD_LIMIT, JOINT_WALL, OVERSPEED, TRACKING, TCP_OVERSPEED, and the
                        safety zones' ZONE_VIOLATION. Reports EVENTS that latch here like any hard error
                        (monitor_errors=); warn-zones, soft limits and pushed-through freedrive walls are live
                        warnings (monitor_warnings=).
    error_checks.py     The one latch: motor faults (watchdog, temperature, encoder, ...), CAN lost,
                        ESTOP, link/loop watchdogs, monitor events. Latches until the user clears;
                        a hard error disables the robot and holds it (ACTIVE_ERROR) — after braking at the
                        quick stop when the arm still follows its command (BRAKE_FIRST_KEYS).

    (safety_checks.py's run_safety_checks() — once meant to be the detection layer — was never called
    and was removed on 2026-09-30; see TODO/safety_stack_research.md.)
"""

import json
import logging
logger = logging.getLogger("rti.errors")  # docs/logging.md "Logger names"
import time

from utility.state_machine import RobotMode, MAINTENANCE_MODES
from utility.safety_monitor import (BEYOND_ENDSTOP, MONITOR_KEYS, OUT_OF_RANGE, SELF_COLLISION, TCP_OVERSPEED,
                                    ZONE_VIOLATION)
from communication.can_message_handlers import write_motor_config_to_shared
from utility.activity_log import get_rti_activity_logger, log_activity, RateLimiter


# Debounce guard for activity-log emission of hardware faults — see
# RateLimiter's docstring / activity_log_design.md §4.
_activity_rate_limiter = RateLimiter()
_ACTIVITY_MIN_INTERVAL = 1.0  # seconds
_ERROR_LIST_CUT_LOG_INTERVAL = 10.0  # seconds between RTI.log lines saying the error list was cut to fit

# The modes a latched error leaves in place (_apply_error_mode): the robot still goes DISABLED, but keeps the mode.
# FLASHING (every maintenance mode) and SAFETY_STOP — motors off is available at any time (2026-10-23).
KEEP_MODE_ON_ERROR = MAINTENANCE_MODES | frozenset({RobotMode.SAFETY_STOP})

# Brake, then hold (2026-12-12, TODO/smooth_stop_plan.md D6; the user: "only where the arm follows"). After these hard
# errors the arm still FOLLOWS its command, so braking the command brakes the arm: the moving mode brakes at the quick
# stop first (EXEC along its path, RTI / SOFT_RTI each joint on its own, JOG its own release ramp — the user: "jog's
# own ramp"), then ACTIVE_ERROR holds. An ALLOWLIST: every other hard error holds at once, as before — TRACKING,
# COLLISION and OVERSPEED (the arm does not follow its command: braking the command would keep the drives pushing, into
# an obstacle ~0.4 s longer), JOINT_SWING (the hold's speed-only loop is what ends a swing), COMMAND_JUMP (the command
# itself is suspect), BEYOND_ENDSTOP (the position reference is wrong), every drive / CAN / hardware E-stop / loop /
# gripper fault, and any key added later.
BRAKE_FIRST_KEYS = frozenset({"SW_ESTOP", "EXEC_LINK_LOST", OUT_OF_RANGE, TCP_OVERSPEED, ZONE_VIOLATION,
                              SELF_COLLISION})
BRAKE_FIRST_MODES = frozenset({RobotMode.EXEC, RobotMode.JOG, RobotMode.RTI, RobotMode.SOFT_RTI})
# s: a brake still running after this long ends in the hold. PAR6's quick stops take under 0.5 s from top speed (J1
# 0.42 s); a jog brakes at its own acceleration time (0.55 s as shipped).
ERROR_BRAKE_MAX_S = 2.0


# ---------------------------------------------------------------------------
# Tuning constants — shared by the RTI superloop and process_errors_tick().
# ---------------------------------------------------------------------------
# The settle must outlast the round-robin error poll, or the latch gets wiped before the
# evidence it exists to wait for can possibly arrive. handle_polling_and_overrides() reaches a
# given node's STATE_OF_ERRORS once per (n_nodes * 3) ticks — 21 ticks on a 6-joint arm plus
# gripper — plus up to 7 more when the device-info sweep preempts telemetry, plus ~2 ticks for
# the node to act on the clear: 30 ticks worst case. At the old value of 10, roughly half the
# nodes had not been re-polled by wipe time, so check_errors() re-latched their pre-clear
# readings. That was the "Clear Errors needs two presses" bug, and why the affected joints
# looked arbitrary — it depended on where the round-robin happened to be standing.
#
# NOT a guarantee: an active override queue skips polling for an unbounded number of ticks.
# The robust fix is to gate on evidence (deque entry["tick"] > the tick the clear was sent)
# instead of on elapsed time — see currently_doing.md.
CLEAR_ERROR_SETTLE_TICKS = 38   # ticks (~152 ms @ 4 ms) to wait after a CAN clear before wiping the latch
CLEAR_ERROR_SEND_REPEATS = 3    # how many times Send_Clear_Error() is sent per motor
# The tick RTI sends its start-up clear to every driver on (2026-10-13; before the loop until then). It must follow
# tick 1's commands: a drive's watchdog (<drive_watchdog_ms>, 100 ms) trips during the ~0.5 s of set-up between the
# config preload and tick 1 whatever is sent before it, and only a clear removes a trip — a command only restarts the
# timer. Tick 1's commands restart every drive's timer, this clear then removes the trip; the drivers' own faults are
# read from tick BOOT_CLEAR_TICK + CLEAR_ERROR_SETTLE_TICKS + 1.
BOOT_CLEAR_TICK = 2

# RT loop degradation bands — FRACTIONS of delta_t, never absolute times. delta_t is
# per-robot (PAR6 4 ms / 250 Hz; INDIGO and SKAR 10 ms / 100 Hz), so an absolute band
# would read a perfectly healthy 100 Hz robot as catastrophically slow and disable it
# on boot.
#
# Sized off measured PAR6 behaviour (2026-07-17, clean post-boot stats): p95 4.020 ms,
# p99 4.025 ms — 99% of ticks land within 0.64% of nominal. 1.05 is ~8x that deviation:
# wide enough that normal operation never trips it, tight enough to catch real trouble.
# The band is one-sided by construction: RTI paces on absolute deadlines (pace_deadline), so the
# average period is exactly delta_t; a period is short only right after a late one (its 0 s sleep).
LOOP_WARN_PERIOD_FACTOR  = 1.05   # p99 > +5% of nominal  -> warning (4.20 ms / 238 Hz on PAR6)
# The latching error is for a REAL loss of the real-time loop, not a slow burst (user decision 2026-10-01).
# Measured that day: memory traffic on the other cores (an interpreter starting, the GUI, a planner) slows
# RTI's Python up to ~3.5x for a few ticks — 5.5 ms worst — harmless to control, yet +10% for 1 s latched
# LOOP_CRITICAL and disabled the robot on ~20 days since July. The warning above still shows those bursts.
LOOP_ERROR_PERIOD_FACTOR = 1.50   # p99 > +50% of nominal -> error   (6.00 ms / 167 Hz on PAR6)
LOOP_ERROR_SUSTAIN_S     = 1.0    # ...and held that long before the error latches
LOOP_ERROR_TICK_FACTOR   = 3.0    # ...or ONE tick longer than 3 periods (12 ms on PAR6): a real stall
                                  # (a velocity command keeps running through it). In-tick one-shot work
                                  # measured <= 5.5 ms; reconnect reloads go one node per tick for this.

# The cause/fix catalog lives in utility/error_catalog.py (a leaf module, 2026-10-03); re-exported here so
# `error_checks.ERROR_DESCRIPTIONS` keeps working.
from utility.error_catalog import CATALOG, ERROR_DESCRIPTIONS

# Keys (or key suffixes: "J3:CAN_STALE") that are warnings only — they do not set error_active and leave the latch
# when their condition ends. Read from the catalog's kind since 2026-11-15: the hand-kept list it replaced missed
# COMMAND_JUMP_WARNING (2026-10-27), so the command check's warn mode would have disabled the robot at its first
# warning. Every key of the old list is a catalog warning; the four catalog warnings it lacked besides that one are
# activity-log events that never reach this module.
_WARNING_SUFFIXES = tuple(sorted(k for k, v in CATALOG.items() if v["kind"] == "warning"))


def _cause_text(short_key: str, fallback: str) -> str:
    """The key's catalog TITLE with its number and code — "Drive watchdog tripped (2103 WATCHDOG)" — for the error
    list and RTI.log (2026-10-15, the message standard; the cause / effect / fix are looked up by whoever shows
    them). A key not in the catalog falls back to the raw key."""
    entry = ERROR_DESCRIPTIONS.get(short_key)
    return f"{entry['title']} ({entry['number']} {short_key})" if entry else fallback


# ---------------------------------------------------------------------------
# Motor error field names in the poll deques (Motor_errors_data entries), zeroed when the clear is sent. The
# shared-memory flags are no longer zeroed after the settle (review C3, 2026-11-20): they mirror these entries.
# ---------------------------------------------------------------------------
_MOTOR_ERROR_DEQUE_KEYS = (
    "temperature_error", "encoder_error", "vbus_error",  "driver_error",
    "velocity_error",    "current_error", "estop_error", "watchdog_error",
)

# Gripper error fields in Gripper_data deques.
_GRIPPER_ERROR_DEQUE_KEYS  = ("g_tim_err", "g_estop_err", "g_err")


def _joint_key(joint_index: int, short_key: str) -> str:
    """Build a unique error key for a per-joint error from its 0-based index, e.g. index 2 -> 'J3:TEMPERATURE'. The key
    names the joint 1-based, J1..J6, like everything else the robot shows (2026-10-09, user: an error on J3 was reported
    as J2 — the keys used to be 0-based)."""
    return f"J{joint_index + 1}:{short_key}"


def send_clear_errors(
    shared_data,
    Motor,
    Motor_errors_data,
    joint_num: int,
    send_repeats: int = 1,
    Gripper_data=None,
    active_CAN_gripper: int = 0,
    all_motors: bool = False,
):
    """
    Send CAN clear-error commands to motors with active errors (every motor with `all_motors`) and zero
    stale deque data so the next update_motor_and_gripper_data tick reads 0
    instead of pre-clear poll values.

    When a CAN gripper is present the same clear command is sent to the gripper
    motor (Motor[joint_num]) and its Gripper_data deque error entries are zeroed.

    Fresh responses from the hardware will overwrite the deque entries as they
    arrive over the next few poll cycles.

    Args:
        shared_data:        Shared memory module.
        Motor:              List of SpectralCAN motor objects (gripper at [joint_num]).
        Motor_errors_data:  Per-motor deques of error-poll dicts.
        joint_num:          Number of joints.
        send_repeats:       How many times to send Send_Clear_Error() per motor.
        Gripper_data:       Per-node deques of gripper CAN dicts (pass when gripper present).
        active_CAN_gripper: 1 if a CAN gripper is configured, 0 if not.
        all_motors:         clear every joint motor, not only those showing an error — RTI's start (2026-10-05):
                            the drivers carry the watchdog fault the LAST run's end left them, and before the loop
                            has read any status, global_motor_error does not show it yet.
    """
    for i in range(joint_num):
        if all_motors or shared_data.motor['global_motor_error'][i] != 0:
            for _ in range(send_repeats):
                Motor[i].Send_Clear_Error()
        for entry in Motor_errors_data[i]:
            for k in _MOTOR_ERROR_DEQUE_KEYS:
                entry[k] = 0

    if active_CAN_gripper and Gripper_data is not None:
        for _ in range(send_repeats):
            Motor[joint_num].Send_Clear_Error()
        for entry in Gripper_data[joint_num]:
            for k in _GRIPPER_ERROR_DEQUE_KEYS:
                entry[k] = 0
        # Also zero motor-level error deque entries for the gripper motor
        if joint_num < len(Motor_errors_data):
            for entry in Motor_errors_data[joint_num]:
                for k in _MOTOR_ERROR_DEQUE_KEYS:
                    entry[k] = 0


def tick_clear_countdown(
    countdown: int,
    latched_errors: set,
    shared_data,
) -> tuple:
    """
    Decrement the clear-error settle countdown.  When it reaches zero, wipe
    the errors that were latched when Clear Errors was pressed (review C3,
    2026-11-20: one that latched during the settle stays).

    An error that is still present is re-latched by check_errors() on the same
    tick: the drives' fault flags hold only what they reported since the clear
    was sent (its poll entries were zeroed then), so they are not zeroed here.

    Args:
        countdown:          Current countdown value (ticks remaining).
        latched_errors:     The current latched error set.
        shared_data:        Shared memory module.

    Returns:
        (new_countdown, new_latched_errors)
    """
    if countdown <= 0:
        return countdown, latched_errors

    countdown -= 1
    if countdown == 0:
        # Review C3 (2026-11-20): only what was latched when Clear Errors was pressed is wiped — an error that latched
        # once during the settle (a homing failure, an RTI refusal) used to vanish here, leaving the robot disabled
        # with no error shown. And the drives' / the gripper's fault flags are NOT zeroed any more: the clear zeroed
        # their poll entries when it was sent, so after the settle they hold only what the drives reported SINCE
        # (refreshed every 5 ticks). Zeroing them made a persisting fault read "no error, IDLE" for up to 5 ticks,
        # then latch again with the error tune and the gripper freeze a second time.
        global _clear_snapshot
        keys, _clear_snapshot = _clear_snapshot, None
        latched_errors = clear_errors(latched_errors, shared_data, keys=keys)
        logger.info(
            "Settle period complete — the errors latched at Clear Errors are cleared. "
            "check_errors() re-latches any fault that is still present."
        )
    return countdown, latched_errors


# The keys latched when Clear Errors was pressed (review C3): set by note_clear (the dashboard's signal, RTI's
# clear_errors command), wiped by tick_clear_countdown. None = wipe every key.
_clear_snapshot = None
# A Clear Errors that came while the arm still brakes (review V2, 2026-12-20): its keys are noted (_clear_snapshot), its
# CAN clear and settle wait until the brake is over — then the error pass carries it out (take_pending_clear). `rearm`:
# RTI's clear_errors command asked for it, whose clear also arms the drives' fault captures again.
_clear_pending = False
_clear_pending_rearm = False


def request_clear(latched_errors, waits: bool = False, rearm: bool = False) -> bool:
    """A Clear Errors came — RTI's clear_errors command or the dashboard's signal (review V2, 2026-12-20). What is latched
    NOW is noted (note_clear: only that is wiped after the settle; a fault that latches later stays); latched_errors
    None = every key, as before. -> True: carry it out now (the CAN clear, the settle). False while the arm still brakes
    (`waits`): it waits, and the error pass carries it out once the brake is over, with the keys noted here.

    Before, the command started its settle at once — it could wipe the latch in the middle of the brake, leaving the
    robot DISABLED in the old mode without ever reaching ACTIVE_ERROR — and the signal, left set until the brake was
    over, noted the keys only then: a fault that latched during the brake was wiped with the others."""
    global _clear_snapshot, _clear_pending, _clear_pending_rearm
    if latched_errors is None:
        _clear_snapshot = None
    else:
        note_clear(latched_errors)
    if waits:
        if not _clear_pending:
            logger.info("Clear Errors waits until the arm has braked; it clears what is latched now: %s",
                        ", ".join(sorted(_clear_snapshot)) if _clear_snapshot else "every error")
        _clear_pending = True
        _clear_pending_rearm = _clear_pending_rearm or rearm
        return False
    _clear_pending = _clear_pending_rearm = False   # carried out now: a clear that waited goes with it
    return True


def take_pending_clear(waits: bool):
    """The error pass, every tick: None, or — once, when the brake is over (not `waits`) — whether the Clear Errors that
    waited asked for the fault captures to be armed again (bool). Cold: one test while none waits."""
    global _clear_pending, _clear_pending_rearm
    if not _clear_pending or waits:
        return None
    rearm = _clear_pending_rearm
    _clear_pending = _clear_pending_rearm = False
    return rearm


def note_clear(latched_errors):
    """Clear Errors was pressed: remember what is latched NOW — only that is wiped once the settle is over (review C3,
    2026-11-20). Every path that starts the settle calls it; a second press during the settle takes the latch again,
    which still holds the first press's keys (they are wiped only at the end)."""
    global _clear_snapshot
    _clear_snapshot = frozenset(latched_errors)


def clear_errors(latched_errors: set, shared_data=None, keys=None) -> set:
    """
    Wipe the error latch. Called when the user presses "Clear Errors" (after the settle).

    keys (review C3, 2026-11-20): the keys to wipe — those latched when Clear Errors was pressed; an error that latched
    during the settle stays. None = every key.

    Also zeros CAN_node_connection_error in shared memory for every node that answers again, so that motors / the
    gripper that have recovered are not immediately re-latched. A node still silent (its live old_data_warning set:
    no data for 10 ticks) keeps its flag — zeroing it made the robot read "no error, IDLE" for one tick and then latch
    the loss again (review C3).
    """
    if keys is None:
        latched_errors.clear()
    else:
        kept = latched_errors - keys
        latched_errors.difference_update(keys)
        if kept:
            logger.warning("Errors latched during the clear's settle are kept: %s", ", ".join(sorted(kept)))
    if shared_data is not None:
        flags = shared_data.rti["CAN_node_connection_error"]
        silent = shared_data.rti["old_data_warning"]
        for i in range(len(flags)):
            if not silent[i]:
                flags[i] = 0
    logger.info("Error latch cleared by user. Active errors will re-latch immediately.")
    return latched_errors


class ExecLinkWatchdog:
    """Trips when command_executor's heartbeat stops advancing during active EXEC motion.

    Stateful — it remembers when the heartbeat last changed, so it lives across RTI ticks
    (instantiate once, call update() each tick). The heartbeat is a monotonic counter written by
    a dedicated executor thread, so a long TOPPRA solve keeps it advancing; it only stalls if the
    executor process dies/wedges. Gated on EXEC + buffered samples so a dead/idle executor with
    nothing moving is never tripped. See gui_executor_migration_plan.md Phase 5.
    """

    def __init__(self, timeout_ticks: int):
        self._timeout_ticks = timeout_ticks
        self._last_hb = None
        self._last_change_tick = 0
        self.stale = False        # the heartbeat stalled, whatever the mode (the jog's dead-man reads it, 2026-11-18)

    def update(self, heartbeat: float, tick: int, in_exec: bool, samples_remaining: float) -> bool:
        if heartbeat != self._last_hb:
            self._last_hb = heartbeat
            self._last_change_tick = tick
        stale = (tick - self._last_change_tick) > self._timeout_ticks
        self.stale = stale
        return stale and in_exec and samples_remaining > 0.0


class LoopDegradationMonitor:
    """Trips when the RT loop's p99 period stays above nominal for too long, or one tick stalls.

    Stateful — it counts how long p99 has been out of band, so it lives across RTI ticks
    (instantiate once, call update() each tick).

    Reads p99 rather than the instantaneous period on purpose. p99 is a rolling ~500-tick
    window, so one ugly tick cannot trip it (a single spike is the 99.8th percentile of the
    window and never moves the 99th), while a genuine sustained degradation moves it within
    ~2 s. That is exactly the difference between "a log write took a while" and "this loop
    is not meeting its deadline any more".

    A single tick longer than error_tick_factor x nominal is critical on its own: that is a stall, not a
    slow burst (2026-10-01: bursts up to 5.5 ms are normal on the Pi 5 when other cores move memory).

    warmup_ticks gates it until the rolling window holds only post-boot samples. Without it
    the boot transients the stats are explicitly wiped for (RTI's tick 8 selfcheck, the
    50/150/300 reconfig) would trip this on every single start.

    Both bands are fractions of delta_t, never absolute — see the constants above.
    """

    def __init__(self, delta_t: float, warmup_ticks: int,
                 warn_factor: float = LOOP_WARN_PERIOD_FACTOR,
                 error_factor: float = LOOP_ERROR_PERIOD_FACTOR,
                 sustain_s: float = LOOP_ERROR_SUSTAIN_S,
                 error_tick_factor: float = LOOP_ERROR_TICK_FACTOR):
        self._warn_period   = delta_t * warn_factor
        self._error_period  = delta_t * error_factor
        self._stall_period  = delta_t * error_tick_factor
        self._sustain_ticks = max(1, int(round(sustain_s / delta_t))) if delta_t > 0 else 1
        self._warmup_ticks  = warmup_ticks
        self._over_since    = None

    def update(self, p99_period: float, tick: int, period: float = 0.0) -> tuple:
        """Returns (degraded, critical): the warning flag and the latching-error flag. `period` is this
        tick's own loop period (the single-tick stall check)."""
        if tick <= self._warmup_ticks:
            self._over_since = None
            return False, False

        degraded = p99_period > self._warn_period

        if p99_period > self._error_period:
            if self._over_since is None:
                self._over_since = tick
            critical = (tick - self._over_since) >= self._sustain_ticks
        else:
            self._over_since = None
            critical = False

        return degraded, critical or period > self._stall_period


# ---------------------------------------------------------------------------
# Per-tick error collection — one function per error family (split out of check_errors() on 2026-10-03,
# Phase 5; the bodies are the former sections verbatim). Each adds its keys to `current_errors`.
# ---------------------------------------------------------------------------

# Motor driver error flags: (shared_data.motor field, error key). Module constants — check_errors() used to
# rebuild them as lists on every tick (the hot-path allocation rule).
_MOTOR_ERROR_FIELDS = (
    ("motor_temperature_error", "TEMPERATURE"),
    ("motor_encoder_error",     "ENCODER"),
    ("motor_vbus_error",        "VBUS"),
    ("motor_driver_error",      "DRIVER"),
    ("motor_velocity_error",    "VELOCITY"),
    ("motor_current_error",     "CURRENT"),
    ("motor_estop_error",       "ESTOP_MOTOR"),
    ("motor_watchdog_error",    "WATCHDOG"),
)

# A drive fault none of the flags above names is latched (NOT_CALIBRATED / DRIVE_FAULT) once it has lasted this many
# ticks (0.2 s at 250 Hz; 2026-11-15): the flags arrive by round-robin ~84 ms after the drive's live fault bit.
UNNAMED_FAULT_TICKS = 50
_unnamed_fault_ticks = [0] * 16          # per CAN node (allocated once: _collect_motor_errors runs every tick)

# Motor-level faults from the gripper's motor driver (same as arm motors): (shared_data.gripper field, error key).
_GRIPPER_MOTOR_ERROR_FIELDS = (
    ("gripper_motor_temp_error",     "GRIPPER_MOTOR_TEMPERATURE"),
    ("gripper_motor_enc_error",      "GRIPPER_MOTOR_ENCODER"),
    ("gripper_motor_vbus_error",     "GRIPPER_MOTOR_VBUS"),
    ("gripper_motor_driver_error",   "GRIPPER_MOTOR_DRIVER"),
    ("gripper_motor_velocity_error", "GRIPPER_MOTOR_VELOCITY"),
    ("gripper_motor_current_error",  "GRIPPER_MOTOR_CURRENT"),
    ("gripper_motor_estop_error",    "GRIPPER_MOTOR_ESTOP"),
    ("gripper_motor_watchdog_error", "GRIPPER_MOTOR_WATCHDOG"),
)


def _collect_system_errors(shared_data, current_errors, estop_active, exec_link_lost, rti_link_lost, rti_errors,
                           loop_degraded, loop_critical, monitor_errors, monitor_warnings, can_warnings=(),
                           config_warnings=(), estop_channel_fault=False, disk_low=False, process_hung=()):
    """E-STOP, the EXEC / RTI link watchdogs, RT loop health and the safety monitor's events. The caller
    pre-computes every flag; this only turns them into keys."""
    # ------------------------------------------------------------------
    # E-STOP
    # ------------------------------------------------------------------
    if estop_active:
        sw_flag = bool(shared_data.rti["software_estop"][0])
        current_errors.add("SW_ESTOP" if sw_flag else "ESTOP")
    # The two channels disagreed past the limit (a broken wire or contact): its own key next to ESTOP, so the error
    # list says why the E-stop reads pressed (review D15, 2026-11-20; it was a log line only).
    if estop_channel_fault:
        current_errors.add("ESTOP_CHANNEL_FAULT")
    # The SD card nearly full (review I6, 2026-11-20): the supervisor's flag; a live warning, gone when space is freed
    if disk_low:
        current_errors.add("DISK_LOW_WARNING")
    # A program stuck but alive (review I4, 2026-11-22): the supervisor's flag as keys, P_<NAME>:PROCESS_HUNG_WARNING
    if process_hung:
        current_errors.update(process_hung)

    # ------------------------------------------------------------------
    # EXEC control-link lost — command_executor went silent while EXEC motion
    # was in flight (caller pre-computes this from the executor heartbeat). A
    # hard, latching error: it disables + holds and requires a clear, same as
    # an E-STOP. See gui_executor_migration_plan.md Phase 5.
    # ------------------------------------------------------------------
    if exec_link_lost:
        current_errors.add("EXEC_LINK_LOST")

    # RTI command watchdog. Same shape as EXEC_LINK_LOST: the PC holding real-time control
    # went silent for longer than the timeout, so RTI stopped driving. A hard latching error
    # rather than a passing warning, because control was revoked mid-motion and the operator
    # should have to look before anyone re-claims it.
    #
    # It has to come through here as a KEY. The handler used to set rti['error_active']
    # directly, which did nothing at all: process_errors_tick() recomputes that flag from
    # this error set every tick, so the write was overwritten within one tick and no error
    # ever latched. Caught on hardware 2026-08-02 by 25_rti_comm.py --test-timeout.
    if rti_link_lost:
        current_errors.add("RTI_LINK_LOST")
    # The RTI handler's strict command checks (J{i}:RTI_POSITION_LIMIT / _VELOCITY_ / _ACCELERATION_ / _JERK_LIMIT,
    # 2026-10-11): raised once the controlled stop has brought the arm to rest; latched like RTI_LINK_LOST.
    if rti_errors:
        current_errors.update(rti_errors)

    # ------------------------------------------------------------------
    # RT loop health (caller pre-computes both from LoopDegradationMonitor).
    # LOOP_DEGRADED is a warning: it is a live condition, self-clears when the loop
    # recovers, and does NOT set error_active. LOOP_CRITICAL is a hard, latching
    # error — sustained loss of the real-time guarantee, so it disables + holds and
    # requires a clear, same as an E-STOP.
    # ------------------------------------------------------------------
    if loop_degraded:
        current_errors.add("LOOP_DEGRADED")
    if loop_critical:
        current_errors.add("LOOP_CRITICAL")

    # Safety monitor trips (utility/safety_monitor.py). EVENTS, reported on the tick they fire and
    # never again for the same excursion, so they reach the latch exactly once and stay there until
    # clear_errors — hard errors like the E-STOP.
    if monitor_errors:
        current_errors.update(monitor_errors)
    if monitor_warnings:
        current_errors.update(monitor_warnings)
    # J{i}:CAN_REPLY_MISSED_WARNING (utility/can_reply_monitor.py, 2026-10-12): live, warn-only.
    if can_warnings:
        current_errors.update(can_warnings)
    # What RTI's start found in the configuration (2026-11-15: J{i}:KT_MISMATCH_WARNING, utility/kt_init.py): live
    # for the whole run, warn-only — they end with the run that found them.
    if config_warnings:
        current_errors.update(config_warnings)


def _collect_motor_errors(shared_data, joint_num, current_errors):
    """Motor driver faults per joint, trusted only while the motor's LIVE aggregate fault bit is set."""
    # ------------------------------------------------------------------
    # Motor driver errors (per joint)
    # These come from the motor over CAN and are updated every ~20 ticks.
    # A motor in error enters idle mode and can no longer hold position.
    # ------------------------------------------------------------------

    for i in range(joint_num):
        # Trust the motor's LIVE aggregate fault bit over the slow per-type breakdown.
        #
        # global_motor_error rides the DATA_PACK replies, so it is refreshed EVERY tick. The
        # per-type flags below come from the round-robin error poll, which only reaches a given
        # motor every ~3 * n_motors ticks (~84 ms on a 6-joint arm + gripper). That gap is what
        # made "Clear Errors" need two presses: a motor polled after the CAN clear was sent but
        # BEFORE it had processed it replies "still faulted", refilling its deque with a
        # pre-clear reading that survives the latch wipe and immediately re-latches. Which joints
        # got hit depended on where the round-robin happened to be — hence "some clear, some don't".
        #
        # So: if the motor says it has no fault right now, its per-type flags are stale and must
        # not be raised. send_clear_errors already treats this bit as authoritative (it only sends
        # the CAN clear to motors whose global bit is set), so this matches the existing contract.
        # Note the flags init to -1 (unknown, pre-first-reply), which is != 0 and so does NOT
        # suppress — unknown stays conservative.
        if shared_data.motor['global_motor_error'][i] == 0:
            _unnamed_fault_ticks[i] = 0
            continue
        named = False
        for field, short_key in _MOTOR_ERROR_FIELDS:
            if shared_data.motor[field][i]:
                current_errors.add(_joint_key(i, short_key))
                named = True
        # A fault none of the flags above names (2026-11-15: firmware 110's "not calibrated" sets the drive's fault
        # without them; so does its wrong-product lock) latched nothing: the joint stopped with no named cause. It is
        # named once it has lasted UNNAMED_FAULT_TICKS — the per-type flags come by round-robin ~84 ms after the live
        # bit, so a real named fault is never mistaken for it.
        if named:
            _unnamed_fault_ticks[i] = 0
            continue
        _unnamed_fault_ticks[i] += 1
        if _unnamed_fault_ticks[i] >= UNNAMED_FAULT_TICKS:
            current_errors.add(_joint_key(i, "NOT_CALIBRATED" if shared_data.motor['motor_calibrated'][i] == 0
                                          else "DRIVE_FAULT"))


def _collect_can_errors(shared_data, joint_num, current_errors):
    """CAN connection health per joint: CAN_LOST (hard error), CAN_STALE (warning)."""
    # ------------------------------------------------------------------
    # CAN connection health (per joint)
    # ------------------------------------------------------------------
    for i in range(joint_num):
        # Hard error: motor has been completely silent for ~50 loop ticks.
        if shared_data.rti["CAN_node_connection_error"][i]:
            current_errors.add(_joint_key(i, "CAN_LOST"))

        # Soft warning: data is getting old (~10 ticks) but not yet a hard error.
        # Stored as a warning-only key so it does not set error_active.
        if shared_data.rti["old_data_warning"][i]:
            current_errors.add(_joint_key(i, "CAN_STALE"))


def _collect_homing_errors(shared_data, current_errors, homing_errors=None):
    """NOT_HOMED (a general warning), and the homing failures the controller reported (J{n}:HOMING_FAILED /
    GRIPPER_HOMING_FAILED — hard errors since 2026-10-14, user). They used to be read from homing_status == 3 as a
    warning, which the homing dispatch reset to 0 in the same tick: the error list never showed a failed homing."""
    # ------------------------------------------------------------------
    # Homing state — general warning when robot is not homed
    # ------------------------------------------------------------------
    if shared_data.homed_state.get() != "HOMED":
        current_errors.add("NOT_HOMED")
    if homing_errors:
        current_errors.update(homing_errors)


def _collect_gripper_errors(shared_data, joint_num, current_errors, faults=True):
    """Gripper node, gripper and gripper-motor faults. Only called when a CAN gripper is configured.
    `faults` False: only the disconnection — the gripper's own fault bits are not read (RTI's start settle)."""
    # ------------------------------------------------------------------
    # Gripper errors (only checked when a CAN gripper is configured)
    # ------------------------------------------------------------------
    # Disconnection: gripper node has been silent for ~50 ticks.
    # Uses CAN_node_connection_error[joint_num] — same threshold as joint motors.
    # This is much more robust than the per-tick received_ids check, which would
    # falsely report a disconnect on every single missed tick.
    if shared_data.rti["CAN_node_connection_error"][joint_num]:
        current_errors.add("GRIPPER_DISCONNECTED")
    if not faults:
        return

    # Fault bits reported by the gripper itself over CAN.
    if shared_data.gripper["gripper_timeout_error"][0]:
        current_errors.add("GRIPPER_TIMEOUT")
    if shared_data.gripper["gripper_estop_error"][0]:
        current_errors.add("GRIPPER_ESTOP")

    # The gripper's live aggregate fault bit. Read from node_error_bits, NOT from
    # shared_data.gripper['gripper_error']: that one is only refreshed by gripper-status
    # replies, so in MOTOR mode (where the gripper is driven with Send_data_pack_1 and answers
    # with DATA_PACK instead) it holds whatever firmware mode last saw — stale forever.
    # node_error_bits comes off the CAN ID of every reply, so it is live in both modes.
    _gripper_faulted = shared_data.rti["node_error_bits"][joint_num] != 0
    if _gripper_faulted:
        current_errors.add("GRIPPER_ERROR")

    # Motor-level faults from the gripper's motor driver (same as arm motors).
    # Same rule as the arm joints: these per-type flags are the SLOW round-robin breakdown, so
    # only trust them while the gripper's live fault bit confirms a fault. Without this the
    # gripper had the arm's "Clear Errors needs two presses" race — a stale pre-clear reading
    # refilling its deque and surviving the latch wipe.
    if _gripper_faulted:
        for field, error_key in _GRIPPER_MOTOR_ERROR_FIELDS:
            if shared_data.gripper[field][0]:
                current_errors.add(error_key)


def _log_new_error(key):
    """Log an error the first time it appears — a warning key at WARNING, everything else at ERROR.
    "Joint 3: Drive watchdog tripped (2103 WATCHDOG)". The warning keys are _WARNING_SUFFIXES — the ONE list; until
    2026-10-15 this function had its own two lists, and LOOP_DEGRADED (a warning) was logged at ERROR."""
    short_key = key.split(":", 1)[-1]          # strips the "J{i}:" / "Z_{zone}:" prefix if present
    description = _cause_text(short_key, key)
    where = _where(key)
    text = f"{where[0].upper()}{where[1:]}: {description}" if where else description
    (logger.warning if short_key in _WARNING_SUFFIXES else logger.error)(text)


def check_errors(
    shared_data,
    joint_num: int,
    latched_errors: set,
    estop_active: bool,
    active_CAN_gripper: int = 0,
    exec_link_lost: bool = False,
    rti_link_lost: bool = False,
    loop_degraded: bool = False,
    loop_critical: bool = False,
    monitor_errors=(),
    monitor_warnings=(),
    driver_faults: bool = True,
    rti_errors=(),
    can_warnings=(),
    homing_errors=None,
    config_warnings=(),
    estop_channel_fault: bool = False,
    disk_low: bool = False,
    process_hung: tuple = (),
) -> tuple:
    """
    Inspect all error sources and update the latched error set.

    Logs exactly once when an error first appears. Errors stay latched until
    clear_errors() is called — they do NOT auto-remove when the condition clears.

    Args:
        shared_data:        The shared memory object (from data.shared_data).
        joint_num:          Number of joints on the robot.
        latched_errors:     The set returned by the previous call (pass set() on the first call).
        estop_active:       Result of check_estop_active() — passed in so this module
                            stays independent of the GPIO import.
        estop_channel_fault: Result of gpio_handler.estop_channel_fault() (review D15): ESTOP_CHANNEL_FAULT.
        disk_low:           The supervisor's rti['disk_low'][0] (review I6): DISK_LOW_WARNING.
        process_hung:       P_<NAME>:PROCESS_HUNG_WARNING keys of the programs the supervisor finds stuck (review
                            I4; rti['process_hung'], read by RTI).
        active_CAN_gripper: 1 if a CAN gripper is configured, 0 if not.
        driver_faults:      False = the faults the motor drivers and the gripper REPORT are not read (connection
                            losses, the E-stop, the monitor and every system error still are). RTI passes False
                            until the settle after its start-up clear (2026-10-05; at tick BOOT_CLEAR_TICK since
                            2026-10-13) is over: the drivers report the watchdog trip the last run's end (and the
                            set-up before tick 1) left them until that clear lands — not a fault of this run.

    Returns:
        (error_active: bool, latched_errors: set)
        Pass latched_errors back on the next call.
    """

    current_errors = set()
    _collect_system_errors(shared_data, current_errors, estop_active, exec_link_lost, rti_link_lost, rti_errors,
                           loop_degraded, loop_critical, monitor_errors, monitor_warnings, can_warnings,
                           config_warnings, estop_channel_fault, disk_low, process_hung)
    if driver_faults:
        _collect_motor_errors(shared_data, joint_num, current_errors)
    _collect_can_errors(shared_data, joint_num, current_errors)
    _collect_homing_errors(shared_data, current_errors, homing_errors)
    if active_CAN_gripper:
        _collect_gripper_errors(shared_data, joint_num, current_errors, driver_faults)

    # ------------------------------------------------------------------
    # Drop resolved WARNINGS from the latch (hard errors are handled below).
    #
    # Warnings are live CONDITIONS, not faults, so they must not outlive the condition. Latching
    # them made the active list lie: NOT_HOMED kept claiming "robot is not homed" AFTER a
    # successful home until the user hit Clear Errors (same for CAN_STALE once the bus recovered,
    # and HOMING_FAILED after a successful re-home). Per this module's own rule of thumb, latching
    # is for motor faults that need an explicit CAN clear — not for conditions that resolve
    # themselves. No history is lost: every appearance is already written to the activity log.
    # ------------------------------------------------------------------
    latched_errors -= {k for k in latched_errors
                       if k.endswith(_WARNING_SUFFIXES) and k not in current_errors}

    # ------------------------------------------------------------------
    # Log newly appeared errors and add them to the latch.
    # HARD errors stay latched until clear_errors() is called — they do NOT
    # self-remove when the underlying condition goes away.
    # ------------------------------------------------------------------
    newly_appeared = current_errors - latched_errors
    for key in newly_appeared:
        _log_new_error(key)
        latched_errors.add(key)

    # ------------------------------------------------------------------
    # Decide whether the robot is in a hard error state.
    # CAN_STALE and NOT_HOMED are warnings only — they do not set error_active (HOMING_FAILED is an error since
    # 2026-10-14).
    # ------------------------------------------------------------------
    hard_errors = {k for k in latched_errors if not k.endswith(_WARNING_SUFFIXES)}
    error_active = bool(hard_errors)

    return error_active, latched_errors


# ---------------------------------------------------------------------------
# The per-tick error processing, one step per function (split out of process_errors_tick() on 2026-10-03,
# Phase 5; bodies verbatim). process_errors_tick() below is the order they run in.
# ---------------------------------------------------------------------------

def _handle_clear_signal(shared_data, Motor, Motor_errors_data, joint_num, clear_error_countdown,
                         Gripper_data, active_CAN_gripper, latched_errors=None, quiet_bus=False, waits=False,
                         on_clear=None):
    """The clear-error signal: remember what is latched now (review C3: only that is wiped after the settle), send the
    CAN clear to the errored motors and start the settle countdown. Returns the countdown (unchanged when nothing was
    carried out). quiet_bus (review C4, 2026-11-20: a maintenance mode — FLASHING): the latch only, no CAN clear.
    waits (review V2, 2026-12-20): the arm still brakes — the signal is taken and its keys noted now, the CAN clear and
    the settle wait (request_clear); a Clear Errors that waited (this signal or RTI's command) is carried out here on
    the first tick the brake is over. on_clear(rearm): called when one is carried out (RTI: the command's clear arms the
    drives' fault captures again)."""
    # ── Clear-error signal: note the latch now; CAN clear + settle now, or once the brake is over ──
    if shared_data.clear_error_signal.get() == "1":
        shared_data.clear_error_signal.set("0")
        rearm = _clear_pending_rearm              # a command's clear that waited is carried out with this one
        if not request_clear(latched_errors, waits):
            return clear_error_countdown
    else:
        rearm = take_pending_clear(waits)
        if rearm is None:
            return clear_error_countdown
    if not quiet_bus:
        send_clear_errors(
            shared_data, Motor, Motor_errors_data, joint_num, CLEAR_ERROR_SEND_REPEATS,
            Gripper_data=Gripper_data, active_CAN_gripper=active_CAN_gripper,
        )
    clear_error_countdown = CLEAR_ERROR_SETTLE_TICKS
    logger.info(
        "the latch is cleared after the settle — no CAN clear sent: the bus stays quiet in a maintenance mode"
        if quiet_bus else
        f"CAN clear sent to errored motors. "
        f"Settling for {CLEAR_ERROR_SETTLE_TICKS} ticks before wiping latch."
    )
    if on_clear is not None:
        on_clear(rearm)
    return clear_error_countdown


def _invalidate_homing_on_errors(shared_data, latched_errors):
    """A lost node or a position past an endstop means the position reference is gone: NOT HOMED."""
    # ── CAN disconnect → invalidate homing ───────────────────────────────────
    disconnect_errors = {
        k for k in latched_errors
        if k.endswith(":CAN_LOST") or k == "GRIPPER_DISCONNECTED"
    }
    if disconnect_errors and shared_data.homed_state.get() == "HOMED":
        shared_data.homed_state.set("NOT HOMED")
        shared_data.rti["homing_status"][:] = 0
        logger.error(f"Connection lost ({disconnect_errors}) — homing invalidated.")
        log_activity(get_rti_activity_logger(), "RTI", "warning", "HOMING_INVALIDATED",
                     message=f"connection lost: {', '.join(sorted(disconnect_errors))}")

    # ── Position past a physical endstop → the reference is wrong → invalidate homing ──
    beyond = {k for k in latched_errors if k.endswith(":" + BEYOND_ENDSTOP)} if latched_errors else ()
    if beyond and shared_data.homed_state.get() == "HOMED":
        shared_data.homed_state.set("NOT HOMED")
        shared_data.rti["homing_status"][:] = 0
        logger.error(f"Measured position past an endstop ({beyond}) — the position reference "
                      f"cannot be trusted; homing invalidated.")
        log_activity(get_rti_activity_logger(), "RTI", "warning", "HOMING_INVALIDATED",
                     message=f"measured past an endstop: {', '.join(sorted(beyond))}")


def brakes_first(latched_errors) -> bool:
    """True when `latched_errors` holds at least one hard error and every hard error in it is one the arm brakes for
    before the hold (BRAKE_FIRST_KEYS, by the key's last part: "J2:OUT_OF_RANGE" -> OUT_OF_RANGE). Warnings do not
    count."""
    hard = False
    for key in latched_errors:
        if key.endswith(_WARNING_SUFFIXES):
            continue
        if key.rsplit(":", 1)[-1] not in BRAKE_FIRST_KEYS:
            return False
        hard = True
    return hard


def brake_before_hold(brake, mode, latched_errors, handler, dt) -> bool:
    """The error pass's question while a hard error is latched and the robot is still in a mode that is not ACTIVE_ERROR
    (2026-12-12, BRAKE_FIRST_KEYS): does the mode stay this tick, its handler braking (True), or does ACTIVE_ERROR's
    hold begin (False)?

    Args:
        brake:          the brake's state, a dict {"ticks": n, "mode": m} the caller keeps: n = 0 no brake for this
                        latch yet; n > 0 braking for n ticks in mode m; -1 this latch has had its brake, or holds
                        without one. The caller sets n back to 0 once the errors are cleared.
        mode:           the robot's mode (RobotMode).
        latched_errors: the latched keys (warnings included; brakes_first skips them).
        handler:        the mode's handler — brake_for_error() starts its brake, error_braked() is True at rest — or
                        None.
        dt:             the tick (s); the brake ends after ERROR_BRAKE_MAX_S.

    The first call starts the brake when the mode is in BRAKE_FIRST_MODES and brakes_first(latched_errors); an arm that
    is not moving holds at once. Each call after it ends the brake (False, logged once) when the handler is at rest, a
    hard error not in BRAKE_FIRST_KEYS has latched since (it holds this tick), the mode changed, or the brake has run
    ERROR_BRAKE_MAX_S. Cold: it runs only while an error is latched outside ACTIVE_ERROR — a brake, at most
    ERROR_BRAKE_MAX_S."""
    n = brake["ticks"]
    if n < 0:
        return False
    if n == 0:
        if mode not in BRAKE_FIRST_MODES or handler is None or not brakes_first(latched_errors):
            brake["ticks"] = -1
            return False
        handler.brake_for_error()
        if handler.error_braked():                # nothing moving: the hold at once, as before
            brake["ticks"] = -1
            return False
        brake["ticks"], brake["mode"] = 1, mode
        logger.warning("%s: braking at the quick stop in %s, then the hold",
                       ", ".join(sorted(k for k in latched_errors if not k.endswith(_WARNING_SUFFIXES))),
                       getattr(mode, "value", mode))
        return True
    if mode != brake["mode"]:
        why = f"the mode changed to {getattr(mode, 'value', mode)}"
    elif not brakes_first(latched_errors):
        why = "an error that holds at once latched (" + ", ".join(sorted(
            k for k in latched_errors
            if not k.endswith(_WARNING_SUFFIXES) and k.rsplit(":", 1)[-1] not in BRAKE_FIRST_KEYS)) + ")"
    elif handler is None or handler.error_braked():
        why = None
    elif n * dt >= ERROR_BRAKE_MAX_S:
        why = f"still braking after {ERROR_BRAKE_MAX_S:.1f} s"
    else:
        brake["ticks"] = n + 1
        return True
    brake["ticks"] = -1
    if why is None:
        logger.warning("braked to rest in %.0f ms: ACTIVE_ERROR holds", n * dt * 1000.0)
    else:
        logger.warning("brake ended after %.0f ms, %s: ACTIVE_ERROR holds now", n * dt * 1000.0, why)
    return False


def _apply_error_mode(shared_data, Motor, joint_num, homing_ctrl, current_mode, error_active, latched_errors=(),
                      brake_first=None):
    """A hard error forces DISABLED and ACTIVE_ERROR (velocity-hold); errors cleared returns to IDLE. brake_first(mode,
    latched_errors) -> bool (RTI's brake_before_hold, 2026-12-12): True keeps the mode this tick — the arm brakes before
    the hold (the robot is DISABLED at once all the same). Returns the (possibly changed) mode."""
    # ── Hard error → force DISABLED / ACTIVE_ERROR (velocity-hold) ─────────
    if error_active and current_mode != RobotMode.BOOTING:
        if shared_data.robot_state.get() != "DISABLED":
            _was_enabled = shared_data.robot_state.get() == "ENABLED"
            shared_data.robot_state.set("DISABLED")
            logger.error("Error active — robot disabled.")
            if _was_enabled:                   # nobody asked: the error did it (2026-10-15)
                log_activity(get_rti_activity_logger(), "RTI", "info", "STATE_CHANGE",
                             message="ENABLED → DISABLED: an error latched")
        # KEEP_MODE_ON_ERROR (the MAINTENANCE_MODES and SAFETY_STOP) is exempt from the
        # forced mode change — they still go DISABLED above (motors ARE limp), but they
        # keep the mode.
        #
        # SAFETY_STOP since 2026-10-23 (user: "we should be able to off the motors
        # anytime!"): state_machine.py allowed ACTIVE_ERROR → SAFETY_STOP for exactly the
        # faulted robot, and this block reverted it after one tick — the same bug as
        # FLASHING's below. An error latching WHILE limp no longer re-energises the arm
        # either; release_safety_stop() then returns to IDLE, and the next tick here
        # takes it to ACTIVE_ERROR while the error is still latched.
        #
        # Without this, FLASHING is unreachable in the exact case it exists for.
        # A driver sitting in its bootloader answers nothing, which latches
        # CAN_LOST; state_machine.py deliberately allows ACTIVE_ERROR → FLASHING
        # for that reason, but this block ran every tick and dragged the mode
        # straight back out, so the transition was accepted and then reverted
        # ~4 ms later. Found on hardware 2026-08-04 (bench rig, boards faulting
        # on absent encoders): RTI logged "→ RobotMode.FLASHING" four times while
        # shared memory never left ACTIVE_ERROR and the bus never went quiet.
        # The transition table alone cannot express this; only the per-tick
        # handler can.
        if (current_mode != RobotMode.ACTIVE_ERROR
                and current_mode not in KEEP_MODE_ON_ERROR
                and not (brake_first is not None and brake_first(current_mode, latched_errors))):
            if current_mode == RobotMode.HOMING:
                homing_ctrl.exit(Motor, joint_num)
                # 2026-11-18 (review C7): an open homing question ends with the homing (the dialog kept reopening and
                # Accept was refused), and the Joints table's per-joint flags go with homed_state
                drop = getattr(homing_ctrl, "drop_question", None)
                if drop is not None:
                    drop(shared_data)
                shared_data.homed_state.set("NOT HOMED")
                shared_data.rti["homing_status"][:] = 0
                if "joint_homed" in shared_data.rti:
                    shared_data.rti["joint_homed"][:] = 0
                logger.error("Error during homing — homing aborted, homed state cleared.")
                log_activity(get_rti_activity_logger(), "RTI", "warning", "HOMING_ABORTED",
                             message="an error latched during homing")
                # Restore normal PID config in shared memory — homing_ctrl.exit() restores
                # motor limits via CAN but error_checks bypasses _HomingDispatch.exit().
                mc = getattr(homing_ctrl, '_motor_config', None)
                if mc is not None:
                    write_motor_config_to_shared(
                        shared_data, joint_num,
                        KPP=mc['KPP'], KPV=mc['KPV'], KIV=mc['KIV'],
                        KPIQ=mc['KPIQ'], KIIQ=mc['KIIQ'],
                        KP=mc['KP'], KD=mc['KD'],
                        Ilim=mc['Ilim'], velocity_limit=mc['velocity_limit'],
                    )
            current_mode = RobotMode.ACTIVE_ERROR
            shared_data.robot_mode.set(current_mode)
            logger.error("Error active — entering ACTIVE_ERROR (velocity-hold).")
    elif not error_active and current_mode == RobotMode.ACTIVE_ERROR:
        current_mode = RobotMode.IDLE
        shared_data.robot_mode.set(current_mode)
        logger.info("Errors cleared — returning to IDLE.")
    return current_mode


def _update_error_metadata(shared_data, latched_errors, error_metadata, details=None, detail_of=None):
    """Metadata (timestamp, tick, description, level) for newly latched keys — with an activity-log entry —
    and removal for cleared ones. Returns True when anything changed. `details` {key: reason}: the reason of an error
    that carries its own (a failed homing, 2026-10-14). `detail_of(key) -> str | None` (2026-10-15): the measured
    value behind any other key — the safety monitor's trip value, a drive's temperature, the loop's period — asked
    only for a key that latches THIS tick (cold), so its text costs the loop nothing on the other ticks."""
    # ── Update error metadata: add new, prune cleared ────────────────────────
    tick = int(shared_data.rti["loop_tick"][0])
    existing_error_keys = set(error_metadata)
    new_error_keys = latched_errors - existing_error_keys
    cleared_error_keys = existing_error_keys - latched_errors
    error_metadata_changed = bool(new_error_keys or cleared_error_keys)

    if new_error_keys:
        now = time.time()
    for key in new_error_keys:
        short_key   = key.split(":", 1)[-1]
        description = _cause_text(short_key, key)
        reason = details.get(key) if details else None
        if reason is None and detail_of is not None:
            try:
                reason = detail_of(key)
            except Exception as exc:           # a detail must never take the error pass down
                logger.warning(f"detail of {key}: {exc}")
        if reason:                             # "Joint homing failed: <reason> (4002 HOMING_FAILED)"
            cat = ERROR_DESCRIPTIONS.get(short_key)
            description = (f"{cat['title']}: {reason} ({cat['number']} {short_key})" if cat
                           else f"{short_key}: {reason}")
        level = "warning" if short_key in _WARNING_SUFFIXES else "error"
        error_metadata[key] = {"timestamp": now, "tick": tick, "description": description, "level": level}
        # Activity log — debounced per error (the full "J{i}:KEY") so a flapping/marginal fault can't spam the file
        # (design doc §4); per code it was, so six joints latching one code made one entry (review C20 / F9,
        # 2026-11-22). joint_idx folded into `message` since `code` in the catalog is the short_key.
        if _activity_rate_limiter.allow(key, _ACTIVITY_MIN_INTERVAL):
            joint_msg = _where(key)
            if reason:
                joint_msg = f"{joint_msg}: {reason}" if joint_msg else reason
            log_activity(get_rti_activity_logger(), "RTI", level, short_key, message=joint_msg)
    for key in cleared_error_keys:
        del error_metadata[key]
        # The clear, too (2026-10-15): same code as the latch, level info, so the activity log shows how long a
        # fault lasted — a warning that clears itself, or the operator's Clear Errors. Debounced like the latch.
        short_key = key.split(":", 1)[-1]
        if _activity_rate_limiter.allow(key + "/cleared", _ACTIVITY_MIN_INTERVAL):
            where = _where(key)
            log_activity(get_rti_activity_logger(), "RTI", "info", short_key,
                         message=f"{where}: cleared" if where else "cleared")
    return error_metadata_changed


_PROGRAM_WORDS = {"EXECUTOR": "the executor", "SELF_COLLISION": "the self-collision worker", "RECORDER": "the recorder",
                  "DASHBOARD": "the dashboard", "CAMERA": "the camera server"}


def _where(key):
    """'joint 3' for "J3:KEY", 'zone x' for "Z_x:KEY", 'the gripper' for "GRIPPER:KEY", None for a robot-wide key."""
    if key.startswith("GRIPPER:"):
        return "the gripper"
    if key.startswith("J") and ":" in key:
        return f"joint {key.split(':')[0][1:]}"
    if key.startswith("Z_") and ":" in key:
        return f"zone {key.split(':')[0][2:]}"
    if key.startswith("P_") and ":" in key:          # a program (review I4): P_RECORDER:PROCESS_HUNG_WARNING
        name = key.split(":")[0][2:]
        return _PROGRAM_WORDS.get(name, f"the {name.lower()}")
    return None


def _publish_error_list(shared_data, error_metadata):
    """Write the rich error list to shared memory (sorted by timestamp), "NONE" when empty.

    The list has to fit error_state's block (data/shared_data.ERROR_STATE_BYTES, 16384 bytes: about 110 entries). One
    that does not is CUT to fit (_cut_error_list), never raised on: in the 4096-byte block it had until 2026-12-26,
    every drive lost at once (29 errors and warnings together) was too long, and SharedString.set's "String too long
    for shared memory block" ended RTI from inside the tick (seen 2026-12-25 in a simulator run whose drives were
    held up). Only this list is cut: the latch, rti['error_active'], the mode and the activity log still carry every
    key."""
    # ── Publish rich error list to shared memory (sorted by timestamp) ────────
    # SharedString.set() zero-fills the whole shared-memory block, so only publish
    # on edge changes instead of every RT tick.
    if not error_metadata:
        shared_data.error_state.set_json("NONE")
        return
    error_list = sorted(
        [{"key": k, **v} for k, v in error_metadata.items()],
        key=lambda e: e["timestamp"],
    )
    # One entry's JSON at a time: joined below they are json.dumps(error_list) to the byte, and its length is known
    # before anything is written (json.dumps writes ASCII only, so characters are bytes).
    texts = [json.dumps(e) for e in error_list]
    room = shared_data.error_state.size - 4          # SharedString keeps 4 bytes of length in front
    if sum(len(t) + 2 for t in texts) > room:        # an entry takes its text + 2: its ", ", or the two brackets
        texts = _cut_error_list(error_list, texts, room)
    shared_data.error_state.set("[" + ", ".join(texts) + "]")


def _cut_error_list(error_list, texts, room):
    """The entries' texts that fit in `room` bytes as one JSON list, still in the list's order (by timestamp).

    Which stay: hard errors before warnings, and in each group the oldest first (the first to latch is the cause;
    what follows from it comes later). Taken in that order, an entry that does not fit whole goes in without its
    description (the reader has the catalog's title by the key), and the list ends at the first that does not fit
    even so. So a warning is in the list only if every hard error is, and a single entry far too long never empties
    the list: an empty list reads as "no errors". RTI.log says how many are left out: one line in 10 s at most, with
    the number at that moment."""
    # A stable sort: inside each group the list's own order (by time) stays.
    by_priority = sorted(range(len(error_list)), key=lambda i: error_list[i].get("level") == "warning")
    kept = {}
    used = 0
    for i in by_priority:
        text = texts[i]
        if used + len(text) + 2 > room:
            text = json.dumps({**error_list[i], "description": ""})
            if used + len(text) + 2 > room:
                break
        kept[i] = text
        used += len(text) + 2
    left_out = len(texts) - len(kept)
    if left_out and _activity_rate_limiter.allow("error_list/cut", _ERROR_LIST_CUT_LOG_INTERVAL):
        logger.warning(f"error list: {left_out} of {len(texts)} latched entries left out, it no longer fits its "
                       f"{room + 4}-byte block (kept: hard errors first, the oldest first)")
    return [kept[i] for i in sorted(kept)]


def process_errors_tick(
    shared_data,
    Motor,
    Motor_errors_data,
    joint_num: int,
    clear_error_countdown: int,
    latched_errors: set,
    error_metadata: dict,
    active_CAN_gripper: int,
    current_mode,
    homing_ctrl,
    estop_active: bool,
    Gripper_data=None,
    exec_link_lost: bool = False,
    rti_link_lost: bool = False,
    loop_degraded: bool = False,
    loop_critical: bool = False,
    monitor_errors=(),
    monitor_warnings=(),
    driver_faults: bool = True,
    rti_errors=(),
    can_warnings=(),
    homing_errors=None,
    detail_of=None,
    config_warnings=(),
    estop_channel_fault: bool = False,
    disk_low: bool = False,
    process_hung: tuple = (),
    brake_first=None,
    clear_waits: bool = False,
    on_clear=None,
) -> tuple:
    """Run one tick of error processing in the RTI superloop.

    Handles the clear-error signal, settle countdown, error detection,
    homing invalidation, mode forcing, metadata bookkeeping, and
    shared-memory publishing in one call.

    Args:
        shared_data:            Shared memory module.
        Motor:                  List of SpectralCAN motor objects.
        Motor_errors_data:      Per-motor deques of error-poll dicts.
        joint_num:              Number of joints.
        clear_error_countdown:  Current countdown value (ticks remaining).
        latched_errors:         The current latched error set.
        error_metadata:         Dict of error key → metadata (timestamp, tick, …).
        active_CAN_gripper:     1 if a CAN gripper is configured, 0 if not.
        current_mode:           Current RobotMode value.
        homing_ctrl:            HomingController instance (needed to abort homing on error).
        estop_active:           Result of check_estop_active() — pre-computed by caller.
        estop_channel_fault:    gpio_handler.estop_channel_fault(), read after check_estop_active (review D15).
        Gripper_data:          Per-node deques of gripper CAN dicts.
        driver_faults:          False until the settle after RTI's start-up clear is over (check_errors).
        homing_errors:          {key: reason} — the homing failures the controller reported (2026-10-14): latched
                                as hard errors, the reason as their description and in the activity log. RTI passes
                                each once (latched in that call; the latch keeps it until Clear Errors).
        config_warnings:        Warning keys RTI's start found in the configuration (2026-11-15:
                                J{i}:KT_MISMATCH_WARNING) — passed every tick, so they show for the whole run.
        brake_first:            (mode, latched_errors) -> bool, or None (2026-12-12): asked while a hard error is
                                latched outside ACTIVE_ERROR; True keeps the mode this tick, its handler braking before
                                the hold (RTI passes brake_before_hold). None: ACTIVE_ERROR at once.
        clear_waits:            True while that brake runs: a Clear Errors waits until the brake has ended in
                                ACTIVE_ERROR, so a stopped program never stays behind in its mode. Since review V2
                                (2026-12-20) the signal is taken at once and what is latched then is noted (a fault
                                that latches during the brake stays); RTI's clear_errors command waits the same way
                                (request_clear). The one that waited is carried out the first tick the brake is over.
        on_clear:               on_clear(rearm), or None: called when a Clear Errors is carried out here — rearm =
                                RTI's command asked for the drives' fault captures to be armed again (RTI.py).

    Returns:
        (clear_error_countdown, latched_errors, error_metadata, current_mode)
    """
    clear_error_countdown = _handle_clear_signal(shared_data, Motor, Motor_errors_data, joint_num,
                                                 clear_error_countdown, Gripper_data, active_CAN_gripper,
                                                 latched_errors, quiet_bus=current_mode in MAINTENANCE_MODES,
                                                 waits=clear_waits, on_clear=on_clear)

    # ── Settle countdown: wipe latch only after N clean verification ticks ──
    clear_error_countdown, latched_errors = tick_clear_countdown(
        clear_error_countdown, latched_errors, shared_data,
    )

    # ── Detect errors ────────────────────────────────────────────────────────
    error_active, latched_errors = check_errors(
        shared_data, joint_num, latched_errors,
        estop_active=estop_active,
        active_CAN_gripper=active_CAN_gripper,
        exec_link_lost=exec_link_lost,
        rti_link_lost=rti_link_lost,
        loop_degraded=loop_degraded,
        loop_critical=loop_critical,
        monitor_errors=monitor_errors,
        monitor_warnings=monitor_warnings,
        driver_faults=driver_faults,
        rti_errors=rti_errors,
        can_warnings=can_warnings,
        homing_errors=homing_errors,
        config_warnings=config_warnings,
        estop_channel_fault=estop_channel_fault,
        disk_low=disk_low,
        process_hung=process_hung,
    )
    shared_data.rti["error_active"][0] = 1.0 if error_active else 0.0
    # rti['safety_violation'] (the status event's "safety" field) finally means something: 1 while
    # a safety-monitor error is latched.
    monitor_latched = any(k.rsplit(":", 1)[-1] in MONITOR_KEYS for k in latched_errors) if latched_errors else False
    shared_data.rti["safety_violation"][0] = 1.0 if monitor_latched else 0.0

    _invalidate_homing_on_errors(shared_data, latched_errors)
    current_mode = _apply_error_mode(shared_data, Motor, joint_num, homing_ctrl, current_mode, error_active,
                                     latched_errors, brake_first)
    if _update_error_metadata(shared_data, latched_errors, error_metadata, homing_errors, detail_of):
        _publish_error_list(shared_data, error_metadata)

    return clear_error_countdown, latched_errors, error_metadata, current_mode
