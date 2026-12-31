#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Filename: can_message_handlers.py
Author: Petar Crnjak
Company: Source Robotics
Date: 19.1.2026
Version: 1.0
Description: 
    CAN message reception and processing handlers.
    Unpacks CAN messages and stores data in appropriate data structures.

License: GNU General Public License v3.0
Contact: petar@source-robotics.com
"""
import logging
import math
import time
import numpy as np
from config.xml_parser import clamp_voltage_limit
from robotics.hall_check import HALL_CHECK_TRIGGER
from utility.data_init import (
    process_motor_data,
    process_gripper_data,
    process_motor_voltage,
    process_motor_errors,
    process_motor_temperature,
    process_motor_info,
    process_motor_kt
)

logger = logging.getLogger("rti.can")  # docs/logging.md "Logger names"
log_startup = logging.getLogger("rti.startup")  # docs/logging.md "Logger names"

# Safety bound on how many CAN frames one tick may drain. NOT a target: the RX loop exits on
# the first empty read, which in steady state is after ~8 frames (6 joints + gripper + 1
# round-robin poll reply). The headroom above that is what lets a backlog catch up — ~24
# surplus frames/tick clears a ~100-frame backlog in about 4 ticks. Sized so even a full
# catch-up tick stays inside budget: 32 x ~28 us/frame = ~0.9 ms of a 4 ms tick.
MAX_RX_FRAMES_PER_TICK = 32

# ==========================================================================
# CAN connection Safety and debug stuff 
# ==========================================================================

# NOTE  We look how old is our Motor_data based on the loop tick. If data is too old we do something (error, stop...)
#   This is different from receive ID because Receive id tells us we got NOTHING from that node ID while this will tell us 
#   we got no motor data (pos, speed, current) that is needed for normal robot operation. 
#   NOTE THIS CHECK HAS LOWER PRIORITY THEN CHECK RECEIVED IDS
def update_can_connection_status(
    *,
    Motor_data,
    Motor,
    shared_data,
    joint_num: int,
    active_CAN_gripper: int,
    warning_threshold: int = 10,
    error_threshold: int = 50,
    quiet_until=None,
):
    """
    Monitor CAN node health based on data age and received IDs.

    quiet_until (2026-11-16): per node, a tick before which its silence is not latched as CAN_NODE lost — a drive saving
    its config to flash (save_drive) does not answer for up to ~1 s; its live stale warning still shows.
    """

    current_tick = shared_data.rti["loop_tick"][0]

    # ---- Freshness-based checks ----
    # old_data_warning: live flag — auto-resets when fresh data arrives.
    #   Used to determine the live "connected/disconnected" status of each node.
    # CAN_node_connection_error: latched flag — only set to 1, never auto-cleared.
    #   Only zeroed when the user explicitly calls "Clear Errors".
    for i in range(joint_num + active_CAN_gripper):
        tick_diff = current_tick - Motor_data[i][-1]["tick"]

        if tick_diff >= warning_threshold:
            shared_data.rti["old_data_warning"][i] = 1
        else:
            shared_data.rti["old_data_warning"][i] = 0

        if tick_diff >= error_threshold and (quiet_until is None or current_tick >= quiet_until[i]):
            shared_data.rti["CAN_node_connection_error"][i] = 1
        # No else — CAN_node_connection_error is latched; only clear_errors() resets it.

    # ---- Gripper live connection status ----
    # Derived from old_data_warning (live, auto-resets) so the display recovers
    # immediately when the gripper reconnects, independent of the error latch.
    if active_CAN_gripper == 1:
        shared_data.rti["CAN_gripper_connected"][0] = (
            0 if shared_data.rti["old_data_warning"][joint_num] else 1
        )
    else:
        shared_data.rti["CAN_gripper_connected"][0] = 0

    # ---- Overall robot CAN connection status ----
    # Live indicator — uses old_data_warning (auto-resets when fresh data arrives)
    # so the badge recovers immediately when the robot reconnects.
    shared_data.rti['robot_can_connected'][0] = float(
        not np.any(shared_data.rti['old_data_warning'][:joint_num])
    )


def handle_motor_reconnect(
    *,
    shared_data,
    Motor,
    joint_num: int,
    active_CAN_gripper: int,
    startup_selfcheck: int,
    prev_old_data_warning,
    reload_last_tick,
    reload_pending,
    cooldown_ticks,
    motor_watchdog_rate,
    motor_velocity_limit,
    motor_Ilim,
    motor_KPP, motor_KP, motor_KD,
    motor_KPIQ, motor_KIIQ,
    motor_KPV, motor_KIV,
    motor_voltage_limit=None,
    gripper_watchdog_rate=5000,
    gripper_velocity_limit=None,
    gripper_Ilim=None,
    gripper_voltage_limit=None,
    gripper_KP=None, gripper_KD=None,
    gripper_KPIQ=None, gripper_KIIQ=None,
    gripper_KPV=None, gripper_KIV=None,
    gripper_KPP=None,
    limits_in_force=None,
    motor_speed_estimate_hz=None,
    motor_speed_estimate_kind=None,
    motor_setpoint_run_on_ms=None,
    motor_pd_speed_limit=None,
):
    """Reload motor/gripper config when a CAN node recovers after being stale.

    motor_pd_speed_limit (2026-12-26, utility/drive_speed_limit.py): each joint drive's own speed limit in torque and
    PD modes IN FORCE (parameter 101, motor ticks/s, NaN = not sent) — the freedrive value while the arm is in
    freedrive. A rebooted drive is back at what its flash holds, so the reload sends it again.

    motor_speed_estimate_hz (2026-12-01, TODO/gains_tuning_plan.md T8): the speed estimate in force per joint (Hz, NaN
    = not sent); motor_speed_estimate_kind (2026-12-03): its kind (parameter 50, NaN = not sent). A rebooted drive is
    back at its own estimate: both are sent BEFORE the gains, and the current gains go to both current loops after
    them (_reload_motor).

    motor_setpoint_run_on_ms (2026-12-10): each joint's setpoint run-on time (parameter 94, ms, NaN = not sent). The
    drive keeps it in RAM only — a rebooted one is back at 0 —, so the reload sends it again.

    limits_in_force (2026-11-18, TODO/review_2026-11-18.md B2): {node: (velocity limit, current limit)} — the last
    limits RTI SENT that node (RTI.py records every Send_Limits). The reload re-sends those, not the robot XML's: a
    40-200 ms dropout mid-homing used to give the joint its full current against the endstop, and a freed / Hall-check
    joint (0 mA) its full current under the user's hand. None / a node not in it: the XML's, as before.

    Detects stale→fresh edge on old_data_warning per node and re-sends
    watchdog, limits, and gains to that node only (motor_index=i, num_repeats=2).
    prev_old_data_warning is a numpy array updated in-place each call.
    Gated behind startup_selfcheck to avoid a redundant reload at boot.
    Runs on the RT tick, so num_repeats stays small: a reconnected node needs 14 frames.

    STORM GUARD (2026-10-01). A recovered node is marked pending; pending nodes are reloaded ONE PER TICK, each
    at most once per cooldown_ticks. Measured: when the other cores saturate memory, the CAN path (RP1 SPI)
    starves, every node flaps stale/fresh several times a second, and reloading all of them on every flap made
    one tick take 2 s. A reload is DEFERRED, never dropped: a driver that really lost power (and its config)
    still gets it, at most one cooldown late. reload_last_tick / reload_pending: per-node state (RTI owns it).

    Returns the node reloaded in this call, or None (2026-12-16): RTI then reads its settings back
    (utility/reconnect_check.py) and sets reload_pending again for a drive that does not hold them.
    """
    if startup_selfcheck != 1:
        return None

    tick = int(shared_data.rti['loop_tick'][0])
    nodes = joint_num + (1 if active_CAN_gripper else 0)
    for i in range(nodes):
        _cur_warn = int(shared_data.rti['old_data_warning'][i])
        if prev_old_data_warning[i] == 1 and _cur_warn == 0 and not reload_pending[i]:
            reload_pending[i] = True
            if tick - reload_last_tick[i] < cooldown_ticks:
                name = f"Motor J{i + 1}" if i < joint_num else "Gripper"
                logger.warning(f"{name} went stale and recovered again within "
                               f"{cooldown_ticks} ticks of its last config reload — next reload deferred "
                               f"(many nodes at once = a host-side CAN stall, e.g. memory starvation)")
        prev_old_data_warning[i] = _cur_warn

    for i in range(nodes):                          # serve ONE pending node per tick
        if (reload_pending[i] and int(shared_data.rti['old_data_warning'][i]) == 0
                and tick - reload_last_tick[i] >= cooldown_ticks):
            reload_pending[i] = False
            reload_last_tick[i] = tick
            if i < joint_num:
                vel, cur = motor_velocity_limit, motor_Ilim
                sent = (limits_in_force or {}).get(i)
                if sent is not None and None not in sent:
                    vel, cur = list(motor_velocity_limit), list(motor_Ilim)
                    vel[i], cur[i] = sent
                _reload_motor(i, shared_data, Motor, joint_num, motor_watchdog_rate, vel,
                              cur, motor_KPP, motor_KP, motor_KD, motor_KPIQ, motor_KIIQ, motor_KPV,
                              motor_KIV, motor_voltage_limit, motor_speed_estimate_hz, motor_speed_estimate_kind,
                              motor_setpoint_run_on_ms, motor_pd_speed_limit)
            else:
                g_vel, g_cur = gripper_velocity_limit, gripper_Ilim
                sent = (limits_in_force or {}).get(i)
                if sent is not None and None not in sent:
                    g_vel, g_cur = sent
                _reload_gripper(shared_data, Motor, joint_num, gripper_watchdog_rate, g_vel,
                                g_cur, gripper_voltage_limit, gripper_KP, gripper_KD, gripper_KPIQ,
                                gripper_KIIQ, gripper_KPV, gripper_KIV, gripper_KPP)
            return i
    return None


def send_brake_on_idle(Motor, nodes):
    """Make each drive in `nodes` BRAKE when idle — in RAM, never saved (2026-11-15).

    Firmware 110 SAVES brake-or-coast (parameter 18) and restores it at power-up: one coast saved by anyone (the
    Motor GUI's stop notch and a Save, a bench script) and J2 / J3 would drop at every stop, fault, homing idle step
    and flash. RTI asserts brake at its start and after a joint reconnects (a rebooted drive restores what it saved).
    Not in load_motor_configs: the tick-50/150/300 re-send block shares it and must not change. Firmware before 107
    has no IN_SETTINGS frame and ignores it."""
    # Sent BRAKE_SENDS times (review D12, 2026-11-20): one frame with no answer — a lost one left a saved coast in
    # force unnoticed. The setting is idempotent, so a repeat costs only bus time (6 joints x 3 frames ~ 2 ms at start).
    for _ in range(BRAKE_SENDS):
        for i in nodes:
            Motor[i].Send_Brake_Coast(True)


BRAKE_SENDS = 3


# The drive's speed estimate and both of its current loops (2026-12-01, TODO/gains_tuning_plan.md T8; firmware 110).
# Parameter 51 = the speed estimate's bandwidth (Hz; the drive's RAM). 11 / 12 = the current loop's Kp / Ki on BOTH
# axes — the config burst's current-gains frame (Send_Current_Gains) sets the torque (q) axis only; the d axis, which
# holds the d current at 0 against the motor's own coupling at speed, otherwise runs on whatever the drive saved
# (it cannot be read back).
PARAM_SPEED_ESTIMATE = 51
# Parameter 50 = the speed estimate's KIND (2026-12-03, TODO/loop_tuning_reevaluation_2026-12-02.md 2.1; the drive's
# RAM, 2 = the direct PLL at power-up): which speed the loops use (utility/drive_params.SPEED_EST_KINDS).
PARAM_SPEED_ESTIMATE_KIND = 50
SPEED_ESTIMATE_KIND_DIRECT = 2
PARAM_CURRENT_KP, PARAM_CURRENT_KI = 11, 12


def _given(values, i):
    """values[i] as a float, or None when there is none (no list, None, NaN)."""
    if values is None:
        return None
    v = values[i]
    if v is None or not math.isfinite(float(v)):
        return None
    return float(v)


def speed_estimate_frames(hz, kind):
    """The frames that set one joint's speed estimate: [(parameter, int value), ...] — its kind (50) and Hz (51),
    either None = not sent. In the order that never makes the estimate lag MORE in between (the tuner's rule,
    2026-12-02): to the direct PLL the kind first (then the Hz), to another kind the Hz first (then the kind) — a
    direct PLL at the old Hz lags less than a plain one at it. The firmware switches kinds bumplessly (the new PLL
    starts from the moving average)."""
    frames = []
    if hz is not None:
        frames.append((PARAM_SPEED_ESTIMATE, int(hz)))
    if kind is not None:
        if int(kind) == SPEED_ESTIMATE_KIND_DIRECT:
            frames.insert(0, (PARAM_SPEED_ESTIMATE_KIND, int(kind)))
        else:
            frames.append((PARAM_SPEED_ESTIMATE_KIND, int(kind)))
    return frames


def send_speed_estimates(Motor, nodes, speed_estimate_hz, speed_estimate_kind=None):
    """The speed estimate to each joint in `nodes` that has one: its Hz (parameter 51, `speed_estimate_hz[i]`) and its
    kind (parameter 50, `speed_estimate_kind[i]`, 2026-12-03), in speed_estimate_frames' order; NaN / None = not sent,
    the drive keeps its own. Sent BEFORE the joint's gains wherever they go — start, reconnect, set_pid_gains: a speed
    loop is tuned with its estimate (a fast current loop on the drive's default estimate oscillates — J5, 2026-11-30;
    J5's speed gain 0.04 buzzes on the direct PLL, 2026-12-03). One frame each, no answer: the start-up drive check
    reads them back. -> how many frames were sent."""
    sent = 0
    for i in nodes:
        for number, value in speed_estimate_frames(_given(speed_estimate_hz, i), _given(speed_estimate_kind, i)):
            Motor[i].Send_Parameter(number, value)
            sent += 1
    return sent


# Parameter 94 (firmware 111): for how long, at most, the drive lets its position setpoint run on at the commanded
# speed between two commands, ms (0 = it stands still; the drive's RAM, 0 at power-up, never stored by a save).
PARAM_SETPOINT_RUN_ON = 94


def send_setpoint_run_on(Motor, nodes, run_on_ms):
    """Each joint in `nodes` its setpoint run-on time (parameter 94, `run_on_ms[i]`, a whole number of ms; robot XML
    <setpoint_run_on_ms>, 2026-12-10); NaN / None = not sent, the drive keeps its own. At RTI's start and after a
    joint's reconnect: the drive keeps it in RAM only, and without it the setpoint stands still between RTI's
    commands — a staircase the drive's loop follows, a 250 Hz line in the motor current. One frame each, no answer:
    the start-up drive check reads it back. Firmware before 111 ignores the frame. -> how many frames were sent."""
    sent = 0
    for i in nodes:
        ms = _given(run_on_ms, i)
        if ms is not None:
            Motor[i].Send_Parameter(PARAM_SETPOINT_RUN_ON, int(ms))
            sent += 1
    return sent


# Parameter 101 (firmware 111): the speed above which the drive itself brakes its joint in torque and PD modes, motor
# ticks/s (0 = none). One number per drive for both modes; a save stores it.
PARAM_PD_SPEED_LIMIT = 101


def send_pd_speed_limits(Motor, nodes, limits):
    """Each joint in `nodes` its drive's own speed limit in torque and PD modes (parameter 101, `limits[i]`, whole
    motor ticks/s; 2026-12-26, utility/drive_speed_limit.py): the value IN FORCE — the robot XML's
    <drive_pd_speed_limit>, or its <drive_freedrive_speed_limit> while the arm is in freedrive; NaN / None = not sent,
    the drive keeps its own. At RTI's start and after a joint's reconnect: a drive that lost power is back at what its
    flash holds, and an RTI that stopped in freedrive left the freedrive value behind. One frame each, no answer: the
    drive checks read it back. -> how many frames were sent."""
    sent = 0
    for i in nodes:
        v = _given(limits, i)
        if v is not None:
            Motor[i].Send_Parameter(PARAM_PD_SPEED_LIMIT, int(v))
            sent += 1
    return sent


def send_current_gains_both_axes(Motor, nodes, KPIQ, KIIQ):
    """The current gains in force to BOTH current loops of each joint in `nodes` (parameters 11 / 12, two frames per
    joint, no answer: the start-up drive check reads them back)."""
    for i in nodes:
        Motor[i].Send_Parameter(PARAM_CURRENT_KP, float(KPIQ[i]))
        Motor[i].Send_Parameter(PARAM_CURRENT_KI, float(KIIQ[i]))


# The drives' identity for recognising the arm (2026-11-16, robotics/homing_arms.recognise_boards): parameter 86 = the
# board id (from the chip, never changes), 87 = a calibration id (new at every calibration, 0 = none). Firmware 109+.
PARAM_BOARD_ID = 86
PARAM_CALIBRATION_ID = 87
_PARAM_REPLY_CMD_ID = 38            # RESPOND_PARAMETER_ID: [number][value i32], or [number] alone (unknown number)


def request_board_ids(Motor, nodes):
    """Ask each drive in `nodes` for its board / calibration id, without waiting: the replies go through the normal
    receive path into the motor object (Motor[i].parameters) — after a reconnect a swapped drive reports its own. The
    old values are dropped first, so a drive that does not answer reads as unknown, never as the one before it."""
    for i in nodes:
        params = getattr(Motor[i], "parameters", None)
        if params is not None:
            params.pop(PARAM_BOARD_ID, None)
            params.pop(PARAM_CALIBRATION_ID, None)
        Motor[i].Send_Get_Parameter(PARAM_BOARD_ID)
        Motor[i].Send_Get_Parameter(PARAM_CALIBRATION_ID)


# 2026-11-28: a reconnect asks once and does not wait. When a third arm was plugged in, the CAN queue was full (nothing
# on the bus had acknowledged RTI's frames while no arm was connected) and J1-J3's requests were lost: their ids stayed
# unknown until RTI restarted. So every REASK_EVERY_TICKS (2 s), at REASK_PHASE (clear of the start-up bursts at ticks
# 50 / 150 / 300 and the shared-memory copy at % 500 == 3), a connected drive whose board id is still unknown is asked
# again: two frames per such drive, after the tick's commands.
REASK_EVERY_TICKS = 500
REASK_PHASE = 250
BOARD_ID_FIRMWARE = 109             # before 109 a drive has no board id: never asked again


def _drive_firmware(shared_data, i, joint_num):
    """The firmware node i reported (shared memory), 0 when not known yet."""
    try:
        if i < joint_num:
            return int(shared_data.motor['SOFTWARE_VERSION'][i])
        return int(shared_data.gripper['gripper_motor_sw_version'][0])
    except (KeyError, IndexError, TypeError, ValueError):
        return 0


def reask_board_ids(shared_data, Motor, joint_num, active_CAN_gripper):
    """Every REASK_EVERY_TICKS: ask each drive that answers (not stale) but whose board id is unknown, firmware 109+ or
    not known yet, for its board / calibration id again. Returns the nodes asked (an empty tuple on the other ticks:
    nothing is allocated on them — RTI calls this every tick)."""
    tick = int(shared_data.rti['loop_tick'][0])
    if tick % REASK_EVERY_TICKS != REASK_PHASE:
        return ()
    asked = []
    for i in range(joint_num + (1 if active_CAN_gripper else 0)):
        if int(shared_data.rti['old_data_warning'][i]) != 0:
            continue                                    # not answering now: its reconnect will ask
        params = getattr(Motor[i], "parameters", None)
        if params is None or PARAM_BOARD_ID in params:
            continue
        fw = _drive_firmware(shared_data, i, joint_num)
        if 0 < fw < BOARD_ID_FIRMWARE:
            continue
        Motor[i].Send_Get_Parameter(PARAM_BOARD_ID)
        Motor[i].Send_Get_Parameter(PARAM_CALIBRATION_ID)
        asked.append(i)
    return tuple(asked)


def board_ids_of(Motor, nodes):
    """({node: board id as 8 hex digits or None}, {node: calibration id or None}) from what the drives last answered."""
    from robotics.homing_arms import board_text
    boards, cals = {}, {}
    for i in nodes:
        params = getattr(Motor[i], "parameters", None) or {}
        boards[i] = board_text(params.get(PARAM_BOARD_ID))
        c = params.get(PARAM_CALIBRATION_ID)
        cals[i] = None if c is None else int(c)
    return boards, cals


def fetch_board_ids(motors, communication, nodes, timeout_s=0.3, retries=2):
    """RTI's start (2026-11-16): ask each node for its board and calibration id and wait for each answer, as the Kt
    fetch does. Returns board_ids_of(...). A node that does not answer (firmware before 109) reads as None."""
    for i in nodes:
        for number in (PARAM_BOARD_ID, PARAM_CALIBRATION_ID):
            _read_param_for_node(motors, communication, i, number, timeout_s, retries)
    return board_ids_of(motors, nodes)


def _read_param_for_node(motors, communication, node_id, number, timeout_s, retries):
    """Request one parameter of one node and wait for its answer (the library stores it in motor.parameters)."""
    m = motors[node_id]
    for _ in range(retries):
        _drain_pending_can_messages(communication)
        m.parameters.pop(number, None)
        m.unknown_parameter = None
        m.Send_Get_Parameter(number)
        deadline = time.perf_counter() + timeout_s
        while time.perf_counter() < deadline:
            message, msg_ID = communication.receive_can_messages(
                timeout=min(0.05, max(0.0, deadline - time.perf_counter())))
            if message is None or msg_ID is None or msg_ID[0] != node_id or msg_ID[1] != _PARAM_REPLY_CMD_ID:
                continue
            m.UnpackData(message, msg_ID)
            if number in m.parameters:
                return m.parameters[number]
            if m.unknown_parameter == number:
                return None
    return None


def _reload_motor(i, shared_data, Motor, joint_num, motor_watchdog_rate, motor_velocity_limit, motor_Ilim,
                  motor_KPP, motor_KP, motor_KD, motor_KPIQ, motor_KIIQ, motor_KPV, motor_KIV, motor_voltage_limit,
                  motor_speed_estimate_hz=None, motor_speed_estimate_kind=None, motor_setpoint_run_on_ms=None,
                  motor_pd_speed_limit=None):
    """Re-send one joint's config after it recovered (handle_motor_reconnect's storm guard decides when): its speed
    estimate FIRST — Hz and kind (T8; the kind 2026-12-03: a rebooted drive is back at its own, the direct PLL at 60
    Hz, and the gains may be tuned for another) —, the config, then the current gains to both current loops; last its
    setpoint run-on time (2026-12-10: a rebooted drive is back at 0) and its own speed limit in torque and PD modes
    (2026-12-26: back at what its flash holds; the value in force is sent)."""
    send_speed_estimates(Motor, (i,), motor_speed_estimate_hz, motor_speed_estimate_kind)
    load_motor_configs(Motor,
                       joint_num=joint_num,
                       watchdog_rate=motor_watchdog_rate,
                       velocity_limit=motor_velocity_limit,
                       current_limit=motor_Ilim,
                       KP=motor_KP, KD=motor_KD,
                       KPIQ=motor_KPIQ, KIIQ=motor_KIIQ,
                       KPV=motor_KPV, KIV=motor_KIV,
                       KPP=motor_KPP,
                       watchdog_action="Idle",
                       num_repeats=2,
                       motor_index=i,
                       voltage_limit=motor_voltage_limit)
    send_current_gains_both_axes(Motor, (i,), motor_KPIQ, motor_KIIQ)   # the d loop too (T8)
    send_brake_on_idle(Motor, (i,))      # a rebooted drive restores its SAVED brake-or-coast (firmware 110)
    request_board_ids(Motor, (i,))       # a swapped drive reports its own board (2026-11-16): read at the next homing
    send_setpoint_run_on(Motor, (i,), motor_setpoint_run_on_ms)   # parameter 94: RAM only, 0 after a reboot
    send_pd_speed_limits(Motor, (i,), motor_pd_speed_limit)       # parameter 101: the value in force (2026-12-26)
    write_motor_config_to_shared(
        shared_data, joint_num,
        KPP=motor_KPP, KPV=motor_KPV, KIV=motor_KIV,
        KPIQ=motor_KPIQ, KIIQ=motor_KIIQ,
        KP=motor_KP, KD=motor_KD,
        Ilim=motor_Ilim, velocity_limit=motor_velocity_limit,
        voltage_limit=motor_voltage_limit,
    )
    logger.info(f"Motor J{i+1} reconnected — config reloaded")   # one line per reload (was two, 2026-10-15)


def _reload_gripper(shared_data, Motor, joint_num, gripper_watchdog_rate, gripper_velocity_limit, gripper_Ilim,
                    gripper_voltage_limit, gripper_KP, gripper_KD, gripper_KPIQ, gripper_KIIQ, gripper_KPV,
                    gripper_KIV, gripper_KPP):
    """Re-send the gripper's config after it recovered (handle_motor_reconnect's storm guard decides when)."""
    load_gripper_configs(Motor,
                         joint_num=joint_num,
                         watchdog_rate=gripper_watchdog_rate,
                         velocity_limit=gripper_velocity_limit,
                         current_limit=gripper_Ilim,
                         KP=gripper_KP, KD=gripper_KD,
                         KPIQ=gripper_KPIQ, KIIQ=gripper_KIIQ,
                         KPV=gripper_KPV, KIV=gripper_KIV,
                         KPP=gripper_KPP,
                         watchdog_action="Idle",
                         num_repeats=2,
                         voltage_limit=gripper_voltage_limit)
    write_gripper_config_to_shared(
        shared_data,
        KPP=gripper_KPP, KPV=gripper_KPV, KIV=gripper_KIV,
        KPIQ=gripper_KPIQ, KIIQ=gripper_KIIQ,
        KP=gripper_KP, KD=gripper_KD,
        Ilim=gripper_Ilim, velocity_limit=gripper_velocity_limit,
        voltage_limit=gripper_voltage_limit,
    )
    request_board_ids(Motor, (joint_num,))   # 2026-11-28: a swapped gripper's own id (it kept the previous one's)
    logger.info("Gripper reconnected — config reloaded")   # one line per reload (was two, 2026-10-15)


def send_motor_commands(motors, joint_num, positions=None, speeds=None, currents=None, hall_joint=-1,
                        test_joint=-1, test_pos=None, test_speed=0):
    """Send data_pack_1 to all arm joints.

    All arrays are optional and indexed by joint (0..joint_num-1).
    Defaults (all None / 0):
      Position=None, Speed=None, Current=0  → motor brake/idle hold.

    Args:
        motors:    list of motor objects
        joint_num: number of arm joints to command
        positions: target position array or None
        speeds:    target speed array or None
        currents:  feedforward current/torque array or None (default 0 each)
        hall_joint: the joint in the Hall sensor check (robotics/hall_check.py) — it gets the Hall-index command at
                   speed 0 instead (its drive's current limit is 0 meanwhile); -1 = none
        test_joint: the joint in a test move (robotics/joint_test.py) — it gets Position=test_pos (raw ticks, None =
                   not yet), Speed=test_speed, Current=0 instead; -1 = none
    """
    for i in range(joint_num):
        if i == hall_joint:
            motors[i].Send_data_pack_HALL(Speed=0, trigger_value=HALL_CHECK_TRIGGER)
            continue
        if i == test_joint:
            motors[i].Send_data_pack_1(Position=test_pos, Speed=int(test_speed), Current=0)
            continue
        motors[i].Send_data_pack_1(
            Position=int(positions[i]) if positions is not None else None,
            Speed=int(speeds[i])    if speeds    is not None else None,
            Current=int(currents[i]) if currents is not None else 0,
        )

def send_motor_commands_pd(motors, joint_num, positions, speeds, currents=None, hall_joint=-1,
                           test_joint=-1, test_pos=None, test_speed=0):
    """Send data_pack_PD to all arm joints (PD impedance control mode).

    Unlike data_pack_1, the firmware uses its on-board KP/KD gains to compute
    torques directly from the position and speed errors — no integral term.

    Args:
        motors:    list of motor objects
        joint_num: number of arm joints to command
        positions: target position array (required, ticks)
        speeds:    target speed array (required, ticks/s)
        currents:  feedforward current/torque array or None (default 0 each)
        hall_joint, test_joint, test_pos, test_speed: as in send_motor_commands
    """
    for i in range(joint_num):
        if i == hall_joint:
            motors[i].Send_data_pack_HALL(Speed=0, trigger_value=HALL_CHECK_TRIGGER)
            continue
        if i == test_joint:
            motors[i].Send_data_pack_1(Position=test_pos, Speed=int(test_speed), Current=0)
            continue
        motors[i].Send_data_pack_PD(
            Position=int(positions[i]),
            Speed=int(speeds[i]),
            Current=int(currents[i]) if currents is not None else 0,
        )


# How many consecutive action=0 packs announce "go idle" to the gripper firmware before
# we fall back to silent empty polls. More than one because the send layer swallows TX
# errors, and a single lost frame would strand the gripper holding position.
GRIPPER_IDLE_PACK_REPEATS = 3


def send_gripper_commands(motors, dummy_device, active_gripper, joint_num,
                          ctrl_mode=1, gripper_state=None, calibrated=True):
    """2. Handles gripper CAN messages or dummy timing messages.

    Args:
        active_gripper: 1 if a CAN gripper is configured, 0 otherwise.
        ctrl_mode:      1 = motor mode (idle ping), 2 = firmware mode (always
                        Send_gripper_data_pack with activate forced to 1).
        gripper_state:  dict for firmware mode with keys position, speed,
                        current, action, estop, release_dir.

    Motor mode falls back to Send_data_pack_1(Current=0), same as the arm
    motors in IDLE, which keeps the bus / watchdog alive without clearing
    latched firmware errors.
    """
    if active_gripper == 1:
        # Mirror the firmware's OWN gate, do not guess at it. motor_control.cpp runs the
        # position/velocity path only when
        #     action_status == 1 && calibrated && activated && I_AM_GRIPPER
        # so BOTH action=0 and an uncalibrated gripper land in its "Idle or disabled"
        # else-branch. Keying only on `action` would leave the boot case buzzing, because
        # at boot the gripper has not calibrated yet and no value of `action` changes that.
        _gripper_idle = (gripper_state is None
                         or not int(gripper_state.get('action', 0))
                         or not calibrated)
        if ctrl_mode == 2 and gripper_state is not None and _gripper_idle \
                and gripper_state.get('_idle_repeats', 0) > 0:
            # GOING idle: the firmware must be TOLD once, then left alone.
            #
            # The empty pack below cannot carry action=0 — communication_CAN.cpp only
            # assigns Gripper.action_status inside its len==5 branch, and nothing else
            # in the firmware ever clears it. So if we dropped straight to empty polls
            # after a move, the driver would keep action_status=1, keep running
            # Gripper_mode() (Controller_mode stays 6) and HOLD POSITION FOREVER —
            # Stop would silently stop working.
            #
            # So send a real pack with action forced to 0. That puts the firmware in
            # its "Idle or disabled" branch: velocity 0, SLEEP and RESET LOW, output
            # stage disabled — a genuinely limp gripper. Repeated a few ticks because
            # a lost frame here would strand it holding (the send layer swallows TX
            # errors), and a handful of ticks is a click, not an audible tone.
            motors[joint_num].Send_gripper_data_pack(
                position_=int(gripper_state.get('position', 0)) & 0xFF,
                speed_=int(gripper_state.get('speed', 0)) & 0xFF,
                current_=int(gripper_state.get('current', 0)),
                activate_=1,
                action_=0,
                ESTOP_=int(gripper_state.get('estop', 0)) & 0x1,
                Release_dir_=int(gripper_state.get('release_dir', 0)) & 0x1,
            )
            gripper_state['_idle_repeats'] = gripper_state.get('_idle_repeats', 0) - 1
        elif ctrl_mode == 2 and gripper_state is not None and _gripper_idle:
            # ALREADY idle — the firmware knows. Hold with the empty poll.
            #
            # Streaming a full 5-byte pack with action=0 makes the driver BUZZ, and
            # the firmware shows exactly why. Two places fight each other at the
            # loop rate:
            #   communication_CAN.cpp IN_GRIPPER_DATA_PACK, len==5 branch: on every
            #     pack it drives SLEEP and RESET HIGH — the driver stage is ENABLED.
            #   motor_control.cpp gripper control, the `else` at "Idle or disabled"
            #     (action_status==0): sets velocity 0 then drives SLEEP and RESET
            #     LOW — the driver stage is DISABLED.
            # So at 250 Hz the output stage is enabled by the CAN handler and
            # disabled by the control loop, over and over. That toggle is the buzz.
            # It stops the instant a real Open/Close arrives because action becomes
            # 1 and the control loop takes the position/velocity path instead.
            #
            # The empty (zero-length) pack is the firmware's own designed no-op for
            # this: its len==0 branch still sets watchdog_reset=1 (so the watchdog
            # stays fed), leaves Controller_mode alone, touches no setpoint, marks
            # Same_command=true so At_position is not reset, and still replies via
            # Gripper_pack_data() so telemetry keeps flowing. Critically it does NOT
            # raise SLEEP/RESET, so the stage stays quietly disabled — which is the
            # state action=0 was always asking for.
            motors[joint_num].Send_gripper_data_pack()
        elif ctrl_mode == 2 and gripper_state is not None:
            # Active command. Re-arm the idle handshake so that whenever this command
            # ends, the firmware is told once rather than left holding.
            gripper_state['_idle_repeats'] = GRIPPER_IDLE_PACK_REPEATS
            motors[joint_num].Send_gripper_data_pack(
                position_=int(gripper_state.get('position', 0)) & 0xFF,
                speed_=int(gripper_state.get('speed', 0)) & 0xFF,
                current_=int(gripper_state.get('current', 0)),
                activate_=1,
                action_=int(gripper_state.get('action', 0)) & 0x1,
                ESTOP_=int(gripper_state.get('estop', 0)) & 0x1,
                Release_dir_=int(gripper_state.get('release_dir', 0)) & 0x1,
            )
        else:
            motors[joint_num].Send_data_pack_1(Position=None, Speed=None, Current=0)
    else:
        # Dummy data keeps loop timing consistent (prevents 1ms jitter)
        dummy_device.Send_Respond_Ping()

def _job_turn(state) -> bool:
    """Every other call True: the share of the free poll slots the on-demand jobs get (the telemetry keeps the rest)."""
    state["job_turn"] = not state.get("job_turn", False)
    return state["job_turn"]


def handle_polling_and_overrides(motors, state, joint_num, active_CAN_gripper=0):
    """3. Round-robin health polling, and the drive jobs that share its turn (parameter reads, fault captures,
    sounds). Includes the gripper motor in the round-robin when active_CAN_gripper=1.

    The name keeps "overrides" for its callers and the hot-path table; the override queue it ran first was removed
    2026-11-23 (review F11: nothing ever put anything in it)."""

    # --- Handle Round-Robin Status Polling ---
    total_motors = joint_num + active_CAN_gripper  # includes gripper motor when present
    state["device_info_counter"] += 1
    params = state.get("params")                   # a drive-parameter read on demand (utility/drive_params.py)
    if params is not None and params.active:
        params.collect(motors)
    capture = state.get("capture")                 # a drive's own recording of a fault (utility/drive_capture.py)
    if capture is not None:
        capture.step(motors)
    sound = state.get("sound")                     # sound through the motors (utility/sound.py)
    table = state.get("table")                     # a drive's encoder table written or read (utility/encoder_table.py)
    if table is not None and table.active:
        table.step(motors)
    step = state["step"]
    idx = state["joint_index"]

    # Sweep Window for Device Info (1000 to 1000+N)
    if 1000 <= state["device_info_counter"] < (1000 + total_motors):
        motors[idx].Send_Respond_Device_Info()
        if state["device_info_counter"] == (1000 + total_motors - 1):
            state["device_info_counter"] = 0
    # The same sweep for each drive's identity (2026-11-16; firmware 109+, older firmware does not answer): the library
    # decodes the reply into the motor object (identity_flags: brake on idle, gripper mode, ...), and
    # data/update_shared_data.py copies what the dashboard shows.
    elif 500 <= state["device_info_counter"] < (500 + total_motors):
        motors[idx].Send_Respond_Identity()
    elif ((params is not None and params.queue) or (capture is not None and capture.queue)
          or (sound is not None and sound.queue) or (table is not None and table.queue)) and _job_turn(state):
        # A drive-parameter read (2026-11-16) or a drive capture's requests (2026-11-17): every other free poll slot
        # sends ONE of their requests instead of a telemetry request — the frames per tick stay what they are; the
        # answers come through the normal receive path. The round robin waits for the next tick, so every drive keeps
        # its telemetry (at half the rate meanwhile). Sound (2026-11-17) first — a tune is a few frames and should
        # sound when it is asked for; then the parameter read; then the capture; then an encoder table (2026-12-10).
        if sound is not None and sound.queue:
            sound.send_next(motors)
        elif params is not None and params.queue:
            params.send_next(motors)
        elif capture is not None and capture.queue:
            capture.send_next(motors)
        else:
            table.send_next(motors)
        return
    else:
        # Normal Telemetry
        if step == 0:
            motors[idx].Send_Respond_Temperature()
        elif step == 1:
            motors[idx].Send_Respond_Voltage()
        elif step == 2:
            motors[idx].Send_Respond_State_of_Errors()

    # Advance indices
    state["joint_index"] += 1
    if state["joint_index"] >= total_motors:
        state["joint_index"] = 0
        if state["device_info_counter"] != 0:
            state["step"] = (state["step"] + 1) % 3


# ==========================================================================
# Motor Configuration Pre-loading
# ==========================================================================

def load_motor_configs(
    Motor,
    joint_num: int,
    watchdog_rate,
    velocity_limit,
    current_limit,
    KP, KD, KPIQ, KIIQ, KPV, KIV, KPP,
    watchdog_action="Idle",
    num_repeats: int = 2,
    motor_index: int = None,
    voltage_limit=None,
    pace_s: float = 0.0,
):
    """
    Pre-load motor driver configurations (watchdog, limits, gains).
    All per-motor parameters must be array-like of length joint_num.

    motor_index: if set, only reload config for that one joint index.
                 If None (default), reload all joints.
    voltage_limit: per-motor voltage limit in mV (0 = use VBUS), or None to not send it at all.
                 Its own CAN command, so a driver whose firmware predates it simply ignores the
                 frame — it cannot corrupt the other config messages. Config-time only, so it
                 adds no per-tick bus load.
    pace_s: seconds to sleep after each message-type loop (0 = no pacing).
                 The CAN library SWALLOWS send failures, so overflowing the socketcan TX
                 queue (~270 frames of skb budget) silently DROPS frames — and an all-joints
                 load is ~170 frames enqueued in microseconds against a 1 Mbit bus that
                 drains ~10/ms. Pacing per message-type loop (len(targets) frames) bounds
                 the queue at ~a dozen frames. Boot passes ~0.0005; in-loop callers MUST
                 keep 0 (a sleep here blows the 4 ms tick) — their bursts are either too
                 small to overflow or idempotent re-sends of already-loaded config.
    """
    targets = [motor_index] if motor_index is not None else range(joint_num)

    def _pace():
        if pace_s > 0:
            time.sleep(pace_s)

    for repeat in range(num_repeats):
        logger.info(f"Configuration pass {repeat + 1}/{num_repeats}")

        for i in targets:
            Motor[i].Send_Watchdog(_rate=int(watchdog_rate[i]), _action=watchdog_action)
        _pace()

        for i in targets:
            Motor[i].Send_Limits(Velocity_limit=int(velocity_limit[i]), Current_limit=int(current_limit[i]))
        _pace()

        if voltage_limit is not None:
            for i in targets:
                # Final guarantee: whatever the caller passed, only 0 (use VBUS) or a value at/above
                # the floor reaches the wire. Callers upstream clamp too — this is what makes it a rule.
                Motor[i].Send_Voltage_Limit(
                    Voltage_limit=int(clamp_voltage_limit(voltage_limit[i])))
            _pace()

        for i in targets:
            Motor[i].Send_PD_Gains(KP=float(KP[i]), KD=float(KD[i]))
        _pace()

        for i in targets:
            Motor[i].Send_Current_Gains(KPIQ=float(KPIQ[i]), KIIQ=float(KIIQ[i]))
        _pace()

        for i in targets:
            Motor[i].Send_Velocity_Gains(KPV=float(KPV[i]), KIV=float(KIV[i]))
        _pace()

        for i in targets:
            Motor[i].Send_Position_Gains(KPP=float(KPP[i]))
        _pace()

    logger.info("Motor configuration complete")


def write_motor_config_to_shared(shared_data, joint_num, KPP, KPV, KIV, KPIQ, KIIQ, KP, KD, Ilim,
                                 velocity_limit, voltage_limit=None):
    """Write the currently active per-joint PID gains and limits to shared memory.

    Call this after every load_motor_configs() so the GUI always reflects what
    is actually loaded on the motor drivers.

    voltage_limit: mV per joint, or None to leave the mirrored value untouched.
    """
    shared_data.motor_config['cfg_KPP'][:joint_num]            = KPP[:joint_num]
    shared_data.motor_config['cfg_KPV'][:joint_num]            = KPV[:joint_num]
    shared_data.motor_config['cfg_KIV'][:joint_num]            = KIV[:joint_num]
    shared_data.motor_config['cfg_KPIQ'][:joint_num]           = KPIQ[:joint_num]
    shared_data.motor_config['cfg_KIIQ'][:joint_num]           = KIIQ[:joint_num]
    shared_data.motor_config['cfg_KP'][:joint_num]             = KP[:joint_num]
    shared_data.motor_config['cfg_KD'][:joint_num]             = KD[:joint_num]
    shared_data.motor_config['cfg_Ilim'][:joint_num]           = Ilim[:joint_num]
    shared_data.motor_config['cfg_velocity_limit'][:joint_num] = velocity_limit[:joint_num]
    if voltage_limit is not None:
        shared_data.motor_config['cfg_voltage_limit'][:joint_num] = voltage_limit[:joint_num]


def write_gripper_config_to_shared(shared_data, KPP, KPV, KIV, KPIQ, KIIQ, KP, KD, Ilim,
                                   velocity_limit, voltage_limit=None):
    """Write the currently active gripper PID gains and limits to shared memory."""
    shared_data.motor_config['cfg_gripper_KPP'][0]            = float(KPP)
    shared_data.motor_config['cfg_gripper_KPV'][0]            = float(KPV)
    shared_data.motor_config['cfg_gripper_KIV'][0]            = float(KIV)
    shared_data.motor_config['cfg_gripper_KPIQ'][0]           = float(KPIQ)
    shared_data.motor_config['cfg_gripper_KIIQ'][0]           = float(KIIQ)
    shared_data.motor_config['cfg_gripper_KP'][0]             = float(KP)
    shared_data.motor_config['cfg_gripper_KD'][0]             = float(KD)
    shared_data.motor_config['cfg_gripper_Ilim'][0]           = float(Ilim)
    shared_data.motor_config['cfg_gripper_velocity_limit'][0] = float(velocity_limit)
    if voltage_limit is not None:
        shared_data.motor_config['cfg_gripper_voltage_limit'][0] = float(voltage_limit)


def load_gripper_configs(
    Motor,
    joint_num: int,
    velocity_limit,
    current_limit,
    KP, KD,
    KPIQ, KIIQ,
    KPV, KIV,
    KPP,
    watchdog_rate: int = 5000,
    watchdog_action: str = "Idle",
    num_repeats: int = 2,
    voltage_limit=None,
    pace_s: float = 0.0,
):
    """
    Pre-load gripper motor driver configuration over CAN.

    The gripper motor sits at CAN ID = joint_num (right after the last joint).
    Only call this when active_CAN_gripper == 1.

    Args:
        Motor (list): Motor objects list (gripper is at index joint_num).
        joint_num (int): Number of arm joints — also the CAN ID of the gripper.
        velocity_limit: Maximum gripper motor velocity.
        current_limit: Maximum gripper motor current (mA).
        KP, KD: Position loop PD gains.
        KPIQ, KIIQ: Current loop PI gains.
        KPV, KIV: Velocity loop PI gains.
        KPP: Position loop P gain.
        watchdog_rate (int): Watchdog timeout in ms (default 5000).
        watchdog_action (str): Action on watchdog timeout (default "Idle").
        num_repeats (int): Number of config upload passes for reliability.
        voltage_limit: Gripper voltage limit in mV (0 = use VBUS), or None to not send it.
            Its own CAN command — firmware that predates it just ignores the frame.
        pace_s: seconds to sleep after each repeat pass (7 frames), 0 = no pacing.
            See load_motor_configs — same silent-TX-drop hazard; this burst is small
            (~28 frames) but at boot it rides the TAIL of the all-joints blast, exactly
            where the queue tips over. Boot passes ~0.0005; in-loop callers keep 0.
    """
    gripper_motor = Motor[joint_num]

    def _pace():
        if pace_s > 0:
            time.sleep(pace_s)

    for repeat in range(num_repeats):
        logger.info(f"Gripper configuration pass {repeat + 1}/{num_repeats}")

        gripper_motor.Send_Watchdog(_rate=watchdog_rate, _action=watchdog_action)

        gripper_motor.Send_Limits(
            Velocity_limit=int(velocity_limit),
            Current_limit=int(current_limit)
        )

        if voltage_limit is not None:
            gripper_motor.Send_Voltage_Limit(
                Voltage_limit=int(clamp_voltage_limit(voltage_limit)))

        gripper_motor.Send_PD_Gains(
            KP=float(KP),
            KD=float(KD)
        )

        gripper_motor.Send_Current_Gains(
            KPIQ=float(KPIQ),
            KIIQ=float(KIIQ)
        )

        gripper_motor.Send_Velocity_Gains(
            KPV=float(KPV),
            KIV=float(KIV)
        )

        gripper_motor.Send_Position_Gains(KPP=float(KPP))
        _pace()

    logger.info("Gripper configuration complete")

# ==========================================================================
# Main CAN Reception Loop
# ==========================================================================

def drain_can_discard(communication, max_frames=64):
    """Read pending CAN frames and throw them away. Returns the count dropped.

    Used while RTI is silent in FLASHING mode. Two reasons it must DISCARD
    rather than simply not read:

    1. Bootloader page-data frames use CAN ID (board_id << 7) | seq, which
       decodes in the Spectral application protocol as node=board_id with
       command ids 0-63 — they look exactly like telemetry from a real motor
       and would be unpacked as such, writing garbage into shared memory.
    2. Not reading at all lets the socket's RX buffer fill with tens of
       thousands of flash frames, which would then be processed as stale
       telemetry for many ticks after the flash finished.

    max_frames bounds the work per tick: ~6000 frames/s of flash traffic at a
    250 Hz loop is ~24 frames/tick, so 64 keeps up with headroom.
    """
    dropped = 0
    for _ in range(max_frames):
        message, _ = communication.receive_can_messages(timeout=0)
        if message is None:
            break
        dropped += 1
    return dropped


def receive_and_process_can_messages(communication, Motor, Motor_data, Gripper_data,
                                     Motor_temperature_data, Motor_voltage_data,
                                     Motor_errors_data, Motor_info_data,
                                     Motor_Kt_data,
                                     joint_num, active_CAN_gripper, loop_tick_cnt,
                                     received_ids, latest_commands_id,
                                     node_error_bits=None, frame_age_out=None, data_reply_count_out=None,
                                     receive=None, buffer_frame=None):
    """
    Receive and process CAN messages from all motors.
    
    Args:
        communication: CAN communication object
        Motor (list): List of motor objects
        Motor_data (dict): Motor data deques
        Gripper_data (dict): Gripper data deques
        Motor_temperature_data (dict): Temperature data deques
        Motor_voltage_data (dict): Voltage data deques
        Motor_errors_data (dict): Error data deques
        Motor_info_data (dict): Info data deques
        joint_num (int): Number of joints
        active_CAN_gripper (int): 1 if gripper active, 0 otherwise
        loop_tick_cnt (int): Current loop tick counter
        received_ids (np.array): Array to mark received IDs
        latest_commands_id (np.array): Array to store latest command IDs
        data_reply_count_out (list): if given, filled with the number of data replies (DATA_PACK 3 / 5 / 7, and the
            Hall-index reply 32 of a joint in the Hall sensor check) read
            from each joint this tick (2026-10-12: utility/can_reply_monitor.py counts the ticks that got none)
        receive (callable): if given, used instead of communication.receive_can_messages — the same
            (message, (node, command, error_bit)) contract; option B passes hardware/can_hardware.FastCanReader's
            (2026-10-12)
        buffer_frame (callable): if given, called with (node, the frame's data) for every buffer answer (command 42):
            the encoder table a host writes is buffer 5, decoded here whatever the library's version (1.24 decodes
            it too, into encoder_staged; 1.22 did not) (utility/encoder_table.py TableJob.on_frame, 2026-12-10)

    Returns:
        tuple: (Hall_index, received_ids, latest_commands_id)
    """
    Hall_index = 0
    additional_pin2 = 0
    Edge_detect = 0
    # (the old fixed read count, joint_num + 1 + 1 + active_CAN_gripper, is gone — the loop
    #  below drains until the socket is empty instead of guessing how many frames to expect)

    # FRAME AGE: how long a frame sat in the kernel buffer before RTI got to it. python-can's
    # socketcan backend sets SO_TIMESTAMPNS, so message.timestamp is the KERNEL arrival time
    # (CLOCK_REALTIME, same domain as time.time()) — not the moment userspace read it. So this
    # measures ingest lag directly: a few ms means the bus view is current; 100 ms+ means this
    # loop is behind and RTI is acting on the past, which no amount of PID tuning can fix.
    # One clock read per TICK (not per frame): ~139 ns, and nothing is allocated.
    _now = time.time()
    _age_max = 0.0
    _age_min = None     # None until a frame arrives; distinguishes "no frames" from "age 0"
    if data_reply_count_out is not None:
        for _j in range(len(data_reply_count_out)):
            data_reply_count_out[_j] = 0

    # DRAIN-WITH-CAP. The old loop read a FIXED loop_range-1 (= 8) frames with a 0.8 ms
    # blocking timeout, which broke in two ways, both measured on this arm:
    #
    #   Staleness — 8 reads/tick against ~8 arrivals/tick is exactly break-even, so a backlog
    #   formed once (a boot burst, one slow tick) could never drain. RTI ran ~50 ms behind the
    #   bus while an independent socket on the same wire saw frames 0.023 ms old. Every
    #   measurement, every error bit and every commanded-vs-actual comparison was that stale.
    #
    #   Blocking — on a momentarily empty socket each read waited the full timeout. Profiled
    #   at can_receive_process max = 6.512 ms, in a 4 ms budget. That is the disconnect-test
    #   overrun: the loop got MOST expensive exactly when hardware was failing.
    #
    # Reading until empty fixes both: timeout=0 never waits, and the cap gives ~24 frames/tick
    # of surplus so an existing backlog clears in a few ticks and then stays clear. The cap is
    # a safety bound, not a target — steady state exits on the first empty read after ~8
    # frames. Worst case 32 reads x ~28 us = ~0.9 ms, so a catch-up tick still fits the budget.
    _receive = communication.receive_can_messages if receive is None else receive
    for _ in range(MAX_RX_FRAMES_PER_TICK):
        message, msg_ID = _receive(timeout=0)
        if message is None:
            break       # socket drained — nothing more waiting this tick

        # An error, remote or extended frame is no drive's reply (2026-11-15). The socket delivers the bus's error
        # frames, and their id bits read as a node and a command (a bus-off, 0x040, as node 0's Hall reply): they were
        # counted as J1's replies, and with Spectral_BLDC 1.21 (its UnpackData returns early on them) the dispatch
        # below would act on J1's previous frame. Skipped before any accounting; the bus errors themselves show in the
        # interface's counters (hardware/can_health.py).
        if msg_ID is not None and not (message.is_error_frame or message.is_remote_frame or message.is_extended_id):
            _age = _now - message.timestamp
            if _age > _age_max:
                _age_max = _age
            if _age_min is None or _age < _age_min:
                _age_min = _age
            node_id = msg_ID[0]
            command_id = msg_ID[1]
            error_bit = msg_ID[2]
            
            # Mark ID as received
            if 0 <= node_id < len(Motor):
                received_ids[node_id] = 1
                latest_commands_id[node_id] = command_id
                # Capture the node's live fault bit HERE, before the command dispatch below sorts
                # payloads into their per-type deques. error_bit rides the CAN ID, so this is
                # valid for every reply from every node — including the gripper in either mode,
                # whose two modes reply with different payloads (gripper status vs DATA_PACK)
                # and so would otherwise only refresh one of two different deques.
                if node_error_bits is not None:
                    node_error_bits[node_id] = error_bit
                # 32: a Hall-index reply — the per-tick reply of a joint in the Hall sensor check (robotics/hall_check.py)
                if data_reply_count_out is not None and command_id in (3, 5, 7, 32) \
                        and node_id < len(data_reply_count_out):
                    data_reply_count_out[node_id] += 1
                
                # Unpack data
                Motor[node_id].UnpackData(message, msg_ID)
                if command_id == 42 and buffer_frame is not None:      # a buffer answer (rare: a table job only)
                    buffer_frame(node_id, message.data)

                # Process based on command ID
                Hall_index, additional_pin2, Edge_detect = process_can_message(
                    Motor[node_id], node_id, command_id, error_bit,
                    Motor_data, Gripper_data,
                    Motor_temperature_data, Motor_voltage_data,
                    Motor_errors_data, Motor_info_data,
                    Motor_Kt_data,
                    loop_tick_cnt, Hall_index, additional_pin2, Edge_detect
                )
    
    # [0] = worst age this tick, [1] = best. The SPREAD is what makes the number readable:
    #   min ~= max, both large  -> every frame is stale = a genuine receive backlog
    #   min small, max large    -> most frames are current and one CLASS of frame is old
    #                              (e.g. a round-robin poll reply that only comes every ~21
    #                              ticks), which is not a backlog at all.
    # 0.0 if no frame arrived — a silent bus is not "fresh", but CAN_LOST / old_data_warning
    # already cover that case.
    if frame_age_out is not None:
        frame_age_out[0] = _age_max
        frame_age_out[1] = _age_min if _age_min is not None else 0.0
        if len(frame_age_out) > 2:
            frame_age_out[2] = _now          # when this read ran (telemetry can_read_t, 2026-10-12)

    return Hall_index, additional_pin2, Edge_detect, received_ids, latest_commands_id


# ==========================================================================
# Message Processing by Command ID
# ==========================================================================

def process_can_message(motor_obj, node_id, command_id, error_bit,
                       Motor_data, Gripper_data,
                       Motor_temperature_data, Motor_voltage_data,
                       Motor_errors_data, Motor_info_data,
                       Motor_Kt_data,
                       loop_tick_cnt, Hall_index, additional_pin2, Edge_detect):
    """
    Process a single CAN message based on its command ID.
    
    Args:
        motor_obj: Motor object that received the message
        node_id (int): CAN node ID
        command_id (int): CAN command ID
        error_bit (int): Error bit from message
        Motor_data (dict): Motor data deques
        Gripper_data (dict): Gripper data deques
        Motor_temperature_data (dict): Temperature data deques
        Motor_voltage_data (dict): Voltage data deques
        Motor_errors_data (dict): Error data deques
        Motor_info_data (dict): Info data deques
        loop_tick_cnt (int): Current loop tick
        Hall_index (int): Current Hall sensor index
        additional_pin2 (int): Current state of additional_pin2 (bit 1 of Hall data byte)
    
    Returns:
        tuple: (Hall_index, additional_pin2)
    """
    # Check DLC warning
    if motor_obj.DLC_warrning == 1:
        return Hall_index, additional_pin2, Edge_detect
    
    # DATA_PACK messages (3, 5, 7)
    if command_id in [3, 5, 7]:
        process_motor_data(
            Motor_data, node_id,
            motor_obj.position,
            motor_obj.speed,
            motor_obj.current,
            motor_obj.timestamp,
            command_id,
            loop_tick_cnt,
            error_bit
        )
    
    # RESPOND_DATA_HALL (32)
    elif command_id == 32:
        process_motor_data(
            Motor_data, node_id,
            motor_obj.position,
            0, 0,  # Speed and current not in hall message
            motor_obj.timestamp,
            command_id,
            loop_tick_cnt,
            error_bit
        )
        Hall_index = motor_obj.HALL_trigger
        additional_pin2 = motor_obj.additional_pin2
        Edge_detect = motor_obj.hall_index if motor_obj.hall_index is not None else 0  # 0=no edge, 1=edge triggered
        #pin_state
    
    # RESPOND_GRIPPER_DATA_PACK (60)
    elif command_id == 60:
        process_gripper_data(
            Motor_data, Gripper_data, node_id,
            motor_obj.gripper_position,
            motor_obj.gripper_current,
            motor_obj.timestamp,
            motor_obj.gripper_activated,
            motor_obj.gripper_action_status,
            motor_obj.gripper_object_detection,
            motor_obj.gripper_temperature_error,
            motor_obj.gripper_timeout_error,
            motor_obj.gripper_estop_error,
            motor_obj.gripper_calibrated,
            command_id,
            loop_tick_cnt,
            error_bit
        )
    
    # SEND_RESPOND_VOLTAGE (24)
    elif command_id == 24:
        process_motor_voltage(
            Motor_voltage_data, node_id,
            motor_obj.voltage,
            motor_obj.timestamp,
            command_id,
            loop_tick_cnt,
            error_bit
        )
    
    # SEND_RESPOND_STATE_OF_ERRORS (26)
    elif command_id == 26:
        process_motor_errors(
            Motor_errors_data, node_id,
            motor_obj.error,
            motor_obj.temperature_error,
            motor_obj.encoder_error,
            motor_obj.vbus_error,
            motor_obj.driver_error,
            motor_obj.velocity_error,
            motor_obj.current_error,
            motor_obj.estop_error,
            motor_obj.watchdog_error,
            motor_obj.calibrated,
            motor_obj.activated,
            motor_obj.timestamp,
            command_id,
            loop_tick_cnt,
            error_bit
        )
    
    # SEND_RESPOND_TEMPERATURE (23)
    elif command_id == 23:
        process_motor_temperature(
            Motor_temperature_data, node_id,
            motor_obj.temperature,
            motor_obj.timestamp,
            command_id,
            loop_tick_cnt,
            error_bit
        )
    
    # SEND_RESPOND_DEVICE_INFO (25)
    elif command_id == 25:
        process_motor_info(
            Motor_info_data, node_id,
            motor_obj.HARDWARE_VERSION,
            motor_obj.BATCH_DATE,
            motor_obj.SOFTWARE_VERSION,
            motor_obj.SERIAL_NUMBER,
            motor_obj.timestamp,
            command_id,
            loop_tick_cnt,
            error_bit
        )
    
    # RESPOND_HEARTBEAT (9)
    elif command_id == 9:
        pass  # Heartbeat - no processing needed

    # SEND_RESPOND_KT (33)
    elif command_id == 33:
        process_motor_kt(
            Motor_Kt_data, node_id,
            motor_obj.Kt,
            motor_obj.timestamp,
            command_id,
            loop_tick_cnt,
            error_bit
        )

    # SEND_RESPOND_ENCODER_DATA_ID (28)
    elif command_id == 28:
        process_motor_data(
            Motor_data, node_id,
            motor_obj.position,
            motor_obj.speed,
            0, # Current not in this message
            motor_obj.timestamp,
            command_id,
            loop_tick_cnt,
            error_bit
        )

    return Hall_index, additional_pin2, Edge_detect


# ==========================================================================
# Startup Kt fetch
# ==========================================================================

_KT_RESPOND_CMD_ID = 33  # SEND_RESPOND_KT


def _format_can_data(message):
    return " ".join(f"{byte:02X}" for byte in message.data)


def _drain_pending_can_messages(communication, max_messages=64):
    """Drop stale frames before a startup request/response transaction."""
    drained = 0
    while drained < max_messages:
        message, msg_ID = communication.receive_can_messages(timeout=0)
        if message is None or msg_ID is None:
            break
        drained += 1
    if drained:
        log_startup.info(f"Kt: Drained {drained} stale CAN frame(s)")


def _read_kt_for_node(motors, communication, node_id, timeout_s, retries):
    """Request one node's Kt and wait for its matching command-33 response."""
    for attempt in range(1, retries + 1):
        _drain_pending_can_messages(communication)
        motors[node_id].Send_Respond_Kt()
        log_startup.info(
            f"Kt: Requested node {node_id} Kt "
            f"(attempt {attempt}/{retries})"
        )

        deadline = time.perf_counter() + timeout_s
        while time.perf_counter() < deadline:
            remaining = max(0.0, deadline - time.perf_counter())
            message, msg_ID = communication.receive_can_messages(
                timeout=min(0.05, remaining)
            )
            if message is None or msg_ID is None:
                continue

            rx_node_id = msg_ID[0]
            command_id = msg_ID[1]
            error_bit = msg_ID[2]

            if command_id == _KT_RESPOND_CMD_ID:
                log_startup.info(
                    f"Kt: RX id=0x{message.arbitration_id:03X} "
                    f"node={rx_node_id} cmd={command_id} err={error_bit} "
                    f"dlc={message.dlc} data=[{_format_can_data(message)}]"
                )

            if rx_node_id != node_id or command_id != _KT_RESPOND_CMD_ID:
                continue

            motors[rx_node_id].UnpackData(message, msg_ID)
            kt_can = motors[rx_node_id].Kt
            if kt_can is None or not math.isfinite(kt_can) or kt_can <= 0:     # NaN passed `<= 0` (2026-11-15)
                log_startup.warning(
                    f"Kt: Node {node_id} returned invalid Kt={kt_can}; "
                    "keeping fallback value"
                )
                continue

            return kt_can

    return None


def fetch_kt_from_can(motors, communication, n_joints, kt_xml, timeout_s=0.35,
                      gripper_idx=None, gripper_kt_xml=None, retries=3,
                      rounds=2, settle_s=0.2, tolerance=None):
    """
    Request Kt from every arm motor over CAN and collect the responses.
    Optionally also fetches Kt from a CAN gripper motor.

    Requests one motor at a time, waits for that node's command-33 response,
    then moves to the next node. Missing nodes get another sweep after a short
    settle delay. Any motor that does not reply keeps its XML fallback value.

    Parameters
    ----------
    motors          : list[SpectralBLDC]  — Motor objects (indexed by node_id)
    communication   : CanCommunication    — CAN bus object
    n_joints        : int                 — number of arm joints to poll
    kt_xml          : np.ndarray          — arm Kt values from XML (fallback)
    timeout_s       : float               — wait time per attempt in seconds
    gripper_idx     : int or None         — motor index of the CAN gripper
                                            (typically joint_num); None = no gripper
    gripper_kt_xml  : float or None       — gripper Kt fallback from XML
    retries         : int                 — number of request attempts per node
    rounds          : int                 — number of missing-node sweeps
    settle_s        : float               — delay before retrying missing nodes
    tolerance       : float or None       — a Kt further than this fraction from its XML value keeps
                                            the XML value, with a warning (system.xml <kt_tolerance>);
                                            None accepts any finite positive Kt

    Returns
    -------
    kt_final        : np.ndarray  — resolved arm Kt per joint
    kt_sources      : list[str]   — 'CAN', 'XML' (no answer) or 'BAND' (answered outside
                                    the tolerance: the XML value) for each arm joint
    gripper_kt      : float       — resolved gripper Kt (unchanged if no gripper)
    gripper_kt_src  : str         — the same for the gripper
    """
    kt_final = np.array(kt_xml, dtype=float)
    kt_sources = ['XML'] * n_joints

    gripper_kt = float(gripper_kt_xml) if gripper_kt_xml is not None else 0.0
    gripper_kt_src = 'XML'

    pending_nodes = list(range(n_joints))
    for fetch_round in range(1, rounds + 1):
        if not pending_nodes:
            break

        if fetch_round > 1:
            log_startup.info(
                f"Kt: Retrying missing node(s) {pending_nodes} "
                f"after {settle_s:.3f}s settle delay "
                f"(round {fetch_round}/{rounds})"
            )
            time.sleep(settle_s)

        still_missing = []
        for i in pending_nodes:
            kt_can = _read_kt_for_node(motors, communication, i, timeout_s, retries)
            if kt_can is None:
                still_missing.append(i)
            elif _kt_plausible(kt_can, kt_final[i], tolerance, f"J{i + 1}"):
                kt_final[i] = kt_can
                kt_sources[i] = 'CAN'
            else:
                kt_sources[i] = 'BAND'      # answered, outside the band: no retry, the XML value stays
        pending_nodes = still_missing

    if pending_nodes:
        log_startup.warning(
            f"Kt: No CAN Kt response from node(s) {pending_nodes}; "
            "using XML fallback for those joints"
        )

    if gripper_idx is not None:
        for fetch_round in range(1, rounds + 1):
            if fetch_round > 1:
                log_startup.info(
                    f"Kt: Retrying gripper node {gripper_idx} "
                    f"after {settle_s:.3f}s settle delay "
                    f"(round {fetch_round}/{rounds})"
                )
                time.sleep(settle_s)

            kt_can = _read_kt_for_node(
                motors, communication, gripper_idx, timeout_s, retries
            )
            if kt_can is not None:
                if _kt_plausible(kt_can, gripper_kt_xml, tolerance, "the gripper"):
                    gripper_kt = kt_can
                    gripper_kt_src = 'CAN'
                else:
                    gripper_kt_src = 'BAND'
                break

    return kt_final, kt_sources, gripper_kt, gripper_kt_src


def _kt_plausible(kt_can, kt_xml, tolerance, label):
    """True when a drive's Kt is within ±tolerance (a fraction) of the robot XML's (2026-11-15). Kt scales RTI's
    Nm-to-mA factor, gravity compensation and the external-torque estimate, and a reflash or recalibration can change
    what a drive reports. No tolerance, or no usable XML Kt to compare with, accepts the value as before."""
    if tolerance is None or kt_xml is None or not math.isfinite(kt_xml) or kt_xml <= 0:
        return True
    off = kt_can / kt_xml - 1.0
    if abs(off) <= tolerance:
        return True
    log_startup.warning(f"Kt: {label} reported Kt = {kt_can:.6f}, {100 * off:+.0f} % from the robot XML's "
                        f"{kt_xml:.6f} (allowed ±{100 * tolerance:.0f} %, <kt_tolerance> in config/system.xml) — "
                        "the XML value is used")
    return False


# ==========================================================================
# Data Freshness Checking
# ==========================================================================


# ==========================================================================
# Gripper Connection Check
# ==========================================================================

if __name__ == "__main__":
    """Test CAN message handlers"""
    print("CAN Message Handlers Test")
    print("-" * 50)
    
    print("\nThis module processes CAN messages in the main RTI loop.")
    print("It handles:")
    print("  - Motor position/speed/current data")
    print("  - Gripper data")
    print("  - Temperature readings")
    print("  - Voltage readings")
    print("  - Error states")
    print("  - Device information")
    print("\nNo standalone test available - requires CAN hardware and motor objects.")
