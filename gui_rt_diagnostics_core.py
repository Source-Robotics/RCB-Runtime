"""The RT Diagnostics tab's values and actions: RTI's loop health and timing, the link to a streaming PC, the CAN
nodes, and how long the dashboard's own refresh takes.

No NiceGUI here. `values` reads shared memory and gives every text as the tab shows it; where a readout has a level
it comes with what it MEANS (gui_page_core.OK / WARNING / FAULT / OFF, or None for a plain number), never a colour.
The streaming link's state is a name (`SUBSTATES`): five states do not fit four meanings. The drawing code
(nicegui_test.py today) owns the widgets and the colours.

The dashboard's refresh timing is a page's state: one dict per page (`new_timing`), filled by `tick_start` /
`tick_end` around each refresh. Actions: `reset_loop_stats` (a shared-memory signal RTI reads) and the loop-delay
measurement, which runs tools/loop_delay.py as a child process (`measure_loop_delay`, `loop_delay_text`).

Checked by dummy_test_scripts/test_gui_readout_tabs_core.py against a recording of the page before the split.
"""
import asyncio
import json
import os
import sys

from gui_page_core import FAULT, OFF, OK, WARNING
# Imported, never copied: the budget shown is the one that stops control (motion/rti_handler.py).
from motion.rti_handler import COMMAND_TIMEOUT_S, SUCCESS_BAD, SUCCESS_WARN, SUCCESS_WINDOW_TICKS

EMA_ALPHA = 0.1                 # smoothing of the dashboard's own period and exec time
CAN_AGE_WARNING_MS = 15.0       # above: the loop drifts behind the bus
CAN_AGE_FAULT_MS = 50.0         # above: RTI acts on the past
DISCARD_WARNING_PCT = 1.0       # commands thrown away because a newer one came in the same tick
DISCARD_FAULT_PCT = 25.0
NODES = 16                      # rows of the CAN node table

# rti['rti_substate'] -> (the badge's text, the state's name). The codes are motion/rti_handler.py SUBSTATE_CODE.
SUBSTATES = {
    0: ("NO PC PAIRED", "unpaired"),
    1: ("CONNECTED", "connected"),              # streaming state, control not claimed
    2: ("CONTROL ACTIVE", "control_active"),    # the PC drives; the timing rules are enforced
    3: ("STOPPING", "stopping"),                # a clean release, holding position
    4: ("STOPPED: ERROR", "stopped_error"),     # timeout / packet loss, the error is latched
}

# The loop-delay measurement: tools/loop_delay.py records the bus and RTI's read times for this long.
LOOP_DELAY_S = 3
LOOP_DELAY_TOOL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools", "loop_delay.py")


# ── the dashboard's own refresh timing ─────────────────────────────────────────────────────────────────────────────

def new_timing() -> dict:
    """One page's refresh timing, all in ms: the period between two refreshes and how long a refresh took, each as
    the last value, a running average and the peak since the page loaded. `last_start` is the clock at the last
    refresh's start (0 before the first)."""
    return {"last_start": 0.0, "period": 0.0, "period_average": 0.0, "period_peak": 0.0,
            "exec": 0.0, "exec_average": 0.0, "exec_peak": 0.0}


def tick_start(timing, now) -> None:
    """A refresh starts at clock `now` (s): the period since the last one. The first refresh has no period (0)."""
    timing["period"] = (now - timing["last_start"]) * 1e3 if timing["last_start"] else 0.0
    timing["last_start"] = now
    if timing["period"] > 0:
        timing["period_average"] = EMA_ALPHA * timing["period"] + (1 - EMA_ALPHA) * timing["period_average"]
        timing["period_peak"] = max(timing["period_peak"], timing["period"])


def tick_end(timing, now) -> None:
    """The refresh that started at the last `tick_start` ends at clock `now` (s): how long it took. The tab shows
    it at the next refresh."""
    spent = (now - timing["last_start"]) * 1e3
    timing["exec"] = spent
    timing["exec_average"] = EMA_ALPHA * spent + (1 - EMA_ALPHA) * timing["exec_average"]
    timing["exec_peak"] = max(timing["exec_peak"], spent)


def timing_texts(timing) -> dict:
    """The GUI Loop card's texts from a page's timing; a rate is — while there is no period yet."""
    period, average = timing["period"], timing["period_average"]
    return {
        "period": {"current": f"{period:.2f}", "average": f"{average:.2f}", "peak": f"{timing['period_peak']:.2f}"},
        "exec": {"current": f"{timing['exec']:.2f}", "average": f"{timing['exec_average']:.2f}",
                 "peak": f"{timing['exec_peak']:.2f}"},
        "rate": {"current": f"{1000.0 / period:.1f}" if period > 0 else "—",
                 "average": f"{1000.0 / average:.1f}" if average > 0 else "—"},
    }


# ── values ─────────────────────────────────────────────────────────────────────────────────────────────────────────

def _ms(source, key) -> str:
    """A time in shared memory (s) as ms."""
    return f"{source[key][0] * 1e3:.3f}"


def _us(source, key) -> str:
    """A time in shared memory (s) as µs."""
    return f"{source[key][0] * 1e6:.1f}"


def _flags_set(source, key) -> int:
    """How many entries of a per-node flag array are set."""
    return int((source[key][:] > 0).sum())


def can_age_status(age_ms) -> str:
    """What the age of the oldest CAN frame means: current, drifting, or acting on the past."""
    if age_ms > CAN_AGE_FAULT_MS:
        return FAULT
    return WARNING if age_ms > CAN_AGE_WARNING_MS else OK


def link_budget_ticks(tick_s) -> int:
    """How many ticks without a command stop a streaming PC's control, for a tick of `tick_s` seconds (at least 1);
    0 when the tick is not known."""
    return max(1, int(round(COMMAND_TIMEOUT_S / tick_s))) if tick_s > 0 else 0


def rti_mode(shared, tick_s) -> dict:
    """The RTI Mode card: the link to a streaming PC. `tick_s` is RTI's tick in seconds (0: not known).

    `substate`: the badge's text and the state's name (`SUBSTATES`, "unknown" for a code that is not there);
    `paired`: a PC is paired — before that every number is blanked and OFF, a stale last session is not shown;
    `bandwidth` (tx, rx, total: plain numbers once paired), `discarded`, `success` (it has a level only while
    control is claimed), `misses` (against the budget that stops control, from the claim until after a stop),
    `worst` (the longest run of misses of this claim: WARNING from half the budget, else a plain number)."""
    rti = shared.rti
    code = int(rti["rti_substate"][0])
    text, state = SUBSTATES.get(code, ("UNKNOWN", "unknown"))
    out = {"substate": {"text": text, "state": state}, "paired": code != 0}
    if code == 0:
        out["bandwidth"] = {"tx": "TX: —", "rx": "RX: —", "total": "Total: —", "status": OFF}
        out["discarded"] = {"text": "Discarded: —", "status": OFF}
        out["success"] = {"text": "Success: —", "status": OFF}
        out["misses"] = {"text": "Misses: —", "status": OFF}
        out["worst"] = {"text": "Worst run: —", "status": OFF}
        return out

    claimed = code == 2
    show_misses = code in (2, 3, 4)     # live, and after a stop: that is when one wants to see how the link died
    misses = int(rti["rti_consecutive_misses"][0])
    worst = int(rti["rti_worst_consecutive_misses"][0])
    budget = link_budget_ticks(tick_s)

    tx = rti["rti_tx_bytes_per_s"][0]
    rx = rti["rti_rx_bytes_per_s"][0]
    discard = rti["rti_discard_pct"][0]
    # Mbit/s next to kB/s: a link's capacity is quoted in bits.
    out["bandwidth"] = {"tx": f"TX: {tx / 1024:.1f} kB/s", "rx": f"RX: {rx / 1024:.1f} kB/s",
                        "total": f"Total: {(tx + rx) / 1024:.1f} kB/s ({(tx + rx) * 8 / 1e6:.2f} Mbit/s)",
                        "status": None}
    out["discarded"] = {"text": f"Discarded: {discard:.1f}% of commands",
                        "status": FAULT if discard > DISCARD_FAULT_PCT else
                        WARNING if discard > DISCARD_WARNING_PCT else None}

    rate = rti["control_success_rate"][0]
    out["success"] = {"text": f"Success: {rate * 100:.1f}% (last {SUCCESS_WINDOW_TICKS} ticks)",
                      "status": OFF if not claimed else
                      FAULT if rate < SUCCESS_BAD else WARNING if rate < SUCCESS_WARN else OK}

    if not show_misses:
        misses_text = "Misses: — (control not claimed)"
    elif budget:
        misses_text = f"Misses: {misses}/{budget} ticks"
    else:
        misses_text = f"Misses: {misses} ticks"         # no "/budget" when the tick is not known
    out["misses"] = {"text": misses_text,
                     "status": OFF if not show_misses else
                     FAULT if budget and misses >= budget else
                     WARNING if budget and misses >= budget // 2 else OK}
    out["worst"] = {"text": f"Worst run: {worst} ticks",
                    "status": WARNING if budget and worst >= budget // 2 else None}
    return out


def values(shared, timing, safety_violation, error_count, config_tick_s) -> dict:
    """Everything the RT Diagnostics tab shows. `timing` is this page's `new_timing()`; `safety_violation` and
    `error_count` are the status bar's (gui_status_bar_core.values); `config_tick_s` is the robot XML's tick, used
    for the link budget while RTI is stopped (its measured period is 0 then; None: not known).

    `health`: the Loop Health card's ten texts; `loop`: the Timing grid (`period`, `rate`, `exec`, `jitter`,
    `overruns`, `can_age` with its `status`, `order`: which tick order RTI runs); `rti_mode` (`rti_mode`);
    `nodes`: the CAN node table's rows; `received_ids`, `latest_commands`; `gui`: `timing_texts`."""
    rti = shared.rti
    motor = shared.motor
    period = rti["loop_period"][0]
    period_average = rti["avg_loop_duration"][0]
    can_age_ms = rti["can_frame_age"][0] * 1e3
    return {
        "health": {
            "timestamp": f"Timestamp: {rti['timestamp'][0]:12.6f}",
            "tick": f"Tick: {int(rti['loop_tick'][0])}",
            "gripper": f"Gripper: {'YES' if rti['CAN_gripper_connected'][0] else 'NO'}",
            "hall": f"Hall: {int(motor['HALL_INDEX'][0])}",
            "pin2": f"Pin2: {int(motor['ADDITIONAL_PIN2'][0])}",
            "edge": f"Edge: {int(motor['HALL_EDGE_DETECT'][0])}",
            "safety_violation": f"Safety violation: {'YES' if safety_violation else 'NO'}",
            "error_active": f"Error active: {error_count}",
            "can_error_nodes": f"CAN nodes in error: {_flags_set(rti, 'CAN_node_connection_error')}",
            "can_old_data": f"CAN old-data flags: {_flags_set(rti, 'old_data_warning')}",
        },
        "loop": {
            "period": {"current": _ms(rti, "loop_period"), "average": _ms(rti, "avg_loop_duration"),
                       "p95": _ms(rti, "p95_loop_period"), "p99": _ms(rti, "p99_loop_period"),
                       "peak": _ms(rti, "max_loop_period")},
            # Only the current and the average are turned into a rate: 1 / a percentile or a peak reads backwards.
            "rate": {"current": f"{1.0 / period:.1f}" if period > 0 else "—",
                     "average": f"{1.0 / period_average:.1f}" if period_average > 0 else "—"},
            "exec": {"current": _ms(rti, "loop_execution_time"), "average": _ms(rti, "avg_loop_execution_time"),
                     "p95": _ms(rti, "p95_loop_execution_time"), "p99": _ms(rti, "p99_loop_execution_time"),
                     "peak": _ms(rti, "max_loop_execution_time")},
            "jitter": {"current": _us(rti, "jitter"), "average": _us(rti, "avg_jitter"),
                       "peak": _us(rti, "max_jitter")},
            "overruns": f"{int(rti['overrun_count'][0])}",
            # `minimum` is this tick's best frame: minimum near current = every frame is old (a real backlog).
            "can_age": {"current": f"{can_age_ms:.2f}", "status": can_age_status(can_age_ms),
                        "minimum": f"min {rti['can_frame_age_min'][0] * 1e3:.2f}",
                        "peak": f"{rti['can_frame_age_peak'][0] * 1e3:.2f}"},
            "order": "order: option B (read first)" if rti["can_read_first"][0] > 0.5 else "order: normal",
        },
        # The measured period keeps the budget honest when the robot runs off-nominal.
        "rti_mode": rti_mode(shared, period if period > 0 else (config_tick_s or 0.0)),
        "nodes": [{
            "node": f"N{i + 1}",
            "scan": int(rti["scan_received_ids"][i]),
            "err_cnt": int(rti["Error_counter"][i]),
            "old_data": int(rti["old_data_warning"][i]),
            "conn_err": int(rti["CAN_node_connection_error"][i]),
        } for i in range(NODES)],
        "received_ids": f"Received IDs:    {rti['received_ids'][:].tolist()}",
        "latest_commands": f"Latest Commands: {rti['latest_commands_id'][:].tolist()}",
        "gui": timing_texts(timing),
    }


# ── actions ────────────────────────────────────────────────────────────────────────────────────────────────────────

def reset_loop_stats(shared) -> None:
    """Ask RTI to zero its since-start loop peaks (longest period, exec and jitter, the overrun count) and its
    rolling p95 / p99 window. A shared-memory signal RTI reads, not a command: the peaks otherwise outlive an RTI
    restart (the same shared-memory block, attached again)."""
    shared.loop_stats_reset_signal.set("1")


async def measure_loop_delay(seconds=LOOP_DELAY_S) -> dict:
    """Measure the control loop's delay per joint for `seconds`: runs tools/loop_delay.py as a child process (it
    records the bus with candump and RTI's read times from its trace; RTI does nothing for it) and gives its
    result — the tool's JSON, or {"ok": False, "error": why} when it gave none."""
    try:
        process = await asyncio.create_subprocess_exec(
            sys.executable, LOOP_DELAY_TOOL, "--seconds", str(seconds), "--json",
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        out, err = await asyncio.wait_for(process.communicate(), timeout=seconds + 20)
        text = out.decode(errors="replace").strip()
        if text:
            return json.loads(text.splitlines()[-1])
        return {"ok": False, "error": err.decode(errors="replace").strip()[-200:] or "no output"}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def loop_delay_text(result) -> str:
    """A loop-delay result as one line: per joint median / max in ms (— for a joint with no sample), how many
    ticks, when, and RTI's tick order."""
    if not result.get("ok"):
        return f"cannot measure: {result.get('error', 'no answer')}"
    parts = [f"{name} {s['med']:.1f}/{s['max']:.1f}" if s.get("n") else f"{name} —"
             for name, s in result["joints"].items()]
    return ("   ".join(parts) + f"   (median / max, {result['ticks']} ticks, "
            f"{result['measured_utc'][11:19]} UTC, order: {result['order']})")
