"""The drives' own speed limit in torque and PD modes (drive parameter 101), with another value in freedrive
(2026-12-26, the user: "the 1.1 bothers me in freedrive ... yes build it, use 2 times the top speed").

Each joint's drive brakes the joint by itself above a speed, in torque and PD modes: its parameter 101, ONE number per
drive for both modes (drive firmware 111; position control does not use it). The robot XML's <drive_pd_speed_limit>
(PAR6: 1.1 x the joint's speed limit) is right for PD control — above every planned move, below RTI's OVERSPEED
check, which stops the arm — but in freedrive a hand reaches it, and the drive pushes back. So RTI sends each drive
another value while the arm is in freedrive, the robot XML's <drive_freedrive_speed_limit> (PAR6: 2 x the joint's
speed limit), and the first one again when freedrive ends.

When RTI sends parameter 101 (it only compared it with what the drive kept, from 2026-12-18 until this):
  - at its start, with the other parameter sends, the XML's <drive_pd_speed_limit>: an RTI that stopped in the middle
    of freedrive left the freedrive value in the drives;
  - after a drive's reconnect, the value in force (communication/can_message_handlers._reload_motor): a drive that
    lost power is back at what its own flash holds;
  - when freedrive starts and when it ends: switch(), below.
The start-up drive check and the reconnect check judge it with the gains (utility/drive_checks.sent_values).

Freedrive is read from what the drives were SENT this tick: in IDLE, a current only — no position, no speed
(freedrive_sent()). That is utility/mode_dispatch.handle_idle's freedrive branch (enabled, homed, gravity compensation
on, no joint test) and nothing else: the zero-speed hold of a disabled arm, of gravity compensation off and of
ACTIVE_ERROR sends a speed. A torque stream from a PC sends a current only too, but in RTI mode: there the PD value
stays.

A parameter frame has no answer and can get lost, and a lost one at the END of freedrive would leave a joint with
the loose limit in PD control. So every switch is read back (utility/reconnect_check.step with this one parameter,
through RTI's paced parameter read: the frames per tick stay what they are): another value, or no answer, and the
value is sent again and read again, reconnect_check.ROUNDS times in all. Behind it RTI's OVERSPEED check still stops
the arm at 1.2 x the joint's speed limit in every commanded mode.

A drive that is gone from the bus when a switch is sent is dropped from the check: when it is back, its reconnect
reload sends it the value in force and reads that back.

`state` is RTI's, made by new_state(). In it: "normal" / "free" — the robot XML's two values per joint, motor ticks/s
(NaN = none); "in_force" — what RTI last sent each joint (what its drive should hold now; the reconnect reload and the
drive checks read it); "joints" — the joints that switch (both values given, and not the same); "freedrive" — the
state the last switch was sent for; "checks" — the read-backs still running ({node: reconnect_check's state}; empty
on every normal tick). Three functions: freedrive_sent() every tick, switch() when it changes, step() once a tick
while "checks" is not empty.
"""
from __future__ import annotations

import math

from utility import reconnect_check
from utility.drive_checks import PD_SPEED_LIMIT
from utility.drive_params import READ, SLOTS


def new_state(normal, freedrive) -> dict:
    """RTI's state for the switch. `normal`: each joint's <drive_pd_speed_limit>, `freedrive`: its
    <drive_freedrive_speed_limit>, motor ticks/s, NaN = the robot XML gives none. A joint switches when it has both
    and they differ; with no such joint, "joints" is empty and RTI never calls switch()."""
    state: dict = {"normal": [float(v) for v in normal],
                   "free": [float(v) for v in freedrive],
                   "freedrive": False,
                   "checks": {},
                   "unread": set()}              # the joints whose drive did not answer a read-back (told once)
    state["in_force"] = list(state["normal"])
    state["joints"] = tuple(j for j, (a, b) in enumerate(zip(state["normal"], state["free"]))
                            if math.isfinite(a) and math.isfinite(b) and a != b)
    state["sent_to"] = lambda node: {PD_SPEED_LIMIT: state["in_force"][node]}
    return state


def freedrive_sent(idle: bool, position_sent, speed_sent) -> bool:
    """The arm is in freedrive this tick: in IDLE (`idle`), the drives were sent a current only. `position_sent` /
    `speed_sent`: what was sent this tick in motor space (shared memory's motor_position_sent / motor_speed_sent, NaN
    = that channel was not sent; utility/mode_dispatch._record_sent). No allocation: RTI calls it every tick."""
    return bool(idle and position_sent[0] != position_sent[0] and speed_sent[0] != speed_sent[0])


def switch(state: dict, freedrive: bool, tick: int, send, not_before: int = 0) -> None:
    """Freedrive has started (`freedrive` True) or ended: every joint that switches is sent its value for the new
    state (`send(node, ticks_per_s)`: one frame, at once — the end of freedrive must not wait behind anything) and
    read back reconnect_check.SETTLE_TICKS later, not before tick `not_before`. A switch still being checked is
    replaced by this one."""
    state["freedrive"] = bool(freedrive)
    values = state["free"] if freedrive else state["normal"]
    for j in state["joints"]:
        state["in_force"][j] = values[j]
        send(j, values[j])
        state["checks"].pop(j, None)
        reconnect_check.reloaded(state["checks"], j, tick, not_before)


def step(state: dict, tick: int, reader, stale, send):
    """One look per tick while state["checks"] is not empty. `reader`: RTI's ParamRead; `stale`: old_data_warning
    per node; `send(node, ticks_per_s)`: as switch()'s.

    Returns None, or (node, result, text) for a joint that has been judged:
      "ok"      its drive holds the value in force; that joint's check is over
      "again"   its drive answered ANOTHER value (`text` says which): sent again here, read again later
      "wrong"   still another value after reconnect_check.ROUNDS; over
      "unread"  its drive never answered the read-back; over. Returned once per joint: a drive that does not answer
                parameter reads (a simulated one) is sent every switch, and checked without a word, from then on
    A read-back that got no answer is sent and read again without a result of its own, until ROUNDS is reached."""
    checks = state["checks"]
    for node in state["joints"]:
        if stale[node] and node in checks:
            del checks[node]                     # gone: its reconnect reload sends the value in force and checks it
    if not checks:
        return None
    judged = reconnect_check.step(checks, tick, reader, stale, state["sent_to"])
    if judged is None:
        return None
    node, result, text = judged
    if result == "again":
        answered = int(reader.state[node * SLOTS + PD_SPEED_LIMIT]) == READ
        send(node, state["in_force"][node])
        reconnect_check.reloaded(checks, node, tick)
        return judged if answered else None
    if result == "unread":
        if node in state["unread"]:
            return None
        state["unread"].add(node)
    return judged
