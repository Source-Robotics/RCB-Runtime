"""After a drive came back: does it hold the settings RTI sent it? (2026-12-16, user: "whenever we see that our motors
disconnected or reconnected it should load up with the settings it needs to have".)

A drive that loses power forgets what RTI sent it. RTI sends everything again as soon as the drive answers
(communication/can_message_handlers.handle_motor_reconnect), but those frames have no answer and can get lost: while
all drives are without power nobody takes RTI's frames, the Pi's send queue is full (20006 frames refused in 10 s on
2026-12-16) and what is sent in the moment the first drive answers may be refused too. That day J3 and J5 came back
with the old PD gains from their flash and five joints without their setpoint run-on time, and nothing said so.

So after every reload the drive's settings are read back (utility/drive_params.ParamRead, paced in the poll slot: the
frames per tick stay what they are) and compared with what RTI sent (utility/drive_checks). Another value, or no
answer: everything is sent again and read again, ROUNDS times in all.

`checks` is {node: its state}, owned by RTI; empty = nothing to do, which is every normal tick. Two functions: RTI
calls reloaded() when it has sent a drive its settings, and step() once a tick while `checks` is not empty.
"""
from __future__ import annotations

from utility.drive_checks import GAIN_NAMES, gains_mismatches, without_homing_limit, without_missing_in_firmware
from utility.drive_params import ASKED, NOT_READ, READ, SLOTS, UNKNOWN

SETTLE_TICKS = 50               # 0.2 s from the reload to the read: a full send queue is empty after ~40 ms
ROUNDS = 3                      # sent and read this often before it is given up; RTI's reload cooldown (2 s) apart


def reloaded(checks: dict, node: int, tick: int, not_before: int = 0) -> None:
    """RTI has just sent `node` all its settings: read them back SETTLE_TICKS later, but not before tick
    `not_before` (the start-up read and its check come first)."""
    c = checks.setdefault(node, {"round": 0, "read_at": None, "asked": False})
    c["round"] += 1
    c["read_at"] = max(tick + SETTLE_TICKS, not_before)
    c["asked"] = False


def step(checks: dict, tick: int, reader, stale, sent_to, homing: bool = False):
    """One look per tick while `checks` is not empty; one drive is read at a time, never while another read runs.
    `reader`: RTI's ParamRead; `stale`: old_data_warning per node; `sent_to(node)`: {parameter: value} RTI sent it;
    `homing`: a homing runs (it sets its own current limits: not judged).

    Returns None, or (node, result, text) for a drive that has been judged:
      "ok"      it holds everything; the check is over
      "again"   `text` says what is wrong: the caller sends everything again (then calls reloaded())
      "wrong"   still wrong after ROUNDS; over
      "unread"  nothing wrong in what it answered, but it did not answer everything after ROUNDS; over"""
    for node, c in checks.items():
        if stale[node]:                          # gone again: the reload when it is back starts over
            c["round"], c["read_at"] = 0, None
    if reader.active:
        return None
    for node, c in checks.items():
        if c["read_at"] is None or tick < c["read_at"]:
            continue
        sent = sent_to(node)
        states = {n: int(reader.state[node * SLOTS + n]) for n in sent}
        if not c["asked"] or NOT_READ in states.values() or ASKED in states.values():
            reader.add(node, sent)               # also when somebody else's read replaced this one
            c["asked"] = True
            return None
        return _judge(checks, node, sent, states, reader.values, homing)
    return None


def _judge(checks, node, sent, states, values, homing):
    """step()'s answer for a drive whose read has finished."""
    sent = without_missing_in_firmware(sent, [n for n, s in states.items() if s == UNKNOWN])
    if homing:
        sent = without_homing_limit(sent)
    held = {n: float(values[node * SLOTS + n]) for n in sent if states[n] == READ}
    wrong = [f"{GAIN_NAMES[n]} {h:g} (sent {s:g})" for n, s, h in gains_mismatches(sent, held)]
    silent = [GAIN_NAMES[n] for n in sent if n not in held]
    if not wrong and not silent:
        del checks[node]
        return node, "ok", ""
    text = "; ".join(wrong + ([f"no answer for {', '.join(silent)}"] if silent else []))
    if checks[node]["round"] < ROUNDS:
        checks[node]["read_at"] = None           # waits for its next reload
        return node, "again", text
    del checks[node]
    return node, ("wrong" if wrong else "unread"), text
