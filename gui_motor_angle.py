"""The dashboard's motor angle calibration (Mastering tab; 2026-12-07, TODO/motor_angle_calibration_plan.md): which drives
are calibrated, and a button per drive that measures its electrical offset (parameter 61) and corrects it.

The user, 2026-12-07: "make the robot do this offset calibration automatically by having something like a button", and
"knowledge what robot's joint did go through this and what did not and what value is it using". The measuring maths, the
search and the record: utility/motor_angle.py.

One drive a click: the motion shown and confirmed -> the checks (firmware 111, homed, IDLE, no payload) -> the joint's pose
(EXEC, 20 %) -> two jogs out and back -> the error -> a correction -> measured again, at most motor_angle.MAX_RUNS times
-> Save asked. The offset is written only with the arm DISABLED (the runtime's rule: it holds at zero speed), so the
run disables and enables the arm itself. Whatever happens the arm ends in IDLE, and a run that does not finish puts the
old offset back. The gripper's run moves only the jaws.

The encoder table (2026-12-13, drive firmware 112; utility/encoder_table.py): a second button per JOINT measures how
far its encoder reads wrong within one motor turn and gives the drive a table that corrects it — the way the first
arm's six tables were made by hand that day (TODO/firmware_112_rollout_plan.md §5b). One click, the same motion as a
calibration: a record with the table in force (good enough already: it stops there) -> table 1, sent, a record ->
table 2, a record -> table 3 only where a harmonic grew, a record -> the best of them left in force -> Save asked. A
table the drive would not take even at encoder_table.MIN_SCALE is skipped, and with it the tables built on its record:
the best so far stays (2026-12-14: on the first arm's J6 it aborted the whole run, which would have thrown away a better
table 1). A table is sent only with the arm DISABLED (the drive's position jumps by a few counts as it takes one); a run that does
not finish puts back the table the drive had (or switches the table off again, parameter 53, when it had none in use:
the drive's RAM then holds the new table, unused, until its next power-off). The user, 2026-12-13: "yea it should be
done this way". The gripper has none: its stroke is about one motor turn.

MotorAngleModel has the state (one per dashboard process: NiceGUI builds the page again at every page load) and uses the
loop tuner's model for its robot connection, so a calibration and a tuner test can never run at the same time.
"""
from __future__ import annotations

import collections
import contextlib
import math
import os
import threading
import time

import numpy as np

import robotics.homing_arms as ha
from gui_loop_tuner import Refused
from utility import encoder_table as et
from utility import loop_tuning as lt
from utility import motor_angle as ma
from utility.drive_params import READ, SLOTS

HELP = ("Each drive stores the angle between its encoder and its motor. When that angle is off, the motor is weaker and "
        "rougher than it should be, often in one direction only. Calibrate measures it by turning the joint steadily both "
        "ways, corrects it and measures again (1 to 3 minutes a joint); then you decide whether the drive saves it. "
        "Once per drive is enough: it stays in the drive. Needs drive firmware 111. Table… measures, with the same motion, "
        "how far the encoder reads wrong within one motor turn and gives the drive a table that corrects it: one to four "
        "records (about 2 minutes), the best table kept, then Save or Discard. Needs drive firmware 112.")
TABLE_RECORDS = 4              # the start, table 1, table 2, table 3 (only where a harmonic grew)
MIN_CLEAR_M = 0.030            # above the table, on the way to the pose and over the stroke
MOVE_SPEED = 20                # % of the EXEC speed, to the pose
CONTROL_WAIT_S = 8.0           # the dashboard keeps control for 5 s after its last command (Enable, for one)
SAVE_S = 3.0                   # a drive does not answer for up to ~1 s while it saves
COLOURS = {"calibrated": "text-green-800", "measured": "text-green-800", "changed": "text-red-700",
           "not saved": "text-orange-800"}


class Stopped(Refused):
    """The user pressed Stop."""


def name_of(drive: int, joint_num: int) -> str:
    """'J4', or 'gripper' for the drive after the last joint (drives counted from 1)."""
    return f"J{drive}" if drive <= joint_num else "gripper"


def drive_facts(shared_data, drive: int, joint_num: int) -> dict:
    """What the drive reports, from shared memory: {"firmware", "board", "value" (parameter 61), "take" (102: 1 a
    host's encoder table), "use" (53: the table switched on)}, None where it has not answered or a parameter has not
    been read (or the running RTI does not publish it)."""
    i = drive - 1
    try:
        if drive <= joint_num:
            fw, board = shared_data.motor["SOFTWARE_VERSION"][i], shared_data.motor["motor_board_id"][i]
        else:
            fw = shared_data.gripper["gripper_motor_sw_version"][0]
            board = shared_data.gripper["gripper_motor_board_id"][0]

        def param(number):
            at = i * SLOTS + number
            return int(shared_data.rti["drive_params"][at]) if int(shared_data.rti["drive_params_state"][at]) == READ else None

        return {"firmware": int(fw) or None, "board": ha.board_text(int(board)), "value": param(ma.OFFSET),
                "take": param(et.P_TAKE), "use": param(et.P_USE)}
    except (KeyError, IndexError, TypeError, ValueError, AttributeError):
        return {"firmware": None, "board": None, "value": None, "take": None, "use": None}


class MotorAngleModel:
    """The calibration's state and actions, without a page. `tuner`: the loop tuner's model (gui_loop_tuner.get_model).
    For tests: `trace_factory()` -> a TraceReader stand-in."""

    def __init__(self, tuner, path=None, trace_factory=None, table_path=None):
        from project_paths import TEMP_DATA_DIR
        self.tuner = tuner
        self.path = str(path or os.path.join(str(TEMP_DATA_DIR), "motor_angle.json"))
        self.table_path = str(table_path or os.path.join(os.path.dirname(self.path), "encoder_table.json"))
        self.running = ""              # the drive being calibrated ("J4")
        self.progress = ""
        self.pending: dict | None = None      # a finished run whose value the drive has not saved
        self.pending_table: dict | None = None        # a finished table run whose table the drive has not saved
        self.log: collections.deque = collections.deque(maxlen=8)      # (UTC, level, text), newest last
        self._trace_factory = trace_factory
        self._stop = threading.Event()
        self._phase = ""               # "exec" / "jog" / "jaws" while something moves
        self._files: dict = {}         # path -> (its time, what it holds)

    # ---- what the page shows -------------------------------------------------------------------------------------------
    def _load(self, path, loader) -> dict:
        """A record, read again when its file changed."""
        try:
            m = os.stat(path).st_mtime_ns
        except OSError:
            m = None
        if path not in self._files or self._files[path][0] != m:
            self._files[path] = (m, loader(path))
        return self._files[path][1]

    def store(self) -> dict:
        """The motor angle record."""
        return self._load(self.path, ma.load_store)

    def tables(self) -> dict:
        """The encoder table record."""
        return self._load(self.table_path, et.load_record)

    def row(self, shared_data, drive: int) -> dict:
        """One drive's row: {"name", "firmware", "value", "state", "text", "error", "when", "table_state", "table"}
        (texts; the gripper's table is "")."""
        n = self.tuner.joint_num
        name, f = name_of(drive, n), drive_facts(shared_data, drive, n)
        rec = self.store()["drives"].get(f["board"] or "") or {}
        if self.pending is not None and self.pending["drive"] == drive:
            state, text = "not saved", "measured, NOT SAVED yet"
        else:
            state, text = ma.state_of(self.store(), name, f["board"], f["firmware"], f["value"])
        if drive > n:
            t_state, t_text = "none", ""
        elif self.pending_table is not None and self.pending_table["drive"] == drive:
            t_state, t_text = "not saved", "measured, NOT SAVED yet"
        else:
            t_state, t_text = et.state_of(self.tables(), name, f["board"], f["firmware"], f["take"], f["use"])
        mine = state in ("calibrated", "changed")
        return {"name": name, "firmware": str(f["firmware"] or "—"), "state": state, "text": text,
                "value": "—" if f["value"] is None else f"{f['value']} ({f['value'] / ma.UNITS_PER_DEG:.1f}°)",
                "error": f"{rec['error_left']:+.1f}°" if mine and "error_left" in rec else "",
                "when": str(rec.get("utc", ""))[:16].replace("T", " ") if mine else "", "table_state": t_state,
                "table": t_text}

    def say(self, text, level="info"):
        self.log.append((time.strftime("%H:%M:%S", time.gmtime()), level, str(text)))

    def preview(self, drive: int, what: str = "angle") -> str:
        """What a click will do (`what`: "angle" Calibrate…, "table" Table…), for the confirmation; never raises,
        moves nothing."""
        t, name = self.tuner, name_of(drive, self.tuner.joint_num)
        if drive > t.joint_num:
            if what == "table":
                return "The gripper has no encoder table: its stroke is about one turn of its motor."
            return ("The gripper's jaws open and close fully, twice per measurement. Take anything out of the jaws and "
                    "keep your fingers away. The arm itself does not move; it is disabled while the drive is written.")
        try:
            with t.lock:
                q = [float(x) for x in t._client().get_joints()]
            p = ma.plan_joint(t.xml_cfg, drive, t._jog_settings())
            clear = self._clearance(q, p)
        except (Refused, ValueError) as e:
            return f"This would be refused: {e}"
        except Exception as e:                                 # noqa: BLE001 — the dialog says it; the run checks again
            return f"The path could not be checked ({type(e).__name__}: {e}); the run checks it again before it moves."
        one, many = ("measurement", "measurements") if what == "angle" else ("record", "records")
        count = (f"at most {ma.MAX_RUNS} measurements" if what == "angle" else
                 f"one to {TABLE_RECORDS} records (one when the first shows the table is good already)")
        return (f"THE ARM MOVES. It goes to {[round(x) for x in p['start']]}°, then {name} turns from "
                f"{p['start'][drive - 1]:.0f}° to {p['end'][drive - 1]:.0f}° and back at {p['v_dps']:.0f}°/s, twice per "
                f"{one}, {count}. It stays {clear * 1e3:.0f} mm above the table; anything else around the arm is NOT "
                f"checked. Between {many} the arm switches itself off and on again. Nothing may be in the gripper.")

    # ---- the actions ---------------------------------------------------------------------------------------------------
    def stop(self):
        """Stop now: a jog brakes, a move or the jaws are stopped from the guard's own connection."""
        self._stop.set()
        end = time.monotonic() + 3.0
        while self._phase in ("exec", "jaws") and time.monotonic() < end:     # again: the first may come before the move
            with contextlib.suppress(Exception):
                self.tuner._guard_client().stop()
            time.sleep(0.2)

    def _check_stop(self):
        if self._stop.is_set():
            raise Stopped("stopped")

    def _run(self, drive: int, what: str, work) -> dict:
        """One click's run on drive `drive`: control, the start's checks, `work(robot, drive, name)`, IDLE at the end.
        Refused while a result is not saved; Stopped when the user pressed Stop."""
        name = name_of(drive, self.tuner.joint_num)
        for p in (self.pending, self.pending_table):
            if p is not None:
                raise Refused(f"{p['name']} is not saved yet: save or discard it first.")
        with self.tuner._action(f"{what} {name}") as robot:
            self._stop.clear()
            self.running = name
            started = False
            try:
                self._take_control(robot)
                self._check_start(robot.get_status(), drive > self.tuner.joint_num)
                started = True
                return work(robot, drive, name)
            except Exception as e:
                if self._stop.is_set():
                    self.say(f"{name}: stopped.", "warning")
                    raise Stopped(f"{name}: stopped.") from None
                text = str(e)                                  # "J6: J6: ..." when it names the drive already
                self.say(text if text.startswith(name) else f"{name}: {text}", "negative")
                raise
            finally:
                self.running = self.progress = self._phase = ""
                if started:                                    # a refused start leaves the robot's mode alone
                    with contextlib.suppress(Exception):
                        robot.enter_idle_mode(wait=True)
                self.tuner._release(robot)

    def calibrate(self, drive: int) -> dict:
        """Measure one drive's offset (1..n the joints, n + 1 the gripper) and correct it in the drive's RAM. -> the result,
        also in `pending` (Save or Discard is next) unless the calibrated value was still right. Refused / another
        exception: the old value is back."""
        name = name_of(drive, self.tuner.joint_num)
        p = self._run(drive, "motor angle", self._search)
        if p["value"] == p["before"] and ma.state_of(self.store(), name, p["board"], ma.MIN_FIRMWARE, p["value"])[0] == "calibrated":
            self.say(f"{name}: {p['error_left']:+.1f}° off{p['note']}: still right, nothing to save.", "positive")
            return p
        self.pending = p
        self.say(f"{name}: {p['error_before']:+.1f}° off before, {p['error_left']:+.1f}° now (value {p['before']} -> "
                 f"{p['value']}){p['note']}. Save it to the drive?", "positive")
        return p

    def table(self, drive: int) -> dict:
        """Measure one joint's encoder table (drives 1..n, firmware 112) and leave the best one in the drive's RAM: the
        module docstring's steps. -> the result, also in `pending_table` (Save or Discard is next) unless the table the
        drive had stays. Refused / another exception: the drive's table is back."""
        if drive > self.tuner.joint_num:
            raise Refused("The gripper has no encoder table: its stroke is about one turn of its motor.")
        p = self._run(drive, "encoder table", self._table_runs)
        name, at = p["name"], f"{p['rms_left']:.2f}° el rms over the motor turn"
        if p["best"] == 0:
            self._record_table(p, saved=False)
            if p["records"] > 1:
                how = "still the best, it is back in force; nothing to save"
            elif p["rms_left"] <= et.GOOD_RMS_DEG:
                how = "good already, nothing changed"
            else:
                how = "no new table could be tried, nothing changed"
            self.say(f"{name}: {at} with {p['kept']}: {how}{p['note']}.", "positive")
            return p
        self.pending_table = p
        self.say(f"{name}: {p['rms_before']:.2f}° el rms before, {at} with {p['kept']}{p['note']}. Save it to the drive?",
                 "positive")
        return p

    def _table_runs(self, robot, drive, name) -> dict:
        held = self._read(robot, drive, name)
        self._check_drive(held, drive, name, et.MIN_FIRMWARE)
        start = robot.read_encoder_table(drive)
        if start.get("state") != "done" or start.get("entries") is None or start.get("in_use") is None:
            raise Refused(f"{name}'s drive did not send its encoder table ({start.get('state')}).")
        start = {"in_use": bool(start["in_use"]), "entries": [int(v) for v in start["entries"]]}
        why = et.problem(start["entries"]) if start["in_use"] else None
        if why is not None:
            raise Refused(f"{name}'s table in force could not be written back if the run failed ({why}): nothing done.")
        mean0, h0 = et.of_table(start["entries"]) if start["in_use"] else (0.0, [(0.0, 0.0)] * et.HARMONICS)
        runs: list = []

        def measure(what, harmonics, entries):
            self.progress = f"{name}: record {len(runs) + 1} (at most {TABLE_RECORDS}), {what}"
            curve = self._measure_curve(robot, drive, held)
            try:
                seen = et.measured(curve)[1]
            except ValueError as e:
                raise Refused(f"{name}: {e}") from None
            runs.append({"what": what, "harmonics": harmonics, "entries": entries, "seen": seen, **et.spread(curve)})
            self.say(f"{name}, {what}: {runs[-1]['rms']:.2f}° el rms over the motor turn ({runs[-1]['swing']:.1f}° "
                     "lowest to highest)")

        def try_table(what, harmonics) -> bool:
            """Send `harmonics` as a table and record with it. -> False when skipped: a table the drive would not take
            even at MIN_SCALE (the best so far stays; the first arm's J6 on 2026-12-14 aborted the whole run there), or
            the table it had (the first record is its own)."""
            self._check_stop()
            entries, scale = et.fitted(harmonics, mean0)
            if entries is None:
                self.say(f"{name}: {what} does not pass the drive's checks even at {et.MIN_SCALE:.0%} ({scale}): "
                         "skipped, the best so far stays.", "warning")
                return False
            if entries == (start["entries"] if start["in_use"] else [0] * et.ENTRIES):
                return False
            self._send_table(robot, drive, name, entries)
            self._check_stop()
            robot.enable(wait=True)
            measure(what + (f" at {scale:.0%}" if scale < 1.0 else ""), et.scaled(harmonics, scale), entries)
            return True

        changed = False
        try:
            measure("the table it had" if start["in_use"] else "no table", h0, start["entries"] if start["in_use"] else None)
            if runs[0]["rms"] > et.GOOD_RMS_DEG:
                changed = True                                 # before the write: it may land even if it fails
                # each table builds on the record of the one before it: none without that record
                if (try_table("table 1", et.added(h0, runs[0]["seen"]))
                        and try_table("table 2", et.added(runs[-1]["harmonics"], runs[-1]["seen"]))):
                    ks = et.grown(runs[-2]["seen"], runs[-1]["seen"])
                    if runs[-1]["rms"] > et.GOOD_RMS_DEG and ks:
                        try_table(f"table 3 (harmonic {', '.join(map(str, ks))} as at the start)",
                                  et.put_back(h0, runs[-1]["harmonics"], ks))
            best = min(range(len(runs)), key=lambda i: runs[i]["rms"])
            if runs[best]["rms"] > et.KEEP_SHARE * runs[0]["rms"]:
                best = 0                                       # not clearly better than the table it had
            if changed and best != len(runs) - 1:
                self._check_stop()
                self._restore_table(robot, drive, name, start if best == 0 else {"in_use": True,
                                                                                "entries": runs[best]["entries"]})
        except Exception:
            if changed:
                self._table_back(robot, drive, name, start)
            raise
        first, kept = runs[0], runs[best]
        note = (f"; the motor angle reads {first['mean']:+.1f}° off: Calibrate… corrects it"
                if abs(first["mean"]) > ma.OK_DEG else "")
        return {"drive": drive, "name": name, "board": ha.board_text(int(held[ma.BOARD_ID])), "start": start,
                "best": best, "kept": kept["what"], "entries": kept["entries"],
                "table": kept["entries"] is not None, "rms_before": first["rms"], "rms_left": kept["rms"],
                "swing_before": first["swing"], "swing_left": kept["swing"], "records": len(runs),
                "all": [(r["what"], round(r["rms"], 2)) for r in runs], "note": note}

    def _search(self, robot, drive, name) -> dict:
        gripper = drive > self.tuner.joint_num
        held = self._read(robot, drive, name)
        self._check_drive(held, drive, name)
        first = value = int(held[ma.OFFSET])
        points: list = []
        try:
            while True:
                self.progress = f"{name}: measurement {len(points) + 1} (at most {ma.MAX_RUNS}), value {value}"
                m = (self._measure_gripper if gripper else self._measure_joint)(robot, drive, held)
                points.append((value, m["eps"]))
                self.say(f"{name}: {m['eps']:+.1f}° off with the value {value}")
                do, new, why = ma.next_value(points)
                if do == "fail":
                    raise Refused(why)
                if do == "done":
                    break
                self._check_stop()
                value = new                                    # before the write: it may land even if it fails
                self._write(robot, drive, name, value)
                self._check_stop()
                if not gripper:
                    robot.enable(wait=True)
        except Exception:
            if value != first:
                self._put_back(robot, drive, name, first)
            raise
        note = (f"; the joint carried {m['shared_ma']:+.0f} mA both ways, so this may be a degree or two off"
                if not gripper and abs(m["shared_ma"]) > ma.SHARED_NOTE_MA else "")
        return {"drive": drive, "name": name, "board": ha.board_text(int(held[ma.BOARD_ID])), "before": first,
                "value": value, "error_before": points[0][1], "error_left": points[-1][1], "runs": len(points),
                "note": note}

    def save(self) -> None:
        """The pending value (or table) into the drive's flash, and into the record. Leaves the arm disabled (a save
        needs it)."""
        if self.pending_table is not None:
            self._save_table()
            return
        p = self.pending
        if p is None:
            raise Refused("There is nothing to save.")
        with self.tuner._action(f"motor angle {p['name']}: save") as robot:
            try:
                self._ready_to_write(robot)
                robot.disable(wait=True)
                held = self._read(robot, p["drive"], p["name"])
                if (int(held[ma.OFFSET]) != p["value"] or ha.board_text(int(held[ma.BOARD_ID])) != p["board"]
                        or held[ma.ID_SETPOINT] != 0):
                    self.pending = None
                    raise Refused(f"{p['name']}'s drive holds {held[ma.OFFSET]:.0f} now, not the measured {p['value']} "
                                  "(restarted or replaced?): nothing saved. Calibrate it again.")
                robot.save_drive_config(p["drive"])
                self.tuner._sleep(SAVE_S)
                held = self._read(robot, p["drive"], p["name"])
                if int(held[ma.OFFSET]) != p["value"]:
                    raise Refused(f"{p['name']}'s drive holds {held[ma.OFFSET]:.0f} after the save, not {p['value']}.")
            finally:
                self.tuner._release(robot)
        ma.record(self.path, p["board"],
                  {"where": p["name"], "value": p["value"], "before": p["before"], "runs": p["runs"],
                   "error_before": round(p["error_before"], 1), "error_left": round(p["error_left"], 1),
                   "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        self.pending = None
        self.say(f"{p['name']}: saved in the drive (value {p['value']}). The arm is disabled.", "positive")

    def _save_table(self) -> None:
        p = self.pending_table
        with self.tuner._action(f"encoder table {p['name']}: save") as robot:
            try:
                self._ready_to_write(robot)
                robot.disable(wait=True)
                held = self._read(robot, p["drive"], p["name"])
                now = robot.read_encoder_table(p["drive"])
                if (now.get("entries") != p["entries"] or now.get("in_use") is not True
                        or ha.board_text(int(held[ma.BOARD_ID])) != p["board"]):
                    self.pending_table = None
                    raise Refused(f"{p['name']}'s drive holds another table now (restarted or replaced?): nothing saved. "
                                  "Measure it again.")
                if held[ma.ID_SETPOINT] != 0:                  # a save keeps everything the drive holds
                    raise Refused(f"{p['name']}'s drive has a d-axis current set (parameter 58 = "
                                  f"{held[ma.ID_SETPOINT]:g}): set it to 0 first, the save would keep it.")
                robot.save_drive_config(p["drive"])
                self.tuner._sleep(SAVE_S)
                now = robot.read_encoder_table(p["drive"])
                if now.get("entries") != p["entries"] or now.get("in_use") is not True:
                    raise Refused(f"{p['name']}'s drive holds another table after the save, not the measured one.")
            finally:
                self.tuner._release(robot)
        self._record_table(p, saved=True)
        self.pending_table = None
        self.say(f"{p['name']}: the table is saved in the drive ({p['rms_left']:.2f}° el rms left). The arm is "
                 "disabled.", "positive")

    def _record_table(self, p, saved: bool) -> None:
        et.record(self.table_path, p["board"],
                  {"where": p["name"], "kept": p["kept"], "table": p["table"], "rms_before": round(p["rms_before"], 2),
                   "rms_left": round(p["rms_left"], 2), "swing_before": round(p["swing_before"], 1),
                   "swing_left": round(p["swing_left"], 1), "records": p["records"], "saved": saved,
                   "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})

    def discard(self) -> None:
        """The pending value (or table) dropped: the drive gets its old one back."""
        if self.pending_table is not None:
            p = self.pending_table
            with self.tuner._action(f"encoder table {p['name']}: discard") as robot:
                try:
                    self._ready_to_write(robot)
                    self._table_back(robot, p["drive"], p["name"], p["start"])
                    self.pending_table = None
                finally:
                    self.tuner._release(robot)
            return
        p = self.pending
        if p is None:
            return
        with self.tuner._action(f"motor angle {p['name']}: discard") as robot:
            try:
                self._ready_to_write(robot)
                if p["value"] != p["before"]:
                    self._put_back(robot, p["drive"], p["name"], p["before"])
                self.pending = None
            finally:
                self.tuner._release(robot)

    def _take_control(self, robot) -> None:
        """Control of the robot, waiting for the dashboard to let go of it (2026-12-07: two clicks refused after Enable)."""
        end = self.tuner._clock() + CONTROL_WAIT_S
        while True:
            try:
                robot.take_control()
                return
            except Exception as e:                             # noqa: BLE001 — only a held control is waited for
                if getattr(e, "code", "") != "CONTROL_HELD" or self._stop.is_set() or self.tuner._clock() > end:
                    raise
            self.progress = "Waiting for control of the robot…"
            self.tuner._sleep(0.5)

    def _ready_to_write(self, robot) -> None:
        """Before Save / Discard disable the arm: control, and nothing running that this would interrupt."""
        self._stop.clear()
        self._take_control(robot)
        mode = robot.get_status().get("mode")
        if mode not in ("IDLE", "ACTIVE_ERROR"):
            raise Refused(f"The robot is in {mode}: go to IDLE first.")

    # ---- the steps -----------------------------------------------------------------------------------------------------
    def _check_start(self, st: dict, gripper: bool) -> None:
        if st.get("mode") != "IDLE":
            raise Refused(f"The robot is in {st.get('mode')}: start from IDLE.")
        if gripper:
            shm = self.tuner._shm()
            if int(shm.rti["gripper_ctrl_mode"][0]) != 2 or int(shm.gripper["gripper_calibrated"][0]) != 1:
                raise Refused("The gripper must be in firmware mode and calibrated: home the arm first.")
            return
        if st.get("state") != "ENABLED":
            raise Refused("Enable the arm first: the joint moves.")
        if st.get("homed") is not True:
            raise Refused("Home the arm first.")
        if float((st.get("payload") or {}).get("mass") or 0.0) > 0:
            raise Refused("Take the payload off first (and set it to 0): its weight shifts the reading.")

    def _read(self, robot, drive, name) -> dict:
        """The drive's parameters now: {number: value}; Refused when one that is needed did not come."""
        robot.read_drive_parameters(drive, wait=True)
        rows = robot.get_drive_parameters(drive)["drives"][name]["parameters"]
        held = {e["number"]: float(e["value"]) for e in rows if e["value"] is not None}
        missing = [n for n in (ma.OFFSET, ma.R_MOHM, ma.L_UH, ma.ID_SETPOINT, ma.BOARD_ID) if n not in held]
        if missing:
            raise Refused(f"{name}'s drive did not answer for parameter {missing[0]}.")
        return held

    def _check_drive(self, held, drive, name, firmware=ma.MIN_FIRMWARE) -> None:
        fw = drive_facts(self.tuner._shm(), drive, self.tuner.joint_num)["firmware"]
        if fw is None or fw < firmware:
            raise Refused(f"{name}'s drive needs firmware {firmware} (it has {fw or 'not answered'}).")
        if held[ma.ID_SETPOINT] != 0:
            raise Refused(f"{name}'s drive has a d-axis current set (parameter 58 = {held[ma.ID_SETPOINT]:g}): set it to 0.")
        if not (held[ma.R_MOHM] > 0 and held[ma.L_UH] > 0):
            raise Refused(f"{name}'s drive has no motor model (parameters 76 / 77).")

    def _write(self, robot, drive, name, value) -> None:
        """The offset into the drive's RAM, the arm disabled (and left so), read back: a drive refuses silently."""
        robot.disable(wait=True)
        robot.write_drive_parameter(drive, ma.OFFSET, int(value))
        got = self._read(robot, drive, name)[ma.OFFSET]
        if int(got) != int(value):
            raise Refused(f"the drive did not take the value {value} (it holds {got:.0f}).")

    def _put_back(self, robot, drive, name, value) -> None:
        with contextlib.suppress(Exception):                   # an error's hold refuses it; the write works there too
            robot.enter_idle_mode(wait=True)
        try:
            self._write(robot, drive, name, value)
            self.say(f"{name}: the old value {value} is back. The arm is disabled.", "warning")
        except Exception as e:                                 # noqa: BLE001 — said; the cause of the run's end stands
            self.say(f"{name}: THE OLD VALUE {value} COULD NOT BE PUT BACK ({e}). Nothing was saved: switch the robot's "
                     "power off and on, and the drive has it again.", "negative")

    def _send_table(self, robot, drive, name, entries) -> None:
        """A table into the drive's RAM, the arm disabled (and left so; the drive's position jumps by a few counts as it
        takes one), switched on (parameter 53) if it was off."""
        robot.disable(wait=True)
        rep = robot.write_encoder_table(drive, entries)
        if rep.get("state") != "done":
            raise Refused(f"{name}'s drive did not take the table ({rep.get('state')}: {rep.get('take_text')}).")
        if rep.get("in_use") is not True:
            self._switch_table(robot, drive, name, True)

    def _switch_table(self, robot, drive, name, on: bool) -> None:
        """Parameter 53, the drive's table on or off, the arm disabled; read back."""
        robot.disable(wait=True)
        robot.write_drive_parameter(drive, et.P_USE, int(on))
        if robot.read_encoder_table(drive).get("in_use") is not on:
            raise Refused(f"{name}'s drive did not switch its table {'on' if on else 'off'} (parameter 53).")

    def _restore_table(self, robot, drive, name, start) -> None:
        """The table `start` ({"in_use", "entries"}) in force again; one that was not in use: the table switched off."""
        if start["in_use"]:
            self._send_table(robot, drive, name, start["entries"])
        else:
            self._switch_table(robot, drive, name, False)

    def _table_back(self, robot, drive, name, start) -> None:
        with contextlib.suppress(Exception):                   # an error's hold refuses it; the write works there too
            robot.enter_idle_mode(wait=True)
        try:
            self._restore_table(robot, drive, name, start)
            self.say(f"{name}: the table it had is back" + ("" if start["in_use"] else " (switched off)")
                     + ". The arm is disabled.", "warning")
        except Exception as e:                                 # noqa: BLE001 — said; the cause of the run's end stands
            self.say(f"{name}: THE TABLE IT HAD COULD NOT BE PUT BACK ({e}). Nothing was saved: switch the robot's "
                     "power off and on, and the drive has its saved table again.", "negative")

    def _clearance(self, q_now, plan) -> float:
        """The lowest point above the table on the way to the pose and over the stroke, m; Refused when too low."""
        from utility import table_check as tc
        low = math.inf
        for what, a, b in (("the way to the test's pose", q_now, plan["start"]), ("the test", plan["start"], plan["end"])):
            clr, _i, link = self.tuner._table_clearance(tc.line_sweep(a, b))
            if clr < MIN_CLEAR_M:
                raise Refused(f"{what} brings the {link} to {clr * 1e3:.0f} mm above the table (at least "
                              f"{MIN_CLEAR_M * 1e3:.0f} mm): move the arm to standby first.")
            low = min(low, clr)
        return low

    @contextlib.contextmanager
    def _trace(self, joint):
        """RTI's trace read all along: gives a function -> the rows so far, [motor speed, current, position, time]."""
        if self._trace_factory is not None:
            reader = self._trace_factory()
        else:
            from utility.trace_ring import TraceReader
            reader = TraceReader.attach()
        if reader is None:
            raise Refused("RTI's trace is not there (is RTI running?).")
        arrays = {n: s for n, s, _z in reader.layout["arrays"]}
        cols = [arrays[k] + joint - 1 for k in ("m_s", "m_c", "m_p")] + [dict(reader.layout["scalars"])["timestamp"]]
        chunks: list = []
        done, lock = threading.Event(), threading.Lock()

        def poll():
            with lock:
                rows, _lost = reader.poll()
                if len(rows):
                    chunks.append(rows[:, cols].copy())

        def so_far():
            poll()
            return np.concatenate(list(chunks)) if chunks else np.empty((0, 4))

        def pump():
            while not done.is_set():
                with contextlib.suppress(Exception):
                    poll()
                done.wait(0.05)

        reader.poll()                                          # from now on
        th = threading.Thread(target=pump, name="motor-angle-trace", daemon=True)
        th.start()
        try:
            yield so_far
        finally:
            done.set()
            th.join(timeout=2.0)

    def _measure_joint(self, robot, drive, held) -> dict:
        """One measurement of the offset: analyse_joint of a record."""
        return ma.analyse_joint(*self._record_joint(robot, drive, held))

    def _measure_curve(self, robot, drive, held):
        """One record's error per slice of the motor turn (encoder_table.BINS values, deg electrical)."""
        try:
            return ma.error_by_angle(*self._record_joint(robot, drive, held), bins=et.BINS)
        except ValueError as e:
            raise Refused(f"{name_of(drive, self.tuner.joint_num)}: {e}") from None

    def _record_joint(self, robot, drive, held) -> tuple:
        """One record: to the pose, two jogs out and back with a record each (the way out, the way back). -> (the legs
        as motor_angle.analyse_joint takes them, R ohm, L H)."""
        t = self.tuner
        plan = ma.plan_joint(t.xml_cfg, drive, t._jog_settings())
        self._clearance([float(x) for x in robot.get_joints()], plan)
        ext, ext_limit = t._contact_watch(drive, "motor angle calibration")
        read_deg, read_speed, read_cmd = t._joint_readers(robot, drive)
        self._phase = "exec"                                   # before the check: from here stop() stops the robot too
        self._check_stop()
        robot.enter_exec_mode(wait=True)
        try:
            robot.move_joints(plan["start"], speed=MOVE_SPEED)
        finally:
            robot.enter_idle_mode(wait=True)
        self._check_stop()
        self._phase = "jog"
        # A contact only: a joint whose angle is wrong runs rough, and a buzz trip would refuse just the joints that
        # need this (an infinite quiet level never trips).
        guard = lt.MotionGuard(math.inf, lambda: 0.0, stop_fn=lambda: t._guard_client().jog_stop(),
                               disable_fn=lambda: t._guard_client().disable(wait=False), sleep=t._sleep, clock=t._clock,
                               ext_fn=lambda: ext[drive - 1], ext_limit=ext_limit)
        legs = []
        with self._trace(drive) as rows:
            try:
                robot.enter_jog_mode(wait=True)
                guard.baseline()
                if t._guard_threads:
                    guard.start()
                for leg in (1, -1):
                    sign = leg * plan["motor_sign"]
                    trig, level = ma.trigger(sign)
                    mark = len(rows())
                    cap = lt.run_speed(robot, drive, plan["start"][drive - 1], 1, plan["pct"], plan["go_deg"],
                                       plan["ramp_deg"], plan["divider"], read_deg, read_speed, sleep=t._sleep,
                                       clock=t._clock, read_cmd_deg=read_cmd, signals=ma.JOINT_SIGNALS, trigger=trig,
                                       level=level, abort=lambda: self._stop.is_set() or guard.tripped is not None)
                    if cap.get("state") != "done":
                        raise Refused(f"the drive's record ended as {cap.get('state')!r}: nothing to measure.")
                    legs.append((sign, mark, cap))
                    t._sleep(0.3)
            except lt.GuardStop:
                if guard.tripped is not None:
                    raise Refused(f"STOPPED by {guard.what()}. LOOK AT THE ARM: did it touch something?") from None
                raise Stopped("stopped") from None
            finally:
                guard.close()
                with contextlib.suppress(Exception):
                    robot.jog_stop()
                with contextlib.suppress(Exception):
                    robot.enter_idle_mode(wait=True)
                self._phase = ""
            t._sleep(0.2)
            trace = rows()
        r_ohm, l_h = held[ma.R_MOHM] / 1e3, held[ma.L_UH] / 1e6
        self._keep(drive, trace, legs, r_ohm, l_h)
        return ([{"t": c["time_s"], "vel": c["channels"][0], "ud": c["channels"][1], "uq": c["channels"][2],
                  "motor_sign": sign, "trace": trace[mark:, 1:]} for sign, mark, c in legs], r_ohm, l_h)

    def _keep(self, drive, trace, legs, r_ohm, l_h) -> None:
        """The run's raw data beside the tuner's records (TODO/top_speed_accel_files/bemf_offset.py --file reads it)."""
        out = {"trace": trace, "cols": np.arange(4), "meta": np.array([drive, ma.REV_S, r_ohm, l_h])}
        for i, (sign, mark, c) in enumerate(legs):
            out.update({f"leg{i}_mark": np.array(mark), f"leg{i}_s_motor": np.array(sign),
                        f"leg{i}_t": np.asarray(c["time_s"], dtype=float)})
            out.update({f"leg{i}_{s}": np.asarray(c["channels"][k], dtype=float) for k, s in enumerate(ma.JOINT_SIGNALS)})
        with contextlib.suppress(OSError):
            os.makedirs(self.tuner.out_root, exist_ok=True)
            np.savez(os.path.join(self.tuner.out_root, f"bemf_J{drive}_{time.strftime('%Y%m%d_%H%M%S')}.npz"), **out)

    def _measure_gripper(self, robot, drive, held) -> dict:
        """One measurement: the jaws open and close twice (firmware mode), four records. The jaws are released after."""
        t = self.tuner
        g = t._shm().gripper
        if held.get(93, 0.0) < ma.GRIPPER_MIN_STROKE:
            raise Refused("this gripper's stroke is too short to measure its motor's angle.")

        def move(target):
            robot.set_gripper(target, ma.GRIPPER_SPEED, ma.GRIPPER_MA, 1)

        def arrive(target):
            end = t._clock() + 6.0
            while abs(float(g["gripper_position"][0]) - target) > 4:
                self._check_stop()
                if t._clock() > end:
                    raise Refused(f"the jaws stopped at {float(g['gripper_position'][0]):.0f}, not {target}: is something "
                                  "in the way?")
                t._sleep(0.05)
            t._sleep(0.4)

        ticks_s = 500 + ma.GRIPPER_SPEED * 59500 / 255         # the firmware's 0-255 speed scale
        runs: dict = {"open": {}, "close": {}}
        self._phase = "jaws"
        try:
            move(ma.GRIPPER_CLOSED)
            arrive(ma.GRIPPER_CLOSED)
            for part, signals in (("A", ma.GRIPPER_SIGNALS_A), ("B", ma.GRIPPER_SIGNALS_B)):
                for k, target, sign in (("open", ma.GRIPPER_OPEN, 1), ("close", ma.GRIPPER_CLOSED, -1)):
                    self._check_stop()
                    robot.start_drive_capture(drive, signals, divider=ma.GRIPPER_DIVIDER, pretrigger=0, timeout=6.0,
                                              trigger="rising" if sign > 0 else "falling",
                                              level=int(sign * 0.8 * ticks_s / 16))
                    move(target)
                    cap = robot.get_drive_capture(wait=True, timeout=30.0)
                    arrive(target)
                    if cap.get("state") != "done":
                        raise Refused(f"the drive's record ended as {cap.get('state')!r}: nothing to measure.")
                    runs[k][part] = {"t": cap["time_s"], **dict(zip(signals, cap["channels"]))}
        finally:
            self._phase = ""
            with contextlib.suppress(Exception):
                robot.set_gripper(int(float(g["gripper_position"][0])), ma.GRIPPER_SPEED, ma.GRIPPER_MA, 0)
        return ma.analyse_gripper(runs, held[ma.R_MOHM] / 1e3, held[ma.L_UH] / 1e6)


_MODEL: list = [None]


def get_model(xml_cfg, joint_num, shared) -> MotorAngleModel:
    """The process's one model (the dashboard builds its page again at every page load). Only the first call hands the
    tuner its configuration: an old open page must not replace what a newer page load gave it."""
    import gui_loop_tuner as glt
    if _MODEL[0] is None:
        _MODEL[0] = MotorAngleModel(glt.get_model(xml_cfg, joint_num=joint_num, shared=shared))
    return _MODEL[0]


# ---- the page --------------------------------------------------------------------------------------------------------
def add_motor_angle_card(model: MotorAngleModel, shared_data, has_gripper: bool, is_visible=lambda: True) -> dict:
    """The card: a row per drive (its motor angle and, for a joint, its encoder table), Stop while one runs, Save /
    Discard after. Returns its parts for the nets."""
    from nicegui import run, ui

    from gui_page_lifecycle import Guarded

    async def act(fn, *args):
        try:
            return await run.io_bound(fn, *args)
        except Exception as e:                                 # noqa: BLE001 — a page never dies on a refused command
            text = str(e) if isinstance(e, (Refused, ValueError)) else f"{type(e).__name__}: {e}"
            if getattr(e, "code", "") == "CONTROL_HELD":
                text = "Another client holds control of the robot: try again once it has let go."
            ui.notify(text, type="warning", timeout=9000, multi_line=True)
        return None

    async def ask(drive, what="angle"):
        name = name_of(drive, model.tuner.joint_num)
        text = await run.io_bound(model.preview, drive, what)
        with ui.dialog() as dlg, ui.card().classes("max-w-xl"):
            ui.label(f"Calibrate {name}'s motor angle?" if what == "angle" else
                     f"Measure {name}'s encoder table?").classes("text-lg font-bold")
            ui.label(text).classes("text-sm")
            with ui.row().classes("gap-2 justify-end w-full mt-2"):
                ui.button("Cancel", on_click=lambda: dlg.submit(False)).props("outline")
                ui.button("Start", on_click=lambda: dlg.submit(True)).props("color=orange")
        if await dlg:
            await act(model.calibrate if what == "angle" else model.table, drive)

    drives = list(range(1, model.tuner.joint_num + 1 + int(bool(has_gripper))))
    cells: dict = {}
    with ui.card().classes("w-full mt-3"):
        ui.label("Motor angle").classes("text-sm font-semibold text-gray-600 uppercase tracking-wide")
        ui.label(HELP).classes("text-xs text-gray-500 mb-2")
        with ui.grid(columns=9).classes("gap-x-6 gap-y-1 items-center text-sm"):
            for head in ("Drive", "Firmware", "Value", "State", "Error left", "Calibrated (UTC)", "", "Encoder table", ""):
                ui.label(head).classes("text-xs text-gray-500")
            for d in drives:
                cells[d] = {k: ui.label("") for k in ("name", "firmware", "value", "text", "error", "when")}
                cells[d]["button"] = ui.button("Calibrate…", on_click=lambda d=d: ask(d)).props("outline dense size=sm")
                cells[d]["table"] = ui.label("")
                if d <= model.tuner.joint_num:
                    cells[d]["table_button"] = ui.button("Table…", on_click=lambda d=d: ask(d, "table")).props(
                        "outline dense size=sm")
                else:
                    ui.label("")
        with ui.row().classes("items-center gap-3 mt-2"):
            progress = ui.label("").classes("text-sm font-semibold")
            stop = ui.button("Stop", icon="stop", on_click=lambda: run.io_bound(model.stop)).props("color=negative")
            save = ui.button("Save to the drive", icon="save", on_click=lambda: act(model.save)).props("color=primary")
            discard = ui.button("Discard", on_click=lambda: act(model.discard)).props("outline")
        log = ui.label("").classes("text-xs whitespace-pre-line text-gray-700")

    def refresh():
        if not is_visible():
            return
        busy = bool(model.tuner.busy)
        free = not busy and model.pending is None and model.pending_table is None
        for d in drives:
            r = model.row(shared_data, d)
            for k in ("name", "firmware", "value", "text", "error", "when", "table"):
                cells[d][k].set_text(r[k])
            cells[d]["text"].classes(replace=COLOURS.get(r["state"], "text-gray-700"))
            cells[d]["table"].classes(replace=COLOURS.get(r["table_state"], "text-gray-700"))
            cells[d]["button"].set_enabled(free and r["state"] != "needs firmware")
            if "table_button" in cells[d]:
                cells[d]["table_button"].set_enabled(free and r["table_state"] != "needs firmware")
        progress.set_text(model.progress or (f"Busy: {model.tuner.busy}" if busy else ""))
        stop.set_visibility(bool(model.running))
        for b in (save, discard):
            b.set_visibility((model.pending is not None or model.pending_table is not None) and not busy)
        log.set_text("\n".join(f"{at}  {text}" for at, _level, text in model.log))

    ui.timer(1.0, Guarded(refresh, "Motor angle card refresh"))       # not now: the page is still being built
    return {"refresh": refresh, "cells": cells, "stop": stop, "save": save, "discard": discard, "log": log,
            "progress": progress}
