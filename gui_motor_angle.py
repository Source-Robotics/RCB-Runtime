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
from utility import loop_tuning as lt
from utility import motor_angle as ma
from utility.drive_params import READ, SLOTS

HELP = ("Each drive stores the angle between its encoder and its motor. When that angle is off, the motor is weaker and "
        "rougher than it should be, often in one direction only. Calibrate measures it by turning the joint steadily both "
        "ways, corrects it and measures again (1 to 3 minutes a joint); then you decide whether the drive saves it. "
        "Once per drive is enough: it stays in the drive. Needs drive firmware 111.")
MIN_CLEAR_M = 0.030            # above the table, on the way to the pose and over the stroke
MOVE_SPEED = 20                # % of the EXEC speed, to the pose
CONTROL_WAIT_S = 8.0           # the dashboard keeps control for 5 s after its last command (Enable, for one)
SAVE_S = 3.0                   # a drive does not answer for up to ~1 s while it saves
COLOURS = {"calibrated": "text-green-800", "changed": "text-red-700", "not saved": "text-orange-800"}


class Stopped(Refused):
    """The user pressed Stop."""


def name_of(drive: int, joint_num: int) -> str:
    """'J4', or 'gripper' for the drive after the last joint (drives counted from 1)."""
    return f"J{drive}" if drive <= joint_num else "gripper"


def drive_facts(shared_data, drive: int, joint_num: int) -> dict:
    """What the drive reports, from shared memory: {"firmware", "board", "value" (parameter 61)}, None where it has not
    answered (or the running RTI does not publish it)."""
    i = drive - 1
    try:
        if drive <= joint_num:
            fw, board = shared_data.motor["SOFTWARE_VERSION"][i], shared_data.motor["motor_board_id"][i]
        else:
            fw = shared_data.gripper["gripper_motor_sw_version"][0]
            board = shared_data.gripper["gripper_motor_board_id"][0]
        at = i * SLOTS + ma.OFFSET
        read = int(shared_data.rti["drive_params_state"][at]) == READ
        return {"firmware": int(fw) or None, "board": ha.board_text(int(board)),
                "value": int(shared_data.rti["drive_params"][at]) if read else None}
    except (KeyError, IndexError, TypeError, ValueError, AttributeError):
        return {"firmware": None, "board": None, "value": None}


class MotorAngleModel:
    """The calibration's state and actions, without a page. `tuner`: the loop tuner's model (gui_loop_tuner.get_model).
    For tests: `trace_factory()` -> a TraceReader stand-in."""

    def __init__(self, tuner, path=None, trace_factory=None):
        from project_paths import TEMP_DATA_DIR
        self.tuner = tuner
        self.path = str(path or os.path.join(str(TEMP_DATA_DIR), "motor_angle.json"))
        self.running = ""              # the drive being calibrated ("J4")
        self.progress = ""
        self.pending: dict | None = None      # a finished run whose value the drive has not saved
        self.log: collections.deque = collections.deque(maxlen=8)      # (UTC, level, text), newest last
        self._trace_factory = trace_factory
        self._stop = threading.Event()
        self._phase = ""               # "exec" / "jog" / "jaws" while something moves
        self._store, self._mtime = ma.load_store(self.path), self._file_time()

    # ---- what the page shows -------------------------------------------------------------------------------------------
    def _file_time(self):
        try:
            return os.stat(self.path).st_mtime_ns
        except OSError:
            return None

    def store(self) -> dict:
        """The record, read again when its file changed."""
        m = self._file_time()
        if m != self._mtime:
            self._store, self._mtime = ma.load_store(self.path), m
        return self._store

    def row(self, shared_data, drive: int) -> dict:
        """One drive's row: {"name", "firmware", "value", "state", "text", "error", "when"} (texts)."""
        n = self.tuner.joint_num
        name, f = name_of(drive, n), drive_facts(shared_data, drive, n)
        rec = self.store()["drives"].get(f["board"] or "") or {}
        if self.pending is not None and self.pending["drive"] == drive:
            state, text = "not saved", "measured, NOT SAVED yet"
        else:
            state, text = ma.state_of(self.store(), name, f["board"], f["firmware"], f["value"])
        mine = state in ("calibrated", "changed")
        return {"name": name, "firmware": str(f["firmware"] or "—"), "state": state, "text": text,
                "value": "—" if f["value"] is None else f"{f['value']} ({f['value'] / ma.UNITS_PER_DEG:.1f}°)",
                "error": f"{rec['error_left']:+.1f}°" if mine and "error_left" in rec else "",
                "when": str(rec.get("utc", ""))[:16].replace("T", " ") if mine else ""}

    def say(self, text, level="info"):
        self.log.append((time.strftime("%H:%M:%S", time.gmtime()), level, str(text)))

    def preview(self, drive: int) -> str:
        """What a click will do, for the confirmation; never raises, moves nothing."""
        t, name = self.tuner, name_of(drive, self.tuner.joint_num)
        if drive > t.joint_num:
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
        return (f"THE ARM MOVES. It goes to {[round(x) for x in p['start']]}°, then {name} turns from "
                f"{p['start'][drive - 1]:.0f}° to {p['end'][drive - 1]:.0f}° and back at {p['v_dps']:.0f}°/s, twice per "
                f"measurement, at most {ma.MAX_RUNS} measurements. It stays {clear * 1e3:.0f} mm above the table; anything "
                "else around the arm is NOT checked. Between measurements the arm switches itself off and on again. "
                "Nothing may be in the gripper.")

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

    def calibrate(self, drive: int) -> dict:
        """Measure one drive's offset (1..n the joints, n + 1 the gripper) and correct it in the drive's RAM. -> the result,
        also in `pending` (Save or Discard is next) unless the calibrated value was still right. Refused / another
        exception: the old value is back."""
        name = name_of(drive, self.tuner.joint_num)
        if self.pending is not None:
            raise Refused(f"{self.pending['name']} is not saved yet: save or discard it first.")
        with self.tuner._action(f"motor angle {name}") as robot:
            self._stop.clear()
            self.running = name
            started = False
            try:
                self._take_control(robot)
                self._check_start(robot.get_status(), drive > self.tuner.joint_num)
                started = True
                found = self._search(robot, drive, name)
            except Exception as e:
                if self._stop.is_set():
                    self.say(f"{name}: stopped.", "warning")
                    raise Stopped(f"{name}: stopped.") from None
                self.say(f"{name}: {e}", "negative")
                raise
            finally:
                self.running = self.progress = self._phase = ""
                if started:                                    # a refused start leaves the robot's mode alone
                    with contextlib.suppress(Exception):
                        robot.enter_idle_mode(wait=True)
                self.tuner._release(robot)
        p = found
        if p["value"] == p["before"] and ma.state_of(self.store(), name, p["board"], ma.MIN_FIRMWARE, p["value"])[0] == "calibrated":
            self.say(f"{name}: {p['error_left']:+.1f}° off{p['note']}: still right, nothing to save.", "positive")
            return p
        self.pending = p
        self.say(f"{name}: {p['error_before']:+.1f}° off before, {p['error_left']:+.1f}° now (value {p['before']} -> "
                 f"{p['value']}){p['note']}. Save it to the drive?", "positive")
        return p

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
        """The pending value into the drive's flash, and into the record. Leaves the arm disabled (a save needs it)."""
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

    def discard(self) -> None:
        """The pending value dropped: the drive gets its old one back."""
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

    def _check_drive(self, held, drive, name) -> None:
        fw = drive_facts(self.tuner._shm(), drive, self.tuner.joint_num)["firmware"]
        if fw is None or fw < ma.MIN_FIRMWARE:
            raise Refused(f"{name}'s drive needs firmware {ma.MIN_FIRMWARE} (it has {fw or 'not answered'}).")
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
        """One measurement: to the pose, two jogs out and back with a record each (the way out, the way back)."""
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
        return ma.analyse_joint([{"t": c["time_s"], "vel": c["channels"][0], "ud": c["channels"][1],
                                  "uq": c["channels"][2], "motor_sign": sign, "trace": trace[mark:, 1:]}
                                 for sign, mark, c in legs], r_ohm, l_h)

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
    """The card: a row per drive, Stop while one runs, Save / Discard after. Returns its parts for the nets."""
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

    async def ask(drive):
        name = name_of(drive, model.tuner.joint_num)
        text = await run.io_bound(model.preview, drive)
        with ui.dialog() as dlg, ui.card().classes("max-w-xl"):
            ui.label(f"Calibrate {name}'s motor angle?").classes("text-lg font-bold")
            ui.label(text).classes("text-sm")
            with ui.row().classes("gap-2 justify-end w-full mt-2"):
                ui.button("Cancel", on_click=lambda: dlg.submit(False)).props("outline")
                ui.button("Start", on_click=lambda: dlg.submit(True)).props("color=orange")
        if await dlg:
            await act(model.calibrate, drive)

    drives = list(range(1, model.tuner.joint_num + 1 + int(bool(has_gripper))))
    cells: dict = {}
    with ui.card().classes("w-full mt-3"):
        ui.label("Motor angle").classes("text-sm font-semibold text-gray-600 uppercase tracking-wide")
        ui.label(HELP).classes("text-xs text-gray-500 mb-2")
        with ui.grid(columns=7).classes("gap-x-6 gap-y-1 items-center text-sm"):
            for head in ("Drive", "Firmware", "Value", "State", "Error left", "Calibrated (UTC)", ""):
                ui.label(head).classes("text-xs text-gray-500")
            for d in drives:
                cells[d] = {k: ui.label("") for k in ("name", "firmware", "value", "text", "error", "when")}
                cells[d]["button"] = ui.button("Calibrate…", on_click=lambda d=d: ask(d)).props("outline dense size=sm")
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
        for d in drives:
            r = model.row(shared_data, d)
            for k in ("name", "firmware", "value", "text", "error", "when"):
                cells[d][k].set_text(r[k])
            cells[d]["text"].classes(replace=COLOURS.get(r["state"], "text-gray-700"))
            cells[d]["button"].set_enabled(not busy and model.pending is None
                                           and r["state"] not in ("needs firmware",))
        progress.set_text(model.progress or (f"Busy: {model.tuner.busy}" if busy else ""))
        stop.set_visibility(bool(model.running))
        for b in (save, discard):
            b.set_visibility(model.pending is not None and not busy)
        log.set_text("\n".join(f"{at}  {text}" for at, _level, text in model.log))

    ui.timer(1.0, Guarded(refresh, "Motor angle card refresh"))       # not now: the page is still being built
    return {"refresh": refresh, "cells": cells, "stop": stop, "save": save, "discard": discard, "log": log,
            "progress": progress}
