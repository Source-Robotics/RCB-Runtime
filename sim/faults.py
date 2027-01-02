"""Fault injection against the simulated robot (TODO/simulated_robot_plan.md S4, 2026-10-13): each scenario makes
something go wrong — a drive drops off the bus, reports a fault, loses replies, reboots; the executor or RTI dies in
the middle of a motion; the E-stop is pressed (the simulated I/O, hardware/gpio_handler.py); S6 (2026-10-13): the five
drive faults no other scenario raised, and the disturbances of sim/drive_sim.py — a hand pushing a joint past its soft
limit, a runaway, a lagging drive, a buzzing hold — each tripping its safety-monitor check; 2026-10-14: a joint that
cannot reach its endstop while homing (an obstacle: a false stall); 2026-12-08: a joint swinging at full current — and
checks the runtime's reaction in the simulated activity log and the drives' real state
(the simulator's control channel, sim/drives.request). Run by tools/sim_run.py --faults; RTI's death ends the run, so
'rti_lost' runs last.
"""
from __future__ import annotations

import json
import math
import os
import signal
import time

from data.shared_memory_index import ESTOP_1, ESTOP_2
from sim.drives import request
from utility import sim_mode

ACTIVITY = os.path.join("temp_data", "sim", "logs", "activity_rti.log")
ORDER = ("node_lost", "drive_fault", "drive_flags", "reply_loss", "drive_reboot", "hand_push", "push_through",
         "runaway", "tracking_lag", "hold_buzz", "joint_swing", "homing_false_stall", "executor_lost", "estop",
         "stop_after_executor_restart", "gripper_hold", "motors_off_with_error", "gripper_swap", "rti_lost")
# gripper_hold and motors_off_with_error after everything that moves: they switch the motors off, an arm with weight
# (--physics mujoco) sinks into itself there, and the planner refuses a move that brings its links closer still
# (2027-01-01: gripper_hold ran before stop_after_executor_restart, whose move was refused); gripper_swap homes it anew.
# The disturbances (a hand, a runaway, a lag, a buzz, an obstacle) are the ideal joints': not with --physics mujoco
IDEAL_ONLY = ("hand_push", "push_through", "runaway", "tracking_lag", "hold_buzz", "joint_swing", "homing_false_stall")
ARMS = os.path.join("temp_data", "sim", "data", "homing_arms.json")    # the simulated arm table (project_paths)
# gpio_states (uint8[16], data/shared_data.py) read as a FILE, with the name prefix shared_data applies — never
# attached (importing data.shared_data attaches every segment). In simulation the inputs live here.
GPIO_SHM = "/dev/shm/" + os.environ.get("RCB_SHM_PREFIX", "") + "GPIO"   # nosec B108 — shared memory, not a temp file


def _all_rtis_simulated(proc_root="/proc"):
    """True when at least one RTI runs and EVERY running RTI has RCB_SIM=1 — the GPIO segment is a simulated one."""
    pids = sim_mode.other_rti_pids(proc_root)
    if not pids:
        return False
    for pid in pids:
        try:
            with open(os.path.join(proc_root, str(pid), "environ"), "rb") as fh:
                if b"RCB_SIM=1" not in fh.read().split(b"\0"):
                    return False
        except OSError:
            return False
    return True


class Context:
    """What a scenario may touch: the robot (a fresh client per call), the simulator's control channel, the run's own
    processes (kill / restart — never anything else), the simulated activity log."""

    def __init__(self, root, kill, restart, wait_executor):
        self.root = root
        self.kill = kill                    # kill(name, sig)
        self.restart = restart              # restart(name)
        self.wait_executor = wait_executor  # wait_executor(timeout) -> bool
        self.clients = []

    def robot(self):
        from robotclient.client import RobotClient
        r = RobotClient(sync=False)
        r.connect("127.0.0.1", 29000)
        self.clients.append(r)
        return r

    def close(self):
        """After every scenario (2026-12-20): one that crashed kept control, and every one after it was refused. Returns
        what went wrong, in words."""
        said = []
        for r in self.clients:
            try:
                r.disconnect()                          # nothing when the scenario did it
            except Exception as e:                      # noqa: BLE001 — the next scenario connects anew
                said.append(f"a client did not disconnect: {e!r}")
        self.clients = []
        return said

    def home(self, robot):
        """Home the arm. One with weight (--physics mujoco) is put into its park pose first, as a person does with the
        real one: the motors off or braked it sinks, and from there the homing current does not lift J2."""
        if "true_deg" in self.sim(cmd="state"):
            robot.enter_idle_mode(wait=True)
            self.sim(cmd="place", pose="park")
            time.sleep(0.3)
        robot.home(wait=True)                           # waits WAIT_HOMED_TIMEOUT (robotclient)

    def sim(self, **msg):
        """One request to the simulated drives; refused = raised (a fault that was never injected must not pass)."""
        reply = request(msg)
        if not reply.get("ok"):
            raise RuntimeError(f"the simulated drives refused {msg}: {reply.get('error')}")
        return reply

    def gpio(self, index, value):
        """Set a SIMULATED input (one byte of the GPIO segment). Refused unless every running RTI is a simulated one:
        a real robot's inputs are never written."""
        if not _all_rtis_simulated():
            raise RuntimeError("refusing to write GPIO inputs: the running RTI is not a simulated one")
        fd = os.open(GPIO_SHM, os.O_WRONLY)
        try:
            os.pwrite(fd, bytes([int(value)]), int(index))
        finally:
            os.close(fd)

    def nodes(self):
        return {int(k): v for k, v in self.sim(cmd="state")["nodes"].items()}

    def activity_mark(self):
        p = os.path.join(self.root, ACTIVITY)
        return os.path.getsize(p) if os.path.exists(p) else 0

    def activity_since(self, mark):
        out = []
        try:
            with open(os.path.join(self.root, ACTIVITY)) as fh:
                fh.seek(mark)
                for line in fh:
                    try:
                        out.append(json.loads(line))
                    except ValueError:
                        pass
        except OSError:
            pass
        return out

    @staticmethod
    def names_joint(entry, joint):
        """The entry is about this joint (1-based): its message is "joint <n>", or "joint <n>: <the values>" — RTI puts
        a fault's measured values after the colon (utility/fault_details.py, 2026-10-15: "joint 1: 38 C"). Its clear
        ("joint <n>: cleared") is not the event."""
        msg, head = entry.get("message") or "", f"joint {joint}"
        return msg == head or (msg.startswith(head + ": ") and msg != head + ": cleared")

    def has(self, mark, code, joint=None):
        """An activity entry with this code since `mark` — for a joint, one that names it (names_joint)."""
        return any(e.get("code") == code and (joint is None or self.names_joint(e, joint))
                   for e in self.activity_since(mark))

    def joint_errors(self, mark, joint):
        return [e.get("code") for e in self.activity_since(mark)
                if e.get("level") == "error" and self.names_joint(e, joint)]

    def ready(self, robot, home=False):
        """Errors cleared, ENABLED (and homed when asked) — the state every motion scenario starts from."""
        robot.clear_errors(wait=True)
        time.sleep(0.3)
        robot.enable(wait=True)
        st = robot.status()
        if home and st.get("homed") is not True:
            self.home(robot)
        return robot.status()


_CFG: dict = {}


def _cfg():
    """The active robot's config (read once): ticks per radian, speed ceilings, soft limits — for the S6 scenarios."""
    if not _CFG:
        import config.xml_parser as xp
        from project_paths import GRIPPERS_DIR, ROBOTS_DIR, SYSTEM_XML
        sysc = xp.load_system_config(SYSTEM_XML, ROBOTS_DIR)
        _CFG.update(xp.load_full_robot_config(str(sysc["robot_xml_path"]), grippers_dir=GRIPPERS_DIR,
                                              active_gripper=sysc["active_gripper"]))
    return _CFG


def _ticks_per_rad(j):
    c = _cfg()
    return (2 ** float(c["motor_encoder"][j])) * abs(float(c["gear_ratio"][j])) / (2 * math.pi)


def _after_homing_deg(j):
    """Where a homing leaves joint j (0-based), in degrees: its last <move_to> in the homing sequence — where every
    re-homing in the simulator starts from (and succeeds)."""
    moves = [m for step in _cfg()["homing_sequence"] for m in step.get("move_to", []) if m["joint"] == j]
    return math.degrees(moves[-1]["position_rad"])


def _push_to(ctx, robot, j, target_deg, deg_per_s=15.0, timeout=25.0):
    """Turn joint j (0-based) by HAND (the simulator's push: a limp joint only) until it reads target_deg. The motor's
    direction is found by trying: a short push of +ticks, and whether the joint's ANGLE went up or down."""
    speed = math.radians(deg_per_s) * _ticks_per_rad(j)
    t0 = time.monotonic()
    a0 = float(robot.get_joints()[j])
    ctx.sim(cmd="physics", node=j, kind="push", speed=speed, ms=300)
    time.sleep(0.35)
    a1 = float(robot.get_joints()[j])
    sign = 1.0 if a1 > a0 else -1.0                      # the tick direction that RAISES the angle
    while time.monotonic() - t0 < timeout:
        a = float(robot.get_joints()[j])
        if abs(a - target_deg) < 0.4:
            break
        ctx.sim(cmd="physics", node=j, kind="push", speed=(sign if a < target_deg else -sign) * speed, ms=120)
        time.sleep(0.1)
    ctx.sim(cmd="physics", node=j, kind="clear")
    return float(robot.get_joints()[j])


def _wait(pred, timeout, step=0.05):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        v = pred()
        if v:
            return v
        time.sleep(step)
    return pred()


def node_lost(ctx, notes):
    """J3's drive silent 0.6 s (a cable pulled): J3:CAN_LOST latches (an error), then Clear Errors recovers."""
    r = ctx.robot()
    ctx.ready(r)
    mark = ctx.activity_mark()
    ctx.sim(cmd="silence", node=2, ms=600)
    got = _wait(lambda: ctx.has(mark, "CAN_LOST", 3), 2.0)
    _wait(lambda: r.status().get("err") == 1, 1.5)       # status() is the event stream's latest snapshot: it can lag
    st = r.status()
    notes.append(f"J3 CAN_LOST {'latched' if got else 'NOT latched'} (and J3 WATCHDOG: {ctx.has(mark, 'WATCHDOG', 3)} — the silent "
                 f"drive received nothing either); err={st.get('err')} state={st.get('state')}")
    time.sleep(0.8)
    r.clear_errors(wait=True)
    rec = _wait(lambda: r.status().get("err") == 0, 3.0)
    notes.append(f"after the drive answers again + Clear Errors: err={r.status().get('err')}")
    r.disconnect()
    return bool(got) and st.get("err") == 1 and bool(rec)


def drive_fault(ctx, notes):
    """J2's drive reports a driver fault: J2:DRIVER latches; cleared once the fault is gone and Clear Errors."""
    r = ctx.robot()
    ctx.ready(r)
    mark = ctx.activity_mark()
    ctx.sim(cmd="fault", node=1, kind="driver")
    got = _wait(lambda: ctx.has(mark, "DRIVER", 2), 2.0)
    _wait(lambda: r.status().get("err") == 1, 1.5)
    st = r.status()
    notes.append(f"J2:DRIVER {'latched' if got else 'NOT latched'}; err={st.get('err')}")
    ctx.sim(cmd="fault", node=1, kind="clear")
    time.sleep(0.2)
    r.clear_errors(wait=True)
    rec = _wait(lambda: r.status().get("err") == 0, 3.0)
    notes.append(f"fault gone + Clear Errors: err={r.status().get('err')}")
    r.disconnect()
    return bool(got) and st.get("err") == 1 and bool(rec)


def reply_loss(ctx, notes):
    """J6's drive loses every 2nd reply for 5 s: J6:CAN_REPLY_MISSED_WARNING (warn only — no error, the arm keeps
    working)."""
    r = ctx.robot()
    ctx.ready(r)
    mark = ctx.activity_mark()
    ctx.sim(cmd="drop", node=5, every=2, ms=5000)
    got = _wait(lambda: ctx.has(mark, "CAN_REPLY_MISSED_WARNING", 6), 6.0, step=0.2)
    st = r.status()
    dropped = ctx.nodes()[5]["dropped"]
    notes.append(f"J6:CAN_REPLY_MISSED_WARNING {'raised' if got else 'NOT raised'}; {dropped} replies dropped; "
                 f"err={st.get('err')}")
    time.sleep(2.0)                              # let the drop window end before the next scenario
    r.disconnect()
    return bool(got) and st.get("err") == 0


def drive_reboot(ctx, notes):
    """J4's drive reboots (0.15 s without power: its config gone): RTI's reconnect reload must re-send it — the
    watchdog 100 ms and J4's current limit back on the drive — and nothing latches (a short stale only).
    The drive records the reboot itself (2026-10-25): it booted with its watchdog wiped (wd_at_boot 0) and RTI wrote
    the watchdog and the limits again since (wd_writes / limit_writes since that boot). Polling for the wiped config
    raced RTI's reload (~0.1 s after the drive answered): the 50 ms poll came after it on 2026-10-25."""
    r = ctx.robot()
    ctx.ready(r)
    before = ctx.nodes()[3]
    mark = ctx.activity_mark()
    ctx.sim(cmd="reboot", node=3, ms=150)
    _wait(lambda: not ctx.nodes()[3]["silent"], 1.0)
    restored = _wait(lambda: ctx.nodes()[3]["wd_time_ms"] == before["wd_time_ms"]
                     and ctx.nodes()[3]["current_limit"] == before["current_limit"], 2.0)
    now = ctx.nodes()[3]
    st = r.status()
    errs = ctx.joint_errors(mark, 4)
    rebooted = now["boots"] == before["boots"] + 1 and now["wd_at_boot"] == 0
    reloaded = now["wd_writes"] >= 1 and now["limit_writes"] >= 1
    notes.append(f"rebooted: {now['boots'] - before['boots']} boot(s), its watchdog at boot {now['wd_at_boot']} ms; "
                 f"RTI's reload since: {now['wd_writes']} watchdog / {now['limit_writes']} limit write(s); now "
                 f"{now['wd_time_ms']} ms, {now['current_limit']:.0f} mA (before: {before['wd_time_ms']} ms, "
                 f"{before['current_limit']:.0f}); err={st.get('err')} {errs or ''}")
    r.disconnect()
    return rebooted and reloaded and bool(restored) and st.get("err") == 0 and not errs


def executor_lost(ctx, notes):
    """The executor killed in the middle of an EXEC move: RTI trips EXEC_LINK_LOST, brakes along the path it has (a
    brake-first error, utility/error_checks.py; 2026-12-20: this expected a stop on the spot) and holds there, disabled;
    the executor restarted, the robot recovers."""
    r = ctx.robot()
    ctx.ready(r, home=True)
    r.enter_exec_mode(wait=True)
    q = [float(v) for v in r.get_joints()]
    q[0] += 25.0
    p_start = ctx.nodes()[0]["position"]
    r.move_joints(*q, speed=30)                   # ~3 s; a slow move's jerk-limited start barely moves for seconds
    _wait(lambda: abs(ctx.nodes()[0]["position"] - p_start) > 500, 6.0)
    p0 = ctx.nodes()[0]["position"]
    time.sleep(0.2)
    moving = abs(ctx.nodes()[0]["position"] - p0) > 20.0
    mark = ctx.activity_mark()
    ctx.kill("executor", signal.SIGKILL)
    got = _wait(lambda: ctx.has(mark, "EXEC_LINK_LOST"), 3.0)
    p_trip = ctx.nodes()[0]["position"]
    time.sleep(0.6)
    p1 = ctx.nodes()[0]["position"]
    time.sleep(0.5)
    p2 = ctx.nodes()[0]["position"]
    braked = abs(p1 - p_trip) / _ticks_per_rad(0) * 180.0 / math.pi
    notes.append(f"J1 moving before the kill: {moving}; EXEC_LINK_LOST {'latched' if got else 'NOT latched'}; braked in "
                 f"{braked:.2f} deg, then {abs(p2 - p1):.1f} ticks in 0.5 s")
    ctx.restart("executor")
    up = ctx.wait_executor(60.0)
    ok_rec = False
    if up:
        r2 = ctx.robot()
        st = ctx.ready(r2)
        ok_rec = st.get("err") == 0 and st.get("state") == "ENABLED"
        notes.append(f"executor restarted: err={st.get('err')} state={st.get('state')} homed={st.get('homed')}")
        r2.disconnect()
    else:
        notes.append("the executor did not come back")
    return moving and bool(got) and braked < 3.0 and abs(p2 - p1) < 5.0 and ok_rec


def estop(ctx, notes):
    """The E-stop pressed in the middle of an EXEC move (the simulated I/O, both channels): ESTOP latches, the robot
    disables and J1 stops; Clear Errors does NOT clear it while the button is pressed; released + Clear Errors +
    Enable, the robot works again."""
    r = ctx.robot()
    try:
        ctx.ready(r, home=True)
        r.enter_exec_mode(wait=True)
        q = [float(v) for v in r.get_joints()]
        q[0] += 25.0
        p_start = ctx.nodes()[0]["position"]
        r.move_joints(*q, speed=30)
        _wait(lambda: abs(ctx.nodes()[0]["position"] - p_start) > 500, 6.0)
        p0 = ctx.nodes()[0]["position"]
        time.sleep(0.2)
        moving = abs(ctx.nodes()[0]["position"] - p0) > 20.0
        mark = ctx.activity_mark()
        ctx.gpio(ESTOP_1, 0)                          # pressed = LOW, both channels as a real button does
        ctx.gpio(ESTOP_2, 0)
        got = _wait(lambda: ctx.has(mark, "ESTOP"), 2.0)
        _wait(lambda: r.status().get("err") == 1, 1.5)
        p1 = ctx.nodes()[0]["position"]
        time.sleep(0.5)
        p2 = ctx.nodes()[0]["position"]
        st = r.status()
        r.clear_errors(wait=False)                    # still pressed: must not clear
        time.sleep(0.5)
        held = r.status().get("err") == 1
        notes.append(f"J1 moving before: {moving}; ESTOP {'latched' if got else 'NOT latched'}; state={st.get('state')} "
                     f"err={st.get('err')}; J1 after: {abs(p2 - p1):.1f} ticks in 0.5 s; Clear Errors while pressed "
                     f"{'refused (err stays 1)' if held else 'CLEARED IT'}")
        ctx.gpio(ESTOP_1, 1)
        ctx.gpio(ESTOP_2, 1)
        time.sleep(0.2)
        r.clear_errors(wait=True)
        rec = _wait(lambda: r.status().get("err") == 0, 3.0)
        r.enable(wait=True)
        st2 = r.status()
        notes.append(f"released + Clear Errors + Enable: err={st2.get('err')} state={st2.get('state')} "
                     f"homed={st2.get('homed')}")
        return (moving and bool(got) and st.get("state") == "DISABLED" and abs(p2 - p1) < 5.0 and held
                and bool(rec) and st2.get("state") == "ENABLED")
    finally:
        try:
            ctx.gpio(ESTOP_1, 1)                      # never leave the simulated button pressed
            ctx.gpio(ESTOP_2, 1)
        except (OSError, RuntimeError):
            pass
        r.disconnect()


def drive_flags(ctx, notes):
    """The five drive faults no other scenario raises — temperature, encoder, vbus, velocity, current — each on its own
    joint: the matching J{n}:<FAULT> latches (the robot disables), and clears once the fault is gone and Clear Errors."""
    r = ctx.robot()
    ok = True
    try:
        for kind, node in (("temperature", 0), ("encoder", 1), ("vbus", 2), ("velocity", 3), ("current", 4)):
            ctx.ready(r)
            mark = ctx.activity_mark()
            ctx.sim(cmd="fault", node=node, kind=kind)
            got = _wait(lambda k=kind, n=node: ctx.has(mark, k.upper(), n + 1), 2.0)
            ctx.sim(cmd="fault", node=node, kind="clear")
            time.sleep(0.2)
            r.clear_errors(wait=True)
            rec = _wait(lambda: r.status().get("err") == 0, 3.0)
            notes.append(f"J{node + 1}:{kind.upper()} {'latched' if got else 'NOT latched'}; after Clear Errors "
                         f"err={r.status().get('err')}")
            ok = ok and bool(got) and bool(rec)
    finally:
        for node in range(5):
            ctx.sim(cmd="fault", node=node, kind="clear")
        r.disconnect()
    return ok


def hand_push(ctx, notes):
    """A hand turns J5 past its soft limit in freedrive (IDLE, the joint limp): J5:SOFT_LIMIT_WARNING — a warning, never
    an error (the robot commands no motion there) — and turned back inside it clears; then the robot can move again."""
    r = ctx.robot()
    try:
        ctx.ready(r, home=True)
        r.enter_idle_mode(wait=True)
        lim = math.degrees(float(_cfg()["software_joint_limit_positive"][4]))
        mark = ctx.activity_mark()
        past = _push_to(ctx, r, 4, lim + 1.5)
        warned = _wait(lambda: ctx.has(mark, "SOFT_LIMIT_WARNING", 5), 2.0)
        err = r.status().get("err")
        inside = _push_to(ctx, r, 4, lim - 4.0)
        time.sleep(0.5)
        live = [e for e in (r.status().get("errors") or []) if "SOFT_LIMIT_WARNING" in str(e)]
        notes.append(f"J5 pushed to {past:.1f} deg (soft limit {lim:.1f}): SOFT_LIMIT_WARNING "
                     f"{'raised' if warned else 'NOT raised'}, err={err}; back to {inside:.1f}: still live: {bool(live)}")
        return bool(warned) and err == 0 and past > lim + 0.5 and inside < lim and not live
    finally:
        ctx.sim(cmd="physics", node=4, kind="clear")
        r.disconnect()


def push_through(ctx, notes):
    """A hand pushes J5 through everything freedrive has (IDLE): past its soft limit -> SOFT_LIMIT_WARNING, through its
    wall's breakthrough -> JOINT_WALL_WARNING (both warnings, no stop), past its hard limit + the endstop tolerance ->
    BEYOND_ENDSTOP (an error: the robot disables and homing is invalidated). Pushed back where it stood, cleared and
    re-homed, the
    robot works. (Found by accident 2026-10-13, when a scenario pushed the wrong way — the stack behaved; now pinned.)"""
    r = ctx.robot()
    try:
        ctx.ready(r, home=True)
        r.enter_idle_mode(wait=True)
        c = _cfg()
        soft, hard = (math.degrees(float(c["software_joint_limit_positive"][4])),
                      math.degrees(float(c["joint_limit_positive"][4])))
        wall = soft + min(hard - soft, 15.0)                  # the auto breakthrough (docs/safety_zones.md §2b)
        home_pose = _after_homing_deg(4)                       # where the re-homing starts from: J5 goes back here
        mark = ctx.activity_mark()
        _push_to(ctx, r, 4, soft + 2.0)
        w1 = _wait(lambda: ctx.has(mark, "SOFT_LIMIT_WARNING", 5), 2.0)
        _push_to(ctx, r, 4, wall + 2.0)
        w2 = _wait(lambda: ctx.has(mark, "JOINT_WALL_WARNING", 5), 2.0)
        err_mid = r.status().get("err")
        _push_to(ctx, r, 4, hard + 12.0)
        e3 = _wait(lambda: ctx.has(mark, "BEYOND_ENDSTOP", 5), 2.0)
        _wait(lambda: r.status().get("err") == 1, 2.0)
        st = r.status()
        # back where it stood (2026-11-18): from soft - 5 deg J5's homing (its nudges, then its search) passed its
        # 240 deg travel limit (<homing_max_travel_deg>, 2026-11-16) and failed — rightly: start it where homings start.
        # 2026-11-20 (review batch 9): with BEYOND_ENDSTOP latched the robot is in ACTIVE_ERROR and HOLDS every joint,
        # and the simulator's push moves only a limp joint — so the push back never moved J5: it stayed ~10 deg past
        # its endstop and the re-homing searched away from it (J5:HOMING_FAILED after 240 deg in every run since
        # 11-18). As at the arm: the motors off (safety_stop, allowed with an error latched), J5 pushed back by hand,
        # the motors on again (release -> ACTIVE_ERROR), then Clear Errors.
        # 2026-11-21: "where it stood" was not where homings start — hand_push runs just before and leaves J5 near its
        # soft limit (88 deg), so the re-homing still ran out of travel. J5 now goes back to where a homing leaves it.
        r.safety_stop()
        off = _wait(lambda: r.status().get("mode") == "SAFETY_STOP", 2.0)
        back_at = _push_to(ctx, r, 4, home_pose)
        r.release_safety_stop()
        _wait(lambda: r.status().get("mode") == "ACTIVE_ERROR", 2.0)
        r.clear_errors(wait=True)
        st2 = ctx.ready(r, home=True)
        notes.append(f"soft {soft:.1f} / wall {wall:.1f} / hard {hard:.1f} deg: SOFT_LIMIT_WARNING {w1}, JOINT_WALL_WARNING "
                     f"{w2} (err {err_mid}), BEYOND_ENDSTOP {e3} (err {st.get('err')}, homed {st.get('homed')}); "
                     f"motors off {'entered' if off else 'NOT entered'}, pushed back to {back_at:.1f} deg (where a homing "
                     f"leaves it: {home_pose:.1f}), cleared, re-homed: err={st2.get('err')} homed={st2.get('homed')}")
        return (bool(w1) and bool(w2) and err_mid == 0 and bool(e3) and st.get("err") == 1 and st.get("homed") is not True
                and st2.get("err") == 0 and st2.get("homed") is True)
    finally:
        ctx.sim(cmd="physics", node=4, kind="clear")
        r.disconnect()


def runaway(ctx, notes):
    """J6 runs away for 0.15 s at 1.6x its speed ceiling while EXEC holds it (a drive moving on its own): J6:OVERSPEED
    stops the robot (the reaction where the robot drives the arm since 2026-12-01; a warning before), J6 stands where the
    stop left it, still homed; cleared and enabled, the robot works again."""
    r = ctx.robot()
    try:
        ctx.ready(r, home=True)
        r.enter_exec_mode(wait=True)
        a0 = float(r.get_joints()[5])
        speed = 1.6 * float(_cfg()["joint_velocity_limit"][5]) * _ticks_per_rad(5)
        mark = ctx.activity_mark()
        ctx.sim(cmd="physics", node=5, kind="runaway", speed=speed, ms=150)
        got = _wait(lambda: ctx.has(mark, "OVERSPEED", 6), 2.0)
        _wait(lambda: r.status().get("err") == 1, 1.5)
        time.sleep(0.5)
        a1 = float(r.get_joints()[5])
        time.sleep(0.5)
        still = abs(float(r.get_joints()[5]) - a1)
        st = r.status()
        st2 = ctx.ready(r)
        notes.append(f"J6:OVERSPEED {'latched' if got else 'NOT latched'}; err={st.get('err')} mode={st.get('mode')} "
                     f"homed={st.get('homed')}; J6 {a1 - a0:+.1f} deg from its hold, {still:.2f} deg more in 0.5 s; cleared "
                     f"and enabled: err={st2.get('err')} state={st2.get('state')}")
        return (bool(got) and st.get("err") == 1 and st.get("mode") == "ACTIVE_ERROR" and st.get("homed") is True
                and still < 0.1 and st2.get("err") == 0 and st2.get("state") == "ENABLED")
    finally:
        ctx.sim(cmd="physics", node=5, kind="clear")
        r.disconnect()


def tracking_lag(ctx, notes):
    """J4's drive follows its position target with a 0.3 s lag during an EXEC move (a weak or saturated drive): the
    tracking error grows past J4's limit -> J4:TRACKING_WARNING; the same move without the lag raises none."""
    r = ctx.robot()
    try:
        ctx.ready(r, home=True)
        r.enter_exec_mode(wait=True)
        q = [float(v) for v in r.get_joints()]
        mark = ctx.activity_mark()
        r.move_joints(*[v + (20.0 if k == 3 else 0.0) for k, v in enumerate(q)], speed=50)
        r.wait_idle(timeout=30)
        clean = not ctx.has(mark, "TRACKING_WARNING", 4)
        mark = ctx.activity_mark()
        ctx.sim(cmd="physics", node=3, kind="lag", tau=0.3, ms=15000)
        r.move_joints(*q, speed=50)
        r.wait_idle(timeout=30, raise_on_error=False)
        got = _wait(lambda: ctx.has(mark, "TRACKING_WARNING", 4), 2.0)
        st = r.status()
        notes.append(f"J4 +20 deg at 50 % without a lag: TRACKING_WARNING {'none' if clean else 'RAISED'}; back with a "
                     f"0.3 s lag: {'raised' if got else 'NOT raised'}; err={st.get('err')}")
        return clean and bool(got) and st.get("err") == 0
    finally:
        ctx.sim(cmd="physics", node=3, kind="clear")
        r.disconnect()


def hold_buzz(ctx, notes):
    """J3's measured current swings +-300 mA at 60 Hz while EXEC holds it still (the whine of too-high gains):
    J3:HOLD_OSCILLATION_WARNING after the monitor's 1.5 s sustain — a warning, never a stop; none before 1 s."""
    r = ctx.robot()
    try:
        ctx.ready(r, home=True)
        r.enter_exec_mode(wait=True)
        time.sleep(0.5)
        mark = ctx.activity_mark()
        t0 = time.monotonic()
        ctx.sim(cmd="physics", node=2, kind="buzz", ma=300.0, hz=60.0, ms=4000)
        time.sleep(1.0)
        early = ctx.has(mark, "HOLD_OSCILLATION_WARNING", 3)
        got = _wait(lambda: ctx.has(mark, "HOLD_OSCILLATION_WARNING", 3), 4.0)
        after = time.monotonic() - t0
        st = r.status()
        notes.append(f"J3:HOLD_OSCILLATION_WARNING {'raised' if got else 'NOT raised'} ~{after:.1f} s in (none at 1 s: "
                     f"{not early}); err={st.get('err')}")
        return bool(got) and not early and st.get("err") == 0
    finally:
        ctx.sim(cmd="physics", node=2, kind="clear")
        r.disconnect()


def joint_swing(ctx, notes):
    """J1's motor pulls to and fro at its full current while EXEC holds it (2 Hz, as the arm's J1 did after a hard Stop):
    J1:JOINT_SWING stops the robot within 1.5 s, still homed; cleared and enabled, it holds again."""
    r = ctx.robot()
    try:
        ctx.ready(r, home=True)
        r.enter_exec_mode(wait=True)
        time.sleep(0.5)
        mark = ctx.activity_mark()
        t0 = time.monotonic()
        ctx.sim(cmd="physics", node=0, kind="buzz", ma=float(_cfg()["motor_Ilim"][0]), hz=2.0, ms=3000)
        got = _wait(lambda: ctx.has(mark, "JOINT_SWING", 1), 2.5)
        after = time.monotonic() - t0
        _wait(lambda: r.status().get("err") == 1, 1.5)
        st = r.status()
        ctx.sim(cmd="physics", node=0, kind="clear")
        st2 = ctx.ready(r)
        notes.append(f"J1:JOINT_SWING {'latched' if got else 'NOT latched'} after {after:.1f} s; err={st.get('err')} "
                     f"mode={st.get('mode')} homed={st.get('homed')}; cleared and enabled: err={st2.get('err')}")
        return (bool(got) and after < 1.5 and st.get("err") == 1 and st.get("mode") == "ACTIVE_ERROR"
                and st.get("homed") is True and st2.get("err") == 0)
    finally:
        ctx.sim(cmd="physics", node=0, kind="clear")
        r.disconnect()


def _known_arm(ctx):
    """True when the simulated arm table holds a KNOWN arm (robotics/homing_arms.py: learned after 3 homings)."""
    try:
        with open(os.path.join(ctx.root, ARMS)) as fh:
            return any(a.get("known") for a in json.load(fh).get("arms", []))
    except (OSError, ValueError):
        return False


def _alias_deg(ctx, j):
    """Where joint j's drive is now against its endstop, in joint degrees: (all the way, modulo one motor revolution).
    The arm check compares latches modulo a revolution, so an obstacle that far is all it can see of a false stall."""
    n = ctx.nodes()[j]
    rev = 2.0 ** float(_cfg()["motor_encoder"][j])
    per_tick = 360.0 / rev / abs(float(_cfg()["gear_ratio"][j]))
    d = abs(n["position"] - n["stop"])
    return d * per_tick, min(d % rev, rev - d % rev) * per_tick


def homing_false_stall(ctx, notes):
    """J2 cannot reach its endstop while homing — an obstacle where it starts (2026-10-14, the user's case: J2 left
    away from its park pose, a load the homing current cannot lift; or something in the way). It stalls there, backs
    off, stalls there again: the two passes agree, so only the arm check can tell. With a known arm it must be caught as
    soon as J2 homes, in one of the two ways of robotics/homing_arms.check_so_far — which one depends on who homes first:
    another joint first (the arm is recognised by it): homing ASKS about J2 and Stop answers it; J2 first (no arm has J2
    there): J2:HOMING_FAILED (2026-12-20: today's sequence; the scenario knew only the question). The homing ends, not
    homed; then the obstacle gone + Clear Errors + Enable + Home -> homed. Starts from a fresh homing, so the obstacle
    sits at the homing sequence's own end pose (deterministic)."""
    r = ctx.robot()
    try:
        ctx.ready(r)
        for n in range(1, 4):                            # the end pose; on a fresh tree the arm table learns the arm
            r.enter_idle_mode(wait=True)                 # homing starts from IDLE (a scenario before may leave EXEC)
            r.home(wait=True)
            if _known_arm(ctx):
                break
            notes.append(f"homing {n}: the arm table is still learning the simulated arm")
            ctx.ready(r)
        if not _known_arm(ctx):
            notes.append("no KNOWN arm in the simulated arm table after 3 homings — the check cannot run")
            return False
        full, seen = _alias_deg(ctx, 1)
        notes.append(f"J2's obstacle: {full:.1f} deg before its endstop — {seen:.2f} deg modulo a motor revolution "
                     f"(what the arm check sees; > 1 deg needed)")
        ctx.ready(r)
        r.enter_idle_mode(wait=True)
        j5_before = float(r.get_joints()[4])               # where this homing begins: J5 goes back here after the Stop
        mark = ctx.activity_mark()
        ctx.sim(cmd="physics", node=1, kind="block", ms=600000)
        r.home(wait=False)
        if not _wait(lambda: r.status().get("mode") == "HOMING", 3.0):
            notes.append(f"the homing never started (mode {r.status().get('mode')})")
            return False
        # Since 2026-11-16 (the user: "pause and ask") a joint off the recognised arm's spot does not fail the homing:
        # homing holds the arm and ASKS (status homing_question). The false stall is caught when J2 is asked about;
        # Stop is the "no" — the homing ends, the arm not homed (it used to be J2:HOMING_FAILED, an error).
        _wait(lambda: "J2" in (r.status().get("homing_question") or {}) or ctx.has(mark, "HOMING_FAILED", 2), 90.0)
        q = r.status().get("homing_question") or {}
        failed = ctx.has(mark, "HOMING_FAILED", 2)
        notes.append(f"J2's false stall: {'homing FAILED at once' if failed else f'homing question: {q}'}")
        if not failed:
            r.stop(wait=True)
        _wait(lambda: r.status().get("mode") != "HOMING", 5.0)
        _wait(lambda: not failed or r.status().get("err") == 1, 2.0)
        st = r.status()
        notes.append(f"after {'it' if failed else 'Stop'}: mode={st.get('mode')} homed={st.get('homed')} "
                     f"question={st.get('homing_question')} "
                     f"J5 {float(r.get_joints()[4]):.1f} deg")
        caught = ((st.get("err") == 1 if failed else abs(float(q.get("J2", 0.0))) > 1.0) and st.get("mode") != "HOMING"
                  and st.get("homed") is not True and not st.get("homing_question"))
    finally:
        ctx.sim(cmd="physics", node=1, kind="clear")
    try:
        # 2026-11-21: the Stop comes between J5's two nudges (+108 deg, then -52 deg once J3 has homed), so J5 stood
        # 108 deg above where this homing began, and the re-homing from there needs more than J5's 240 deg of travel
        # (<homing_max_travel_deg>, 2026-11-16) — because the simulator re-homes from the homing's END pose, ~90 deg
        # above the park pose the arm homes from (at the arm the same re-homing fits). As at the arm: the motors off,
        # J5 back by hand, the motors on.
        r.safety_stop()
        _wait(lambda: r.status().get("mode") == "SAFETY_STOP", 2.0)
        back_at = _push_to(ctx, r, 4, j5_before)
        r.release_safety_stop()
        _wait(lambda: r.status().get("mode") != "SAFETY_STOP", 2.0)
        notes.append(f"motors off, J5 pushed back to {back_at:.1f} deg (where the homing began: {j5_before:.1f})")
        r.clear_errors(wait=True)
        time.sleep(0.3)
        r.enable(wait=True)
        r.enter_idle_mode(wait=True)
        # 2026-11-20 (review batch 9): this re-homing failed J5 (240 deg without its endstop) in every run since 11-18;
        # where J5 stands before it, and the failure as a note instead of a crash that hid it.
        notes.append(f"before the re-homing: J5 {float(r.get_joints()[4]):.1f} deg, mode {r.status().get('mode')}")
        try:
            r.home(wait=True)
        except Exception as e:                            # HomingFailed: kept as a note, the scenario fails below
            notes.append(f"the re-homing failed: {e}")
        st = r.status()
        notes.append(f"obstacle gone + Clear Errors + Enable + Home: homed={st.get('homed')} err={st.get('err')}")
    finally:
        r.disconnect()        # 2026-11-18: a raise here left control held and failed every scenario after it
    return caught and seen > 1.0 and st.get("homed") is True and st.get("err") == 0


def rti_lost(ctx, notes):
    """RTI killed while J1 approaches its endstop in SPEED mode (homing): every drive's CAN watchdog (100 ms) must trip
    ~100 ms after the last command, and J1 stop there — not run on to the endstop (with 5 s it would have)."""
    r = ctx.robot()
    ctx.ready(r)
    r.home(wait=False)
    # J1 homes after the first step's pre-moves — J3's <approach> can take up to its 10 s timeout (2026-10-14)
    _wait(lambda: abs(ctx.nodes()[0]["speed"]) > 1000, 20.0)
    speed = ctx.nodes()[0]["speed"]
    ctx.kill("RTI", signal.SIGKILL)
    time.sleep(0.6)
    n = ctx.nodes()
    time.sleep(0.3)
    n2 = ctx.nodes()
    rows, ok = [], True
    for k in sorted(n):
        d = n[k]
        gap = None if d["trip_ms"] is None or d["last_cmd_ms"] is None else d["trip_ms"] - d["last_cmd_ms"]
        good = gap is not None and 100 <= gap <= 110 and d["watchdog_error"]
        ok = ok and good
        rows.append(f"node {k}: trip {gap} ms after its last command{'' if good else '  <-- WRONG'}")
    still = abs(n2[0]["position"] - n[0]["position"])
    notes.append(f"J1 at {speed:.0f} ticks/s when RTI died; after the trip it moved {still:.1f} ticks in 0.3 s")
    notes.extend(rows)
    r.disconnect()
    return ok and still < 1.0 and abs(speed) > 1000 and not math.isnan(speed)


def motors_off_with_error(ctx, notes):
    """Motors off with an error latched (2026-10-23, user: "we should be able to off the motors anytime!"): J2's drive
    faults, safety_stop() switches the motors off and they STAY off — every other drive in current mode (RTI sends no
    position and no speed) — for a second; before, the error pass took the mode back to ACTIVE_ERROR after one tick.
    A second error latching while they are off keeps them off; release_safety_stop() then goes to the error state (the
    errors are still latched); the faults gone + Clear Errors, IDLE."""
    r = ctx.robot()
    try:
        ctx.ready(r)
        mark = ctx.activity_mark()
        ctx.sim(cmd="fault", node=1, kind="driver")
        got = _wait(lambda: ctx.has(mark, "DRIVER", 2), 2.0)
        faulted = _wait(lambda: r.status().get("mode") == "ACTIVE_ERROR", 2.0)
        r.safety_stop()
        entered = _wait(lambda: r.status().get("mode") == "SAFETY_STOP", 2.0)
        modes = []
        for _ in range(20):                                   # one second, sampled every 50 ms
            time.sleep(0.05)
            modes.append(r.status().get("mode"))
        held = bool(entered) and all(m == "SAFETY_STOP" for m in modes)
        nodes = ctx.nodes()
        others = [n for n in range(6) if n != 1 and n in nodes]
        limp = all(nodes[n]["mode"] == 3 for n in others)     # 3 = CURRENT: a current-only pack (sim/drive_sim.py)
        ctx.sim(cmd="fault", node=3, kind="driver")           # a second error while the motors are off
        got2 = _wait(lambda: ctx.has(mark, "DRIVER", 4), 2.0)
        time.sleep(0.5)
        kept = r.status().get("mode") == "SAFETY_STOP"
        r.release_safety_stop()
        back = _wait(lambda: r.status().get("mode") == "ACTIVE_ERROR", 2.0)
        for node in (1, 3):
            ctx.sim(cmd="fault", node=node, kind="clear")
        time.sleep(0.2)
        r.clear_errors(wait=True)
        rec = _wait(lambda: r.status().get("err") == 0 and r.status().get("mode") == "IDLE", 3.0)
        notes.append(f"J2:DRIVER {'latched' if got else 'NOT latched'} (mode {'ACTIVE_ERROR' if faulted else 'not'}); "
                     f"motors off {'entered' if entered else 'NOT entered'} and "
                     f"{'held 1 s' if held else 'NOT held: ' + ','.join(str(m) for m in modes)}; drives limp (current "
                     f"mode): {limp} ({[nodes[n]['mode'] for n in others]}); J4:DRIVER while off "
                     f"{'latched' if got2 else 'NOT latched'}, motors {'still off' if kept else 'ON AGAIN'}; released "
                     f"with the errors latched -> ACTIVE_ERROR: {bool(back)}; faults gone + Clear Errors -> IDLE: "
                     f"{bool(rec)}")
        return bool(got and faulted and held and limp and got2 and kept and back and rec)
    finally:
        for node in (1, 3):
            try:
                ctx.sim(cmd="fault", node=node, kind="clear")
            except (OSError, ValueError, RuntimeError):
                pass
        r.disconnect()


def gripper_hold(ctx, notes):
    """stop(), disable(), safety_stop() and an error hold the gripper's jaws where they are (2026-10-24, user: a stop
    "should freeze it also"): the jaws close from open (the simulated ones take ~0.85 s for the stroke), 0.3 s later the stop comes; the
    jaws' target becomes where they are, and they stay there instead of closing on."""
    r = ctx.robot()
    g = 6                                                # the gripper's node
    ok = True
    try:
        ctx.ready(r, home=True)

        def state():
            n = ctx.nodes()[g]
            return int(n["g_target"]), int(n["g_position"])
        for how in ("stop", "disable", "safety_stop", "error"):
            ctx.ready(r)
            r.set_gripper(1, 255, 300, 1)                # open, and wait until open
            if not _wait(lambda: abs(state()[1] - 1) <= 3, 3.0):
                n = ctx.nodes()[g]                       # the jaws never moved: nothing below would mean anything
                notes.append(f"{how}: the jaws did not open — at {n['g_position']}, target {n['g_target']}, activated "
                             f"{n['g_activated']}, action {n['g_action']}, calibrated {n['g_calibrated']}, error "
                             f"{n['error']} (estop {n['estop_error']}, watchdog {n['watchdog_error']}, fault "
                             f"{n['fault']}); robot {r.status().get('state')} / {r.status().get('mode')}")
                return False
            r.set_gripper(254, 255, 300, 1)              # close ...
            time.sleep(0.3)                              # ... and stop it on the way
            moving_at = state()[1]                       # they must really be closing (else this passes for nothing)
            if how == "stop":
                r.stop(wait=True)
            elif how == "disable":
                r.disable(wait=True)
            elif how == "safety_stop":
                r.safety_stop(wait=True)                 # motors off (2026-10-24: missed by the first freeze)
            else:
                ctx.sim(cmd="fault", node=1, kind="driver")
                _wait(lambda: r.status().get("err") == 1, 2.0)
            time.sleep(0.6)                              # long enough for the rest of the stroke
            target, pos = state()
            held = moving_at > 20 and pos < 230 and abs(target - pos) <= 4
            notes.append(f"{how}: closing, at {moving_at} when stopped; at {pos} with their target {target} 0.6 s later "
                         f"({'held' if held else 'NOT held' if moving_at > 20 else 'not closing when stopped'})")
            ok = ok and held
            if how == "safety_stop":
                r.release_safety_stop(wait=True)
            if how == "error":
                ctx.sim(cmd="fault", node=1, kind="clear")
                time.sleep(0.2)
        return ok
    finally:
        try:
            ctx.sim(cmd="fault", node=1, kind="clear")
        except (OSError, ValueError, RuntimeError):
            pass
        r.disconnect()


def stop_after_executor_restart(ctx, notes):
    """stop() brakes a move after the executor ALONE restarted (2026-11-18, review B1): RTI keeps the highest stop
    number it has seen for its whole life, and an executor that numbered its stops from 0 again sent stops RTI took for
    older ones — not braked, yet confirmed at once. Now the planner numbers them from the clock. A stop first (RTI sees
    a number), the executor restarted, a 25 deg J1 move, stop() 0.3 s into its cruise: the arm must stop well short."""
    r = ctx.robot()
    ctx.ready(r, home=True)
    r.enter_exec_mode(wait=True)
    r.stop(wait=True)                                    # a fence: RTI has now seen a stop number
    r.disconnect()
    ctx.kill("executor", signal.SIGTERM)                 # the executor alone, as tools/restart_gui_and_executor.sh
    time.sleep(1.0)
    ctx.restart("executor")
    if not ctx.wait_executor(60.0):
        notes.append("the executor did not come back")
        return False
    r = ctx.robot()
    try:
        ctx.ready(r)
        r.enter_exec_mode(wait=True)
        full = math.radians(25.0) * _ticks_per_rad(0)
        q = [float(v) for v in r.get_joints()]
        q[0] += 25.0
        p_start = ctx.nodes()[0]["position"]
        r.move_joints(*q, speed=30)                      # ~3 s
        _wait(lambda: abs(ctx.nodes()[0]["position"] - p_start) > 0.15 * full, 6.0)
        time.sleep(0.3)
        p_stop = ctx.nodes()[0]["position"]
        t0 = time.monotonic()
        r.stop(wait=True)
        took = time.monotonic() - t0
        time.sleep(1.0)
        p1 = ctx.nodes()[0]["position"]
        time.sleep(0.5)
        p2 = ctx.nodes()[0]["position"]
        travelled = abs(p2 - p_start) / full             # of the move's length
        after = abs(p1 - p_stop) / full                  # after the stop was asked
        notes.append(f"J1 at the stop {abs(p_stop - p_start) / full:.0%} of the move, {after:.0%} more after it, "
                     f"{travelled:.0%} in all; still {abs(p2 - p1):.1f} ticks in 0.5 s; stop() took {took:.2f} s")
        if abs(p_stop - p_start) < 0.15 * full:          # (2026-12-20: a refused move passed here)
            notes.append("J1 was not moving when stop() came: nothing was tested")
            return False
        return after < 0.35 and travelled < 0.9 and abs(p2 - p1) < 5.0
    finally:
        try:                                             # back to IDLE: the next scenario (rti_lost) homes at once
            r.enter_idle_mode(wait=True)
        except Exception as e:
            notes.append(f"enter_idle_mode at the end: {e!r}")
        r.disconnect()


def gripper_swap(ctx, notes):
    """A gripper swap ends in a full homing that re-learns J5 and J6 (2026-11-18, the user: "when changing gripper we
    just do the full home"): a homed arm disables, the change begins (every joint holding),
    ends as a swap (removed) — the WHOLE arm not homed — enabled, homed again from the park pose: homed, no homing
    question, no error, and RTI's log says J5 / J6 were re-learned for the gripper."""
    r = ctx.robot()
    try:
        ctx.ready(r, home=True)
        # No park move here: the simulated endstops sit where the simulated drives booted (sim/drives.py), not at the
        # model's park pose — homed from the park pose the simulated J3 never reaches its endstop. The dashboard parks.
        r.enter_idle_mode(wait=True)
        r.disable(wait=True)
        r.begin_gripper_change()
        if not _wait(lambda: (r.status().get("gripper") or {}).get("answering"), 5.0):
            notes.append("the gripper did not answer in the change")
            return False
        mark = ctx.activity_mark()
        r.end_gripper_change(removed=True)
        st = r.get_status()
        unhomed = st.get("homed") is not True
        notes.append(f"after the swap: homed={st.get('homed')}")
        r.enable(wait=True)
        ctx.home(r)
        st = dict(r.get_status(), err=r.status().get("err"))
        asked = ctx.has(mark, "HOMING_QUESTION")
        log = open(os.path.join(ctx.root, "temp_data", "sim", "logs", "RTI.log")).read()[-200000:]
        relearned = "J5, J6 re-learned for" in log
        notes.append(f"homed again: homed={st.get('homed')} err={st.get('err')} question={asked} "
                     f"J5/J6 re-learned in RTI.log={relearned}")
        return unhomed and st.get("homed") is True and st.get("err") == 0 and not asked and relearned
    finally:
        try:
            r.enter_idle_mode(wait=True)
        except Exception as e:
            notes.append(f"enter_idle_mode at the end: {e!r}")
        r.disconnect()


SCENARIOS = {f.__name__: f for f in (node_lost, drive_fault, drive_flags, reply_loss, drive_reboot, hand_push,
                                     push_through, runaway, tracking_lag, hold_buzz, joint_swing, homing_false_stall,
                                     executor_lost, estop, rti_lost, motors_off_with_error, gripper_hold,
                                     stop_after_executor_restart, gripper_swap)}
