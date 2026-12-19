#!/usr/bin/env python3
"""84: PD control in programs and in a real-time stream, next to PID (2026-12-16, TODO/pd_mode_plan.md section 7a).

  A. the commands, nothing moves: PID at the start, the refusals (a wrong name, a stiffness out of range, gravity
     compensation off under PD), the stiffness in Nm/rad and back to its default
  B. a program, in PID and then in PD: to a pose near the start pose and back, twice. Per control: was every tick sent
     in it (the robot's own mark), how long wait_idle() took after the last commanded movement, how far each joint
     rests off its target. In PD also: a pause and resume, a stop in mid-move and the way back, and the switch back to PID —
     the arm must not move at that moment (PID holds it where it is)
  C. a position stream (SOFT_RTI, 50 Hz), in PID and then in PD: the same move as one slow wave; the next
     rti_connect() starts in PID again
  D. the way back: this client gives up control with the programs in PD and J5 softer -> PID and the default
  E. C's wave in hard RTI (250 Hz, each target with its send time), in PID and then in PD (2026-12-17)

The arm: from the start pose [0, -105, 165, 0, -40, 180] J1 +15, J2 +6, J3 -6, J4 +10, J5 +10, J6 +20 deg and back;
the lowest point of the arm stays 61 mm over the table, also with every joint several degrees off. PD is soft: a joint
rests up to ~1.5 deg off its target (J5 of an arm with more friction ~5 deg). Keep your hands off the arm, also in the
short IDLE before the stream.

Before: the arm ENABLED, homed, error-free; the workspace clear, someone at the E-stop. It never homes the arm.
In the simulator first (the robot service stopped, vcan0 up):
    .venv/bin/python tools/sim_run.py --tests "01_mode --go,84_pd_control --go"
On the arm:
    cd ~/Desktop/RCB-Runtime && .venv/bin/python api_tests/84_pd_control.py --go            # 10 %
    cd ~/Desktop/RCB-Runtime && .venv/bin/python api_tests/84_pd_control.py --go --speed 50 # then
Options: --parts a,b,c,d,e. Runs on the robot itself (it reads the shared memory). Exit 0 = all passed, 1 = a check
failed, 2 = refused.
"""
import math
import os
import struct
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _common import START_POSE_DEG, connect, interrupt_on_hangup, main_guard, parser  # noqa: E402
from _rti_session import Pacer, rti_session                                            # noqa: E402
from robotclient import CommandRejected                                                # noqa: E402

N = 6
MOVE_DEG = [15.0, 6.0, -6.0, 10.0, 10.0, 20.0]
OUT_DEG = [a + b for a, b in zip(START_POSE_DEG, MOVE_DEG)]
STREAM_HZ = 50                # SOFT_RTI
HARD_HZ = 250                # hard RTI: one target per robot tick
STREAM_S = 6.0
OFF_MAX_DEG = 8.0            # a joint resting further off its target in PD than this: something else is wrong
fails = []


def check(name, ok, detail=""):
    print(("  PASS  " if ok else "  FAIL  ") + name + ("" if ok or detail == "" else f"   [{detail}]"), flush=True)
    if not ok:
        fails.append(name)


# ------------------------------------------------------------------------------------------------ what the robot says
def shm(name, n=1):
    """The first n float64 of a shared-memory segment, read as a FILE (never attached); None when it is not there."""
    try:
        with open(f"/dev/shm/{name}", "rb") as fh:
            raw = fh.read(8 * n)
    except OSError:
        return None
    return struct.unpack(f"<{n}d", raw) if len(raw) == 8 * n else None


class Watch:
    """While open: the robot's mark of the pack it sent (1 PD, 0 PID), the commanded and the measured joints, 100 Hz."""
    def __enter__(self):
        self.rows, self._run = [], True
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()
        return self

    def _loop(self):
        pace = Pacer(100.0)
        while self._run:
            mark, cmd, meas = shm("motor_pack_mode_sent"), shm("joint_position_commanded", N), shm("joint_position", N)
            if mark and cmd and meas:
                self.rows.append((time.monotonic(), mark[0], cmd, meas))
            pace()

    def __exit__(self, *_exc):
        self._run = False
        self._t.join(timeout=1.0)

    def marks(self):
        return {r[1] for r in self.rows}

    def last_command_moved(self):
        """When the commanded joints last changed (monotonic s)."""
        for a, b in zip(reversed(self.rows[:-1]), reversed(self.rows[1:])):
            if max(abs(x - y) for x, y in zip(a[2], b[2])) > 1e-6:
                return b[0]
        return self.rows[0][0] if self.rows else 0.0

    def off_deg(self):
        """Commanded minus measured, per joint, at the end."""
        _, _, cmd, meas = self.rows[-1]
        return [math.degrees(c - m) for c, m in zip(cmd, meas)]

    def moved_deg(self):
        """The furthest any joint was from where it was at the start, per joint."""
        q0 = self.rows[0][3]
        return [math.degrees(max(abs(r[3][j] - q0[j]) for r in self.rows)) for j in range(N)]


def refused(fn, code):
    try:
        fn()
    except CommandRejected as e:
        return e.code == code, f"{e.code}: {e.message}"
    return False, "accepted"


def fmt(values, digits=2):
    return "  ".join(f"J{j + 1} {v:+.{digits}f}" for j, v in enumerate(values))


def errors_of(robot):
    st = robot.get_status()
    return [str(e) for e in (st.get("errors") or [])] if st.get("err") or st.get("error_active") else []


# ------------------------------------------------------------------------------------------------ the parts
def part_a(robot):
    print("\nA. the commands (nothing moves)")
    check("programs start in PID", robot.get_motion_settings().get("control_mode") == "pid", robot.get_motion_settings())
    ok, what = refused(lambda: robot.set_exec_control_mode("impedance"), "BAD_ARGS")
    check("a wrong name: BAD_ARGS", ok, what)
    ok, what = refused(lambda: robot.rti_set_control_mode("pd"), "RTI_REFUSED")
    check("a stream's control with no stream connected: RTI_REFUSED", ok, what)
    default = robot.set_joint_stiffness(5)
    print(f"  J5's default: {default['stiffness']} Nm/rad, {default['damping']} Nm s/rad")
    soft = robot.set_joint_stiffness(5, default["stiffness"] / 2)
    check("half of J5's stiffness: taken, the damping follows", abs(soft["stiffness"] - default["stiffness"] / 2) < 0.01
          and 0.6 < soft["damping"] / default["damping"] < 0.8, soft)
    ok, what = refused(lambda: robot.set_joint_stiffness(5, default["stiffness"] * 3), "BAD_ARGS")
    check("three times its default: BAD_ARGS, with the range", ok and "Nm/rad" in what, what)
    check("... the default again", robot.set_joint_stiffness(5) == default)
    robot.set_exec_control_mode("pd")
    check("PD taken, get_motion_settings() says so", robot.get_motion_settings().get("control_mode") == "pd")
    ok, what = refused(lambda: robot.set_gravity_comp(False), "RTI_REFUSED")
    check("gravity compensation cannot go off under PD", ok, what)
    robot.set_exec_control_mode("pid")


def program(robot, args, mode):
    """Out and back, twice. -> (seconds from the last commanded movement to wait_idle()'s return, worst of four; the
    joints' distance from their targets at rest, worst of four)."""
    robot.set_exec_control_mode(mode)
    late, off = 0.0, [0.0] * N
    for target in (OUT_DEG, START_POSE_DEG) * 2:
        with Watch() as w:
            robot.move_joints(target, speed=args.speed)
            robot.wait_idle(timeout=args.timeout)
            done = time.monotonic()
            time.sleep(0.3)
        late = max(late, done - w.last_command_moved())
        off = [a if abs(a) > abs(b) else b for a, b in zip(off, w.off_deg())]
        check(f"{mode.upper()}: every tick of the move sent in {mode.upper()}", w.marks() == {1.0 if mode == "pd" else 0.0},
              w.marks())
        reached = max(abs(a - b) for a, b in zip(robot.get_joints(), target))
        check(f"{mode.upper()}: at its target within {OFF_MAX_DEG if mode == 'pd' else 1.0:g} deg",
              reached < (OFF_MAX_DEG if mode == "pd" else 1.0), f"{reached:.2f} deg")
    print(f"  {mode.upper()}: wait_idle() returned {late:.2f} s after the last commanded movement; at rest off by "
          f"(target - joint, deg)  {fmt(off)}")
    return late, off


def part_b(robot, args):
    print("\nB. a program, in PID and in PD")
    robot.move_joints(START_POSE_DEG, speed=10)
    robot.wait_idle(timeout=60)
    late_pid, _ = program(robot, args, "pid")
    late_pd, off_pd = program(robot, args, "pd")
    check("PD: a move has finished when the arm stands still, not after 2 s", late_pd < 1.0, f"{late_pd:.2f} s (PID {late_pid:.2f})")

    with Watch() as w:
        robot.move_joints(OUT_DEG, speed=10)                    # ~1.2 s: paused and stopped in its middle
        time.sleep(0.5)
        robot.pause(wait=True)
        time.sleep(0.5)
        robot.resume()
        robot.wait_idle(timeout=args.timeout)
    check("PD: a pause, the hold and the resume all in PD", w.marks() == {1.0}, w.marks())
    with Watch() as w:
        robot.move_joints(START_POSE_DEG, speed=10)
        time.sleep(0.5)
        robot.stop(wait=True)
        time.sleep(0.5)
    check("PD: a stop in mid-move brakes and holds in PD", w.marks() == {1.0}, w.marks())
    robot.move_joints(START_POSE_DEG, speed=args.speed)
    robot.wait_idle(timeout=args.timeout)
    check("PD: the next program starts from there, no error", not errors_of(robot), errors_of(robot))

    off = robot.get_joints()
    with Watch() as w:
        time.sleep(0.2)
        robot.set_exec_control_mode("pid")
        time.sleep(1.0)
    moved = w.moved_deg()
    check("PD -> PID at rest: the arm stays where it is (0.5 deg)", max(moved) < 0.5 and {0.0, 1.0} == w.marks(),
          f"{fmt(moved)}  {w.marks()}")
    print(f"  it rested at (deg)  {fmt(off)}")
    robot.move_joints(START_POSE_DEG, speed=10)
    robot.wait_idle(timeout=60)
    check("PID again: on its target", max(abs(a - b) for a, b in zip(robot.get_joints(), START_POSE_DEG)) < 1.0)


def stream(robot, mode, hard=False):
    """One wave out and back: SOFT_RTI at 50 Hz, the robot interpolating, or hard RTI at 250 Hz, every target played as it
    is. Each target carries the clock reading it was computed from (hard RTI judges the stream by those times)."""
    rate, in_mode = (HARD_HZ, "RTI") if hard else (STREAM_HZ, "SOFT_RTI")

    def before():
        robot.wait_mode(in_mode, timeout=3.0)                   # never stream under the other contract
        if mode != "pid":
            robot.rti_set_control_mode(mode)

    with rti_session(robot, rate_hz=None if hard else rate, before_claim=before) as (rti, first):
        q0 = list(first["j_p"])
        pace = Pacer(rate)
        t0 = time.monotonic()
        with Watch() as w:
            while (t := (now := time.monotonic()) - t0) < STREAM_S:
                share = 0.5 * (1.0 - math.cos(2.0 * math.pi * t / STREAM_S))
                rti.send_joint_position([q + share * math.radians(d) for q, d in zip(q0, MOVE_DEG)], timestamp=now)
                pace()
            for _ in range(rate // 2):                          # the last target held, then read how far off it is
                rti.send_joint_position(q0, timestamp=time.monotonic())
                pace()
    want = 1.0 if mode == "pd" else 0.0
    check(f"{mode.upper()}: the whole stream sent in {mode.upper()}", w.marks() == {want}, w.marks())
    lag = [max(abs(math.degrees(r[2][j] - r[3][j])) for r in w.rows) for j in range(N)]
    print(f"  {mode.upper()}: furthest behind its command (deg)  {fmt(lag)}")
    check(f"{mode.upper()}: every joint within {OFF_MAX_DEG if mode == 'pd' else 3.0:g} deg of its command",
          max(lag) < (OFF_MAX_DEG if mode == "pd" else 3.0), fmt(lag))
    check(f"{mode.upper()}: no error", not errors_of(robot), errors_of(robot))


def streams(robot, modes, hard):
    robot.move_joints(START_POSE_DEG, speed=10)
    robot.wait_idle(timeout=60)
    robot.enter_idle_mode(wait=True)
    for mode in modes:
        stream(robot, mode, hard)
        time.sleep(0.5)
    robot.enter_exec_mode(wait=True)
    robot.move_joints(START_POSE_DEG, speed=10)
    robot.wait_idle(timeout=60)


def part_c(robot):
    print("\nC. a position stream (SOFT_RTI), in PID and in PD")
    streams(robot, ("pid", "pd", "pid"), hard=False)            # the third: a new rti_connect() starts in PID by itself


def part_e(robot):
    print("\nE. a position stream in hard RTI, in PID and in PD")
    streams(robot, ("pid", "pd"), hard=True)


def part_d(robot, args):
    print("\nD. what a program changed goes back with its control")
    default = robot.set_joint_stiffness(5)
    robot.set_exec_control_mode("pd")
    robot.set_joint_stiffness(5, default["stiffness"] * 0.7)
    time.sleep(0.5)
    robot.release_control()
    time.sleep(1.0)
    check("control released: programs are in PID", robot.get_motion_settings().get("control_mode") == "pid",
          robot.get_motion_settings())
    check("... and the arm is held in PID, no error", shm("motor_pack_mode_sent") == (0.0,) and not errors_of(robot),
          (shm("motor_pack_mode_sent"), errors_of(robot)))
    other = connect(args)
    try:
        got = other.set_joint_stiffness(5)
        check("a second client finds the default stiffness", got == default, (got, default))
    finally:
        other.release_control()
        other.disconnect()


def main():
    p = parser("84: PD control in programs and a real-time stream, next to PID")
    p.add_argument("--parts", default="a,b,c,d,e")
    args = p.parse_args()
    if not args.go:
        print(f"Nothing moved. With --go: {START_POSE_DEG} -> {OUT_DEG} deg and back, several times, at {args.speed:g} % "
              "(parts C and E as 6 s waves); someone at the E-stop.")
        return 2
    interrupt_on_hangup()
    robot = connect(args)
    st = robot.get_status()
    if st.get("state") != "ENABLED" or st.get("homed") is not True or st.get("error_active") or st.get("mode") not in (
            "IDLE", "EXEC"):
        print(f"REFUSED: the arm must be ENABLED, homed, error-free, in IDLE or EXEC (mode={st.get('mode')} "
              f"state={st.get('state')} homed={st.get('homed')} error={st.get('error_active')})")
        robot.disconnect()
        return 2
    robot.enter_exec_mode(wait=True)
    parts = {x.strip().lower() for x in args.parts.split(",")}
    try:
        if "a" in parts:
            part_a(robot)
        if "b" in parts:
            part_b(robot, args)
        if "c" in parts:
            part_c(robot)
        if "d" in parts:
            part_d(robot, args)
        if "e" in parts:
            robot.enter_exec_mode(wait=True)                    # D gave control up
            part_e(robot)
    except BaseException:
        try:
            robot.stop()
        except Exception:                                       # noqa: BLE001 — the first error is the one to show
            pass
        raise
    finally:
        robot.disconnect()                                      # control goes with it: PID and the default stiffness
    print(f"\n84: {'ALL PASS' if not fails else f'{len(fails)} FAILED: ' + '; '.join(fails)}")
    return 1 if fails else 0


if __name__ == "__main__":
    main_guard(lambda: sys.exit(main()))
