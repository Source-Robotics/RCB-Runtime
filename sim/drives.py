#!/usr/bin/env python3
"""The simulated drives on the virtual CAN bus (TODO/simulated_robot_plan.md S1, 2026-10-13): one SimDrive per node
of the active robot + gripper (the same XMLs RTI loads), answering RTI's frames on vcan0 and stepping the joint models
at ~1 kHz. Normally started by tools/sim_run.py; by hand:

    cd ~/Desktop/RCB-Runtime && RCB_SIM=1 python3 -m sim.drives

--physics mujoco (2026-12-19, a PC only): the joints are the arm's in MuJoCo behind the drives' real loops
(sim/mujoco_drives.py) instead of the ideal ones; --pose: where it stands at power-up; --scene: another model file.

Runs at normal priority on the general cores; SIGTERM / Ctrl-C stops it. S4 (2026-10-13): a control channel on
udp 127.0.0.1:SIMULATOR_PORT (config/networking.py) — JSON requests: {"cmd": "state"}, {"cmd": "silence" | "reboot",
"node": n, "ms": t} (silence: a cut CAN cable, the drive runs on until its own watchdog stops it; reboot: its power is
gone for that time, it drives nothing from the first moment and comes back without RTI's settings), {"cmd": "place",
"pose": name} (--physics mujoco: somebody puts the arm into a named pose of the robot XML),
{"cmd": "fault", "node": n, "kind": FAULTS | "clear"}, {"cmd": "drop", "node": n, "every": k,
"ms": t}; request() sends one (sim/faults.py). S6: {"cmd": "physics", "node": n, "kind": "push" | "runaway" (speed,
ticks/s) | "lag" (tau, s) | "buzz" (ma, hz) | "block" (dir: +1 / -1, default the endstop's side) | "clear", "ms": t}
— the disturbances of sim/drive_sim.py.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import socket
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from config.networking import SIMULATOR_PORT                              # noqa: E402
from sim.drive_sim import FAULTS, SimDrive, split_id                     # noqa: E402
from utility import sim_mode                                              # noqa: E402

STEP_S = 0.001
REPORT_S = 10.0
HELD_UP_S = 0.020
NOTE_S = 2.0


REACH_S = 3.0          # an endstop / the magnet sits this long (at the homing speed) from the start, on the homing side


def _num(v, default):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return float(default)
    return float(default) if math.isnan(v) else v


def homing_layout(speed, direction, timeout_s, hall, max_travel_ticks=None):
    """(stop, stop_dir, hall_centre) for one actuator starting at 0 ticks: its endstop (or, with a Hall sensor, its
    magnet and no endstop) REACH_S at its homing speed along its homing direction (0 = positive), at most 40 % of its
    homing timeout away — and at most 40 % of its homing travel limit (`max_travel_ticks`, <homing_max_travel_deg> in
    ticks; 2026-11-18: 3 s at J4's speed is 222 deg, past its 220 deg limit, and every simulated homing failed). The
    joints are ideal (no gravity), so where the arm starts does not matter: homing defines the angles from these
    stops, as on the arm."""
    s = 1 if int(_num(direction, 1)) == 0 else -1
    dist = abs(_num(speed, 5000.0)) * min(REACH_S, 0.4 * _num(timeout_s, 6.0))
    travel = _num(max_travel_ticks, float("inf"))
    if travel > 0:
        dist = min(dist, 0.4 * travel)
    if hall:
        return None, s, s * dist
    return s * dist, s, None


class SimClock:
    """The simulated drives' own time, s from 0. It follows the wall clock, but a moment in which THIS process did not run
    counts as HELD_UP_S at most: a real drive never stands still with the computer. Windows pauses the whole Linux system
    it hosts now and then (67 ms on every core, seen 2026-12-19; over 100 ms once), and every simulated drive then found its
    100 ms watchdog run out. A runtime that stalls while the drives run still trips them."""
    def __init__(self, wall=time.monotonic):
        self.wall, self.last = wall, wall()
        self.time, self.holds, self.lost = 0.0, 0, 0.0

    def now(self):
        wall = self.wall()
        step, self.last = wall - self.last, wall
        if step > HELD_UP_S:
            self.holds, self.lost = self.holds + 1, self.lost + step - HELD_UP_S
            step = HELD_UP_S
        self.time += step
        return self.time


def load_configs():
    """(the system's, the active robot's with its gripper): the XMLs RTI loads."""
    import config.xml_parser as xp
    from project_paths import GRIPPERS_DIR, ROBOTS_DIR, SYSTEM_XML
    sysc = xp.load_system_config(SYSTEM_XML, ROBOTS_DIR)
    return sysc, xp.load_full_robot_config(str(sysc["robot_xml_path"]), grippers_dir=GRIPPERS_DIR,
                                           active_gripper=sysc["active_gripper"])


# What a joint's drive has saved in its own flash, the XML's key -> SimDrive's: the three settings RTI only checks
# (utility/drive_checks.KEPT), and its speed limit in torque and PD modes, which RTI sends since 2026-12-26
# (utility/drive_speed_limit.py) and an arm's drives have saved from before
KEPT = {"motor_drive_anti_windup": "anti_windup", "motor_drive_load_d_current": "load_d_current",
        "motor_drive_encoder_table": "encoder_table", "motor_drive_pd_speed_limit": "pd_speed_limit"}


def build_drives(configs=None):
    """{node: SimDrive} for the active robot's joints (+ its CAN gripper): Kt from the robot / gripper XMLs, the
    endstops and J6's magnet placed from the homing fields (the same defaults as robotics/homing/config.py), their flash
    as the robot XML expects it of each drive."""
    sysc, cfg = configs or load_configs()
    n = int(sysc["joint_num"])
    drives = {}
    for i in range(n):
        travel_deg = _num(cfg["homing_max_travel_deg"][i], float("inf"))
        ticks_per_deg = (2.0 ** _num(cfg["motor_encoder"][i], 14)) * abs(_num(cfg["gear_ratio"][i], 1.0)) / 360.0
        stop, s, hall = homing_layout(cfg["homing_speed"][i], cfg["homing_direction"][i], cfg["homing_timeout_s"][i],
                                      int(_num(cfg["has_hall_sensor"][i], 0)) == 1, travel_deg * ticks_per_deg)
        drives[i] = SimDrive(i, kt=float(cfg["motor_kt"][i]), stop=stop, stop_dir=s, hall=hall)
        drives[i].flash.update({name: int(cfg[key][i]) for key, name in KEPT.items()
                                if cfg.get(key) is not None and not math.isnan(_num(cfg[key][i], float("nan")))})
    raw = cfg.get("gripper_CAN_gripper")
    if raw is not None and not (isinstance(raw, float) and math.isnan(raw)) and int(raw):
        stop, s, hall = homing_layout(cfg.get("gripper_homing_speed"), cfg.get("gripper_homing_direction"),
                                      cfg.get("gripper_homing_timeout_s"), False)
        drives[n] = SimDrive(n, gripper=True, kt=float(cfg["gripper_kt"]), stop=stop, stop_dir=s)
    return drives


class Faults:
    """The injected faults of one node (S4, the control channel): silent (neither receives nor answers: a cable pulled,
    a drive without power) until silent_until_ms, then started up again if reboot; every drop_every-th reply dropped
    until drop_until_ms."""
    def __init__(self):
        self.silent_until_ms = -1
        self.reboot = False
        self.drop_every = 0
        self.drop_until_ms = -1
        self.dropped = 0
        self._n = 0

    def silent(self, ms):
        return ms < self.silent_until_ms

    def drop_reply(self, ms):
        if self.drop_every <= 0 or ms >= self.drop_until_ms:
            return False
        self._n += 1
        if self._n % self.drop_every == 0:
            self.dropped += 1
            return True
        return False


def start_up(drives, faults, ms, physics=None):
    """The drives whose power is back by `ms` start up. Called before a frame is handled: the first one a drive takes finds
    it started, never the drive as it was before the power went. Returns their nodes."""
    back = [n for n, f in faults.items() if f.reboot and not f.silent(ms)]
    for n in back:
        drives[n].reboot()
        if physics is not None and n < len(physics.drives):
            physics.reboot(n)
        faults[n].reboot = False
    return back


def drive_state(d, f, ms):
    return {"position": round(d.position, 1), "speed": round(d.speed, 1), "current": round(d.current, 1),
            "mode": d.mode, "error": bool(d.error), "watchdog_error": bool(d.watchdog_error), "fault": d.fault,
            "estop_error": bool(d.estop_error), "wd_time_ms": d.wd_time_ms, "last_cmd_ms": d.last_cmd_ms,
            "trip_ms": d.trip_ms, "current_limit": d.current_limit, "velocity_limit": d.velocity_limit,
            "silent": f.silent(ms), "powered": d.powered, "dropped": f.dropped, "frames": d.frames, "gripper": d.gripper,
            "stop": d.stop,
            "g_target": d.g_target, "g_position": d.g_position, "g_activated": d.g_activated, "g_action": d.g_action,
            "g_calibrated": d.g_calibrated,
            "boots": d.boots, "wd_at_boot": d.wd_at_boot, "wd_writes": d.wd_writes, "limit_writes": d.limit_writes,
            "physics": {k: v for k, v in (("push", d.push_until_ms > ms), ("runaway", d.runaway_until_ms > ms),
                                          ("lag", d.lag_until_ms > ms), ("buzz", d.buzz_until_ms > ms),
                                          ("block", d.block_until_ms > ms)) if v}}


def build_physics(drives, configs, pose, scene=None):
    """The joints' physics (sim/mujoco_drives.py), the arm standing at the robot XML's named pose `pose`."""
    from project_paths import PAR6_DESCRIPTION_DIR, ROBOTS_DIR
    from robotics.named_poses import named_poses_rad
    from sim.mujoco_drives import arm_physics
    sysc, cfg = configs
    poses = named_poses_rad(cfg)
    if pose not in poses:
        raise ValueError(f"the robot XML has no pose {pose!r} (it has {', '.join(sorted(poses)) or 'none'})")
    physics = arm_physics(drives, cfg, str(sysc["active_gripper"]),
                          os.path.join(ROBOTS_DIR, f"{cfg['robot_name']}_actuators.json"),
                          PAR6_DESCRIPTION_DIR and str(PAR6_DESCRIPTION_DIR.parent.parent), poses[pose], scene)
    physics.poses = poses
    return physics


def control(drives, faults, msg, ms, physics=None):
    """One control-channel request (a dict) -> the reply (a dict). The S4 fault injection, pure (no sockets)."""
    cmd = msg.get("cmd")
    if cmd == "state":
        reply = {"ok": True, "now_ms": ms,
                 "nodes": {str(n): drive_state(d, faults[n], ms) for n, d in drives.items()}}
        if physics is not None:                   # where the arm really is: what the runtime can only know by homing
            reply["true_deg"] = [round(math.degrees(q), 4) for q in physics.plant.position()]
        return reply
    if cmd == "place":                             # somebody puts the arm into a named pose
        pose = msg.get("pose")
        if physics is None:
            return {"ok": False, "error": "only an arm with weight is put somewhere (--physics mujoco)"}
        if pose not in physics.poses:
            return {"ok": False, "error": f"no pose {pose!r} (the robot XML has {', '.join(sorted(physics.poses))})"}
        try:
            physics.place(physics.poses[pose])
        except ValueError as e:
            return {"ok": False, "error": str(e)}
        return {"ok": True, "now_ms": ms}
    try:
        node = int(msg["node"])
    except (KeyError, TypeError, ValueError):
        return {"ok": False, "error": f"{cmd!r} needs a node"}
    if node not in drives:
        return {"ok": False, "error": f"no simulated drive {node}"}
    d, f = drives[node], faults[node]
    if cmd in ("silence", "reboot"):
        f.silent_until_ms = ms + int(msg.get("ms", 500))
        if cmd == "reboot":
            f.reboot = True
            d.power_off()
            if physics is not None and node < len(physics.drives):
                physics.reboot(node)
    elif cmd == "fault":
        kind = msg.get("kind")
        if kind in (None, "clear", ""):
            d.fault = None
        elif kind in FAULTS:
            d.fault = kind
        else:
            return {"ok": False, "error": f"fault kind {kind!r} not in {FAULTS}"}
    elif cmd == "drop":
        f.drop_every, f.drop_until_ms, f.dropped = int(msg.get("every", 2)), ms + int(msg.get("ms", 1000)), 0
    elif cmd == "physics" and physics is not None and not d.gripper:
        return {"ok": False, "error": "the disturbances are the ideal joints' (no --physics mujoco)"}
    elif cmd == "physics":                               # S6 disturbances
        kind, until = msg.get("kind"), ms + int(_num(msg.get("ms"), 1000))
        if kind == "push":
            d.push_speed, d.push_until_ms = _num(msg.get("speed"), 0.0), until
        elif kind == "runaway":
            d.runaway_speed, d.runaway_until_ms = _num(msg.get("speed"), 0.0), until
        elif kind == "lag":
            d.lag_tau, d.lag_until_ms = max(0.0, _num(msg.get("tau"), 0.0)), until
        elif kind == "buzz":
            d.buzz_ma, d.buzz_hz, d.buzz_until_ms = _num(msg.get("ma"), 0.0), _num(msg.get("hz"), 60.0), until
        elif kind == "block":                            # an obstacle where the joint is now, on one side
            side = msg.get("dir")
            d.block_at, d.block_until_ms = d.position, until
            d.block_dir = (1 if side > 0 else -1) if isinstance(side, (int, float)) and side else d.stop_dir
        elif kind in (None, "clear", ""):
            d.push_until_ms = d.runaway_until_ms = d.lag_until_ms = d.buzz_until_ms = d.block_until_ms = -1
        else:
            return {"ok": False, "error": f"physics kind {kind!r} not in push, runaway, lag, buzz, block, clear"}
    else:
        return {"ok": False, "error": f"unknown command {cmd!r}"}
    return {"ok": True, "now_ms": ms}


def main(argv=None):
    ap = argparse.ArgumentParser(description="the simulated drives on the virtual CAN bus")
    ap.add_argument("--physics", choices=("ideal", "mujoco"), default="ideal", help="what moves the joints")
    ap.add_argument("--pose", default="park", help="mujoco: the robot XML's named pose the arm is in at power-up")
    ap.add_argument("--scene", help="mujoco: another scene file than the description package's for the gripper")
    args = ap.parse_args(argv)
    if not sim_mode.interface_up(sim_mode.SIM_CAN_INTERFACE):
        print(f"[sim] {sim_mode.SIM_CAN_INTERFACE} is not up — {sim_mode.VCAN_HELP}", file=sys.stderr)
        return 2
    import can
    configs = load_configs()
    drives = build_drives(configs)
    physics = None
    if args.physics == "mujoco":
        try:
            physics = build_physics(drives, configs, args.pose, args.scene)
        except (ImportError, OSError, ValueError) as e:
            print(f"[sim] --physics mujoco: {e}", file=sys.stderr)
            return 2
    moved = set() if physics is None else set(range(len(physics.drives)))     # the nodes the physics moves
    faults = {n: Faults() for n in drives}
    bus = can.interface.Bus(channel=sim_mode.SIM_CAN_INTERFACE, interface="socketcan")
    ctl = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)       # the S4 control channel (127.0.0.1 only)
    ctl.bind(("127.0.0.1", SIMULATOR_PORT))
    ctl.setblocking(False)
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    print(f"[sim] {len(drives)} simulated drive(s) on {sim_mode.SIM_CAN_INTERFACE}: nodes {sorted(drives)}"
          f"{' (gripper ' + str(max(drives)) + ')' if any(d.gripper for d in drives.values()) else ''}; control "
          f"channel udp 127.0.0.1:{SIMULATOR_PORT}; joints: {args.physics}", flush=True)
    clock = SimClock()
    last_step = last_report = last_note = now = 0.0
    named: set = set()
    frames = replies = 0
    try:
        while not stop:
            msg = bus.recv(timeout=0.0005)
            now = clock.now()
            ms = int(now * 1000)
            if physics is not None:
                physics.advance(now, ms)                 # first: a frame is answered with where the joint is now
            for n in start_up(drives, faults, ms, physics):
                print(f"[sim] {ms} ms node {n} rebooted (its config lost)", flush=True)
            if msg is not None and not msg.is_error_frame and not msg.is_extended_id:
                node, cmd, _err = split_id(msg.arbitration_id)
                d = drives.get(node)
                if d is not None and not faults[node].silent(ms):
                    frames += 1
                    answers = d.handle(cmd, msg.data, msg.is_remote_frame, ms)
                    if node in moved and not msg.is_remote_frame:
                        physics.command(node, cmd)
                    for arb, data in answers:
                        if faults[node].drop_reply(ms):
                            continue
                        bus.send(can.Message(arbitration_id=arb, data=data, is_extended_id=False))
                        replies += 1
            try:
                req, addr = ctl.recvfrom(4096)
            except BlockingIOError:
                req = None
            if req:
                try:
                    reply = control(drives, faults, json.loads(req), ms, physics)
                except (ValueError, TypeError) as e:
                    reply = {"ok": False, "error": f"bad request: {e}"}
                if reply.get("ok") and json.loads(req).get("cmd") != "state":
                    print(f"[sim] {ms} ms control: {req.decode(errors='replace')}", flush=True)
                ctl.sendto(json.dumps(reply).encode(), addr)
            if now - last_step >= STEP_S:
                for n, d in drives.items():
                    if n not in moved:
                        d.step(now - last_step, ms)
                last_step = now
            if now - last_report >= REPORT_S:
                errs = [n for n, d in drives.items() if d.error]
                print(f"[sim] {frames} frames in, {replies} replies out; drives in error: {errs or 'none'}; this process "
                      f"was held up {clock.holds} x, {clock.lost * 1000:.0f} ms left out", flush=True)
                last_report = now
            if now - last_note >= NOTE_S:
                asked = sorted(set().union(*(d.unanswered for d in drives.values())) - named)
                if asked:
                    print(f"[sim] parameter(s) {', '.join(map(str, asked))} asked for: not modelled, not answered", flush=True)
                    named.update(asked)
                for said in physics.notes if physics is not None else ():
                    print(f"[sim] {said}", flush=True)
                if physics is not None:
                    physics.notes.clear()
                last_note = now
    finally:
        bus.shutdown()
        ctl.close()
        print(f"[sim] stopped after {now:.1f} s: {frames} frames in, {replies} replies out; held up {clock.holds} x, "
              f"{clock.lost * 1000:.0f} ms left out", flush=True)
    return 0


def request(msg, timeout=1.0):
    """Send one control request to a running simulator (127.0.0.1) and return its reply — for tests and sim/faults.py."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.settimeout(timeout)
        s.sendto(json.dumps(msg).encode(), ("127.0.0.1", SIMULATOR_PORT))
        data, _ = s.recvfrom(65536)
    return json.loads(data)


if __name__ == "__main__":
    sys.exit(main())
