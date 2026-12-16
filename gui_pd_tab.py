"""The dashboard's PD gains tab (2026-12-16, TODO/pd_mode_plan.md section 10): slide each joint's stiffness and damping while
the arm holds in PD, feel it by hand, save what fits. The user: "can we also make this like a GUI tab where i can slide
these around and see what fits?"

In PD a joint is a spring and a damper: current = KP x (target - position) + KD x (target speed - speed), in the drive. The
page speaks in stiffness (Nm/rad) and damping (Nm s/rad) at the joint; the robot XML and the drives hold KP and KD in the
motor's units. Damping follows the stiffness by itself (x its square root: the joint swings the same) unless a joint's
"own" box is ticked, and never goes above what the drive's speed loop was tuned for (KPV): more makes a joint buzz.

"Hold here" loads the gains and holds the arm where it stands (JOG mode, its control law switched to PD). One thread runs
the whole hold: it sends what the sliders ask for, checks that the drives took it, and reads every control tick from RTI's
trace. It ends the hold, freedrive first, when a joint buzzes or keeps swinging, when the robot leaves the hold by itself
(an error), when RTI's data stops and when no page shows the dashboard any more. Whatever ends it, the robot XML's gains
go back to the drives. Control of the robot is given back after every command, so jogging from the dashboard works
meanwhile, in PD.

During a hold the robot's JOINT_SWING check only warns (the user, 2026-12-16: it ended the first hold here). It looks for
a joint that its integral swings at full current, one way, the other way and back; PD has no integral, and a joint that a
hand shakes hard looks the same. HoldGuard watches for a swing meanwhile. The check stops the robot again afterwards.

PdModel is the state (one per dashboard process: NiceGUI builds the page again at every page load). It uses the loop tuner's
model for its robot connection, so a tuner test and a PD hold never run at the same time.
"""
from __future__ import annotations

import collections
import contextlib
import math
import threading
import time

import numpy as np

from gui_loop_tuner import Refused
from robotics.dynamics import build_torque_to_ma_factor
from utility.swing import analyse, turning_points

K_RANGE = (0.1, 2.0)            # a joint's stiffness slider, times the robot XML's value (2 x felt on the arm 2026-12-16)
ARM_RANGE = (0.25, 2.0)         # the whole arm's slider
D_LOW = 0.3                     # an own damping goes down to this share of the one that follows
PRESETS = (("Soft", 0.25), ("Normal", 1.0), ("Stiff", 2.0))
P_KP, P_KD = 13, 14             # the drive's parameters

RIPPLE_MA, RIPPLE_S = 100.0, 0.5      # a joint whose current ripples more than this for this long buzzes
RIPPLE_HZ = 25.0                      # ... above this frequency
HAND_DEG = 2.0                        # moved this far within 0.1 s = by a hand: its current is the motion's, not a buzz
SWING_DEG, SWING_TURNS, SWING_S = 0.5, 12, 2.0      # a swing that does not end: this large, this many turns, in this time
SWING_KEEPS = 0.7                     # ... its last swing at least this share of its first

POLL_S = 0.05
ENTER_S = 2.0                   # the robot must be in the hold this long after it was asked to
SILENT_S = 0.5                  # RTI's trace without a new row for this long: the hold is not watched
PAGE_GONE_S = 10.0              # no page called touch() for this long: nobody is at the dashboard
CONTROL_WAIT_S = 8.0            # the dashboard keeps control for 5 s after its last command
STOP_WAIT_S = 1.0               # a buzz: control not given within this time -> the arm is disabled instead
CHECK_S = 4.0                   # a drive's parameters are read in about 1 s
LET_GO_S, LET_GO_EVERY_S = 6.0, 1.0   # the stretch searched for let-gos, and how often
LET_GO_MIN_DEG = 2.0            # let go from nearer than this says nothing: friction stops it

HELP = ("The arm holds where it stands like a spring: push a joint and let it go. Stiffness is how hard it pulls back, "
        "damping how much it brakes on the way. Nothing moves by itself. Pushing further than \"full force at\" gains "
        "nothing: the motor already gives all it has, and a joint pushed on from there can slip away fast, J6 first. The "
        "hold stops by itself when a joint buzzes or keeps swinging; the robot's own joint swing check only warns "
        "meanwhile, as a joint shaken by hand would trip it.")


def facts(cfg: dict, joint_num: int) -> dict:
    """Per joint, from the robot XML: "unit" (Nm/rad per mA/tick, and Nm s/rad per mA/(tick/s): the same number), the
    default stiffness "k" and damping "d", "d_max" (the damping at KD = KPV), "friction" and "full" (the drive's whole
    torque), both Nm. Refused when a joint has no KP, KD or KPV above 0."""
    n = int(joint_num)

    def column(key):
        return np.array([math.nan if v is None else float(v) for v in list(cfg.get(key) if cfg.get(key) is not None
                                                                          else [])[:n]], dtype=float)

    kp, kd, kpv = column("motor_KP"), column("motor_KD"), column("motor_KPV")
    for name, v in (("KP", kp), ("KD", kd), ("KPV", kpv)):
        bad = [f"J{j + 1}" for j in range(n) if j >= len(v) or not v[j] > 0]
        if bad:
            raise Refused(f"The robot XML gives {', '.join(bad)} no <{name}> above 0: no PD gains to start from.")
    gear = column("gear_ratio")
    ma_per_nm = np.abs(build_torque_to_ma_factor(gear, column("gear_efficiency"), column("motor_kt"), np.ones(n)))
    unit = 2.0 ** column("motor_encoder") * gear / (2.0 * math.pi) / ma_per_nm
    d_max = kpv * unit
    return {"unit": unit, "k": kp * unit, "d": np.minimum(kd * unit, d_max), "d_max": d_max,
            "friction": np.nan_to_num(column("friction_coulomb_nm")) if cfg.get("friction_coulomb_nm") is not None
            else np.zeros(n), "full": column("motor_Ilim") / ma_per_nm}


def following_damping(f: dict, i: int, k: float) -> float:
    """The damping (Nm s/rad) that goes with a stiffness: the default's, times the square root of how much stiffer."""
    return float(min(f["d"][i] * math.sqrt(k / f["k"][i]), f["d_max"][i]))


class HoldGuard:
    """Every control tick of a hold: each joint's current ripple (what the safety monitor calls a restless hold), its
    distance from the target, and whether it keeps swinging. `why` = the reason to end the hold, or None.

    Tried on the arm 2026-12-16 as temp_data/pd_mode/pd_feel.py: quick presses by hand stay on one side of the target and
    are no swing; a joint moved fast by hand has fast current of its own and does not buzz."""

    def __init__(self, joint_num: int, tick_s: float):
        tau = 1.0 / (2.0 * math.pi * RIPPLE_HZ)
        self.dt = float(tick_s)
        self._a, self._b = tau / (tau + self.dt), self.dt / 0.1
        self._prev: np.ndarray | None = None
        self._hp, self._ms = np.zeros(joint_num), np.zeros(joint_num)
        self._over = np.zeros(joint_num, dtype=int)
        self._err: collections.deque = collections.deque(maxlen=int(round(SWING_S / self.dt)))
        self._n, self._hand = 0, max(2, int(round(0.1 / self.dt)))
        self.ripple = np.zeros(joint_num)
        self.why: str | None = None

    def update(self, current_ma, off_deg) -> None:
        """One tick: the motor currents (mA) and measured - commanded position (deg)."""
        cur = np.asarray(current_ma, dtype=float)
        if self._prev is None:
            self._prev = cur
        self._hp = self._a * (self._hp + cur - self._prev)
        self._prev = cur
        self._ms += self._b * (self._hp ** 2 - self._ms)
        self.ripple = np.sqrt(self._ms)
        self._err.append(np.asarray(off_deg, dtype=float))
        self._n += 1
        if self.why is not None:
            return
        by_hand = np.zeros(len(cur), dtype=bool)
        if len(self._err) >= self._hand and (self.ripple > RIPPLE_MA).any():
            by_hand = np.ptp(np.array([self._err[-i] for i in range(1, self._hand + 1)]), axis=0) > HAND_DEG
        self._over = np.where((self.ripple > RIPPLE_MA) & ~by_hand, self._over + 1, 0)
        if self._over.max() * self.dt >= RIPPLE_S:
            i = int(self._over.argmax())
            self.why = f"J{i + 1} buzzed ({self.ripple[i]:.0f} mA of current ripple)"
        elif len(self._err) == self._err.maxlen and self._n % max(1, int(round(0.2 / self.dt))) == 0:
            self._swing()

    def _swing(self) -> None:
        y = np.array(self._err)
        for i in range(y.shape[1]):
            if min(y[:, i].max(), -y[:, i].min()) <= 0.5 * SWING_DEG:
                continue                                       # a swing passes the target to both sides
            idx, tail = turning_points(y[:, i], SWING_DEG)
            sizes = np.abs(np.diff(y[idx + [tail], i]))[1:]
            if len(sizes) >= SWING_TURNS and sizes[-2] >= SWING_KEEPS * sizes[0]:
                self.why = f"J{i + 1} kept swinging ({sizes[-2]:.1f} deg, {len(sizes)} turns in {SWING_S:g} s)"
                return


def let_go_text(m: dict, start_deg: float) -> str:
    """One let-go in words: from where, how far past its rest it went, where it rests (`m`: utility/swing.measure's
    answer); "" when it says nothing about the gains: let go from too near, or a hand pushed it again (it went about as
    far to the other side)."""
    start, past = abs(float(start_deg)), float(m["past_deg"])
    if start < LET_GO_MIN_DEG or past > 0.8 * start or not math.isfinite(m["settle_s"]):
        return ""
    came = "came straight back" if past < max(0.1, 0.03 * start) else f"went {past:.1f}° past"
    return f"from {start:.0f}°: {came}, rests {abs(m['rest_deg']):.1f}° off"


class PdModel:
    """The tab's state and actions, without a page. `tuner`: the loop tuner's model (gui_loop_tuner.get_model). For tests:
    `trace_factory()` -> a TraceReader stand-in."""

    def __init__(self, tuner, trace_factory=None):
        self.tuner = tuner
        self.joint_num = int(tuner.joint_num)
        self.facts = facts(tuner.xml_cfg, self.joint_num)
        self.k, self.d = self.facts["k"].copy(), self.facts["d"].copy()      # what the sliders ask for
        self.own = [False] * self.joint_num                                  # a joint whose damping does not follow
        self.rev = 0                                           # goes up with every change the pages must show
        self.phase = ""                                        # "" / "starting" / "holding" / "ending"
        self.off_deg = np.full(self.joint_num, math.nan)       # measured - commanded, now
        self.ripple = np.full(self.joint_num, math.nan)        # mA
        self.let_go = [""] * self.joint_num                    # each joint's last let-go, in words
        self.log: collections.deque = collections.deque(maxlen=8)            # (UTC, level, text), newest last
        self._let_go_row = [-1] * self.joint_num               # ... the trace row it began at
        self._sent: dict = {}                                  # joint (0-based) -> the (KP, KD) its drive was sent
        self._unchecked: dict = {}                             # joint -> how often it was sent without a right answer
        self._asked: tuple | None = None                       # (joint, when): the read that is running
        self._swing_off = False                                # this tab set the JOINT_SWING check to warn: to be put back
        self._trace_factory = trace_factory
        self._stop = threading.Event()
        self._start_lock = threading.Lock()
        self._page_at = self.tuner._clock()

    # ---- the sliders -------------------------------------------------------------------------------------------------
    def reload(self) -> None:
        """The robot XML was read again (a page load, a save): new defaults; sliders nobody moved follow them."""
        new = facts(self.tuner.xml_cfg, self.joint_num)
        old, self.facts = self.facts, new
        for i in range(self.joint_num):
            if not self.own[i] and math.isclose(self.k[i], old["k"][i], rel_tol=1e-6):
                self.k[i], self.d[i] = new["k"][i], new["d"][i]
        self.rev += 1

    def set_joint(self, joint: int, k=None, d=None, own=None) -> None:
        """One joint's sliders (joint from 1). `k` Nm/rad; `d` Nm s/rad (only with an own damping); `own` True / False."""
        i, f = int(joint) - 1, self.facts
        if own is not None:
            self.own[i] = bool(own)
        if k is not None:
            self.k[i] = float(np.clip(float(k), K_RANGE[0] * f["k"][i], K_RANGE[1] * f["k"][i]))
        follow = following_damping(f, i, self.k[i])
        if not self.own[i]:
            self.d[i] = follow
        else:
            self.d[i] = float(np.clip(self.d[i] if d is None else float(d), D_LOW * follow, f["d_max"][i]))
        self.rev += 1

    def set_arm(self, scale: float) -> None:
        """Every joint at `scale` times the robot XML's stiffness, the damping following."""
        s = float(np.clip(float(scale), *ARM_RANGE))
        for i in range(self.joint_num):
            self.own[i] = False
            self.set_joint(i + 1, k=s * self.facts["k"][i])

    def gains(self, i: int) -> tuple:
        """(KP, KD) of joint i (from 0) as the drive takes them."""
        return round(float(self.k[i] / self.facts["unit"][i]), 5), round(float(self.d[i] / self.facts["unit"][i]), 6)

    def xml_gains(self, i: int) -> tuple:
        return float(self.tuner.xml_cfg["motor_KP"][i]), float(self.tuner.xml_cfg["motor_KD"][i])

    def unsaved(self) -> list:
        """The joints (from 1) whose sliders are not the robot XML's values."""
        return [i + 1 for i in range(self.joint_num)
                if any(not math.isclose(a, b, rel_tol=2e-3) for a, b in zip(self.gains(i), self.xml_gains(i)))]

    def full_force_deg(self, i: int) -> float:
        """How far joint i must be pushed until the motor gives all it has (gravity left out)."""
        return math.degrees(self.facts["full"][i] / self.k[i])

    def friction_deg(self, i: int) -> float:
        """How far from its target friction can keep joint i."""
        return math.degrees(self.facts["friction"][i] / self.k[i])

    def touch(self) -> None:
        """A page of the dashboard is open (called by its timer, on whatever tab it shows)."""
        self._page_at = self.tuner._clock()

    def say(self, text: str, level: str = "info") -> None:
        self.log.append((time.strftime("%H:%M:%S", time.gmtime()), level, str(text)))
        self.rev += 1

    # ---- the hold ----------------------------------------------------------------------------------------------------
    def why_not(self) -> str:
        """Why a hold cannot start now ("" = it can)."""
        if self.phase:
            return "The arm is in the hold."
        if self.tuner.busy:
            return f"Wait: '{self.tuner.busy}' is running."
        state, mode = self.tuner.state()
        if state != "ENABLED" or mode != "IDLE":
            return f"The robot is {state}, {mode}: it must be enabled and idle."
        if not self.tuner.freedrive():
            return "Switch gravity compensation on first: PD carries the arm's weight with it."
        return ""

    def hold(self) -> None:
        """Start holding the arm where it stands (in a thread of its own); Refused when it cannot."""
        with self._start_lock:
            why = self.why_not()
            if why:
                raise Refused(why)
            self._stop.clear()
            self.phase = "starting"
            self.touch()
        threading.Thread(target=self.session, name="pd-hold", daemon=True).start()

    def release(self) -> None:
        """End the hold: freedrive, then the robot XML's gains."""
        self._stop.set()

    def session(self) -> None:
        """The whole hold, from the checks to the gains put back."""
        t = self.tuner
        try:
            with t._action("PD hold") as robot:
                why, level, urgent, entered = "", "info", False, False
                law = "pid"
                try:
                    law = self._checks(robot)
                    self._control(robot, lambda: [self._send(robot, i) for i in range(self.joint_num)], CONTROL_WAIT_S)
                    entered = True                             # from here the arm may be in the hold
                    self._control(robot, lambda: self._enter(robot), CONTROL_WAIT_S)
                    self.phase = "holding"
                    self.say("Holding in PD where the arm stands. Push it.", "positive")
                    why = self._watch(robot)
                    urgent = bool(why)
                    level = "warning" if why else "info"
                except Exception as e:                         # noqa: BLE001 — said; the arm is let go below
                    why, level, urgent = self._words(e), "negative", entered
                self.phase = "ending"
                self._finish(robot, law, entered, urgent)
                state, mode = t.state()
                now = ("The arm is in freedrive." if (state, mode) == ("ENABLED", "IDLE") else
                       f"The robot is {state}, {mode}.")
                self.say(f"The hold ended: {why}. {now}" if why and entered else
                         f"The hold did not start: {why}." if why else f"The hold ended. {now}", level)
        except Exception as e:                                 # noqa: BLE001 — a thread has nobody to raise to
            self.say(f"The PD hold failed: {self._words(e)}", "negative")
        finally:
            self.phase = ""
            self.off_deg[:] = math.nan
            self.ripple[:] = math.nan
            self.rev += 1

    @staticmethod
    def _words(e: Exception) -> str:
        if isinstance(e, Refused):
            return str(e).rstrip(".")
        if getattr(e, "code", "") == "CONTROL_HELD":
            return "another client holds control of the robot"
        return f"{type(e).__name__}: {e}"

    def _checks(self, robot) -> str:
        """Refused unless the arm can be held now; -> the jogs' control law to put back afterwards."""
        s = robot.get_status()
        if s.get("error_active"):
            raise Refused("an error is active: clear it first")
        if s.get("state") != "ENABLED" or s.get("mode") != "IDLE":
            raise Refused(f"the robot is {s.get('state')}, {s.get('mode')}: it must be enabled and idle")
        if not s.get("homed"):
            raise Refused("the arm is not homed")
        return "pd" if float(self.tuner._shm().rti["jog_control_mode"][0]) > 0.5 else "pid"

    def _enter(self, robot) -> None:
        """PD, the JOINT_SWING check from stop to warn (one that is off or on warn already stays), then JOG: the hold."""
        robot.set_jog_control_mode("pd")
        if float(self.tuner._shm().rti["joint_swing_mode"][0]) > 1.5:           # 0 off, 1 warn, 2 stop
            self._swing_off = True                             # before the call: it may act although its answer is lost
            robot.set_safety_check("joint_swing", "warn")
        robot.enter_jog_mode(wait=True)

    def _control(self, robot, fn, patience_s: float):
        """fn() with control of the robot, given back right after; another client's is waited for, at most patience_s."""
        t = self.tuner
        end = t._clock() + patience_s
        while True:
            try:
                return fn()
            except Exception as e:                             # noqa: BLE001 — only a held control is waited for
                if getattr(e, "code", "") != "CONTROL_HELD" or t._clock() >= end:
                    raise
            finally:
                t._release(robot)
            t._sleep(0.1)

    def _send(self, robot, i: int) -> None:
        kp, kd = self.gains(i)
        robot.set_pid_gains(i + 1, KP=kp, KD=kd)
        self._sent[i] = (kp, kd)
        self._unchecked[i] = self._unchecked.get(i, 0)
        self.tuner._sleep(0.02)                                # one joint's configuration at a time on the CAN bus

    def _watch(self, robot) -> str:
        """The hold itself, until the user ends it ("") or something else does (the reason)."""
        t = self.tuner
        if self._trace_factory is not None:
            reader = self._trace_factory()
        else:
            from utility.trace_ring import TraceReader
            reader = TraceReader.attach()
        if reader is None:
            return "RTI's data is not there, so the hold is not watched"
        n = self.joint_num
        at = {name: slice(start, start + size) for name, start, size in reader.layout["arrays"]}
        tick_s = float(reader.layout["tick_s"])
        guard = HoldGuard(n, tick_s)
        keep: collections.deque = collections.deque(maxlen=int(round(LET_GO_S / tick_s)))
        seen, row_no = False, 0
        self.let_go, self._let_go_row = [""] * n, [-1] * n
        begin = last_row = looked = t._clock()
        while not self._stop.is_set():
            rows, _lost = reader.poll()
            now = t._clock()
            if len(rows):
                last_row = now
            elif now - last_row > SILENT_S:
                return "RTI's data stopped, so the hold is not watched"
            for row in rows:
                row_no += 1
                if not row[at["m_pd"]][0] > 0.5:
                    if seen:
                        return f"the robot left it by itself ({' / '.join(t.state())}; the Errors tab says why)"
                    continue
                seen = True
                pos, cmd = np.degrees(row[at["j_p"]][:n]), np.degrees(row[at["j_pc"]][:n])
                guard.update(row[at["m_c"]][:n], pos - cmd)
                keep.append((row_no, pos - cmd, row[at["j_sc"]][:n].copy()))
                if guard.why is not None:
                    return guard.why
            if keep:
                self.off_deg, self.ripple = keep[-1][1], guard.ripple.copy()
            if not seen and now - begin > ENTER_S:
                return "the robot did not go into PD"
            if now - self._page_at > PAGE_GONE_S:
                return "no page of the dashboard is open any more"
            if now - looked >= LET_GO_EVERY_S and len(keep) > 50:
                looked = now
                self._find_let_gos(keep, tick_s)
            self._sync(robot)
            t._sleep(POLL_S)
        return ""

    def _sync(self, robot) -> None:
        """One step of keeping the drives at what the sliders ask for: send a joint that changed (tried again at the next
        step while another client holds control), else check one that was sent."""
        for i in range(self.joint_num):
            if self._sent.get(i) != self.gains(i):
                if i in self._sent:                            # a slider moved (else: sent again, its tries counted on)
                    self._unchecked.pop(i, None)
                self._asked = None                             # an answer on its way is about the gains before
                with _control_held_is_fine():
                    self._control(robot, lambda i=i: self._send(robot, i), 0.0)
                return
        if self._asked is None:
            if self._unchecked:
                i = next(iter(self._unchecked))
                robot.read_drive_parameters(i + 1, wait=False)
                self._asked = (i, self.tuner._clock())
            return
        i, when = self._asked
        waited = self.tuner._clock() - when
        if waited < 0.3:
            return
        info = robot.get_drive_parameters(i + 1)
        if info["read"]["state"] == "reading" and waited < CHECK_S:
            return
        self._asked = None
        if self._holds(info, i) or i not in self._unchecked:
            self._unchecked.pop(i, None)
            return
        self._unchecked[i] += 1
        if self._unchecked[i] >= 3:
            raise RuntimeError(f"J{i + 1}'s drive does not take the gains")
        self._sent.pop(i, None)                                # sent again at the next step
        tries = self._unchecked[i]
        self.say(f"J{i + 1}'s drive did not confirm its gains: sent again ({tries})", "warning")

    def _holds(self, info: dict, i: int, want: tuple | None = None) -> bool:
        """The drive answered with the gains it was sent (`want`: or with these)."""
        got = {p["number"]: p["value"] for p in info["drives"][f"J{i + 1}"]["parameters"]}
        want = self._sent.get(i) if want is None else want
        return want is not None and all(got.get(num) is not None and math.isclose(float(got[num]), w, rel_tol=1e-3)
                                        for num, w in zip((P_KP, P_KD), want))

    def _find_let_gos(self, keep, tick_s: float) -> None:
        """Each joint's newest let-go that has come to rest, in words."""
        rows = list(keep)
        off = np.radians(np.array([r[1] for r in rows]))
        rec = {"j_p": off, "j_pc": np.zeros_like(off), "j_sc": np.array([r[2] for r in rows]), "m_pc": np.zeros_like(off)}
        for e in analyse(rec, tick_s):
            if e["kind"] != "let go":
                continue
            for i in e["joints"]:
                text = let_go_text(e["per_joint"][i], rows[e["at"]][1][i])
                if text and rows[e["at"]][0] > self._let_go_row[i]:
                    self._let_go_row[i] = rows[e["at"]][0]
                    self.let_go[i] = text

    def _finish(self, robot, law: str, entered: bool, urgent: bool) -> None:
        """Freedrive first (a buzz that cannot have control at once: disabled), then the JOINT_SWING check, the jogs' law
        and the XML's gains."""
        t = self.tuner
        self._asked = None
        if entered and t.state()[1] == "JOG":
            try:
                self._control(robot, lambda: robot.enter_idle_mode(wait=True), STOP_WAIT_S if urgent else CONTROL_WAIT_S)
            except Exception as e:                             # noqa: BLE001 — disabling needs no control
                self.say(f"Freedrive was refused ({self._words(e)}): the arm is disabled instead.", "negative")
                with contextlib.suppress(Exception):
                    robot.jog_stop()
                t._guard_client().disable(wait=False)
        if self._swing_off:
            try:
                self._control(robot, lambda: robot.set_safety_check("joint_swing", "stop"), CONTROL_WAIT_S)
                self._swing_off = False
            except Exception as e:                             # noqa: BLE001 — said; the next hold's end tries again
                self.say(f"The robot's joint swing check still only warns ({self._words(e)}): set it back to stop on the "
                         "Safety tab.", "negative")
        if entered:
            self._control(robot, lambda: robot.set_jog_control_mode(law), CONTROL_WAIT_S)
        back = sorted(self._sent)
        self._sent, self._unchecked = {}, {}

        def put_back(joints):
            for i in joints:
                kp, kd = self.xml_gains(i)
                robot.set_pid_gains(i + 1, KP=kp, KD=kd)
                t._sleep(0.02)

        for _ in range(2):                                     # a lost frame: once more
            if not back:
                return
            self._control(robot, lambda joints=back: put_back(joints), CONTROL_WAIT_S)
            t._sleep(0.1)
            robot.read_drive_parameters(wait=True)
            info = robot.get_drive_parameters()
            back = [i for i in back if not self._holds(info, i, self.xml_gains(i))]
        if back:
            self.say(f"{', '.join(f'J{i + 1}' for i in back)}: the drive did not confirm the robot XML's gains. They act "
                     "in PD only; a restart of the runtime sends them again.", "negative")

    # ---- saving ------------------------------------------------------------------------------------------------------
    def save(self) -> list:
        """Write the sliders' gains that differ into the robot XML: the default from now on. -> the joints saved."""
        joints = self.unsaved()
        if not joints:
            raise Refused("The robot XML has these gains already.")
        if self.phase in ("starting", "ending"):
            raise Refused("Wait until the hold has started or ended.")
        robot = self.tuner._guard_client()                     # its own connection: the hold's goes on working
        for j in joints:
            kp, kd = self.gains(j - 1)
            for number, key, value in ((P_KP, "motor_KP", kp), (P_KD, "motor_KD", kd)):
                self._control(robot, lambda j=j, n=number, v=value: robot.save_drive_parameter_to_xml(j, n, v),
                              CONTROL_WAIT_S)
                self.tuner.xml_cfg[key][j - 1] = value
            if not self.phase:                                 # RTI works with what the file says from now on
                self._control(robot, lambda j=j, a=kp, b=kd: robot.set_pid_gains(j, KP=a, KD=b), CONTROL_WAIT_S)
        self.reload()
        self.say(f"Saved to the robot XML: {', '.join(f'J{j}' for j in joints)}. This is the default now.", "positive")
        return joints


@contextlib.contextmanager
def _control_held_is_fine():
    """Another client holds control just now: not an error, the caller tries again later."""
    try:
        yield
    except Exception as e:                                     # noqa: BLE001 — everything else goes on up
        if getattr(e, "code", "") != "CONTROL_HELD":
            raise


_MODEL: list = [None]


def get_model(xml_cfg, joint_num, shared) -> PdModel:
    """The process's one model; every page load hands it the robot XML as read now."""
    import gui_loop_tuner as glt
    tuner = glt.get_model(xml_cfg, joint_num=joint_num, shared=shared)
    if _MODEL[0] is None:
        _MODEL[0] = PdModel(tuner)
    else:
        _MODEL[0].reload()
    return _MODEL[0]


# ---- the page --------------------------------------------------------------------------------------------------------
LEVEL_COLOURS = {"positive": "text-green-800", "warning": "text-orange-800", "negative": "text-red-700"}


def add_pd_tab(model: PdModel, is_visible=lambda: True) -> dict:
    """The tab: the buttons, the whole arm's slider, a row per joint. Returns its parts for the nets."""
    from nicegui import run, ui

    from gui_page_lifecycle import Guarded

    n = model.joint_num
    seen = {"rev": -1, "log": None}
    cells: dict = {}

    async def act(fn, *args):
        try:
            return await run.io_bound(fn, *args)
        except Exception as e:                                 # noqa: BLE001 — a page never dies on a refused command
            ui.notify(str(e) if isinstance(e, Refused) else model._words(e), type="warning", timeout=9000, multi_line=True)
        return None

    async def ask_save():
        joints = model.unsaved()
        if not joints:
            ui.notify("The robot XML has these gains already.", type="info")
            return
        with ui.dialog() as dlg, ui.card():
            ui.label("Make these the robot's PD gains?").classes("text-lg font-bold")
            ui.label("\n".join(f"J{j}: {model.k[j - 1]:.3g} Nm/rad, damping {model.d[j - 1]:.3g} Nm s/rad  (now "
                               f"{model.facts['k'][j - 1]:.3g} and {model.facts['d'][j - 1]:.3g})" for j in joints)
                     ).classes("text-sm whitespace-pre-line font-mono")
            ui.label("They go into the robot XML, after a backup of the file. Position control (PID) does not use them."
                     ).classes("text-xs text-gray-600")
            with ui.row().classes("gap-2 justify-end w-full mt-2"):
                ui.button("Cancel", on_click=lambda: dlg.submit(False)).props("outline")
                ui.button("Save", on_click=lambda: dlg.submit(True)).props("color=primary")
        if await dlg:
            await act(model.save)

    with ui.card().classes("w-full"):
        ui.label("PD gains").classes("text-sm font-semibold text-gray-600 uppercase tracking-wide")
        ui.label(HELP).classes("text-xs text-gray-500")
        with ui.row().classes("items-center gap-3 mt-1"):
            hold = ui.button("Hold here", icon="back_hand", on_click=lambda: act(model.hold)).props("color=primary")
            free = ui.button("Back to freedrive", icon="stop", on_click=model.release).props("color=negative")
            status = ui.label("").classes("text-sm font-semibold")
        with ui.row().classes("items-center gap-3 mt-1 w-full"):
            ui.label("Whole arm").classes("text-sm w-20")
            arm = ui.slider(min=ARM_RANGE[0], max=ARM_RANGE[1], step=0.05, value=1.0).classes("w-64")
            arm_text = ui.label("").classes("text-sm font-mono w-16")
            arm.on_value_change(lambda e: arm_text.set_text(f"x {e.value:.2f}"))

            def set_arm(scale):
                arm.set_value(scale)
                model.set_arm(scale)
            # 'change' = the slider was let go: the arm's gains change once, not at every step of a drag
            arm.on("change", lambda e: set_arm(float(e.args)))
            for name, scale in PRESETS:
                ui.button(name, on_click=lambda scale=scale: set_arm(scale)).props("outline dense size=sm").classes("px-2")
            save = ui.button("Save as the default…", icon="save", on_click=ask_save).props("outline")
        arm_text.set_text("x 1.00")

        with ui.grid(columns="2.5rem 12rem 6rem 12rem 7rem 4rem 5.5rem 5.5rem 4.5rem 4.5rem minmax(14rem, 1fr)").classes(
                "gap-x-4 gap-y-1 items-center text-sm mt-2 w-full"):
            for head, tip in (("", ""), ("Stiffness", "How hard the joint pulls back"), ("Nm/rad", ""),
                              ("Damping", "How much it brakes; follows the stiffness unless \"own\" is ticked"),
                              ("Nm s/rad", ""), ("own", "Set this joint's damping yourself"),
                              ("full force at", "Pushed this far, the motor gives all it has"),
                              ("friction", "Friction can leave the joint this far from its target"),
                              ("off now", "Where the joint stands against its target"), ("ripple", "Fast current; over "
                                                                                        f"{RIPPLE_MA:.0f} mA it buzzes"),
                              ("last let-go", "How the joint came back when it was last let go")):
                lab = ui.label(head).classes("text-xs text-gray-500")
                if tip:
                    lab.tooltip(tip)
            for j in range(1, n + 1):
                c = cells[j] = {}
                ui.label(f"J{j}").classes("font-semibold")
                c["k"] = ui.slider(min=0.0, max=1.0, step=0.001, value=0.0)
                c["k_text"] = ui.label("").classes("font-mono")
                c["d"] = ui.slider(min=0.0, max=1.0, step=0.001, value=0.0)
                c["d_text"] = ui.label("").classes("font-mono")
                c["own"] = ui.checkbox(value=False)
                for key in ("full", "friction", "off", "ripple", "let_go"):
                    c[key] = ui.label("").classes("font-mono text-xs" if key == "let_go" else "font-mono")
                c["k"].on_value_change(lambda e, c=c: c["k_text"].set_text(f"{e.value:.3g}"))
                c["d"].on_value_change(lambda e, c=c: c["d_text"].set_text(f"{e.value:.3g}"))
                c["k"].on("change", lambda e, j=j: model.set_joint(j, k=float(e.args)))
                c["d"].on("change", lambda e, j=j: model.set_joint(j, d=float(e.args)))
                c["own"].on_value_change(lambda e, j=j: model.own[j - 1] != bool(e.value) and model.set_joint(j, own=e.value))
        log = ui.column().classes("gap-0 mt-2")

    def show_model():
        """The sliders as the model has them: another page, a preset or a save may have changed them."""
        f = model.facts
        for j in range(1, n + 1):
            i, c = j - 1, cells[j]
            for key, lo, hi, value in (("k", K_RANGE[0] * f["k"][i], K_RANGE[1] * f["k"][i], model.k[i]),
                                       ("d", D_LOW * following_damping(f, i, model.k[i]), f["d_max"][i], model.d[i])):
                s = c[key]
                s.props["min"], s.props["max"], s.props["step"] = float(lo), float(hi), float((hi - lo) / 200.0)
                s.set_value(float(value))
                s.update()
                c[f"{key}_text"].set_text(f"{value:.3g}")
            c["own"].set_value(model.own[i])
            c["d"].set_enabled(model.own[i])
            c["full"].set_text(f"± {model.full_force_deg(i):.0f}°")
            c["friction"].set_text(f"± {model.friction_deg(i):.1f}°")

    def refresh():
        model.touch()                                          # on any tab: somebody has the dashboard open
        if not is_visible():
            return
        if model.rev != seen["rev"]:
            seen["rev"] = model.rev
            show_model()
            log.clear()
            with log:
                for at, level, text in model.log:
                    ui.label(f"{at}  {text}").classes("text-xs " + LEVEL_COLOURS.get(level, "text-gray-700"))
        why = model.why_not()
        hold.set_visibility(not model.phase)
        hold.set_enabled(not why)
        free.set_visibility(bool(model.phase))
        free.set_enabled(model.phase in ("starting", "holding"))
        status.set_text({"starting": "Starting…", "holding": "HOLDING IN PD: push the arm", "ending": "Ending…"}.get(
            model.phase, why))
        save.set_enabled(bool(model.unsaved()) and model.phase in ("", "holding"))
        for j in range(1, n + 1):
            i, c = j - 1, cells[j]
            on = math.isfinite(model.off_deg[i])
            c["off"].set_text(f"{model.off_deg[i]:+.2f}°" if on else "")
            c["ripple"].set_text(f"{model.ripple[i]:.0f} mA" if on else "")
            c["ripple"].classes(replace="font-mono " + ("text-red-700" if on and model.ripple[i] > 0.5 * RIPPLE_MA else ""))
            c["let_go"].set_text(model.let_go[i])

    ui.timer(0.25, Guarded(refresh, "PD gains tab refresh"))       # not now: the page is still being built
    return {"refresh": refresh, "cells": cells, "hold": hold, "free": free, "save": save, "status": status, "arm": arm,
            "log": log}
