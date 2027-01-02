# Changelog

What changed in each version of the RCB runtime. The newest version is at the top.

- The runtime's version is in the `VERSION` file at the repository root, written as `MAJOR.MINOR.PATCH`.
  - **PATCH** goes up for a fix that no program and no configuration file can see.
  - **MINOR** goes up for new commands, fields or configuration keys that keep older programs working.
  - **MAJOR** goes up when a protocol or a configuration file format changes incompatibly.
- Each release is a git tag `vMAJOR.MINOR.PATCH`. Its GitHub release notes are this file's section for that version,
  printed by `tools/release_notes.py`.
- Which client, protocol, firmware and hardware versions work with each release is in `COMPATIBILITY.md`.
- Changes not released yet collect under **Unreleased**.

## [Unreleased]

### Added

- `api_tests/87_linear_speed.py`: the test for straight-line moves (`move_linear`) at speed, on the arm or in the
  simulator. Five straight lines and three turns of the tool in place, in several places of the workspace, each on a
  ladder of speeds that starts slow, with the move, its reverse and a stop half way. It checks that the tool moved what
  was asked and stayed on its line, that the tool and every joint kept their speed limits, that every joint tracked
  within its limit and that no error or motion warning came up; the stopping distance and time are printed. Somebody
  else's Stop, or a move the robot refuses, ends the whole run.
  `--plan` prints where the tool goes and how fast without a robot, `--selftest` checks the judging itself, and
  `--jerk 10,25,100` runs every speed with softer ramps too, to compare them. Its recordings
  (`temp_data/linear_speed/`) count towards the test recordings' disk budget.
- `api_tests/88_curve_speed.py`: the same kind of test for arcs, circles and splines: circles of 2 to 30 mm radius,
  an arc that turns the tool and a spline that tilts it, each on a ladder of speeds that starts at 5 %, run forwards and
  back, with a stop half way on the longer ones. It checks that the tool stayed on the true curve and that no joint was
  commanded beyond its acceleration limit or with a jolt, besides the checks of the straight-line test.
- For simulators, on a PC with Linux and MuJoCo: `tools/sim_run.py --physics mujoco` runs the real runtime against an arm with
  gravity, inertia, friction and endstops. Its drives run the gains and limits the runtime sends them; the arm has to
  be homed, as the real one. `--pose` picks the pose it powers up in. Without the option the joints are ideal, as
  before. Nothing changes on the robot.
- For simulators: `tools/sim_run.py --realtime` gives RTI and the simulated drives real-time priority.
- For simulators: the simulated drives answer when the runtime reads their settings back, so its two checks of them (at
  its start, after a reconnect) run there as well. They report firmware 112 (103 before). A setting the simulation does
  not have is not answered, and its log names it.
- `api_tests/66_tracking.py` records programs in PD control: the set `pd`. `tools/mujoco_arm.py replay` plays such a
  recording with the drives' PD law.
- `api_tests/68_rti_feedforward.py` records a position stream in PD control: the set `pd` (`--sets stream,pd` puts PID
  next to it). Its recordings now replay with `tools/mujoco_arm.py replay`, as those of `66_tracking.py` do.
- Homing records how far each joint really moved when it backed off its endstop: in `RTI.log` and in
  `temp_data/homing_arms.json` (`backed_off`, motor ticks). Homing itself works as before.
- For simulators: PAR6's J2 and J3 are no longer rigid. Between each motor and its link there is a spring with a damper,
  measured on an arm: `robots/PAR6_actuators.json` has `transmission_stiffness_nm_per_rad` and
  `transmission_damping_nm_s_per_rad` per joint (0 = a rigid joint; a file without them reads as before).
  `tools/mujoco_arm.py` builds it into the MuJoCo arm, so `tools/sim_run.py --physics mujoco` runs with it. The
  simulated arm now stays calm with the arm stretched out, as the real one does; with rigid joints its J2 shook there.
  Nothing changes on the robot.

### Changed

- **Straight-line moves, arcs, circles and splines are no longer held to 20 % speed. A program whose moves of these
  kinds give no `speed`, or a `speed` above 20, now moves up to five times faster: check it before you run it.** Until
  now the robot ran every move along a Cartesian path at no more than 20 % of the joint speed limits, whatever `speed`
  said, and answered a higher `speed` with the note "capped to 20 %". Now `speed` acts in full on a straight-line move
  (`move_linear`, `move_linear_rel_world`, `move_linear_rel_tool`, chains of them, G-code) and on `move_arc`,
  `move_circle`, `move_spline` and their relative forms, as it does on a joint move:
  - a move with `speed=50` runs at 50 %; a move with no `speed` runs at 100 % (or at what `set_joint_speed` set);
  - the tool stays under the robot's tool speed limits (PAR6: 250 mm/s, 150 deg/s) and the move's `tcp_speed`, and
    every joint under its own limits, as before;
  - a small curve is held by its bend, not by `speed` (the next entry);
  - to keep a program as it was, give these moves `speed=20` (or lower), or a `tcp_speed`;
  - commands streamed into a moving chain (the rolling buffer, G-code) are spliced only while a move is long enough:
    short straight moves at a high `speed` are sent whole, and the arm stops between them;
  - a `duration` on a straight-line move with `profile="trapezoid"` can land up to about 1.5 % early (3.95 s for
    4.0 s measured); the other profiles land within 0.05 s as before.

  Not changed: the dashboard's Cartesian step (its speed slider still ends at 20 %), the block editor's straight-line
  block (its speed field still starts at 20), joint moves and the continuous Cartesian jog. `api_tests/17` (its
  Cartesian legs) and `api_tests/67` (its straight line) now ask for the 20 % they always ran at.

- **Small arcs and circles, and splines that bend or turn the tool, are faster at the same `speed`: check a program
  that uses them before you run it.** The acceleration a bend needs is now part of the plan: the robot picks the speed
  along the curve that the joints' acceleration limits allow, never above `speed`. Before, a check failed afterwards
  and the move was planned again at 70, 50, 35 and 25 %, or refused. At `speed=20`, in one
  place of the workspace (the times depend on where the arm is):

  | Move | Before | Now |
  | --- | --- | --- |
  | circle, 30 mm and 10 mm radius | 4.98 s, 1.61 s | the same |
  | circle, 5 mm radius | 1.55 s | 0.87 s |
  | circle, 2 mm radius | 1.30 s | 0.46 s |
  | circle, 1.5 mm radius | refused | 0.41 s |
  | 60 mm spline that tilts the tool 10 deg and back | 13.5 s | 3.5 s |
  | the same with 20 deg | refused | 5.1 s |

  A higher `speed` no longer makes a curve take longer; the exception is `profile="toppra"` on a bend as tight as 2 to
  3 mm. A lower `accel` lowers the speed in a bend too. A `duration` shorter than the bend allows is refused
  (`DURATION_INFEASIBLE`). `samples` never gives an arc or a circle fewer than one pose per 15 deg.
- The robot models are the pip package `source-robotics-descriptions` 4.0.0 (was 3.1.0), in `requirements.txt` and
  `requirements-lock.txt`. On a git checkout, run `.venv/bin/python -m pip install -r requirements.txt` after
  updating. The URDFs, meshes and joint frames the runtime reads are the same. The package's MuJoCo arms now carry
  their own weight and step at 0.25 ms; `--physics mujoco` and `tools/mujoco_arm.py` set both themselves, so the
  simulated arm behaves as before. Nothing changes on the robot.
- For simulators: the drive model (`sim/actuator_model.py`) lets a joint's position setpoint run on at the commanded
  speed between two commands, as the drives do since firmware 111 (`<setpoint_run_on_ms>`). A replayed recording's
  torques (`tools/mujoco_arm.py replay`) were wrong at speed without it. The actuator file
  (`robots/<robot>_actuators.json`) has a new, optional `setpoint_run_on_ms`; a file without it reads as before.
  Nothing changes on the robot.
- For simulators: the drive model holds each drive's voltage limit (`<voltage_limit>`) against the motor's resistance,
  inductance and back-EMF, so a fast joint gets less torque than it asks for. On PAR6 only J2 reaches that inside its
  speed range: full torque up to about 80 deg/s, about three quarters of it at 90. The actuator file has four new,
  optional values per joint; a file without them has the torque limit alone, as before. Nothing changes on the robot.
- For simulators: `tools/mujoco_arm.py` and `--physics mujoco` switch off the gravity compensation a robot model has of its
  own, as the models of `source-robotics-descriptions` 4.0.0 do. The runtime's feedforward carries the arm.
  Nothing changes on the robot.
- PAR6's J3 has its real motor's rotor inertia, the same as J1 and J2 (`robots/PAR6.py`: 1.02e-5 kg·m² instead of 5.7e-6).
  J3's inertia feedforward rises by about 3 %, at most 0.012 Nm, and the external torque estimate uses the same value. The
  actuator file has it too. The freedrive walls follow a joint's inertia: J3's are about 5 % stiffer, J2's about 4 %, at most 12 %.

### Fixed

- Arcs, circles and splines are smooth. The planner led the tool along short straight pieces (about 2 mm) between
  the points of the curve, so the commanded speed changed direction at the end of every piece: a jump in the joints'
  commanded acceleration every 2 mm of path (a 10 mm circle at `speed=20`: 111 % of a joint's acceleration limit,
  now 41 %). The tool now follows the curve itself, its orientation too. It stays within 0.001 mm of a circle; the
  straight pieces were 0.05 mm inside a 10 mm circle, 0.2 mm inside a 2 mm one and 0.35 mm inside an arc under 4 mm
  long.

- Small and slow straight-line moves (`move_linear`, `move_linear_rel_world`, `move_linear_rel_tool`, the arcs,
  circles and splines, the dashboard's Cartesian step) are planned exactly. Before, the planned path followed the
  line up to 0.05 mm and 0.125 deg behind, so:
  - a 0.1 deg step did not move the arm at all, and the card still said "done"; a 0.1 mm step moved 0.05 to 0.06 mm;
    a 1 deg step 0.88 to 0.99 deg;
  - every such move ended up to 0.05 mm and 0.12 deg short of what was asked;
  - on a slow move the commanded position stood still for a tick or more and then jumped (up to 0.3 deg of a joint in
    one tick on a slow turn of the tool).

  Now a move ends where it was asked (within 0.002 mm and 0.002 deg as planned) and its commanded position moves in
  every tick. The planned joint angles of such a move differ from before by up to that lag (0.05 deg on a line,
  0.3 deg on a turn of the tool in place); a straight-line move takes as long as before, to one tick (4 ms). Planning a
  Cartesian move takes about 5 % longer. Joint moves are unchanged.
- RTI ended with an exception when about 28 or more errors and warnings were active at once, for example when every
  drive lost its connection: the list of them no longer fitted the shared memory it is published in. That memory is
  now four times as large (about 110 entries), and a list that is longer still is cut to fit: hard errors before
  warnings, the oldest first, and `RTI.log` says how many are left out. Every error still latches, stops the robot and
  is written to the activity log. The shared memory grows, so the whole robot service must restart together.
- Block programs: Check failed with "the Check ended unexpectedly (exit 2)" whenever joint 1 stood at a negative angle.
- `api_tests/71_rti_brake.py` failed its clean stop: it expected J1 to stop as hard as on an error, but a clean stop has
  had its own, softer limits (`<stop_limits>`) since 5.0.0. It now reads each stop's limits from the robot XML. J1 turns up
  to about 50 deg in it; the test checks for the room first.
- `api_tests/66_tracking.py` and `68_rti_feedforward.py`: a telemetry packet that never arrived made a move's measured
  times shorter. Each move is now measured on every tick: the missing ones are filled in on straight lines, and the
  test says how many there were.
- `api_tests/71_rti_brake.py` went on after a failed case: it cleared the error, enabled the arm and moved it back. It now
  ends there and leaves everything as it is. It also notices a joint that turns back after its stop, or does not stay put.
- `api_tests/66_tracking.py` could leave joints on other gains when it was interrupted, or a write was refused, while it
  changed them. Every joint it touched now gets the robot XML's gains back, and one that does not confirm it is named.
- `tools/mujoco_arm.py replay` compared the torque with the feedforward of the wrong tick (up to 0.8 Nm wrong on J2 for
  a moment), and replayed repeated sets (`old2`, `old_rf`) with today's gains instead of their own.
- For simulators: a drive whose power is lost (`drive_reboot`) stops driving at once. Before, it went on with its last command
  until it was back.
- For simulators: the fault scenarios `runaway`, `homing_false_stall` and `executor_lost` expected what the runtime did before
  5.0.0, and a scenario that crashed made every one after it fail. `--faults all` runs with `--physics mujoco` too,
  without the seven that only make sense with ideal joints.
- For simulators: the simulated drives no longer trip their CAN watchdog when the computer pauses all of them for a moment.
- For simulators: a joint loaded by `tools/mujoco_arm.py` sticks under a push smaller than its friction. With MuJoCo's
  own settings it crept instead, and J4 and J5 ran past their targets after a stop. `check` now pushes every joint to
  test it.
- `set_joint_stiffness()` and the dashboard's PD gains tab give a joint the stiffness they name on the arm they run on.
  They turned Nm/rad into the drive's gain with the robot file's torque constant, while the robot converts every torque
  with the one each drive measured for its motor: on an arm whose J5 drive measured 0.213 Nm/A (the file: 0.183), a
  program that asked for 5 Nm/rad got 5.8 and was told 5. The default stiffness an arm reports is now its own (PAR6:
  about 12, 80, 60, 5, 5 and 5 Nm/rad, up to about a fifth above or below). The gains in the robot file and the range a
  stiffness may have, in the drive's units, are as before.

## [5.4.0] - 2026-12-31

### Added

- The dashboard's Jog card has a **Cartesian step**: one press moves the tool ONE small step in a straight line, along
  X, Y or Z (0.1, 1, 5 or 10 mm) or turning about them (0.1, 1 or 5 degrees), in the base frame or the tool's own
  frame. The step is an ordinary `move_linear_rel_world` / `move_linear_rel_tool` in EXEC mode: the dashboard enters
  EXEC by itself, the planner checks the step like any move (joint limits, zones, self-collision, singularities), and
  a step that cannot be made is refused with the reason in words, with the arm where it was. The speed is 1 to 20 % (the
  cap on every linear move). One step at a time: a press while the last step has not finished is refused, as is a
  press while a block program runs, another client holds control, or the robot is not enabled and homed. With a
  joint already outside its software limits (pushed there by hand in freedrive) the card names the joint, its angle
  and its limits and sends nothing: a straight-line move cannot start from such a pose, and the joint jog brings the
  joint back in. A button held for half a second repeats its step: step after step, each its own checked move that stops, until the button
  is let go, the pointer leaves it, the browser's connection is lost, a step is refused or the robot is no longer
  ready; the result line counts the steps. A tap is one step. Joint jogging is unchanged.
- Tool speed limits for the moves along a Cartesian path (`move_linear` and its relative forms, the arcs, circles
  and splines, blended chains of them, the dashboard's Cartesian step). The robot XML has `<exec_tool_limits>`:
  `<speed>` (m/s) and `<turning_speed>` (rad/s), the most the tool travels and turns; 0 = no cap. A cap is a ceiling:
  where the joints cannot supply it, the move is slower. `<safety><max_tcp_velocity>` stays the ceiling for the whole
  machine and a cap above it is clamped with a warning. A move's `speed` in percent and the speed override work under
  the cap; a `duration` shorter than the capped move is refused (`DURATION_INFEASIBLE`). Joint moves are not capped. A
  single move with the `ruckig`, `trapezoid`, `quintic` or `s_curve` profile holds a cap exactly; a `toppra` move and
  blended chains hold it to within about 2 %. Read at the command executor's start; the offline dry run plans with
  the same values.
- `tcp_speed`, a new per-move setting on the moves along a Cartesian path: the most the tool travels during that
  move, in mm/s (`robot.move_linear(..., tcp_speed=50)`). It can lower the robot's cap for one move, never raise it,
  and like the cap it is a ceiling: the move is slower where `speed`, the 20 % of the Cartesian moves or a joint
  limit hold it lower. In a chain of blended moves each move keeps its own, and a corner takes the lower of the two
  it joins. On a joint move it has no effect, which the reply's note says. A robot older than this release refuses
  the setting as unknown (`BAD_OPTIONS`).
- A continuous Cartesian jog, as a command: `robot.jog_cartesian(axis, direction, speed, frame="base")` moves the
  tool's centre point along X, Y or Z in a straight line, or turns the tool about one of them in place, in the base
  frame or the tool's own frame, until `jog_stop()`. JOG mode, a homed arm and self-collision checking are needed.
  The robot checks the line ahead of the tool: it comes to rest by itself, with planned braking, at a joint limit,
  at the self-collision jog margin and where the arm could move the tool only at a crawl (near a singularity), and
  it slows down before a stretch where a joint would pass its speed limit. `speed` is a percent of the tool's top
  jog speed, the robot XML's new `<jog_tool_limits>`: `<speed>` (m/s) and `<turning_speed>` (rad/s), 250 mm/s and
  150 deg/s on PAR6, under the ceiling `<safety><max_tcp_velocity>`. A robot XML without the block has no Cartesian
  jog: the command is refused by name. It is stopped and kept alive as a joint jog is (`jog_stop()`, `jog_alive()`,
  the end of the connection).
- The dashboard's Cartesian buttons have a **Continuous / Step** switch. Continuous (the default): hold a button
  and the tool moves along that axis, let go and it stops; the card enters JOG mode by itself (from EXEC through
  IDLE), the speed is the Jog card's speed slider, shown in mm/s and deg/s, and when the tool comes to rest by
  itself the card says why (a joint limit with the joint's number, the arm too close to itself, near a
  singularity). The browser keeps the jog alive while the button is down, so a lost release or a lost connection
  stops the tool. Step: one press = one step, as before.

### Changed

- PAR6's tool is held to 250 mm/s and 150 deg/s on the moves along a Cartesian path (`robots/PAR6.xml`
  `<exec_tool_limits>`, see Added). At the 20 % these moves run at today the joints rarely supply that much, so most
  programs do not change; a move with a `duration` that needs the tool faster is now refused
  (`DURATION_INFEASIBLE`). The two values arrive with the update; write 0 for no cap.
- The speed filter the runtime ships with (`config/filters.xml`) is a plain `ema` 7 ms (was `dema` 16 ms, in 5.3.0
  only). At the end of a stop the `dema` filter read up to 2 deg/s in the wrong direction for about 60 ms, and the
  external torque estimate follows the direction of the speed: its false reading after a stop rose (J4 in a recorded
  run: 90 % of the contact warning's threshold, 72 % with the new filter, 71 % before 5.3.0). The filtered speed is now
  about 5 ms late on a ramp (14 ms before 5.3.0), and the filtered acceleration about 55 ms (50 in 5.3.0). At an
  update, a value that was changed on the box stays as it is.
- In freedrive a joint can be moved by hand at up to 2 x its speed limit before its drive brakes it (was 1.1 x: on
  PAR6, J3 was braked above 110 deg/s and J6 above 248 deg/s; now 200 and 450 deg/s). Each drive has one speed limit
  of its own for torque and PD modes (drive parameter 101), and the robot now sends it: the robot XML's
  `<drive_pd_speed_limit>` at every start, when freedrive ends and to a drive that comes back, and the new optional
  `<drive_freedrive_speed_limit>` while the arm is in freedrive. Each switch is read back: a drive that holds another
  value is sent it again and, after three tries, raises `GAINS_MISMATCH_WARNING` (the limit is no longer part of
  `DRIVE_SETTING_WARNING`). PD control keeps the 1.1 x limit, and a drive no longer needs the value saved in its
  flash. A robot XML without the new tag keeps one limit in every mode, as before. In freedrive the live `OVERSPEED`
  warning (1.2 x the speed limit, never a stop there) can now show before a drive brakes.

### Fixed

- Joint jogging with the S-curve ramp (the default): lowering the jog speed while a joint was moving made the joint
  move BACKWARDS for a moment (joint 1 at 180 deg/s lowered to 20 %: -18.5 deg/s), and a smaller reduction dipped
  under the new speed and came back. The speed now ramps down onto the new one, within the jog's acceleration and
  jerk, and the stop at a joint limit or at the self-collision margin stays where it was planned. The trapezoidal
  ramp was not affected. Found by simulation; not reported from an arm.
- The jog's ramp generator finding no plan can no longer raise an exception inside the control loop: that tick the
  joint is held where it is commanded, at rest, and the jog goes on. Not seen to happen.
- `api_tests/76_external_torque.py --push`: the report of the hand-push capture also counted the 5 seconds the
  recorder keeps from before the capture's start. The move to the start pose is in them, and the estimate's value at
  rest changes across that move, so the report gave "peaks" (0.49 Nm on J2, 3.2 N at the tool) with nothing pushing.
  It now looks at the push time only and lists every push it finds: when, how long, how many newtons, which way,
  each joint's torque, and how far the estimate is from its resting level afterwards. Pushes to and fro without a
  pause count as separate pushes. It also says how far the resting level itself moved between pushes (static
  friction keeps part of the last push). With no push it says so. The prompt names the force a push needs (5-10 N:
  a lighter one stays inside the joints' static friction).

## [5.3.0] - 2026-12-25

### Added

- `set_speed_override(percent)`: slows a running program without changing it. Every queued move, the one in progress
  included, follows the same path at 1 to 100 % of its planned speed (at 50 %: half the speed, a quarter of the
  acceleration, twice the time). A change acts at once: the arm slows down or speeds up along its path, within its EXEC
  acceleration and jerk. A queued `delay()` keeps its time; jogging, RTI / SOFT_RTI streaming, homing and the gripper
  are not slowed; `resume()` returns to the override, not to full speed. It is 100 % at every start of the control
  loop. Any client may lower it; raising it is for the client that holds control (any client while nobody holds it),
  otherwise `CONTROL_HELD`. `get_status()` shows `speed_override` and `exec_rate`. The dashboard has a SPEED chip on
  every tab (10 / 25 / 50 / 100 % and a slider); while a block program runs, the chip changes it through the program.
  `api_tests/85_speed_override.py` checks it on the arm or in the simulator.
- `api_tests/76_external_torque.py --low / --high`: one joint moves between two angles instead of ± its amplitude, to
  measure it near its top speed. With `--joints 5 --low -88 --high 83` J5 moves at up to about 340 deg/s (169 before).
  A run whose moves take longer than the 60 s capture now says so and fails: its last moves were not recorded.

### Changed

- PAR6's J5 friction is 0.120 Nm + 0.009 Nm·s/rad (was 0.104 + 0.041), measured on three arms up to 169 deg/s. The
  friction feedforward and the external torque estimate use it: at J5's top speed it now gives 0.19 Nm, before 0.42.
  Freedrive's friction compensation for J5 stays zero.
- The signal filters the runtime ships with (`config/filters.xml`), measured on recorded moves of every joint: speed
  `dema` 16 ms (was `butter2` 10.1 ms), acceleration `butter2` 32 ms (was `dema` 5.1 ms), jerk `ema2` 30 ms (was `ema`
  135.1 ms), torque `ema` 8 ms (was `ema` 100.1 ms), tool acceleration no filter (was `ema` 24.6 ms). The filtered
  speed no longer trails the real speed by 14 ms and the filtered torque no longer by 98 ms. The overspeed check, the
  external torque estimate and freedrive's friction compensation read the filtered speed. At an update, a value
  that was changed on the box stays as it is.
- The dashboard's Tune Filters tab, and the notes a save writes beside each filter in `config/filters.xml`, no longer
  say that acceleration needs no filter and that the tool's acceleration needs one of its own: with the measured
  filters above it is the other way round. The file's header now names the reason for each shipped value and how
  late the filtered acceleration (about 50 ms) and jerk (about 100 ms) are.

### Fixed

- EXEC `resume()` early in a move no longer ends its speed-up with a jerk far above the limit (up to 11.6 times it
  before), and a pause or resume whose braking the acceleration check had to trim no longer loses half of it. Stopping
  distances are unchanged (within 0.003 deg in 29 of 30 measured cases; one smooth stop ends 0.3 deg later instead of
  being cut short).
- The dashboard no longer keeps 12-14 MB of memory for every page load (a reload or a closed browser tab). A page with
  an upload button stayed in the web library's caches for good, so a browser reloading the page every half minute
  used up the robot computer's memory within hours; a closed page is now freed within about 30 s.

## [5.2.2] - 2026-12-23

### Fixed

- PD gains tab: a hold no longer sets the robot's joint swing check from stop to warn for every program. In PD control the
  safety monitor only warns about a swing by itself, so a hold behaves as before.
- Taking control by force (or from an idle holder) while a command of the old holder was still being carried out: its
  setting could come after the reset and stay in force for the new holder. The takeover now waits for that command, at
  most 1.5 s.
- Raw JSON clients: a command id used again after a stop or a disconnect had dropped its command. A late report of the
  dropped command completed the new one before it had run. `robotclient` never uses an id twice.
- Test scripts 66, 68, 69, 73 and 74: reading a saved recording back (`--reanalyse`) lost every binary telemetry packet
  that held a newline byte, a third to a half of the samples, so move durations and start delays came out wrong. A
  recording now reads back whole, one saved before this fix too: a run's `.npz` written by the old reader is built
  again from its `.raw`.

## [5.2.1] - 2026-12-20

### Fixed

- Dashboard, Plots tab: the charts stopped updating when **Y: Lock** was on together with an overlay that had nothing
  to draw — **CAN Sent** with a channel RTI does not command, or **Commanded** / **Target** on the Jerk, External
  Joint Torque or External Wrench charts, which have neither. Such samples are now left out of the locked range.
  **Snapshot** in joint or TCP units opened nothing; it now shows every chart of those units, named Jerk, External
  Torque and External Wrench (World / Tool).
- Safety monitor, overspeed and swing set to **stop**: a joint that had already been warned about (in freedrive, in PD
  mode, or while the check was on warn) was not stopped when the reaction became stop with the excursion still going
  on. Its warning now ends at that moment and the joint is judged again under stop (logged).
- **Clear Errors** while the arm was still braking after an error cleared the drives during the brake, and a fault that
  came before the brake ended was cleared with the old ones. The clear now waits for the brake to end and clears only
  the errors there were when it was asked for.
- **Enable** is refused while an encoder table is being written to a drive; the message says to enable once the write
  has ended.
- A `stop` whose argument the robot could not read (an object, or a number too big) was answered `BAD_ARGS` and the arm
  did NOT stop. Every stop now goes out; the answer is still `BAD_ARGS`.
- `rti_disconnect` left the joints in PD mode: gravity compensation could not be switched off, and PD could not be
  switched back to PID, until the next `rti_connect`. Unpairing now switches back to PID.
- A program's `subscribe_telemetry`: the robot's re-send of the reader's address could follow the reader leaving or a
  `set_telemetry_destination`, and the packets went on to a reader that had gone. The re-send is now checked again at
  the moment it goes out.
- Taking control just after another program gave it up: that program's end reset the motion settings after the new
  owner's first setting (its speed went back to 100 %). Control is now taken once that reset has finished.
- A queued command with the same id as one still queued or running (`7` and `"7"` count as the same) is refused
  (`REJECTED`, naming the id): the first one's completion removed the second's record, and if the program then
  disconnected, its remaining move was not stopped. `robotclient` gives every command an id of its own.
- Drive parameters tab, **Save to the XML**: parameters 15-17 are written as whole numbers, and a value that rounded
  to 0 was saved (15 / 16: RTI then refused to start; 17: 0 means no voltage limit). It is now refused. The saved file
  is checked as RTI checks it at start, and put back if that finds a new error, or if anything after the write fails
  (before, a failure to read the file back left the new value in it). Backups made in the same second no longer
  overwrite each other (system.xml's too).
- `robotclient`: a command sent while the program reconnected could be written to the NEW connection, and a status
  line the old connection read late replaced the new one's. Nothing of an old connection reaches the new one now.
- `robotclient`: `latest_status()`, `wait_status()` and `on_status_change` hand out deep copies; changing a list or a
  dict in one changed the client's own status. A command whose arguments JSON cannot hold raises `TypeError` as
  before, but no longer leaves a pending entry behind.
- `TelemetryClient` over TCP: after `close()` and `connect()` the first packet was made from a packet half read on the
  old connection. `close()` now drops it.
- Dashboard, Versions card: **Description package** says "not installed" when the models package is missing (it
  showed only "—").
- Dashboard, Network card: the name and address dialogs showed "wi-fi", "dns" and the typed address in lower case.
  The address dialog now names the Update card's real button, **Check online**.

## [5.2.0] - 2026-12-19

### Changed

- The robot models (URDFs and meshes) now come from the pip package `source-robotics-descriptions`, version 3.1.0,
  which `requirements.txt` and `requirements-lock.txt` pin. It is installed with the other packages, and a release
  bundle carries it as one of its wheels. The bundle no longer carries the folder `PAR6 Description`, so an update no
  longer installs it, and `scripts/get_description.py` is removed: nothing reads that folder any more. On a git
  checkout, run `.venv/bin/python -m pip install -r requirements.txt` after updating. When the package is missing, the
  system check and the Versions card say so, and `robot.get_versions()` reports the package's `path` as `None`. Only
  the dashboard's jaw view and the self-collision geometry tool read the models; the arm moves without them.

## [5.1.0] - 2026-12-18

### Added

- **Updates from the dashboard.** A release is now one file, a bundle (`.rcb`): the runtime's code, every Python
  package it needs as a ready-made wheel (126, at the versions in `requirements-lock.txt`) and the PAR6 description
  package. GitHub builds it for every release tag, signs it and attaches it to the release. Dashboard, System Info,
  **Update** card: **Check online** lists the releases on GitHub (no account needed) and **Download and prepare**
  fetches one, or a bundle is uploaded from the computer. A signed bundle is installed without asking; an unsigned one
  (a branch build, or anyone else's) only after **I trust this file**. The update is prepared while the robot runs
  (its own Python environment, a few minutes) and installed by **Restart to apply…**, which restarts the whole service
  and is refused while the arm is enabled. The first start of the new version is checked: when the dashboard does not
  answer or RTI does not accept its configuration, the box goes back to the version from before by itself. **Go back
  to the version from before…** does the same by hand. Each update writes a report and keeps the runtime folder from
  before (`RCB-Runtime_BACKUP`, next to the runtime folder).
- An update keeps what belongs to the box: calibration, recordings, programs, logs and notes are carried over. A
  settings file the box changed (an XML file of the release) is merged: the box's own values are written onto the new
  release's file, so the box keeps its changes and gets the release's new values everywhere else. The file from before
  is kept in the update's folder.
- **Save this box and restore a save.** Dashboard, System Info, **Save / restore this box** card: **Save this box**
  makes one file with what belongs to this box and not to the release (calibration, settings it changed, programs,
  measurements; not logs or caches), and **Download** takes it to the computer. After a new card, or on another box,
  the save is uploaded and put back by **Restart to restore…**: settings are merged onto the installed release's files
  as in an update, the start is checked, and **Undo the restore…** goes back. Only the data and settings folders
  (`temp_data`, `programs`, `config`, `robots`, `grippers`, `data_recipe`) are written, never code, and only on a box
  whose runtime came from a bundle (the card image or an update), not on a git checkout. A save first measures its
  size and refuses, writing nothing, when it would leave less than 500 MB free on the box's disk; the message names
  the largest folders.
- Dashboard, the login password: while the box still has the factory password (every card image starts with the same
  one, and SSH login with a password is on), every page shows a banner with **Change the password…**, and the **Login
  password** card on System Info changes it.
- Dashboard, System Info, **Network** card: the box's name on the network (`par6-xxxx.local`, **Change…**), its
  Ethernet address, automatic (the router's, or a 169.254.x.x address when no router answers) or a fixed one, and the
  box's own Wi-Fi hotspot (on and off, its name, password, address and the devices joined). A fixed address, or the
  way back to automatic, is tried first: it is undone by itself after 2 minutes unless **Keep** is pressed from the
  new address. Before a fixed address is tried, and at each start, the box asks whether another device answers on it;
  if one does at a start, the box uses an automatic address for that start and the card says so. On the card image the
  dashboard also answers on port 80: `http://par6-xxxx.local`, without `:8081`.
- Front panel: **Wi-Fi hotspot** on and off, and **Ethernet to auto**, the way back from a fixed address that cuts the
  box off its network. Both only on a box made from the card image.

### Changed

- The Python packages: `requirements-lock.txt` pins every package the robot box gets, also those `requirements.txt`
  does not name (126 in all). The bundle build, the card image and `scripts/install.sh` (on Linux aarch64 with Python
  3.11) install with it. `pinokin` is no longer installed: nothing imports it. How to upgrade a package is in the
  README, "Dependency Policy".
- The service's start script runs the updater's start step before the runtime starts: it installs a prepared update or
  a restore, or goes back, and does nothing when nothing is prepared. A git checkout gets the step with its first
  prepared update. The older way of staging an update (`RCB-Runtime_PENDING` with `ready_to_swap.txt`) still works.
- A runtime installed from a bundle has no `.git`: the version, branch and commit the dashboard shows come from its
  `RELEASE.json`.
- The bundle carries the PAR6 description package 3.0.0; an update installs it next to the runtime folder when the box
  has an older one, and keeps the old one in the update's folder.

### Fixed

- `tools/benchmark_rt_loop.py`: its reset of RTI's loop peaks never reached RTI, so the maximum times and overruns it
  reported were since RTI's start. The peaks are now reset at the start of each run, and the overruns are counted for
  the run alone.

## [5.0.0] - 2026-12-18

### Added

- PD control for programs and real-time streams. In PD control each joint is a spring with a damper: the arm gives way when
  it is pushed, and friction leaves each joint a little off its target. `set_exec_control_mode("pd")` sets it for queued
  moves and `rti_set_control_mode("pd")` for a position stream; both are PID as shipped, and go back to PID when control
  passes to another client (programs) or at the next `rti_connect()` (streams). `get_motion_settings()` has the programs'
  mode as `control_mode`, and the dashboard's status bar shows PD. Updating needs a full service restart.
- `set_joint_stiffness(joint, stiffness, damping)`: how stiff one joint is in PD control, in Nm/rad, from 0.1 to 2 times its
  default. The damping follows by itself when none is given. The default comes back when control passes on.
- In PD control the safety monitor does not judge `TRACKING` (a joint rests off its target there by design), and
  `JOINT_SWING` only warns (a soft joint shaken by hand looks like a swing). Every other check is the same as in PID.
- The first-run check finds a joint that is too tight (stage 5, "Joints too tight"): on the homed arm all joints turn a
  little together (5 to 22.5 deg on a PAR6) and back, twice, about 10 seconds. A joint whose friction is more than 1.5
  times the standard in the robot's XML file gets a warning with what to check: its belt, a cable, a bearing. How far each
  joint turns is the new optional `friction_deg` of `<first_run_move>` in the robot's XML file; a robot without it skips
  the step.
- Telemetry tag `m_pd`, also in every recording and capture: whether the drives were told to run PD control (1) or PID
  (0) in that tick, NaN while homing. The `record` recipe has it, and the Recordings tab plots it. Updating needs a
  full service restart.
- Dashboard, a **PD gains** tab: the arm holds where it stands like a spring, and each joint's stiffness (Nm/rad) and
  damping are slid while it is pushed by hand. It shows how far off its target each joint is and how it came back when it
  was last let go, ends the hold by itself when a joint buzzes or keeps swinging, and saves the gains to the robot XML.
  During a hold the robot's joint swing check (`JOINT_SWING`) only warns, because a joint shaken by hand would trip it.
- `tools/swing_report.py`: reads from a telemetry capture how each joint swings after a stop, or after a pushed joint is
  let go: how far past its rest, how often, at which frequency and with how much damping. For choosing PD gains; it only
  reads files.
- `write_encoder_table(drive, entries)`, `read_encoder_table(drive)` and `get_encoder_table()`, for joint drives with
  firmware 112. A drive's angle sensor is a little wrong within each turn of its motor, which makes the motor weaker and
  rougher at high current. The table corrects it: 128 numbers measured on the assembled arm. The robot writes the table,
  reads it back, has the drive take it and checks the table in force; only with the arm disabled. The drive keeps the
  table until its next power-off unless its config is saved. Drive parameters tab: parameters 102 (the table's state)
  and 103 (the overspeed error of firmware 112) are shown by name.
- Robot XML: `<setpoint_run_on_ms>` per joint, for joint drives with firmware 111 or later. Between two of the robot's
  commands (one every 4 ms) a drive's position setpoint stood still, a staircase that showed as a 250 Hz ripple in the
  motor current; with this value the drive lets the setpoint run on at the commanded speed, for at most that many ms. A
  drive forgets it at every power-off, so the robot sends it at every start and whenever a drive comes back, and the
  start-up drive check warns about a joint that does not hold it (`GAINS_MISMATCH_WARNING`). A PAR6's joints all have
  6 ms. A robot XML without the tag sends nothing; a drive with older firmware ignores it, which the log says.
- Robot XML: `<drive_anti_windup>`, `<drive_load_d_current>` and `<drive_encoder_table>` per joint, for joint drives with
  firmware 112: what each drive should have saved itself (its parameters 105, 104 and 102). The robot never writes them;
  the start-up drive check compares them, and a joint whose drive differs shows the new warning `DRIVE_SETTING_WARNING`
  (2118), with each value in RTI.log. So a new or replaced drive that was never set up is noticed. A robot XML without
  the tags checks nothing, and a drive with older firmware is named in the log and not judged.
- Dashboard, Drive parameters tab, and `write_drive_parameter()`: parameter 104 of a firmware 112 build, a d current
  that follows the load (in mA per A of the torque current, 0 to 500, 0 = off), is shown by name and can be written
  into a drive's working memory with the arm disabled. A drive without it ignores the write.
- Dashboard, Drive parameters tab, and `write_drive_parameter()`: parameter 105 of drive firmware 112, the speed loop's
  anti-windup (0 = off, 1 = on), is shown by name and can be written the same way. With it on, a joint that a hand
  pushed off its held position no longer swings past that position when let go.
- Dashboard, a temporary **J5 test** tab, for feeling by hand how well J5 holds. It switches the arm between a
  position hold and a zero-speed hold, writes J5's drive parameters 104 and 58 into the drive's working memory (never
  saved), switches three safety checks (OVERSPEED, OUT_OF_RANGE, JOINT_SWING) between stop and warn until RTI
  restarts, and counts the pushes in which J5 gave way. The tab will be removed again.
- Dashboard, a Safety tab. It lists every safety check with its reaction now (stop, warn or off). OVERSPEED,
  OUT_OF_RANGE, JOINT_SWING and COLLISION can be switched there until RTI restarts. For each joint it shows the value
  each check compares, its peak and the limit at which the check acts: speed, tracking error, external torque, the hold
  current's ripple, swing reversals and the command check. It also lists the latest safety lines from RTI.log, and,
  greyed out as text only, six stop checks that the robot does not have yet but that the limit tests used. RTI's
  safety monitor publishes these values in five new shared-memory arrays (`rti['safety_value']`, `['safety_limit']`,
  `['safety_peak']`, `['safety_mode']`, `['safety_peak_reset']`). Updating needs a full service restart, not only a
  restart of RTI.
- Dashboard, PID Config: the card "What else shapes Jn's loops" shows the drive settings of drive firmware 111 and 112
  as well. New rows: the setpoint run-on (94), the speed loop's anti-windup (105) and the d current that follows the
  load (104), each red when it differs from the robot XML, the current-sense zero in use (46), anti-cogging in PD and
  torque modes (95), the encoder table written by the host (102, red when its last write was refused or when the robot
  XML expects a table and the drive has none), and the fast-path switches (71, 72, 65). A new group, "The drive's own limits and trips", shows the overcurrent error (96),
  the speed limit in torque and PD modes (101) and the overspeed cut-off (103, red when not 0); its speeds are given
  in ticks/s and in deg/s at the joint. The "in force" row now decodes every status bit up to firmware 112. The group
  "Setpoint and integral (drive-only)" is now called "Setpoint and integral". Updating needs a dashboard restart.
- Dashboard, Mastering tab, Motor angle card: a **Table…** button per joint (drive firmware 112) measures how far the
  joint's encoder reads wrong within one motor turn and gives its drive a table that corrects it. With the motion the
  Calibrate button uses, it takes one to four records (about 2 minutes): when the first shows the table in force is
  good already (1° electrical rms or less) it stops there; otherwise it tries up to three new tables and keeps the best
  one, then asks to Save it to the drive or Discard it (which puts back the drive's own table). A new "Encoder table"
  column shows each joint's result, and the record is kept in `temp_data/encoder_table.json`. The motor angle's record
  is now placed on the motor's turn about 10 ms earlier, where it belongs; a calibration's result moves by less than
  0.1°. Updating needs a dashboard restart.
- **A joint that keeps swinging is stopped by the robot.** A joint commanded to stand still whose motor pushes at full current
  one way, the other way and back is a new error, `JOINT_SWING` (1210): the robot is disabled and every joint holds at zero
  speed, which ends the swing. A stop harder than a joint can brake, or a knock, can start one, most easily with a heavy
  payload. `<safety_monitor><joint_swing>` in system.xml: `stop` (as shipped), `warn` (`JOINT_SWING_WARNING`) or `off`.
- `set_safety_check(check, mode)`: three of the robot's checks — `"overspeed"`, `"joint_limit"` (a joint past its soft
  limit) and `"joint_swing"` — switched between `"stop"` and `"warn"` (a warning only), for a test that pushes a joint by
  hand while the robot holds it. A change lasts until the robot software restarts; `latest_status()["safety_checks"]`
  shows the reactions in force, and the activity log records each switch (`SAFETY_CHECK_CHANGED`, 9027).
- **Smooth stops, and a choice of two stop kinds.** `stop()`, `pause()`, IDLE during a move and RTI's controlled
  stops now brake with a ramp: the braking builds up and fades out again, so the arm and a held part get no jolt (a
  stop used to switch full braking on in one step). `stop(kind=...)` and `pause(kind=...)` take `"smooth"` (the normal
  stop) or `"quick"` (the shortest distance, still under control: full braking in about 30 ms); without a kind, the
  default in system.xml's new `<stop_kind>` (`smooth` as shipped). RTI's clean stop is smooth; a lost link or a
  refused stream stops quick. A stop is never refused: with an unknown kind the arm still stops (the default kind) and
  the command then answers `BAD_ARGS`. How each joint brakes is the robot XML's new `<stop_limits>` block
  (`<smooth_acceleration>`, `<smooth_jerk>`, `<quick_acceleration>`, `<quick_jerk>`); a robot XML without it brakes
  smooth at its `<exec_limits><stop_acceleration>` (else its acceleration ceiling) and `<exec_limits><jerk>`. PAR6's
  smooth stop ramps at a quarter of its move jerk (four times longer, gentler to watch); from full speed: J1 1.25 s /
  113° smooth, 0.34 s / 31° quick (it was 0.31 s / 28° with no ramp). The E-stop button and most errors stop the arm at
  once, as before; six errors brake first (below).
- **A stop between smooth and quick.** `stop(kind=...)` and `pause(kind=...)` also take a number from 0 to 100: a stop
  in between, in percent from smooth (`0`, the same as `"smooth"`) to quick (`100`, the same as `"quick"`). The time
  the braking takes to build up, and the braking, go evenly from the smooth stop's to the quick stop's, so the stopping
  time does too (a PAR6's J3 from full speed: 0.68 s smooth, about 0.50 s at `50`, 0.25 s quick). A stop already
  braking only gets quicker: a lower number is ignored. system.xml's `<stop_kind>` takes a percent too. EXEC mode only:
  RTI's stops stay smooth or quick. Robot software from before this answers a percent with `BAD_ARGS` (a stop still
  stops, with the default kind).
- **Errors where the arm still follows its command brake it under control before the hold.** The software E-stop
  (`SW_ESTOP`), the executor link lost (`EXEC_LINK_LOST`), a safety zone (`ZONE_VIOLATION`), a self-collision
  (`SELF_COLLISION`), a joint out of range (`OUT_OF_RANGE`) and the tool too fast (`TCP_OVERSPEED`) no longer stop a
  moving arm as hard as the drives can: the robot is disabled at once as before, but an arm moving in EXEC, RTI or
  SOFT_RTI first brakes to rest at the quick stop (EXEC along its path), a jog with its own stop; then the error state
  holds it. RTI.log says how long the brake took. Every other error holds at once, as before: the E-stop button, a
  collision (braking would push into the obstacle longer), a joint's overspeed, tracking, a joint swing, a command
  jump, a joint past its endstop, drive, CAN and gripper faults. An error of that kind during the brake, a mode change
  or 2 s end the brake at once; a Clear Errors sent during it waits until it ends.
- Dashboard, Mastering tab: **Motor angle**, for drives with firmware 111. A drive whose stored motor angle is off runs its
  motor weak and rough. The card shows which drives are calibrated and with which value; its Calibrate button measures
  one drive by moving its joint, corrects the value, and asks before the drive saves it. A drive that later holds another value
  than its calibration saved is a warning at start (`MOTOR_ANGLE_CHANGED_WARNING`).
- Dashboard, Drive parameters tab, and `write_drive_parameter()`: the settings of drive firmware 111 are shown by name, and four
  can be written: the motor angle offset (61), how long the setpoint runs on between commands (94), the overcurrent error (96)
  and the speed limit in torque and PD modes (101). A drive that the overcurrent error trips no longer holds its joint.
- **A program asks the robot for its UDP telemetry, and gets it for as long as it is connected.**
  `robot.subscribe_telemetry()` sends the packets (port 30003) to the asking program's own computer;
  `robot.unsubscribe_telemetry()`, a disconnect or a lost connection (noticed within about 11 s) sends them back to
  system.xml's destination, the robot itself as shipped. A restart of the real-time process does not end it. The
  address is the connection's own, never one the program names, so no other device gets a packet; no control of the
  robot is needed. The robot has one UDP destination, so one reader at a time: a second one is refused (`REJECTED`)
  and told who has the packets — it reads the recorder link instead (TCP port 30004).
  `TelemetryClient(robot_ip, transport="udp")` and `tools/show_packets.py --udp` ask by themselves when they
  connect and give the packets back when they close (`subscribe=False` only listens).
  `set_telemetry_destination()` by the client in control still sends them to any address, and ends a reader's
  subscription.
- For simulators: `robots/PAR6_actuators.json` holds each joint's actuator values in joint units — torque and speed
  limits, the drive's gains, the rotor's inertia at the joint, friction — generated from the robot XML by
  `tools/make_actuator_file.py` (run it again after changing gains, limits or friction; `--check` compares).
  `sim/actuator_model.py` models the drive's loops and the friction from that file. On a PC with MuJoCo,
  `tools/mujoco_arm.py` loads the description package's scene with those values (`check`), and replays a recording
  of `api_tests/66_tracking.py` in it, reporting per joint and per phase of the motion how far the simulated arm is
  from the measured one (`replay`, `sim/replay.py`). Nothing changes on the robot.
- Mastering tab, **Stop survey** (temporary, for deciding the joint limits): pick a joint and an end, push the joint
  by hand onto its mechanical stop and Read. The reading is kept per arm (`temp_data/stop_survey.json`) and shown
  against the soft and hard limits, for this arm and for every arm surveyed. While a joint with a mechanical stop is
  picked its freedrive wall is off; J6 has no stop and is read where its cable starts to pull. Nothing moves the arm.
  The section goes once the limits are decided.
- Named poses: `get_named_poses()` lists the joint angles the robot can be sent to by name, and
  `move_to_named_pose(name, **options)` moves there like `move_joints()`. A PAR6 has `standby` [0, −105, 165, 0, −40,
  180]° (where it waits and where homing ends), `park` [0, −134, 116, 0, −30, 180]° (where it rests switched off),
  `dh_reference` [0, −90, 180, 0, 0, 180]° and `master` [90, −90, 180, 0, 0, 180]° (its calibration screws). They come
  from the robot XML: a new `<poses>` block, `<park_pose>` and the joints' `<calibration_screw_rad>`; the validator
  warns about a pose outside the soft limits. The dashboard's top row has a **Go to** for them (it asks first and moves
  at 20 % of the joint speed limits).
- `start_drive_capture(drive, signals, divider, trigger, level, pretrigger, timeout)` and `get_drive_capture()`: one
  recording inside a drive at its control loop's rate (6250 Hz on a joint's drive, 1024 samples) of any three of its
  signals — currents and their setpoint, the voltages applied, speed, position error and more — started now or by a
  signal rising or falling through a level. The robot sets it up and reads it out paced between its status requests,
  so its control loop does not slow down (about 4 s to read back). It moves nothing and works in any mode; while it
  runs, that drive does not record its own faults.
- `api_tests/83_current_loop.py`: one joint's current loop measured on the arm, with the arm disabled — a step of
  d-axis current (no torque) recorded inside the drive at several loop bandwidths: rise time, overshoot, ringing, and
  the resistance, inductance and loop delay as the drive sees them.
- The **loop tuner**: a dashboard tab, and the same page on its own port (`tools/loop_tuner.py`, 8083), for tuning
  one joint's control loops on the arm while the robot software runs. It shows each gain as the robot's configuration
  has it and as the drive holds it, applies new values (a current-loop bandwidth in Hz is turned into both gains),
  puts the configuration's values back, and saves a tune to the robot's configuration. It plots a current step, an
  automatic sweep of current-loop bandwidths, and a recording of any three of a drive's signals during a jog or a
  move, with runs overlaid, and keeps every run in `temp_data/joint_tune/`. While a joint holds gains that are not
  the configuration's, its hold is watched in the motor current: if it starts to oscillate, the previous gains are
  put back at once. How to use it: `docs/loop_tuner.md`.
- The loop tuner's **speed test** (its Speed tab): the chosen joint jogs out at a share of its speed limit and back
  while its drive records its speed and the voltages it applies — where the voltage limit caps the joint's speed. It
  shows its plan (speed, ramps, distance) before asking to move, uses the robot's jog settings without changing them,
  and ends where it began; the motion guard stops the jog on a buzz. It can instead record the joint's speed, torque
  current and position error at about 1 kHz from the moment the jog reaches its cruise ("Record: ripple"), with the
  ripple's size and frequency, to tell a real vibration from a measuring artifact.
- The loop tuner's motion guard counts a buzz in motion from 200 mA above the joint's quiet hold (was 100 mA): fast
  wrist moves stopped every test at 104-161 mA, while every real oscillation seen so far was 300 mA or more. At rest
  the limit is unchanged.
- The loop tuner's **edge test** (its Edge tab): where a joint's speed loop starts to ring while the joint MOVES — a
  quiet hold does not show it. The joint jogs slowly out and back once per step while its speed gain goes up, until
  the torque current between 100 and 400 Hz has grown, the hold oscillates or the motion guard stops the jog; the
  gain it started with is then put back. It reports the gain at the edge and a gain with a margin (0.6-0.7 of it).
- The loop tuner's motion test reports its tracking error without the 4 ms setpoint staircase: a drive holds each
  position setpoint for 4 ms, so its own position error saws by speed x 4 ms while the joint moves, whatever the
  gains (up to half of what "track" read before). The numbers are now taken from the error averaged over one full
  cycle of that pattern; the raw ones are shown next to them.
- The loop tuner's ripple record samples every 5 control loops (1250 Hz, was 6: at 5 the setpoint pattern's harmonics
  fold onto one line instead of into the spectrum), starts as the joint passes half the speed asked (was 85 %: a joint
  its voltage limit caps below that gave no record) and marks such a joint as capped. It also reports the torque
  current between 100 and 400 Hz without the 250 Hz setpoint line.
- The loop tuner shows the kind of speed estimate a joint's drive uses and its setpoint filter. The kind is a row of
  the gains: Apply, Back to the XML's gains and Save treat it with them, in any state (the arm enabled too).
- Dashboard, PID Config tab: under Tune Joint, **What else shapes Jn's loops** shows, for the selected joint,
  everything besides the gains that shapes its drive's loops: the speed estimate's kind and Hz (with the delay it
  adds), the setpoint filter, the integral deadband and reset, the current loop's bandwidth, the commutation delay,
  the d-axis current, anti-cogging and the encoder table, Kt, the control interrupt's time, what the drive reports in
  force, and RTI's feedforward switches. Each value shows what the drive holds, what it should hold and what it does,
  with a red note when they disagree. It is read-only; "Read this drive" reads the drive again. Tune Joint can now
  set the speed estimate's kind and Hz too; they are sent only when changed.
- The loop tuner's **step tests** (`tools/loop_steps.py`): one control loop at a time. The speed test commands speeds
  only (no position loop) and records the joint's response to a small speed step at a chosen base speed; the position
  test commands a small position step with no speed feedforward. Either can sweep one gain over a list of values and
  stops at the first that rings, overshoots too far (a position sweep: and more than the value before) or that the
  motion guard stops; it then puts the gain back and
  suggests a value. They run in real-time mode with its rate limiter switched off for the test, from their own
  process.
- The loop tuner's motion and speed tests check the table first: the arm's lowest point (every link and the gripper,
  from their collision shapes) must stay 20 mm above the plane the arm's base stands on over the test's whole
  sweep, or the test goes the other way, or is refused, before anything moves; the Move dialog shows the result. A
  contact stops a test too: the moving joint's external torque over twice its `<collision_torque_nm>`. After a stop,
  the joint's gains go back at once and its voltage limit once it is at rest. Only the tuner's tests are checked:
  jogs and programs are not.
- The loop tuner's **motion test**: with the arm enabled and homed, the chosen joint moves a set distance and back
  (it asks first) while its drive records the position error, the torque current and the speed at the joint; the run
  shows the tracking error while moving, the error and the settling after each stop, and the torque current's noise,
  so tunes can be compared in motion.

### Changed

- **A normal stop takes longer and goes further.** `stop()` and `pause()` without a kind are now the smooth stop (Added,
  above): from full speed a PAR6's joint turns about two to four times as far as in a stop that brakes at full force at once,
  J1 113° in 1.25 s instead of 28° in 0.31 s. In a program the arm stays on its planned path while it brakes. Where the
  stopping distance matters, use `stop(kind="quick")`, or set `<stop_kind>` in `config/system.xml` to `quick`. The E-stop
  button stops the arm at once, as before.
- **Command protocol 5** (was 4), because of that changed default. A client and a robot of different protocol numbers
  refuse each other when they connect: update the robot and every PC that runs programs together, and use the
  `robotclient` that comes with the robot's runtime. A program that sends raw JSON declares `"protocol": 5`.
- **Drive firmware 112 or newer** is what this version supports (was 110), for the joints' drives and the grippers'. A
  drive on older firmware gets a warning in the log and on the Versions card, and the first-run check fails it; the robot
  still runs. Update the drives with the dashboard's Firmware tab.
- The start-up drive check also looks at each joint drive's own speed limit in torque and PD modes (drive parameter 101):
  above that speed the drive itself brakes the joint, in PD control and in freedrive, before the robot's overspeed check
  has to disable the arm. The robot XML's new `<drive_pd_speed_limit>` says what each drive must hold, in motor ticks/s
  (PAR6: 1.1 times each joint's speed limit: 57700, 112600, 90600, 88300, 88300, 112600 for J1 to J6). A drive with
  another value, or none, raises `J<n>:DRIVE_SETTING_WARNING` at every start, and the PID Config tab's "What else shapes
  a joint's loops" card marks it. The robot never writes the value: with the arm disabled, write it in the Drive
  parameters tab and save it to the drive.
- The Loop tuner says under its title that it is for experts: the arm comes tuned and needs no tuning in normal use.
- The oldest PAR6 description package this version works with is 3.0 (was 2.0), the first with the robot's own joint
  limits and named poses. The package is only needed for the dashboard's view of the gripper's jaws and for
  `tools/self_collision_capsules.py`, which refuses an older one. The robot's self-collision geometry does not change:
  the package's meshes and joint frames are the same.
- `scripts/install.sh` downloads the PAR6 description package in the version this runtime is made for (3.0.0), checks its
  checksum and puts it next to the repo folder; without internet it warns and goes on. `scripts/check_system.py` warns
  when the package is missing or too old. On an existing robot, run `.venv/bin/python scripts/get_description.py` once.
- Jogs in PD control (`set_jog_control_mode("pd")`) always have the friction feedforward: the robot adds the torque each
  joint's friction takes, which PD cannot overcome by itself. Measured on PAR6 in slow jogs, J1 to J4 and J6 lag 4 to 10
  times less. `set_friction_ff()` and `<dynamics_feedforward><friction>` in `config/system.xml` now switch it in PID
  control only, off as before. Updating needs a full service restart.
- PAR6's PD gains (`<KP>`, `<KD>` in the robot XML), used by PD control only: 12 / 80 / 60 / 5 / 5 / 5 Nm/rad on J1 to J6
  with the damping to go with it. The old ones let the arm sag several degrees behind. Position control is unchanged.
- `set_jog_control_mode("pd")` is refused (`RTI_REFUSED`) while gravity compensation is off, and `set_gravity_comp(False)`
  while jogs, programs or a PC's position stream are set to PD: PD control has no integral term, so without gravity compensation the arm sagged by degrees.
  The dashboard's PID / PD switch says so and stays on PID.
- **A PAR6's friction model is now one standard for every arm**: the median of three arms measured on drive firmware
  112 (`api_tests/77` in its thorough mode, each joint at 2-40 deg/s in several poses). At each speed the middle arm's
  friction counts, so one arm with a stiff joint does not move everyone's value. The gravity-model margin is the
  largest of the three arms. Robot XML, per joint: `<friction_coulomb_nm>` 0.202 / 0.547 / 0.591 / 0.120 / 0.104 /
  0.081 Nm, `<friction_viscous_nm_s>` 0.081 / 0.618 / 0.442 / 0.010 / 0.041 / 0.040, J2's `<friction_load_per_nm>`
  0.029, `<gravity_error_nm>` 0.074 / 0.200 / 0.457 / 0.154 / 0.130 / 0.106 (were one arm's values from 2026-10-17).
  J4 and J6 do not use the median line: they move far faster than the friction runs measure (40 deg/s), and J4's
  friction hardly grows with speed. Their values come from the three arms' fast moves (`api_tests/76`) and, for J4, jogs
  at full speed. The model feeds the
  external-torque estimate (contact and collision detection) and freedrive's friction compensation; the friction
  feedforward stays off in PID control. `robots/PAR6_actuators.json` is regenerated from it.
- **A PAR6's contact and collision thresholds are now one set for every arm**: the worst of three arms measured with
  `api_tests/76` (each joint moving alone, nothing touching the arm), with the friction standard above. Robot XML
  `<contact_torque_nm>` 0.78 / 1.81 / 2.55 / 0.38 / 0.64 / 0.35 Nm and `<collision_torque_nm>` 1.18 / 3.19 / 3.83 /
  0.57 / 0.96 / 0.52 (were one arm's 0.60 / 2.97 / 1.49 / 0.49 / 0.30 / 0.34 and 0.90 / 4.47 / 2.23 / 0.74 / 0.44 /
  0.51). J1, J3 and J5 need more because one arm's joint has more friction than the standard, so a contact there must
  be firmer to be reported; J2 and J4 report smaller contacts than before. Both checks still only warn as shipped.
- A PAR6's J1, J2 and J3 show the tracking warning (`TRACKING_WARNING`, a joint behind its planned path in EXEC) from 2°
  (was a provisional 5°): in the limit tests they were at most 0.8° behind at full speed. J4 (3°), J5 (2.5°)
  and J6 (2°) are unchanged. It stays a warning.
- The motor driver library `Spectral_BLDC` is pinned at 1.24 (was 1.22), the version released with drive firmware 112:
  it knows parameters 102-105 and the encoder table written by a computer by name. Nothing else changes, and it needs
  no other package. Update an existing robot with `pip install -r requirements.txt` in its `.venv`.
- **A PAR6's speed and acceleration limits are now measured values.** Each joint has one top speed and one acceleration,
  confirmed with a 0.5 kg payload in the joint's worst pose; queued moves, RTI streaming and jogging all use them (a
  program asks for less with `speed` / `accel`). Queued moves:

  | | J1 | J2 | J3 | J4 | J5 | J6 |
  |---|---|---|---|---|---|---|
  | Top speed, deg/s (was) | 180 (275) | 90 (69) | 100 (97) | 441 (441) | 441 (441) | 225 (178) |
  | Acceleration, rad/s² (was) | 8 (9.6) | 6 (3.0) | 8 (3.4) | 20 (15.4) | 15 (15.4) | 45 (6.2) |
  | Jerk, rad/s³ (was) | 32 (28.8) | 40 (9.0) | 60 (10.2) | 200 (46.2) | 150 (46.2) | 450 (18.6) |

  RTI streaming has the same top speeds and accelerations (its accelerations were 2-5 times higher, values never
  tested). A Stop brakes each joint as hard as its moves, J1 at 10 rad/s² (how it ramps: the smooth stops, Added). A jog
  at 100 % runs at these top speeds (J1 at 180 deg/s, was 275). J4's and J5's current limit is 2.5 A (was 2.1). Each
  drive's own speed cap is now 25 % above its joint's top speed (it was at the top speed for J2-J6, so J4 could not run
  its full speed). The joints' loop gains are the ones tuned with the payload. The overspeed warning comes at 1.2 times
  the new top speeds, so moving the arm fast by hand warns sooner (J3 at 120 deg/s). The rated payload is now
  0.5 kg (was 0.4): `set_payload` accepts up to 0.5 kg on a PAR6.
- **The robot's UDP telemetry no longer goes to every device on the network.** As shipped (`config/system.xml`
  `<telemetry destination="127.0.0.1"/>`), and for a system.xml that names no destination or an unreadable one, the
  packets stay on the robot (was: broadcast to `255.255.255.255`). Broadcast, one packet a tick (250 a second, 424
  bytes since the binary packets of 4.0.0, about 230 before), made a Wi-Fi router fill its 2.4 GHz channel: the
  devices on that network lost their connection for as long as the robot was plugged in. A program on a PC that reads
  the UDP telemetry with a socket of its own (an api_test run from a PC) now calls `robot.subscribe_telemetry()`
  first (see Added), or system.xml names that PC; `TelemetryClient(transport="udp")` and
  `tools/show_packets.py --udp` ask by themselves. Programs on the robot, the recorder link (TCP port 30004) and
  the packets of an RTI or SOFT_RTI stream are unchanged.
  `"broadcast"` stays a value you can choose, for a wired network with no Wi-Fi on it; the robot's log then warns
  (RTI.log at the start, high_level.log at `set_telemetry_destination`), as it does for a subnet's own broadcast
  address and for a multicast group.
- PAR6's homing ends at the standby pose [0, −105, 165, 0, −40, 180]° (was [90, −126.05, 140.6, 0, −28.6, 180]°). J1
  turns about 168° from its homing endstop at the end, over 3 s, so homing takes about 1 s longer.
- PAR6's park pose is [0, −134, 116, 0, −30, 180]° (was [0, −90, 180, 0, 0, 180]°, now `dh_reference`): folded just
  inside J2's and J3's soft limits, so with the motors off J2 and J3 settle onto their stops. The dashboard's "Move to
  park pose" before flashing goes there.
- The api_tests' start pose is the standby pose [0, −105, 165, 0, −40, 180]° (was [90, −105, 165, 0, −30, 180]°).

- PAR6's joint limits, measured on three arms with the stop survey. Soft limits (degrees): J1 −163 / 164
  (was ±164.14), J2 −136 / −8 (−139.84 / −6.43), J3 114 / 376 (114.09 / 376.02), J4 −150 / 145 (−149.81 / 146.38),
  J5 −96 / 91 (−99.12 / 91.67), J6 −10 / 370 (−48.70 / 409.09). The hard limits are the measured mechanical stops
  (J3 + and J5 unchanged, J6 5° beyond its soft range). A move, jog or stream to a pose outside the new soft limits is
  refused (`JOINT_LIMIT`), and a joint left outside them can only move back in.
- `set_pid_gains()`: a changed `KPIQ` or `KIIQ` now goes to both of the drive's current loops (the torque current's
  and the d-axis one). Before, only the torque current's loop got it; the other ran on the gains saved in the drive.
- The drive's speed estimate is now part of a joint's tune: a new `<speed_estimate_hz>` per joint in the robot XML
  (the bandwidth of the speed the drive's velocity loop works on, 10-312 Hz; without it the drive keeps its own, as
  before). The robot sends it at every start and after a drive reconnects, BEFORE the gains, and sends the current
  gains to both current loops then too. `set_pid_gains()` takes it as `speed_est`, sent with the gains in the same
  command; `save_drive_parameter_to_xml()` saves it (parameter 51); `write_drive_parameter()` no longer writes a
  joint's (the gripper's still). The start-up drive check reports a joint that does not hold it and sends it again.
- The KIND of speed estimate is part of a joint's tune too: a new `<speed_estimate_kind>` per joint in the robot XML
  (0 an average of the last 20 control cycles, 1 a smooth tracking loop that lags a little, 2 the tracking loop
  without lag, what every drive starts with; without the tag the drive keeps its own). It is sent with
  `<speed_estimate_hz>`, wherever that goes, in an order that never makes the estimate lag more in between.
  `set_pid_gains()` takes it as `speed_est_kind`, also with the arm enabled (the drive switches without a jump);
  `save_drive_parameter_to_xml()` saves it (parameter 50); `write_drive_parameter()` no longer writes a joint's. The
  simulator's drive model runs each joint on its own kind; the actuator file (`robots/<robot>_actuators.json`) has a
  new, optional `speed_estimate_kind` (a file without it reads as before).
- **A PAR6's loop gains and voltage limits as this version ships them** (robot XML, per joint; in brackets the value
  of 4.2.0 where it changed):

  | | J1 | J2 | J3 | J4 | J5 | J6 |
  |---|---|---|---|---|---|---|
  | Position gain `KPP` | 116.4 (88) | 100 | 113 | 94 | 35 (94) | 100 (75) |
  | Speed gain `KPV` | 0.10 (0.078) | 0.018 (0.025) | 0.020 (0.025) | 0.04 | 0.05 (0.04) | 0.024 (0.016) |
  | Speed integral gain `KIV` | 0.000154 (0.00012) | 0.00048 (0.00044) | 0.00035 (0.00044) | 0.00015 (0.0005) | 0.00008 (0.0005) | 0.00045 (0.0003) |
  | Current gain `KPIQ` | 1.5 | 3.93305 (1.45) | 3.93305 (1.45) | 2.5343 (1.2) | 2.5343 (1.2) | 3.01749 (2.2) |
  | Current integral gain `KIIQ` | 0.1 | 0.32169 (0.12) | 0.32169 (0.12) | 0.16588 (0.1) | 0.16588 (0.1) | 0.37196 (0.3) |
  | Voltage limit, V | 20 (6) | 22 (6) | 22 (6) | 20 (6) | 20 (6) | 18 (6) |
  | Speed estimate, Hz | 30 (kind 2) | 100 (kind 2) | 140 (kind 2) | 100 (kind 1) | 50 (kind 1) | 60 (kind 2) |

  The speed estimate's tags are new (in 4.2.0 each drive kept its own estimate). The entries below describe the
  tuning steps that led here, the newest first. Where a number in them differs from this table, the table is what
  the robot XML holds.
- PAR6's voltage limits (the most voltage a joint's drive applies to its motor): J1 20 V, J2 and J3 22 V, J6 18 V
  (was 6 V on every joint); J4 and J5 stay at 6 V. Measured on the arm without a payload: at 6 V J1 reached only about
  55 % of its speed limit, and J2 and J3 sat at the limit lifting at half of theirs. Now J1, J3 and J6 run their whole
  speed limit (96-98 % of it) and J2 three quarters of it (the most measured so far) without reaching the voltage
  limit. The tracking in short moves and the hold at rest are unchanged.
- PAR6's J4: voltage limit 20 V (was 6 V) and speed-loop integral gain KIV 0.00015 (was 0.0005). With the old gain the
  joint's speed loop lost most of its damping at speed and J4 oscillated at about 20 Hz at 75 % of its speed limit;
  now it runs at 75 % and 97 % of its speed limit without oscillating. Its current loop is now about 150 Hz
  (KPIQ 2.5343, KIIQ 0.16588; was 1.2 / 0.1, about 71 Hz), like J5's: a better damped speed loop.
- PAR6's J5: voltage limit 20 V (was 6 V), current loop about 150 Hz (KPIQ 2.5343, KIIQ 0.16588; was 1.2 / 0.1, about
  71 Hz), speed-loop integral gain KIV 0.00015 (was 0.0005), position gain KPP 59 (was 94) and the smooth speed
  estimate at 100 Hz (`<speed_estimate_kind>` 1; was the drive's own, without lag, at 60 Hz); KPV stays 0.04. With the
  old settings J5 buzzed at about 300 Hz at 75 % of its speed limit and the motion guard stopped it; the smooth
  estimate keeps the speed loop off that frequency. Now it runs at 75 % and 90 % without buzzing, small position steps
  overshoot about 2 % and settle at once.
- PAR6's J6: current loop about 100 Hz (KPIQ 3.01749, KIIQ 0.37196; was 2.2 / 0.3, about 73 Hz), speed-loop gains
  KPV 0.024 / KIV 0.00045 (was 0.016 / 0.0003), position gain KPP 100 (was 75) and the drive's own speed estimate at
  40 Hz (was 60 Hz). It follows short moves 2-3 times more closely and stops a move better; with these gains the 40 Hz
  estimate makes the motor current 15-35 % quieter than 60 Hz. Faster current loops (150, 250, 500 Hz) made J6 ring
  near the robot's 250 Hz setpoint rate.
- PAR6's J3: current loop about 150 Hz (KPIQ 2.94979, KIIQ 0.24127; was 1.45 / 0.12, about 74 Hz) and the drive's own
  speed estimate at 40 Hz (was 60 Hz); its speed and position gains are unchanged. Its speed loop responds faster,
  and at speed the motor current is about 10 % quieter and the speed ripple about 25 % smaller than with the 60 Hz
  estimate. Tracking and settling are unchanged.
- PAR6's J1: the drive's own speed estimate at 30 Hz (was 60 Hz), speed-loop gains KPV 0.135 / KIV 0.000208 (was
  0.078 / 0.00012) and position gain KPP 116.4 (was 88); its current loop stays at about 76 Hz. The 30 Hz estimate
  keeps the motor's ringing against its belt out of the speed loop, so the speed gain could rise by about 70 % with
  the same margin. J1 follows short moves about 40 % more closely, and with the arm stretched out it settles at once
  after a move (it took 0.4-0.7 s). At 75-90 % of its speed limit the motor current at the robot's 250 Hz setpoint
  rate is about 3-4 times higher (about 100-125 mA).
- PAR6's J2: current loop about 150 Hz (KPIQ 2.94979, KIIQ 0.24127; was 1.45 / 0.12, about 74 Hz), the drive's own
  speed estimate at 40 Hz (was 60 Hz) and speed-loop integral gain KIV 0.00066 (was 0.00044); KPV 0.025 and KPP 100
  are unchanged. These are J3's motor and current loop. Its speed loop responds 2-5 times faster and overshoots less
  in small speed steps (at most about 13-16 % instead of 22-29 %), and it stops moves a little closer. Tracking and
  settling are unchanged. At 75-90 % of its speed limit the motor current at the robot's 250 Hz setpoint rate is
  about 1.5 times higher (about 60-70 mA).
- PAR6: every joint states the drive's own 60 Hz speed estimate; the gains are unchanged. (A 500 Hz current loop on
  J4 / J5 with a 40 Hz estimate tracked short moves 12-21 % better but let the speed oscillate in fast jogs; it waits
  for the speed loops to be tuned across the whole speed range.)
- The loop tuner: the speed estimate and its kind are rows of the gains (Apply, Back to the XML's gains and Save treat
  them with the others, in any state); the separate "Write to the drive" and "Set kind + Hz" buttons are gone.
- `OVERSPEED` now **stops** the robot where it drives the arm (moves, jogs, streams) and stays a warning in freedrive
  and after an error (`config/system.xml`: `<overspeed>stop</overspeed>` and the new
  `<overspeed_freedrive>warn</overspeed_freedrive>`). Before, it only warned in every mode. Almost every
  overspeed warning so far was a joint moved fast by hand in freedrive; with higher voltage limits a joint in
  PD or torque control has no other speed bound. A system.xml without `<overspeed_freedrive>` uses
  `<overspeed>` for both, as before.

### Fixed

- A robot sound stopped in the middle of a note (a Stop, a Disable, an error, or a move beginning) left that note
  sounding until the next sound; on the `q` axis the note is also a small torque. Now it stops at once.
- A drive that comes back after a disconnect (its power, its CAN cable) is now checked to hold its settings. The robot
  sent them again before too, but part of them could get lost unnoticed: after the drives' power was switched off and
  on, two joints of a PAR6 ran on old PD gains. Now every gain, limit and the drive's watchdog time are read back, a
  drive that holds another value is sent everything again, and one that is still wrong after three tries gets the
  warning `GAINS_MISMATCH_WARNING`. Takes about 1 s for all drives, 2 s more for each try. Updating needs a full
  service restart.
- Logging out of the Pi no longer deletes the running robot's shared memory. By default Ubuntu deletes a user's shared
  memory when that user's last login session (SSH, VS Code) ends, and the robot software runs as that user. It kept
  working, but the dashboard said that the recorder was not responding, and a program restarted alone (for example with
  "Restart the runtime…") then got new, empty memory that the other programs did not see. `scripts/setup_system.sh` now
  turns this off (`RemoveIPC=no` for systemd-logind) and its `--check` reports it. On an existing robot, run
  `sudo bash scripts/setup_system.sh` once, then restart the service with the arm parked.
- The start-up drive check (about 12 s after the robot software starts) no longer skips the drives' gains when a
  homing is started before it: it checks every value except the current limit, which the homing changes on purpose.
  Before, Home pressed in the first 12 s left the gains unchecked until the next start.
- Queued moves (EXEC): the first move after EXEC mode was entered could start with a jolt. If the arm was still moving
  at the moment the mode was entered (settling right after an enable, sagging under a payload that was not declared
  yet, or moved by hand), the first tick of the next move, however much later it came, carried a wrong inertia
  feedforward for one tick (seen on a PAR6's J5 lifting 0.5 kg: -7197 mA asked, clamped to its 2500 mA limit, a
  0.2-0.3 deg kick). The same jolt could come on the first move after a path that ran dry while the arm was moving
  (its next part did not arrive in time, so the arm held where it was). Both are fixed: a move's first tick after
  the arm was holding no longer takes its acceleration from what was commanded before the hold.
- Dashboard, Mastering tab, Motor angle: a joint whose speed record swings a lot sample to sample (seen on a PAR6's J6:
  between half and one and a half times its speed, about 200 times a second) was refused with "the joint never ran at a
  steady speed" although it had. The cruise speed is now taken from the smoothed speed.
- Jogging: a held jog could slow down by itself (seen on the arm: J4 from 90 to 58 deg/s over two seconds). The jog's
  planner, asked for a new plan at the moment the joint was about to reach exactly its jog speed, sometimes planned one
  long gentle stop instead of holding the speed. Where a jog stops did not change.
- Dashboard, PID Config tab, Tune Joint: the voltage limit field's maximum was a fixed 12000 mV, so touching a joint
  tuned at 18-22 V cut its limit to 12000 on Apply. The three limit fields' maximum is now the selected joint's robot
  XML value. The joint list no longer offers the gripper: the robot refuses the gripper's drive for this command, so
  Apply always failed there (the gripper's gains are set in the Drive parameters tab).
- `set_pid_gains()` now refuses (`BAD_ARGS`) a `vlim` above the joint's voltage limit in the robot's configuration,
  and 0 (the supply voltage) where that limit is not 0. Only the current and speed limits were checked before, so a
  program could set any voltage. A joint whose configuration says 0 takes any value, as before.
- `set_pid_gains()`'s reference showed PAR6's J1 values from before its re-tune; it shows today's.
- PAR6's J4 homing: J4 now presses into its endstop at its homing current for 1 s and reads its home position during
  that push, as J5 does. With J4's new speed-loop gains its slow second approach could stop before the full homing
  current, and its home position then landed up to 0.18 deg short, a little differently each homing. Homing takes
  about 1 s longer.
- SOFT_RTI at a soft limit: with the pacing off (`rti_set_min_duration(0)`), the robot's motion between your targets
  could run on past the point where the joint could still stop before the limit, and the limit then stopped it at up
  to 2.6 times the joint's acceleration limit (simulated, 50 and 20 Hz; whether it happened depended on where the limit
  fell between two packets). The joint now brakes itself before the limit within its acceleration and jerk limits. A
  stream that brakes to rest inside the limits is no longer refused with `RTI_POSITION_LIMIT` because the robot's own
  motion was already braking.

## [4.2.0] - 2026-11-29

### Added

- Mastering J6 with a gripper fitted. The gripper XML says how J6 is pinned with that tool (new optional
  `<arm_joint_mastering>`): by the gripper's flat face pressed onto the arm surface J5 homes against, J6 then at
  180° (every MSG gripper), or by J6's calibration screw through the tool (the Flange, the vacuum and the pneumatic
  gripper). The SSG48 has no J6 mastering yet: the Mastering tab says so. While J6 is ticked for a face reading, the
  tab keeps J5's freedrive wall off, so J5 goes onto that surface without pushing back, and a face reading is
  recorded only with J5 on its homing surface (within 2°). The tab unticks J6 after its Save, and after 5 minutes
  without a reading, so the wall comes back and the dashboard stops holding control.
- `suspend_joint_wall(joint)`: switches one joint's freedrive wall off for 5 s, renewed by calling it again; back on
  by itself on any mode change, or with `suspend_joint_wall(0)`. Gravity compensation stays on; the soft-limit
  warning and the endstop check stay. New status field `joint_wall_suspended`.
- Mastering tab, **Home offsets in use**: every joint's home offset on this arm, whether it is yours (saved or typed)
  or the configuration's default, its difference to the default, and when it was saved. **Edit…** types a value (at
  most 3° from the default); **Default…** goes back to the configuration's value. A saved value that is now more
  than 3° from a changed default is not used by homing: the tab shows the default as the value in use and says so.
- `apply_mastering()`: applies the connected arm's saved home offsets at once, in IDLE, without homing: each joint
  whose offset changes keeps the spot where it homed and its angle shifts by the difference (at most 6°: every value
  lies within 3° of the default); it must be homed and still. The Mastering tab calls it after Save, Edit and
  Default; outside IDLE a new value is used from the next homing, as before.

### Changed

- Mastering: Save stores each joint's latest reading, and reading a joint again replaces its earlier reading. Before,
  Save stored the mean of every reading since the joint's last save, which could include readings from an earlier
  session. A joint with play in its screw hole is now held in the middle of the play while it is read.
- Mastering tab in two parts, Home offsets in use and Master a joint. Only readings from the arm's current homing are
  shown and saved; the live error is shown only within 5° of where the joint is pinned.
- Mastering with a gripper fitted: master J6 before J5. Homing turns J6 to its angle and then J5 homes against the
  gripper, so a new J6 value moves the spot where J5 stops (0.6° for a 2.75° J6 correction on one arm). Save J6,
  home, then master J5. The Mastering tab says so and reminds after J6's value changes.

### Fixed

- PAR6 J1's homing failed when J1 started more than 150° from its endstop (below about +20°): its search may now turn
  its whole range (`<homing_max_travel_deg>` 345°, `<homing_timeout_s>` 26 s). J1 has endstops at both ends.

## [4.1.0] - 2026-11-28

### Added

- Mastering: each arm keeps its own home offsets, measured against PAR6's calibration screws. The dashboard's new
  Mastering tab names the connected arm (by its drives' board ids), shows each joint's reading minus its screw angle
  live, and Reads the ticked joints (1 s average, each joint still) on a homed arm, keeping every reading with the
  homing it came from. Save stores the mean of a joint's readings since its last save as this arm's home offset; a
  value more than 3° from the robot / gripper XML's is refused (the wrong screw hole, a skipped belt tooth). J1-J4
  are the arm's own; J5 and J6 are kept per tool. Every homing then sets each joint's reference with this arm's
  saved value (the RTI log's "reference set" line says so) and publishes the offsets it used (shared memory
  `rti['home_offset_used']`). Saved values live in `temp_data/mastering.json`; an arm with none, or drives that
  report no board id, homes with the XML's values as before.
- Restart the runtime from the dashboard: "Restart the runtime…" in System Info (card "Runtime") and in the Firmware
  tab, and a banner above the tabs when the drives connected now are not the ones RTI started with ("a different arm
  is connected": RTI reads each drive's torque constant and runs its start-up checks only at start). The supervisor
  restarts RTI as its OLED menu does — refused while the arm is enabled; homing is cleared. Connecting another arm is
  now: park, unplug, plug, Restart from the banner, clear errors, enable, home. New shared memory
  `rti['start_board_id']`.

### Fixed

- A second arm connected to a controller that already knows an arm no longer fails its second homing: while the
  arm its drives' board ids name is still being learned (its first three homings), the joints are no longer
  compared one by one with the other, known arm as they home ("it homed where no known arm's J3 homes"); the end of
  the homing judges it against its own spots, as for a new arm. "Learn a new arm on the next homing" is no longer
  needed for it.
- A drive whose board-id request was lost (the CAN queue fills while no arm is connected, and a reconnect asks only
  once) is asked again every 2 seconds while it answers, so the arm is still recognised — for the arm check, its
  mastering values and the dashboard's banner — without a restart. A reconnected gripper now reports its own board id
  (it kept the previous gripper's).

## [4.0.1] - 2026-11-28

### Fixed

- `lerobot_robot_par6`: disconnecting brakes the arm. It ended the stream with `rti_disconnect` alone, which switches
  to IDLE without braking, so an arm still moving when a LeRobot program ended coasted in freedrive until friction
  stopped it. It now releases the stream first (the robot brakes the arm to rest within its real-time limits and holds
  it) and ends the stream 0.5 s later.
- `lerobot_robot_par6`: each target's step is sized with the time the target is sent at. A send delayed at the
  plugin's lock counted the delay as travel time, so two targets a fraction of a millisecond apart could be a whole
  capped step apart.
- Texts the reference shows: `set_recipe()` names the `record` recipe and where the telemetry goes (it is not always
  broadcast); `connect()`'s example shows the protocol numbers of today; the telemetry tag `g_p` is the gripper's
  position from 0 (open) to 255 (closed), not metres.

## [4.0.0] - 2026-11-27

### Added

- The camera server (`camera_server.py`, started by the supervisor): the gripper's USB camera relayed over the
  network as the camera sends it (MJPEG, never re-encoded on the robot), on one HTTP port, 30050. `/frames` carries
  every frame with a 60-byte header (camera protocol 1, `communication/camera_protocol.py`): the frame's time on the
  robot's clock and RTI's loop tick at that moment. `/stream` is the full-rate MJPEG stream, `/preview` a reduced-rate
  one, `/snapshot.jpg` the latest frame, `/` a page. A client that falls behind skips frames instead of queueing them. The camera is found by
  the USB id the active gripper's XML declares (every MSG variant now has `<camera usb_id="0bda:5844" .../>`), and it
  is opened again by itself after an unplug.
- `config/system.xml` `<camera .../>`: on / off, which camera, the mode, the preview rate and the camera's own
  controls. The default turns the camera's dynamic frame rate off (it fell to 16.6 fps in the dark).
- The dashboard's **Camera** tab: the live preview (straight from the camera server, only while the tab is shown),
  the server's status, the settings and every control the camera reports.
- The camera protocol's number in `get_versions()` / the status's `protocols` (`"camera": 1`) and in
  `robotclient.version`.
- Frame times from the camera's own clock: the camera server reads the camera's UVC metadata with the video and turns
  each frame's own timestamp (PTS) into the robot's clock (`utility/uvc_clock.py`). A frame's `exposure_time` then has
  flag 1 set: consecutive frames come out 33.3295 ms apart within about 2 us, where the driver's timestamps came in
  4 ms steps and 1.2 to 5.1 ms late. RTI's tick is taken at that time, between the two rows of RTI's trace around
  it (the server reads the trace as each frame arrives). The header's `pts` field carries the raw value.
  Without metadata (another camera) or in the first ~0.2 s after an open, the driver's timestamp is used as before. The
  Camera tab and the status (`clock`) say which one the frames carry.
- `robotclient.CameraClient` and `CameraFrame`: the camera's frames on a PC, each with its time and RTI tick, in order
  (for recording) or only the newest (`latest_only=True`, for a controller). Standard library only; `connect()`
  checks the camera protocol (`VersionMismatch`).
- True timing for the camera. A calibrated frame's time is its image's moment, the middle of the exposure of the
  image's centre row, as the LED check measures it under automatic exposure:
  `api_tests/81_camera_led_timing.py --apply FOLDER` writes an `--auto` run's moment into the gripper XMLs of that
  camera (`<camera timing_auto_us>`). The camera server moves each frame's time by it and sets the header's
  calibrated flag, only for that gripper's own camera, in the calibrated mode, and when the camera's controls say
  whether the exposure is automatic or fixed; the status and the Camera tab say whether the times are calibrated, or
  why not. Measured on the MSG camera in room light: a 30.05 ms exposure, the moment +0.80 ms after the camera's frame
  time. In brighter light the camera shortens its exposure and the moment moves later: measure in the light you
  record in. And RTI's trace records when each joint's angle was measured: the column `j_rx` (new shared memory
  `motor_reply_time`), the kernel's receive time of the drive's reply on RTI's clock; the drive measured the angle
  0.21 ms before (`utility/joint_times.py`, which also interpolates each joint on its own measurement times). A row's
  angles are 2.9 to 4.5 ms older than the row itself, so a recording pairs each joint with a picture on the joint's
  own time. The shared memory grows, so the whole robot service must restart together.
- The camera's arm check, `api_tests/80_camera_timing.py`: the wrist swings a little while the robot records its
  joints and every frame; the picture is cut into tiles whose shifts are fitted against the joint's motion, on the
  joint's own measurement times, which gives how far the picture trails the joint data (the arm's own lag between the
  motors' encoders and the wrist's output) and the camera's rolling-shutter readout (each image row has its own
  moment). Tiles that do not follow the joint, such as the gripper's own jaws in view, are left out. A frame's tick is
  worked out from its time and the recording's own rows; the tick in the frame's header is checked against it and the
  report gives the difference. Measured on the MSG arm: about 2 to 3 ms (J5 at 17 to 37 deg/s, less when faster; J6
  alike). Indoors the MSG camera needs automatic exposure: at a fixed exposure it drops its gain, and a fixed exposure
  short enough for 30 fps gives a black picture under ordinary room light.
- The camera's LED timing check, `api_tests/81_camera_led_timing.py`, the cross-check of the one above without joint
  data: an LED on one of the box's outputs, in the camera's view, is switched about 120 times at random moments while
  the camera runs a short fixed exposure; the rolling shutter turns each switch into an edge row, which against the
  switch's moment gives when each row is read out and the readout time; a spot too small for edges is handled by the
  bounds every switch sets.
  Measured on the MSG camera: the rows are read out over 30.23 ms and the centre row 16.7 ms after the frame's camera
  time. Nothing moves; it refuses to run while the arm is enabled.
- `api_tests/80_camera_timing.py --verify`: the arm's lag from several motions (J5 at 20, 40 and 60 % speed, J6),
  compared, nothing written. The stored readout is now the LED check's 30.23 ms.
- RTI notes each switch of an isolated output (new shared memory `output_switch`: how many, the output, its level,
  the moment right after the pin's write). The shared memory grows, so the whole robot service must restart
  together.

- `tools/loop_delay.py` (and the RT Diagnostics card's measurement in its `--json`) also gives how old a trace row's
  joint angles are at the row's own timestamp, per joint: the row's timestamp minus the bus time of the command the
  drive's reply answered, and of the reply itself (measured with the read-first order: J1 4.4 to J6 2.9 ms), and
  checks RTI's own `j_rx` against the bus.
- `api_tests/81_camera_led_timing.py --auto`: the LED check under automatic exposure. It measures how long the camera
  exposes in automatic mode (the camera does not report it) and where the image's moment lies, from the share of
  each LED switch each row of the spot shows. Only unsaturated pixels are used, each made linear in light. Its
  `--apply` makes the moment the calibration (true timing, above).
- `api_tests/80_camera_timing.py --verify --exposures N`: the verification motions at one fixed exposure instead of
  automatic exposure.
- Binary state and telemetry packets (telemetry format 2): a 16-byte header, a map naming each tag and its number of
  values, then every value as an exact little-endian float64. Every packet carries its map, so one packet can be read
  alone. The values are copied out of RTI's trace row, which costs the real-time loop about 4 µs a tick for any
  recipe; the text of every tag costs about 0.3 ms. `robot.set_telemetry_format("text" | "binary")` switches every
  packet RTI sends; `config/system.xml` `<telemetry format=...>` is the start value. Text stays as it was.
- `robotclient.telemetry`: `decode_packet()` reads a text or a binary packet into the same dictionary;
  `parse_state_packet()` and `RTIClient` read both. `TelemetryClient` receives the packets over TCP or UDP.
- The recorder link: a program connected to the robot's TCP port 30004 gets every tick's packet on that connection,
  each preceded by its length. One connection at a time; one that stops reading for seconds is dropped and counted,
  and the arm is never affected.
- `robot.set_telemetry_destination(address)`: where the UDP telemetry goes (one PC's IPv4 address, or `"broadcast"`),
  while RTI runs; `config/system.xml` `<telemetry destination=...>` is the start value.
- The status field `telemetry`: the format, the UDP destination and port, the recorder link's port, who is connected
  to it and how many links were dropped.
- Telemetry tags for every value the robot has per tick: `j_rx` (each joint's reply time), `j_t_grav` (gravity
  torque), `j_t_fric` (friction compensation torque), `m_pc` / `m_sc` / `m_cc` (what was sent to each drive), the
  gripper's targets and commands (`g_jpt` .. `g_jfc`; in firmware mode `g_pt` / `g_st` / `g_ct` / `g_at`), its
  filtered speed (`g_js_f`), flags (`g_cal`, `g_temp_err`, `g_tim_err`, `g_estop_err`) and reply time (`g_rx`), the
  box's GPIO (`io`) and the control board's readings (`cb_vbus1` .. `cb_power`).
- The `record` recipe: every tag but the drives' gains, for recording training data in the binary format.
- `tools/show_packets.py`: the robot's packets live as readable lines, text or binary, over TCP or UDP.
- The recorder, `python -m robotclient.recording`: records training data on a PC (Windows, Linux or macOS) from one
  or more robots, episode by episode, started and ended with keys: every tick's packet over the recorder link and
  every camera frame, each at its own moment on the PC's clock (each robot's clock is measured against the PC's from
  its packets). The output format is chosen at the start (`--format`); `mcap`, the default, writes one MCAP file per
  episode with every packet and JPEG exactly as received, plus a decoded copy of the values and the images as
  standard types that MCAP viewers can show; the task, the robot's versions and each episode's counts are stored in
  the file. It sets the robot's `record` recipe while it runs and puts the old one back. Needs `pip install mcap` on
  the PC; `import robotclient` still needs nothing but Python. After each episode it checks it (camera gaps and
  flags, missing or slow ticks, error flags, a new error in the robot's status, a mode change, each frame's tick),
  asks before keeping one that failed, and asks for success and a note; it also records each robot's status changes.
  Keys act without Enter; `g` opens or closes the gripper at any time (freedrive included; a foot pedal that types
  `g` works the same), `r` deletes the last episode to record it again, `--episode-s` / `--reset-s` time the
  episodes and the resets.
- `python -m robotclient.recording export`: recorded episodes into a LeRobot dataset (format v3, through LeRobot's own
  writer), and the `lerobot` recording format (`--format lerobot` or `mcap,lerobot`). One row per camera frame: the
  image (640x360 by default), the state (the 6 joints at the image's moment, each on its own measurement time, and the
  gripper 0..1; named `j1.pos` .. `j6.pos`, `gripper.pos`, LeRobot's convention), the action (freedrive: the next state; otherwise what was commanded), the frame's time and tick, the
  operator's success and note. Episodes whose checks failed are left out unless asked. Needs Python 3.12+ and
  `pip install "lerobot[dataset]" mcap` on the PC.
- `lerobot_robot_par6`: the arm as a LeRobot robot (`--robot.type=par6`), so that LeRobot's programs drive it (a
  policy, a dataset's replay). Observations: the 6 joints and the gripper at the wrist camera image's moment, and the
  image, made as the export makes a dataset's rows; actions: joint position targets over SOFT_RTI, capped at 30 deg/s
  by default (`max_speed_deg_s`), and the gripper's target. It never homes the arm; it enables a homed one and leaves
  it holding, enabled. Installed on the PC next to `robotclient` with `pip install -e lerobot_robot_par6`.

### Changed

- RTI's trace (the shared-memory rows the incident captures come from) carries every telemetry tag: the gripper, the
  drives' raw values, temperatures, voltages and error flags, the gains, the gravity and friction torques, the box's
  GPIO and the control board. The seldom-changing values are refreshed one fifth per tick, so in a row they can be up
  to 4 ticks old. Captures and incident dumps get the new channels.
- RTI builds each tick's packet once and sends the same bytes to the PC paired in RTI / SOFT_RTI mode, to the UDP
  destination and to the recorder link. In RTI mode it was built twice. The paired PC's packet now goes out after
  the gripper's data in both tick orders, so it carries the gripper's values of the same tick.
- `RTIClient` receives datagrams of up to 64 KB (was 4 KB): a big recipe's packet no longer arrives cut.
- **Binary is the default packet format** (`config/system.xml` `<telemetry format="binary">`): measured on the arm,
  the text of the `record` recipe cost RTI's loop about 0.48 ms more a tick than the binary copy. The telemetry
  format is now 2: a robotclient of format 1 cannot read binary packets and refuses the robot at connect; this
  robotclient reads both formats and also accepts a robot of format 1. A program that reads the packets' text
  itself: `robot.set_telemetry_format("text")`, or `robotclient.telemetry.decode_packet()` for both. The robot's own
  test scripts that read packets now hand the bytes to `parse_state_packet()`.

- The supervisor's hang check also watches the camera server (`P_CAMERA:PROCESS_HUNG_WARNING`); the shared-memory
  flag grows from 6 to 7 values, so the whole robot service must restart together.
- `scripts/setup_system.sh` adds the robot's user to the `video` group (the camera).
- The boot chime is off as shipped (`config/system.xml` `<sound><boot>0</boot>`; the user, 2026-11-24): it played
  at a fixed time, 12.8 s after RTI's start, also in the middle of a homing on the joint being homed. The Sound card
  switches it back on.
- The robot's sounds play only on a joint's drive: `set_sound(drive=...)` refuses the gripper's drive (`BAD_ARGS`), the
  dashboard's Sound card no longer offers it, and RTI drops a tune meant for it with one warning. The gripper's drive
  runs in controller mode 7, where the firmware plays nothing; a sound setting left on it had silenced every robot
  sound.

### Fixed

- The camera server under abnormal conditions (review 2026-11-25): connections that never sent a whole request, or
  stopped reading, held client slots for ever (eight of them locked every client out) — closed after 5 s / 10 s now,
  and the ninth client gets a 503; a frame the driver flagged as bad, or a JPEG that does not end, was relayed — now
  dropped and counted (`bad_frames`); the metadata node failing alone stopped every frame — the video goes on with the
  driver's timestamps; a stalled stream was never reopened — after 5 s (then 10, 20, 40, every 80 s); a status too big
  for its string was not written, so the beat froze and a hang was reported — it is cut to fit; a `system.xml` or
  gripper XML that does not parse read as "no camera" and closed the camera — the camera now keeps its settings until
  the file is fixed; the 6.8 kernel's continuous autofocus counts as an automatic mode; the camera's clock no longer
  keeps pairs without bound when no frame is timed, stops extending its line 2 s after the last pair, and takes a
  changed microframe only when three buffers agree; the status' `tick_mapping` says yes only with recent rows.
- `CameraClient.connect()` let a raw `OSError` through (a connection reset at once); it raises
  `RobotConnectionError`. After a broken stream its socket is closed at once, and a short `read()` timeout is kept to
  the millisecond (it waited in 0.5 s steps).
- The Camera tab: a preview rate or a menu value outside the offered choices broke its settings row; a value the
  camera changes by itself rebuilt the controls every second (an open menu closed) — updated in place now; a
  restarted camera server left the preview dead.
- The camera checks (`api_tests/80`, `81`): `80` saved its frames beside RTI while the arm held (RTI's loop slowed in
  the second of each save) — kept in memory and saved once the arm is disabled; `80 --reanalyse` refuses while the
  arm is enabled; both analyse at the lowest priority with a 2 GB memory cap; an unfinished JPEG in a recording is
  left out instead of stopping the analysis; a dropped SSH session or SIGTERM puts the camera's settings (and `81`'s
  output) back like Ctrl-C; a dead camera server's last status no longer passes the start check; `81` tries the next
  exposure when the camera refuses one. The timing writer (`utility/camera_settings.write_timing`) works under the
  file's edit lock, escapes its values, reads the result back before writing, and never overwrites a run's first
  backup.
- A camera control taken out of `<camera controls>` (or reset with the Camera tab's "back to the defaults") stayed at
  its last value, because the camera keeps a value until it loses power. Every control not named there now goes back
  to the camera's own default.

## [3.0.1] - 2026-11-23

### Changed

- A chain of blended moves starts 0.2 s after its first move arrived. It waited for 0.2 s with no new move (or for
  100 moves), so moves sent a little faster than every 0.2 s kept the arm still for up to ~20 s. Moves that arrive
  after the start are spliced into the running chain as before. Sync mode (waiting for each move) never blends.
- A queued move's reply (`note`) and the activity log say when one of its own settings will not act as asked: a
  blend in percent (`exact_velocity`) on a move that cannot carry a corner speed (only `move_joints` with the ruckig
  or trapezoid profile does; the move ends at rest), and a `duration` on a move that joins a chain of blended moves
  (approximate there: the speed at which that move alone would take that long).

### Fixed

- `api_tests/42_arbitration.py` (in the smoke routine) failed when the dashboard's Takeover approval was ON: its
  forced takeover waited for B2. It switches the approval off for the test and leaves it as it found it (it always
  left it off), and it disconnects its two clients (only a failed reset of the approval did).

### Removed

- Code nothing used: RTI's override queue (checked every tick, never filled), the error pass's `on_hard_error`
  hook (nothing passed one since the recorder makes the incident files), `hardware/can_hardware.py`'s
  `initialize_can_system()` and its demo, which opened the CAN bus and scanned it when the file was run by hand.

## [3.0.0] - 2026-11-22

### Added

- `get_motion_settings()`: the session's speed, blend, profile, IK solver and completion policy, which every queued
  move starts from; the status carries them as `motion_settings`, and the dashboard shows them next to the control
  badge.
- A blended Cartesian chain measures how far its commanded tool path strays from the programmed one
  (`last_diagnostic.cartesian_path_deviation_m`; a log warning above 0.2 mm). It is not refused for it.
- A new warning, `BLEND_DEGRADED` (5111): a chain of blended moves that could not be planned as one path runs its moves
  one by one, each stopping at its target — the activity log now says so and why.
- `get_status()` and the status stream carry `rti_alive`: false once the robot's real-time loop has not ticked for
  0.5 s. Every other value is then the last one it wrote, not live.
- A new error, `COMMAND_NOT_A_NUMBER` (1209): what the robot commanded a joint, its position or its speed, was not a
  number. The robot stops; meanwhile the joint holds where it is measured.
- A new error, `ESTOP_CHANNEL_FAULT` (1003): the E-stop's two channels disagreed past contact bounce (a broken wire or
  contact on one channel). It latches next to `ESTOP`; before, only a log line said why the E-stop read pressed.
- A new warning, `DISK_LOW_WARNING` (8003): the SD card has less than 500 MB free (checked every 30 s; it clears above
  550 MB). A full card stops the logs, the recordings and every saved setting; nothing said so unless the dashboard's
  health card was open.
- The recorder saves an incident when the robot's real-time loop stops without latching an error: `TRACE_STOPPED`
  (the loop stalled) or `RTI_DIED` (its process is gone) — a service stop or restart saves none.
- A new warning, `PROCESS_HUNG_WARNING` (8004): a program of the robot software still running but stuck (its sign
  of work has not moved: RTI 2 s, the executor 10 s, the self-collision worker 5 s, the recorder and the dashboard
  30 s; longer at their start). The supervisor finds it, the error list names the program (`P_RECORDER:...`), the
  health card too — also when RTI itself is stuck. Nothing is restarted on its own.
- A new error, `VELOCITY_LIMIT_VIOLATION` (5013): a planned move would drive a joint faster than its speed limit;
  nothing is sent (every move checked its acceleration only).
- `logs/` keeps to 300 MB in all: over it, the supervisor deletes the oldest rotated copies (`*.log.N`) first, never
  a live log.

### Changed

- **Command protocol 4: joint numbers count from 1 in `jog()` and `set_pid_gains()`** (`1` is J1, as everywhere
  else in the API, the dashboard and the error messages); `0` is refused. Add 1 to the joint number a program
  passed. `set_sound()`'s `node` is now **`drive`**: `1` for J1 up to the last joint, one more for a CAN gripper
  (`node=1`, J2, becomes `drive=2`). A client that speaks an older protocol is refused at `connect()`; a raw JSON
  client must send `"protocol": 4` for these commands (`CLIENT_TOO_OLD` otherwise).
- `rti_set_vel_scale()` takes a percent like every other share: `10` is 10 % (it was `0.1`).
- **Blended moves keep their own settings.** In a chain of blended moves (`zone`, `tolerance`, `ruckig_corner`) every
  move ran at the FIRST move's `speed` / `accel` / `jerk`, and `duration` was never read. Now each move runs at its
  own speed on its part of the path and a corner at the slower of its two moves; a `duration` becomes the speed at
  which that move alone would take it (inside a chain the time is approximate — usually shorter); the acceleration
  of a `zone` / `tolerance` chain is its smallest `accel` (`ruckig_corner`: each move its own `accel` and `jerk`).
  A chain with different speeds takes longer than before.
- **The corner before a move with `blend=0` is rounded**: a move with no blend right after a blended chain (the same
  kind of move and profile) joins the chain as its last member. The arm stopped at that corner before.
- Each corner of a chain uses its own move's `blend_continuity` (every corner took the first move's; mixing c1 and
  c2 with `tolerance` overshot the tolerance).
- The motion waits wait as long as the move takes by default: `wait_idle()`, `wait_motion_complete()`,
  `wait_gripper_move_complete()`, `wait_holding_part()`, `wait_released_part()` and every move's wait in sync mode
  (they gave up after 120 s, and a timeout of `0` also meant 120 s). `None` waits as long as it takes, a number that
  many seconds, `0` checks once without waiting. A failed or stopped move, a lost connection or a stopped RTI still
  ends the wait with an error. The state waits (`wait_mode()`, ...) keep their short limits.
- The session motion settings (`set_joint_speed()`, `set_blending()`, `set_profile()`, `set_ik_solver()`,
  `set_completion_policy()`) go back to their start values when control passes to another client or is released
  (they outlived the program that set them and reset only on an executor restart — a gripper swap does one).
- A joint number or an I/O pin that is not a whole number is refused (`joint_test(2.7)` tested J2); a raw client's
  `enter_flashing_mode` takes only true / false (any other value was logged as "operator confirmed parked").
- `autorun.service` is the only service: the `rcb-runtime.service` template and `scripts/install_service.sh` are
  removed, `install.sh` points to `sudo bash scripts/setup_system.sh`, and its check names a leftover second unit.
- RTI's real-time priority comes from the service (`rtprio.conf`, `LimitRTPRIO=99`) only: `setup_system.sh` no longer
  puts `cap_sys_nice` on the interpreter (a Python upgrade removed it silently); a leftover one is named.
- `scripts/check_system.py` refuses while the arm is enabled (its ~25 heavy imports can slow the real-time loop);
  `--force` runs it anyway.
- The dashboard's Plan Preview tab loads the active preview when the tab is first shown, not during every page load.
- The E-stop input registers a press once 2 of its last 5 reads (8-20 ms) are pressed; it needed 5 identical reads, so
  a pressed contact that chatters never registered. One glitch alone still does not. The release still needs 5.
- Every isolated output switches off when RTI stops (a service stop or restart, or RTI ending on an error); they kept
  their level until the next start. A crash that kills the process outright still cannot do this.
- `joint_test()` refuses a speed under 0.5 deg/s (`BAD_ARGS`; RTI refuses it too): a tiny speed was a test of hours
  with the joint on its test current.
- `home(wait=True)` and `wait_homed()` raise `HomingFailed` at once when a homing they saw running is stopped before it
  finished (they waited out 3 minutes).
- `RTIClient`: a second client on the same UDP port is refused ("port taken") instead of sharing it silently — a
  program that makes a new client for each session must `close()` the previous one first; packets
  that do not come from the robot are ignored and counted (`foreign_packets`). The stop is sent three times, and
  `control()` sends it when the callback raises or the program is interrupted (Ctrl-C) — the robot braked only after
  its command timeout, with `RTI_LINK_LOST`, before.
- The per-arm homing table (`temp_data/homing_arms.json`) is written as compact JSON; `tools/homing_arms.py` lists it.
- An unanswered homing question ends the homing after 10 minutes (`config/system.xml` `<homing_question_timeout_s>`,
  0 = wait for ever), as a stop ends it: the arm is not homed. A script that exited after `home()` left the arm homing,
  holding, until someone pressed Stop.
- The robot refuses to start when a motion limit in the robot XML (a speed, acceleration, jerk or torque-rate limit,
  the ceiling or a mode's) is missing, not a number, or not above 0: a missing speed limit let every clamp pass.
- In FLASHING, Clear Errors clears the error list without sending anything to the drives, and drive parameter writes,
  saves, `set_pid_gains` and storing the tool id are refused (`RTI_REFUSED`): the bus stays quiet while a drive is
  flashed.
- A program started on its own after a software update that changed the shared memory refuses to start and says
  "restart the robot service" (it read stale or empty values for ever before). Restart the whole service after an
  update, not the executor and dashboard alone.
- `robots/PAR6.xml` marks the settings no code reads as "NOT USED" (the network settings, the mount and gravity,
  each drive's watchdog rate, the arm joints' two-pass switch, the joint type).

- `release_control()` is refused (`REJECTED`) while the client holds control and its own moves are still queued or
  running: wait for them (`wait_idle()`) or stop them (`stop()`) first. Released, they played on with nobody
  responsible for them, and a disconnect no longer stopped them.
- Control no longer expires after 30 s idle while the holder's moves are still running (it expired 30 s into a long
  program, and another client could take control without force).
- With the robot's real-time loop stopped, a move or any other queued command is refused at once with
  `RTI_NOT_RUNNING` (it was accepted and the client waited out its timeout).
- In RTI mode, a change of command type within one claim restarts the rate limiter from the measured pose, and a
  change to position commands runs the start-pose check on that packet, as a claim's first packet does.
- RTI mode refuses every servo generator but `"passthrough"` (`RTI_REFUSED`): only the pass-through checks the stream
  itself (speed, acceleration, jerk, soft limits). The others are for SOFT_RTI.
- RTI mode: position targets whose send times stop advancing (a clock that stands still, or one too coarse for the
  stream) end the stream with `RTI_NO_SEND_TIME`, as a target without a send time does. The strict checks skipped
  every such packet.
- RTI mode refuses Cartesian and unknown packet types (no command: a stream of them ends in `RTI_LINK_LOST`). They
  were taken, kept the link alive and only held the arm.
- `config/system.xml` `<rti_defaults><command_timeout_s>` sets RTI mode's watchdog at every entry and is its ceiling;
  at most 0.04 s (a larger value is logged and 0.04 s used). Every entry overwrote it with 0.04 s.
- The executor refuses a message of the wrong shape (not a JSON object, a list `id` or `cmd`: `BAD_JSON`; `args` that
  is neither a list nor an object: `BAD_ARGS`) and answers an unexpected error with `INTERNAL`, keeping the connection. Both closed it,
  which stops that client's running moves. A message over 16 MB without a newline closes the connection.
- `delay()` pauses at most 600 s (`INVALID_DURATION` above; call it again for a longer pause): a pause is planned
  as one row per control tick, so `delay(3600)` held ~110 MB in the executor, and above ~2.3 h it failed with
  `SEND_TIMEOUT` partway.
- A move's `duration` that is infinite or not a number is refused with `INVALID_DURATION` (infinity was accepted and
  the move ran 1000 times slower).
- A queued move with too few values, or a value that is no finite number, is refused at once (`BAD_ARGS`): it failed
  only while planning, as `PLAN_FAIL`, and aborted the program. So are, with `BAD_OPTIONS`, `jerk` on a profile other
  than `ruckig`, `ramp_fraction` on one other than `trapezoid`, a `blend` that is negative or not a finite number
  (it meant no blend, infinity the largest) and a `samples` that is no whole number.
- G-code: `G4` reads `P` as milliseconds and `S` as seconds, as slicers write it (`P` was seconds: a sliced
  `G4 P500` paused 500 s). A G or M number with a fraction (`G91.1` was read as `G91`) and a `P` or `S` that no `G4`,
  `G64` or M code on its line takes are refused.
- A refused `move_pose()` says whether another arm configuration reaches the pose, and names its joints (what
  `is_reachable()` answers), or that none does.
- The activity log names a command passed to RTI as the program sent it: `jog(1, -1, 20)`, not RTI's
  `jog(0, -1, 0.2)`.
- `enter_idle_mode()` is refused with motors off (`safety_stop()`) and during firmware flashing, naming the command
  that ends each (`release_safety_stop()`, `exit_flashing_mode()`); it ended both. `stop()` and `disable()` still
  end both.
- Stop, Disable and an error latching silence a tune that is playing (the error tune plays after it).
- A tone never asks a drive for more current than that drive's own current limit from the robot XML (J6: 1200 mA).
- A Cartesian move asked faster than its 20 % cap says so: the reply carries a `note` and the activity log the same.
- The activity log debounces per error, not per code: six joints latching one code are six entries (they were one).
- RTI refuses a malformed `jog`, `set_gripper`, jog acceleration or jog jerk factor by name (`RTI_REFUSED`); a jog
  outside JOG mode too. They were answered "ok" and ignored, or a bad number raised in RTI's command guard.
- The I/O uses only the 40-pin header's GPIO controller (the Pi 5's `pinctrl-rp1`): any GPIO chip that opened was
  taken. `RCB_GPIO_CHIP` still picks one explicitly.
- RTI no longer sends a "done" message after every command to a socket nothing reads (left from before the executor
  rewrite), nor calls an empty function every tick; unused helpers are removed.

### Fixed

- The dashboard kept every page that never connected (one loaded by a script or a link preview, a tab closed or
  reloaded while it loaded): its timers waited for the browser for good and held the whole page, ~8 MB each, until
  the dashboard restarted. They are released when NiceGUI deletes the page.
- `RobotClient`: after a fast `disconnect()` + `connect()` the old connection's receiver could end late and mark the
  new connection lost, failing its commands.
- The dry-run client's status matches the robot's: a planning failure is no latched error (it sat in `errors` for
  good, so `wait_error_reset()` never passed), `motion_aborted` names it; its session settings refuse a bad value with
  `CommandRejected` (`BAD_ARGS`) as the robot does (a bare `ValueError`; any completion policy was taken).
- Cartesian moves on the default profile were jerk-limited by J1's limit alone (the solver took the first of the six
  joint limits it was handed; J2 allows less than a third of it), and with `duration` by none; the path's limit is
  now the joints' mapped onto the path.
- A refused `set_joint_wall` stayed in the executor (the next `save_joint_walls()` wrote it to the robot XML);
  `reload_zones` gave the planner zones RTI had refused; `clear_errors` cleared the motion abort when RTI had refused
  the clear. Each now takes effect only once RTI took it.
- `Infinity` in a whole-number argument answered `INTERNAL` (`BAD_ARGS` now); `rti_connect` with a JSON `null` rate
  was judged SOFT_RTI before it was forwarded as hard RTI.
- A re-home started with the last homing's per-joint results and "homed"; both are cleared at its start.
- Two tunes in a row on the q axis at rest could raise `HOLD_OSCILLATION_WARNING` on the playing joint: the tune's
  own current swing. That joint's check skips the tune.
- `OVERSPEED` never armed for a joint already over its trip speed when the checks resumed (after homing, a safety stop,
  a flash); it does now.
- A Hall-homed joint latched its home reference after the stop (up to ~0.2 degrees off) when the trigger tick's
  position read came back empty (about one homing in seven); it takes the newest valid read.
- A zone file that failed while it was installed could leave the safety monitor with the new zones and the old
  per-zone lists (an error in every tick); the new set is built first.
- The drive checks' module was first loaded inside RTI's loop; a fault recording's copy cost ~0.8 ms of one tick
  (now ~0.5 ms).
- A cut-off activity-log entry (the process ended mid-write) and the next run's first entry shared one line, so
  neither could be read; a cut line now gets its newline first.
- The executor built its status 50 times a second with two parses of the error list and a scan of the recipe folder
  each time; it reads each once (the recipes at most once a second).
- `move_pose()` could not reach a target more than ~92 degrees away in any joint, nor a half turn of the tool: it
  failed `IK_POSE_ERROR` though `is_reachable()` said the pose is fine.
- Blending at speed (`exact_velocity`): the corner was sent twice, so the arm stood still for one tick at the corner
  while every speed said it moves.
- A Cartesian curve of many turns (a 10-turn circle) made arrays of over 1 GB, several at once, in its path check; it
  now checks in blocks (the same result, ~40 MB at most).
- The planner's `ACCEL_LIMIT_VIOLATION` named the joints from 0 (J0 for J1); it names them J1 up, like every other
  message.
- Blending: a move blending at speed into a move that joins a blend chain (`ruckig_corner`) stopped dead at the
  corner; it now ends at rest there.
- Blending: a move committed a corner speed into the next one after checking only the next move's two ends. A next
  move that failed later — its path through a stop zone or the arm itself, an impossible duration, a slow move
  on the trapezoid profile that could not start at that speed — left the arm to stop dead from that speed. The
  next move is now planned in full first; when it fails, the move before ends at rest. A next move that still
  fails on its turn brakes to rest along its own line from the corner speed, then reports its error.
- Blending: a Stop at the wrong moment could let the stopped program's blended move run after the next program
  started; it is dropped.
- Blending: a chain ending in repeated identical targets could end the program (an empty batch); each repeated
  target now completes in turn.
- Blending: after a failed send in the middle of a chain, the later moves were never reported (their programs
  waited out their own timeouts); they are reported ABORTED, and a failed send no longer logs the move completed.
  The same now for a chain that holds its tail for more moves and for the tail sent later.
- Blending while moves keep arriving (a G-code stream): a `tolerance` (G64) was read as a radius after the first
  part of the stream (P0.05 rounded corners by 0.05 mm, the arm nearly stopping at each); the later parts ran at the
  last move's speed with the full acceleration (not `accel`), with c1 corners and the first new move's IK solver,
  and without the acceleration check every other plan has. They are planned as one chain of the same moves would
  be. A repeated target at the end of such a part could still give an empty batch; it completes in turn.
- A second supervisor (a second service unit, or one started by hand next to the service) started a second RTI on the
  same CAN bus; it now refuses to start, naming the one that runs (a lock released when that one ends).
- `setup_system.sh` and `check_system.py` checked different module lists (`pinokin`, which nothing imports; no
  `coal`, which the self-collision check needs): one list, `scripts/required_modules.txt`.
- The dashboard: every page load left its command thread and its connection to the executor behind and added the
  block editor's routes again, until the dashboard restarted. A closed or reloaded page now lets go of its connection
  once nothing it queued still runs; the routes are added once per dashboard process. (A closed page's memory is still
  kept: about 8 MB per page load until the dashboard restarts — not fixed yet.)
- The dashboard's pages stalled on slow work: the Time card ran `timedatectl` every 10 s for every open page, the Plan
  Preview loaded its file at every page build and checked it 30 times a second, and a leftover diagnostic table on
  the Plots tab read hundreds of system files a second (removed). The first two now run on a thread.
- A corrupt plan-preview file took every dashboard page load down. A tab that fails to build now shows "unavailable",
  and a failing table refresh logs once, then a line a minute, instead of ten tracebacks a second.
- The Sound card showed a refused change as saved, and clicking again sent nothing; it now records a setting only
  once the robot has taken it.
- A read of the error list that met a write half-done reported "no errors" (and a cut character raised); it now
  reads again and otherwise keeps the last list it read whole. The test recordings' reader drops a row the robot
  began rewriting while it was copied (it passed with mixed data).
- The start's drive check said every drive "holds what RTI sent" when a drive had answered nothing; it now names a
  drive it could not read or identify.
- A drive's own fault recording: a fault right after Clear Errors was overwritten by the drive's re-arming, a failed
  save (a full card) lost the recording for good (it is tried again every 30 s), and a recording without its fault's
  moment was drawn with "fault" at its first sample.
- After a simulator run, the executor warned at the next start that every drive's firmware was too old: it read the
  simulator's numbers before RTI had read the real drives. RTI now clears them at its start, and the executor judges
  only what this RTI run reported.
- A program that changed its shared memory's joint count (`setup(joints=N)`) always crashed.
- RTI: a position packet after a torque stream was planned from where the arm was before the torque stream: a step
  as large as the torque had moved the arm, which no check judged.
- RTI: the PC's speed feedforward reached the drives unclamped in SOFT_RTI and with the rate limiter off (a client
  sending deg/s sent 57 times too much); it is clipped to the RTI speed limit, with a warning once per claim. With the
  rate limiter off, velocity commands are clipped to the speed limit too, as documented.
- A commanded position or speed that is not a number ended RTI (the drives let go, homing was lost); the joint now
  holds and `COMMAND_NOT_A_NUMBER` latches.
- Clear Errors also wiped an error that latched during its 0.15 s settle, leaving the robot disabled with no error
  shown; it now wipes only what was latched when it was pressed. A fault still present no longer reads "no error"
  for a few ticks before latching again (with the error tune and the gripper freeze a second time).
- A queued command with a numeric id (raw JSON clients) was acknowledged and never completed or failed.
- The dashboard's Recordings tab loaded and offered for download any file the robot's user can read, when the
  browser named it; it takes recordings only. Arm and client names in its dialogs are shown as plain text.
- Block programs saved before 0.9.0: a POSE block's typed angles are converted to today's angle convention, as the
  taught points already were (the tool turned to another orientation).
- RTI: a host flooding the RTI port held the real-time loop in its UDP read (now at most 64 packets a tick); the state
  and telemetry packets went out on blocking sockets (a full send buffer could stall the loop); a failing state send
  logged a warning every tick (250 a second with a pulled cable; now once, then one line when sends resume).
- RTI: an error stop's error (a refused value, a lost link) was dropped when the mode changed while the arm was still
  braking (a Stop or Disable meanwhile); it is raised then.
- EXEC: a pause during a move's settle hold kept that move from completing until resume.
- The executor's status watcher and completion listener ended silently on an unexpected error: no move completed any
  more and the status stream froze. They log it and carry on.
- Control's 30 s idle expiry used the wall clock: a clock step (time sync) could expire the holder at once.
- `RobotClient.wait_idle()` could return no failure for a move that had just failed (the failure was recorded after the
  waiter woke).
- Brake on idle was one unanswered frame per joint at RTI's start: one lost frame left a coast saved in the drive in
  force (J2 / J3 drop when idle). It is sent three times, and the start-up drive check now reads it: a joint found
  coasting gets `GAINS_MISMATCH_WARNING` and is sent brake again.
- An error that ended EXEC, JOG or RTI mode skipped that mode's exit: `exec_paused` / `exec_stopping` stayed 1 through
  the error and after it (a wait on them hung), and the mode's queued trajectory, jog session or RTI claim stayed.
- One drive missing at start: the start-up self-check waited 0.4 s for it, every healthy drive's watchdog tripped,
  and the error list blamed all of them. The start-up clear goes out again after a slow self-check.
- The Hall check, a freed joint and a joint test restore the joint's current limit with frames that could all be
  lost (a joint left limp at 0 mA); the restore is sent again five times over the next second while in IDLE.
- A self-collision worker that stopped while the robot was in IDLE was noticed 0.5 s into the next move, whose escape
  baseline came from the stopped worker's last data. It is watched in every mode now.
- Log rotation on a full SD card shifted the older copies before copying: every failed copy pushed one more out (all
  three gone within 6 s), retried every 2 s. The copy is made first now, and a failed one is retried after 10 minutes.
  `critical_errors.log` is rotated by one process (two did, each renaming it under the other).
- The per-arm homing table: a corrupt or unreadable file became an empty table silently (the arm check off for three
  homings, the file's history overwritten) — it is kept as a dated `.corrupt` copy; an entry missing a key ended the
  real-time loop at a homing's end — it is dropped or completed on load. Copying it at a homing's end cost the
  real-time loop 2.5 ms per arm learned, and writing it held the loop up to 6 ms more.
- Two edits of `config/system.xml` or the robot XML at the same time (the sound settings, the active gripper, the
  recorder settings, the time zone, a saved drive parameter, the freedrive walls) could lose one, or rename in the
  other's half-written file: one edit at a time now, each with its own temporary file.
- The recorder dropped a pending incident or a running capture when the real-time loop restarted, and a failed write
  left a temporary file that pushed real incidents out of the newest 20.
- Saving a drive parameter to the XML worked once per executor start; the second save was refused.
- `RTIClient`: a client created with `transport="tcp"` that connected over UDP never received the robot's state; a
  second `claim()` and `control()` on one client ended at once or raised a false `ControlLost`.
- `wait_holding_part()` and `wait_released_part()` judged the last gripper result the client had received, not the
  command they waited for (a stale "holding" passed after a stop or a refused close).
- Command ids came from Python's global random generator: a script that re-seeded it could give two commands one id.
- The dashboard's Firmware tab: every `.bin` upload failed on the installed NiceGUI; and a page loaded while a flash
  ran showed none running, offering to put the robot software back on the bus mid-flash. One flasher session now
  serves every page.
- The supervisor stopped the shell around each program, not the program: a restart could run two copies for seconds
  (two real-time loops, or "address already in use"). It also restarted a program that crashed at its start every
  2 s for ever; it now backs off (up to a minute) and names the crash loop in its log.
- A malformed gripper file stopped the robot from starting even when another gripper was selected; it is skipped
  with a warning (a malformed selected one still stops the start, with its reason).
- Every program reset the shared Clear Errors / reload requests when it started, so a pending Clear Errors could be
  lost; only the real-time loop resets them now.
- The dry-run client (`DryRunRobotClient`: the block editor's Check, the plan preview): the `RobotClient` methods it
  does not replace raised `AttributeError` (`close_gripper()` then `wait_gripper_move_complete()`, `set_payload()`,
  `enter_idle_mode()`, ...); a command that needs the robot raises `RobotConnectionError` now. It accepted what the
  robot refuses when a command is sent: a per-move `completion_policy`, a blend, `jerk` or `ramp_fraction` the move's
  profile cannot use, too few or non-finite values, an I/O pin other than 1-3, a gripper command without a CAN
  gripper, a move after a known failure — refused with the robot's code now — and a gripper current above the
  gripper's limit, which fails `BAD_ARGUMENTS` once planned, as on the robot.
- The dry-run client reports failures as the live client does: every failure dict has `id`;
  `wait_motion_complete()` raises `CommandRejected` (was `MotionFailed`); `wait_idle()` reports each failure once;
  `on_error()` no longer gets planning failures. After a failed move, `clear_errors()` lets moves plan again (every
  later move stayed `ABORTED`); `stop()` fails the moves not planned yet with `STOPPED` (they vanished) and the next
  move starts where the program ended, not at the start joints.
- `RobotClient`: the callback thread that runs `on_status_change()`, `on_motion_error()` and the other callbacks
  never ended, one idle thread left behind per connection. It now ends when the connection is closed or lost, after
  the callbacks already due.

## [2.0.0] - 2026-11-20

### Added

- The dashboard's status bar shows the active gripper or tool (`TOOL: <name>`, `none` without one).
- A tool without a drive (the Flange, a vacuum tool, MHZ2-10D) is changed live too, both ways: from a gripper with a
  drive to the Flange and back, without restarting the robot service. The Change-gripper mode works with any tool;
  the card lists every tool file ("(no drive)" marked), and Done does not wait for a drive that is not there. Coming
  from a tool without a drive, the new gripper's drive is checked (product, tool ID) once it answers, and its loss is
  reported after one second if it never does.

- The dashboard's Change gripper is one step: with the arm enabled and homed it moves the arm to the pose a homing
  ends in (a checked move at 25 %), then disables it and begins the change; every joint holds at zero speed while the gripper is
  swapped. The card tells you when to unplug the gripper. After Done it offers "Home the arm".

- A held jog has a dead-man. The dashboard's browser tells the robot every 0.2 s while a jog button or joystick is
  pressed (`jog_alive()`, new); a jog whose keep-alives stop for 0.6 s — a lost button release, a context menu, a tab
  switched or a lost connection — is stopped. RTI brakes a jog when the executor stops answering for 0.5 s. The
  jog buttons react to the left mouse button only and work on a touch screen. A program's `jog()` is unchanged.

- The command check: in EXEC, JOG, RTI and SOFT_RTI the robot checks what it commands each tick — the commanded
  speed, the speed of each position step, the acceleration and the position — against the robot's speed and
  acceleration limits times a margin (1.2) and the soft limits. Every mode plans within those limits, so a command
  beyond them is a fault in the robot's software. It ships warning-only (`COMMAND_JUMP_WARNING`, 1208); set
  `<safety_monitor><command_check>` in `config/system.xml` to `stop` (`COMMAND_JUMP`, 1207) once normal use shows no
  warnings. Homing is not checked.
- `tools/run_nets.py --changed [REF]` runs only the tests a change touches.
- The first-run check (`tools/first_run.py`) has stages 4 and 5, and runs stages 0-5 by default. Stage 4 homes the
  arm and explains a failed homing for a builder: the robot's own reason, with what to check for that kind of failure.
  Stage 5 checks the homed arm: the gripper closes and opens, and a slow J1 move is stopped part-way.
- The dashboard's **First run** tab runs the first-run check: choose the stages, Start; its questions are buttons,
  a wait has a Skip button, Stop the run ends it early; the transcript shows every result with what to check; the
  report and earlier reports can be downloaded. The check runs as its own process (`tools/first_run.py --ui json`),
  so a reloaded page finds the run again, and the dashboard stopping ends the run cleanly (the move in progress
  stopped, the report written).
- The first-run report can carry the support bundle (`tools/first_run.py --bundle ask | yes | no`, default ask):
  one zip with the report, the logs, the incident recordings and the configuration — what to send when asking for
  help. Like the Logs tab's bundle it needs the arm disabled.
- The dashboard shows what each drive does when idle (disabled, Idle, a watchdog trip): "brake" (it resists being
  turned and slows to a stop, but does not hold a position) or "coast" (it turns freely), as the drive reports it —
  the Gripper tab's "When idle" line and the Motor tab's "When idle" column. RTI asks every drive for its identity
  every ~4 s; drive firmware before 109 does not answer and shows "---".
- Homing asks instead of failing when a joint homes more than 1 deg from where this arm's joint always homes (for
  example after the gripper was re-fitted): the joints homing in the same step finish, then the arm holds and the
  dashboard asks "Accept as new reference" (the robot keeps the new spot and homing goes on, no second homing) or
  "Stop homing" (the homing ends, not homed: park the arm and home it again). From a program:
  `status()["homing_question"]`, `accept_homing_reference()` or `stop()`, and `home(wait=True)` / `wait_homed()`
  raise the new `HomingQuestion`. It asks once the arm is recognised from the joints homed before; a first joint
  that matches no known arm still fails the homing.
- `<homing_max_travel_deg>` per joint in the robot XML: a joint whose homing search turns further than that from
  where its homing began stops and fails its homing with that reason (a start pose away from the park pose, a dead
  Hall sensor, a missing endstop). PAR6: J1 150, J2 90, J3 100, J4 220, J5 240, J6 150 deg — 1.3-2x the largest
  travel of its last 98 homings. A gripper XML can replace a joint's limit (`<arm_joint_homing_max_travel_deg>`):
  the bare Flange's J6 gets 360 deg (nothing turns with it, and it can start at any orientation); the grippers,
  Vacuum and MHZ2-10D keep 150 (they start from their usual pose). Missing = no limit, as before. Until now J6, which
  homes to a Hall sensor, was limited only by its 15 s timeout (about one full turn).
- The arm is recognised by its drives' board ids before homing (drive firmware 109+): RTI reads each drive's board id
  and calibration id at start (and a drive's again after it reconnects), and the start-up log names the arm. Homing then
  checks every joint against that arm, the first one too. Another arm's boards = a new arm, learned on its first homings
  without "Learn a new arm"; a replaced or recalibrated drive (5 of the 6 boards still match) = the warning
  `J<n>:DRIVE_CHANGED_WARNING` (2113) until a homing stores it. An arm learned before gets its boards at its next homing.
  The dashboard shows the board ids (Motor tab, the Gripper tab) and which arm they name (System Info, Arms).
- A Drive parameters tab and `read_drive_parameters()` / `get_drive_parameters()`: every parameter each drive holds
  (about 90: gains and limits, the motor model, the control loops, the watchdog, the build, the board ids), read on
  demand — "Read all" or one drive, and by default when the tab opens (a switch, remembered per browser) — and once
  by RTI itself 4 s after it starts, so they are at hand from the start. RTI asks one
  parameter every other status poll, so the frames per tick and the control loop stay as they are (about 5 s for every
  drive). The gains and limits RTI sends from the robot XML show the XML's value too when the drive holds another.
- Each drive records its own next fault (drive firmware 109+): armed at start, after Clear Errors and after each read,
  it keeps the motor current, speed and position error at 1562 Hz from 0.5 s before the fault; the robot reads it
  back after the fault (2 samples per request in the status-poll slot: the per-tick data is never delayed) and saves it
  in `temp_data/drive_captures/`; the Recordings tab plots it with the fault at 0 ms.
- Two checks of the drives 12 s after the robot starts: each drive holds the gains and limits the robot sent it (after the
  start-up parameter read; otherwise `J<n>:GAINS_MISMATCH_WARNING` (2114), both values in the log), and each is the
  product its `<driver_type>` names (otherwise `J<n>:DRIVE_PRODUCT_MISMATCH` (2115): the arm cannot be enabled until the
  drive or the XML is fixed).
- Changing drive parameters, one value at a time and read back after: the gains and limits RTI sends are applied live
  (a joint) and saved with `save_drive_parameter_to_xml()` into the robot or gripper XML — only that number changes in
  the file, every comment stays, a copy goes to `temp_data/xml_backups/` first, and the file is read again and put back
  unless that one value changed; the next start uses it. A tuning set of the drive's own values (its motor model, loop
  bandwidths and speed estimate, commutation delay, filters, the watchdog fallback, the anti-cogging and encoder-table
  switches, ...) is written into the drive with `write_drive_parameter()` while the arm is disabled, and kept after a
  power-off once `save_drive_config()` stores the drive's whole working config in its flash (arm disabled, after a
  confirmation in the dashboard; the drive does not answer for up to a second while it saves, and the robot does not
  report it lost for 3 s). Everything else stays read-only.
- Sound through the motors (drive firmware 109+): a chime when the robot is ready after it starts (~13 s, skipped
  when an error is latched then), a chime when homing ends, a tune when an error latches, `identify_arm()` ("which arm
  is this?", open to every client) and programs' tones (`beep()`, `play_tune()`, and a "beep" block in the Blocks
  editor's I/O). Each of the five is switched on or off in `config/system.xml`'s new `<sound>` block, on the System
  Info tab's Sound card or with `set_sound()`, which also chooses the playing drive (J2 as shipped: the loudest on
  PAR6), the axis of the robot's own sounds (`q` as shipped: louder, the tone is a small torque at its pitch, played
  at rest where nothing judges it; `d`: no torque), the loudness and the sound's voltage cap, and saves them in
  `system.xml` (only those values change, every comment stays, a copy goes to `temp_data/xml_backups/` first).
  Programs' tones always play on `d`: they can sound during a move, where the contact and collision checks read the
  motor current. Nothing moves; a drive plays while it holds, so the arm may be enabled or disabled, not with the
  motors off. A tune's few frames go out in the status-poll slot: the per-tick data is never delayed.
- A library of 15 short tunes for the robot's sounds (`power_up`, `rise`, `low_double`, `fanfare`, `sweep_up`,
  `sweep_down`, `ding_dong`, `double_beep`, `chirp`, `fall`, `minor`, `alarm`, `triple_low`, `heartbeat`,
  `arpeggio`): each of the robot's own sounds (ready after start, homing done, error, identify) plays the one picked
  for it on the Sound card (a ▶ plays each) or with `set_sound(boot_tune=..., homing_done_tune=..., error_tune=...,
  identify_tune=...)`; `play_sound(name)` plays one from a program. The robot's own sounds and library tunes play on
  the robot's sound axis at rest and on `d` in EXEC, JOG, RTI and SOFT_RTI, so a tone never disturbs a move.
- The gripper's tool ID (drive firmware 109+): each sized gripper XML declares `<tool_id>` (1 the SSG-48; an MSG 11-33,
  the tens digit its rail 100 / 150 / 200 mm, the units its motor small / medium / large), and the robot compares it
  with the tool ID the gripper's drive reports, about once a second. Another ID stops the robot
  (`GRIPPER_TOOL_MISMATCH`, 2116: it cannot be enabled, since the gripper XML's tool length, mass and collision model
  would be wrong); a drive with none stored gets a note. The Gripper tab shows both and stores the XML's ID in the
  drive with a confirmation (`store_gripper_tool_id()`: the ID and a flash save, the arm disabled).
- Change the gripper without losing the homing: `begin_gripper_change()` (the Gripper tab's "Change gripper", the arm
  disabled; its joints keep holding) idles the jaws and stops counting the gripper's silence and faults, so unplugging
  it no longer un-homes the arm; enabling, the gripper's commands and every mode but IDLE and motors off are refused
  meanwhile, and so are parameter writes, drive saves and storing a tool ID on the gripper's drive; a gripper plugged
  in again gets its settings by itself. `end_gripper_change()` (Done) once it answers; then calibrate its jaws. `latest_status()["gripper"]` reports `changing`, `answering`, the fitted drive's `tool_id` and
  the gripper files it `proposed`.
- Another gripper, live: `end_gripper_change("SSG48", removed=True)` (the Gripper tab's card: the file its tool ID
  proposes, confirmed) applies that gripper's file without a restart: RTI takes its settings, its tool length, mass
  and collision model and its homing set-up within three loop ticks; the gripper's drive must be the product the file
  names and carry its tool ID (or none). `<active_gripper>` is saved in `config/system.xml` first (put back when RTI
  refuses the file), then RTI applies it, then the executor, the self-collision checker and the dashboard restart with
  it (about 10 s); the reply comes after all three, and from the apply until that restart enabling and moves are
  refused. A step that fails replies `GRIPPER_SWAP_FAILED` (6027) naming it; when RTI fails while applying, the arm
  cannot be enabled until the robot service restarts. The arm keeps holding and its homing. `removed` (the card's box,
  unticked by default and confirmed when ticked): the gripper left the flange, so J5 and J6 are no longer homed (J6's
  Hall magnet is on the gripper side).
  For now grippers with a drive only. `tools/restart_gui_and_executor.sh --with-self-collision` restarts the checker
  too.
- `scripts/setup_system.sh` gives the robot service its own real-time limit, `LimitRTPRIO=99`
  (`/etc/systemd/system/autorun.service.d/rtprio.conf`). RTI gets its priority under the service even after an
  `apt upgrade` of Python, which removes the capability on the Python binary; before, RTI then refused to start at the
  next restart. Run `sudo bash scripts/setup_system.sh` once, then restart the service. README *Real-time priority*
  has a troubleshooting entry for an RTI that keeps restarting.

### Changed

- A `move_joints()` or `move_linear()` (or its relative forms) whose blend cannot be done with its profile is refused
  with `BAD_OPTIONS` before anything is planned: `blend_mode="zone"` or `"tolerance"` needs `profile="toppra"`,
  `"ruckig_corner"` needs `profile="ruckig"` and a `move_joints()`. Such moves used to run one by one with only a log
  line, and their blend in millimetres was read as an exact-velocity percent, which put velocity steps between them.
- J2's speed limit is 1.2 rad/s (the joint, EXEC and RTI limits; it was 1.5). Its drive has always capped it at
  1.23 rad/s, so a move above about 82 % fell behind its command; the arm moves as fast as before. The configuration
  check now warns when any joint's drive cap is more than 2 % below its speed limit.
- The first-run check's overall result is INCOMPLETE (exit code 3) when no step passed, warned or failed: every step
  skipped was a PASS. Its configuration step is a WARN when the configuration loads with warnings (they were hidden
  under a PASS), and the check gives control back after each step that took it, so the Enable it asks for in the
  dashboard is not refused. Its stop test moves J1 30 deg instead of 15, so the stop comes mid-move.
- A configured gripper whose file does not exist stops the start with the list of the gripper files there (it was
  silently "no gripper": J5 homed with the wrong offset). `none` still means no gripper.
- RTI.log writes one line for a short burst of late CAN replies, naming every joint in it, instead of one line per
  joint.
- The generic gripper file `grippers/MSG.xml` is removed: it could not be used as shipped.

- Drive firmware 110 or newer is what this runtime supports (it said 103): an older drive is a warning at run time, on
  the Versions card, and a FAIL in the first-run check. Every drive of the arm runs 110 since 2026-11-16; the runtime
  relies on it (the watchdog's hold, the board ids, the drive parameters, sound).

- `end_gripper_change(removed=True)` (the gripper taken off the flange) leaves the whole arm not homed, instead of
  J5 and J6 only: the arm homes again. That homing takes J5's and J6's new spots for this gripper
  without asking; J1 to J4 are checked as always. J6's spot is stored per gripper, as J5's already was.

- The robotics toolbox is the official `roboticstoolbox-python` 1.5.0 (with `spatialmath-python` 1.1.19) instead of
  our fork `roboticstoolbox-python-source-robotics` 1.3.0.post2. Both install the same `roboticstoolbox` package:
  `scripts/install.sh` removes the fork first. The robot's live numbers (gravity, feedforward, kinematics) come from
  Pinocchio and do not change. The reachability search (`is_reachable`, block programs' pose moves, dry runs) reads
  either toolbox's IK result and keeps the robot's IK chain instead of rebuilding it at every solve.
- **The gripper's object codes mean what the gripper firmware sends: 1 = object detected while CLOSING, 2 = while
  OPENING** (they were the other way round). The driver library `Spectral_BLDC` 1.20 read the firmware's two bits
  swapped, and the runtime, the client's `GripperResult` and the dashboard were built on that; with 1.22 (now pinned)
  every part uses the firmware's meaning. A program that tests `code == 2` after a close must test `1` (or use
  `GripperResult.object_detected`, unchanged). Codes 0 and 3 are unchanged.
- **Command protocol 3** (was 2), for the gripper codes above: a client and a robot of different command protocols
  refuse each other at connect, so a 1.1.x client cannot read the codes the old way on a new robot. Update the
  robotclient on every PC together with the robot. A client that sends raw JSON sends `"protocol": 3`.
- `open_gripper()` / `close_gripper()`, the dashboard's Open / Close and the blocks' gripper scale use the gripper's
  full stroke, positions 0 and 255 (they were 1 and 254). Gripper firmware 110 sets both calibrated ends clear of the
  mechanical stops, so the jaws arrive there with a few mA instead of pressing into a stop; on older gripper firmware
  0 and 255 lay inside the stops (flash the gripper to 110 first).
- The first-run check waits up to 15 s for the dashboard to let go of control (it holds it for 5 s after the last
  click, for example on Enable) instead of skipping the step at once.

### Fixed

- The first-run check's small test moves (stage 3) no longer move a joint the way that has no room. On an arm not
  homed yet, the check asks whether the arm rests folded and moves each joint only its free way from that rest pose
  (the robot XML's new `<first_run_move from_rest>`, `+` when missing), never the other way automatically; on a homed
  arm it plans each test move both ways first (joint limits, safety zones, self-collision; nothing moves) and moves
  only a way that passes. A test move refused with "no position read yet — try again" is retried the same way (it was
  taken for blocked and the joint was moved the other way), and the robot's joint test takes its start position from
  the drive's last data reply, so that refusal is rare. The direction question is answered by the + and - signs on the
  joint (+, -, I saw no movement, or show me again: the same move once more, up to 3 times), and the by-hand variant
  asks to turn each joint toward its + sign; the robot XML's `<positive_direction>` words now say where the + sign
  belongs and appear in a backwards FAIL's hint.
- The first-run check's stop test (stage 5) clears a refused plan before it tries the other way (every later move was
  refused `MOTION_ABORTED`); it stops J1 once it has turned 10 deg of its 30 (it stopped at a fixed 0.6 s, when the
  slow, gently accelerating move had barely started, so the stop was never tested) and judges the commanded J1 too (a
  move that did not play is told apart from a joint that did not follow). The dashboard's First run tab showed the
  result line twice.
- The first-run check's Hall-sensor step guides in short steps by the + and - signs on the joint, with a beep through
  the arm at every switch (ON high, OFF low): find the magnet (either way until the sensor switches ON), then three
  times back until OFF and slowly the way the joint homes until ON — the point homing stops at. The three ON points
  must lie within 2 deg. An ON reached turning the other way is said and not counted. The repeat question is gone: it
  asked to turn the joint "the SAME way" and compared the robot's latest edge angles, which read about 30 deg apart on
  a good sensor when the joint was turned the other way or overshot.
- The Gripper tab's Mode toggle sent a command whenever the display updated it to the robot's mode: right after a
  gripper swap a `NO_GRIPPER` error (the executor still had the old tool), control taken for 5 s on opening the tab,
  and a click undone before the robot confirmed it. Only a click sends now.
- After a gripper swap the supervisor logged the planned restart of the executor, the dashboard and the collision
  checker as three errors "stopped unexpectedly"; `tools/restart_gui_and_executor.sh` now leaves a note, and they are
  logged as planned. The swap dialog says the robot answers again within about a minute (it said about 10 s).
- A batch of EXEC trajectory that does not start where the arm is commanded to be (farther than its joints can move
  in one tick) is refused before it moves: the program is dropped and `EXEC_DISCONTINUITY` (3103) is raised. An EXEC
  underrun (the path goes on, but no batch arrived) is logged and counted; it was a silent dead stop. A Stop never
  starts the next command of the stopped program.
- An exact-velocity blend checks the next move's target (joint limits, safety zones, self-collision) before it plans a
  corner speed into it: a next move that fails them made the arm stop dead at the corner from that speed.
- The command check no longer trips on every JOG / EXEC entry when a joint was pushed past its soft limit by hand: a
  joint that starts past it trips only when it is commanded a tolerance further out, as OUT_OF_RANGE does.
- The collision check takes a new baseline after the momentum observer restarts (as `set_payload` makes it do): the
  newly declared payload read as contact on the next move.
- `<jog_defaults>` in system.xml: a speed of 20 (as every API speed since protocol 2) or `nan` was clamped to full
  jog speed, and an acceleration time of `nan` gave the hardest ramp, without a word. A value that is not a finite
  number in its range now gets the default, with a warning naming the field.
- The configuration check no longer warns "kt not found" for a tool without a drive (the Flange, a vacuum or
  pneumatic gripper).
- The MSG gripper files other than the measured `MSG_small_motor_150mm_rail` get its calibration wait (without it
  every 12th homing failed), the two other small-motor files its measured Kt and gains, the large-motor 150 mm file
  its inertia in the right order, and each a `<not_measured>` list that makes the configuration check warn while it
  is active (the medium / large motors' Kt and gains and every variant's jaw travel and mass are placeholders).

- Every 16.4 s the CAN commands fell up to 20 ms behind for about 80 ms (each joint missed 4-5 replies in a row).
  The cause was the SD card: Linux re-tunes it every 16.4 s, about 41 ms of kernel work on whichever core uses
  the card next, the CAN core too, where it held up the CAN send work. `scripts/setup_system.sh` now switches
  the periodic re-tuning off in the Pi 5 device trees (the card still tunes at boot and after a checksum error)
  and runs the card at DDR50 (top speed about 50 MB/s; its wide timing margin needs no periodic re-tuning).
  `--check` reports a device tree a firmware update has replaced. It takes effect after a reboot.
- A CAN dropout of 40-200 ms during homing re-sent the drive's full current limit, so the rest of the homing pushed
  into the endstop at full current (and a freed or Hall-checked joint was energised under the user's hand). RTI now
  records the limits it last sent each drive, and a reconnect re-sends those.
- A homing move that timed out with a joint far from its target carried on, and J4 / J6 then homed in a pose nobody
  checked. A joint more than 2 deg from its target now fails the homing, naming it and how far it was.
- The homing's endstop detection counted high current over the whole approach: a burst early on armed it, and any
  short pause later read as the endstop (a false stall). It now looks at the last 80 ms only.
- The arm check recognised a known arm from one homed joint alone, even when the drive boards said it was a new arm;
  it now needs two joints, and never when the boards say "new".
- An error while the homing question waited left the question open (the dialog kept reopening, Accept was refused),
  and the Joints table kept "homed" after a failed homing.
- The PID tuner sent J1's values to whichever joint was selected: its fields were loaded once. They now reload when
  the joint changes, and Apply refuses fields loaded for another joint or a current limit of 0.
- The dashboard's SW E-STOP button showed each page's own idea of the E-stop: on another page, or after a reload,
  pressing "SW E-STOP" released it. It and Grav Comp now show the robot's state on every page.
- The control box's "Stop all", "Reboot Pi" and "Shutdown" restarted every script in the same pass. "Restart RTI" /
  GUI / HL ask for confirmation, and "Restart RTI" is refused while the arm is enabled.
- The supervisor stopped RTI on any error in its main loop (a UART fault dropped the arm), and started nothing when
  the OLED did not open: both are logged now, and the robot runs on.
- A sound node the robot does not have (`<sound><node>` 7-15) ended RTI at the boot chime after every start; the tune
  is dropped and logged.
- A reset from a refused IP ended the executor; a CAN read error ended RTI (read-first mode, the default) — now it
  reads nothing, the drives go stale and CAN_LOST latches with RTI running.
- A J6 jog stopped after exactly 360 deg with a false self-collision block (the scan stopped at one turn; J6's soft
  range is 458 deg).

- `scripts/check_system.py` passed a Pi on which RTI cannot start. It tried real-time priority 1 (RTI needs 99) and
  reported a refusal as a warning under "no required failures". It now tries 99 (on a core away from RTI's, back to
  normal priority at once), fails on the Pi with the fix, and counts the warnings in its last line. Its CAN lines show
  the bus state and the error counters (the state was cut to "can state ERR", the same for a healthy and a failing
  bus). Run as `python3 scripts/check_system.py`, it now switches to the repo's `.venv` as it always meant to (it
  checked the system Python's packages).
- RTI's refusal to start without real-time priority gave the wrong fix: "run under the service (root)" (the service
  runs as the robot's user) or turning `<realtime_required>` off (the loop then runs late). It now names the Python
  binary, the setup script and the `setcap` command, the `apt upgrade` that removes the capability, or, when RTI's core
  is not available, starting RTI through the service.
- The arm no longer drops a little when it is disabled out of gravity compensation or stops on an error. Drive
  firmware 110 starts its speed loop from zero when it takes over from another mode, so the bare zero-speed hold
  (no current) let the joints fall for about 10 ms before it caught them (0.2-0.4 deg on the elbow and the wrist).
  Once the arm is homed and every joint answers, the hold now carries the gravity model's torque as the drive's
  feedforward current.
- A Stop pressed while the planner was still planning a move was undone by it: the move's plan, finishing after the
  Stop, wrote its end point back, so the next move started from the cancelled move's end (a step at its start).
- A move whose samples hold a NaN or an infinite value, or none at all, is refused (`PLAN_FAIL`, nothing of it sent);
  RTI refuses such a batch too, fails its command and brakes to rest. It used to raise inside RTI's loop and end RTI.
- One client that stopped reading (a suspended PC, a paused script) could block every reply and, through them, a
  Stop: the stop path now tells RTI first and replies after, each client has its own send lock, and a client that
  does not read for 2 s is disconnected.
- A command sent while RTI was not running (during a restart) was kept and run when RTI came back, after the client
  had been told RTI did not answer: such a command now fails at once with `RTI_NOT_RUNNING`.
- A stop, a disable, an error or motors off now also stop a running gripper calibration (it swept on for up to 30 s).
- The error tune after an error in a move plays on the d axis (no torque) instead of q, and a q tune still playing is
  silenced when a move mode begins; a new tune replaces what still waits (a program beeping in a loop queued a minute
  of sound and slowed RTI's other polls).
- A stop of a running program after the executor alone had restarted (`tools/restart_gui_and_executor.sh`, or a
  gripper change) did not brake: the planner numbered its stops from 0 again while RTI kept the highest number it had
  seen and took the new stop for an older one — yet confirmed it at once, so `stop()` returned "ok" while the arm
  played out what it had. The planner now numbers its stops from the clock, so a restarted executor always continues
  above.
- RTI could not start with any gripper file but `MSG_small_motor_150mm_rail`: a gripper without
  `<homing_calibration_wait_s>` gave a NaN calibration wait, and the start-up crashed rounding it (since 2026-10-24).
  An undeclared wait is 2 s again.

- The first-run check's Hall-sensor check (stage 2), its test moves (stage 3) and its by-hand check failed with "the
  check itself failed" when the robot refused to start them; they now report the robot's reason. A test move refused
  one way, for example past a soft limit on a homed arm, is tried the other way.
- The first-run check, found while writing its guide:
  - skipping a button's release or an input's switch-back skips that button or input alone, as it already did at the
    press; stopping the run at a question keeps the results already measured in that step;
  - Ctrl-C while a step works on its own (the setup check, the CAN-bus watch) skips that step instead of ending the
    tool without a report;
  - skipping the homing, or a homing that runs longer than 180 s, stops it (the arm is then not homed); a homing
    failure names its joint;
  - a gripper move that does not finish within 30 s is a FAIL that names it, not "the check itself failed";
  - the stop test warns instead of passing when J1 had not started moving before the stop;
  - by hand: skipping while a joint is being freed skips that joint alone; a joint turned but never held still is not
    reported as an encoder fault; the question says what the other joints do meanwhile (hold, float in freedrive, or
    limp when the arm is disabled).
- An RTI command packet with a value that is not a number (NaN or infinite) ended the robot's control loop, and J2
  and J3 sagged until the drives braked. It is now refused like the other stream checks: the arm brakes to rest along
  its path and `RTI_BAD_VALUE` (6207) latches.
- A joint current beyond what the drive frame carries (±32767 mA, for example a torque given in the wrong unit) was
  sent wrapped around: full current in the opposite direction. Every joint's current is now kept within its `<Ilim>`
  in the robot XML (the drive's own cap, so normal motion is unchanged), with a warning; a current that is not a
  number is sent as 0 mA instead of ending the control loop.
- A CAN error frame (for example a bus-off) was counted as a reply from J1. Error, remote and extended frames are now
  ignored by the reply handling.
- A drive's torque constant (Kt, read at start with `kt_source` auto) was used whatever it was, NaN included. A value
  further than `<kt_tolerance>` (new in `config/system.xml`, 0.3 = ±30 %) from the robot XML's Kt now keeps the XML
  value, the start-up log names both values, and the warning `KT_MISMATCH_WARNING` (2110) shows for that joint (or
  the gripper) until the robot service restarts.
- The command check's warning `COMMAND_JUMP_WARNING` (1208) would have disabled the robot like an error: the error
  system kept its own list of which codes are warnings, and it lacked this one. The list now comes from the error
  catalog, so every code documented as a warning is one.
- A voltage limit above 60000 mV (the most a drive accepts) is clamped to it instead of reaching the drive.
- Every joint brakes when idle, whatever its drive has saved: the robot sends brake at its start and after a joint
  reconnects (in the drive's RAM, never saved). Drive firmware 110 saves brake-or-coast, and a coast saved by anyone
  would have let J2 and J3 drop at every stop, fault, homing idle and flash.
- A drive fault with none of the known causes latched nothing: the joint stopped without a named error. It now latches
  `NOT_CALIBRATED` (2111) when the drive reports its motor not calibrated, else `DRIVE_FAULT` (2112).
- `tools/flash_motor_firmware.py app-reset` waited 2 s for the bootloader, which appears ~8 s after the reset on the
  arm's drives: it always reported "did not answer". It now waits as long as `flash` does.
- `tools/arm_smoke.py` refuses to start, naming the joint, while a joint is past its soft limit: its RTI link test
  holds the current pose, and from a pose left by hand slightly past a soft limit the robot (correctly) refused to
  hold it, half-way through the run.
- The dashboard's Kt values and the gripper's force estimate showed and used each drive's polled Kt, also when the
  robot was using the robot XML's instead. They now show and use the Kt the robot chose at start.
- `grippers/MSG_small_motor_150mm_rail.xml`: `<kt>` 0.174 Nm/A, what its drive reports (it was 0.111, an unverified
  placeholder, 57 % off).
- With the IK engine set to `roboticstoolbox` (not the default), a failed solve came back as an answer — up to 65 cm
  off the target — because the fork reports success as 0 / 1, which the check missed. It is now a failure.

## [1.1.1] - 2026-10-25

### Fixed

- Switching the read-first tick order at runtime (`set_can_read_first()`) no longer opens or closes a socket inside
  the control loop, where it could stall the loop like the loop-delay measurement did: the socket is opened once when
  the robot software starts. If it could not open then, the switch is refused (`RTI_REFUSED`).
- `rti_claim()` and `rti_release()` refused with no PC paired said "sub_state is 'None'"; they now say the session
  is not paired (`rti_connect()` first).

## [1.1.0] - 2026-10-25

### Added

- `RTI_REFUSED` (6026): the real-time controller refused a command; the message gives its reason.

### Changed

- Every command the robot passes to its real-time controller (58 of them: `enable`, `home`, the mode changes,
  `stop`, the jog, gripper and real-time settings, `hall_check`, `free_joint`, `joint_test`, `set_payload`,
  `set_recipe`, the reloads, ...) now replies with the controller's own answer. A refusal raises `CommandRejected`
  with its code and reason (`MODE_REJECTED`, `ENABLE_REJECTED`, `HALL_CHECK_REFUSED`, `FREE_JOINT_REFUSED`,
  `JOINT_TEST_REFUSED`, `RTI_REFUSED`); until now the reply was "ok" and the refusal reached only the activity log.
  No answer within 1 s raises `RTI_NOT_RUNNING`. These replies take about one control tick longer (4 to 8 ms).
  Asking for the mode the robot is already in is still answered "ok".

- The test recordings in `temp_data` (what the measurement scripts in `api_tests` save) are kept to 500 MB together,
  down from 1 GB; the oldest runs are deleted first. On a Pi with a larger SD card, set
  `utility/housekeeping.RECORDINGS_BUDGET_BYTES` back to 1 GB.
- The control loop's delay per joint is measured on request instead of live: the dashboard's RT Diagnostics card has
  a Measure button (3 s), and `tools/loop_delay.py` does the same in a terminal. A separate process records the CAN
  bus and reads the control loop's own timing; the control loop does nothing for it.

### Fixed

- Single control-loop ticks of 8 to 44 ms that latched LOOP_CRITICAL and disabled the arm, now and then and at
  random: the live loop-delay measurement switched a CAN socket filter inside the control loop, and that call waits
  for the operating system's network lock whenever anything else holds it. A Wi-Fi reconnect was the usual trigger.
  The control loop makes no such call any more.

## [1.0.0] - 2026-10-25

### Added

- Full docstrings for the robot control commands (`enable`, `disable`, `home`, `clear_errors`, the mode changes,
  `stop`, `pause`, `resume`, `safety_stop` and its release, the flashing commands, and the control commands): what
  each does in every mode, every code it can be refused with, what it raises, and an example.
- The same for every other public `RobotClient` method (waiting, connection and events, motion settings, jogging,
  I/O, the gripper, status and data, safety and dynamics, the real-time interface, diagnostics and service), and for
  `RTIClient` with its classes and `GripperResult`.

### Changed

- **Every speed share is a percent, and the command protocol is 2.** `set_joint_speed()`, a move's `speed`, `accel`
  and `jerk`, and `jog()`'s speed take a percent: above 0 and at most 100 (0 to 100 for `jog()`), so `1` means 1 %
  and `0.5` half a percent. A value of 1 or less used to be a fraction, so a program asking for "1 %" ran at 100 %;
  `jog()`'s speed was always a fraction. A program that passes fractions must pass percents now. A client and a robot
  of different command protocols refuse each other at connect instead of misreading a speed.
- When the client holding control disconnects, or loses its connection, while moves it queued still run, the robot
  stops the arm as `stop()` does. They used to play to the end with nobody connected. Call `wait_idle()` before
  disconnecting to let them finish.
- A homing that Stop, Disable or another mode interrupts leaves the arm not homed: home it again. The arm used to stay
  marked homed while the joints that had started homing still read as homing.
- Every `rti_connect()` switches the rate limiter, the start-pose check and real-time gravity compensation on, and sets
  the tool speed cap back to its start value. A session used to inherit them switched off from an earlier one, from any
  PC.
- A collision-detection change returns to its start value when the client that made it releases control, loses it or
  disconnects. It used to last until the robot software restarted. `"warn"` and `"stop"` are refused when nothing can
  be checked, and the status reports `"off"` while the safety monitor is off.
- `set_gravity_comp()` is refused while a joint moves or a PC drives the arm in a real-time session: the switch is a
  step in the joints' torque.
- `rti_connect()` is refused outside IDLE mode and the real-time mode it asks for, and while a PC drives the arm; it
  used to end a running claim without braking. `rti_disconnect()` is refused outside IDLE mode, the real-time modes and
  the error state; it used to end a safety stop or a firmware flash and abandon a homing.
- The real-time interface's settings, `set_gripper()`, `set_joint_speed()` and `set_blending()` refuse a value outside
  their range with `BAD_ARGS`. A negative or NaN tool speed cap used to switch the cap off, and a `set_gripper()`
  current of -1 reached the drive as 65535 mA.
- Gripper commands are refused on a robot without a CAN gripper (`NO_GRIPPER`), and the queued ones while the gripper is
  in motor mode (`GRIPPER_MOTOR_MODE`). They used to be accepted and then time out or settle without moving.
- `get_joints()`, `get_pose()` and `get_digital_input()` are refused with `RTI_NOT_RUNNING` while the control loop is
  not running or the robot is flashing, instead of answering old values.
- `set_log_level()` refuses the loggers of the robot's other processes, which it never reached.
- The jog's ramp settings (`set_jog_accel()`, `set_jog_jerk_factor()`, `set_jog_profile()`) take effect once the joint
  is at rest: a longer ramp applied mid-jog could carry the joint past its soft limit. `set_jog_profile()` and
  `set_jog_control_mode()` take any letter case, and the profile also its usual other spellings.
- Arcs, circles and splines ignore the session's default blend (`set_blending()`); one that passes its own blend above 0
  still fails. Every curve used to fail while a default blend was set.
- The Hall sensor check stops by itself 2 minutes after the last `hall_check(True)`, as a freed joint does.
- `calibrate_gripper()` ends when the gripper reports itself calibrated, and drops the gripper's target: the jaws no
  longer move back to an old target 30 s later.
- A gripper command's settle time grows at low speeds (about 30 s at speed 15); a slow full stroke used to fail after
  5 s.
- A first real-time command too far from the arm latches `RTI_START_POSE` instead of `RTI_LINK_LOST`.
- The client's callbacks run on a thread of their own, so a command or a wait inside one works. `on_error()` receives
  the robot's id-less errors, `on_motion_error()` the failures of a lost connection, and a failure a call already
  raised is not raised again by `wait_idle()`. Waits raise `RobotConnectionError` for a lost connection. `connect()`
  refuses a second connect and a connection that never answered as a robot, and starts afresh. A joint number must be a
  whole number.
- The telemetry recipe returns to `"standard"` only when the control loop starts, no longer when the dashboard or
  another process restarts.
- A client that disconnects while its jog runs stops that jog: the robot brakes the joint to rest. The joint used to
  run on until its joint limit.
- `stop()`, `disable()` and an error stop the gripper's jaws where they are. They used to go on to their last target
  and press there.
- `joint_test()` on a homed arm refuses a move past the joint's soft limits, and the other joints hold still during a
  test. They used to float in freedrive.
- `wait_error_reset()` ignores the `NOT_HOMED` warning, which describes a state, not a fault. It never returned on an
  arm that was not homed.
- `set_pid_gains()` refuses an `Ilim` or `vel_lim` above the joint's limit in the robot XML, a negative gain and the
  gripper's drive (`BAD_ARGS`), and refuses to run while the robot homes or the Hall sensor check, a freed joint or a
  joint test runs (`REJECTED`): each relies on the joint's current limit, which the command resets.
- `set_digital_output()` takes only true or false, 1 or 0. The Python client raises `ValueError` for anything else and
  a raw client gets `BAD_ARGS`; the string "false" or "0" used to switch the output on.
- `rti_set_rate_limiter()`, `rti_set_gravity_comp()` and `rti_set_start_pose_check()` refuse anything but true or
  false with `BAD_ARGS`. A raw client's string "true" used to switch these protections off.
- `move_gripper()` refuses a position or speed outside 0 to 255 and a current outside 1 mA to the gripper XML's current
  limit (`BAD_ARGUMENTS`). The values used to wrap at 256, and a current of -1 reached the drive as 65535 mA.
- The control box's isolated outputs start off each time the robot software starts. After a restart, an output that
  had been on used to switch back on by itself.
- `home()`, `enter_flashing_mode()`, `release_safety_stop()` and `exit_flashing_mode()` are refused with `REJECTED`
  when the robot is in a mode they cannot act in: `home()` needs IDLE mode and an enabled robot,
  `enter_flashing_mode()` IDLE mode or the error state, `release_safety_stop()` the motors off, and
  `exit_flashing_mode()` flashing mode. Before, the robot accepted the call and then refused the mode change in its
  activity log only, so a wait timed out. In EXEC mode, `home()` and `enter_flashing_mode()` also cancelled every
  client's program while the arm went on playing the moves the robot already held, and the two releases acted as
  `enter_idle_mode()` in every other mode.
- `take_control()` and `set_force_confirm()` accept only true or false, 1 or 0, or "1" or "0" from a raw client, and
  refuse anything else with `BAD_ARGS`. The JSON string "false" used to read as true, which for `take_control()`
  meant a forced takeover. The Python client always sent a real boolean.
- With the takeover confirmation on, the client that holds control no longer needs the button press for its own
  `take_control(force=True)`.
- A command refused for the robot's mode names the way out of that mode: `clear_errors()` in the error state,
  `release_safety_stop()` with the motors off, `exit_flashing_mode()` while flashing, and waiting while homing.

### Fixed

- `safety_stop()` now stops the gripper's jaws where they are, as `stop()`, `disable()` and an error do.
- A raw client's argument the robot could not read dropped that client's connection, and with it control. It is
  answered `BAD_ARGS` now, a fault on the robot's side `INTERNAL`.
- A gripper command that settled on its position could report code 0, "still moving", so `wait_released_part()` failed
  an open that arrived. It reports 3.
- `rti_set_servo_generator()` stored a gain before it refused a bad look-ahead; the gain then took effect later.
- `set_pid_gains()` is recorded with its values in the activity log, and `joint_test()` checks the current limit in
  force after it.
- `reload_recipes()` without a recipe folder answered "ok"; it answers `RECIPE_DIR`.
- A network that fails silently is noticed in about 11 s on both sides (TCP keepalive); it took minutes, or never with
  nothing to send.
- `set_log_level("rti.handler", "DEBUG")` no longer writes a line for every real-time packet from inside the control
  loop.
- A jog speed that was not a number ran the joint at full speed, and a jog of a joint that does not exist was
  answered "ok" and raised an exception inside the control loop. Both are refused with `BAD_ARGS`.
- `move_gripper(position, current=...)` without a speed sent the current as the speed.
- A dry run of a gripper command moved the jaws. It now checks the command and sends nothing, as for moves.
- In soft real-time mode the robot refused the client's stop, so `RTIClient.stop()` and `MotionFinished` ended the
  session with `RTI_LINK_LOST`. They now end it with a clean stop.
- A callback (`on_status_change()`, `on_motion_complete()`, `on_motion_error()`, `on_error()`) that raised stopped
  the client's receiver: the client counted as disconnected and refused every command, `stop()` included. The
  exception is now printed and the client goes on.
- `reload_zones()` with a malformed `config/system.xml` or gripper XML, and `is_reachable()` with geometry files that
  no longer load, dropped the client's connection. They answer `ZONE_CONFIG` and `SELF_COLLISION_MODEL`.
- `save_joint_walls()` writes the robot XML through a temporary file, so a write that fails, for example on a full SD
  card, leaves the file as it was instead of cut short.
- `safety_stop()` with an error latched switched the motors off for one control tick (4 ms) only: the robot went
  straight back to holding the arm. The motors now stay off until `release_safety_stop()`, and an error that latches
  while they are off no longer switches them on again.
- After almost every restart, one control tick of about 70 ms, a few seconds after homing, latched `LOOP_CRITICAL`
  and disabled the robot. It was Python's garbage collector walking every object the real-time process made while
  starting. Those objects are now frozen before the control loop starts: on the arm, a full collection took 67 ms
  before and 0 ms after. Any collection that still pauses the loop for more than 5 ms is logged in `RTI.log`.
- The dashboard's firmware-flashing override dialog said the motors lose torque within about 5 s. It now shows the
  drive watchdog time from `config/system.xml`, 0.1 s, and says that the joints brake and the gripper coasts.

### Removed

- `RobotClient.rti_set_profile()`. It sent a command the robot no longer has, so every call failed with
  `UNKNOWN_CMD`. Choose the streaming contract with `rti_connect(pc_ip, rate_hz=...)`: with a rate the robot uses the
  soft real-time mode, without one the hard real-time mode.

## [0.10.0] - 2026-10-23

### Added

- `VERSIONING.md`: which version to change for which kind of change, and how a release is made, including the
  documentation.
- `docstrings_guide.md`: how every docstring is written. The documentation's Python API reference is built from the
  `robotclient` docstrings.
- Full docstrings for the motion commands (`move_joints`, `move_pose`, `move_linear`, the arc, circle and spline
  moves and their relative forms, `delay`): every argument with its unit, every per-move setting, what the call
  returns and raises, every error code it can fail with once the robot accepted it, and an example.

### Changed

- Every command has one documented name. Its old names keep working, in Python (the same function) and on the wire
  (the robot maps an old command ID to its command):
  - The relative moves are `move_linear_rel_world` / `move_linear_rel_tool`, and the same for arcs, circles and
    splines. `_rel_wrf` / `_rel_trf` are their other names.
  - The gripper commands start with the verb, as every other command does: `open_gripper`, `close_gripper`,
    `calibrate_gripper`. `gripper_open`, `gripper_close` and `gripper_calibrate` still work.
  - `set_profile` and `set_ik_solver` are the names of their pairs; `set_default_profile` and
    `set_default_ik_solver` still work. `latest_status()` is the new name of `status()`, so that it is not mistaken
    for `get_status()`, which asks the robot.
  - A command's wire ID is its method's name. Fourteen settings were sent under another ID, for example
    `gravity_comp` for `set_gravity_comp` and `jog_set` for `jog`. The robot accepts both IDs. A client from this
    release reads the robot's version when it connects and sends an older robot the IDs it knows, so a program runs
    on either; only a command that did not exist on the older robot is refused there, as before.
- `delay()` refuses a time of 0 or less, or one that is not a finite number, with `INVALID_DURATION`, the moves'
  rule for `duration`. It used to finish after about 8 ms without an error, so `delay(-5)` written for `delay(5)` went
  unnoticed. A G-code `G4 P0` dwell still pauses for nothing (the G-code runner skips it), and a negative `P` is
  refused when the program is read.

### Fixed

- `move_joints(..., dry_run=True)` and `delay(..., dry_run=True)` planned the move and sent it to the robot, so a
  "dry" joint move moved the arm. They now plan and check it and send nothing, as every other move already did.
  Two more ways a dry run reached the robot are closed: a dry-run move with a `zone`, `tolerance` or
  `ruckig_corner` blend was planned and sent as part of the blended chain around it (any move type), and a move
  blended toward a dry-run successor was sent carrying a corner speed into a move that never came. A dry run now
  never joins a chain, and the move before it ends at rest.
- A dry run of `move_pose`, `move_linear`, the relative moves and the arc, circle and spline moves stopped after
  the inverse kinematics, before the timing and the joint-limit, safety-zone and self-collision checks, so it could
  pass a move the robot then refused. Every move's dry run now plans in full and runs every check, then sends
  nothing.
- With `profile="toppra"`, a timing failure on a straight-line or curved move was reported as `PLAN_FAIL`. It is now
  `TOPPRA_INFEASIBLE` or `TOPPRA_UNAVAILABLE`, as on joint moves.
- `move_pose` now has the acceleration check every other move has: a planned motion over the acceleration limit is
  refused with `ACCEL_LIMIT_VIOLATION` instead of being sent.
- The motion docstrings listed `completion_policy` as a per-move setting, which the robot refuses: it is a session
  setting, changed with `set_completion_policy()`. They now name all 13 per-move settings the robot accepts.

## [0.9.0] - 2026-10-22

The first numbered release. The runtime had no version before this one, so this section describes what 0.9.0
contains, then the changes that affect programs written for the earlier, unnumbered code.

### Contents

- **Real-time control loop** at 250 Hz on a core of its own, with real-time scheduling and locked memory. The CAN
  interrupt work has a core of its own too. The loop reads the drives first and sends their commands early in each
  tick.
- **Queued motion (EXEC):** joint, linear, relative and pose moves, with five motion profiles. The default profile is
  jerk-limited. Moves can be blended, and a G-code subset is supported. Pause, resume and stop all brake along the
  planned path. Every move is checked against the joint limits, the safety zones and self-collision before it
  starts. A failed move aborts the program.
- **Real-time streaming:** a hard real-time mode, where a PC sends one target every tick, and a soft mode, where the
  robot interpolates targets sent at a lower rate. Both stop under control and refuse motion the arm cannot do.
- **Safety:**
  - a safety monitor for joint limits, endstops, overspeed, tracking, a buzzing hold, and contact or collision
  - safety zones, with walls you can feel in freedrive
  - freedrive walls at every joint limit
  - self-collision checks in the planner, the monitor and jogging
  - a 100 ms drive watchdog
  - an E-stop channel policy per control box PCB version
- **Dynamics:** gravity compensation, inertia and Coriolis feedforward, a declared payload, and an external torque
  estimate that stays valid while the arm moves.
- **Homing** that recognises the arm and reports each failure with its reason.
- **Tools around the robot:**
  - the web dashboard on port 8081
  - block programming
  - drive firmware updates over CAN
  - a guided first-run check of a newly built robot
  - an activity log, incident recordings and a support bundle
  - a simulated robot for testing without hardware
- **Versioning:**
  - `robot.get_versions()` reports every part's version
  - configuration files carry a format number
  - the three protocols carry a version number each, and the Python client checks them when it connects
  - the robot and gripper XMLs name their hardware revision
  - the runtime declares the drive firmware it supports

### Changed: affects programs written for the earlier code

- **Pose angles.** A pose `[x, y, z, rx, ry, rz]` now means R = Rx(rx) Ry(ry) Rz(rz): about the base X axis by rx,
  then the tool's new Y axis by ry, then its own Z axis by rz. Stored poses, recordings and logs from before keep the
  old angles. Saved block programs in the old format convert when they are read. The Python client takes pose angles
  in radians by default, or in degrees with `angle_unit="deg"`.
- **Pose commands need a declared protocol.** The executor refuses a command that carries pose angles with
  `CLIENT_TOO_OLD` when the client declares no command protocol version, because a client from before 0.9.0 means
  the old angles. The Python client declares it. A client that sends raw JSON adds `"protocol": 1` to each message.
- **Per-joint error keys count from 1.** `J1:...` is the first joint.
- **Hard real-time streaming needs the send time** on every position target, and runs over UDP only. The Python
  client sends it by default.
- **The default EXEC motion profile is jerk-limited.** A joint move with no profile takes about 1.5 times as long as
  with the old trapezoid, while a straight TCP line was measured slightly faster. Pass `profile="trapezoid"` for the
  old timing.
- **A stop in EXEC holds the arm in EXEC** instead of switching to freedrive.
- **The drive watchdog is 100 ms.** It was 5 s. The arm is no longer held about 0.1 s after the runtime stops.
- **Log lines have one format:** `LEVEL | UTC time | tick | logger | message`. Scripts that parse the logs should use
  `utility/logger_setup.parse_line`.

### Known limitations

- This runtime is not a safety-rated system. The E-stop is the safety function.
- The control box board does not report its own version yet. The PCB version is declared in `config/system.xml`.
