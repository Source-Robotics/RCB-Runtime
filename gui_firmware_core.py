"""The Firmware tab's values and actions: handing the CAN bus to the flasher, and running the flasher.

No NiceGUI here. Motor-driver firmware goes over CAN (docs/firmware_flashing.md). The tab NEVER opens a CAN socket: it
runs tools/flash_motor_firmware.py as a child process and shows what it reports, which keeps "only RTI transmits
during normal operation" intact and keeps ONE flashing implementation — what the tab runs is what a terminal runs.
The handover itself is RTI's FLASHING mode: RTI stays alive and keeps ticking (E-stop, IO, telemetry) but stops
transmitting.

What is here:

- `values`: one refresh of the tab — the mode, the park readouts, which buttons may be pressed. A status is a
  MEANING (gui_page_core's OK / WARNING / FAULT / OFF, or None for a plain value), never a colour.
- the requests (`park_request`, `enter_request`, `scan_request`, `validate_request`, `flash_request`,
  `update_request`): what a button may do now — a refusal with its text, or the question to ask first, the
  flasher's arguments and the log line.
- the commands to the robot (`move_to_park`, `enter_flashing`, `exit_flashing`).
- the flasher as a child process (`claim`, `run_cli`, `preflight`, `cancel`) and what it reports (`line_event`).
- the firmware images (`save_upload`, `release_options`, `robot_version_options`, `source_args`,
  `robot_source_args`).

The drawing code (nicegui_test.py today) owns the widgets, the dialogs and the tab's log, and passes in the one
flasher session of the dashboard (gui_firmware_session.SESSION) and its page's memory (`new_state`).

The child is deliberately NOT started in a new session: if the dashboard is restarted in the middle of a flash the
child must die with it. An orphaned flasher still transmitting after RTI has left FLASHING mode is the two-transmitter
failure the whole design exists to prevent, whereas a killed one merely leaves the board in its bootloader, which is
recoverable.

Checked by dummy_test_scripts/test_gui_firmware_core.py against a recording of the page before the split.
"""
from __future__ import annotations

import asyncio
import importlib
import json
import math
import os
import signal
import sys

import gui_page_core as page_core

FLASHER_CLI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools", "flash_motor_firmware.py")
LATEST = "__latest__"       # the version option that means "whatever GitHub calls latest"
ROLES = {0: "J1", 1: "J2", 2: "J3", 3: "J4", 4: "J5", 5: "J6", 6: "gripper"}      # CAN node -> what it drives
UNEXPECTED_NODE = "unexpected node"
STALE_TEXT = "stale (RTI stopped)"
NO_BOARDS_TEXT = "none in a bootloader"
INVENTORY_HEADER = f"{'node':<6}{'role':<10}{'driver':<16}{'current':<10}target"

BUSY_TEXT = "A firmware operation is already running"
NOTHING_RUNNING_TEXT = "Nothing is running"
NO_DRIVER_TEXT = "No driver selected"
NO_FILE_TEXT = "Enter the path to a .bin first"
FETCHING_TEXT = "Fetching release list ..."
UPLOADED_TEXT = "Uploaded. Validate it before flashing."
PARK_SENT_TEXT = "Park move commanded — wait for it to finish, then confirm it is parked."
EXIT_LOG = "Taking the bus back — RTI resumes normal traffic"


# ── the firmware images ────────────────────────────────────────────────────────────────────────────────────────

def github_module():
    """tools/firmware_github.py, imported when first asked for.

    Never imported at module level on purpose: the dashboard has to keep starting on a box where tools/ is missing or
    broken. A firmware convenience is not worth a dead GUI.
    """
    tools_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    return importlib.import_module("firmware_github")


def product_options() -> dict:
    """{product id: label} from tools/firmware_github.py, or {} if it cannot be read.

    Not hardcoded: the registry there is the single source of truth for which repository a product maps to. Empty on
    failure rather than a guess — an empty picker is honest, a stale one flashes the wrong image.
    """
    try:
        return {pid: spec["label"] for pid, spec in github_module().FIRMWARE_PRODUCTS.items()}
    except Exception:
        return {}


def can_validate(source) -> bool:
    """`validate` takes a path, so it cannot check a release that has not been downloaded yet. The flash itself still
    validates before erasing anything."""
    return source != "github"


def source_args(source, product, version, file):
    """(flasher arguments, description) for one node's image — `source` is "file", "upload" or "github" —, or
    (None, why not)."""
    if source == "github":
        if not product:
            return None, "Pick a driver first."
        if version and version != LATEST:
            return ["--product", str(product), "--version", str(version)], f"{product} {version}"
        return ["--product", str(product), "--latest"], f"{product} latest"
    path = str(file or "").strip()
    if not path:
        return None, ("Upload a .bin first." if source == "upload" else "Enter the path to a .bin first.")
    return ["--file", path], os.path.basename(path)


def robot_source_args(source, folder, version):
    """(flasher arguments, description) for a whole-robot update — `source` is "dir" or "github" —, or
    (None, why not)."""
    if source == "dir":
        path = str(folder or "").strip()
        if not path:
            return None, "Enter the folder holding the .bin files."
        return ["--dir", path], f"folder {path}"
    if version and version != LATEST:
        return ["--version", str(version)], str(version)
    return ["--latest"], "latest release"


def upload_failed(exc) -> dict:
    """An upload that could not be read or saved, as `save_upload` reports it."""
    return {"ok": False, "log": f"ERROR: could not save the upload: {exc}",
            "message": f"Could not save the upload: {exc}"}


def save_upload(name, data) -> dict:
    """Keep an uploaded .bin on the robot: {"ok": True, "path", "label", "log", "message"}, or `upload_failed`'s
    {"ok": False, "log", "message"}. `path` is what the flasher is pointed at."""
    try:
        path = github_module().save_uploaded_firmware(name, data)
    except Exception as exc:
        return upload_failed(exc)
    return {"ok": True, "path": str(path), "label": f"{path}  ({len(data)} bytes)",
            "log": f"Uploaded {name} -> {path} ({len(data)} bytes)", "message": UPLOADED_TEXT}


async def release_options(product) -> dict:
    """One driver's versions from GitHub, falling back to what is already downloaded:
    {"options": {tag: label} or None, "value": the option to select, "note", "log"}. `options` is None when the list
    could not be made at all (the picker stays as it was)."""
    try:
        github = github_module()
        try:
            releases = await asyncio.to_thread(github.list_releases, product)
            options = {LATEST: "Latest release"}
            for release in releases:
                label = release["tag"]
                if release.get("prerelease"):
                    label += "  (pre-release)"
                if not (release.get("has_manifest") and release.get("has_bin")):
                    label += "  — no firmware asset"
                options[release["tag"]] = label
            return {"options": options, "value": LATEST, "note": f"{len(releases)} release(s) on GitHub.",
                    "log": f"GitHub: {len(releases)} release(s) for {product}"}
        except github.FirmwareFetchError as exc:
            # Egress is firewalled on some boxes (see block_internet.md), so an offline Pi is expected rather than
            # exceptional — show what has already been downloaded instead of just failing.
            cached = [entry for entry in github.list_cached_firmware() if entry["product_id"] == product]
            options = {entry["tag"]: f"{entry['tag']}  (cached)" for entry in cached}
            return {"options": options, "value": next(iter(options), None),
                    "note": (f"GitHub unreachable. {len(cached)} cached release(s) available."
                             if cached else "GitHub unreachable and nothing is cached."),
                    "log": f"GitHub fetch failed: {exc}"}
    except Exception as exc:
        return {"options": None, "value": None, "note": f"Could not list releases: {exc}", "log": f"ERROR: {exc}"}


async def robot_version_options() -> dict:
    """The versions a whole-robot update can take: only tags EVERY product has.

    A robot cannot be updated to a version one of its drivers never shipped, so offering such a tag would just
    produce a preflight failure later. {"result": "ok" | "none_common" | "failed", "options": {tag: label} or None,
    "log", "message"} — `message` is for the person when there is no common version or the list failed.
    """
    try:
        github = github_module()
        per_product = {}
        for product in github.FIRMWARE_PRODUCTS:
            try:
                releases = await asyncio.to_thread(github.list_releases, product)
                per_product[product] = {r["tag"] for r in releases if r.get("has_manifest") and r.get("has_bin")}
            except github.FirmwareFetchError:
                per_product[product] = {e["tag"] for e in github.list_cached_firmware() if e["product_id"] == product}
        common = set.intersection(*per_product.values()) if per_product else set()
        options = {LATEST: "Latest release"}
        for tag in sorted(common, reverse=True):
            options[tag] = tag
        log = f"Whole-robot versions available for ALL drivers: {sorted(common, reverse=True) or 'none'}"
        if not common:
            return {"result": "none_common", "options": options, "log": log,
                    "message": "No single version exists for every driver — update them individually, or use a "
                               "local folder."}
        return {"result": "ok", "options": options, "log": log, "message": ""}
    except Exception as exc:
        return {"result": "failed", "options": None, "log": f"ERROR listing versions: {exc}",
                "message": f"Could not list versions: {exc}"}


# ── the tab's values ───────────────────────────────────────────────────────────────────────────────────────────

def new_state() -> dict:
    """One page's memory of RTI's tick: {"prev_tick", "stale_count", "alive"}. `alive` starts True — RTI is taken to
    be up until a refresh proves otherwise: the safe default demands an explicit FLASHING grant."""
    return {"prev_tick": -1, "stale_count": 0, "alive": True}


def rti_alive(shared, state) -> bool:
    """Is RTI's tick advancing? The tab's own check — the tables' refresh runs at another rate. Two stale reads at
    0.5 s = 1 s without `loop_tick` advancing. It counts: call it once per refresh."""
    tick = int(shared.rti["loop_tick"][0])
    if tick != state["prev_tick"]:
        state["prev_tick"], state["stale_count"] = tick, 0
        return True
    state["stale_count"] += 1
    return state["stale_count"] < 2


def park_state(shared, sys_cfg, joints):
    """(max_gravity_nm, advisory_limit_nm, under_advisory) — DISPLAY ONLY.

    RTI no longer gates on this. Gravity torque says how hard the motors are working, not whether the arm is resting
    on something, and PAR6's own standby pose reads 1.80 Nm against the shipped 1.0 Nm limit — the gate refused the
    correct answer. Entry now needs an explicit human claim instead. The number is still worth showing: it is a
    useful sanity check, just not a verdict.
    """
    g = shared.joint['joint_gravity_torque'][:joints]
    worst = float(max(abs(float(v)) for v in g)) if len(g) else 0.0
    limit = float(sys_cfg.get('maintenance_defaults', {}).get('flash_park_max_gravity_nm', 1.0))
    return worst, limit, worst <= limit


def bus_ours(shared, state):
    """(ok, reason) — mirrors flash_motor_firmware.bus_available().

    The bus is ours in exactly two cases: RTI granted FLASHING, or RTI is not running at all (the recovery path).
    Checking only the mode string would disable every button on a box where the runtime is down — which is when the
    flasher matters most.
    """
    if not state["alive"]:
        return True, ""
    mode = shared.robot_mode.get() or "---"
    if mode == "FLASHING":
        return True, ""
    return False, f"RTI is in {mode} mode and still owns the bus. Hand it over first (step 1)."


def park_pose_deg(xml_cfg):
    """Park pose from the robot XML, in degrees, or None if the robot has none."""
    pose = (xml_cfg or {}).get('park_pose')
    if not pose:
        return None
    return [math.degrees(v) for v in pose]


def node_role(node) -> str:
    """What a CAN node drives ("J1" … "gripper"), for the number in the node field."""
    return ROLES.get(int(node or 0), UNEXPECTED_NODE)


def board_label(board) -> str:
    """A board found in its bootloader, as its chip reads."""
    return f"{board} · {ROLES[board]}" if board in ROLES else str(board)


def values(shared, state, sys_cfg, xml_cfg, joints, busy, source) -> dict:
    """One refresh of the tab. `busy`: a firmware operation runs or is about to (the session's `busy()`); `source`:
    what the image source radio holds.

    Returns the texts as shown and what may be pressed: "mode", "mode_status" (WARNING in FLASHING, else None),
    "park_pose", "gravity", "homed", "homed_status" (OK homed, WARNING not, OFF stale), "park_hint" (WHY the park
    move is unavailable — the reason says what to do instead: home it, or use the override), and the booleans
    "can_park", "can_flash", "can_scan", "can_validate", "can_enter", "can_exit", "cancel_shown".

    It advances the RTI-alive check and remembers its answer for `bus_ours`: call it once per refresh.
    """
    alive = state["alive"] = rti_alive(shared, state)
    mode = shared.robot_mode.get() or "---"
    flashing = mode == "FLASHING"
    worst, _limit, _under = park_state(shared, sys_cfg, joints)
    homed = shared.homed_state.get() or "---"
    pose = park_pose_deg(xml_cfg)
    # Shared memory OUTLIVES the RTI process, so with RTI stopped these are whatever the last run left behind. Saying
    # so is the difference between a readout and a lie.
    if not alive:
        gravity_text, homed_text, homed_status = STALE_TEXT, STALE_TEXT, page_core.OFF
    else:
        gravity_text, homed_text = f"{worst:.2f} Nm", homed
        homed_status = page_core.OK if homed == "HOMED" else page_core.WARNING
    # "Move to park" goes through EXEC, which requires ENABLED + HOMED.
    can_park = bool(pose) and alive and homed == "HOMED" and not flashing
    if not pose:
        park_hint = "no <park_pose> in the robot XML"
    elif not alive:
        park_hint = "RTI is stopped"
    elif flashing:
        park_hint = "already in FLASHING"
    elif homed != "HOMED":
        park_hint = "robot is not homed — park by hand, then override"
    else:
        park_hint = ""
    # The bus is ours on a FLASHING grant OR with RTI stopped — the same rule the flasher enforces, so the buttons
    # cannot promise something the flasher would then refuse.
    ours, _reason = bus_ours(shared, state)
    idle = not busy
    return {
        "mode": mode, "mode_status": page_core.WARNING if flashing else None,
        "park_pose": ", ".join(f"{v:.0f}" for v in pose) + " deg" if pose else "not declared",
        "gravity": gravity_text, "homed": homed_text, "homed_status": homed_status,
        "can_park": can_park and idle, "park_hint": park_hint,
        "can_flash": ours and idle, "can_scan": ours and idle, "can_validate": idle and can_validate(source),
        "can_enter": alive and not flashing and idle, "can_exit": alive and flashing and idle,
        "cancel_shown": not idle,
    }


# ── what a button may do now ───────────────────────────────────────────────────────────────────────────────────

def _question(title, body, ok_text="Continue", level=page_core.WARNING) -> dict:
    """A question to ask before an action: its title, its text, what the confirming button says, and how serious it
    is (None plain, WARNING, FAULT = something can fall or be lost)."""
    return {"title": title, "body": body, "ok_text": ok_text, "level": level}


def park_request(shared, xml_cfg) -> dict:
    """What "Move to park pose" may do now: {"result": "no_pose" | "not_homed" | "ask", "message", "pose",
    "question", "log"}.

    The move goes through move_joints (EXEC), which means the robot must be ENABLED and HOMED. That is not a
    limitation to work around — an unhomed robot has no trustworthy idea where it is, so commanding it to an absolute
    pose is exactly what you must not do. When it cannot be used, the override is the answer.
    """
    pose = park_pose_deg(xml_cfg)
    if pose is None:
        return {"result": "no_pose", "pose": None,
                "message": "This robot declares no <park_pose> in its XML — park it by hand, then confirm."}
    if shared.homed_state.get() != "HOMED":
        return {"result": "not_homed", "pose": pose,
                "message": "Robot is NOT HOMED, so it cannot be moved to an absolute pose. Home it first, or park by "
                           "hand and use the override."}
    pretty = ", ".join(f"{v:.0f}" for v in pose)
    return {"result": "ask", "pose": pose, "message": "", "log": f"Moving to park pose [{pretty}] deg",
            "question": _question("Move the arm to its park pose?",
                                  f"Target (degrees): {pretty}\n\nThe arm will move. Make sure its path is clear.",
                                  ok_text="MOVE", level=None)}


def move_to_park(page, pose) -> None:
    """Send the arm to its park pose (degrees), so it can safely lose torque."""
    page_core.send(page, lambda robot: robot.move_joints(*pose), "move_joints(park)")


def enter_request(parked, force, gravity_nm, sys_cfg) -> dict:
    """What "Hand over bus" may do now: {"result": "refused" | "ask" | "go", "message", "question", "log"}.

    Entering FLASHING requires an explicit claim about the arm (RobotClient.enter_flashing_mode()); there is no
    automatic park test. The override is the one path with no machine-checkable safety net, so it gets a question
    naming the consequence ("ask") rather than a quiet checkbox. `gravity_nm` is for the log line only.
    """
    if not (parked or force):
        return {"result": "refused", "question": None, "log": "",
                "message": "Confirm the arm is parked, or tick the override if it is supported some other way. "
                           "Motors go limp in FLASHING."}
    log = ("Handing bus to the flasher — " + ("OVERRIDE, arm NOT parked" if force else "operator confirmed PARKED")
           + f" (gravity {gravity_nm:.2f} Nm)")
    if not force:
        return {"result": "go", "message": "", "question": None, "log": log}
    question = _question(
        "Override the park requirement?",
        # The drives' watchdog from system.xml (<drive_watchdog_ms>, 100 ms since 2026-10-13).
        f"Every motor will LOSE TORQUE {sys_cfg.get('drive_watchdog_ms', 100) / 1000:g} s after the robot falls "
        "silent on the bus: each drive's watchdog lets go, the joints brake into a slow sag (shorted-phase "
        "brake), the gripper brakes or coasts as its drive is set (the Gripper tab's \"When idle\"). They stay "
        "that way for the whole session — about 25 s per joint.\n\n"
        "If the arm is not parked or physically supported, IT WILL FALL. "
        "Anything it lands on, including a person, is in the way.\n\n"
        "Only continue if you have supported it by other means.",
        ok_text="I HAVE SUPPORTED THE ARM", level=page_core.FAULT)
    return {"result": "ask", "message": "", "question": question, "log": log}


def enter_flashing(page, parked, force) -> None:
    """Ask RTI to go silent on the bus (FLASHING mode), with the person's claim about the arm."""
    page_core.send(page, lambda robot: robot.enter_flashing_mode(parked_confirmed=parked, force=force),
                   "enter_flashing_mode")


def exit_flashing(page) -> None:
    """Take the bus back: RTI resumes normal traffic."""
    page_core.send(page, lambda robot: robot.exit_flashing_mode(), "exit_flashing_mode")


def scan_request(active) -> dict:
    """A scan for boards in their bootloader: {"args", "label", "question"} — a question only for the ACTIVE scan,
    which reboots every driver."""
    if not active:
        return {"args": ["scan", "--no-reset"], "label": "passive scan", "question": None}
    return {"args": ["scan"], "label": "active scan", "question": _question(
        "Active scan reboots every motor",
        "Every driver on the bus is commanded into its bootloader to answer, "
        "so all of them LOSE TORQUE and reboot. They return to their "
        "application ~3 s after the bus goes quiet.\n\n"
        "Takes about 20 s. Use the passive scan if you only want to find a "
        "board left behind by an interrupted flash.")}


def validate_request(file):
    """Validating a .bin without flashing it: {"args", "label"}, or None with no path."""
    if not file:
        return None
    return {"args": ["validate", "--file", str(file)], "label": "validate"}


def flash_request(node, app_node, erase, image_args, described) -> dict:
    """Flashing ONE node: {"args", "label", "question"}. `node` is the bootloader's id, `app_node` the application's
    when it differs (blank = the same), `image_args` / `described` come from `source_args`."""
    node = int(node or 0)
    args = ["flash", "--node", str(node)] + image_args
    if app_node is not None and str(app_node) != "" and int(app_node) != node:
        args += ["--app-node", str(int(app_node))]
    if not erase:
        args.append("--no-erase")
    question = _question(
        f"Flash node {node} ({ROLES.get(node, UNEXPECTED_NODE)})?",
        f"Image: {described}\n"
        f"{'Erases the application first. ' if erase else ''}"
        "The driver reboots and is limp for ~25 s.\n\n"
        "An interrupted flash is NOT a brick — the board waits in its "
        "bootloader and can be flashed again.",
        ok_text="FLASH", level=page_core.FAULT)
    return {"args": args, "label": f"flash node {node}", "question": question}


def update_request(image_args, described, from_node) -> dict:
    """Updating EVERY declared node: {"args", "label", "question"}. `from_node` resumes a run that failed part-way."""
    start = int(from_node or 0)
    question = _question(
        "Update every declared node?",
        f"Target: {described}\n"
        + (f"Resuming from node {start}.\n" if start else "")
        + "\nEach driver reboots in turn and the arm is LIMP for the whole "
          "run — several minutes, not seconds.\n\n"
          "A failure part-way leaves MIXED firmware; the log names the node "
          "to resume from. Homing is invalidated either way.",
        ok_text="UPDATE ALL", level=page_core.FAULT)
    return {"args": ["update-robot"] + image_args + ["--from-node", str(start)],
            "label": f"update robot -> {described}", "question": question}


# ── the flasher, a child process ───────────────────────────────────────────────────────────────────────────────

def claim(session) -> bool:
    """Take the dashboard's one flasher slot, or False when a firmware operation runs or is about to.

    The process alone is NOT a sufficient guard: it only exists after `run_cli`'s first await, so two clicks queued
    close together both saw none and both started a flasher. Disabling the buttons does not help — an event already
    in flight is still delivered, and the two clicks can even come from different browsers. This claims the slot
    SYNCHRONOUSLY: call it with no await between it and `run_cli`, which gives the slot back.
    """
    if session.busy():
        return False
    session.starting = True
    return True


def starting_text(label) -> str:
    """The stage line while the child is being started."""
    return f"{label}: starting"


def command_line(args) -> str:
    """The flasher's command as the tab's log shows it."""
    return f"$ {os.path.basename(FLASHER_CLI)} {' '.join(args)}"


def line_event(line):
    """One line of the flasher's output as an event for the page, or None for nothing to show:

    {"kind": "log", "text"} · {"kind": "boards", "boards": sorted ids} · {"kind": "progress", "fraction", "text"} ·
    {"kind": "result", "ok", "log", "stage", "message"}. A line that is not JSON is shown rather than swallowed.
    """
    if not line:
        return None
    try:
        msg = json.loads(line)
    except ValueError:
        return {"kind": "log", "text": line}
    kind = msg.get("type")
    if kind == "log":
        return {"kind": "log", "text": msg.get("message", "")}
    if kind == "boards":
        return {"kind": "boards", "boards": sorted(msg.get("boards") or [])}
    if kind == "progress":
        fraction = float(msg.get("fraction") or 0.0)
        page, total = msg.get("page"), msg.get("total_pages")
        detail = f"  page {page + 1}/{total}" if page is not None and total else ""
        return {"kind": "progress", "fraction": fraction,
                "text": f"{msg.get('stage', '')}: {msg.get('message', '')}{detail}"}
    if kind == "result":
        ok = bool(msg.get("ok"))
        message = str(msg.get("message", ""))
        return {"kind": "result", "ok": ok, "log": ("OK: " if ok else "FAILED: ") + message,
                "stage": "done" if ok else "failed", "message": message}
    return None


async def run_cli(session, args, on_event) -> None:
    """Run the flasher with `args` and hand what it reports to `on_event`, one event at a time (`line_event`'s, and
    {"kind": "error", "log", "message"} when it could not be run or an event could not be shown). The slot taken by
    `claim` is given back at the end, whatever happened."""
    try:
        proc = session.proc = await asyncio.create_subprocess_exec(
            sys.executable, FLASHER_CLI, *args, "--progress-json",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        async for raw in proc.stdout:     # type: ignore[union-attr]  # typed Optional; asked for as a pipe
            event = line_event(raw.decode(errors="replace").strip())
            if event is not None:
                on_event(event)
        await proc.wait()
        stderr = (await proc.stderr.read()).decode(errors="replace").strip()   # type: ignore[union-attr]  # a pipe
        if proc.returncode not in (0, None) and stderr:
            # Plain-text output goes to stderr in JSON mode, so this is where a crash (as opposed to a clean refusal)
            # shows up.
            on_event({"kind": "log", "text": stderr.splitlines()[-1]})
    except Exception as exc:
        on_event({"kind": "error", "log": f"ERROR: could not run the flasher: {exc}",
                  "message": f"Could not run the flasher: {exc}"})
    finally:
        session.proc = None
        session.starting = False


def cancel(session, log) -> bool:
    """Interrupt the running flasher (SIGINT) — it handles the signal and explains the recoverable state. Any page
    can cancel it. `log(line)` writes the tab's log. False when nothing is running."""
    proc = session.proc
    if proc is None:
        return False
    log("Cancelling — sending SIGINT to the flasher")
    try:
        proc.send_signal(signal.SIGINT)
    except Exception as exc:
        log(f"Could not signal the flasher: {exc}")
    return True


def preflight_log(described) -> str:
    """The log line that opens a preflight."""
    return f"Preflight for a whole-robot update -> {described}"


def blocked_preflight(reason) -> dict:
    """A preflight that was not run because the bus is not ours, as `preflight` reports."""
    return {"rows": [], "lines": [(f"BLOCKED: {reason}", page_core.FAULT)], "ok": False, "estimate": None,
            "log": None}


async def preflight(image_args, from_node) -> dict:
    """Resolve the images and read the inventory WITHOUT flashing.

    Runs the same flasher command with an empty input so its confirmation prompt aborts: the preflight the operator
    sees is literally the preflight the update runs, rather than a second implementation that could disagree with it.

    {"rows": the inventory lines, "lines": [(text, OK or FAULT)], "ok": every node resolved, "estimate": how long the
    arm is limp (a text, None when not ok), "log": the flasher's last line (None when it could not be run)}.
    """
    rows, found, resolved, estimate, log = [], [], False, None, None
    try:
        proc = await asyncio.create_subprocess_exec(
            sys.executable, FLASHER_CLI, "update-robot", *image_args,
            "--from-node", str(int(from_node or 0)),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        out, err = await proc.communicate()
        text = out.decode(errors="replace") + err.decode(errors="replace")
        for line in text.splitlines():
            stripped = line.strip()
            if stripped[:1].isdigit() and len(stripped.split()) >= 4:
                rows.append(line.rstrip())
            elif "page(s), validation" in line:
                found.append("OK  " + stripped)
            elif stripped.startswith("ERROR"):
                found.append(stripped)
        resolved = bool(rows) and not any(p.startswith("ERROR") for p in found)
        if resolved:
            found.append(f"OK  {len(rows)} node(s) resolved — est. {len(rows) * 28 // 60 + 1} min limp")
            estimate = f"~{len(rows) * 28 // 60 + 1} min, arm limp throughout"
        log = text.strip().splitlines()[-1] if text.strip() else "(no output)"
    except Exception as exc:
        found.append(f"ERROR {exc}")
    lines = [(line, page_core.OK if line.startswith("OK") else page_core.FAULT)
             for line in found or ["ERROR could not resolve anything"]]
    return {"rows": rows, "lines": lines, "ok": resolved, "estimate": estimate, "log": log}
