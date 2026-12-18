"""The dashboard's Update card (System Info tab, 2026-12-09): install a release of the runtime without a GitHub account.

The user (2026-12-08): users update the robot themselves, pulled, never pushed (D3); from a public download, or by
uploading a file on an isolated network. Their box's own settings survive (D9) and the files from before each update
stay on the box with a report of what changed (2026-12-09).

All the work is done by the updater (updater/rcb_update.py), run here with the system Python, never this dashboard's
.venv (the update may replace it). The card shows its JSON lines:

  Check online       the releases on GitHub (anonymous); "Download and prepare" for one of them
  Upload a bundle    a .rcb file from this computer, then prepare it
  prepare            checks the signature against this box's keys (release/keys) — "I trust this file" installs one
                     without — unpacks it, makes its Python environment, and shows a PREVIEW of what happens to this
                     box's files. Nothing in use changes.
  Restart to apply   the whole service restarts (utility/runtime_restart.py, SERVICE; refused while the arm is
                     ENABLED); the updater installs the update before the runtime starts and checks the first start.
                     If the dashboard does not come back or RTI does not accept its configuration, it goes back by
                     itself.
  Updates on this box  each update's report (the files from before are next to it), and Go back.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from pathlib import Path

from nicegui import ui

import project_paths
from utility import runtime_restart as rr

logger = logging.getLogger("gui")

UPDATER = project_paths.PROJECT_ROOT / "updater" / "rcb_update.py"
SYSTEM_PY = "/usr/bin/python3" if os.path.exists("/usr/bin/python3") else sys.executable
HEAD = "text-sm font-semibold mb-1 text-gray-600 uppercase tracking-wide"
PRE = "font-mono text-xs whitespace-pre-wrap w-full bg-gray-50 p-2 rounded"


def store() -> Path:
    return Path(os.environ.get("RCB_UPDATE_STORE") or (Path.home() / ".local" / "share" / "rcb-runtime"))


async def run_updater(args: list[str], on_msg) -> dict:
    """Run the updater with --json; every message goes to on_msg; returns its result message (made up when it ends
    without one)."""
    proc = await asyncio.create_subprocess_exec(SYSTEM_PY, str(UPDATER), "--json", *args,
                                                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    result = None
    async for raw in proc.stdout:
        line = raw.decode(errors="replace").strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            msg = {"type": "log", "message": line}
        if msg.get("type") == "result":
            result = msg
        on_msg(msg)
    await proc.wait()
    err = (await proc.stderr.read()).decode(errors="replace").strip()
    if result is None:
        result = {"type": "result", "ok": False, "data": {},
                  "message": err.splitlines()[-1] if err else f"the updater ended with {proc.returncode}"}
        on_msg(result)
    return result


def status_text(d: dict) -> str:
    """The card's first line (pure, for tests)."""
    parts = [f"Runtime {d.get('version') or '?'}"]
    inst = d.get("installed")
    parts.append(f"installed by the updater as {inst}" if inst and not str(inst).startswith("git-")
                 else "a git checkout" if d.get("git_checkout") else "not installed by the updater")
    if d.get("pending"):
        parts.append(f"update {d['pending'].get('version')} prepared: Restart to apply")
    if d.get("restore"):
        parts.append(f"a restore of {d['restore'].get('host')}'s save prepared: Restart to apply")
    if d.get("trial"):
        parts.append("the restored box is being checked (its first start)" if d["trial"].get("kind") == "restore"
                     else "the last update is being checked (its first start)")
    if d.get("rollback"):
        parts.append(f"going back at the next start: {d['rollback']}")
    return " — ".join(parts)


def ask_restart(shared_data, title: str, text: str, then=None, who: str = "dashboard (Update card)"):
    """The confirmation, then the whole service's restart (refused while the arm is ENABLED). `then`: an async step
    run first (its result must be ok)."""
    from gui_runtime_restart import refusal

    why = refusal(shared_data)
    if why:
        ui.notify(f"Not now: {why}.", type="warning", timeout=10000)
        return
    with ui.dialog() as dlg, ui.card():
        ui.label(title).classes("text-base font-semibold")
        ui.label(text).classes("text-sm max-w-xl")

        async def go():
            dlg.close()
            if then is not None:
                res = await then()
                if not res.get("ok"):
                    return
            why_now = refusal(shared_data)
            if why_now:
                ui.notify(f"Not now: {why_now}.", type="warning", timeout=10000)
                return
            rr.request(who, target=rr.SERVICE)
            ui.notify("The runtime restarts now. The page reconnects in about a minute; home the arm afterwards.",
                      type="info", timeout=20000)
        with ui.row():
            ui.button("Restart now", on_click=go).props("color=primary")
            ui.button("Not now", on_click=dlg.close).props("flat")
    dlg.open()


def add_update_card(shared_data):
    busy = {"on": False}
    last = {"status": {}}
    refused = {"bundle": None}                           # the last file refused as unsigned (the retry button)

    with ui.card().classes("w-full mt-2"):
        ui.label("Update").classes(HEAD)
        status = ui.label("").classes("text-sm")
        notice = ui.label("").classes("text-xs text-amber-800")
        with ui.row().classes("items-center gap-3 w-full"):
            check_btn = ui.button("Check online", icon="cloud_download").props("dense")
            ui.upload(label="…or upload a bundle (.rcb)", auto_upload=True, max_files=1,
                      on_upload=lambda e: _uploaded(e)).props("accept=.rcb flat dense").classes("w-72")
            trust = ui.checkbox("I trust this file: install it even if no key of this box signed it")
        # Refused as unsigned (2026-12-11): the file is on the box already, so it is offered again here, trusted,
        # instead of a second upload (a bundle is ~300 MB).
        with ui.row().classes("items-center gap-3 w-full") as retry:
            retry_text = ui.label("").classes("text-sm text-amber-800")
            retry_btn = ui.button("I trust this file: install it", icon="verified_user").props("dense")
        releases = ui.column().classes("w-full gap-1")
        stage = ui.label("").classes("text-xs text-gray-600")
        log = ui.log(max_lines=300).classes("w-full h-36 text-xs font-mono")
        with ui.column().classes("w-full gap-1") as ready:
            ready_title = ui.label("").classes("text-sm font-semibold")
            preview = ui.label("").classes(PRE)
            with ui.row().classes("gap-2"):
                apply_btn = ui.button("Restart to apply…", icon="restart_alt").props("color=primary dense")
                cancel_btn = ui.button("Cancel the prepared update").props("flat dense")
        ui.separator().classes("my-2")
        ui.label("Updates on this box").classes(HEAD)
        ui.label("Each update keeps the files from before it and a report of what changed, in "
                 f"{store() / 'updates'}.").classes("text-xs text-gray-500")
        history = ui.column().classes("w-full gap-0")
        report_view = ui.label("").classes(PRE)
        back_btn = ui.button("Go back to the version from before…", icon="undo").props("flat dense color=negative")

    def on_msg(msg):
        log.set_visibility(True)
        kind = msg.get("type")
        if kind == "progress":
            stage.set_text(f"{msg.get('stage', '')}: {msg.get('message', '')}")
            log.push(f"[{msg.get('stage', '')}] {msg.get('message', '')}")
        elif kind == "log":
            log.push(str(msg.get("message", "")))
        elif kind == "result":
            log.push(("OK: " if msg.get("ok") else "FAILED: ") + str(msg.get("message", "")))

    def set_busy(on: bool):
        busy["on"] = on
        for b in (check_btn, apply_btn, cancel_btn, back_btn, retry_btn):
            b.set_enabled(not on)

    async def guarded(coro_fn):
        if busy["on"]:
            ui.notify("The updater is busy", type="warning")
            return
        set_busy(True)
        try:
            await coro_fn()
        except Exception as exc:  # noqa: BLE001
            logger.exception("update card")
            log.push(f"ERROR: {exc}")
        finally:
            set_busy(False)
            await refresh()

    async def refresh():
        msgs = []
        res = await run_updater(["status"], msgs.append)
        d = res.get("data") or {}
        last["status"] = d
        status.set_text(status_text(d) if res.get("ok") else f"The updater cannot say: {res.get('message')}")
        notice.set_text(
            "This runtime is a git checkout (a development box). Installing a release replaces the folder; the "
            "checkout is kept next to it (RCB-Runtime_git-<commit>) and Go back returns to it." if d.get("git_checkout")
            else (f"The last update was rolled back ({d['last_rollback'].get('reason')})." if d.get("last_rollback")
                  else ""))
        pend = d.get("pending")
        ready.set_visibility(bool(pend))
        if pend:
            ready_title.set_text(f"Ready: {pend.get('version')} ({pend.get('ref')}, {str(pend.get('commit'))[:12]})"
                                 f" — prepared {pend.get('prepared')}")
        back_btn.set_visibility(bool(d.get("previous_folder")) and not pend and not d.get("restore"))
        back_btn.set_text("Undo the restore…" if d.get("previous_kind") == "restore"
                          else "Go back to the version from before…")
        history.clear()
        with history:
            for u in d.get("updates") or []:
                with ui.row().classes("items-center gap-2"):
                    ui.button("Report", on_click=lambda u=u: show_report(u["path"])).props("flat dense size=sm")
                    ui.label(f"{u['name']}: {u['status']}").classes("text-xs font-mono")
            if not d.get("updates"):
                ui.label("none yet").classes("text-xs text-gray-500")

    def show_report(path):
        report_view.set_visibility(True)
        try:
            report_view.set_text((Path(path) / "report.txt").read_text(encoding="utf-8"))
        except OSError as exc:
            report_view.set_text(f"cannot read the report: {exc}")

    async def prepare(bundle: str, trusted: bool | None = None):
        """trusted: None = the checkbox decides; True = the person said so for this file (the retry button)."""
        retry.set_visibility(False)
        allow = trust.value if trusted is None else trusted
        args = ["prepare", bundle] + (["--allow-unsigned"] if allow else [])
        res = await run_updater(args, on_msg)
        if res.get("ok"):
            refused["bundle"] = None
            preview.set_text((res.get("data") or {}).get("preview", ""))
            ui.notify(res.get("message", ""), type="positive", timeout=10000)
        else:
            ui.notify(res.get("message", ""), type="negative", timeout=15000)
            if (res.get("data") or {}).get("unsigned") and not allow:
                retry_text.set_text(f"{Path(bundle).name} is not signed by a key this box knows. Install it only if "
                                    f"you trust where the file came from:")
                refused["bundle"] = bundle
                retry.set_visibility(True)

    def retry_trusted():
        if refused["bundle"]:
            return guarded(lambda: prepare(refused["bundle"], trusted=True))

    async def check_online():
        res = await run_updater(["check-online"], on_msg)
        releases.clear()
        if not res.get("ok"):
            return
        with releases:
            rows = (res.get("data") or {}).get("releases") or []
            if not rows:
                ui.label("No release with a bundle on GitHub yet.").classes("text-xs text-gray-500")
            for r in rows[:6]:
                with ui.row().classes("items-center gap-2"):
                    ui.label(f"{r['tag']}{'  (newer)' if r.get('newer') else ''} — {r['name']}, "
                             f"{(r.get('size') or 0) / 1e6:.0f} MB, {r.get('published', '')[:10]}").classes("text-sm")
                    ui.button("Download and prepare",
                              on_click=lambda r=r: guarded(lambda: download_and_prepare(r))).props("dense size=sm")

    async def download_and_prepare(r):
        args = ["download", r["url"]] + (["--sha256-url", r["sha256_url"]] if r.get("sha256_url") else [])
        res = await run_updater(args, on_msg)
        if res.get("ok"):
            await prepare(res["data"]["path"])

    async def _uploaded(event):
        async def work():
            f = getattr(event, "file", None)
            name = Path(f.name if f is not None else event.name).name
            if not name.endswith(".rcb"):
                ui.notify(f"{name} is not a release bundle (.rcb)", type="negative")
                return
            target = store() / "incoming" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if f is not None and hasattr(f, "save"):
                await f.save(target)
            elif f is not None:
                target.write_bytes(await f.read())
            else:                                            # an older NiceGUI
                target.write_bytes(event.content.read())
            log.push(f"uploaded {name} ({target.stat().st_size / 1e6:.0f} MB)")
            await prepare(str(target))
        await guarded(work)

    async def cancel():
        await run_updater(["cancel"], on_msg)

    def go_back():
        if last["status"].get("previous_kind") == "restore":
            title, text = ("Undo the restore?",
                           "Every runtime process stops (the arm goes LIMP: parked or supported; homing is cleared) "
                           "and the runtime folder as it was before the restore is put back. The folder with the save "
                           "put back stays in RCB-Runtime_FAILED.")
        else:
            title, text = ("Go back to the version from before the last update?",
                           "Every runtime process stops (the arm goes LIMP: parked or supported; homing is cleared) "
                           "and the runtime folder from before the last update is put back. What the newer version "
                           "wrote stays in RCB-Runtime_FAILED.")
        ask_restart(shared_data, title, text,
                    then=lambda: run_updater(["rollback", "--reason", "asked from the dashboard"], on_msg))

    check_btn.on_click(lambda: guarded(check_online))
    cancel_btn.on_click(lambda: guarded(cancel))
    retry_btn.on_click(retry_trusted)
    apply_btn.on_click(lambda: ask_restart(
        shared_data, "Install the update now?",
        "Every runtime process stops (the arm goes LIMP: it must be parked or supported; homing is cleared), the "
        "update is installed and the runtime starts again. If it does not start properly it goes back to this "
        "version by itself. The files from before stay on the box with a report."))
    back_btn.on_click(go_back)
    ready.set_visibility(False)
    retry.set_visibility(False)                          # shown after a refusal as unsigned
    back_btn.set_visibility(False)
    log.set_visibility(False)                            # shown once the updater says something
    report_view.set_visibility(False)                    # shown with a report
    ui.timer(0.1, refresh, once=True)
    ui.timer(30.0, refresh)                              # a rollback or a finished check shows up
    return refresh
