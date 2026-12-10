"""The dashboard's "Save / restore this box" card (System Info tab, 2026-12-10).

Why (the user, 2026-12-10, "lets do it"): a new Ubuntu or kernel reaches a box as a new card image (D10: no OS updates
in the field), and flashing a card erases it. A save keeps what belongs to this robot and not to the runtime: the
arm's calibration (mastering, the homing references), the settings changed on this box, programs, cell files and the
tools' measurements. The user downloads it to their computer; on the new card they upload it here.

All the work is done by the updater (updater/rcb_update.py save / restore), run like the Update card runs it:

  Save this box       one .tar.gz, downloaded by the browser (the last few also stay in the updater's store, saves/)
  Restore a save      the file is checked and a PREVIEW shows what would be put back; nothing in use changes
  Restart to restore  the whole service restarts (refused while the arm is ENABLED); the save is put back before the
                      runtime starts and the start is checked as after an update. "Undo the restore" (Update card)
                      puts the folder from before back.

The calibration is kept per arm (by the arm's ID), so a save put onto another arm does not move that arm's home: its
table simply has the other arm in it. The settings files have no arm in them: the preview names the arms on both sides.
"""
from __future__ import annotations

import logging
from pathlib import Path

from nicegui import ui

from gui_update_card import HEAD, PRE, ask_restart, run_updater, store

logger = logging.getLogger("gui")


def size_text(n: int) -> str:
    """Sizes for people: a save of settings alone is tens of kB (a test Pi's: 25 kB, 2026-12-10)."""
    return f"{n / 1e6:.1f} MB" if n >= 1e6 else f"{max(1, round(n / 1e3))} kB"


def add_box_save_card(shared_data):
    busy = {"on": False}

    with ui.card().classes("w-full mt-2"):
        ui.label("Save / restore this box").classes(HEAD)
        ui.label("A save is one file with what belongs to this robot and not to the runtime: the arm's calibration "
                 "(mastering, the homing references), the settings changed on this box, programs, cell files and the "
                 "tools' measurements. Logs are not in it. Keep it on your computer: after a new card is flashed, "
                 "restore it here.").classes("text-xs text-gray-600")
        with ui.row().classes("items-center gap-3 w-full"):
            save_btn = ui.button("Save this box", icon="save_alt").props("dense")
            ui.upload(label="…or restore a save (.tar.gz)", auto_upload=True, max_files=1,
                      on_upload=lambda e: _uploaded(e)).props("accept=.gz flat dense").classes("w-72")
        stage = ui.label("").classes("text-xs text-gray-600")
        summary = ui.label("").classes(PRE)
        log = ui.log(max_lines=200).classes("w-full h-28 text-xs font-mono")
        with ui.column().classes("w-full gap-1") as ready:
            ready_title = ui.label("").classes("text-sm font-semibold")
            preview = ui.label("").classes(PRE)
            with ui.row().classes("gap-2"):
                apply_btn = ui.button("Restart to restore…", icon="restart_alt").props("color=primary dense")
                cancel_btn = ui.button("Cancel the restore").props("flat dense")
        saves = ui.column().classes("w-full gap-0")

    def on_msg(msg):
        log.set_visibility(True)
        kind = msg.get("type")
        if kind == "progress":
            stage.set_text(f"{msg.get('stage', '')}: {msg.get('message', '')}")
        elif kind == "log":
            log.push(str(msg.get("message", "")))
        elif kind == "result":
            log.push(("OK: " if msg.get("ok") else "FAILED: ") + str(msg.get("message", "")))

    def set_busy(on: bool):
        busy["on"] = on
        for b in (save_btn, apply_btn, cancel_btn):
            b.set_enabled(not on)

    async def guarded(coro_fn):
        if busy["on"]:
            ui.notify("The updater is busy", type="warning")
            return
        set_busy(True)
        try:
            await coro_fn()
        except Exception as exc:  # noqa: BLE001
            logger.exception("save card")
            log.push(f"ERROR: {exc}")
        finally:
            set_busy(False)
            await refresh()

    async def refresh():
        res = await run_updater(["status"], lambda m: None)
        d = res.get("data") or {}
        rest = d.get("restore")
        ready.set_visibility(bool(rest))
        if rest:
            ready_title.set_text(f"Ready to put back: the save of {rest.get('host')} ({rest.get('saved_at')}, runtime "
                                 f"{rest.get('version')}) — {rest.get('puts_back')} file(s), prepared "
                                 f"{rest.get('prepared')}")
            if not preview.text:
                try:
                    preview.set_text((store() / "restore" / "PREVIEW.txt").read_text(encoding="utf-8"))
                except OSError:
                    pass
        if d.get("git_checkout"):
            stage.set_text("This runtime is a git checkout (a development box): it can be saved, but a save is put "
                           "back only onto a box whose runtime the updater installed (the image, or an update).")
        saves.clear()
        with saves:
            rows = d.get("saves") or []
            if rows:
                ui.label("Saves kept on this box (download them: a card that dies takes them along)").classes(
                    "text-xs text-gray-500 mt-1")
            for s in rows:
                with ui.row().classes("items-center gap-2"):
                    ui.button("Download", on_click=lambda s=s: ui.download.file(s["path"], s["name"])).props(
                        "flat dense size=sm")
                    ui.label(f"{s['name']} ({size_text(s['size'])})").classes("text-xs font-mono")

    async def save():
        res = await run_updater(["save"], on_msg)
        if not res.get("ok"):
            ui.notify(res.get("message", ""), type="negative", timeout=15000)
            return
        data = res.get("data") or {}
        summary.set_visibility(True)
        summary.set_text(data.get("summary", ""))
        ui.download.file(data["path"], data["name"])
        ui.notify(f"Saved {data.get('files')} files ({size_text(data.get('size', 0))}): the browser downloads "
                  f"{data['name']}", type="positive", timeout=10000)

    async def _uploaded(event):
        async def work():
            f = getattr(event, "file", None)
            name = Path(f.name if f is not None else event.name).name
            if not name.endswith((".tar.gz", ".tgz")):
                ui.notify(f"{name} is not a box save (.tar.gz)", type="negative")
                return
            target = store() / "incoming" / f"save-{name}"
            target.parent.mkdir(parents=True, exist_ok=True)
            if f is not None and hasattr(f, "save"):
                await f.save(target)
            elif f is not None:
                target.write_bytes(await f.read())
            else:                                            # an older NiceGUI
                target.write_bytes(event.content.read())
            log.push(f"uploaded {name} ({size_text(target.stat().st_size)})")
            try:
                res = await run_updater(["restore", str(target), "--replace"], on_msg)
            finally:
                target.unlink(missing_ok=True)              # unpacked into the store, or refused
            if res.get("ok"):
                preview.set_text((res.get("data") or {}).get("preview", ""))
                ui.notify(res.get("message", ""), type="positive", timeout=15000)
            else:
                ui.notify(res.get("message", ""), type="negative", timeout=15000)
        await guarded(work)

    async def cancel():
        await run_updater(["cancel"], on_msg)
        preview.set_text("")

    save_btn.on_click(lambda: guarded(save))
    cancel_btn.on_click(lambda: guarded(cancel))
    apply_btn.on_click(lambda: ask_restart(
        shared_data, "Put the save back now?",
        "Every runtime process stops (the arm goes LIMP: it must be parked or supported; homing is cleared), the "
        "save's files are put into the runtime folder and the runtime starts again. If it does not start properly "
        "the folder from before comes back by itself; 'Undo the restore' on the Update card does the same later. "
        "Going back to the runtime version from before the last update is then no longer possible: the folder "
        "kept for that is replaced by the one from before the restore.",
        who="dashboard (Save / restore card)"))
    ready.set_visibility(False)
    summary.set_visibility(False)                        # shown after a save
    log.set_visibility(False)                            # shown once the updater says something
    ui.timer(0.1, refresh, once=True)
    ui.timer(30.0, refresh)
    return refresh
