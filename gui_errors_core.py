"""The Errors tab's values: the live error latch (shared memory `error_state`), one block of lines per latched key.

No NiceGUI here, and nothing to send: the tab is read-only (Clear Errors is the status bar's). Each error comes with
what it MEANS (gui_page_core.WARNING or FAULT), never a colour. The drawing code (nicegui_test.py today) owns the
widgets and the colours.

An error's number, title, cause, effect and fix come from the catalog through gui_activity_tab.error_view
(utility/error_catalog.py), the same view the Activity tab uses; that module imports no NiceGUI until its tab is
built.

Checked by dummy_test_scripts/test_gui_readout_tabs_core.py against a recording of the page before the split.
"""
from gui_activity_tab import error_view
from gui_page_core import FAULT, WARNING

NO_ERRORS_TEXT = "No active errors."


def values(shared, fmt_time) -> dict:
    """What the tab shows. `fmt_time(seconds)` is the dashboard's time format.

    `none`: nothing is latched (`text` then says so); else `errors`, one per latched key in the latch's order:
    `status` (WARNING for a warning, FAULT for anything else), `headline` (level, number and code, title, and the
    joint or zone it is about), `detail` (when, the tick, the error's own description) and `notes` (the catalog's
    cause / effect / fix, those it has)."""
    latched = shared.error_state.get_json()
    if latched in (None, "NONE", []):
        return {"none": True, "text": NO_ERRORS_TEXT, "errors": []}
    errors = []
    for error in latched:
        view = error_view(error, fmt_time)
        errors.append({
            "status": WARNING if view["level"] == "warning" else FAULT,
            "headline": (f"{view['level'].upper()}  {view['code']}  {view['title']}"
                         + (f"  ({view['where']})" if view["where"] else "")),
            "detail": f"{view['time']}  tick {view['tick']}  {view['description']}",
            "notes": [f"{name.capitalize()}: {view[name]}" for name in ("cause", "effect", "fix") if view[name]],
        })
    return {"none": False, "text": "", "errors": errors}
