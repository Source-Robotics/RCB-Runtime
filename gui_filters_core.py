"""The Tune Filters tab's values and actions: the signal filters of config/filters.xml as a form, and saving them.

No NiceGUI here. The file is read into one set of form values per signal (`read_file`, `form_values`), a filter kind
says which of its parameters it uses (`params_used`), and `apply` writes the form back into the file — the `<filters>`
block only, everything around it kept — and asks the robot to reload it (no restart, no re-home). `reload` alone is
the RT Diagnostics tab's Reload Filters button, for a file edited by hand. The drawing code (nicegui_test.py today)
owns the widgets and says which file.

The rule the whole design rests on: a signal needs as many filter POLES as it has DIFFERENTIATIONS
(utility/signal_filters.py). `SIGNAL_INFO` and `XML_HINTS` say it per signal, on the page and in the file.

Per-joint overrides (`<joint>` elements inside a signal) are not edited here: they are counted for the form and
written back as they were read.

Checked by dummy_test_scripts/test_gui_settings_tabs_core.py against a recording of the page before the split.
"""
import xml.etree.ElementTree as ElementTree

import gui_page_core as page_core
from utility.filter_config import ALL_SIGNALS, default_filter_config
from utility.signal_filters import FILTER_KINDS

# What each signal feeds, and how many filter poles it needs: signal -> (shared-memory field, why).
SIGNAL_INFO = {
    'speed':         ('joint_speed_filtered',        'measured on CAN (0 diffs) — 1 pole is plenty'),
    'accel':         ('joint_acceleration_filtered', '1 diff — its own 2-pole filter measured best on recorded moves (2026-12-23), whatever the speed filter'),
    'jerk':          ('joint_jerk_filtered',         '2 diffs — NEEDS 2 poles (ema2/butter2/savgol). A single ema cannot fix jerk at any tau'),
    'torque':        ('joint_torque_filtered',       'measured (0 diffs) — 1 pole. (torque_external has its own smoothing: the momentum observer)'),
    'tcp_accel':     ('TCP_acceleration_filtered',   'Cartesian accel, built from the FILTERED joint values — once those are filtered, a filter here only adds delay'),
    'gripper_speed': ('gripper_joint_speed_filtered', 'measured (0 diffs) — 1 pole'),
}
KIND_INFO = {       # filter kind -> what it is and which parameters it needs
    'none':    'passthrough (0 poles)',
    'ema':     '1-pole low-pass. Cheapest. needs tau',
    'ema2':    '2-pole (two ema stages). The jerk fix. needs tau',
    'dema':    'lag-REDUCED ema — NOT 2-pole, will not clean jerk. needs tau',
    'sma':     'moving average, linear phase. needs window',
    'butter2': '2-pole Butterworth, flat passband. needs tau',
    'savgol':  'polynomial fit — built for noisy derivatives. needs window + poly',
    'median':  'non-linear: kills lone spikes instead of smearing. needs window',
}
TAU_KINDS = ('ema', 'ema2', 'dema', 'butter2')      # the kinds that use tau
WINDOW_KINDS = ('sma', 'savgol', 'median')          # the kinds that use window (savgol: poly too)
DEFAULT_TAU, DEFAULT_WINDOW, DEFAULT_POLY = 0.0246, 5, 2     # what a field shows when the file gives no value

# A short reminder written next to each signal in the file, so a save does not leave the block bare. The block is
# REGENERATED on save (that is how per-signal edits are applied), so any hand-written comment inside <filters> is
# lost — these put the essential "how many poles does this need" note back. The long tutorial above <filters> is
# kept untouched by the save, and remains the real documentation.
XML_HINTS = {
    'speed':         'measured (0 diffs): 1 pole is plenty',
    'accel':         '1 diff: its own 2-pole filter measured best on moves (2026-12-23), whatever the speed filter',
    'jerk':          '2 diffs: needs 2 POLES (ema2/butter2/savgol) - 1-pole ema cannot fix it at any tau',
    'torque':        'measured (0 diffs): 1 pole. torque_external is smoothed by its observer, not by this',
    'tcp_accel':     'Cartesian accel from the FILTERED joint values: once those are filtered, a filter here only adds delay',
    'gripper_speed': 'measured (0 diffs): 1 pole',
}
SAVED_STATUS = 'Saved and asked RTI to reload — no restart needed'
SAVED_MESSAGE = 'Filters saved & reload requested'
RELOADING_MESSAGE = 'Reloading signal filters from config/filters.xml'


# ── reading the file ──────────────────────────────────────────────

def read_file(path):
    """The file's signal-level settings and its per-joint overrides: ({signal: {"type", "tau", "window", "poly"}},
    {signal: [the raw <joint> elements]}). A signal the file does not have — or all of them, when the file is
    missing or cannot be read — takes the built-in default (utility/filter_config.py). Values are as the file has
    them (text, or None)."""
    vals, overrides = {}, {}
    defaults = default_filter_config()
    root = None
    try:
        if path.exists():
            root = ElementTree.parse(path).getroot()
    except Exception:
        root = None
    for sig in ALL_SIGNALS:
        el = root.find(sig) if root is not None else None
        if el is None:
            d = defaults.get(sig, {'kind': 'none'})
            vals[sig] = {'type': d.get('kind', 'none'), 'tau': d.get('tau'),
                         'window': d.get('window'), 'poly': d.get('poly')}
            overrides[sig] = []
        else:
            vals[sig] = {'type': el.get('type') or 'none',
                         'tau': el.get('tau'), 'window': el.get('window'),
                         'poly': el.get('poly')}
            overrides[sig] = list(el.findall('joint'))
    return vals, overrides


def form_values(value, override_count) -> dict:
    """One signal's settings (`read_file`'s) as the form shows them: `type` (an unknown kind shows as "none"), `tau`,
    `window`, `poly` (the default where the file gives none) and `overrides`, the line that says how many per-joint
    overrides the signal has ("" for none)."""
    return {
        "type": value['type'] if value['type'] in FILTER_KINDS else 'none',
        "tau": float(value['tau']) if value['tau'] not in (None, '') else DEFAULT_TAU,
        "window": int(value['window']) if value['window'] not in (None, '') else DEFAULT_WINDOW,
        "poly": int(value['poly']) if value['poly'] not in (None, '') else DEFAULT_POLY,
        "overrides": f'{override_count} per-joint override(s) — preserved on save' if override_count else '',
    }


def params_used(kind) -> dict:
    """Which parameters the filter kind uses (`tau`, `window`, `poly`: True or False) and its one-line `hint`."""
    return {"tau": kind in TAU_KINDS, "window": kind in WINDOW_KINDS, "poly": kind == 'savgol',
            "hint": KIND_INFO.get(kind, '')}


def loaded_status(path) -> str:
    """The status line after the form was loaded."""
    return f'Loaded {path}' if path.exists() else 'No filters.xml — showing built-in defaults'


# ── reloading and writing the file ────────────────────────────────

def reload(page) -> None:
    """Ask the robot to rebuild its signal filters from config/filters.xml: a hot reload, no restart, no re-home.
    The executor parses the file and hands RTI the spec table (RTI reads no file in its loop); each filter's state
    starts again, so a brief transient (about one filter window) follows. A file that cannot be parsed is refused and
    the filters in force stay."""
    page_core.send(page, lambda robot: robot.reload_filters(), "reload_filters")


def build_xml(form, overrides) -> str:
    """A new <filters> block from the form ({signal: {"type", "tau", "window", "poly"}}, the fields' values), with
    each signal's <joint> overrides written back as they were read: editing a signal's default never drops them."""
    lines = ['<filters>']
    for sig in ALL_SIGNALS:
        c = form[sig]
        kind = c['type']
        attrs = [f'type="{kind}"']
        if kind in TAU_KINDS:
            attrs.append(f'tau="{float(c["tau"]):g}"')
        if kind in WINDOW_KINDS:
            attrs.append(f'window="{int(c["window"])}"')
        if kind == 'savgol':
            attrs.append(f'poly="{int(c["poly"])}"')
        # "--" is illegal inside an XML comment, so a hint containing it would produce a file that cannot be
        # re-read. Guard rather than trust the table.
        hint = XML_HINTS.get(sig, '').replace('--', '-')
        kids = overrides.get(sig, [])
        if kids:
            lines.append(f'    <{sig} {" ".join(attrs)}>')
            for k in kids:
                kattr = ' '.join(f'{a}="{b}"' for a, b in k.attrib.items())
                lines.append(f'        <joint {kattr}/>')
            lines.append(f'    </{sig}>' + (f'   <!-- {hint} -->' if hint else ''))
        else:
            lines.append(f'    <{sig} {" ".join(attrs)}/>'
                         + (f'   <!-- {hint} -->' if hint else ''))
    lines.append('</filters>')
    return '\n'.join(lines)


def apply(page, path, form, overrides) -> dict:
    """Write the form's <filters> block into the file (its documentation header kept) and ask the robot to reload
    it. Returns {"ok", "status", "message"}: the status line and the note for the user. Nothing raises: a failure
    (a field without a number, a file that cannot be written) is `ok` False with the reason in both texts."""
    try:
        new_block = build_xml(form, overrides)
        old = path.read_text(encoding='utf-8') if path.exists() else ''
        # Locate the REAL <filters> element. The file's doc comment quotes "<filters>" in its tutorial, so a plain
        # find() would match inside the comment and shred it. Search backwards from the closing tag instead.
        end = old.rfind('</filters>')
        start = old.rfind('<filters>', 0, end) if end != -1 else -1
        if start != -1 and end != -1:
            # Keep everything around the block (the XML declaration + the big doc comment).
            text = old[:start] + new_block + old[end + len('</filters>'):]
        else:
            text = '<?xml version="1.0" encoding="UTF-8"?>\n' + new_block + '\n'
        # Never write something we cannot read back — a corrupt filters.xml would silently drop RTI to default
        # filters on its next reload.
        ElementTree.fromstring(text)
        path.write_text(text, encoding='utf-8')
        reload(page)
    except Exception as exc:
        return {"ok": False, "status": f'Save FAILED: {exc}', "message": f'Filter save failed: {exc}'}
    return {"ok": True, "status": SAVED_STATUS, "message": SAVED_MESSAGE}
