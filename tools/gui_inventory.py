#!/usr/bin/env python3
"""What the dashboard DOES, listed from its source: the base for giving it a new look that works the same.

    .venv/bin/python tools/gui_inventory.py            # the totals, and one line per part of the dashboard
    .venv/bin/python tools/gui_inventory.py --write    # + the full list: TODO/gui_redesign_files/gui_inventory.md

WHY (2026-12-18, TODO/gui_redesign_preparation_plan.md step 1). The dashboard gets a completely new look and layout
that must do exactly what today's does. "The same" then needs a list a program can check, not a memory of the old
page: every command the dashboard can send, every robot value it shows, every signal it sets. This tool writes that
list from the code, and compare() says what one set of GUI files does that another does not.

WHAT IT LISTS, each with its file, line and part of the dashboard (a tab, the status bar, the jog card, a module):
  command        a robot client method called on a robot object (`_exec(lambda r: r.enable(), ...)`, a model's
                 `self._robot`, a tuner's `_guard_client()`)
  value          a shared-memory value read: `shared_data.rti['loop_tick']`, `.motor.get('motor_board_id')`,
                 `.gpio_states[ESTOP_1]`; also through a local name (`rti = shared_data.rti`), a parameter named like
                 a group, a top-level text constant, or the variable of a loop over a table written out in the code
                 (`for name, label in [("disk_size", a), ...]: shared_data.system_info_shms[name]`)
  text           a shared-memory text read: `shared_data.robot_mode.get()`, `.error_state.get_json()`
  write          a shared-memory value or text the GUI itself changes (`... = 1`, `.set("1")`)
  dynamic        a shared-memory read whose key — or group, `getattr(shared_data, seg)` — is worked out at run time
                 (`rti[f"{key}_mode"]`, a key passed in as an argument, a key looked up in a dict): NOT in the value
                 count — read these lines by hand
  handed         shared memory passed on to code OUTSIDE the GUI files (what that code reads is not followed)
  timer          a `ui.timer` / `app.timer`: its interval and what it runs
  event          a browser event wired by name (`.on('mousedown', ...)`)
  class_hook     a CSS class that carries FUNCTION, not look (`rcb-...`: the held jog's keep-alive finds its buttons
                 by `rcb-jog`)
  browser_code   JavaScript the page runs in the browser
  process        a child process started; download / upload: a file handed to or taken from the browser
  widget         every `ui.<kind>(...)`, for the counts per part
  tab / mount    a tab of the page; a GUI module attached to a part (`from gui_x import add_x`)
  lines          a part's number of lines
  unclassified   a robot client method called on an object this tool does not know: add its name to ROBOT_NAMES (a
                 robot) or, for a method name widgets share, to AMBIGUOUS. The net fails on one. Not one: a function
                 of an imported module with a command's name (`page_core.take_control(page)`) — the command is
                 counted where that module sends it —, nor a method of a class imported by name (`Path.home()`).

WHAT IT CANNOT SEE: what a command's arguments are worth, the order of commands, when a control is greyed, what a
child process or the block editor's own server does, values read by code the shared memory is handed to. Those stay
with the behaviour table in the plan and the nets (test_gui_control_surface, test_gui_interaction_contracts).

It reads source with `ast`: nothing of the runtime is imported, no page is built, no shared memory is touched. A
local name for a group (`rti = shared_data.rti`) counts in the function it is set in and the functions inside it; a
parameter counts when it is named like a group or when a call in the same file passes a group to it; a small helper
that reads for its caller (`def _get(seg, key): return seg.get(key)`) counts at each call; a loop's variable only
inside that loop.
"""
from __future__ import annotations

import argparse
import ast
import datetime
import glob
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAIN = "nicegui_test.py"                                   # the page itself
EXTRA_FILES = ("blockly/nicegui_tab.py", "robotclient/dry_run_preview_ui.py")   # GUI code outside gui_*.py
CLIENT = "robotclient/client.py"                           # class RobotClient: its public methods are the commands
REPORT = os.path.join("TODO", "gui_redesign_files", "gui_inventory.md")

# The names GUI code gives a robot client: `lambda r: r.home()`, `robot.enable()`, `self._robot`, `t._client()`.
ROBOT_NAMES = {"r", "robot", "_robot", "_guard_robot", "_client", "_guard_client"}
# Robot client methods whose names buttons, events and processes have too (`read_btn.disable()`, `proc.wait()`): on
# an object that is not a robot they are not commands, and not worth an "unclassified" either.
AMBIGUOUS = {"enable", "disable", "stop", "wait", "connect", "disconnect", "close"}
# The names GUI code gives the shared memory, and the calls that return it (`self._shm()`).
SHM_NAMES = {"shared_data", "shared", "shm", "_shared"}
SHM_CALLS = {"_shm"}

PAGE = "Page"                                              # the page's own code: no tab, no card
# nicegui_test.py's functions that belong to a tab but are written outside its panel, by how their name starts.
OWNERS = (("handle_fw", "Firmware"), ("_fw", "Firmware"), ("refresh_firmware", "Firmware"),
          ("refresh_plots", "Plots"), ("_plot", "Plots"), ("_connect_plot", "Plots"),
          ("refresh_processes", "System Info"))
SAME_KINDS = ("command", "value", "text", "write")         # what compare() holds a new GUI to
PROCESS_CALLS = {"create_subprocess_exec", "create_subprocess_shell", "Popen", "popen"}
BROWSER_CALLS = {"run_javascript", "add_body_html", "add_head_html", "add_css"}
# The widget kinds counted per part in the report.
WIDGET_GROUPS = (("buttons", {"button"}),
                 ("inputs", {"number", "input", "select", "slider", "switch", "toggle", "checkbox", "radio",
                             "joystick", "upload", "textarea"}),
                 ("tables", {"table"}),
                 ("charts", {"echart", "scene", "interactive_image"}),
                 ("dialogs", {"dialog"}))


def gui_files(root: str = ROOT) -> list[str]:
    """The dashboard's files, repo-relative: the page, every gui_*.py, and the GUI code kept in two packages."""
    found = sorted(os.path.basename(p) for p in glob.glob(os.path.join(root, "gui_*.py")))
    return [MAIN] + found + [f for f in EXTRA_FILES if os.path.exists(os.path.join(root, f))]


def robot_commands(root: str = ROOT) -> set[str]:
    """The robot client's public methods (class RobotClient in robotclient/client.py), read from its source."""
    with open(os.path.join(root, CLIENT), encoding="utf-8") as handle:
        tree = ast.parse(handle.read())
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "RobotClient":
            return {m.name for m in node.body
                    if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and not m.name.startswith("_")}
    raise ValueError(f"no class RobotClient in {CLIENT}")


def terminal(node) -> str | None:
    """The last name of an expression: `r` -> r, `self._robot` -> _robot, `t._client()` -> _client."""
    if isinstance(node, ast.Call):
        return terminal(node.func)
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    return None


def _const_str(node) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _text(node, limit: int = 70) -> str:
    """A node's source on one line, cut at `limit` characters."""
    out = " ".join(ast.unparse(node).split())
    return out if len(out) <= limit else out[:limit - 1] + "…"


def ui_kind(expr):
    """`ui.card().classes("x")` -> ("card", the `ui.card()` call); (None, None) when the chain does not start at ui."""
    while isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute):
        if isinstance(expr.func.value, ast.Name):
            return (expr.func.attr, expr) if expr.func.value.id == "ui" else (None, None)
        expr = expr.func.value
    return None, None


def _with_kind(node):
    """The ui kind a `with` block opens (its first item), or (None, None)."""
    if isinstance(node, ast.With) and node.items:
        return ui_kind(node.items[0].context_expr)
    return None, None


def _first_label(node) -> str | None:
    """The text of the first `ui.label("...")` in a block: what a card is called on the page."""
    labels = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and ui_kind(sub) == ("label", sub) and sub.args and _const_str(sub.args[0]):
            labels.append((sub.lineno, sub.col_offset, sub.args[0].value))
    return min(labels)[2] if labels else None


def _owner(name: str) -> str | None:
    for start, part in OWNERS:
        if name.startswith(start):
            return part
    return None


def page_parts(tree):
    """The page file's parts -> (spans, tabs): spans = [(first line, last line, part)], tabs = [(title, icon, line)].

    A part is a top-level card (named by its first label: "Status", "Jog"), a tab's panel, a tab's block in a refresh
    function (`if _tab == 'Motor':`) or a function OWNERS gives to a tab. Everything else is the page's own (PAGE).
    """
    spans, tabs, titles = [], [], {}

    def function_spans(node):
        owner = _owner(node.name)
        if owner:
            spans.append((node.lineno, node.end_lineno, owner))
        for sub in node.body:                               # `if _tab == 'Motor':` — that tab's part of a refresh
            if (isinstance(sub, ast.If) and isinstance(sub.test, ast.Compare) and len(sub.test.ops) == 1
                    and isinstance(sub.test.ops[0], ast.Eq) and isinstance(sub.test.left, ast.Name)):
                title = _const_str(sub.test.comparators[0])
                if title in titles.values():
                    spans.append((sub.lineno, sub.end_lineno, title))

    for node in tree.body:
        kind, _ = _with_kind(node)
        if kind == "tabs" and not titles:                   # the page's tab bar: `tab_x = ui.tab('Title', icon=...)`
            for sub in ast.walk(node):
                if isinstance(sub, ast.Assign) and len(sub.targets) == 1 and isinstance(sub.targets[0], ast.Name):
                    tab_kind, tab_call = ui_kind(sub.value)
                    title = _const_str(tab_call.args[0]) if tab_kind == "tab" and tab_call.args else None
                    if title:
                        icon = next((_const_str(k.value) for k in tab_call.keywords if k.arg == "icon"), None)
                        titles[sub.targets[0].id] = title
                        tabs.append((title, icon or "", sub.lineno))
        elif kind == "card":
            spans.append((node.lineno, node.end_lineno, _first_label(node) or PAGE))
        elif kind == "tab_panels":
            for child in node.body:
                child_kind, child_call = _with_kind(child)
                if child_kind == "tab_panel" and child_call.args and isinstance(child_call.args[0], ast.Name):
                    name = child_call.args[0].id
                    spans.append((child.lineno, child.end_lineno, titles.get(name, name)))
                elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    function_spans(child)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            function_spans(node)
    return spans, tabs


def part_of(line: int, spans, default: str = PAGE) -> str:
    """The part a line belongs to: the smallest span around it."""
    best = None
    for first, last, part in spans:
        if first <= line <= last and (best is None or last - first < best[0]):
            best = (last - first, part)
    return best[1] if best else default


def _is_shm(node, whole) -> bool:
    """Is this expression the shared memory: `shared_data`, `self.shared`, `self._shm()`, a name bound to one."""
    if isinstance(node, ast.Call):
        return terminal(node.func) in SHM_CALLS
    if isinstance(node, ast.Name):
        return node.id in SHM_NAMES or node.id in whole
    if isinstance(node, ast.Attribute):
        return node.attr in SHM_NAMES
    return False


def _group_expr(node, whole) -> str | None:
    """The group an expression names by itself: `shared_data.rti`, `getattr(shared_data, "rti", {})`; else None."""
    if isinstance(node, ast.Attribute) and _is_shm(node.value, whole):
        return node.attr
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr"
            and len(node.args) >= 2 and _is_shm(node.args[0], whole) and _const_str(node.args[1])):
        return node.args[1].value
    return None


def _scope_of(node, parents):
    """The function (or the module) a node is written in."""
    while id(node) in parents:
        node = parents[id(node)]
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.Module)):
            break
    return node


def _bound_group(node, whole, bound, parents):
    """(group, how) for an expression that is a shared-memory group, also through a local name; (None, None) if not.

    A name is looked up in the function it is used in, then in the functions around that one, then in the module.
    """
    group = _group_expr(node, whole)
    if group:
        return group, "direct"
    if isinstance(node, ast.Name):
        scope = node
        while True:
            scope = _scope_of(scope, parents)
            if (id(scope), node.id) in bound:
                return bound[(id(scope), node.id)]
            if id(scope) not in parents:                    # the module: nothing further out
                break
    return None, None


def _shm_aliases(tree, groups, parents, helpers):
    """The file's other names for the shared memory -> (whole, bound).

    whole: names for the shared memory itself (`shm = self._shm()`, a parameter a call in this file passes it to),
    for the whole file. bound: {(id of a function or of the module, name): (group, how)}, seen from there inwards:
      how "direct"  `rti = shared_data.rti`, `rti = getattr(shared_data, "rti", {})`, or a parameter a call in this
                    file passes that group to (`def readout(seg): ...` with `readout(shared_data.rti)`; the function
                    defined once in the file, and not one of `helpers`, whose reads are taken at their call);
      how "param"   a parameter named exactly like a group (`def question_now(rti, joint_num)`): a guess, so a key
                    that is not fixed is not reported for it.
    """
    whole, bound = set(), {}
    assigns = [n for n in ast.walk(tree) if isinstance(n, ast.Assign) and len(n.targets) == 1
               and isinstance(n.targets[0], ast.Name)]
    for node in assigns:
        if _is_shm(node.value, whole) and not isinstance(node.value, ast.Name):
            whole.add(node.targets[0].id)
    for node in assigns:
        group = _group_expr(node.value, whole)
        if group:
            bound[(id(_scope_of(node, parents)), node.targets[0].id)] = (group, "direct")
    functions, count = {}, {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions[node.name] = node
            count[node.name] = count.get(node.name, 0) + 1
            for arg in node.args.args + node.args.kwonlyargs:
                if arg.arg in groups:
                    bound.setdefault((id(node), arg.arg), (arg.arg, "param"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
             and count.get(n.func.id) == 1 and n.func.id not in helpers]
    for _ in range(2):                                      # twice: a function that passes its parameter on
        for call in calls:
            target = functions[call.func.id]
            names_ = [a.arg for a in target.args.args]
            pairs = list(zip(names_, call.args)) + [(k.arg, k.value) for k in call.keywords if k.arg in names_]
            for name, value in pairs:
                if _is_shm(value, whole):
                    whole.add(name)
                else:
                    group, how = _bound_group(value, whole, bound, parents)
                    if group and how == "direct":
                        bound[(id(target), name)] = (group, "direct")
    return whole, bound


def shm_groups(tree) -> set[str]:
    """The shared-memory groups a file reads by key through the shared memory itself: `shared_data.<group>['key']`."""
    groups = set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute)
                and _is_shm(node.value.value, set()) and _const_str(node.slice)):
            groups.add(node.value.attr)
    return groups


def _file_constants(tree):
    """What a key that is a NAME can stand for -> (strings, renamed, tables).

    strings: the file's top-level `NAME = "text"`; renamed: {Y: X} for `import X as Y`; tables: {name: the list or
    tuple} for a name bound exactly once to a list or tuple written out in the code (a table a loop runs over).
    """
    strings = {n.targets[0].id: n.value.value for n in tree.body
               if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)
               and _const_str(n.value) is not None}
    renamed, tables, seen = {}, {}, {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            renamed.update({a.asname: a.name for a in node.names if a.asname})
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            seen[name] = seen.get(name, 0) + 1
            if isinstance(node.value, (ast.Tuple, ast.List)):
                tables[name] = node.value
    return strings, renamed, {name: table for name, table in tables.items() if seen[name] == 1}


def _table_column(target, table, name: str) -> list[str]:
    """The texts `name` takes in `for <target> in <table>`, the table written out in the code; [] when not all texts.

    `for key, label in (("a", x), ("b", y))` with name "key" -> ["a", "b"].
    """
    if not isinstance(table, (ast.Tuple, ast.List)):
        return []
    names = target.elts if isinstance(target, (ast.Tuple, ast.List)) else [target]
    for position, item in enumerate(names):
        if isinstance(item, ast.Starred):                  # `*rest` before the name: its position is not fixed
            return []
        if isinstance(item, ast.Name) and item.id == name:
            texts = []
            for row in table.elts:
                if len(names) == 1:
                    cell = row
                else:
                    cell = row.elts[position] if isinstance(row, (ast.Tuple, ast.List)) and position < len(
                        row.elts) else None
                texts.append(_const_str(cell))
            return texts if texts and all(text is not None for text in texts) else []
    return []


def _loop_texts(key, parents, tables) -> list[str]:
    """The texts a key takes when it is the variable of a loop AROUND it that runs over a written-out table.

    `for name, label in [("disk_size", a), ("disk_used", b)]: shm.info[name]` -> ["disk_size", "disk_used"]; a loop
    over a name bound once to such a table counts too. [] when the key is anything else.
    """
    if not isinstance(key, ast.Name):
        return []
    node = key
    while id(node) in parents:
        node = parents[id(node)]
        loops = [node] if isinstance(node, ast.For) else getattr(node, "generators", [])
        for loop in loops:
            table = tables.get(loop.iter.id) if isinstance(loop.iter, ast.Name) else loop.iter
            texts = _table_column(loop.target, table, key.id)
            if texts:
                return texts
    return []


def _reader_helpers(tree):
    """The file's small functions that read shared memory FOR their caller -> ({name: (source, key, kind)}, nodes).

    source / key: the positions of the two parameters; kind "key": the body reads `source.get(key)` or `source[key]`
    (`def _get(seg, key): return seg.get(key)`); kind "attr": it reads `getattr(source, key)`
    (`def _get(shared, name): return getattr(shared, name).get()`). A call `_get(rti, "home_offset_used")` is then a
    read of that value. Any function of that shape is listed; only a call that passes shared memory counts.
    nodes: the ids of those reads in the helpers' bodies (taken at the calls, so not reported again there).
    """
    helpers, nodes = {}, set()
    for func in ast.walk(tree):
        if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        names_ = [a.arg for a in func.args.args]
        for node in ast.walk(func):
            pair = None
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get"
                    and node.args):
                pair = (node.func.value, node.args[0], "key")
            elif isinstance(node, ast.Subscript):
                pair = (node.value, node.slice, "key")
            elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr"
                  and len(node.args) >= 2):
                pair = (node.args[0], node.args[1], "attr")
            if (pair and isinstance(pair[0], ast.Name) and isinstance(pair[1], ast.Name)
                    and pair[0].id in names_ and pair[1].id in names_ and pair[0].id != pair[1].id):
                helpers[func.name] = (names_.index(pair[0].id), names_.index(pair[1].id), pair[2])
                nodes.add(id(node))
    return helpers, nodes


def scan_source(source: str, path: str, commands, groups=(), modules=None, page: bool = False,
                known=()) -> list[dict]:
    """One file's finds: [{"kind", "name", "file", "line", "part", "detail"}], in line order.

    commands: the robot client's method names; groups: the shared-memory group names (for parameters named like one);
    modules: {module name: file} of the GUI files, to see which one a part attaches; page: split the file into the
    page's parts (page_parts) — any other file is one part, named by its path; known: the functions and classes the
    GUI files define (shared memory passed to one of those is not "handed" to outside code).
    """
    tree = ast.parse(source)
    modules = modules or {}
    spans, tabs = page_parts(tree) if page else ([], [])
    parents = {id(child): node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    helpers, helper_nodes = _reader_helpers(tree)
    whole, bound = _shm_aliases(tree, set(groups), parents, helpers)
    strings, renamed, tables = _file_constants(tree)
    finds = []

    def add(kind, name, node, detail=""):
        finds.append({"kind": kind, "name": name, "file": path, "line": node.lineno,
                      "part": part_of(node.lineno, spans) if page else path, "detail": detail})

    def group_of(node):
        """(group, how) for an expression that is a shared-memory group (_bound_group); else (None, None)."""
        return _bound_group(node, whole, bound, parents)

    def fixed_key(node):
        """A key the source fixes: a text, a top-level text constant, or an index constant (`ESTOP_1`); else None."""
        if _const_str(node) is not None:
            return node.value
        if isinstance(node, ast.Name):
            if node.id in strings:
                return strings[node.id]
            name = renamed.get(node.id, node.id)
            if re.fullmatch(r"[A-Z][A-Z0-9_]*", name):
                return name
        return None

    written = set()                                         # the subscripts an assignment stores into
    for node in ast.walk(tree):
        targets = (node.targets if isinstance(node, ast.Assign)
                   else [node.target] if isinstance(node, (ast.AugAssign, ast.AnnAssign)) else [])
        for target in targets:
            for leaf in (target.elts if isinstance(target, (ast.Tuple, ast.List)) else [target]):
                while isinstance(leaf, ast.Subscript):
                    written.add(id(leaf))
                    leaf = leaf.value

    for title, icon, line in tabs:
        finds.append({"kind": "tab", "name": title, "file": path, "line": line, "part": title, "detail": icon})

    # the names `import x` / `import x as y` bind: modules — `page_core.take_control(page)` calls a module's function;
    # and the names `from x import Name` binds: classes and functions — `Path.home()` (gui_update_card.py, 2026-12-19).
    # A robot client is made at run time, never imported, so neither is one.
    imported = {(alias.asname or alias.name).split(".")[0] for node in ast.walk(tree)
                if isinstance(node, (ast.Import, ast.ImportFrom)) for alias in node.names}
    file = {"add": add, "group_of": group_of, "fixed_key": fixed_key, "commands": commands, "whole": whole,
            "known": set(known), "groups": set(groups), "helpers": helpers, "helper_nodes": helper_nodes,
            "imported": imported}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in modules:
            add("mount", modules[node.module], node, ", ".join(a.name for a in node.names))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in modules:
                    add("mount", modules[alias.name], node, "the module")
        elif isinstance(node, ast.Subscript):
            group, how = group_of(node.value)
            kind = "write" if id(node) in written else "value"
            key = fixed_key(node.slice) if group else None
            if key:
                add(kind, f"{group}.{key}", node)
            elif group and how == "direct":
                texts = _loop_texts(node.slice, parents, tables)
                for text in texts:
                    add(kind, f"{group}.{text}", node, "the variable of a loop over a table")
                if not texts:
                    add("dynamic", f"{group}[{_text(node.slice, 50)}]", node)
        elif isinstance(node, ast.Call):
            _scan_call(node, file)
    for part, count in _part_lines(source, spans, None if page else path).items():
        finds.append({"kind": "lines", "name": part, "file": path, "line": 0, "part": part, "detail": str(count)})
    finds.sort(key=lambda f: (f["line"], f["kind"], f["name"]))
    return finds


def _part_lines(source: str, spans, whole_file) -> dict:
    """{part: its number of lines}: the page's lines by their part, or one entry for a file that is one part."""
    total = source.count("\n") + (0 if source.endswith("\n") or not source else 1)
    if whole_file is not None:
        return {whole_file: total}
    counts = {}
    for line in range(1, total + 1):
        part = part_of(line, spans)
        counts[part] = counts.get(part, 0) + 1
    return counts


def _scan_call(node, file) -> None:
    """The finds of one call (scan_source's inner step; `file` holds scan_source's helpers and the file's names)."""
    add, group_of, fixed_key = file["add"], file["group_of"], file["fixed_key"]
    commands, whole, known = file["commands"], file["whole"], file["known"]
    func = node.func
    name = terminal(func)
    if isinstance(func, ast.Name):
        if name in PROCESS_CALLS:
            add("process", name, node, _text(node))
        if (name == "getattr" and len(node.args) >= 2 and _is_shm(node.args[0], whole)
                and _const_str(node.args[1]) is None and id(node) not in file["helper_nodes"]):
            add("dynamic", f"getattr(the shared memory, {_text(node.args[1], 40)})", node)   # the GROUP is not fixed
        source_at, key_at, how = file["helpers"].get(name, (0, 0, None))
        if how and len(node.args) > max(source_at, key_at):                 # `_get(rti, "home_offset_used")`
            key = fixed_key(node.args[key_at])
            group = group_of(node.args[source_at])[0]
            if how == "key" and group and key:
                add("value", f"{group}.{key}", node, f"through {name}()")
            elif how == "attr" and key and _is_shm(node.args[source_at], whole) and key not in file["groups"]:
                add("text", key, node, f"through {name}()")
    elif isinstance(func, ast.Attribute):
        receiver = func.value
        on_ui = isinstance(receiver, ast.Name) and (receiver.id in ("ui", "app") or receiver.id in file["imported"])
        if name in commands:
            if terminal(receiver) in ROBOT_NAMES:
                add("command", name, node)
            elif name not in AMBIGUOUS and not on_ui:
                add("unclassified", name, node, _text(node))
        if name in ("get", "get_json"):
            group, how = group_of(receiver)
            key = fixed_key(node.args[0]) if node.args and name == "get" else None
            if group and key:
                add("value", f"{group}.{key}", node)
            elif group and how == "direct" and not node.args:
                add("text", group, node)
            elif group and how == "direct":
                add("dynamic", f"{group}.get({_text(node.args[0], 50)})", node)
        elif name == "set" and isinstance(receiver, ast.Attribute) and _is_shm(receiver.value, whole):
            add("write", receiver.attr, node, _text(node))
        elif name == "timer" and on_ui and node.args:
            add("timer", _text(node.args[0], 30), node, _text(node.args[1], 60) if len(node.args) > 1 else "")
        elif name == "on" and node.args:
            add("event", fixed_key(node.args[0]) or _text(node.args[0], 30), node)
        elif name == "classes":
            for arg in node.args:
                for hook in re.findall(r"\brcb-[\w-]+", _const_str(arg) or ""):
                    add("class_hook", hook, node)
        elif name in PROCESS_CALLS or (name in ("run", "check_output", "check_call", "call")
                                       and terminal(receiver) == "subprocess"):
            add("process", name, node, _text(node))
        if on_ui and receiver.id == "ui":
            if name in ("download", "upload"):
                add(name, name, node, _text(node))
            elif name in BROWSER_CALLS:
                add("browser_code", name, node)
            if name != "timer":
                add("widget", name, node)
    if name in ("getattr", "hasattr", "isinstance"):
        return
    for arg in list(node.args) + [k.value for k in node.keywords]:      # shared memory passed on
        group, how = group_of(arg)
        handed = "all of it" if _is_shm(arg, whole) else group if how == "direct" else None
        if handed and name not in known:                    # to outside code: what it reads is not followed
            add("handed", name or _text(func, 30), node, handed)
        elif group and how == "direct" and isinstance(arg, ast.Attribute) and group not in file["groups"]:
            add("text", group, node, f"handed to {name}()")     # a text (not a group) given to a GUI function


def scan(root: str = ROOT, files=None) -> list[dict]:
    """Every find of `files` (default: the dashboard, gui_files()), the page first."""
    files = list(files) if files is not None else gui_files(root)
    commands = robot_commands(root)
    sources = {}
    for path in files:
        with open(os.path.join(root, path), encoding="utf-8") as handle:
            sources[path] = handle.read()
    modules = {path[:-3].replace("/", "."): path for path in files}
    groups, known = set(), set()
    for source in sources.values():
        tree = ast.parse(source)
        groups |= shm_groups(tree)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                known.add(node.name)
            elif isinstance(node, ast.ImportFrom) and node.module in modules:
                known.update(a.asname or a.name for a in node.names)
    finds = []
    for path in files:
        finds += scan_source(sources[path], path, commands, groups, modules, page=(path == MAIN), known=known)
    return finds


def names(finds, kind: str) -> set[str]:
    """The distinct names of one kind of find."""
    return {f["name"] for f in finds if f["kind"] == kind}


def compare(old, new, accepted=()) -> dict:
    """What `old` does that `new` does not -> {kind: [names]}, for the kinds in SAME_KINDS; empty lists = the same.

    old, new: finds (scan()). accepted: "kind:name" strings for what was dropped on purpose ("command:beep").
    """
    accepted = set(accepted)
    return {kind: sorted(name for name in names(old, kind) - names(new, kind) if f"{kind}:{name}" not in accepted)
            for kind in SAME_KINDS}


def parts(finds) -> list[dict]:
    """One row per part, the page's parts first (in page order), then the modules: its counts, and where it shows."""
    order, rows = [], {}
    for f in finds:
        if f["part"] not in rows:
            order.append(f["part"])
            rows[f["part"]] = {"part": f["part"], "file": f["file"], "lines": 0, "shown_in": set(),
                               "command": set(), "value": set(), "text": set(), "write": set(), "timer": 0,
                               **{group: 0 for group, _ in WIDGET_GROUPS}}
    for f in finds:
        row = rows[f["part"]]
        if f["kind"] == "lines":
            row["lines"] += int(f["detail"])
        elif f["kind"] in ("command", "value", "text", "write"):
            row[f["kind"]].add(f["name"])
        elif f["kind"] == "timer":
            row["timer"] += 1
        elif f["kind"] == "widget":
            for group, kinds in WIDGET_GROUPS:
                row[group] += f["name"] in kinds
        elif f["kind"] == "mount" and f["name"] in rows:
            rows[f["name"]]["shown_in"].add(f["part"])
    tabs = [f["name"] for f in finds if f["kind"] == "tab"]
    rank = {part: i for i, part in enumerate([PAGE, "Status", "Jog"] + tabs)}
    return sorted((rows[p] for p in order), key=lambda r: (r["file"] != MAIN, rank.get(r["part"], 999), r["part"]))


def _totals_line(finds) -> str:
    return (f"{len(names(finds, 'command'))} commands, {len(names(finds, 'value'))} values "
            f"(+ {sum(f['kind'] == 'dynamic' for f in finds)} reads with a key worked out at run time), "
            f"{len(names(finds, 'text'))} texts, {len(names(finds, 'write'))} writes, "
            f"{sum(f['kind'] == 'timer' for f in finds)} timers, {len(names(finds, 'tab'))} tabs, "
            f"{len({f['file'] for f in finds})} files")


def summary(finds) -> str:
    """The totals and one line per part, as text for the terminal."""
    out = [_totals_line(finds), "",
           f"{'part':34}{'lines':>6}{'cmds':>6}{'values':>7}{'timers':>7}{'buttons':>8}{'inputs':>7}  shown in"]
    for row in parts(finds):
        out.append(f"{row['part'][:33]:34}{row['lines']:6}{len(row['command']):6}{len(row['value']):7}"
                   f"{row['timer']:7}{row['buttons']:8}{row['inputs']:7}  {', '.join(sorted(row['shown_in']))}")
    return "\n".join(out)


def _where(found) -> str:
    """`file:line` of finds, the page's with their part: "Status `nicegui_test.py:268`, `gui_pd_tab.py:301`"."""
    out = []
    for f in sorted(found, key=lambda f: (f["file"] != MAIN, f["file"], f["line"])):
        out.append(f"{f['part']} `{f['file']}:{f['line']}`" if f["file"] == MAIN else f"`{f['file']}:{f['line']}`")
    return ", ".join(out)


def _table(header, rows) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + \
           ["| " + " | ".join(str(c).replace("|", "\\|") for c in row) + " |" for row in rows] + [""]


def report(finds, commands_total: int, today: str | None = None) -> str:
    """The full list as markdown (TODO/gui_redesign_files/gui_inventory.md)."""
    today = today or datetime.date.today().isoformat()
    of = {kind: [f for f in finds if f["kind"] == kind] for kind in {f["kind"] for f in finds}}
    out = ["# Dashboard inventory: what the GUI does today", "",
           f"**GENERATED {today} by `tools/gui_inventory.py --write` — do not edit by hand; run it again.**", "",
           "The base for the redesign (`TODO/gui_redesign_preparation_plan.md`): the new GUI must send every command "
           "and show every value listed here, or drop it on purpose. Read from the source, so it lists what the code "
           "CAN do; what it cannot see is at the end.", "",
           "## Totals", ""]
    out += _table(["What", "How many"], [
        ["Robot commands the dashboard can send", f"{len(names(finds, 'command'))} of the {commands_total} the "
                                                  "client offers"],
        ["Robot values it reads (shared memory)", len(names(finds, "value"))],
        ["... reads with a key worked out at run time (not in the count; listed below)", len(of.get("dynamic", []))],
        ["Robot texts it reads (mode, state, ...)", len(names(finds, "text"))],
        ["Shared-memory values and signals it sets itself", len(names(finds, "write"))],
        ["Timers", len(of.get("timer", []))],
        ["Tabs", len(names(finds, "tab"))],
        ["Child processes it can start", len(of.get("process", []))],
        ["Files", len({f["file"] for f in finds})],
        ["Lines", sum(int(f["detail"]) for f in of.get("lines", []))]])
    out += ["## Parts", "",
            "The page's own parts first (`nicegui_test.py`: its cards and tabs; **Page** = its code outside them — "
            "control ownership, the handlers of the status bar, the page's start and end), then the modules.", ""]
    out += _table(["Part", "Shown in", "Lines", "Commands", "Values", "Timers", "Buttons", "Inputs", "Tables",
                   "Charts", "Dialogs"],
                  [[r["part"], ", ".join(sorted(r["shown_in"])) or ("" if r["file"] == MAIN else "—"), r["lines"],
                    len(r["command"]), len(r["value"]), r["timer"], r["buttons"], r["inputs"], r["tables"],
                    r["charts"], r["dialogs"]] for r in parts(finds)])
    out += ["## Commands, and where each is sent from", ""]
    out += _table(["Command", "Sent from"],
                  [[f"`{name}`", _where(f for f in of.get("command", []) if f["name"] == name)]
                   for name in sorted(names(finds, "command"))])
    out += ["## Robot values, per part", ""]
    for row in parts(finds):
        if row["value"] or row["text"]:
            by_group = {}
            for name in sorted(row["value"]):
                group, key = name.split(".", 1)
                by_group.setdefault(group, []).append(key)
            out.append(f"**{row['part']}**" + (f" — texts: {', '.join(sorted(row['text']))}" if row["text"] else ""))
            out += [f"- `{group}`: {', '.join(keys)}" for group, keys in by_group.items()] + [""]
    out += ["## Reads with a key worked out at run time", "",
            "The key is not fixed in the source here (an argument, a dict lookup, a built text): read the line to see "
            "which values it reaches. These are NOT in the value count.", ""]
    out += _table(["Where", "Read"], [[_where([f]), f"`{f['name']}`"] for f in of.get("dynamic", [])])
    out += ["## What the GUI sets in shared memory itself", ""]
    out += _table(["What", "Where", "How"], [[f"`{f['name']}`", _where([f]), f"`{f['detail']}`" if f["detail"] else
                                             "an assignment"] for f in of.get("write", [])])
    out += ["## Shared memory handed to code outside the GUI files", "",
            "What that code reads or writes there is NOT followed.", ""]
    handed = {}
    for f in of.get("handed", []):
        handed.setdefault(f["name"], []).append(f)
    out += _table(["Called", "Gets", "Where"], [[f"`{name}`", ", ".join(sorted({f["detail"] for f in found})),
                                                _where(found)] for name, found in sorted(handed.items())])
    out += ["## Timers", ""]
    out += _table(["Every (s)", "Runs", "Where"], [[f"`{f['name']}`", f"`{f['detail']}`", _where([f])]
                                                  for f in of.get("timer", [])])
    out += ["## The browser's side", "",
            "Function that lives in the page's markup: a redesign that drops one of these changes behaviour.", ""]
    out += _table(["Kind", "What", "Where"],
                  [[kind, f"`{name}`", _where(f for f in of.get(kind, []) if f["name"] == name)]
                   for kind in ("class_hook", "event", "browser_code")
                   for name in sorted(names(finds, kind))])
    out += ["## Child processes, downloads, uploads", ""]
    out += _table(["Kind", "Where", "Call"], [[kind, _where([f]), f"`{f['detail']}`"]
                                             for kind in ("process", "download", "upload")
                                             for f in of.get(kind, [])])
    out += ["## What this list cannot see", "",
            "- What a command's arguments are worth, and the order commands are sent in.",
            "- When a control is greyed, hidden or asks first "
            f"({sum(f['name'] == 'dialog' for f in of.get('widget', []))} dialogs are counted, their questions are "
            "not read).",
            "- What a child process does (the firmware flasher, the first-run check, the loop-delay test) and what "
            "the block editor's own server does.",
            "- Values read by code the shared memory is handed to (the table above names that code).",
            "- A value read through a key worked out at run time (the table above lists each such line).",
            "",
            "Those are covered by the behaviour table in the plan and by the nets `test_gui_control_surface` and "
            "`test_gui_interaction_contracts`.", ""]
    return "\n".join(out)


def main() -> int:
    parser = argparse.ArgumentParser(description="What the dashboard does, listed from its source")
    parser.add_argument("--write", nargs="?", const=REPORT, metavar="FILE",
                        help=f"also write the full list as markdown (default {REPORT})")
    args = parser.parse_args()
    finds = scan()
    print(summary(finds))
    lost = [f for f in finds if f["kind"] == "unclassified"]
    for f in lost:
        print(f"UNCLASSIFIED {f['file']}:{f['line']}  {f['detail']}  — a robot? add its name to ROBOT_NAMES")
    if args.write:
        target = args.write if os.path.isabs(args.write) else os.path.join(ROOT, args.write)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "w", encoding="utf-8") as handle:
            handle.write(report(finds, len(robot_commands())))
        print(f"\nwritten: {os.path.relpath(target, ROOT)}")
    return 1 if lost else 0


if __name__ == "__main__":
    sys.exit(main())
