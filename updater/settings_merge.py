#!/usr/bin/env python3
"""Carry a box's own settings over to a new release's settings file (plan decision D9, 2026-12-09).

The runtime reads and writes whole XML files (config/system.xml, robots/<robot>.xml, grippers/<gripper>.xml,
config/filters.xml). At an update three versions of such a file exist:

    BASE   the file as the installed release shipped it (the updater keeps this copy untouched)
    BOX    the file on the box now: BASE plus what the dashboard and the tools changed on this box
    NEW    the file of the release being installed

The merged file is NEW's text with the box's own changes written onto it. For every value (an element's text, an
attribute, an element being there at all):

    the box did not change it (BOX == BASE)  ->  NEW's value
    the box changed it                       ->  the box's value, also when the release changed it too (reported)
    a box's value inside an element NEW no longer has is dropped (reported)

Only the places that differ are edited in NEW's text, so NEW's comments and layout stay. Comments somebody typed into
the box's file by hand are not carried over (the report says so; the box's old file is kept by the updater).

How values are told apart: by the path of element names from the root. Where an element has several children of one
name they are told apart by their id / name attribute (<joint id="3">, <pose name="home">); children of one name
without such an attribute (<pair a= b=>) are one block, taken whole from the box if the box changed any of it.

Nothing is written unless the result is proven: the merged text is parsed again and every value in it must be exactly
what the rule above says. Otherwise the tool ends with an error and writes no file ("put back on any doubt").

The three files must be in the same format (the root element's schema attribute, config/schema_versions.py in the
runtime): a format change needs its upgrade step on BASE and BOX first.

    settings_merge.py --base BASE --box BOX --new NEW --out MERGED [--report REPORT]

Ends with 0 when MERGED was written, 2 when it refused (the reason on stderr, nothing written).
Standard library only; Python 3.10 or newer.
"""
from __future__ import annotations

import argparse
import re
import sys
from xml.parsers import expat

IDENTITY_ATTRS = ("id", "name")     # what tells same-named children of one element apart, in this order


class MergeError(Exception):
    """The merge is refused; nothing may be written."""


# ----------------------------------------------------------------------------------------------- parsing with places
class Node:
    """An element and where it is in the file's bytes: [start, end) the whole element, [start, tag_end) its start tag,
    [tag_end, close_start) what is between its tags."""
    __slots__ = ("tag", "attrs", "children", "parts", "start", "tag_end", "close_start", "end", "selfclosing", "parent")

    def __init__(self, tag, attrs, start):
        self.tag, self.attrs, self.start = tag, attrs, start
        self.children, self.parts, self.parent = [], [], None
        self.tag_end = self.close_start = self.end = -1
        self.selfclosing = False

    @property
    def text(self) -> str:
        return "".join(self.parts).strip()


class Doc:
    def __init__(self, data: bytes, root: Node, comments: list[str], name: str):
        self.data, self.root, self.comments, self.name = data, root, comments, name

    def raw(self, node: Node) -> bytes:
        return self.data[node.start:node.end]

    def inner(self, node: Node) -> bytes:
        return b"" if node.selfclosing else self.data[node.tag_end:node.close_start]

    def indent(self, node: Node) -> bytes | None:
        """The whitespace in front of the element on its line; None when something else is in front of it."""
        nl = self.data.rfind(b"\n", 0, node.start)
        lead = self.data[nl + 1:node.start]
        return lead if not lead.strip() else None


def _tag_end(data: bytes, i: int) -> int:
    """The place just after the '>' that closes the tag starting at i (a '>' inside a quoted attribute is skipped)."""
    quote, j, n = 0, i + 1, len(data)
    while j < n:
        c = data[j]
        if quote:
            if c == quote:
                quote = 0
        elif c in (34, 39):                     # " '
            quote = c
        elif c == 62:                           # >
            return j + 1
        j += 1
    raise MergeError("a tag is not closed")


def parse(data: bytes, name: str) -> Doc:
    m = re.match(rb'\s*<\?xml[^>]*encoding\s*=\s*["\']([A-Za-z0-9._-]+)["\']', data)
    if m and m.group(1).decode("ascii").lower().replace("_", "-") not in ("utf-8", "us-ascii", "ascii"):
        raise MergeError(f"{name}: the encoding {m.group(1).decode()} is not handled (UTF-8 only)")
    parser = expat.ParserCreate()
    parser.ordered_attributes = True
    stack: list[Node] = []
    done: list[Node] = []
    comments: list[str] = []

    def start(tag, attrs):
        i = parser.CurrentByteIndex
        if data[i:i + 1] != b"<":
            raise MergeError(f"{name}: lost the place of <{tag}>")
        node = Node(tag, dict(zip(attrs[::2], attrs[1::2])), i)
        node.tag_end = _tag_end(data, i)
        node.selfclosing = data[node.tag_end - 2:node.tag_end] == b"/>"
        if stack:
            node.parent = stack[-1]
            stack[-1].children.append(node)
        stack.append(node)

    def end(tag):
        node = stack.pop()
        if node.selfclosing:
            node.close_start = node.end = node.tag_end
        else:
            i = parser.CurrentByteIndex
            if data[i:i + 2] != b"</":
                raise MergeError(f"{name}: lost the place of </{tag}>")
            node.close_start, node.end = i, _tag_end(data, i)
        if not stack:
            done.append(node)

    def chars(text):
        if stack:
            stack[-1].parts.append(text)

    parser.StartElementHandler, parser.EndElementHandler = start, end
    parser.CharacterDataHandler, parser.CommentHandler = chars, comments.append
    try:
        parser.Parse(data, True)
    except expat.ExpatError as e:
        raise MergeError(f"{name}: not well-formed XML ({e})") from None
    if len(done) != 1:
        raise MergeError(f"{name}: no root element")
    return Doc(data, done[0], comments, name)


# ----------------------------------------------------------------------------------------------- comparing values
def norm(value):
    """A value as it is compared: a number by its amount (0.50 is 0.5), anything else as written."""
    if isinstance(value, str):
        try:
            number = float(value)
        except ValueError:
            return value
        # "nan" is a value these files use (no limit set); a NaN is not equal to itself, so it is kept as a word.
        return ("number", "nan" if number != number else number)
    return value


def canonical(node: Node):
    """An element with everything inside it, without layout and comments (for blocks taken whole)."""
    return (node.tag, tuple(sorted((k, norm(v)) for k, v in node.attrs.items())),
            norm(node.text) if not node.children else "", tuple(canonical(c) for c in node.children))


def _shape(node: Node) -> str:
    if not node.children:
        return "leaf" if node.text else "empty"
    return "mixed" if node.text else "container"


def _whole(present: list[Node]) -> bool:
    """Must this element be compared as one block? Yes when text and child elements are mixed in it, or when it holds
    a value in one file and child elements in another."""
    shapes = {_shape(n) for n in present}
    return "mixed" in shapes or ("leaf" in shapes and "container" in shapes)


def _child_plan(nodes: list[Node | None]):
    """How the children of the same element in several files are matched. Yields (kind, step, tag, per-file value):
    kind "one": step names one child, the value is that child or None; kind "group": children of this name cannot be
    told apart, the value is the list of them."""
    tags: list[str] = []
    for node in nodes:
        for c in (node.children if node is not None else ()):
            if c.tag not in tags:
                tags.append(c.tag)
    for tag in tags:
        lists = [[c for c in n.children if c.tag == tag] if n is not None else [] for n in nodes]
        if max(len(group) for group in lists) <= 1:
            yield "one", tag, tag, [group[0] if group else None for group in lists]
            continue
        attr = next((a for a in IDENTITY_ATTRS
                     if all(all(a in c.attrs for c in group) and len({c.attrs[a] for c in group}) == len(group)
                            for group in lists)), None)
        if attr is None:
            yield "group", f"{tag}[*]", tag, lists
            continue
        values: list[str] = []
        for group in lists:
            for c in group:
                if c.attrs[attr] not in values:
                    values.append(c.attrs[attr])
        for v in values:
            yield "one", f"{tag}[{attr}={v}]", tag, [next((c for c in group if c.attrs[attr] == v), None)
                                                     for group in lists]


def flatten(roots: list[Node | None]) -> list[dict]:
    """Every value of each file under one naming, as {(path, kind, name): value}. kind: "E" the element is there,
    "A" an attribute, "T" its text, "W" the element as a whole block, "G" a group of same-named children."""
    maps: list[dict] = [{} for _ in roots]

    def visit(nodes, path):
        present = [n for n in nodes if n is not None]
        for i, n in enumerate(nodes):
            if n is not None:
                maps[i][(path, "E", "")] = True
        if _whole(present):
            for i, n in enumerate(nodes):
                if n is not None:
                    maps[i][(path, "W", "")] = canonical(n)
            return
        leaf = not any(n.children for n in present)
        for i, n in enumerate(nodes):
            if n is None:
                continue
            for k, v in n.attrs.items():
                maps[i][(path, "A", k)] = norm(v)
            if leaf:
                maps[i][(path, "T", "")] = norm(n.text)
        if leaf:
            return
        for kind, step, _tag, per_file in _child_plan(nodes):
            if kind == "one":
                visit(per_file, path + (step,))
            else:
                for i, group in enumerate(per_file):
                    if group:
                        maps[i][(path, "G", step)] = tuple(canonical(c) for c in group)

    visit(roots, (roots[0].tag if roots[0] is not None else "?",))
    return maps


def expected(base: dict, box: dict, new: dict) -> dict:
    """The rule of this tool, on the flattened files: the box's value where the box changed it, else the new
    release's; and nothing inside an element that is not there."""
    out = {}
    for key in set(base) | set(box) | set(new):
        value = box.get(key) if box.get(key) != base.get(key) else new.get(key)
        if value is not None:
            out[key] = value
    for key in list(out):
        path, kind, _ = key
        # "E" needs every element above it; the other kinds also need their own element (for "G": the parent).
        for depth in range(1, len(path) + (0 if kind == "E" else 1)):
            if (path[:depth], "E", "") not in out:
                del out[key]
                break
    return out


# ----------------------------------------------------------------------------------------------- the merge
def _show(value) -> str:
    if value is None:
        return "(not there)"
    if isinstance(value, tuple) and value and value[0] == "number":
        text = value[1] if isinstance(value[1], str) else repr(value[1])
        return text[:-2] if text.endswith(".0") else text
    text = value if isinstance(value, str) else "(a block)"
    return text if len(text) <= 60 else text[:57] + "..."


def _where(path, kind, name) -> str:
    text = " / ".join(path)
    if kind == "A":
        return f"{text} @{name}"
    if kind == "G":
        return f"{text} / {name}"
    return text


def _attr_match(tag_bytes: bytes, attr: str):
    return re.search(rb"\s+" + re.escape(attr.encode()) + rb"\s*=\s*(\"[^\"]*\"|'[^']*')", tag_bytes)


class _Merge:
    def __init__(self, base: Doc, box: Doc, new: Doc):
        self.base, self.box, self.new = base, box, new
        self.edits: list[tuple[int, int, int, bytes]] = []       # (start, end, order, replacement) in NEW's bytes
        self.report = {"release": [], "box": [], "both": [], "dropped": []}
        self.pairs: dict[int, Node] = {}                         # a box element -> the same element in NEW
        self.inserts: list[tuple[Node, Node]] = []               # (box element, its parent in NEW)

    # -- edits of NEW's text
    def _edit(self, start: int, end: int, replacement: bytes):
        self.edits.append((start, end, len(self.edits), replacement))

    def _remove(self, node: Node):
        """Take an element out of NEW, with its line when it has the line to itself."""
        data = self.new.data
        start, end = node.start, node.end
        after = data.find(b"\n", node.end)
        after = len(data) if after < 0 else after
        before = data.rfind(b"\n", 0, node.start)
        if before >= 0 and self.new.indent(node) is not None and not data[node.end:after].strip():
            start, end = before, after
        self._edit(start, end, b"")

    def _set_text(self, n: Node, x: Node):
        raw = self.box.inner(x)
        if n.selfclosing:
            self._edit(n.tag_end - 2, n.tag_end, b">" + raw + b"</" + n.tag.encode() + b">")
        else:
            self._edit(n.tag_end, n.close_start, raw)

    def _set_attr(self, n: Node, x: Node, attr: str):
        """Make one attribute of NEW's element what it is on the box (there, changed, or gone)."""
        new_tag = self.new.data[n.start:n.tag_end]
        found = _attr_match(new_tag, attr)
        if attr not in x.attrs:
            if found:
                self._edit(n.start + found.start(), n.start + found.end(), b"")
            return
        source = _attr_match(self.box.data[x.start:x.tag_end], attr)
        if source is None:
            raise MergeError(f"cannot find the attribute {attr} of <{x.tag}> in the box's text")
        if found:
            self._edit(n.start + found.start(1), n.start + found.end(1), source.group(1))
        else:
            at = n.tag_end - (2 if n.selfclosing else 1)
            while new_tag[at - n.start - 1:at - n.start] in (b" ", b"\t"):
                at -= 1
            self._edit(at, at, b" " + attr.encode() + b"=" + source.group(1))

    # -- the three-way walk
    def _note(self, kind: str, where: str, base, box, new):
        self.report[kind].append((where, _show(base), _show(box), _show(new)))

    def _value(self, key, b, x, n, change):
        """One value in three files. `change` writes the box's value onto NEW."""
        if x == b:
            if n != b:
                self._note("release", _where(*key), b, x, n)
            return
        if x == n:
            return
        change()
        self._note("box" if n == b else "both", _where(*key), b, x, n)

    def _element(self, b: Node | None, x: Node | None, n: Node | None, path, parent_n: Node | None):
        """One element that is in at least one of the three files; parent_n is its parent in NEW (there)."""
        key = (path, "E", "")
        if n is None:
            if x is None:
                return                                           # the box and the release both dropped it
            if b is None:
                self.inserts.append((x, parent_n))               # the box's own element
                self._note("box", _where(*key), None, "(added on the box)", None)
            elif canonical(x) != canonical(b):
                self._note("dropped", _where(*key), "(a block)", "(changed on the box)", None)
            else:
                self._note("release", _where(*key), "(there)", "(there)", None)
            return
        if x is None:
            if b is None:
                self._note("release", _where(*key), None, None, "(added)")
                return
            self._remove(n)                                      # the box removed it: it stays removed
            self._note("box" if canonical(n) == canonical(b) else "both", _where(*key), "(there)", None, "(there)")
            return
        self.pairs[id(x)] = n
        present = [node for node in (b, x, n) if node is not None]
        if _whole(present):
            cb, cx, cn = (canonical(node) if node is not None else None for node in (b, x, n))
            self._value((path, "W", ""), cb, cx, cn, lambda: self._edit(n.start, n.end, self.box.raw(x)))
            return
        for attr in dict.fromkeys([*(b.attrs if b else ()), *x.attrs, *n.attrs]):
            vb = norm(b.attrs[attr]) if b is not None and attr in b.attrs else None
            vx = norm(x.attrs[attr]) if attr in x.attrs else None
            vn = norm(n.attrs[attr]) if attr in n.attrs else None
            self._value((path, "A", attr), vb, vx, vn, lambda attr=attr: self._set_attr(n, x, attr))
        if not any(node.children for node in present):
            vb = norm(b.text) if b is not None else None
            self._value((path, "T", ""), vb, norm(x.text), norm(n.text), lambda: self._set_text(n, x))
            return
        for kind, step, _tag, per_file in _child_plan([b, x, n]):
            if kind == "one":
                self._element(*per_file, path + (step,), n)
            else:
                self._group(*per_file, (path, "G", step), n)

    def _group(self, gb: list, gx: list, gn: list, key, parent_n: Node):
        """Same-named children that cannot be told apart: one block."""
        cb, cx, cn = (tuple(canonical(c) for c in g) or None for g in (gb, gx, gn))

        def change():
            if not gn:
                self.inserts.extend((c, parent_n) for c in gx)
                return
            if gx:
                lead = self.new.indent(gn[0])
                joint = b"\n" + lead if lead is not None else b" "
                self._edit(gn[0].start, gn[0].end, joint.join(self.box.raw(c) for c in gx))
            for c in (gn[1:] if gx else gn):
                self._remove(c)

        self._value(key, cb, cx, cn, change)
        if cx == cn or (cx == cb and gn):                        # box's members that are (still) in NEW, as anchors
            for cx_node, cn_node in zip(gx, gn):
                self.pairs[id(cx_node)] = cn_node

    def _place_inserts(self):
        """Put the box's own elements into NEW: after the nearest element in front of them that NEW also has, else as
        the first thing inside their parent."""
        removed = [(s, e) for s, e, _, r in self.edits if r == b""]
        first: dict[int, tuple[Node, list[bytes]]] = {}          # a parent in NEW -> what goes first inside it
        for x, parent_n in sorted(self.inserts, key=lambda pair: pair[0].start):
            lead = self.box.indent(x)
            text = (b"\n" + lead if lead is not None else b" ") + self.box.raw(x)
            siblings = x.parent.children
            anchor = None
            for prev in reversed(siblings[:siblings.index(x)]):
                cand = self.pairs.get(id(prev))
                if cand is not None and not any(s <= cand.start and cand.end <= e for s, e in removed):
                    anchor = cand
                    break
            if anchor is not None:
                self._edit(anchor.end, anchor.end, text)
            else:
                first.setdefault(id(parent_n), (parent_n, []))[1].append(text)
        for parent_n, texts in first.values():
            body = b"".join(texts)
            closing = self.new.indent(parent_n)
            tail = b"\n" + closing if closing is not None else b""
            if parent_n.selfclosing:                             # <joints/> becomes <joints> ... </joints>
                self._edit(parent_n.tag_end - 2, parent_n.tag_end,
                           b">" + body + tail + b"</" + parent_n.tag.encode() + b">")
            elif b"\n" not in self.new.inner(parent_n):
                self._edit(parent_n.tag_end, parent_n.tag_end, body + tail)
            else:
                self._edit(parent_n.tag_end, parent_n.tag_end, body)

    def run(self) -> bytes:
        b, x, n = self.base.root, self.box.root, self.new.root
        if not b.tag == x.tag == n.tag:
            raise MergeError(f"not the same kind of file: <{b.tag}>, <{x.tag}>, <{n.tag}>")
        formats = {doc.name: doc.root.attrs.get("schema", "1") for doc in (self.base, self.box, self.new)}
        if len(set(formats.values())) != 1:
            raise MergeError(f"the files are not in the same format ({formats}): upgrade the older ones first")
        self._element(b, x, n, (n.tag,), None)
        self._place_inserts()
        out, at = [], 0
        for start, end, _, replacement in sorted(self.edits):
            if start < at:
                raise MergeError("two changes touch the same place in the file")
            out += [self.new.data[at:start], replacement]
            at = end
        out.append(self.new.data[at:])
        return b"".join(out)


def merge(base: bytes, box: bytes, new: bytes) -> tuple[bytes, dict]:
    """The merged file and the report {"release" | "box" | "both" | "dropped": [(where, base, box, new)],
    "comments": how many comments of the box's file are not in BASE}. MergeError when it must not be used."""
    docs = [parse(data, name) for data, name in ((base, "BASE"), (box, "BOX"), (new, "NEW"))]
    work = _Merge(*docs)
    merged = work.run()
    result = parse(merged, "the merged file")
    flat = flatten([docs[0].root, docs[1].root, docs[2].root, result.root])
    want = expected(flat[0], flat[1], flat[2])
    if flat[3] != want:
        wrong = sorted(_where(*k) for k in set(flat[3]) ^ set(want) | {k for k in want if flat[3].get(k) != want[k]})
        raise MergeError("the merged file is not what the rule says, at: " + "; ".join(wrong[:8]))
    report = dict(work.report)
    report["comments"] = len([c for c in docs[1].comments if c not in docs[0].comments])
    return merged, report


def report_text(report: dict, names: tuple[str, str, str] = ("the installed release", "this box", "the new release")
                ) -> str:
    old, box, new = names
    lines = []

    def section(title, rows, fmt):
        lines.append(f"{title}: {len(rows)}")
        lines.extend("  " + fmt(*row) for row in rows)
        lines.append("")

    section("Changed by the release (the box had not changed them)", report["release"],
            lambda w, b, x, n: f"{w}: {b} -> {n}")
    section("This box's own values, kept", report["box"],
            lambda w, b, x, n: f"{w}: {x}   (the release has {n})")
    section("Changed on both sides: the box's value is kept", report["both"],
            lambda w, b, x, n: f"{w}: kept {x}   ({old} had {b}, {new} has {n})")
    section("The box's changes that were dropped (the new release no longer has the element)", report["dropped"],
            lambda w, b, x, n: f"{w}")
    if report.get("comments"):
        lines.append(f"{report['comments']} comment(s) typed into {box}'s file are not in the merged file; "
                     f"they are in the copy kept from before the update.")
    return "\n".join(lines).rstrip() + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Carry a box's own settings over to a new release's settings file.")
    ap.add_argument("--base", required=True, help="the file as the installed release shipped it")
    ap.add_argument("--box", required=True, help="the file on the box now")
    ap.add_argument("--new", required=True, help="the file of the release being installed")
    ap.add_argument("--out", required=True, help="where to write the merged file")
    ap.add_argument("--report", help="where to write what changed (default: standard output)")
    args = ap.parse_args(argv)
    try:
        data = []
        for path in (args.base, args.box, args.new):
            with open(path, "rb") as f:
                data.append(f.read())
        merged, report = merge(*data)
    except (MergeError, OSError) as e:
        print(f"settings_merge: refused, nothing written: {e}", file=sys.stderr)
        return 2
    with open(args.out, "wb") as f:
        f.write(merged)
    text = report_text(report)
    if args.report:
        with open(args.report, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
