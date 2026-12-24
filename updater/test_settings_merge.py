#!/usr/bin/env python3
"""Tests of settings_merge.py.   python -m unittest -v test_settings_merge   (from this folder)

Two kinds: small files written here, one case each; and every revision of the runtime's real settings files, from a
git clone of RCB-Runtime (the folder in RCB_RUNTIME_CLONE, else ../../RCB-Runtime; skipped when there is none).
"""
import math
import os
import random
import subprocess
import unittest
import xml.etree.ElementTree as ET

import settings_merge as sm

BASE = b"""<?xml version="1.0"?>
<!-- the model's file -->
<robot>
    <!-- the gripper in use -->
    <active_gripper>SSG48</active_gripper>
    <sound enabled="1" volume="50"/>
    <joints>
        <joint id="1">
            <KPV>0.10</KPV>  <!-- speed gain -->
            <KIV>0.001</KIV>
        </joint>
        <joint id="2">
            <KPV>0.20</KPV>
            <KIV>0.002</KIV>
        </joint>
    </joints>
    <self_collision>
        <pair a="1" b="3" planner_mm="5"/>
        <pair a="2" b="4" planner_mm="5"/>
    </self_collision>
</robot>
"""


def swap(data: bytes, *pairs) -> bytes:
    """`data` with each (old, new) replaced; old must be there exactly once."""
    for old, new in pairs:
        old, new = old.encode(), new.encode()
        assert data.count(old) == 1, (old, data.count(old))
        data = data.replace(old, new)
    return data


def values(data: bytes) -> dict:
    """An independent reading of a file with ElementTree: {path: text or attribute}. Children are named by their tag
    plus their id / name, plus their position among equals."""
    out = {}

    def visit(el, path):
        for k, v in el.attrib.items():
            out[f"{path}@{k}"] = v
        kids = list(el)
        if not kids:
            out[path] = (el.text or "").strip()
        seen = {}
        for kid in kids:
            key = kid.tag + "".join(f"[{a}={kid.get(a)}]" for a in ("id", "name") if kid.get(a) is not None)
            seen[key] = seen.get(key, 0) + 1
            visit(kid, f"{path}/{key}#{seen[key]}")

    visit(ET.fromstring(data), "")
    return out


class SmallFiles(unittest.TestCase):
    def test_untouched_box_gets_the_new_file_byte_for_byte(self):
        new = swap(BASE, ("<KPV>0.20</KPV>", "<KPV>0.25</KPV>"), ("the model's file", "the model's file, 2"))
        merged, report = sm.merge(BASE, BASE, new)
        self.assertEqual(merged, new)
        self.assertEqual([r[0] for r in report["release"]], ["robot / joints / joint[id=2] / KPV"])
        self.assertEqual(report["box"] + report["both"] + report["dropped"], [])

    def test_same_release_keeps_the_box_file_byte_for_byte(self):
        box = swap(BASE, ("<KPV>0.10</KPV>", "<KPV>0.135</KPV>"), ("SSG48", "Vacuum"), ('volume="50"', 'volume="20"'))
        merged, report = sm.merge(BASE, box, BASE)
        self.assertEqual(merged, box)
        self.assertEqual(len(report["box"]), 3)

    def test_box_value_kept_release_value_taken_comments_stay(self):
        box = swap(BASE, ("<KPV>0.10</KPV>", "<KPV>0.135</KPV>"))
        new = swap(BASE, ("<KIV>0.002</KIV>", "<KIV>0.0025</KIV>"), ("speed gain", "speed gain, retuned"),
                   ("<!-- the gripper in use -->", "<!-- the gripper in use (see the manual) -->"))
        merged, report = sm.merge(BASE, box, new)
        self.assertEqual(merged, swap(new, ("<KPV>0.10</KPV>", "<KPV>0.135</KPV>")))
        self.assertIn(b"speed gain, retuned", merged)
        self.assertEqual(report["box"][0][0], "robot / joints / joint[id=1] / KPV")
        self.assertEqual(report["release"][0][0], "robot / joints / joint[id=2] / KIV")

    def test_changed_on_both_sides_keeps_the_box(self):
        box = swap(BASE, ("<KPV>0.10</KPV>", "<KPV>0.135</KPV>"))
        new = swap(BASE, ("<KPV>0.10</KPV>", "<KPV>0.11</KPV>"))
        merged, report = sm.merge(BASE, box, new)
        self.assertEqual(values(merged)["/joints#1/joint[id=1]#1/KPV#1"], "0.135")
        self.assertEqual(report["both"], [("robot / joints / joint[id=1] / KPV", "0.1", "0.135", "0.11")])
        self.assertEqual(report["box"], [])

    def test_same_change_on_both_sides_is_no_conflict(self):
        both = swap(BASE, ("<KPV>0.10</KPV>", "<KPV>0.11</KPV>"))
        merged, report = sm.merge(BASE, both, both)
        self.assertEqual(merged, both)
        self.assertEqual(report["both"] + report["box"] + report["release"], [])

    def test_a_number_written_differently_is_not_a_change(self):
        box = swap(BASE, ("<KPV>0.10</KPV>", "<KPV>0.1000</KPV>"))
        new = swap(BASE, ("<KPV>0.10</KPV>", "<KPV>0.12</KPV>"))
        merged, _ = sm.merge(BASE, box, new)
        self.assertEqual(merged, new)

    def test_box_adds_an_element_and_the_release_adds_another(self):
        wall = '<KIV>0.002</KIV>\n            <freedrive_wall min="-1.0" max="1.0"/>'
        box = swap(BASE, ("<KIV>0.002</KIV>", wall))
        new = swap(BASE, ("<KPV>0.20</KPV>", "<KPV>0.20</KPV>\n            <Ilim>4</Ilim>"))
        merged, report = sm.merge(BASE, box, new)
        got = values(merged)
        self.assertEqual(got["/joints#1/joint[id=2]#1/freedrive_wall#1@max"], "1.0")
        self.assertEqual(got["/joints#1/joint[id=2]#1/Ilim#1"], "4")
        self.assertIn(b'<KIV>0.002</KIV>\n            <freedrive_wall min="-1.0" max="1.0"/>\n        </joint>', merged)
        self.assertEqual(report["box"][0][0], "robot / joints / joint[id=2] / freedrive_wall")

    def test_box_adds_the_first_child_of_an_empty_element(self):
        base = swap(BASE, ("<self_collision>", "<extras/>\n    <notes></notes>\n    <self_collision>"))
        box = swap(base, ("<extras/>", "<extras>\n        <tool>pen</tool>\n        <tray>2</tray>\n    </extras>"),
                   ("<notes></notes>", "<notes>\n        <note>mine</note>\n    </notes>"))
        merged, _ = sm.merge(base, box, base)
        got = values(merged)
        self.assertEqual((got["/extras#1/tool#1"], got["/extras#1/tray#1"], got["/notes#1/note#1"]),
                         ("pen", "2", "mine"))
        self.assertEqual(merged, box)

    def test_box_removes_an_element_and_it_stays_removed(self):
        box = swap(BASE, ("            <KIV>0.001</KIV>\n", ""))
        new = swap(BASE, ("<KPV>0.20</KPV>", "<KPV>0.25</KPV>"))
        merged, report = sm.merge(BASE, box, new)
        self.assertNotIn("/joints#1/joint[id=1]#1/KIV#1", values(merged))
        self.assertEqual(merged, swap(new, ("            <KIV>0.001</KIV>\n", "")))
        self.assertEqual(report["box"][0][0], "robot / joints / joint[id=1] / KIV")

    def test_release_removes_an_element(self):
        new = swap(BASE, ("    <active_gripper>SSG48</active_gripper>\n", ""))
        merged, report = sm.merge(BASE, BASE, new)
        self.assertEqual(merged, new)
        self.assertEqual(report["release"][0][0], "robot / active_gripper")
        box = swap(BASE, ("SSG48", "Vacuum"))                    # the box had changed it: reported as dropped
        merged, report = sm.merge(BASE, box, new)
        self.assertEqual(merged, new)
        self.assertEqual(report["dropped"][0][0], "robot / active_gripper")

    def test_release_removes_a_joint_the_box_tuned(self):
        gone = "        <joint id=\"2\">\n            <KPV>0.20</KPV>\n            <KIV>0.002</KIV>\n        </joint>\n"
        box = swap(BASE, ("<KPV>0.20</KPV>", "<KPV>0.33</KPV>"))
        merged, report = sm.merge(BASE, box, swap(BASE, (gone, "")))
        self.assertNotIn(b'id="2"', merged)
        self.assertEqual(len(report["dropped"]), 1)

    def test_attributes_changed_added_and_removed(self):
        box = swap(BASE, ('<sound enabled="1" volume="50"/>', '<sound volume="20" device="hdmi" />'))
        new = swap(BASE, ('<sound enabled="1" volume="50"/>', '<sound enabled="1" volume="50" beep="short"/>'))
        merged, report = sm.merge(BASE, box, new)
        self.assertIn(b'<sound volume="20" beep="short" device="hdmi"/>', merged)
        self.assertEqual(sorted(r[0] for r in report["box"]),
                         ["robot / sound @device", "robot / sound @enabled", "robot / sound @volume"])

    def test_children_without_a_name_are_one_block(self):
        box = swap(BASE, ('<pair a="2" b="4" planner_mm="5"/>', '<pair a="2" b="4" planner_mm="9"/>'))
        new = swap(BASE, ('<pair a="1" b="3" planner_mm="5"/>',
                          '<pair a="1" b="3" planner_mm="6"/>\n        <pair a="1" b="5" planner_mm="6"/>'))
        merged, report = sm.merge(BASE, box, new)                # both changed the block: the box's, whole
        self.assertEqual(ET.fromstring(merged).find("self_collision").findall("pair")[1].get("planner_mm"), "9")
        self.assertEqual(len(ET.fromstring(merged).find("self_collision").findall("pair")), 2)
        self.assertEqual(report["both"][0][0], "robot / self_collision / pair[*]")
        merged, report = sm.merge(BASE, BASE, new)               # only the release changed it: the release's
        self.assertEqual(merged, new)

    def test_text_into_an_empty_element(self):
        base = swap(BASE, ("<self_collision>", "<label/>\n    <self_collision>"))
        box = swap(base, ("<label/>", "<label>cell 3</label>"))
        merged, _ = sm.merge(base, box, base)
        self.assertEqual(values(merged)["/label#1"], "cell 3")

    def test_an_element_that_changes_its_kind_is_taken_whole(self):
        base = swap(BASE, ("<self_collision>", "<tool>pen</tool>\n    <self_collision>"))
        box = swap(base, ("<tool>pen</tool>", "<tool><kind>pen</kind><tip>2</tip></tool>"))
        merged, _ = sm.merge(base, box, swap(base, ("<KPV>0.20</KPV>", "<KPV>0.25</KPV>")))
        self.assertEqual(values(merged)["/tool#1/tip#1"], "2")
        self.assertEqual(values(merged)["/joints#1/joint[id=2]#1/KPV#1"], "0.25")

    def test_hand_written_comments_are_counted(self):
        box = swap(BASE, ("<!-- speed gain -->", "<!-- speed gain --> <!-- tuned by me in May -->"))
        merged, report = sm.merge(BASE, box, BASE)
        self.assertEqual(report["comments"], 1)
        self.assertEqual(merged, BASE)

    def test_refusals(self):
        with self.assertRaisesRegex(sm.MergeError, "not well-formed"):
            sm.merge(BASE, BASE[:-10], BASE)
        with self.assertRaisesRegex(sm.MergeError, "not the same kind"):
            sm.merge(BASE, BASE, BASE.replace(b"robot>", b"gripper>"))
        with self.assertRaisesRegex(sm.MergeError, "same format"):
            sm.merge(BASE, BASE, BASE.replace(b"<robot>", b'<robot schema="2">'))

    def test_report_text(self):
        box = swap(BASE, ("<KPV>0.10</KPV>", "<KPV>0.135</KPV>"))
        new = swap(BASE, ("<KPV>0.10</KPV>", "<KPV>0.11</KPV>"), ("<KIV>0.002</KIV>", "<KIV>0.0025</KIV>"))
        text = sm.report_text(sm.merge(BASE, box, new)[1])
        self.assertIn("robot / joints / joint[id=2] / KIV: 0.002 -> 0.0025", text)
        self.assertIn("robot / joints / joint[id=1] / KPV: kept 0.135", text)


def _clone():
    here = os.path.dirname(os.path.abspath(__file__))
    for path in (os.environ.get("RCB_RUNTIME_CLONE"), os.path.join(here, "..")):
        if path and os.path.isdir(os.path.join(path, ".git")):
            return os.path.abspath(path)
    return None


def _git(clone, *args) -> bytes:
    return subprocess.run(["git", "-C", clone, *args], check=True, capture_output=True).stdout


FILES = ["robots/PAR6.xml", "config/system.xml", "config/filters.xml", "grippers/SSG48.xml",
         "grippers/MSG_medium_motor_150mm_rail.xml"]


@unittest.skipUnless(_clone(), "no clone of RCB-Runtime")
class RuntimeHistory(unittest.TestCase):
    """Every revision of the real files: an untouched box must get the next revision byte for byte, and a box with
    some values changed must keep exactly those and get everything else from the next revision."""

    def revisions(self, path):
        clone = _clone()
        commits = _git(clone, "log", "--reverse", "--format=%H", "--", path).decode().split()
        return [(c[:7], _git(clone, "show", f"{c}:{path}")) for c in commits]

    def tuned(self, data: bytes, rng: random.Random, count: int):
        """`data` with `count` numbers changed the way the dashboard saves one (only the number's text), and the
        independent paths of the changed values."""
        doc = sm.parse(data, "x")
        leaves = []

        def visit(node):
            if not node.children and not node.selfclosing:
                try:
                    number = float(node.text)
                except ValueError:
                    return
                if math.isfinite(number):                        # "NaN" is a value in these files: leave it alone
                    leaves.append(node)
            for child in node.children:
                visit(child)

        visit(doc.root)
        if not leaves:
            return data, {}
        picked = sorted(rng.sample(leaves, min(count, len(leaves))), key=lambda n: n.start, reverse=True)
        before = values(data)
        for node in picked:
            number = f"{float(node.text) * 1.5 + 0.123:.6g}"
            data = data[:node.tag_end] + number.encode() + data[node.close_start:]
        after = values(data)
        return data, {p: v for p, v in after.items() if before.get(p) != v}

    def test_every_step_of_the_history(self):
        rng = random.Random(20261209)
        for path in FILES:
            revs = self.revisions(path)
            steps = list(zip(revs, revs[1:])) + ([(revs[0], revs[-1])] if len(revs) > 2 else [])
            if len(revs) == 1:
                steps = [(revs[0], revs[0])]
            for (old_id, old), (new_id, new) in steps:
                with self.subTest(file=path, base=old_id, new=new_id):
                    try:
                        merged, _ = sm.merge(old, old, new)
                    except sm.MergeError as e:
                        if "same format" in str(e):
                            continue
                        raise
                    self.assertEqual(merged, new, "an untouched box must get the new file as it is")
                    for _ in range(5):
                        box, mine = self.tuned(old, rng, rng.randint(1, 8))
                        merged, report = sm.merge(old, box, new)
                        got, want = values(merged), values(new)
                        dropped = {p for p in mine if p not in got}
                        for p, v in mine.items():
                            if p not in dropped:
                                self.assertEqual(got[p], v, f"the box's value at {p}")
                        self.assertEqual({p: v for p, v in got.items() if p not in mine},
                                         {p: v for p, v in want.items() if p not in mine},
                                         "everything the box did not change comes from the new file")
                        self.assertEqual(len(dropped) > 0, len(report["dropped"]) > 0, sorted(dropped))
                        self.assertEqual(merged.count(b"<!--"), new.count(b"<!--"), "the new file's comments stay")


if __name__ == "__main__":
    unittest.main()
