"""Tests of utility/hotspot.py with a fake helper (nothing is switched on the machine that runs them).

python -m unittest utility.test_hotspot   (from the runtime's folder)
"""
import os
import subprocess
import tempfile
import threading
import time
import unittest
from unittest import mock

from utility import hotspot


class FakeHelper:
    """rcb-hotspot as the image has it: status / on / off print key=value lines. `hold` keeps on/off waiting until
    it is set, so a test can look at the panel's state in the middle of a switch."""

    def __init__(self, state="off", rc=0, error=None):
        self.state, self.rc, self.error = state, rc, error
        self.calls = []
        self.hold = threading.Event()
        self.hold.set()

    def __call__(self, argv, capture_output=True, text=True, timeout=None):
        self.calls.append(list(argv))
        arg = argv[-1]
        if arg in ("on", "off"):
            self.hold.wait(5)
            if self.rc == 0:
                self.state = arg
        if self.rc:
            out = f"error={self.error}\n" if self.error else ""
            return subprocess.CompletedProcess(argv, self.rc, out, "")
        lines = [f"state={self.state}", "ssid=par6-98c9", "address=10.42.0.1"]
        if self.state == "on":
            lines += ["password=abcdefgh2345", "clients=1"]
        return subprocess.CompletedProcess(argv, 0, "\n".join(lines) + "\n", "")


def wait_for(cond, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


class HotspotTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.helper = os.path.join(self.tmp.name, "rcb-hotspot")
        with open(self.helper, "w") as f:
            f.write("#!/bin/sh\n")
        hotspot._cache.update({"t": 0.0, "status": {}, "busy": None, "refreshing": False})
        self.patches = [mock.patch.object(hotspot, "HELPER", self.helper),
                        mock.patch.object(hotspot.os, "geteuid", lambda: 1000, create=True)]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def test_parse(self):
        self.assertEqual(hotspot.parse("state=on\nssid=par6-98c9\n\njunk\npassword=a=b\n"),
                         {"state": "on", "ssid": "par6-98c9", "password": "a=b"})
        self.assertEqual(hotspot.parse(""), {})

    def test_no_helper_no_item(self):
        os.remove(self.helper)
        self.assertFalse(hotspot.available())
        self.assertEqual(hotspot.status(), {"state": "none"})
        hotspot.set_on(True)                          # nothing happens, nothing raises
        self.assertIsNone(hotspot._cache["busy"])

    def test_status_never_waits_and_uses_sudo(self):
        fake = FakeHelper("off")
        with mock.patch.object(hotspot.subprocess, "run", fake):
            self.assertEqual(hotspot.status(), {})    # the first call answers at once; the refresh runs behind it
            self.assertTrue(wait_for(lambda: hotspot.status().get("state") == "off"))
        self.assertEqual(fake.calls[0], [hotspot.SUDO, "-n", self.helper, "status"])

    def test_switch_on_shows_starting_then_on(self):
        fake = FakeHelper("off")
        fake.hold.clear()
        with mock.patch.object(hotspot.subprocess, "run", fake):
            hotspot.set_on(True)
            self.assertEqual(hotspot.status()["state"], "starting")
            self.assertTrue(hotspot.is_on())
            hotspot.set_on(False)                     # a second press while switching: ignored
            fake.hold.set()
            self.assertTrue(wait_for(lambda: hotspot.status().get("state") == "on"))
        st = hotspot.status()
        self.assertEqual((st["ssid"], st["password"], st["address"]), ("par6-98c9", "abcdefgh2345", "10.42.0.1"))
        self.assertEqual([c[-1] for c in fake.calls].count("off"), 0)

    def test_switch_off(self):
        fake = FakeHelper("on")
        with mock.patch.object(hotspot.subprocess, "run", fake):
            hotspot.set_on(False)
            self.assertTrue(wait_for(lambda: hotspot.status().get("state") == "off"))
        self.assertFalse(hotspot.is_on())

    def test_helper_failure_is_shown(self):
        fake = FakeHelper("off", rc=1, error="this box has no Wi-Fi (wlan0)")
        with mock.patch.object(hotspot.subprocess, "run", fake):
            hotspot.set_on(True)
            self.assertTrue(wait_for(lambda: hotspot.status().get("state") == "failed"))
        self.assertEqual(hotspot.status()["error"], "this box has no Wi-Fi (wlan0)")

    def test_helper_that_hangs_is_a_failure(self):
        def hangs(argv, **kw):
            raise subprocess.TimeoutExpired(argv, hotspot.TIMEOUT_S)
        with mock.patch.object(hotspot.subprocess, "run", hangs):
            hotspot.set_on(True)
            self.assertTrue(wait_for(lambda: hotspot.status().get("state") == "failed"))

    def test_new_password_only_with_a_helper_that_knows_it(self):
        """The first hotspot image's helper has no newpass: the dashboard shows no button for it (2026-12-10)."""
        self.assertFalse(hotspot.can_new_password())
        with open(self.helper, "a") as f:
            f.write('case "$1" in\n    newpass)\n        ;;\nesac\n')
        self.assertTrue(hotspot.can_new_password())
        fake = FakeHelper("on")
        with mock.patch.object(hotspot.subprocess, "run", fake):
            st = hotspot.new_password()
        self.assertEqual(fake.calls[-1], [hotspot.SUDO, "-n", self.helper, "newpass"])
        self.assertEqual(st["state"], "on")
        self.assertEqual(hotspot._cache["status"]["password"], "abcdefgh2345")    # the panel sees the new one


class PanelGettersTest(unittest.TestCase):
    def test_no_getter_hides_an_imported_module(self):
        """supervisor/data_sources.py once had a hotspot() getter next to `from utility import hotspot`: the
        panel then stopped at import on a box with the helper (2026-12-10). Read as text: importing it needs the
        robot's packages."""
        import ast
        path = os.path.join(os.path.dirname(__file__), "..", "supervisor", "data_sources.py")
        tree = ast.parse(open(path, encoding="utf-8").read())
        imported = {(a.asname or a.name).split(".")[0] for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))
                    for a in n.names}
        defined = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
        self.assertEqual(imported & defined, set())
        self.assertIn("hotspot", defined)
        self.assertIn("ethernet_mode", defined)


if __name__ == "__main__":
    unittest.main()
