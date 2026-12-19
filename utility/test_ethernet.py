"""Tests of utility/ethernet.py: the checks, the parsers, the setting read from the helper's files, and the calls to
the helper (faked: nothing changes on the machine that runs them).

python -m unittest utility.test_ethernet   (from the runtime's folder)
"""
import os
import subprocess
import tempfile
import time
import unittest
from unittest import mock

from utility import ethernet as eth


class CheckFixedTest(unittest.TestCase):
    def ok(self, *args):
        err, checked = eth.check_fixed(*args)
        self.assertEqual(err, "", args)
        return checked

    def bad(self, *args):
        err, checked = eth.check_fixed(*args)
        self.assertTrue(err, args)
        self.assertEqual(checked, {})
        return err

    def test_good(self):
        self.assertEqual(self.ok("192.168.1.50", "255.255.255.0", "192.168.1.1", "192.168.1.1, 1.1.1.1"),
                         {"cidr": "192.168.1.50/24", "gateway": "192.168.1.1", "dns": "192.168.1.1,1.1.1.1"})
        self.assertEqual(self.ok(" 10.0.5.7 ", "/16", "", ""), {"cidr": "10.0.5.7/16", "gateway": "-", "dns": "-"})
        self.assertEqual(self.ok("172.16.0.9", "24", "", "8.8.8.8")["dns"], "8.8.8.8")

    def test_masks(self):
        self.assertEqual(eth.prefix_of("255.255.255.0"), 24)
        self.assertEqual(eth.prefix_of("255.255.0.0"), 16)
        self.assertEqual(eth.prefix_of("/24"), 24)
        with self.assertRaises(ValueError):
            eth.prefix_of("255.0.255.0")
        self.assertIn("mask", self.bad("192.168.1.50", "255.0.255.0"))
        self.assertIn("8", self.bad("192.168.1.50", "31"))
        self.assertIn("8", self.bad("10.1.2.3", "7"))

    def test_bad_addresses(self):
        self.assertIn("not an address", self.bad("192.168.1", "24"))
        self.assertIn("not an address", self.bad("192.168.1.050", "24"))      # leading zero: refused, as the helper
        self.assertIn("network's own", self.bad("192.168.1.0", "24"))
        self.assertIn("broadcast", self.bad("192.168.1.255", "24"))
        self.assertIn("automatic", self.bad("169.254.10.10", "16"))
        self.assertIn("cannot be", self.bad("127.0.0.5", "8"))
        self.assertIn("cannot be", self.bad("224.0.0.5", "24"))
        self.assertIn("cannot be", self.bad("0.1.2.3", "24"))

    def test_hotspot_range_refused(self):
        self.assertIn("hotspot", self.bad("10.42.0.5", "24"))
        self.assertIn("hotspot", self.bad("10.1.2.3", "8"))                    # 10.0.0.0/8 holds 10.42.0.0/24
        self.ok("10.42.1.5", "24")                                             # next door: fine

    def test_gateway_and_dns(self):
        self.assertIn("same range", self.bad("192.168.1.50", "24", "192.168.2.1"))
        self.assertIn("box's own", self.bad("192.168.1.50", "24", "192.168.1.50"))
        self.assertIn("not an address", self.bad("192.168.1.50", "24", "router"))
        self.assertIn("one to three", self.bad("192.168.1.50", "24", "", "1.1.1.1 8.8.8.8 9.9.9.9 8.8.4.4"))
        self.assertIn("DNS", self.bad("192.168.1.50", "24", "", "8.8.8.x"))


class NameTest(unittest.TestCase):
    def test_names(self):
        self.assertEqual(eth.check_name("par6-cell2"), ("", "par6-cell2"))
        self.assertEqual(eth.check_name(" PAR6-Lab "), ("", "par6-lab"))     # names are not case-sensitive
        self.assertEqual(eth.check_name("a" * 32)[1], "a" * 32)
        for bad in ("", "-x", "x-", "par6_lab", "par6.lab", "a b", "čelik", "a" * 33):
            err, name = eth.check_name(bad)
            self.assertTrue(err, bad)
            self.assertEqual(name, "")


class ParseTest(unittest.TestCase):
    IP_JSON = ('[{"ifindex":2,"ifname":"eth0","addr_info":['
               '{"family":"inet","local":"192.168.0.218","prefixlen":24,"dynamic":true,"valid_life_time":86388},'
               '{"family":"inet","local":"192.168.1.50","prefixlen":24,"valid_life_time":4294967295},'
               '{"family":"inet","local":"169.254.125.79","prefixlen":16}]}]')

    def test_addresses(self):
        self.assertEqual(eth.parse_addresses(self.IP_JSON), [
            {"address": "192.168.0.218", "prefix": 24, "kind": "router"},
            {"address": "192.168.1.50", "prefix": 24, "kind": "fixed"},
            {"address": "169.254.125.79", "prefix": 16, "kind": "auto"}])
        self.assertEqual(eth.parse_addresses(""), [])
        self.assertEqual(eth.parse_addresses("not json"), [])

    def test_gateway_and_dns(self):
        self.assertEqual(eth.parse_gateway('[{"dst":"default","gateway":"192.168.0.1","dev":"eth0"}]'), "192.168.0.1")
        self.assertEqual(eth.parse_gateway("[]"), "")
        self.assertEqual(eth.parse_dns("Link 2 (eth0): 192.168.0.1 1.1.1.1\n"), ["192.168.0.1", "1.1.1.1"])
        self.assertEqual(eth.parse_dns("Link 2 (eth0):\n"), [])
        self.assertEqual(eth.parse_dns(""), [])


class SettingTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.kept = os.path.join(self.tmp.name, "kept")
        self.tried = os.path.join(self.tmp.name, "try")
        self.helper = os.path.join(self.tmp.name, "rcb-network")
        with open(self.helper, "w") as f:
            f.write("#!/bin/sh\n")
        self.patches = [mock.patch.object(eth, "KEPT_FILE", self.kept), mock.patch.object(eth, "TRY_FILE", self.tried),
                        mock.patch.object(eth, "HELPER", self.helper),
                        mock.patch.object(eth.os, "geteuid", lambda: 1000, create=True)]
        for p in self.patches:
            p.start()
        eth._panel["busy"] = False

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def write(self, path, text):
        with open(path, "w") as f:
            f.write(text)

    def test_automatic_when_no_files(self):
        self.assertEqual(eth.setting(), {"mode": "auto"})
        self.assertEqual(eth.panel_mode(), "auto")

    def test_kept_fixed(self):
        self.write(self.kept, "address=192.168.1.50/24\ngateway=192.168.1.1\ndns=-\n")
        self.assertEqual(eth.setting(), {"mode": "fixed", "address": "192.168.1.50/24", "gateway": "192.168.1.1",
                                         "dns": "-"})
        self.assertEqual(eth.panel_mode(), "fixed")

    def test_trying_counts_down(self):
        now = time.time()
        self.write(self.tried, f"mode=fixed\naddress=192.168.1.50/24\ngateway=-\ndns=-\nuntil={int(now) + 100}\n")
        st = eth.setting(now=now)
        self.assertEqual((st["mode"], st["trying"], st["try_address"]), ("auto", "fixed", "192.168.1.50/24"))
        self.assertTrue(99 <= st["try_left"] <= 100)
        self.assertEqual(eth.setting(now=now + 500)["try_left"], 0)
        self.assertEqual(eth.panel_mode(), "trying")

    def test_calls_go_through_sudo(self):
        calls = []

        def fake(argv, capture_output=True, text=True, timeout=None):
            calls.append(list(argv))
            if argv[-1] == "keep":
                return subprocess.CompletedProcess(argv, 1, "error=no change is being tried\n", "")
            return subprocess.CompletedProcess(argv, 0, "mode=auto\ntrying=fixed\n", "")
        with mock.patch.object(eth.subprocess, "run", fake):
            err, checked = eth.check_fixed("192.168.1.50", "24", "192.168.1.1", "")
            self.assertEqual(eth.try_fixed(checked)["trying"], "fixed")
            self.assertEqual(eth.keep(), {"error": "no change is being tried"})
            eth.undo()
            eth.try_auto()
        self.assertEqual(calls[0], [eth.SUDO, "-n", self.helper, "try", "fixed", "192.168.1.50/24", "192.168.1.1", "-"])
        self.assertEqual([c[3:] for c in calls[1:]], [["keep"], ["undo"], ["try", "auto"]])

    def test_helper_that_hangs_is_an_error(self):
        def hangs(argv, **kw):
            raise subprocess.TimeoutExpired(argv, eth.TIMEOUT_S)
        with mock.patch.object(eth.subprocess, "run", hangs):
            self.assertIn("error", eth.auto_now())

    def test_panel_auto_runs_in_the_background(self):
        calls = []

        def fake(argv, **kw):
            calls.append(argv[-1])
            time.sleep(0.2)
            return subprocess.CompletedProcess(argv, 0, "mode=auto\n", "")
        with mock.patch.object(eth.subprocess, "run", fake):
            t0 = time.monotonic()
            eth.panel_auto()
            self.assertLess(time.monotonic() - t0, 0.1)          # the panel's loop does not wait
            self.assertEqual(eth.panel_mode(), "...")
            eth.panel_auto()                                    # a second press while it runs: ignored
            end = time.monotonic() + 3
            while eth._panel["busy"] and time.monotonic() < end:
                time.sleep(0.01)
        self.assertEqual(calls, ["auto"])
        self.assertEqual(eth.panel_mode(), "auto")

    def test_conflict_at_the_start(self):
        """Another device answered on the kept fixed address at this start: the box took an automatic one."""
        self.write(self.kept, "address=192.168.0.123/24\ngateway=192.168.0.1\ndns=-\n")
        with mock.patch.object(eth, "CONFLICT_FILE", os.path.join(self.tmp.name, "conflict")):
            self.write(eth.CONFLICT_FILE, "address=192.168.0.123\nmac=aa:bb:cc:00:11:22\nat=2026-12-10T18:00:00\n")
            st = eth.setting()
            self.assertEqual((st["mode"], st["conflict"], st["conflict_mac"]),
                             ("fixed", "192.168.0.123", "aa:bb:cc:00:11:22"))
            self.assertEqual(eth.panel_mode(), "conflict")
            os.remove(eth.CONFLICT_FILE)
            self.assertEqual(eth.panel_mode(), "fixed")

    def test_rename_and_recheck_go_through_sudo(self):
        calls = []

        def fake(argv, **kw):
            calls.append(list(argv))
            return subprocess.CompletedProcess(argv, 0, "name=par6-cell2\nmode=auto\n", "")
        with mock.patch.object(eth.subprocess, "run", fake):
            self.assertEqual(eth.rename("par6-cell2")["name"], "par6-cell2")
            eth.recheck()
        self.assertEqual([c[3:] for c in calls], [["name", "par6-cell2"], ["recheck"]])
        self.assertFalse(eth.can_rename())                  # this test's helper has no "name)" case
        with open(self.helper, "a") as f:
            f.write('case "$1" in\n    name)\n        ;;\nesac\n')
        self.assertTrue(eth.can_rename())

    def test_url_with_and_without_port_80(self):
        with mock.patch.object(eth, "web_port", lambda: True):
            self.assertEqual(eth.url("par6-98c9.local"), "http://par6-98c9.local")
        with mock.patch.object(eth, "web_port", lambda: False):
            self.assertEqual(eth.url("10.42.0.1"), "http://10.42.0.1:8081")

    def test_no_helper(self):
        os.remove(self.helper)
        self.assertFalse(eth.available())
        eth.panel_auto()                                        # nothing happens, nothing raises
        self.assertFalse(eth._panel["busy"])


if __name__ == "__main__":
    unittest.main()
