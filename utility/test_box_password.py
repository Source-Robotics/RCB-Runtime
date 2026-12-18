"""Tests of utility/box_password.py with a fake system (no password changes on the machine that runs them).

python -m unittest utility.test_box_password   (from the runtime's folder)
"""
import subprocess
import unittest

from utility import box_password as bp


class FakeBox:
    """unix_chkpwd, sudo and chpasswd as the image has them (sudo asks for the password), or with password-free
    sudo (the reference robot's NOPASSWD: ALL)."""

    def __init__(self, password=bp.DEFAULT_PASSWORD, sudo_free=False, chpasswd_rc=0):
        self.password, self.sudo_free, self.chpasswd_rc = password, sudo_free, chpasswd_rc
        self.calls = []

    def __call__(self, argv, input=b"", capture_output=True, timeout=None):
        self.calls.append((argv, input))
        if argv[0] in bp.CHKPWD:
            assert argv[2] == "nonull" and input.endswith(b"\0"), (argv, input)
            return subprocess.CompletedProcess(argv, 0 if input[:-1].decode() == self.password else 7, b"", b"")
        assert argv[0] == bp.SUDO and argv[-1] == bp.CHPASSWD, argv
        data = input
        if "-n" in argv:
            if not self.sudo_free:
                return subprocess.CompletedProcess(argv, 1, b"", b"sudo: a password is required\n")
        else:
            first, data = input.split(b"\n", 1)
            if self.sudo_free:            # sudo reads nothing: chpasswd gets the current password as a line
                data = input
            elif first.decode() != self.password:
                return subprocess.CompletedProcess(argv, 1, b"", b"Sorry, try again.\n")
        if self.chpasswd_rc:
            return subprocess.CompletedProcess(argv, self.chpasswd_rc, b"", b"chpasswd: (user robot) error\n")
        user, new = data.decode().rstrip("\n").split(":", 1)
        assert user == "robot" and "\n" not in new, data
        self.password = new
        return subprocess.CompletedProcess(argv, 0, b"", b"")


class BoxPassword(unittest.TestCase):
    def setUp(self):
        self._helper = bp._helper
        bp._helper = lambda: bp.CHKPWD[0]
        bp._state.update(default=None, checked=0.0, user=None)
        self.slept = []

    def tearDown(self):
        bp._helper = self._helper

    def change(self, box, current, new, repeat=None):
        return bp.change(current, new, repeat, user="robot", run=box, sleep=self.slept.append)

    def test_check(self):
        box = FakeBox()
        self.assertIs(bp.check("boxsetup", "robot", box), True)
        self.assertIs(bp.check("nope", "robot", box), False)
        self.assertIs(bp.check("a\0b", "robot", box), False)
        self.assertIsNone(bp.check("x", "robot", lambda *a, **k: subprocess.CompletedProcess(a, 9, b"", b"")))
        bp._helper = lambda: None
        self.assertIsNone(bp.check("boxsetup", "robot", box))

    def test_problems(self):
        self.assertIn("differ", bp.problem("abcdefgh1", "abcdefgh2", "x"))
        self.assertIn("at least", bp.problem("short", "short", "x"))
        self.assertIn("line break", bp.problem("abcd\nefgh", "abcd\nefgh", "x"))
        self.assertIn("space", bp.problem(" abcdefgh", " abcdefgh", "x"))
        self.assertIn("factory", bp.problem(bp.DEFAULT_PASSWORD, bp.DEFAULT_PASSWORD, "x"))
        self.assertIn("same", bp.problem("abcdefgh1", "abcdefgh1", "abcdefgh1"))
        self.assertIsNone(bp.problem("Robot:arm 2026", "Robot:arm 2026", "boxsetup"))

    def test_change_where_sudo_asks(self):
        box = FakeBox()
        ok, text = self.change(box, "boxsetup", "Robot:arm 2026")
        self.assertTrue(ok, text)
        self.assertEqual(box.password, "Robot:arm 2026")
        sudo_s = [c for c in box.calls if c[0][0] == bp.SUDO and "-S" in c[0]]
        self.assertEqual(sudo_s[0][1], b"boxsetup\nrobot:Robot:arm 2026\n")
        self.assertIs(bp.known_state()["default"], False)

    def test_change_with_password_free_sudo(self):
        box = FakeBox(password="own-old-1", sudo_free=True)
        ok, text = self.change(box, "own-old-1", "own-new-22")
        self.assertTrue(ok, text)
        self.assertEqual(box.password, "own-new-22")
        self.assertFalse(any("-S" in c[0] for c in box.calls if c[0][0] == bp.SUDO), "sudo -n was enough")

    def test_wrong_current_password_changes_nothing(self):
        for free in (False, True):              # also where sudo would not have asked
            box = FakeBox(sudo_free=free)
            ok, text = self.change(box, "guess-1234", "Robot:arm 2026")
            self.assertFalse(ok)
            self.assertIn("not right", text)
            self.assertEqual(box.password, bp.DEFAULT_PASSWORD)
            self.assertFalse(any(c[0][0] == bp.SUDO for c in box.calls))
        self.assertEqual(self.slept, [bp.WRONG_DELAY_S, bp.WRONG_DELAY_S])

    def test_refusals_before_anything_runs(self):
        box = FakeBox()
        ok, text = self.change(box, "boxsetup", "abcdefgh1", "abcdefgh2")
        self.assertFalse(ok)
        self.assertIn("differ", text)
        self.assertEqual(box.calls, [])

    def test_chpasswd_failure_is_said(self):
        box = FakeBox(chpasswd_rc=1)
        ok, text = self.change(box, "boxsetup", "Robot:arm 2026")
        self.assertFalse(ok)
        self.assertIn("chpasswd: (user robot) error", text)
        self.assertEqual(box.password, bp.DEFAULT_PASSWORD)

    def test_is_default_is_remembered(self):
        box = FakeBox()
        self.assertIs(bp.is_default(run=box), True)
        n = len(box.calls)
        self.assertIs(bp.is_default(run=box), True)
        self.assertEqual(len(box.calls), n, "the second call does not check again")
        box.password = "changed-elsewhere"
        self.assertIs(bp.is_default(refresh=True, run=box), False)


if __name__ == "__main__":
    unittest.main()
