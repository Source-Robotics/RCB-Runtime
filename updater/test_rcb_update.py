#!/usr/bin/env python3
"""Tests of rcb_update.py on folders made here (Linux: symlinks, openssl).   python3 -m unittest -v test_rcb_update
(from this folder). No Python environment is built: the store gets a ready-made one for the bundle's requirements."""
import contextlib
import errno
import hashlib
import io
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path

import rcb_update as ru

HERE = Path(__file__).resolve().parent
XML_BASE = b"""<robot>
    <joints>
        <joint id="0"><KPV>0.10</KPV> <!-- gain --></joint>
        <joint id="1"><KPV>0.20</KPV></joint>
    </joints>
</robot>
"""


def write(root: Path, files: dict):
    for rel, data in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data if isinstance(data, bytes) else data.encode())


def sha(data) -> str:
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()


AUTORUN_IN = '#!/bin/bash\nBOX="{{REPO}}"\n# rcb_update.py at-start\n"$BOX/.venv/bin/python3" supervisor.py\n'


def release_files(version: str, xml: bytes, tool_py: str = "print(1)\n", extra=None) -> dict:
    files = {"VERSION": version + "\n", "supervisor.py": "pass\n", "requirements.txt": "numpy==1\n",
             "robots/PAR6.xml": xml, "tools/tool.py": tool_py, "robots/calib.json": "{}\n",
             "logs/.gitkeep": "", "systemd/autorun.sh.in": AUTORUN_IN,
             "updater/rcb_update.py": (HERE / "rcb_update.py").read_bytes(),
             "updater/settings_merge.py": (HERE / "settings_merge.py").read_bytes()}
    files.update(extra or {})
    return files


class CarryOver(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)

    def test_the_rules(self):
        base = {"a.xml": XML_BASE, "code.py": "old\n", "data.json": "{}\n", "gone.json": "1\n", "del.txt": "x\n",
                "same.txt": "s\n"}
        new = {"a.xml": XML_BASE.replace(b"0.20", b"0.25"), "code.py": "new\n", "data.json": "{}\n",
               "del.txt": "x\n", "same.txt": "s\n", "added.py": "n\n"}
        box = {"a.xml": XML_BASE.replace(b"0.10", b"0.135"), "code.py": "mine\n", "data.json": '{"cal": 1}\n',
               "gone.json": "2\n", "same.txt": "s\n", "logs/run.log": "log\n", "programs/p.json": "prog\n"}
        write(self.tmp / "base", base)
        write(self.tmp / "new", new)
        write(self.tmp / "box", box)
        os.mkfifo(self.tmp / "box" / ".lgd-test")          # the runtime's named pipes are not carried over
        base_files = {k: sha(v) for k, v in base.items()}
        upd = self.tmp / "upd"
        dry = ru.carry_over(self.tmp / "box", self.tmp / "base", base_files, self.tmp / "new", None, dry_run=True)
        self.assertEqual((self.tmp / "new" / "code.py").read_text(), "new\n", "a dry run writes nothing")
        rep = ru.carry_over(self.tmp / "box", self.tmp / "base", base_files, self.tmp / "new", upd, dry_run=False)
        self.assertEqual({k: v for k, v in dry.items() if k != "merged"}, {k: v for k, v in rep.items() if k != "merged"})
        merged = (self.tmp / "new" / "a.xml").read_bytes()
        self.assertIn(b"<KPV>0.135</KPV> <!-- gain -->", merged)        # the box's value, the release's comment
        self.assertIn(b"<KPV>0.25</KPV>", merged)                        # the release's new value
        self.assertEqual((self.tmp / "new" / "code.py").read_text(), "new\n")          # code: the release's
        self.assertEqual((upd / "before" / "code.py").read_text(), "mine\n")
        self.assertEqual((self.tmp / "new" / "data.json").read_text(), '{"cal": 1}\n')  # only the box changed it
        self.assertFalse((self.tmp / "new" / "del.txt").exists())                       # the box deleted it
        self.assertEqual((self.tmp / "new" / "logs" / "run.log").read_text(), "log\n")  # the box's own files
        self.assertEqual((self.tmp / "new" / "programs" / "p.json").read_text(), "prog\n")
        self.assertEqual((upd / "after" / "a.xml").read_bytes(), merged)
        self.assertEqual(rep["dropped"], ["gone.json"])
        self.assertEqual(rep["release_code"], ["code.py"])
        self.assertEqual(rep["kept"], ["data.json"])
        self.assertEqual(rep["deleted"], ["del.txt"])
        self.assertEqual(rep["carried"], 2)
        self.assertFalse((self.tmp / "new" / ".lgd-test").exists())
        text = ru.report_text(rep, ["head"])
        self.assertIn("robot / joints / joint[id=0] / KPV: 0.135", text)
        self.assertIn("the RELEASE's copy is used", text)


def make_key(folder: Path, name: str) -> Path:
    key = folder / f"{name}.key"
    subprocess.run(["openssl", "genpkey", "-algorithm", "ed25519", "-out", str(key)], check=True, capture_output=True)
    subprocess.run(["openssl", "pkey", "-in", str(key), "-pubout", "-out", str(folder / f"{name}.pem")], check=True,
                   capture_output=True)
    return key


def make_bundle(folder: Path, version: str, commit: str, files: dict, key: Path | None, tamper=False) -> Path:
    stage = folder / f"stage-{version}"
    write(stage / "runtime", files)
    write(stage / "description" / "par6_description", {"package.xml": "<package><version>2.19.1</version></package>"})
    (stage / "wheels").mkdir(parents=True)
    manifest = {"format": 1, "name": "rcb-runtime", "version": version, "commit": commit, "ref": f"v{version}",
                "python": "cp311", "requirements_sha256": sha(files["requirements.txt"]),
                "files": {k: sha(v) for k, v in files.items()}, "wheels": []}
    (stage / "manifest.json").write_text(json.dumps(manifest))
    payload = folder / f"payload-{version}.tar.gz"
    with tarfile.open(payload, "w:gz") as tf:
        for name in ("manifest.json", "runtime", "wheels", "description"):
            tf.add(stage / name, arcname=name)
    data = payload.read_bytes()
    signed = json.dumps({"format": 1, "name": "rcb-runtime", "version": version, "commit": commit,
                         "ref": f"v{version}", "payload": "payload.tar.gz", "payload_size": len(data),
                         "payload_sha256": sha(data)}).encode()
    if tamper:
        data = data[:-1] + bytes([data[-1] ^ 1])
    out = folder / f"rcb-runtime-{version}.rcb"
    with tarfile.open(out, "w") as tf:
        def add(name, blob):
            info = tarfile.TarInfo(name)
            info.size = len(blob)
            tf.addfile(info, io.BytesIO(blob))
        add("signed.json", signed)
        if key is not None:
            (folder / "s.json").write_bytes(signed)
            subprocess.run(["openssl", "pkeyutl", "-sign", "-inkey", str(key), "-rawin", "-in", str(folder / "s.json"),
                            "-out", str(folder / "s.sig")], check=True, capture_output=True)
            add("signed.json.sig", (folder / "s.sig").read_bytes())
        add("payload.tar.gz", data)
    return out


class WholeCycle(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.keys = self.tmp / "keys"
        self.keys.mkdir()
        self.key = make_key(self.keys, "maintainer")
        self.box = self.tmp / "Desktop" / "RCB-Runtime"
        self.store = self.tmp / "store"
        self.v1 = release_files("1.0.0", XML_BASE, extra={"release/keys/maintainer.pem": (self.keys / "maintainer.pem").read_bytes()})
        self.v2 = release_files("1.1.0", XML_BASE.replace(b"0.20", b"0.25"), tool_py="print(2)\n",
                                extra={"release/keys/maintainer.pem": (self.keys / "maintainer.pem").read_bytes()})
        # the box: a git checkout of 1.0.0, with a tuned value, a log and a program
        write(self.box, self.v1)
        subprocess.run(["git", "init", "-q", str(self.box)], check=True)
        subprocess.run(["git", "-C", str(self.box), "add", "-A"], check=True)
        subprocess.run(["git", "-C", str(self.box), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "v1"],
                       check=True)
        write(self.box, {"robots/PAR6.xml": XML_BASE.replace(b"0.10", b"0.135"), "logs/RTI.log": "x\n",
                         "programs/p.json": "{}\n"})
        # the Python environment the bundle asks for, ready (no pip here)
        venv = self.store / "venvs" / f"cp311-{sha(self.v2['requirements.txt'])[:16]}"
        (venv / "bin").mkdir(parents=True)
        (venv / ".rcb-ok").write_text("test\n")

    def run_cmd(self, *args) -> int:
        return ru.main(["--store", str(self.store), *args])

    def test_verify_prepare_install_rollback(self):
        good = make_bundle(self.tmp, "1.1.0", "b" * 40, self.v2, self.key)
        unsigned = make_bundle(self.tmp / "u", "1.1.0", "b" * 40, self.v2, None)
        tampered = make_bundle(self.tmp / "t", "1.1.0", "b" * 40, self.v2, self.key, tamper=True)

        info = ru.verify_bundle(good, self.box / "release" / "keys")
        self.assertEqual((info["signer"], info["id"]), ("maintainer", "1.1.0-" + "b" * 12))
        with self.assertRaisesRegex(ru.UpdateError, "SHA-256"):
            ru.verify_bundle(tampered, self.box / "release" / "keys")
        self.assertEqual(self.run_cmd("prepare", str(unsigned), "--repo", str(self.box), "--any-machine"), 2)
        self.assertFalse(self.box.with_name("RCB-Runtime_PENDING").exists())
        # the dashboard learns why, to offer the same file again (2026-12-11)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.run_cmd("--json", "prepare", str(unsigned), "--repo", str(self.box), "--any-machine")
        res = json.loads(buf.getvalue().strip().splitlines()[-1])
        self.assertEqual((res["ok"], res["data"]), (False, {"unsigned": True, "bundle": str(unsigned)}))

        (self.tmp / "Desktop" / "autorun.sh").write_text("#!/bin/bash\n# edited by hand on this box\n")
        self.assertEqual(self.run_cmd("prepare", str(good), "--repo", str(self.box), "--any-machine"), 0)
        pending = self.box.with_name("RCB-Runtime_PENDING")
        self.assertTrue((pending / ".venv").is_symlink())
        self.assertIn(str(self.box), (self.tmp / "Desktop" / "autorun.sh").read_text())
        kept = list((self.store / "autorun-before").iterdir())
        self.assertEqual([k.read_text() for k in kept], ["#!/bin/bash\n# edited by hand on this box\n"],
                         "the start script from before is kept")
        self.assertTrue((self.store / "bin" / "rcb_update.py").exists())
        self.assertEqual((self.box / "robots" / "PAR6.xml").read_bytes(), XML_BASE.replace(b"0.10", b"0.135"),
                         "prepare changes nothing in use")

        ru._spawn_watch = lambda p, out: None              # no watcher process in a test
        self.assertEqual(self.run_cmd("at-start", "--repo", str(self.box)), 0)
        self.assertEqual((self.box / "VERSION").read_text(), "1.1.0\n")
        xml = (self.box / "robots" / "PAR6.xml").read_bytes()
        self.assertIn(b"0.135", xml)
        self.assertIn(b"0.25", xml)
        self.assertEqual((self.box / "logs" / "RTI.log").read_text(), "x\n")
        self.assertEqual((self.box / "programs" / "p.json").read_text(), "{}\n")
        self.assertFalse((self.box / ".git").exists())
        gits = list(self.box.parent.glob("RCB-Runtime_git-*"))
        self.assertEqual(len(gits), 1)
        self.assertTrue((gits[0] / ".git").is_dir(), "the git checkout is kept whole")
        updates = list((self.store / "updates").iterdir())
        self.assertEqual(len(updates), 1)
        report = (updates[0] / "report.txt").read_text()
        self.assertIn("robot / joints / joint[id=0] / KPV: 0.135", report)
        self.assertEqual((updates[0] / "before" / "robots" / "PAR6.xml").read_bytes(),
                         XML_BASE.replace(b"0.10", b"0.135"))
        st = json.loads((self.store / "state.json").read_text())
        self.assertEqual(st["installed"], "1.1.0-" + "b" * 12)
        self.assertTrue(st["trial"])
        # The watcher's own command line must parse (the first one put --store after the command's name).
        argv = ru.watch_argv(ru.Paths(str(self.box), str(self.store)))
        args = ru.build_parser().parse_args(argv[2:])
        self.assertEqual((args.fn, args.store, args.repo), (ru.cmd_watch, str(self.store), str(self.box)))

        self.assertEqual(self.run_cmd("rollback", "--repo", str(self.box)), 0)
        self.assertEqual(self.run_cmd("at-start", "--repo", str(self.box)), 0)
        self.assertEqual((self.box / "VERSION").read_text(), "1.0.0\n")
        self.assertTrue((self.box / ".git").is_dir(), "back to the git checkout")
        self.assertEqual((self.box / "robots" / "PAR6.xml").read_bytes(), XML_BASE.replace(b"0.10", b"0.135"))
        self.assertTrue((self.box.with_name("RCB-Runtime_FAILED") / "VERSION").exists())
        self.assertIn("ROLLED BACK", (updates[0] / "report.txt").read_text())
        self.assertEqual(self.run_cmd("at-start", "--repo", str(self.box)), 0)      # nothing to do: nothing changes
        self.assertEqual((self.box / "VERSION").read_text(), "1.0.0\n")

    def test_release_to_release_with_backup(self):
        good = make_bundle(self.tmp, "1.1.0", "b" * 40, self.v2, self.key)
        ru._spawn_watch = lambda p, out: None
        self.assertEqual(self.run_cmd("prepare", str(good), "--repo", str(self.box), "--any-machine"), 0)
        self.assertEqual(self.run_cmd("at-start", "--repo", str(self.box)), 0)
        st = json.loads((self.store / "state.json").read_text())
        st["trial"] = None                                   # as if the watcher had found it well
        (self.store / "state.json").write_text(json.dumps(st))
        v3 = release_files("1.2.0", XML_BASE.replace(b"0.20", b"0.30"),
                           extra={"release/keys/maintainer.pem": (self.keys / "maintainer.pem").read_bytes()})
        venv = self.store / "venvs" / f"cp311-{sha(v3['requirements.txt'])[:16]}"
        self.assertTrue(venv.exists(), "same requirements: the same environment")
        b3 = make_bundle(self.tmp / "3", "1.2.0", "c" * 40, v3, self.key)
        self.assertEqual(self.run_cmd("prepare", str(b3), "--repo", str(self.box), "--any-machine"), 0)
        self.assertEqual(self.run_cmd("at-start", "--repo", str(self.box)), 0)
        self.assertEqual((self.box / "VERSION").read_text(), "1.2.0\n")
        xml = (self.box / "robots" / "PAR6.xml").read_bytes()
        self.assertIn(b"0.135", xml)                          # the box's value survives two updates
        self.assertIn(b"0.30", xml)
        self.assertEqual((self.box.with_name("RCB-Runtime_BACKUP") / "VERSION").read_text(), "1.1.0\n")

        # The cleanup after a good start: the installed release and the one before it stay, with their environment.
        (self.store / "venvs" / "cp311-0000000000000000").mkdir()          # an environment nothing links to
        (self.store / "incoming").mkdir(exist_ok=True)
        (self.store / "incoming" / "uploaded-before.rcb").write_text("x")  # an uploaded bundle, unpacked long ago
        st = json.loads((self.store / "state.json").read_text())
        removed = ru.prune_store(ru.Paths(str(self.box), str(self.store)), st, ru.Out(False))
        self.assertEqual(sorted(d.name for d in (self.store / "releases").iterdir()),
                         ["1.1.0-" + "b" * 12, "1.2.0-" + "c" * 12])
        self.assertEqual([d.name for d in (self.store / "venvs").iterdir()], [venv.name])
        self.assertIn("venvs/cp311-0000000000000000", removed)
        self.assertIn("incoming/uploaded-before.rcb", removed)
        self.assertFalse((self.store / "incoming" / "uploaded-before.rcb").exists())
        self.assertTrue(any(r.startswith("releases/git-") for r in removed), removed)

        # "Go back" after the watcher found the start good: the note still lands in that update's report.
        st = json.loads((self.store / "state.json").read_text())
        st["trial"] = None
        (self.store / "state.json").write_text(json.dumps(st))
        self.assertEqual(self.run_cmd("rollback", "--repo", str(self.box), "--reason", "the person went back"), 0)
        self.assertEqual(self.run_cmd("at-start", "--repo", str(self.box)), 0)
        self.assertEqual((self.box / "VERSION").read_text(), "1.1.0\n")
        last = sorted((self.store / "updates").glob("*_to_1.2.0-" + "c" * 12))[-1]
        self.assertIn("ROLLED BACK", (last / "report.txt").read_text())
        self.assertTrue(json.loads((last / "report.json").read_text())["status"].startswith("ROLLED BACK"))

    def test_first_install(self):
        """The image build's step: a box with no runtime gets one, as if the updater had installed it."""
        box = self.tmp / "fresh" / "Desktop" / "RCB-Runtime"
        b = make_bundle(self.tmp / "f", "1.1.0", "b" * 40, self.v2, self.key)

        def first(*extra):
            return ru.main(["--store", str(self.store), "first-install", str(b), "--repo", str(box), *extra])
        self.assertEqual(first("--sha256", "0" * 64), 2, "a bundle that is not the pinned one is refused")
        self.assertFalse(box.exists())
        self.assertEqual(first("--sha256", ru.sha256_file(b)), 0)
        self.assertEqual((box / "VERSION").read_text(), "1.1.0\n")
        self.assertTrue((box / ".venv").is_symlink())
        self.assertTrue((box / "logs").is_dir() and (box / "temp_data").is_dir())
        autorun = (box.parent / "autorun.sh").read_text()
        self.assertIn(f'BOX="{box}"', autorun)
        self.assertIn("rcb_update.py", autorun)
        self.assertTrue((self.store / "bin" / "rcb_update.py").exists())
        st = json.loads((self.store / "state.json").read_text())
        self.assertEqual((st["installed"], st["trial"]), ("1.1.0-" + "b" * 12, None))
        firsts = [d.name for d in (self.store / "updates").iterdir()]
        self.assertTrue(len(firsts) == 1 and firsts[0].endswith("_none_to_1.1.0-" + "b" * 12), firsts)
        self.assertEqual(first(), 2, "a second first install is refused")

        # Its first update: the release is the base, and the release's key is the box's, so a signed bundle is
        # installed without --allow-unsigned.
        v3 = release_files("1.2.0", XML_BASE.replace(b"0.20", b"0.30"),
                           extra={"release/keys/maintainer.pem": (self.keys / "maintainer.pem").read_bytes()})
        b3 = make_bundle(self.tmp / "f3", "1.2.0", "c" * 40, v3, self.key)
        self.assertEqual(ru.main(["--store", str(self.store), "prepare", str(b3), "--repo", str(box),
                                  "--any-machine"]), 0)
        self.assertEqual(json.loads((self.store / "state.json").read_text())["pending"]["base"], "1.1.0-" + "b" * 12)

    def _venv_for(self, store: Path, files: dict):
        venv = store / "venvs" / f"cp311-{sha(files['requirements.txt'])[:16]}"
        (venv / "bin").mkdir(parents=True, exist_ok=True)
        (venv / ".rcb-ok").write_text("test\n")

    def test_save_and_restore(self):
        """A box saved, a new card flashed with a NEWER release, the save put back (2026-12-10)."""
        ru._spawn_watch = lambda p, out: None
        ru.SAVE_MAX_FILE, old_max = 4000, ru.SAVE_MAX_FILE
        self.addCleanup(setattr, ru, "SAVE_MAX_FILE", old_max)
        # Box A: installed from the image with 1.1.0, then used: tuned, calibrated, programmed.
        a, store_a = self.tmp / "a" / "Desktop" / "RCB-Runtime", self.tmp / "store-a"
        self._venv_for(store_a, self.v2)
        b2 = make_bundle(self.tmp / "b2", "1.1.0", "b" * 40, self.v2, self.key)
        self.assertEqual(ru.main(["--store", str(store_a), "first-install", str(b2), "--repo", str(a)]), 0)
        mastering = '{"version": 1, "arms": {"PAR6-AAAA": {"name": "grey", "joints": {"J1": {}, "J2": {}}}}}\n'
        arms = '{"version": 1, "arms": [{"uid": "PAR6-AAAA", "name": "grey", "homings": 3}]}\n'
        write(a, {"robots/PAR6.xml": XML_BASE.replace(b"0.10", b"0.135").replace(b"0.20", b"0.25"),
                  "robots/calib.json": '{"cal": 1}\n', "tools/tool.py": "mine\n",
                  "temp_data/mastering.json": mastering, "temp_data/homing_arms.json": arms,
                  "programs/p.json": '{"blocks": 1}\n', "programs/evil.py": "import os\n", "notes.txt": "mine\n",
                  "release/keys/evil.pem": "not a key\n", "logs/RTI.log": "x\n", "temp_data/joblib_data.pkl": "p",
                  "temp_data/restart_request": "1 SERVICE x\n", "temp_data/big.bin": "z" * 5000})
        out = io.StringIO()
        import contextlib
        with contextlib.redirect_stdout(out):
            self.assertEqual(ru.main(["--store", str(store_a), "--json", "save", "--repo", str(a)]), 0)
        res = json.loads(out.getvalue().strip().splitlines()[-1])
        saved = Path(res["data"]["path"])
        self.assertTrue(saved.is_file() and saved.name.startswith("rcb-box_"), saved)
        with tarfile.open(saved) as tf:
            meta = json.loads(tf.extractfile("save.json").read())
            self.assertIn("README.txt", tf.getnames())
        files = meta["files"]
        self.assertEqual(files["robots/PAR6.xml"]["kind"], "changed")
        self.assertEqual(files["temp_data/mastering.json"]["kind"], "own")
        self.assertIn("programs/evil.py", files, "a save keeps everything of the box's own, code too")
        skipped = dict(meta["skipped"])
        self.assertEqual(skipped["logs/RTI.log"], "a log")
        self.assertIn("pickle", skipped["temp_data/joblib_data.pkl"])
        self.assertIn("marker", skipped["temp_data/restart_request"])
        self.assertIn("larger than", skipped["temp_data/big.bin"])
        self.assertNotIn("updater/rcb_update.py", skipped, "a large release file that is untouched is not listed")
        self.assertEqual([x["uid"] for x in meta["arms"]], ["PAR6-AAAA"])
        self.assertIn("PAR6-AAAA 'grey'", res["data"]["summary"])

        # Not enough room (2026-12-12: a save filled a development robot's card): refused before anything is written,
        # with the folders that make it big. A disk that fills meanwhile: the unfinished file deleted, a plain message.
        saves = store_a / "saves"
        listed = sorted(f.name for f in saves.iterdir())

        def save_a():
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = ru.main(["--store", str(store_a), "--json", "save", "--repo", str(a)])
            return code, json.loads(out.getvalue().strip().splitlines()[-1])
        old_keep, old_add = ru.SAVE_KEEP_FREE, ru._tar_add
        self.addCleanup(setattr, ru, "SAVE_KEEP_FREE", old_keep)
        self.addCleanup(setattr, ru, "_tar_add", old_add)
        ru.SAVE_KEEP_FREE = 1 << 62
        code, res = save_a()
        self.assertEqual(code, 2)
        self.assertIn("not enough room", res["message"])
        self.assertIn("Nothing was written", res["message"])
        self.assertGreater(res["data"]["need"], 0)
        self.assertIn("temp_data/", [d for d, _ in res["data"]["biggest"]])
        self.assertEqual(sorted(f.name for f in saves.iterdir()), listed)
        ru.SAVE_KEEP_FREE = old_keep

        def disk_full(*_args, **_kw):
            raise OSError(errno.ENOSPC, "No space left on device")
        ru._tar_add = disk_full
        code, res = save_a()
        self.assertEqual((code, res["data"]), (2, {"no_space": True}))
        self.assertIn("the unfinished save was deleted", res["message"])
        self.assertEqual(sorted(f.name for f in saves.iterdir()), listed)
        ru._tar_add = old_add

        # Box B: a new card with a NEWER release (the default for joint 1 changed), used a little since.
        bx, store_b = self.tmp / "b" / "Desktop" / "RCB-Runtime", self.tmp / "store-b"
        v3 = release_files("1.2.0", XML_BASE.replace(b"0.20", b"0.30"), tool_py="print(3)\n",
                           extra={"release/keys/maintainer.pem": (self.keys / "maintainer.pem").read_bytes()})
        self._venv_for(store_b, v3)
        b3 = make_bundle(self.tmp / "b3", "1.2.0", "c" * 40, v3, self.key)
        self.assertEqual(ru.main(["--store", str(store_b), "first-install", str(b3), "--repo", str(bx)]), 0)
        write(bx, {"temp_data/mastering.json": '{"version": 1, "arms": {}}\n', "logs/RTI.log": "b\n"})

        def run_b(*args):
            return ru.main(["--store", str(store_b), *args, "--repo", str(bx)])
        self.assertEqual(ru.main(["--store", str(self.store), "restore", str(saved), "--repo", str(self.box)]), 2,
                         "a git checkout is not restored onto")
        self.assertEqual(run_b("restore", str(saved)), 0)
        self.assertEqual((bx / "temp_data" / "mastering.json").read_text(), '{"version": 1, "arms": {}}\n',
                         "getting a restore ready changes nothing in use")
        self.assertEqual(json.loads((store_b / "state.json").read_text())["restore"]["host"], meta["host"])
        b4 = make_bundle(self.tmp / "b4", "1.3.0", "d" * 40, release_files("1.3.0", XML_BASE), self.key)
        self.assertEqual(run_b("prepare", str(b4), "--any-machine"), 2, "no update while a restore is prepared")

        self.assertEqual(run_b("at-start"), 0)
        xml = (bx / "robots" / "PAR6.xml").read_bytes()
        self.assertIn(b"<KPV>0.135</KPV>", xml)                # the save's own value
        self.assertIn(b"<KPV>0.30</KPV>", xml)                 # the newer release's default, never changed on box A
        self.assertEqual((bx / "robots" / "calib.json").read_text(), '{"cal": 1}\n')
        self.assertEqual((bx / "tools" / "tool.py").read_text(), "print(3)\n", "code: the installed release's")
        self.assertEqual((bx / "temp_data" / "mastering.json").read_text(), mastering)
        self.assertEqual((bx / "temp_data" / "homing_arms.json").read_text(), arms)
        self.assertEqual((bx / "programs" / "p.json").read_text(), '{"blocks": 1}\n')
        for never in ("programs/evil.py", "notes.txt", "release/keys/evil.pem", "temp_data/joblib_data.pkl"):
            self.assertFalse((bx / never).exists(), f"{never} must not be put back")
        self.assertEqual((bx / "logs" / "RTI.log").read_text(), "b\n", "what the save does not have stays")
        self.assertTrue((bx / ".venv").is_symlink())
        backup = bx.with_name("RCB-Runtime_BACKUP")
        self.assertEqual((backup / "temp_data" / "mastering.json").read_text(), '{"version": 1, "arms": {}}\n')
        rdir = [d for d in (store_b / "updates").iterdir() if "_restore_" in d.name]
        self.assertEqual(len(rdir), 1)
        self.assertEqual((rdir[0] / "before" / "temp_data" / "mastering.json").read_text(),
                         '{"version": 1, "arms": {}}\n')
        report = (rdir[0] / "report.txt").read_text()
        self.assertIn("robot / joints / joint[id=0] / KPV: 0.135", report)
        self.assertIn("programs/evil.py: code, a key or a Python pickle", report)
        self.assertIn("notes.txt: outside the runtime's data folders", report)
        st = json.loads((store_b / "state.json").read_text())
        self.assertEqual((st["trial"]["kind"], st["previous_kind"], st["restore"]), ("restore", "restore", None))
        self.assertFalse((store_b / "restore").exists())

        # Go back undoes the restore.
        st["trial"] = None
        (store_b / "state.json").write_text(json.dumps(st))
        self.assertEqual(run_b("rollback"), 0)
        self.assertEqual(run_b("at-start"), 0)
        self.assertEqual((bx / "temp_data" / "mastering.json").read_text(), '{"version": 1, "arms": {}}\n')
        self.assertIn("ROLLED BACK", (rdir[0] / "report.txt").read_text())
        st = json.loads((store_b / "state.json").read_text())
        self.assertEqual((st["installed"], st["previous_kind"]), ("1.2.0-" + "c" * 12, None))

        # Cancel forgets a prepared restore.
        self.assertEqual(run_b("restore", str(saved)), 0)
        self.assertEqual(run_b("cancel"), 0)
        self.assertIsNone(json.loads((store_b / "state.json").read_text())["restore"])
        self.assertFalse((store_b / "restore").exists())

    def test_bad_saves_are_refused(self):
        good_meta = {"format": 1, "kind": ru.SAVE_KIND, "files": {"temp_data/m.json": {"kind": "own", "sha256": sha("{}"),
                                                                                      "size": 2}}}

        def make(name, members):
            path = self.tmp / name
            with tarfile.open(path, "w:gz") as tf:
                for m_name, blob, typ in members:
                    info = tarfile.TarInfo(m_name)
                    if typ == "link":
                        info.type, info.linkname = tarfile.SYMTYPE, "/etc/passwd"
                    else:
                        info.size = len(blob)
                    tf.addfile(info, io.BytesIO(blob) if typ != "link" else None)
            return path
        ok = make("ok.tar.gz", [("save.json", json.dumps(good_meta).encode(), "f"), ("box/temp_data/m.json", b"{}", "f")])
        self.assertEqual(ru.unpack_save(ok, self.tmp / "u0")["kind"], ru.SAVE_KIND)
        cases = {
            "damaged": [("save.json", json.dumps(good_meta).encode(), "f"), ("box/temp_data/m.json", b"{x}", "f")],
            "a link": [("save.json", json.dumps(good_meta).encode(), "f"), ("box/temp_data/m.json", b"", "link")],
            "outside": [("save.json", json.dumps(good_meta).encode(), "f"), ("box/../../evil", b"{}", "f")],
            "kind": [("save.json", json.dumps(dict(good_meta, kind="x")).encode(), "f")],
        }
        for i, (why, members) in enumerate(cases.items()):
            with self.assertRaises(ru.UpdateError, msg=why):
                ru.unpack_save(make(f"bad{i}.tar.gz", members), self.tmp / f"u{i + 1}")
        (self.tmp / "plain.tar.gz").write_bytes(b"not a tar")
        with self.assertRaises(ru.UpdateError):
            ru.unpack_save(self.tmp / "plain.tar.gz", self.tmp / "u9")

    def test_rti_log_check(self):
        log = self.tmp / "RTI.log"
        log.write_text("INFO     | 2026-12-09T16:21:04.888842Z |         0 | config        | XML validation: OK — all\n")
        import datetime as dt
        t = dt.datetime(2026, 12, 9, 16, 21, 0, tzinfo=dt.timezone.utc).timestamp()
        self.assertTrue(ru.rti_config_ok_since(log, t))
        self.assertFalse(ru.rti_config_ok_since(log, t + 60))


class PythonPackages(unittest.TestCase):
    """2026-12-11: an environment is named by the bundle's wheels, not by requirements.txt alone, and is made with the
    bundle's requirements-lock.txt as a constraint. (No symlinks or openssl: runs on any machine.)"""

    def test_named_by_the_wheels(self):
        base = {"python": "cp311", "requirements_sha256": "a" * 64}
        one = dict(base, wheels=["numpy-2.3.5-cp311-cp311-linux_aarch64.whl", "pip-26.3.1-py3-none-any.whl"])
        same = dict(base, wheels=list(reversed(one["wheels"])))
        other = dict(base, wheels=["numpy-2.3.6-cp311-cp311-linux_aarch64.whl", "pip-26.3.1-py3-none-any.whl"])
        self.assertEqual(ru.venv_key(one), ru.venv_key(same), "the list's order does not matter")
        self.assertNotEqual(ru.venv_key(one), ru.venv_key(other), "same requirements.txt, other packages: its own")
        self.assertEqual(ru.venv_key(dict(base, wheels=[])), "cp311-" + "a" * 16, "no wheels: by requirements.txt")

    def test_made_with_the_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for lock in (False, True):
                rel = tmp / f"rel-{lock}"
                (rel / "wheels").mkdir(parents=True)
                (rel / "runtime").mkdir()
                (rel / "runtime" / "requirements.txt").write_text("numpy==2.3.5\n")
                if lock:
                    (rel / "runtime" / "requirements-lock.txt").write_text("numpy==2.3.5\npip==26.3.1\n")
                manifest = {"python": "cp311", "requirements_sha256": "b" * 64, "version": "1",
                            "wheels": [f"numpy-2.3.5-{lock}.whl"]}
                calls = []

                def runner(cmd, **kw):
                    calls.append(cmd)
                    if cmd[1:3] == ["-m", "venv"]:
                        Path(cmd[3]).mkdir(parents=True)            # what python -m venv makes
                    return subprocess.CompletedProcess(cmd, 0, "", "")

                p = ru.Paths(tmp / "box" / "RCB-Runtime", store=tmp / "store")
                key = ru.build_venv(rel, manifest, p, ru.Out(True), runner=runner)
                self.assertTrue((p.venvs / key / ".rcb-ok").exists())
                pip_calls = [c for c in calls if "pip" in c]
                self.assertEqual(len(pip_calls), 2)
                for c in pip_calls:
                    self.assertEqual("-c" in c, lock, c)
                    if lock:
                        self.assertEqual(c[c.index("-c") + 1], str(rel / "runtime" / "requirements-lock.txt"))


if __name__ == "__main__":
    unittest.main()
