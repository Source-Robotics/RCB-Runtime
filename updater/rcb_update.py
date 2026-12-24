#!/usr/bin/env python3
"""The robot box's updater: installs a release bundle of the runtime (release/build_bundle.sh) in place of the
runtime folder, keeps the box's own data and settings, and goes back by itself when the new version does not start.

The user's rules (2026-12-09): updates are pulled by the user, never pushed (D3); a box's own settings survive an
update and follow the release where the box never changed them (D9: merged value by value, updater/settings_merge.py);
the files from before each update are kept on the box with a report of what changed.

The steps, and who runs them:

  prepare BUNDLE   the dashboard's Update card (or a person over SSH), while the runtime runs. Checks the bundle's
                   signature against the keys of the INSTALLED runtime (release/keys/*.pem), unpacks it into the store,
                   makes its Python environment from the bundle's wheels (or reuses one made for the same
                   packages), copies the new runtime to <runtime>_PENDING, and shows what the update will do to
                   the box's files (a dry run of the step below). Nothing in use is changed, except the start script
                   next to the runtime folder (autorun.sh), which gets the hook below.
  at-start         autorun.sh, at every start of the robot's service, BEFORE the runtime starts (so no file is being
                   written). With an update prepared: carries the box's own files into the new folder, merges the
                   settings files, saves the files from before and the report, swaps the folders
                   (<runtime> -> <runtime>_BACKUP, <runtime>_PENDING -> <runtime>) and starts a watcher. With a
                   rollback asked for: swaps back. Otherwise it does nothing and takes a few milliseconds.
  watch            started by at-start. The new version must answer on the dashboard's port and RTI must accept its
                   configuration ("XML validation: OK" in logs/RTI.log) within WATCH_S. If not, it asks for a rollback
                   and a restart of the service (never while the arm is enabled: the supervisor refuses that).

Saving and restoring a box (2026-12-10, the user: "lets do it"; a new card means a new image, which erases the box):

  save             one file (.tar.gz) with what belongs to this box and not to the release: every file the release
                   does not have (calibration, programs, measurements; not logs, caches or files over SAVE_MAX_FILE)
                   and every release file the box changed, with the release's untouched copy next to it. Measured
                   first: refused, with nothing written, if it would leave less than SAVE_KEEP_FREE on the disk.
  restore SAVE     checks a save and shows what putting it back would do. At the next start (at-start) the runtime
                   folder is copied, the save's files are put into the copy (settings merged onto the INSTALLED
                   release's files, as an update does), the folders are swapped and the watcher checks the start, as
                   for an update: a failed start goes back by itself, and Go back undoes the restore. Only the
                   runtime's data folders (RESTORE_DIRS) are written, never code, pickles or keys: the dashboard has no
                   login, and anyone on the network can upload a file.

Other commands: verify, status, cancel, rollback, check-online, download. Run with --help.

The store (STORE, default ~/.local/share/rcb-runtime): releases/<id>/ (each release's untouched files: the BASE the
next update compares the box's files with), venvs/<key>/, bin/ (the updater copy autorun.sh runs), updates/<time>.../
(per update or restore: before/, after/, report.txt, report.json), incoming/ (downloaded bundles), saves/ (the last
SAVE_KEEP saves), restore/ (a save ready to be put back), state.json, updater.log.

Standard library only (Python 3.11.4 or newer: tarfile's "data" filter). Messages for the dashboard: --json prints one
JSON object per line: {"type": "log"|"progress"|"result", ...}, the same shape as the firmware flasher's.
"""
from __future__ import annotations

import argparse
import datetime as dt
import errno
import hashlib
import io
import json
import os
import platform
import re
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import settings_merge  # noqa: E402

STORE_DEFAULT = Path(os.environ.get("RCB_UPDATE_STORE") or (Path.home() / ".local" / "share" / "rcb-runtime"))
GITHUB_REPO = "Source-Robotics/RCB-Runtime"
GUI_PORT = 8081
WATCH_S = 240.0
SKIP_DIRS = {".venv", ".git", "__pycache__"}
SKIP_FILES = {".rcb-pending.json"}
# A file of the release that the box changed and the release changed too: settings (*.xml) are merged value by value;
# these are code, and the release's copy is used (the box's is saved in before/); anything else is the box's data
# (a tool's calibration output, *.json) and the box's copy is kept (the release's is saved in release/).
CODE_SUFFIXES = {".py", ".sh", ".in", ".txt", ".cfg", ".toml", ".ini", ".md", ".html", ".js", ".css", ".yml", ".yaml",
                 ".service", ".rules"}
SMALL_FILE = 4 << 20          # box-only files up to this size are copied; larger ones are hard-linked (logs, captures)
IMPORT_CHECK = ("import numpy, scipy, ruckig, toppra, pinocchio, roboticstoolbox, zmq, can, nicegui, psutil, serial; "
                "print('the runtime packages import')")
HOOK_MARK = "rcb_update.py"   # an autorun.sh with this in it runs the updater's at-start
# Saves (cmd_save / cmd_restore)
SAVE_KIND = "rcb-box-save"
SAVE_MAX_FILE = 50 << 20      # a box file larger than this is left out of a save, and listed (captures, big measurements)
SAVE_KEEP = 3                 # saves kept on the box in the store's saves/
# A save never leaves less than this free on its disk: the running robot writes its logs and captures there. Measured
# before anything is written (2026-12-12: a save of a development robot, its git checkout full of untracked files,
# filled its card and stopped with "No space left on device" while the robot ran).
SAVE_KEEP_FREE = 500_000_000
RESTORE_MAX_UNPACKED = 4 << 30
# What a restore may write: the runtime's data folders (project_paths: temp_data/, config/, robots/, grippers/,
# data_recipe/; blockly/programs.py: programs/). A save holds more (notes, a developer's scripts): listed, not put back.
RESTORE_DIRS = {"temp_data", "programs", "config", "robots", "grippers", "data_recipe"}
# Never put back, wherever they are: Python would run them (a module next to the runtime's code shadows a package;
# unpickling runs code), or they decide what the box trusts. Code files of the release are never put back either.
NEVER_RESTORED = {".py", ".pyc", ".pyo", ".pyd", ".so", ".pth", ".sh", ".bash", ".pkl", ".pickle", ".joblib", ".egg",
                  ".whl", ".zip", ".pem", ".key", ".pub", ".service", ".rules", ".in"}
MARKERS = {"restart_request", "planned_restart", ".flash_performed", ".gitkeep", ".rcb-pending.json"}
CACHE_DIRS = {".pytest_cache", ".ruff_cache", ".mypy_cache", ".cache", "node_modules"}


class UpdateError(Exception):
    """The step is refused or failed; the message says why, for a person. `data` goes into the --json result, for the
    dashboard (e.g. {"unsigned": True}: it offers to install the same file again, trusted)."""

    def __init__(self, message: str, data: dict | None = None):
        super().__init__(message)
        self.data = data or {}


# ------------------------------------------------------------------------------------------------- output
class Out:
    def __init__(self, as_json: bool, logfile: Path | None = None):
        self.as_json, self.logfile = as_json, logfile

    def _write_log(self, text: str):
        if self.logfile is None:
            return
        try:
            self.logfile.parent.mkdir(parents=True, exist_ok=True)
            with open(self.logfile, "a", encoding="utf-8") as fh:
                fh.write(f"{_now_iso()} {text}\n")
        except OSError:
            pass

    def log(self, text: str):
        self._write_log(text)
        if self.as_json:
            print(json.dumps({"type": "log", "message": text}), flush=True)
        else:
            print(text, flush=True)

    def progress(self, stage: str, text: str):
        self._write_log(f"[{stage}] {text}")
        if self.as_json:
            print(json.dumps({"type": "progress", "stage": stage, "message": text}), flush=True)
        else:
            print(f"== {stage}: {text}", flush=True)

    def result(self, ok: bool, text: str, data: dict | None = None):
        self._write_log(("OK: " if ok else "FAILED: ") + text)
        if self.as_json:
            print(json.dumps({"type": "result", "ok": ok, "message": text, "data": data or {}}), flush=True)
        else:
            print(("OK: " if ok else "FAILED: ") + text, flush=True)


def _now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _stamp() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def version_tuple(text: str | None) -> tuple:
    m = re.match(r"^\s*v?(\d+(?:\.\d+)*)", str(text or ""))
    return tuple(int(x) for x in m.group(1).split(".")) if m else ()


# ------------------------------------------------------------------------------------------------- places
class Paths:
    def __init__(self, repo, store=None):
        self.repo = Path(os.path.abspath(repo))
        self.pending = self.repo.with_name(self.repo.name + "_PENDING")
        self.backup = self.repo.with_name(self.repo.name + "_BACKUP")
        self.failed = self.repo.with_name(self.repo.name + "_FAILED")
        self.parent = self.repo.parent
        self.autorun = self.parent / "autorun.sh"
        self.description = self.parent / "PAR6 Description" / "urdf" / "par6_description"
        self.store = Path(store) if store else STORE_DEFAULT
        self.releases = self.store / "releases"
        self.venvs = self.store / "venvs"
        self.bin = self.store / "bin"
        self.updates = self.store / "updates"
        self.incoming = self.store / "incoming"
        self.state_file = self.store / "state.json"
        self.logfile = self.store / "updater.log"


def load_state(p: Paths) -> dict:
    try:
        return json.loads(p.state_file.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        raise UpdateError(f"the updater's state file {p.state_file} cannot be read: {e}") from None


def save_state(p: Paths, st: dict):
    p.store.mkdir(parents=True, exist_ok=True)
    tmp = p.state_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, p.state_file)


class Lock:
    """One updater step at a time (prepare, at-start, cancel...): a lock file in the store."""
    def __init__(self, p: Paths):
        self.path, self.fh = p.store / "lock", None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = open(self.path, "a+")
        try:
            import fcntl
            fcntl.flock(self.fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except ImportError:
            pass                                           # not POSIX (the tests on a PC)
        except OSError:
            self.fh.close()
            raise UpdateError("another updater step is running") from None
        return self

    def __exit__(self, *exc):
        self.fh.close()


# ------------------------------------------------------------------------------------------------- the bundle
def read_bundle(path: Path) -> tuple[bytes, bytes | None, tarfile.TarInfo]:
    try:
        tf = tarfile.open(path, "r:")
    except (OSError, tarfile.TarError) as e:
        raise UpdateError(f"{path.name} is not a release bundle (not a tar file: {e})") from None
    with tf:
        names = {m.name: m for m in tf.getmembers()}
        if "signed.json" not in names or "payload.tar.gz" not in names:
            raise UpdateError(f"{path.name} is not a release bundle (no signed.json / payload.tar.gz)")
        signed = tf.extractfile(names["signed.json"]).read()
        sig = tf.extractfile(names["signed.json.sig"]).read() if "signed.json.sig" in names else None
        return signed, sig, names["payload.tar.gz"]


def check_signature(signed: bytes, sig: bytes | None, keys_dir: Path) -> str | None:
    """The name of the key (file stem) that made the signature, or None (no signature, or no key of ours made it)."""
    if not sig:
        return None
    keys = sorted(keys_dir.glob("*.pem")) if keys_dir.is_dir() else []
    if not keys:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        msg, sigf = Path(tmp) / "signed.json", Path(tmp) / "signed.json.sig"
        msg.write_bytes(signed)
        sigf.write_bytes(sig)
        for key in keys:
            r = subprocess.run(["openssl", "pkeyutl", "-verify", "-pubin", "-inkey", str(key), "-rawin",
                                "-in", str(msg), "-sigfile", str(sigf)], capture_output=True)
            if r.returncode == 0:
                return key.stem
    return None


def verify_bundle(path: Path, keys_dir: Path) -> dict:
    """What the bundle says it is, whether a key of ours signed it, and that its payload is what was signed."""
    signed, sig, member = read_bundle(path)
    try:
        meta = json.loads(signed)
    except ValueError:
        raise UpdateError("the bundle's signed.json is not JSON") from None
    if meta.get("format") != 1 or meta.get("name") != "rcb-runtime" or not all(
            meta.get(k) for k in ("version", "commit", "payload_sha256")):
        raise UpdateError(f"not a bundle this updater knows (format {meta.get('format')!r}, name {meta.get('name')!r})")
    signer = check_signature(signed, sig, keys_dir)
    if member.size != meta.get("payload_size"):
        raise UpdateError("the payload's size is not the signed one: the file is damaged or was changed")
    h = hashlib.sha256()
    with tarfile.open(path, "r:") as tf:
        fh = tf.extractfile(member)
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    if h.hexdigest() != meta.get("payload_sha256"):
        raise UpdateError("the payload's SHA-256 is not the signed one: the file is damaged or was changed")
    release_id = f"{meta['version']}-{meta['commit'][:12]}"
    return {"meta": meta, "id": release_id, "signature": "present" if sig else "none", "signer": signer}


def extract_release(path: Path, info: dict, p: Paths, out: Out) -> Path:
    """The bundle's payload in releases/<id>/ (made once; checked against its manifest)."""
    target = p.releases / info["id"]
    if (target / ".rcb-ok").exists():
        out.log(f"release {info['id']} is already unpacked in the store")
        return target
    if not hasattr(tarfile, "data_filter"):
        raise UpdateError(f"Python {platform.python_version()} cannot unpack a bundle safely (needs 3.11.4 or newer)")
    tmp = p.releases / (info["id"] + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    with tarfile.open(path, "r:") as outer:
        payload = outer.extractfile(outer.getmember("payload.tar.gz"))
        with tarfile.open(fileobj=payload, mode="r|gz") as inner:
            inner.extractall(tmp, filter="data")
    manifest = json.loads((tmp / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("version") != info["meta"]["version"] or manifest.get("commit") != info["meta"]["commit"]:
        raise UpdateError("the payload's manifest names another version than the signed part")
    bad = [rel for rel, digest in manifest["files"].items()
           if not (tmp / "runtime" / rel).is_file() or sha256_file(tmp / "runtime" / rel) != digest]
    if bad:
        raise UpdateError(f"{len(bad)} file(s) of the release do not match its manifest, e.g. {bad[0]}")
    (tmp / ".rcb-ok").write_text(_now_iso() + "\n")
    shutil.rmtree(target, ignore_errors=True)
    os.replace(tmp, target)
    out.log(f"unpacked {len(manifest['files'])} runtime files and {len(manifest.get('wheels', []))} wheels")
    return target


def venv_key(manifest: dict) -> str:
    """The name of the Python environment a release needs: its Python and the exact list of its wheels (every package
    at its version). Until 2026-12-11 it was requirements.txt's hash, which pins only the packages the runtime names:
    two bundles with the same requirements.txt could carry different versions of what those pull in, and a box kept
    the old ones. A manifest without wheels (the tests' bundles) still names it by requirements.txt."""
    wheels = manifest.get("wheels")
    if wheels:
        digest = hashlib.sha256("\n".join(sorted(wheels)).encode()).hexdigest()
    else:
        digest = manifest["requirements_sha256"]
    return f"{manifest.get('python', 'cp311')}-{digest[:16]}"


def build_venv(rel: Path, manifest: dict, p: Paths, out: Out, runner=subprocess.run) -> str:
    """The Python environment for this release's packages, made once per set of packages (venv_key)."""
    key = venv_key(manifest)
    target = p.venvs / key
    if (target / ".rcb-ok").exists():
        out.log(f"Python environment {key} exists already (the same packages): reused")
        return key
    wheels = rel / "wheels"
    if not wheels.is_dir():
        raise UpdateError(f"no wheels in {rel} to make the Python environment from")
    py = shutil.which("python3.11") or "/usr/bin/python3.11"
    shutil.rmtree(target, ignore_errors=True)
    p.venvs.mkdir(parents=True, exist_ok=True)
    pip = [str(target / "bin" / "python"), "-m", "pip", "install", "--no-cache-dir", "--no-index",
           "--disable-pip-version-check", "--find-links", str(wheels)]
    lock = rel / "runtime" / "requirements-lock.txt"          # bundles since 2026-12-11: the exact versions
    if lock.is_file():
        pip += ["-c", str(lock)]
    steps = [([py, "-m", "venv", str(target)], "make it"),
             (pip + ["--upgrade", "pip", "wheel"], "pip"),
             (pip + ["-r", str(rel / "runtime" / "requirements.txt")], "the runtime's packages (a few minutes)"),
             ([str(target / "bin" / "python"), "-c", IMPORT_CHECK], "import test")]
    for cmd, what in steps:
        out.progress("python", what)
        r = runner(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            shutil.rmtree(target, ignore_errors=True)
            tail = (r.stderr or r.stdout or "").strip().splitlines()[-3:]
            raise UpdateError(f"the Python environment could not be made ({what}): {' | '.join(tail)}")
    (target / ".rcb-ok").write_text(json.dumps({"made": _now_iso(), "release": manifest["version"]}) + "\n")
    out.log(f"Python environment {key} made")
    return key


# ------------------------------------------------------------------------------------------------- the box's files
def walk_files(root: Path) -> dict[str, Path]:
    """Every file under root (relative path with /), without the Python environment, git's folder and caches. Only
    regular files and links: the runtime keeps named pipes in its folder (.lgd-*, seen on a box 2026-12-09), and a
    pipe, a socket or a device is the running runtime's, never data to carry over."""
    found = {}
    for d, dirs, files in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS)
        for f in sorted(files):
            if f.endswith((".pyc", ".pyo", ".rcb-tmp")) or f in SKIP_FILES:
                continue
            path = Path(d) / f
            try:
                mode = os.lstat(path).st_mode
            except OSError:
                continue
            if stat.S_ISREG(mode) or stat.S_ISLNK(mode):
                found[path.relative_to(root).as_posix()] = path
    return found


def _kind(rel: str) -> str:
    if rel.endswith(".xml"):
        return "settings"
    return "code" if Path(rel).suffix.lower() in CODE_SUFFIXES else "data"


def _copy(src: Path, dst: Path, link_big: bool = False):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if src.is_symlink():
        os.symlink(os.readlink(src), dst)
        return
    if link_big and src.stat().st_size > SMALL_FILE:
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def carry_over(box: Path, base_root: Path, base_files: dict, new_root: Path, update_dir: Path | None,
               dry_run: bool) -> dict:
    """The box's own files into the new release's folder (new_root). base_root / base_files: the installed release's
    untouched files and their SHA-256. Returns the report (see report_text). With dry_run nothing is written."""
    rep = {"merged": [], "kept": [], "release_code": [], "release_data": [], "dropped": [], "deleted": [],
           "restored": [], "conflicts": [], "carried": 0, "carried_bytes": 0, "merge_failed": []}
    box_files = walk_files(box)
    new_files = walk_files(new_root)

    def save(sub: str, rel: str, src: Path):
        if update_dir is not None and not dry_run:
            _copy(src, update_dir / sub / rel)

    for rel, src in box_files.items():
        if rel not in base_files:                            # the box's own file (data, logs, programs, notes)
            if rel in new_files:
                rep["conflicts"].append(rel)                 # the release now ships a file of that name
                save("before", rel, src)
                continue
            rep["carried"] += 1
            rep["carried_bytes"] += src.stat().st_size if not src.is_symlink() else 0
            if not dry_run:
                _copy(src, new_root / rel, link_big=True)
            continue
        if src.is_symlink() or sha256_file(src) == base_files[rel]:
            continue                                         # untouched: the new release's copy (or none) stands
        save("before", rel, src)
        if rel not in new_files:
            rep["dropped"].append(rel)
            continue
        new_path = new_files[rel]
        if sha256_file(new_path) == base_files[rel]:         # only the box changed it
            rep["kept"].append(rel)
            if not dry_run:
                _copy(src, new_path)
            continue
        kind = _kind(rel)
        if kind == "settings":
            try:
                merged, report = settings_merge.merge((base_root / rel).read_bytes(), src.read_bytes(),
                                                      new_path.read_bytes())
            except (settings_merge.MergeError, OSError) as e:
                rep["merge_failed"].append((rel, str(e)))
                save("release", rel, new_path)
                if not dry_run:
                    _copy(src, new_path)                     # the box's whole file: it worked before
                continue
            rep["merged"].append((rel, settings_merge.report_text(report)))
            if not dry_run:
                tmp = new_path.with_name(new_path.name + ".rcb-tmp")
                tmp.write_bytes(merged)
                os.replace(tmp, new_path)
                if update_dir is not None:
                    _copy(new_path, update_dir / "after" / rel)
        elif kind == "code":
            rep["release_code"].append(rel)
        else:
            rep["release_data"].append(rel)
            save("release", rel, new_path)
            if not dry_run:
                _copy(src, new_path)
    for rel, digest in base_files.items():
        if rel in box_files or rel not in new_files:
            continue
        if sha256_file(new_files[rel]) == digest:            # the box deleted it and the release did not change it
            rep["deleted"].append(rel)
            if not dry_run:
                new_files[rel].unlink()
        else:
            rep["restored"].append(rel)
    return rep


def report_text(rep: dict, head: list[str]) -> str:
    lines = list(head) + [""]

    def block(title, rows):
        if rows:
            lines.append(f"{title}: {len(rows)}")
            lines.extend(f"  {r}" for r in rows)
            lines.append("")

    for rel, text in rep["merged"]:
        lines.append(f"Settings file {rel}: merged (this box's own values kept, the release's new ones taken)")
        lines.extend("  " + ln if ln else "" for ln in text.rstrip().splitlines())
        lines.append("")
    block("Settings files that could not be merged: this box's whole file is kept, the release's is in release/",
          [f"{rel}: {why}" for rel, why in rep["merge_failed"]])
    block("Files only this box had changed: this box's copy is kept", rep["kept"])
    block("This box's data files the release changed too: this box's copy is kept, the release's is in release/",
          rep["release_data"])
    block("Code files this box had edited: the RELEASE's copy is used, this box's is in before/", rep["release_code"])
    block("Files this box had changed that the release no longer has (this box's copy is in before/)", rep["dropped"])
    block("Files this box had deleted: they stay deleted", rep["deleted"])
    block("Files this box had deleted that the release changed: the release's copy is back", rep["restored"])
    block("This box's own files with the name of a new release file: the release's is used, this box's is in before/",
          rep["conflicts"])
    lines.append(f"This box's own files carried over (logs, data, programs, notes): {rep['carried']} "
                 f"({rep['carried_bytes'] / 1e6:.1f} MB)")
    return "\n".join(lines).rstrip() + "\n"


def base_for_install(p: Paths, st: dict, out: Out) -> tuple[str, Path, dict]:
    """(id, runtime folder, manifest) of what is installed now: a release from the store, or the git checkout's
    commit (exported once into the store, so the next update has the untouched files to compare with)."""
    inst = st.get("installed")
    if inst and (p.releases / inst / ".rcb-ok").exists():
        manifest = json.loads((p.releases / inst / "manifest.json").read_text(encoding="utf-8"))
        return inst, p.releases / inst / "runtime", manifest
    if (p.repo / ".git").exists():
        commit = subprocess.run(["git", "-C", str(p.repo), "rev-parse", "HEAD"], capture_output=True, text=True)
        if commit.returncode != 0:
            raise UpdateError(f"the runtime folder is a git checkout, but git cannot read it: {commit.stderr.strip()}")
        sha = commit.stdout.strip()
        gid = f"git-{sha[:12]}"
        target = p.releases / gid
        if not (target / ".rcb-ok").exists():
            out.log(f"the runtime is a git checkout at {sha[:12]}: its committed files are kept in the store as the "
                    f"base the update compares this box's files with")
            tmp = p.releases / (gid + ".tmp")
            shutil.rmtree(tmp, ignore_errors=True)
            (tmp / "runtime").mkdir(parents=True)
            archive = subprocess.run(["git", "-C", str(p.repo), "archive", "--format=tar", "HEAD"], capture_output=True)
            if archive.returncode != 0:
                raise UpdateError(f"git archive failed: {archive.stderr.decode(errors='replace').strip()}")
            with tarfile.open(fileobj=io.BytesIO(archive.stdout), mode="r:") as tf:
                tf.extractall(tmp / "runtime", filter="data")
            files = {rel: sha256_file(path) for rel, path in walk_files(tmp / "runtime").items()}
            version = (tmp / "runtime" / "VERSION").read_text().strip() if (tmp / "runtime" / "VERSION").exists() else "?"
            (tmp / "manifest.json").write_text(json.dumps(
                {"format": 1, "name": "rcb-runtime", "version": version, "commit": sha, "ref": "git checkout",
                 "files": files}, indent=1, sort_keys=True) + "\n", encoding="utf-8")
            (tmp / ".rcb-ok").write_text(_now_iso() + "\n")
            shutil.rmtree(target, ignore_errors=True)
            os.replace(tmp, target)
        manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
        return gid, target / "runtime", manifest
    raise UpdateError(f"{p.repo} is neither a release installed by this updater nor a git checkout: there is nothing "
                      f"to tell this box's own changes from the release's files")


# ------------------------------------------------------------------------------------------------- service files
def service_runs(autorun: Path, unit=Path("/etc/systemd/system/autorun.service")) -> bool:
    """Does the robot's service start this autorun.sh? (Only that layout is handled.)"""
    try:
        text = unit.read_text()
    except OSError:
        return False
    return any(line.strip() == f"ExecStart=/bin/bash {autorun}" for line in text.splitlines())


def write_autorun(p: Paths, template: Path) -> Path | None:
    """Writes the start script from the release's template. A different script there before (one edited by hand,
    or the one from before the updater) is kept in the store first: returns where, or None."""
    text = template.read_text(encoding="utf-8")
    if HOOK_MARK not in text:
        raise UpdateError(f"{template} has no updater hook: this release cannot be installed by the updater")
    # the placeholders scripts/setup_system.sh fills in (its render()), so both write the same file
    text = (text.replace("{{REPO}}", str(p.repo)).replace("{{AUTORUN_SH}}", str(p.autorun))
            .replace("{{USER}}", _user_name()))
    kept = None
    try:
        old = p.autorun.read_text(encoding="utf-8")
    except OSError:
        old = None
    if old is not None and old != text:
        kept = p.store / "autorun-before" / f"autorun.sh.{_stamp()}"
        kept.parent.mkdir(parents=True, exist_ok=True)
        kept.write_text(old, encoding="utf-8")
    tmp = p.autorun.with_name(p.autorun.name + ".rcb-tmp")
    tmp.write_text(text, encoding="utf-8")
    os.chmod(tmp, 0o755)
    os.replace(tmp, p.autorun)
    return kept


def _user_name() -> str:
    try:
        import pwd
        return pwd.getpwuid(os.getuid()).pw_name
    except (ImportError, KeyError):
        import getpass
        return getpass.getuser()


def install_bin(p: Paths, src_dir: Path):
    """The updater copy autorun.sh runs (outside the runtime folder, so a swap never pulls it away)."""
    tmp = p.store / "bin.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for name in ("rcb_update.py", "settings_merge.py"):
        shutil.copy2(src_dir / name, tmp / name)
    old = p.store / "bin.old"
    shutil.rmtree(old, ignore_errors=True)
    if p.bin.exists():
        os.replace(p.bin, old)
    os.replace(tmp, p.bin)
    shutil.rmtree(old, ignore_errors=True)


def description_version(folder: Path) -> str | None:
    try:
        m = re.search(r"<version>\s*([^<\s]+)\s*</version>", (folder / "package.xml").read_text(encoding="utf-8"))
        return m.group(1) if m else None
    except OSError:
        return None


# ------------------------------------------------------------------------------------------------- saves
def _save_skip(rel: str, size: int) -> str | None:
    """Why a box file stays out of a save (None: it goes in)."""
    parts = rel.split("/")
    name = parts[-1]
    if parts[0] == "logs":
        return "a log"
    if any(x in CACHE_DIRS for x in parts[:-1]):
        return "a cache"
    if rel.startswith("temp_data/sim/"):
        return "the simulator's scratch files"
    if rel.startswith("temp_data/firmware/"):
        return "drive firmware (downloaded again when needed)"
    if name in MARKERS or name.startswith(".lgd-") or name.endswith((".tmp", ".part", ".lock", ".pid", ".rcb-tmp")):
        return "a marker of the running runtime"
    if Path(name).suffix.lower() in (".pkl", ".pickle", ".joblib"):
        return "a cache (a Python pickle)"
    if size > SAVE_MAX_FILE:
        return f"larger than {SAVE_MAX_FILE >> 20} MB ({size / 1e6:.0f} MB)"
    return None


def _mb(n: int) -> str:
    return f"{n / 1e9:.1f} GB" if n >= 1e9 else f"{n / 1e6:.1f} MB" if n >= 1e6 else f"{max(1, round(n / 1e3))} kB"


def _biggest_folders(todo: list, count: int = 8) -> list[tuple[str, int]]:
    """The folders (two levels deep) that make a save big, largest first."""
    sizes: dict[str, int] = {}
    for rel, _, _, size in todo:
        parts = rel.split("/")[:-1][:2]
        key = "/".join(parts) + "/" if parts else rel
        sizes[key] = sizes.get(key, 0) + size
    return sorted(sizes.items(), key=lambda kv: (-kv[1], kv[0]))[:count]


def _not_restored(rel: str, entry: dict, release_files: dict) -> str | None:
    """Why a file of a save is not put back (None: it is)."""
    parts = rel.split("/")
    if parts[0] not in RESTORE_DIRS or len(parts) < 2:
        return "outside the runtime's data folders (copy it by hand if you want it)"
    if Path(rel).suffix.lower() in NEVER_RESTORED:
        return "code, a key or a Python pickle: never put back by a restore"
    why = _save_skip(rel, 0)
    if why:
        return why
    if entry.get("kind") == "changed":
        if rel not in release_files:
            return "a file of the release that the installed release no longer has"
        if _kind(rel) == "code":
            return "code of the release: the installed release's copy stays"
    elif rel in release_files:
        return "the installed release has a file of this name now: the release's stays"
    return None


def _arms(repo: Path) -> list[dict]:
    """The arms this runtime folder knows (the arm table; the mastering store's arms too)."""
    arms = {}
    try:
        table = json.loads((repo / "temp_data" / "homing_arms.json").read_text(encoding="utf-8"))
        for a in table.get("arms") or []:
            if a.get("uid"):
                arms[a["uid"]] = {"uid": a["uid"], "name": a.get("name") or "", "homings": a.get("homings", 0)}
    except (OSError, ValueError, AttributeError):
        pass
    try:
        store = json.loads((repo / "temp_data" / "mastering.json").read_text(encoding="utf-8"))
        for uid, a in (store.get("arms") or {}).items():
            entry = arms.setdefault(uid, {"uid": uid, "name": a.get("name") or "", "homings": 0})
            entry["mastered"] = sorted((a.get("joints") or {}).keys())
    except (OSError, ValueError, AttributeError):
        pass
    return sorted(arms.values(), key=lambda a: a["uid"])


def _arms_text(arms: list[dict]) -> str:
    if not arms:
        return "none (no arm was homed or mastered)"
    return ", ".join(f"{a['uid']}" + (f" '{a['name']}'" if a.get("name") else "")
                     + (f", mastering of {len(a['mastered'])} joint(s)" if a.get("mastered") else "") for a in arms)


def _by_folder(rels) -> str:
    counts: dict[str, int] = {}
    for rel in rels:
        top = rel.split("/")[0] + ("/" if "/" in rel else "")
        counts[top] = counts.get(top, 0) + 1
    return ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))


def _rows(rows: list, limit: int = 40) -> list[str]:
    shown = [f"  {r}" for r in rows[:limit]]
    if len(rows) > limit:
        shown.append(f"  ... and {len(rows) - limit} more")
    return shown


def save_text(meta: dict) -> str:
    """The save's README.txt and the dashboard's summary of it."""
    files, rt = meta["files"], meta.get("runtime") or {}
    changed = sorted(r for r, e in files.items() if e["kind"] == "changed")
    own = sorted(r for r, e in files.items() if e["kind"] == "own")
    size = sum(e["size"] for e in files.values())
    lines = [f"Save of the robot box {meta.get('host')}, {meta.get('saved_at')}",
             f"Runtime {rt.get('version')} ({rt.get('id')})",
             f"Arms: {_arms_text(meta.get('arms') or [])}",
             "",
             "To put it back: the dashboard, System Info, 'Save / restore this box', restore a save. A restore puts",
             f"back the files under {', '.join(sorted(d + '/' for d in RESTORE_DIRS))}; settings files are merged onto",
             "the release installed then (the box's own values kept, the release's new ones taken). Code is never put",
             "back. box/ holds the box's files, base/ the release's untouched copy of each release file the box",
             "changed.",
             "",
             f"Files: {len(files)}, " + (f"{size / 1e6:.1f} MB" if size >= 1e6 else f"{max(1, round(size / 1e3))} kB"),
             f"Release files this box changed ({len(changed)}):"]
    lines += _rows(changed) or ["  none"]
    key = [r for r in own if r.split("/")[-1] in ("mastering.json", "homing_arms.json", "stop_survey.json",
                                                  "supervisor_settings.json")]
    lines.append(f"This box's own files ({len(own)}): {_by_folder(own) or 'none'}")
    lines += _rows(key)
    skipped = meta.get("skipped") or []
    if skipped:
        reasons: dict[str, int] = {}
        for _, why in skipped:
            reasons[why] = reasons.get(why, 0) + 1
        lines.append(f"Left out ({len(skipped)}): " + "; ".join(f"{why}: {n}" for why, n in sorted(reasons.items())))
        lines += _rows([f"{r}: {why}" for r, why in skipped if not why.startswith(("a log", "a cache", "a marker"))])
    return "\n".join(lines).rstrip() + "\n"


def _tar_add(tf: tarfile.TarFile, name: str, data: bytes, mtime: float | None = None):
    info = tarfile.TarInfo(name)
    info.size, info.mode, info.mtime = len(data), 0o644, int(mtime or time.time())
    tf.addfile(info, io.BytesIO(data))


def _safe_rel(rel: str) -> bool:
    parts = Path(rel).parts
    return bool(rel) and not rel.startswith(("/", "\\")) and ".." not in parts and ":" not in rel


def unpack_save(path: Path, dest: Path) -> dict:
    """Checks a save and unpacks it into dest (made here). Returns its save.json. Refused: anything but files and
    folders, a name outside the save's three places, a file whose SHA-256 is not the one the save names."""
    try:
        tf = tarfile.open(path, "r:gz")
    except (tarfile.TarError, OSError, EOFError) as e:
        raise UpdateError(f"{path.name} is not a box save (.tar.gz): {e}") from None
    with tf:
        try:
            members = tf.getmembers()
        except (tarfile.TarError, OSError, EOFError) as e:
            raise UpdateError(f"{path.name} is damaged: {e}") from None
        total = 0
        for m in members:
            if not (m.isfile() or m.isdir()):
                raise UpdateError(f"{path.name} holds a link or a special file ({m.name}): not a box save")
            if not _safe_rel(m.name) or not (m.name in ("save.json", "README.txt", "box", "base")
                                             or m.name.startswith(("box/", "base/"))):
                raise UpdateError(f"{path.name} holds {m.name!r}: not a box save")
            total += m.size
        if "save.json" not in {m.name for m in members}:
            raise UpdateError(f"{path.name} has no save.json: not a box save")
        if total > RESTORE_MAX_UNPACKED:
            raise UpdateError(f"{path.name} unpacks to {total / 1e9:.1f} GB: too large for a box save")
        dest.mkdir(parents=True)
        if shutil.disk_usage(dest).free < total + (1 << 30):
            raise UpdateError(f"not enough room on the card to unpack {path.name} ({total / 1e6:.0f} MB)")
        tf.extractall(dest, filter="data")
    try:
        meta = json.loads((dest / "save.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise UpdateError(f"{path.name}: its save.json cannot be read: {e}") from None
    if meta.get("kind") != SAVE_KIND or meta.get("format") != 1 or not isinstance(meta.get("files"), dict):
        raise UpdateError(f"{path.name} is not a box save this updater knows (kind {meta.get('kind')!r}, "
                          f"format {meta.get('format')!r})")
    for rel, e in meta["files"].items():
        if not _safe_rel(rel) or e.get("kind") not in ("own", "changed"):
            raise UpdateError(f"{path.name}: a bad entry in save.json ({rel!r})")
        f = dest / "box" / rel
        if not f.is_file() or sha256_file(f) != e.get("sha256"):
            raise UpdateError(f"{path.name} is damaged: box/{rel} is missing or not the file the save names")
        if e["kind"] == "changed":
            b = dest / "base" / rel
            if not b.is_file() or sha256_file(b) != e.get("base_sha256"):
                raise UpdateError(f"{path.name} is damaged: base/{rel} is missing or not the file the save names")
    return meta


def restore_into(save_dir: Path, files: dict, release_root: Path, release_files: dict, target: Path,
                 update_dir: Path | None, dry_run: bool) -> dict:
    """Puts a save's files (save_dir, unpacked) into a runtime folder (target). release_root / release_files: the
    INSTALLED release's untouched files and their SHA-256. A settings file the save changed is merged onto the
    installed release's copy when the save was made on another release (as an update merges); the box's other files
    are put back as they are. A file on the target that the save does not have stays. Every file replaced is copied
    to update_dir/before/ first. With dry_run nothing is written."""
    rep = {"merged": [], "release_files": [], "own": [], "same": 0, "not_restored": [], "merge_failed": [],
           "failed": []}
    for rel, entry in sorted(files.items()):
        why = _not_restored(rel, entry, release_files)
        if why:
            rep["not_restored"].append((rel, why))
            continue
        src, dst = save_dir / "box" / rel, target / rel
        if dst.is_dir() and not dst.is_symlink():
            rep["not_restored"].append((rel, "this box has a folder of that name"))
            continue
        data, merge_text, merge_error = None, None, None
        if entry["kind"] == "changed" and _kind(rel) == "settings" and release_files[rel] != entry["base_sha256"]:
            try:
                data, report = settings_merge.merge((save_dir / "base" / rel).read_bytes(), src.read_bytes(),
                                                    (release_root / rel).read_bytes())
                merge_text = settings_merge.report_text(report)
            except (settings_merge.MergeError, OSError) as e:
                merge_error = str(e)                         # the save's whole file: it worked on its release
        want = hashlib.sha256(data).hexdigest() if data is not None else entry["sha256"]
        if dst.is_file() and not dst.is_symlink() and sha256_file(dst) == want:
            rep["same"] += 1
            continue
        if merge_text is not None:
            rep["merged"].append((rel, merge_text))
        elif merge_error is not None:
            rep["merge_failed"].append((rel, merge_error))
        else:
            rep["release_files" if entry["kind"] == "changed" else "own"].append(rel)
        if dry_run:
            continue
        try:
            if update_dir is not None and (dst.is_file() or dst.is_symlink()):
                _copy(dst, update_dir / "before" / rel)
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + ".rcb-tmp")
            if data is not None:
                tmp.write_bytes(data)
            else:
                shutil.copyfile(src, tmp)
            os.chmod(tmp, 0o644)
            os.replace(tmp, dst)
            if update_dir is not None and data is not None:
                _copy(dst, update_dir / "after" / rel)
        except OSError as e:
            rep["failed"].append((rel, str(e)))
    return rep


def restore_text(rep: dict, meta: dict, head: list[str]) -> str:
    rt = meta.get("runtime") or {}
    lines = list(head) + [f"The save: {meta.get('host')}, {meta.get('saved_at')}, runtime {rt.get('version')} "
                          f"({rt.get('id')})",
                          f"Arms in the save: {_arms_text(meta.get('arms') or [])}", ""]
    for rel, text in rep["merged"]:
        lines.append(f"Settings file {rel}: the save's own values put onto the installed release's file")
        lines.extend("  " + ln if ln else "" for ln in text.rstrip().splitlines())
        lines.append("")
    for title, rows in (
            ("Release files the save had changed: the save's copy", rep["release_files"]),
            ("Settings files that could not be merged: the save's whole file", [f"{r}: {w}" for r, w in rep["merge_failed"]]),
            (f"The save's own files ({_by_folder(rep['own'])})", rep["own"]),
            ("NOT put back", [f"{r}: {w}" for r, w in rep["not_restored"]]),
            ("FAILED", [f"{r}: {w}" for r, w in rep["failed"]])):
        if rows:
            lines.append(f"{title}: {len(rows)}")
            lines += _rows(rows)
            lines.append("")
    lines.append(f"Files that are already as in the save: {rep['same']}")
    lines.append("Files this box has and the save does not have stay as they are.")
    return "\n".join(lines).rstrip() + "\n"


def _copy_runtime(src: Path, dst: Path):
    """A copy of a runtime folder to put a save into: small files copied, large ones hard-linked (logs), the folder
    tree kept (empty folders too), .venv the same link."""
    for d, dirs, _ in os.walk(src):
        dirs[:] = [x for x in dirs if x not in SKIP_DIRS]
        (dst / Path(d).relative_to(src)).mkdir(parents=True, exist_ok=True)
    for rel, path in walk_files(src).items():
        _copy(path, dst / rel, link_big=True)
    if (src / ".venv").is_symlink():
        os.symlink(os.readlink(src / ".venv"), dst / ".venv")


def _host() -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "-", socket.gethostname()) or "box"


# ------------------------------------------------------------------------------------------------- commands
def cmd_verify(args, p: Paths, out: Out) -> int:
    info = verify_bundle(Path(args.bundle), Path(args.keys) if args.keys else p.repo / "release" / "keys")
    m = info["meta"]
    out.result(True, f"{Path(args.bundle).name}: runtime {m['version']} ({m.get('ref')}, commit {m['commit'][:12]}, "
                     f"built {m.get('created')}); signature: "
                     + (f"made by key {info['signer']}" if info["signer"] else
                        "present, but made by no key this box knows" if info["signature"] == "present" else "none"),
               {"id": info["id"], "version": m["version"], "commit": m["commit"], "signer": info["signer"],
                "signature": info["signature"]})
    return 0


def cmd_prepare(args, p: Paths, out: Out) -> int:
    bundle = Path(args.bundle)
    with Lock(p):
        st = load_state(p)
        if st.get("trial"):
            raise UpdateError("the last update is still being checked (its first start); try again in a few minutes")
        if p.pending.exists() and not args.replace:
            raise UpdateError(f"an update is prepared already ({(st.get('pending') or {}).get('version', '?')}): "
                              f"cancel it first")
        if st.get("restore"):
            raise UpdateError("a restore of a saved box is prepared: restart to apply it, or cancel it, first")
        if platform.machine() not in ("aarch64", "arm64") and not args.any_machine:
            raise UpdateError(f"this box is {platform.machine()}; the bundles are for aarch64")
        if not service_runs(p.autorun) and not args.any_machine:
            raise UpdateError(f"the robot's service does not start {p.autorun}: this layout is not handled")
        out.progress("check", f"{bundle.name}")
        info = verify_bundle(bundle, p.repo / "release" / "keys")
        meta = info["meta"]
        if info["signer"]:
            out.log(f"signature: made by key {info['signer']}")
        elif not args.allow_unsigned:
            raise UpdateError("the bundle is not signed by a key this box knows (release/keys): refused. Install it "
                              "only if you trust where the file came from (--allow-unsigned / the dashboard's "
                              "'I trust this file')", {"unsigned": True, "bundle": str(bundle)})
        else:
            out.log("signature: " + ("none" if info["signature"] == "none" else "by an unknown key")
                    + " — installed because the person said they trust the file")
        here = (p.repo / "VERSION").read_text().strip() if (p.repo / "VERSION").exists() else "?"
        out.log(f"runtime {here} installed now; the bundle is {meta['version']} ({meta.get('ref')}, "
                f"{meta['commit'][:12]})")
        base_id, base_root, base_manifest = base_for_install(p, st, out)
        if base_id == info["id"] and not args.replace:
            raise UpdateError(f"{info['id']} is the release installed now")
        if shutil.disk_usage(p.repo).free < 3 << 30:
            raise UpdateError("less than 3 GB free on the card: not enough for a new release and its Python")
        out.progress("unpack", info["id"])
        rel = extract_release(bundle, info, p, out)
        manifest = json.loads((rel / "manifest.json").read_text(encoding="utf-8"))
        key = build_venv(rel, manifest, p, out)
        out.progress("stage", f"the new runtime in {p.pending.name}")
        shutil.rmtree(p.pending, ignore_errors=True)
        shutil.copytree(rel / "runtime", p.pending, symlinks=True)
        os.symlink(p.venvs / key, p.pending / ".venv")
        preview = carry_over(p.repo, base_root, base_manifest["files"], p.pending, None, dry_run=True)
        text = report_text(preview, [f"PREVIEW (the files as they are now; the update itself runs at the next start): "
                                     f"{base_id} -> {info['id']}"])
        # The pieces that run at the next start: the new release's updater and its start script.
        install_bin(p, p.pending / "updater")
        kept = write_autorun(p, p.pending / "systemd" / "autorun.sh.in")
        if kept:
            out.log(f"{p.autorun} is the new release's start script now; the one there before is kept as {kept}")
        (p.pending / ".rcb-pending.json").write_text(json.dumps({"id": info["id"]}) + "\n")
        st["installed"] = st.get("installed") or base_id
        st["pending"] = {"id": info["id"], "version": meta["version"], "commit": meta["commit"], "ref": meta.get("ref"),
                         "venv": key, "base": base_id, "prepared": _now_iso(), "signer": info["signer"],
                         "bundle": str(bundle)}
        save_state(p, st)
        if not out.as_json:
            print(text, flush=True)
        out.result(True, f"{meta['version']} is ready: it is installed at the next start of the runtime "
                         f"(Restart to apply)", {"id": info["id"], "version": meta["version"], "preview": text})
    return 0


def cmd_first_install(args, p: Paths, out: Out) -> int:
    """A box's FIRST runtime, from a bundle: what the image build runs (2026-12-09, "one bundle used two ways").

    The box then starts as if the updater had installed it: the release unpacked in the store, its Python environment
    in venvs/, the runtime folder a copy of the release with .venv a link, the updater in bin/, the start script with
    the updater's step, the description package, a state that names the release, and a first entry in updates/. Its
    first update uses the release as its base, as on any box the updater installed, and the release's keys
    (release/keys) are the box's from the start: a signed release installs without asking.

    Refused where a runtime exists (a box that has one is updated with prepare). No signature is asked for: there is
    no installed key to check it against; the image build checks the bundle's SHA-256 against the one pinned in its
    profile (--sha256 here does the same)."""
    bundle = Path(args.bundle)
    with Lock(p):
        if p.repo.exists() and any(p.repo.iterdir()):
            raise UpdateError(f"{p.repo} exists and is not empty: a box with a runtime is updated with prepare")
        if load_state(p).get("installed"):
            raise UpdateError(f"the store {p.store} names an installed release already")
        if args.sha256:
            got = sha256_file(bundle)
            if got != args.sha256.strip().lower():
                raise UpdateError(f"{bundle.name}: SHA-256 {got}, not the one given ({args.sha256})")
            out.log(f"{bundle.name}: SHA-256 as given")
        out.progress("check", bundle.name)
        info = verify_bundle(bundle, Path(os.devnull))
        meta = info["meta"]
        out.log(f"{bundle.name}: runtime {meta['version']} ({meta.get('ref')}, {meta['commit'][:12]}), signature "
                f"{info['signature']} (not checked: no runtime is installed yet)")
        out.progress("unpack", info["id"])
        rel = extract_release(bundle, info, p, out)
        manifest = json.loads((rel / "manifest.json").read_text(encoding="utf-8"))
        key = build_venv(rel, manifest, p, out)
        out.progress("install", str(p.repo))
        p.repo.mkdir(parents=True, exist_ok=True)
        shutil.copytree(rel / "runtime", p.repo, symlinks=True, dirs_exist_ok=True)
        os.symlink(p.venvs / key, p.repo / ".venv")
        for d in ("logs", "temp_data"):
            (p.repo / d).mkdir(exist_ok=True)
        install_bin(p, p.repo / "updater")
        kept = write_autorun(p, p.repo / "systemd" / "autorun.sh.in")
        if kept:
            out.log(f"the start script there before is kept as {kept}")
        update_dir = p.updates / f"{_stamp()}_none_to_{info['id']}"
        update_dir.mkdir(parents=True)
        descr = _install_description(p, rel / "description" / "par6_description", manifest, update_dir)
        text = (f"First install of {info['id']} ({meta.get('ref')}), {_now_iso()}: this box's first runtime "
                f"({args.why}).\nPython environment: {key}\nPAR6 description package: {descr}\n")
        (update_dir / "report.txt").write_text(text, encoding="utf-8")
        (update_dir / "report.json").write_text(json.dumps(
            {"from": None, "to": info["id"], "at": _now_iso(), "status": f"first install ({args.why})"},
            indent=1) + "\n", encoding="utf-8")
        save_state(p, {"installed": info["id"], "previous": None, "previous_folder": None, "pending": None,
                       "trial": None, "first_install": {"at": _now_iso(), "why": args.why}})
        out.result(True, f"{meta['version']} installed in {p.repo} (first install)",
                   {"id": info["id"], "venv": key, "description": descr})
    return 0


def cmd_save(args, p: Paths, out: Out) -> int:
    """A save of this box (see the module's text). Made while the runtime runs: a file written at that very moment
    may be saved half written (the runtime writes its XML files and the calibration files whole, by replacing them)."""
    with Lock(p):
        st = load_state(p)
        if st.get("pending") or st.get("restore"):
            raise UpdateError("an update or a restore is prepared: restart to apply it (or cancel it) first, so the "
                              "save is of the box as it runs")
        base_id, base_root, manifest = base_for_install(p, st, out)
        base_files = manifest["files"]
        host, stamp = _host(), _stamp()
        out.progress("save", f"the files of {p.repo} against the release {base_id}")
        saves = p.store / "saves"
        saves.mkdir(parents=True, exist_ok=True)
        name = f"rcb-box_{host}_{stamp}.tar.gz"
        tmp = saves / (name + ".part")
        files, skipped, todo = {}, [], []
        # First what goes in, and whether the disk has room for it: nothing is written before that is known.
        for rel, path in walk_files(p.repo).items():
            if path.is_symlink():
                continue
            try:
                size = path.stat().st_size
            except OSError:
                continue
            changed = rel in base_files
            if changed and sha256_file(path) == base_files[rel]:
                continue                                     # the release's file, untouched
            why = _save_skip(rel, size)
            if why:
                skipped.append((rel, why))
                continue
            base_size = (base_root / rel).stat().st_size if changed else 0
            todo.append((rel, path, changed, size + base_size))
        need = sum(t[3] for t in todo)                       # before compression: the most the file can take
        free = shutil.disk_usage(saves).free
        if need + SAVE_KEEP_FREE > free:
            biggest = _biggest_folders(todo)
            raise UpdateError(
                f"not enough room on this box's disk for the save: its {len(todo)} files are {_mb(need)} before "
                f"compression, the disk has {_mb(free)} free, and a save always leaves {_mb(SAVE_KEEP_FREE)} for the "
                f"running robot. Nothing was written. The largest folders in it: "
                + ", ".join(f"{d} {_mb(n)}" for d, n in biggest)
                + ". Copy off and delete what this box does not need, then save again.",
                {"need": need, "free": free, "keep_free": SAVE_KEEP_FREE, "files": len(todo),
                 "biggest": [[d, n] for d, n in biggest]})
        out.progress("save", f"{len(todo)} files, {_mb(need)} before compression ({_mb(free)} free on the disk)")
        try:
            with tarfile.open(tmp, "w:gz", compresslevel=6) as tf:
                for rel, path, changed, _ in todo:
                    try:
                        data = path.read_bytes()
                    except OSError as e:
                        skipped.append((rel, f"cannot be read: {e}"))
                        continue
                    digest = hashlib.sha256(data).hexdigest()
                    if changed and digest == base_files[rel]:
                        continue
                    entry = {"kind": "changed" if changed else "own", "sha256": digest, "size": len(data)}
                    _tar_add(tf, f"box/{rel}", data, path.stat().st_mtime)
                    if changed:
                        base = (base_root / rel).read_bytes()
                        entry["base_sha256"] = hashlib.sha256(base).hexdigest()
                        _tar_add(tf, f"base/{rel}", base)
                    files[rel] = entry
                version = (p.repo / "VERSION").read_text().strip() if (p.repo / "VERSION").exists() else None
                meta = {"format": 1, "kind": SAVE_KIND, "saved_at": _now_iso(), "host": socket.gethostname(),
                        "runtime": {"id": base_id, "version": version or manifest.get("version"),
                                    "commit": manifest.get("commit")},
                        "arms": _arms(p.repo), "files": files, "skipped": skipped}
                text = save_text(meta)
                _tar_add(tf, "README.txt", text.encode())
                _tar_add(tf, "save.json", (json.dumps(meta, indent=1, sort_keys=True) + "\n").encode())
        except BaseException as e:
            tmp.unlink(missing_ok=True)
            if isinstance(e, OSError) and e.errno == errno.ENOSPC:   # something else filled the disk meanwhile
                raise UpdateError("the disk filled up while saving: the unfinished save was deleted, the space is "
                                  "free again. Make room on the box, then save again.", {"no_space": True}) from e
            raise
        target = saves / name
        os.replace(tmp, target)
        for old in sorted(saves.glob("rcb-box_*.tar.gz"), key=lambda f: f.stat().st_mtime)[:-SAVE_KEEP]:
            old.unlink(missing_ok=True)
        size = target.stat().st_size
    if not out.as_json:
        print(text, flush=True)
    out.result(True, f"saved {len(files)} files of {host} "
                     f"({f'{size / 1e6:.1f} MB' if size >= 1e6 else f'{max(1, round(size / 1e3))} kB'}): {target}",
               {"path": str(target), "name": name, "size": size, "files": len(files), "skipped": len(skipped),
                "summary": text})
    return 0


def cmd_restore(args, p: Paths, out: Out) -> int:
    """Gets a save ready to be put back at the next start, and shows what that will do. Nothing in use changes."""
    save = Path(args.save)
    with Lock(p):
        st = load_state(p)
        if st.get("trial"):
            raise UpdateError("the last update is still being checked (its first start); try again in a few minutes")
        if st.get("rollback"):
            raise UpdateError("going back to the version from before is asked for: restart first")
        if st.get("pending") or p.pending.exists():
            raise UpdateError("an update is prepared: restart to apply it, or cancel it, first")
        if st.get("restore") and not args.replace:
            raise UpdateError("a restore is prepared already: cancel it first")
        if (p.repo / ".git").exists():
            raise UpdateError("this runtime is a git checkout (a development box): a restore is for a box whose "
                              "runtime the updater installed (the image, or an update)")
        inst = st.get("installed")
        if not inst or not (p.releases / inst / ".rcb-ok").exists():
            raise UpdateError("the updater did not install this runtime: there is no release to put a save onto")
        manifest = json.loads((p.releases / inst / "manifest.json").read_text(encoding="utf-8"))
        out.progress("check", save.name)
        tmp = p.store / "restore.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        try:
            meta = unpack_save(save, tmp)
            rep = restore_into(tmp, meta["files"], p.releases / inst / "runtime", manifest["files"], p.repo, None,
                               dry_run=True)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        here = _arms(p.repo)
        text = restore_text(rep, meta, [
            f"PREVIEW (the files as they are now; the restore itself runs at the next start): the save of "
            f"{meta.get('host')} onto {_host()}, release {inst}",
            f"Arms this box knows now: {_arms_text(here)}"])
        shutil.rmtree(p.store / "restore", ignore_errors=True)
        os.replace(tmp, p.store / "restore")
        (p.store / "restore" / "PREVIEW.txt").write_text(text, encoding="utf-8")     # for the dashboard, later
        rt = meta.get("runtime") or {}
        st["restore"] = {"host": meta.get("host"), "saved_at": meta.get("saved_at"), "version": rt.get("version"),
                         "release": rt.get("id"), "file": save.name, "prepared": _now_iso(),
                         "puts_back": len(rep["merged"]) + len(rep["release_files"]) + len(rep["own"]),
                         "not_restored": len(rep["not_restored"])}
        save_state(p, st)
    if not out.as_json:
        print(text, flush=True)
    newer = version_tuple(rt.get("version")) > version_tuple(manifest.get("version"))
    out.result(True, f"the save of {meta.get('host')} ({meta.get('saved_at')}) is ready: it is put back at the next "
                     f"start of the runtime (Restart to apply)"
               + (f". It was made on a NEWER runtime ({rt.get('version')}): updating this box first is better"
                  if newer else ""),
               {"preview": text, "restore": st["restore"]})
    return 0


def cmd_at_start(args, p: Paths, out: Out) -> int:
    """Run by autorun.sh before the runtime starts. Never fails the start: on any error the folder in place runs."""
    if not p.state_file.exists():
        return 0
    try:
        with Lock(p):
            st = load_state(p)
            if st.get("rollback"):
                return _rollback_now(p, st, out)
            pend = st.get("pending")
            if pend and p.pending.is_dir():
                return _apply_now(p, st, pend, out)
            if pend and not p.pending.is_dir():
                out.log(f"the prepared update {pend.get('id')} has no {p.pending.name}: forgotten")
                st["pending"] = None
                save_state(p, st)
            rest = st.get("restore")
            if rest and (p.store / "restore" / "save.json").is_file():
                return _restore_now(p, st, rest, out)
            if rest:
                out.log(f"the prepared restore of {rest.get('host')}'s save has no files in the store: forgotten")
                st["restore"] = None
                save_state(p, st)
            trial = st.get("trial")
            if trial:
                trial["starts"] = int(trial.get("starts", 1)) + 1
                save_state(p, st)
                _spawn_watch(p, out)
    except UpdateError as e:
        out.log(f"at-start: {e}")
    except Exception as e:  # noqa: BLE001 - the runtime must start whatever happens here
        out.log(f"at-start: unexpected error, the runtime starts as it is: {type(e).__name__}: {e}")
    return 0


def _apply_now(p: Paths, st: dict, pend: dict, out: Out) -> int:
    base_id = pend["base"]
    base_dir = p.releases / base_id
    update_dir = p.updates / f"{_stamp()}_{base_id}_to_{pend['id']}"
    try:
        manifest = json.loads((base_dir / "manifest.json").read_text(encoding="utf-8"))
        update_dir.mkdir(parents=True)
        out.log(f"installing {pend['id']} (from {base_id}); the files from before are kept in {update_dir}")
        rep = carry_over(p.repo, base_dir / "runtime", manifest["files"], p.pending, update_dir, dry_run=False)
        new_manifest = json.loads((p.releases / pend["id"] / "manifest.json").read_text(encoding="utf-8"))
        descr_note = _install_description(p, p.releases / pend["id"] / "description" / "par6_description",
                                          new_manifest, update_dir)
        head = [f"Update {base_id} -> {pend['id']} ({pend.get('ref')}), {_now_iso()}",
                f"Python environment: {pend['venv']}", f"PAR6 description package: {descr_note}",
                f"The runtime folder from before: {_keep_folder(p, base_id).name} (next to the runtime folder)"]
        text = report_text(rep, head)
        (update_dir / "report.txt").write_text(text, encoding="utf-8")
        (update_dir / "report.json").write_text(json.dumps(
            {"from": base_id, "to": pend["id"], "at": _now_iso(), "status": "installed, being checked",
             "report": {k: v for k, v in rep.items()}}, indent=1, default=str) + "\n", encoding="utf-8")
        (p.pending / ".rcb-pending.json").unlink(missing_ok=True)
        keep = _keep_folder(p, base_id)
        if keep == p.backup and p.backup.exists():
            shutil.rmtree(p.backup)
        os.replace(p.repo, keep)
        os.replace(p.pending, p.repo)
    except Exception as e:  # noqa: BLE001
        out.log(f"the update to {pend['id']} could not be installed, the runtime in place starts: {e}")
        if not p.repo.exists() and p.pending.exists():
            os.replace(p.pending, p.repo)                      # never leave the box without a runtime folder
        else:
            shutil.rmtree(p.pending, ignore_errors=True)       # half carried over: prepare it again
        st["pending"] = None
        st["last_failure"] = {"id": pend["id"], "at": _now_iso(), "error": str(e)}
        save_state(p, st)
        try:
            (update_dir / "report.txt").write_text(f"NOT installed: {e}\n", encoding="utf-8")
        except OSError:
            pass
        return 0
    st.update(installed=pend["id"], previous=base_id, previous_folder=str(keep), pending=None,
              trial={"started": time.time(), "update_dir": str(update_dir), "starts": 1},
              previous_kind="update", previous_update_dir=str(update_dir),
              last_rollback=None, last_failure=None)    # older news: the dashboard stops showing them
    save_state(p, st)
    out.log(f"installed {pend['id']}; the watcher checks its start")
    _spawn_watch(p, out)
    return 0


def _restore_now(p: Paths, st: dict, rest: dict, out: Out) -> int:
    """A prepared restore, before the runtime starts: the runtime folder copied, the save put into the copy, the
    folders swapped (the one from before becomes _BACKUP: Go back undoes the restore), the start checked."""
    src = p.store / "restore"
    inst = st.get("installed")
    update_dir = p.updates / f"{_stamp()}_restore_{re.sub(r'[^A-Za-z0-9._-]', '-', str(rest.get('host') or 'box'))}"
    try:
        meta = json.loads((src / "save.json").read_text(encoding="utf-8"))
        manifest = json.loads((p.releases / inst / "manifest.json").read_text(encoding="utf-8"))
        if (p.repo / ".git").exists():
            raise UpdateError("the runtime is a git checkout now")
        update_dir.mkdir(parents=True)
        out.log(f"putting back the save of {rest.get('host')} ({rest.get('saved_at')}); the files it replaces are kept "
                f"in {update_dir}")
        shutil.rmtree(p.pending, ignore_errors=True)
        _copy_runtime(p.repo, p.pending)
        rep = restore_into(src, meta["files"], p.releases / inst / "runtime", manifest["files"], p.pending, update_dir,
                           dry_run=False)
        text = restore_text(rep, meta, [f"Restore of a save onto {_host()} (release {inst}), {_now_iso()}",
                                        f"The runtime folder from before the restore: {p.backup.name} (next to the "
                                        f"runtime folder); the files the restore replaced are also in before/"])
        (update_dir / "report.txt").write_text(text, encoding="utf-8")
        (update_dir / "report.json").write_text(json.dumps(
            {"from": inst, "to": inst, "at": _now_iso(), "status": f"restored the save of {rest.get('host')} "
             f"({rest.get('saved_at')}), being checked", "restore": rest,
             "report": {k: v for k, v in rep.items()}}, indent=1, default=str) + "\n", encoding="utf-8")
        if p.backup.exists():
            shutil.rmtree(p.backup)
        os.replace(p.repo, p.backup)
        os.replace(p.pending, p.repo)
    except Exception as e:  # noqa: BLE001
        out.log(f"the save of {rest.get('host')} could not be put back, the runtime in place starts: {e}")
        if not p.repo.exists() and p.backup.exists():
            os.replace(p.backup, p.repo)                       # never leave the box without a runtime folder
        shutil.rmtree(p.pending, ignore_errors=True)
        st["restore"] = None
        st["last_failure"] = {"id": f"restore of {rest.get('host')}'s save", "at": _now_iso(), "error": str(e)}
        save_state(p, st)
        try:
            (update_dir / "report.txt").write_text(f"NOT restored: {e}\n", encoding="utf-8")
        except OSError:
            pass
        return 0
    shutil.rmtree(src, ignore_errors=True)
    st.update(previous=inst, previous_folder=str(p.backup), restore=None,
              trial={"started": time.time(), "update_dir": str(update_dir), "starts": 1, "kind": "restore"},
              previous_kind="restore", previous_update_dir=str(update_dir), last_rollback=None, last_failure=None)
    save_state(p, st)
    out.log(f"restored the save of {rest.get('host')}; the watcher checks the start")
    _spawn_watch(p, out)
    return 0


def _keep_folder(p: Paths, base_id: str) -> Path:
    """Where the runtime folder from before goes: _BACKUP (replaced at the next update), or, when it is a git
    checkout, its own name that no update removes (a developer's work may be in it)."""
    if base_id.startswith("git-"):
        return p.repo.with_name(f"{p.repo.name}_{base_id}")
    return p.backup


def _install_description(p: Paths, src: Path, manifest: dict, update_dir: Path) -> str:
    want = description_version(src)
    if want is None:
        return "not in this release"
    have = description_version(p.description)
    if have is not None and version_tuple(have) >= version_tuple(want):
        return f"{have} kept (the release has {want})"
    if p.description.exists():
        shutil.move(str(p.description), str(update_dir / "par6_description-before"))
    p.description.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, p.description)
    return f"{want} installed" + (f" (was {have}; the old one is in this update's folder)" if have else "")


def _rollback_now(p: Paths, st: dict, out: Out) -> int:
    reason = st.get("rollback")
    prev = Path(st.get("previous_folder") or "")
    trial = st.get("trial") or {}
    if not st.get("previous_folder") or not prev.is_dir():
        out.log(f"rollback asked ({reason}), but the runtime from before is not there ({prev}): nothing done")
        st["rollback"] = None
        save_state(p, st)
        return 0
    shutil.rmtree(p.failed, ignore_errors=True)
    os.replace(p.repo, p.failed)
    os.replace(prev, p.repo)
    if st.get("previous_kind") == "restore":
        out.log(f"ROLLED BACK the restore: {reason}. The runtime folder with the save put back is in {p.failed.name}.")
        note = (f"\nROLLED BACK at {_now_iso()}: {reason}\nThe runtime folder from before the restore is in place "
                f"again; the one with the save put back is in {p.failed.name}, with what it wrote while it ran.\n")
    else:
        out.log(f"ROLLED BACK to {st.get('previous')}: {reason}. The version that was installed is in "
                f"{p.failed.name}.")
        note = (f"\nROLLED BACK at {_now_iso()}: {reason}\nThe runtime from before ({st.get('previous')}) is in place "
                f"again; the one that was installed is in {p.failed.name}, with what it wrote while it ran.\n")
    # The update's own folder: the trial's while the first start is checked, else the last update or restore (a
    # "Go back" after the check passed).
    update_dir = (trial.get("update_dir") or st.get("previous_update_dir")
                  or _last_update_to(p, st.get("installed")))
    if update_dir:
        _note({"update_dir": str(update_dir)}, note)
    st.update(installed=st.get("previous"), previous=None, previous_folder=None, trial=None, rollback=None,
              previous_kind=None, previous_update_dir=None,
              last_rollback={"at": _now_iso(), "reason": reason, "failed": str(p.failed)})
    save_state(p, st)
    return 0


def watch_argv(p: Paths) -> list[str]:
    """The watcher's command line. --store belongs to the main parser: it goes before the command's name."""
    return [sys.executable, str(Path(__file__).resolve()), "--store", str(p.store), "watch", "--repo", str(p.repo)]


def prune_store(p: Paths, st: dict, out: Out) -> list[str]:
    """Remove what nothing needs any more (run when an update's start check passed): every release but the
    installed one, the one before it (Go back) and a prepared one; every Python environment no runtime folder
    that stays links to. Each release is ~350 MB and an environment ~1.4 GB: without this the card fills up."""
    keep = {st.get("installed"), st.get("previous"), (st.get("pending") or {}).get("id")} - {None}
    folders = [p.repo, p.pending] + ([Path(st["previous_folder"])] if st.get("previous_folder") else [])
    keep_venvs = {(st.get("pending") or {}).get("venv")} - {None}
    for f in folders:
        link = f / ".venv"
        if link.is_symlink():
            keep_venvs.add(Path(os.readlink(link)).name)
    removed = []
    for parent, wanted in ((p.releases, keep), (p.venvs, keep_venvs)):
        if not parent.is_dir():
            continue
        for d in sorted(parent.iterdir()):
            if d.is_dir() and not d.is_symlink() and d.name not in wanted:
                shutil.rmtree(d, ignore_errors=True)
                removed.append(f"{parent.name}/{d.name}")
    # The bundles uploaded or downloaded: once unpacked into releases/ nothing reads them again (331 MB each; on the
    # test Pi three were left after three uploads). Only a prepared update's own bundle stays.
    pending_bundle = (st.get("pending") or {}).get("bundle")
    if p.incoming.is_dir():
        for f in sorted(p.incoming.iterdir()):
            if f.is_file() and f.suffix in (".rcb", ".part") and str(f) != pending_bundle:
                f.unlink(missing_ok=True)
                removed.append(f"incoming/{f.name}")
    if removed:
        out.log(f"removed what nothing needs any more: {', '.join(removed)}")
    return removed


def _last_update_to(p: Paths, release_id: str | None) -> Path | None:
    if not release_id or not p.updates.is_dir():
        return None
    found = sorted(d for d in p.updates.iterdir() if d.is_dir() and d.name.endswith(f"_to_{release_id}"))
    return found[-1] if found else None


def _spawn_watch(p: Paths, out: Out):
    try:
        log = open(p.logfile, "a")
        # Its Out writes the log itself; stderr catches what goes wrong before that (a bad command line, a crash).
        subprocess.Popen(watch_argv(p), stdout=subprocess.DEVNULL, stderr=log, start_new_session=True)
    except OSError as e:
        out.log(f"the watcher could not be started: {e}")


def rti_config_ok_since(log: Path, since: float) -> bool:
    """RTI wrote "XML validation: OK" after `since` (its log lines start with an ISO UTC time)."""
    try:
        with open(log, "rb") as fh:
            fh.seek(0, 2)
            fh.seek(max(0, fh.tell() - (512 << 10)))
            tail = fh.read().decode(errors="replace")
    except OSError:
        return False
    for line in tail.splitlines():
        if "XML validation: OK" not in line:
            continue
        m = re.search(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?)Z", line)
        if m and dt.datetime.fromisoformat(m.group(1)).replace(tzinfo=dt.timezone.utc).timestamp() >= since - 1:
            return True
    return False


def port_answers(port: int = GUI_PORT) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=2):
            return True
    except OSError:
        return False


def request_service_restart(repo: Path, who: str):
    """The same request file the dashboard writes (utility/runtime_restart.py), for the whole service."""
    req = repo / "temp_data" / "restart_request"
    req.parent.mkdir(parents=True, exist_ok=True)
    tmp = req.with_name(req.name + ".tmp")
    tmp.write_text(f"{time.time():.3f} SERVICE {who}\n")
    os.replace(tmp, req)


def supervisor_pids(repo: Path) -> list[int]:
    pids = []
    for entry in Path("/proc").glob("[0-9]*"):
        try:
            cmd = (entry / "cmdline").read_bytes().split(b"\0")
            if any(c.endswith(b"supervisor.py") for c in cmd) and os.readlink(entry / "cwd") == str(repo):
                pids.append(int(entry.name))
        except OSError:
            continue
    return pids


def cmd_watch(args, p: Paths, out: Out) -> int:
    st = load_state(p)
    trial = st.get("trial")
    if not trial:
        return 0
    since = float(trial["started"]) if int(trial.get("starts", 1)) <= 1 else time.time() - 5
    deadline = time.time() + float(args.timeout)
    gui = rti = False
    while time.time() < deadline:
        gui = gui or port_answers()
        rti = rti or rti_config_ok_since(p.repo / "logs" / "RTI.log", since)
        if gui and rti:
            st = load_state(p)
            st["trial"] = None
            st["last_good"] = {"id": st.get("installed"), "at": _now_iso()}
            save_state(p, st)
            _note(trial, f"\nCHECKED at {_now_iso()}: the dashboard answers and RTI accepted its configuration.\n")
            out.log(("the restored box" if trial.get("kind") == "restore" else f"update {st.get('installed')}")
                    + " started well")
            try:
                with Lock(p):
                    prune_store(p, load_state(p), out)
            except (UpdateError, OSError) as e:
                out.log(f"the store was not cleaned up this time: {e}")
            return 0
        time.sleep(3)
    missing = " and ".join(x for x, ok in (("the dashboard did not answer on port 8081", gui),
                                            ("RTI did not accept its configuration", rti)) if not ok)
    reason = f"{missing} within {int(args.timeout)} s of the start"
    st = load_state(p)
    st["rollback"] = reason
    save_state(p, st)
    out.log(f"the new version failed its start check: {reason}. Rolling back at the next start of the service.")
    # Ask the supervisor to restart the service; it refuses while the arm is enabled. Only when RTI never accepted its
    # configuration (so it cannot be holding the arm) is a supervisor that does not take the request stopped.
    for attempt in range(60):
        request_service_restart(p.repo, "the updater (rollback)")
        time.sleep(10)
        if not supervisor_pids(p.repo):
            return 0
        if not rti and attempt >= 5:
            for pid in supervisor_pids(p.repo):
                os.kill(pid, signal.SIGTERM)
            return 0
    out.log("the service was not restarted (the arm enabled?): the rollback happens at its next start")
    return 0


def _note(trial: dict, text: str):
    try:
        with open(Path(trial["update_dir"]) / "report.txt", "a", encoding="utf-8") as fh:
            fh.write(text)
        rj = Path(trial["update_dir"]) / "report.json"
        data = json.loads(rj.read_text(encoding="utf-8"))
        data["status"] = text.strip().splitlines()[0]
        rj.write_text(json.dumps(data, indent=1, default=str) + "\n", encoding="utf-8")
    except (OSError, ValueError, KeyError):
        pass


def cmd_status(args, p: Paths, out: Out) -> int:
    st = load_state(p)
    updates = []
    if p.updates.is_dir():
        for d in sorted(p.updates.iterdir(), reverse=True)[:20]:
            status = "?"
            try:
                status = json.loads((d / "report.json").read_text(encoding="utf-8")).get("status", "?")
            except (OSError, ValueError):
                if (d / "report.txt").exists():
                    status = (d / "report.txt").read_text(encoding="utf-8").splitlines()[0][:80]
            updates.append({"name": d.name, "path": str(d), "status": status})
    version = (p.repo / "VERSION").read_text().strip() if (p.repo / "VERSION").exists() else None
    saves = []
    if (p.store / "saves").is_dir():
        for f in sorted((p.store / "saves").glob("rcb-box_*.tar.gz"), key=lambda f: f.stat().st_mtime, reverse=True):
            saves.append({"name": f.name, "path": str(f), "size": f.stat().st_size})
    data = {"version": version, "installed": st.get("installed"), "previous": st.get("previous"),
            "previous_folder": st.get("previous_folder"), "previous_kind": st.get("previous_kind"),
            "pending": st.get("pending"), "restore": st.get("restore"), "trial": st.get("trial"),
            "rollback": st.get("rollback"), "last_rollback": st.get("last_rollback"),
            "last_failure": st.get("last_failure"), "git_checkout": (p.repo / ".git").exists(),
            "store": str(p.store), "updates": updates, "saves": saves}
    out.result(True, f"runtime {version}, installed {st.get('installed') or '(not by the updater)'}"
                     + (f", update {st['pending']['version']} prepared" if st.get("pending") else "")
                     + (f", restore of {st['restore'].get('host')}'s save prepared" if st.get("restore") else ""),
               data)
    return 0


def cmd_cancel(args, p: Paths, out: Out) -> int:
    """Forgets what is prepared: an update, or a restore (only one of them can be)."""
    with Lock(p):
        st = load_state(p)
        shutil.rmtree(p.pending, ignore_errors=True)
        was = (st.get("pending") or {}).get("version")
        rest = st.get("restore")
        shutil.rmtree(p.store / "restore", ignore_errors=True)
        st["pending"] = None
        st["restore"] = None
        save_state(p, st)
    if rest:
        out.result(True, f"the prepared restore of {rest.get('host')}'s save is cancelled")
    else:
        out.result(True, f"the prepared update {was or ''} is cancelled".replace("  ", " "))
    return 0


def cmd_rollback(args, p: Paths, out: Out) -> int:
    with Lock(p):
        st = load_state(p)
        prev = st.get("previous_folder")
        if not prev or not Path(prev).is_dir():
            raise UpdateError("there is no runtime from before an update to go back to")
        if st.get("pending") or st.get("restore"):
            raise UpdateError("an update or a restore is prepared: cancel it first")
        st["rollback"] = args.reason or "asked from the dashboard"
        save_state(p, st)
    if st.get("previous_kind") == "restore":
        out.result(True, "going back to the box as it was before the restore, at the next start of the runtime "
                         "(Restart to apply)")
    else:
        out.result(True, f"going back to {st.get('previous')} at the next start of the runtime (Restart to apply)")
    return 0


def _http_json(url: str) -> object:
    req = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json",
                                               "User-Agent": "rcb-runtime-updater"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode())


def cmd_check_online(args, p: Paths, out: Out) -> int:
    here = (p.repo / "VERSION").read_text().strip() if (p.repo / "VERSION").exists() else "0"
    try:
        releases = _http_json(f"https://api.github.com/repos/{args.repo_name}/releases?per_page=30")
    except OSError as e:
        raise UpdateError(f"GitHub cannot be reached from this box: {e}") from None
    found = []
    for r in releases:
        if r.get("draft") or (r.get("prerelease") and not args.prereleases):
            continue
        assets = {a["name"]: a for a in r.get("assets", [])}
        for name, a in assets.items():
            if name.endswith(".rcb"):
                sha = assets.get(name + ".sha256")
                found.append({"tag": r.get("tag_name"), "version": r.get("tag_name", "").lstrip("v"),
                              "name": name, "url": a["browser_download_url"], "size": a.get("size"),
                              "sha256_url": sha["browser_download_url"] if sha else None,
                              "notes": (r.get("body") or "")[:4000], "published": r.get("published_at"),
                              "newer": version_tuple(r.get("tag_name")) > version_tuple(here)})
    found.sort(key=lambda x: version_tuple(x["version"]), reverse=True)
    newer = [f for f in found if f["newer"]]
    out.result(True, (f"{len(newer)} newer release(s) than {here}: {', '.join(f['tag'] for f in newer)}" if newer
                      else f"no newer release than {here}"), {"installed": here, "releases": found})
    return 0


def cmd_download(args, p: Paths, out: Out) -> int:
    p.incoming.mkdir(parents=True, exist_ok=True)
    name = Path(urllib.parse.urlparse(args.url).path).name
    if not name.endswith(".rcb"):
        raise UpdateError(f"{name} is not a release bundle (.rcb)")
    target, part = p.incoming / name, p.incoming / (name + ".part")
    req = urllib.request.Request(args.url, headers={"User-Agent": "rcb-runtime-updater"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r, open(part, "wb") as fh:
            total, got, last = int(r.headers.get("Content-Length") or 0), 0, 0.0
            for block in iter(lambda: r.read(1 << 20), b""):
                fh.write(block)
                got += len(block)
                if time.time() - last > 2:
                    last = time.time()
                    out.progress("download", f"{got / 1e6:.0f} of {total / 1e6:.0f} MB" if total else f"{got / 1e6:.0f} MB")
        if args.sha256_url:
            with urllib.request.urlopen(urllib.request.Request(args.sha256_url, headers={
                    "User-Agent": "rcb-runtime-updater"}), timeout=30) as r:
                want = r.read().decode().split()[0]
            if sha256_file(part) != want:
                raise UpdateError("the downloaded file's SHA-256 is not the published one")
    except OSError as e:
        part.unlink(missing_ok=True)
        raise UpdateError(f"download failed: {e}") from None
    os.replace(part, target)
    for old in sorted(p.incoming.glob("*.rcb"), key=lambda f: f.stat().st_mtime)[:-2]:
        old.unlink(missing_ok=True)                          # keep the two newest bundles
    out.result(True, f"downloaded {name}", {"path": str(target)})
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="The robot box's updater (see the module's text).")
    ap.add_argument("--json", action="store_true", help="one JSON object per line (for the dashboard)")
    ap.add_argument("--store", help=f"the updater's store (default {STORE_DEFAULT})")
    sub = ap.add_subparsers(dest="cmd", required=True)
    default_repo = str(HERE.parent)

    def add(name, fn, help_):
        sp = sub.add_parser(name, help=help_)
        sp.add_argument("--repo", default=default_repo, help="the runtime folder (default: the one this file is in)")
        sp.set_defaults(fn=fn)
        return sp

    sp = add("verify", cmd_verify, "check a bundle and say what it is")
    sp.add_argument("bundle")
    sp.add_argument("--keys", help="the folder of public keys (default: the installed runtime's release/keys)")
    sp = add("prepare", cmd_prepare, "get a bundle ready to be installed at the next start")
    sp.add_argument("bundle")
    sp.add_argument("--allow-unsigned", action="store_true", help="install a bundle no key of this box signed")
    sp.add_argument("--replace", action="store_true", help="replace an update that is prepared already")
    sp.add_argument("--any-machine", action="store_true", help=argparse.SUPPRESS)
    sp = add("first-install", cmd_first_install, "a box's first runtime from a bundle (the image build)")
    sp.add_argument("bundle")
    sp.add_argument("--sha256", help="the bundle's SHA-256 as pinned by whoever installs it")
    sp.add_argument("--why", default="the image build", help="said in the first report")
    add("at-start", cmd_at_start, "(autorun.sh) install a prepared update, or roll back, before the runtime starts")
    sp = add("watch", cmd_watch, "(at-start) check the first start of an update")
    sp.add_argument("--timeout", type=float, default=WATCH_S)
    add("status", cmd_status, "what is installed, prepared, and the last updates")
    add("cancel", cmd_cancel, "forget a prepared update or restore")
    add("save", cmd_save, "save this box's own files (calibration, settings, programs) into one file")
    sp = add("restore", cmd_restore, "get a save ready to be put back at the next start")
    sp.add_argument("save")
    sp.add_argument("--replace", action="store_true", help="replace a restore that is prepared already")
    sp = add("rollback", cmd_rollback, "go back to the runtime from before the last update, at the next start")
    sp.add_argument("--reason")
    sp = add("check-online", cmd_check_online, "the releases on GitHub (no account needed)")
    sp.add_argument("--repo-name", default=GITHUB_REPO)
    sp.add_argument("--prereleases", action="store_true")
    sp = add("download", cmd_download, "download a bundle into the store")
    sp.add_argument("url")
    sp.add_argument("--sha256-url")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    p = Paths(args.repo, args.store)
    # status is asked every 30 s by each open dashboard page, verify changes nothing: neither goes into the log (on
    # the test Pi status was a line every 30 s, 2026-12-09)
    out = Out(args.json, None if args.cmd in ("status", "verify") else p.logfile)
    try:
        return args.fn(args, p, out)
    except UpdateError as e:
        out.result(False, str(e), e.data)
        return 2


if __name__ == "__main__":
    sys.exit(main())
