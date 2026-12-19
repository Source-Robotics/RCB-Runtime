#!/usr/bin/env python3
"""Put the PAR6 description package (URDFs + meshes) next to the repo folder, in the version this runtime is made for.

    .venv/bin/python scripts/get_description.py

scripts/install.sh runs it; on a robot that is updated, run it by hand. The dashboard's view of the gripper's jaws and
tools/self_collision_capsules.py read the package; the arm moves without it.

- The installed package is VERSION or newer: nothing is downloaded or changed.
- It is missing or older: VERSION is downloaded from its GitHub release (about 9 MB), its checksum compared with SHA256
  below, unpacked next to its place and then moved there. An older package is renamed (par6_description_old_2.0.0),
  never deleted.

Exit 0: the package is in place. Exit 1: it is not, with the reason; nothing was changed.

A new package version: VERSION and SHA256 here (the release's SHA256SUMS file), and the robot XML's
<description_package min="..."/> when the runtime needs it.
"""
from __future__ import annotations

import hashlib
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project_paths import PAR6_DESCRIPTION_DIR                      # noqa: E402
from utility.versions import at_least, description_package_version  # noqa: E402

VERSION = "3.0.0"
SHA256 = "9fae39abb4948651cac27f79e3ddc86e42c8c91d78629411ba94378baeb99a69"
URL = f"https://github.com/Source-Robotics/robot_descriptions/releases/download/v{VERSION}/par6_urdf.zip"
TOP = "par6_description"    # the ZIP's one folder
TIMEOUT_S = 30              # without an answer, per network wait


def free_name(folder: Path, name: str) -> Path:
    """folder/name, or with _2, _3, ... when that exists."""
    path, n = folder / name, 2
    while path.exists():
        path, n = folder / f"{name}_{n}", n + 1
    return path


def get_description(target: Path = PAR6_DESCRIPTION_DIR, url: str = URL, sha256: str = SHA256,
                    version: str = VERSION) -> str:
    """Make `target` hold the package in `version` or newer; returns what was done. Raises OSError (no network, no
    space) or ValueError (not the expected file); `target` is then as it was."""
    installed = description_package_version(target)
    if at_least(installed, version):
        return f"already there: {installed} in {target}"
    with urllib.request.urlopen(url, timeout=TIMEOUT_S) as answer:
        data = answer.read()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"the checksum of {url} is not the expected one")
    target.parent.mkdir(parents=True, exist_ok=True)
    # unpacked on the same disk, so that putting it in place is one rename
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".par6_description_") as tmp:
        zip_path = Path(tmp) / "package.zip"
        zip_path.write_bytes(data)
        with zipfile.ZipFile(zip_path) as package:
            package.extractall(tmp)
        new = Path(tmp) / TOP
        if description_package_version(new) != version:
            raise ValueError(f"{url} does not hold version {version}")
        kept = ""
        if target.exists():
            old = free_name(target.parent, f"{target.name}_old_{installed or 'unknown'}")
            target.rename(old)
            kept = f"; the one before is now {old}"
        new.rename(target)
    return f"{version} is now in {target}{kept}"


def main() -> int:
    try:
        print(f"PAR6 description package: {get_description()}")
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        print(f"PAR6 description package {VERSION} NOT installed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
