#!/bin/bash
# Builds ONE release bundle of this runtime: the file a robot box installs, both when its image is made and when the
# dashboard updates it (updater/rcb_update.py). Nothing in it is downloaded or compiled on the robot.
#
#   release/build_bundle.sh OUT_DIR
#
# Run it on arm64 Ubuntu 24.04 with python3.11, python3.11-venv, python3.11-dev, build-essential and git (GitHub's
# ubuntu-24.04-arm runner: .github/workflows/release.yml; a robot box works too, slowly). It bundles the COMMITTED
# state of this checkout (git archive HEAD): uncommitted changes are not in it.
#
# The bundle, rcb-runtime-<version>-<commit12>.rcb, is a plain tar of three members:
#   signed.json       what is signed: the version, the commit, the payload's size and SHA-256
#   signed.json.sig   the Ed25519 signature of signed.json (only when RCB_SIGNING_KEY_FILE names a private key)
#   payload.tar.gz    manifest.json   version, commit, Python, the requirements' hash, every runtime file's SHA-256
#                     runtime/        the code and the release's settings files (+ RELEASE.json)
#                     wheels/         every Python package, as wheels for CPython 3.11 on aarch64
#                     description/par6_description/   the PAR6 description package (release/description.txt)
#
# Environment: PYTHON (default python3.11), RCB_SIGNING_KEY_FILE, RCB_BUNDLE_WORK (scratch folder; default a new
# one in /tmp), RCB_BUNDLE_REF (the tag or branch to record; default: the tag at HEAD, else the branch), RCB_LOCK_FREE.
#
# The Python packages (2026-12-11): requirements.txt says what the runtime needs, requirements-lock.txt pins every
# package at its exact version, the ones requirements.txt names and all they pull in. pip is held to the lock (-c), and
# the build STOPS when the wheels and the lock differ: a package the lock does not pin, or a pin nothing needs.
#   RCB_LOCK_FREE=""             the default, and always for a release tag: exactly the lock.
#   RCB_LOCK_FREE="numpy scipy"  those packages may move to the newest version that fits the rest of the lock.
#   RCB_LOCK_FREE=all            the lock is ignored: every package the newest that fits requirements.txt.
# Freed, the build writes the new lock from the wheels it got, into the bundle and as OUT_DIR/requirements-lock.txt:
# try the bundle on a box, then commit that file (README, "Dependency Policy").
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$HERE")"
OUT="${1:?usage: release/build_bundle.sh OUT_DIR}"
PY="${PYTHON:-python3.11}"
WORK="${RCB_BUNDLE_WORK:-$(mktemp -d /tmp/rcb-bundle.XXXXXX)}"
fail() { echo "build_bundle: $*" >&2; exit 1; }

[ "$(uname -m)" = "aarch64" ] || fail "this builds arm64 packages: run it on an arm64 machine (found $(uname -m))"
"$PY" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 11) else 1)' || fail "$PY is not Python 3.11"
case "$WORK" in ""|"/") fail "bad scratch folder: '$WORK'" ;; esac

VERSION="$(tr -d ' \r\n' < "$REPO/VERSION")"
COMMIT="$(git -C "$REPO" rev-parse HEAD)"
REF="${RCB_BUNDLE_REF:-$(git -C "$REPO" describe --tags --exact-match HEAD 2>/dev/null || git -C "$REPO" rev-parse --abbrev-ref HEAD)}"
NAME="rcb-runtime-$VERSION-${COMMIT:0:12}"
CREATED="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
if ! git -C "$REPO" diff --quiet HEAD -- 2>/dev/null; then
  echo "build_bundle: NOTE: this checkout has uncommitted changes; they are not in the bundle" >&2
fi
echo "== $NAME ($REF), scratch $WORK"

rm -rf "$WORK/stage" "$WORK/extra" "$WORK/venv" "$WORK/verify" "$WORK/outer" "$WORK/descr"
mkdir -p "$WORK/stage/runtime" "$WORK/stage/wheels" "$WORK/stage/description" "$WORK/extra" "$WORK/outer" "$OUT"
STAGE="$WORK/stage"

echo "== 1. the runtime's files at $COMMIT"
git -C "$REPO" archive --format=tar HEAD | tar -x -C "$STAGE/runtime"
"$PY" -I - "$STAGE/runtime/RELEASE.json" "$VERSION" "$COMMIT" "$REF" "$CREATED" <<'PY'
import json, sys
path, version, commit, ref, created = sys.argv[1:]
with open(path, "w") as fh:
    json.dump({"version": version, "commit": commit, "ref": ref, "created": created}, fh, indent=1)
    fh.write("\n")
PY
REQ="$STAGE/runtime/requirements.txt"
[ -f "$REQ" ] || fail "no requirements.txt"
LOCK="$STAGE/runtime/requirements-lock.txt"
FREE="${RCB_LOCK_FREE:-}"
export RCB_LOCK_FREE="$FREE"          # the manifest records it (step 6)
if [ -n "$FREE" ] && git -C "$REPO" describe --tags --exact-match --match 'v*' HEAD > /dev/null 2>&1; then
  fail "HEAD is a release tag: a release is built from the committed requirements-lock.txt (RCB_LOCK_FREE='$FREE')"
fi

echo "== 2. the wheels that are not on PyPI (release/extra-wheels.txt)"
while read -r sha url; do
  case "$sha" in ""|"#"*) continue ;; esac
  f="$WORK/extra/$(basename "$url")"
  curl -fsSL --retry 3 -o "$f" "$url"
  echo "$sha  $f" | sha256sum --check --quiet - || fail "$(basename "$url"): checksum differs"
done < "$HERE/extra-wheels.txt"

echo "== 3. download or build every wheel, held to requirements-lock.txt${FREE:+ (free to move: $FREE)}"
CONSTRAINTS="$WORK/constraints.txt"
"$PY" -I - "$LOCK" "$CONSTRAINTS" "$FREE" <<'PY'
import re, sys
lock, out, free = sys.argv[1], sys.argv[2], sys.argv[3].split()
norm = lambda n: re.sub(r"[-_.]+", "-", n).lower()
kept = []
if free != ["all"]:
    try:
        text = open(lock, encoding="utf-8").read()
    except FileNotFoundError:
        sys.exit("build_bundle: no requirements-lock.txt in the runtime; make one: RCB_LOCK_FREE=all")
    pinned = set()
    for line in text.splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        m = re.fullmatch(r"([A-Za-z0-9._-]+)==([^\s;]+)", line)
        if not m:
            sys.exit(f"build_bundle: requirements-lock.txt: not 'name==version': {line!r}")
        pinned.add(norm(m[1]))
        if norm(m[1]) not in {norm(f) for f in free}:
            kept.append(line)
    for f in free:
        if norm(f) not in pinned:
            print(f"   note: {f} is not in requirements-lock.txt (a new package, or a typo?)")
with open(out, "w", encoding="utf-8") as fh:
    fh.write("".join(f"{line}\n" for line in kept))
print(f"   {len(kept)} packages held at the lock's version")
PY
"$PY" -m venv "$WORK/venv"
"$WORK/venv/bin/python" -m pip install -q --upgrade -c "$CONSTRAINTS" pip wheel
"$WORK/venv/bin/python" -m pip wheel -q -c "$CONSTRAINTS" -w "$STAGE/wheels" pip wheel
"$WORK/venv/bin/python" -m pip wheel -q -c "$CONSTRAINTS" \
  --build-constraint "$HERE/build-constraints.txt" \
  --find-links "$WORK/extra" \
  -r "$REQ" -w "$STAGE/wheels"

echo "== 3b. the wheels against the lock"
"$PY" -I - "$STAGE/wheels" "$LOCK" "$FREE" "$OUT" "${COMMIT:0:12}" "$CREATED" <<'PY'
import os, re, sys
wheels, lock, free, out, commit, created = sys.argv[1:]
norm = lambda n: re.sub(r"[-_.]+", "-", n).lower()
have = {}
for f in os.listdir(wheels):
    if f.endswith(".whl"):
        name, version = f.split("-")[:2]          # a wheel's file name: name-version-[build-]python-abi-platform.whl
        have[norm(name)] = version
old = {}
if os.path.exists(lock):
    for line in open(lock, encoding="utf-8").read().splitlines():
        line = line.split("#")[0].strip()
        if "==" in line:
            name, version = line.split("==", 1)
            old[norm(name.strip())] = version.strip()
if not free:
    unpinned = sorted(f"{n}=={have[n]}" for n in have if n not in old)
    unneeded = sorted(f"{n}=={old[n]}" for n in old if n not in have)
    differ = sorted(f"{n}: lock {old[n]}, wheel {have[n]}" for n in have if n in old and have[n] != old[n])
    if unpinned or unneeded or differ:
        for what, items in (("pip took packages the lock does not pin", unpinned),
                            ("the lock pins packages nothing needs any more", unneeded),
                            ("a wheel differs from its pin", differ)):
            if items:
                print(f"build_bundle: {what}: {' '.join(items)}", file=sys.stderr)
        sys.exit("build_bundle: requirements-lock.txt does not match requirements.txt. Build once with "
                 "RCB_LOCK_FREE=<the packages concerned> (or all), try that bundle on a box, then commit the "
                 "requirements-lock.txt it writes (README, \"Dependency Policy\")")
    print(f"   {len(have)} wheels, each exactly as requirements-lock.txt pins it")
    sys.exit(0)
head = f"""\
# EVERY Python package of the robot box, at its exact version. requirements.txt says what the runtime needs; this file
# pins those AND everything they pull in, so a bundle built later holds the same packages as the one that was tested.
# The bundle build (release/build_bundle.sh) stops when pip wants a package this file does not pin, and the box, the
# image and scripts/install.sh install with it as a constraint (pip -c).
#
# Made by the bundle build, not by hand: to upgrade a package or add one, see the README, "Dependency Policy".
# For the robot box only: Linux aarch64, Python 3.11 (pip's choices there).
#
# Made {created} by release/build_bundle.sh at {commit}, free to move: {free}.
"""
text = head + "".join(f"{n}=={have[n]}\n" for n in sorted(have))
for path in (lock, os.path.join(out, "requirements-lock.txt")):
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
moved = [f"{n} {old[n]} -> {have[n]}" for n in sorted(have) if n in old and old[n] != have[n]]
new = [f"{n}=={have[n]}" for n in sorted(have) if n not in old]
gone = [f"{n}=={old[n]}" for n in sorted(old) if n not in have]
print(f"   NEW LOCK ({len(have)} packages), in the bundle and in {out}/requirements-lock.txt: commit it once the "
      f"bundle has proven itself on a box")
for what, items in (("moved", moved), ("new", new), ("gone", gone)):
    print(f"   {what}: {', '.join(items) if items else 'none'}")
PY

echo "== 4. prove it: a fresh environment from the wheels alone (--no-index: nothing from the network), as a box makes it"
"$PY" -m venv "$WORK/verify"
"$WORK/verify/bin/python" -m pip install -q --no-index --find-links "$STAGE/wheels" -c "$LOCK" --upgrade pip wheel
"$WORK/verify/bin/python" -m pip install -q --no-index --find-links "$STAGE/wheels" -c "$LOCK" -r "$REQ"
"$WORK/verify/bin/python" -c '
import importlib
for name in ("numpy", "scipy", "ruckig", "toppra", "pinocchio", "coal", "roboticstoolbox",
             "spatialmath", "zmq", "can", "nicegui", "psutil", "serial", "PIL"):
    importlib.import_module(name)
print("   the main packages import")'

echo "== 5. the PAR6 description package (release/description.txt)"
read -r DESCR_URL DESCR_REF < <(grep -v -E '^[[:space:]]*(#|$)' "$HERE/description.txt" | head -1)
git init -q "$WORK/descr"
git -C "$WORK/descr" remote add origin "$DESCR_URL"
git -C "$WORK/descr" sparse-checkout set urdf/par6_description
git -C "$WORK/descr" fetch -q --depth 1 origin "$DESCR_REF"
git -C "$WORK/descr" checkout -q FETCH_HEAD
[ -f "$WORK/descr/urdf/par6_description/package.xml" ] || fail "no urdf/par6_description at $DESCR_REF"
cp -a "$WORK/descr/urdf/par6_description" "$STAGE/description/par6_description"

echo "== 6. manifest, payload, signed part"
"$PY" -I - "$STAGE" "$VERSION" "$COMMIT" "$REF" "$CREATED" "$DESCR_URL" "$DESCR_REF" "$("$WORK/verify/bin/python" -m pip --version | cut -d' ' -f2)" <<'PY'
import hashlib, json, os, re, sys
stage, version, commit, ref, created, d_url, d_ref, pip_version = sys.argv[1:]

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

def tree(root):
    out = {}
    for d, dirs, files in os.walk(root):
        dirs.sort()
        for f in sorted(files):
            p = os.path.join(d, f)
            if os.path.islink(p):
                continue
            out[os.path.relpath(p, root).replace(os.sep, "/")] = sha(p)
    return out

rt = os.path.join(stage, "runtime")
pkg = open(os.path.join(stage, "description", "par6_description", "package.xml")).read()
m = re.search(r"<version>\s*([^<\s]+)\s*</version>", pkg)
schemas = {}
text = open(os.path.join(rt, "config", "schema_versions.py")).read()
block = re.search(r"CURRENT[^{]*\{(.*?)\}", text, re.S)
for k, v in re.findall(r'"(\w+)":\s*(\d+)', block.group(1) if block else ""):
    schemas[k] = int(v)
manifest = {
    "format": 1, "name": "rcb-runtime", "version": version, "commit": commit, "ref": ref, "created": created,
    "python": "cp311", "platform": "linux_aarch64", "pip": pip_version,
    "requirements_sha256": sha(os.path.join(rt, "requirements.txt")),
    "lock_sha256": sha(os.path.join(rt, "requirements-lock.txt")),
    "lock_free": os.environ.get("RCB_LOCK_FREE") or None,
    "schemas": schemas,
    "description": {"url": d_url, "commit": d_ref, "version": m.group(1) if m else None},
    "wheels": sorted(os.listdir(os.path.join(stage, "wheels"))),
    "files": tree(rt),
}
with open(os.path.join(stage, "manifest.json"), "w") as fh:
    json.dump(manifest, fh, indent=1, sort_keys=True)
    fh.write("\n")
print(f"   {len(manifest['files'])} runtime files, {len(manifest['wheels'])} wheels, "
      f"description package {manifest['description']['version']}, formats {schemas}")
PY
tar -C "$STAGE" --owner=0 --group=0 --numeric-owner --sort=name -czf "$WORK/outer/payload.tar.gz" \
  manifest.json runtime wheels description
"$PY" -I - "$WORK/outer" "$VERSION" "$COMMIT" "$REF" "$CREATED" <<'PY'
import hashlib, json, os, sys
outer, version, commit, ref, created = sys.argv[1:]
p = os.path.join(outer, "payload.tar.gz")
h = hashlib.sha256()
with open(p, "rb") as fh:
    for block in iter(lambda: fh.read(1 << 20), b""):
        h.update(block)
signed = {"format": 1, "name": "rcb-runtime", "version": version, "commit": commit, "ref": ref,
          "created": created, "python": "cp311", "platform": "linux_aarch64",
          "payload": "payload.tar.gz", "payload_size": os.path.getsize(p), "payload_sha256": h.hexdigest()}
with open(os.path.join(outer, "signed.json"), "w") as fh:
    json.dump(signed, fh, indent=1, sort_keys=True)
    fh.write("\n")
PY
MEMBERS="signed.json"
if [ -n "${RCB_SIGNING_KEY_FILE:-}" ]; then
  openssl pkeyutl -sign -inkey "$RCB_SIGNING_KEY_FILE" -rawin -in "$WORK/outer/signed.json" -out "$WORK/outer/signed.json.sig"
  MEMBERS="$MEMBERS signed.json.sig"
  echo "   signed"
else
  echo "   NOT signed (no RCB_SIGNING_KEY_FILE)"
fi
# shellcheck disable=SC2086
tar -C "$WORK/outer" --owner=0 --group=0 --numeric-owner -cf "$OUT/$NAME.rcb" $MEMBERS payload.tar.gz
( cd "$OUT" && sha256sum "$NAME.rcb" > "$NAME.rcb.sha256" )
ls -l "$OUT/$NAME.rcb"
cat "$OUT/$NAME.rcb.sha256"
