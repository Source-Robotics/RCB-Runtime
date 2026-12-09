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
# one in /tmp), RCB_BUNDLE_REF (the tag or branch to record; default: the tag at HEAD, else the branch).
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

echo "== 2. the wheels that are not on PyPI (release/extra-wheels.txt)"
while read -r sha url; do
  case "$sha" in ""|"#"*) continue ;; esac
  f="$WORK/extra/$(basename "$url")"
  curl -fsSL --retry 3 -o "$f" "$url"
  echo "$sha  $f" | sha256sum --check --quiet - || fail "$(basename "$url"): checksum differs"
done < "$HERE/extra-wheels.txt"

echo "== 3. download or build every wheel"
"$PY" -m venv "$WORK/venv"
"$WORK/venv/bin/python" -m pip install -q --upgrade pip wheel
"$WORK/venv/bin/python" -m pip wheel -q -w "$STAGE/wheels" pip wheel
"$WORK/venv/bin/python" -m pip wheel -q \
  --build-constraint "$HERE/build-constraints.txt" \
  --find-links "$WORK/extra" \
  -r "$REQ" -w "$STAGE/wheels"

echo "== 4. prove it: a fresh environment from the wheels alone (--no-index: nothing from the network)"
"$PY" -m venv "$WORK/verify"
"$WORK/verify/bin/python" -m pip install -q --no-index --find-links "$STAGE/wheels" --upgrade pip wheel
"$WORK/verify/bin/python" -m pip install -q --no-index --find-links "$STAGE/wheels" -r "$REQ"
"$WORK/verify/bin/python" -c '
import importlib
for name in ("numpy", "scipy", "ruckig", "toppra", "pinocchio", "coal", "pinokin", "roboticstoolbox",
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
