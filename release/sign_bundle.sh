#!/usr/bin/env bash
# Sign a release bundle that build_bundle.sh made: adds signed.json.sig, the Ed25519 signature of its signed.json
# (which names the payload's size and SHA-256), and writes its .sha256 again. The payload is not unpacked: the signature
# is appended to the outer tar (the updater finds the members by name).
#
#   release/sign_bundle.sh <bundle.rcb> <private key (PEM)>
#
# The release workflow runs it for a tag v* only, in the job that may read the key (the GitHub environment "release",
# open to tags v* alone). By hand: the maintainer's copy of the key. A bundle that is signed already is refused.
set -euo pipefail

BUNDLE=${1:?usage: sign_bundle.sh <bundle.rcb> <private key>}
KEY=${2:?usage: sign_bundle.sh <bundle.rcb> <private key>}
fail() { echo "sign_bundle: $*" >&2; exit 1; }

[ -f "$BUNDLE" ] || fail "$BUNDLE: no such file"
[ -f "$KEY" ] || fail "$KEY: no such file"
members=$(tar -tf "$BUNDLE")
grep -qx 'signed.json' <<<"$members" || fail "$BUNDLE: no signed.json (not a release bundle)"
grep -qx 'payload.tar.gz' <<<"$members" || fail "$BUNDLE: no payload.tar.gz (not a release bundle)"
! grep -qx 'signed.json.sig' <<<"$members" || fail "$BUNDLE: signed already"

WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
tar -C "$WORK" -xf "$BUNDLE" signed.json
openssl pkeyutl -sign -inkey "$KEY" -rawin -in "$WORK/signed.json" -out "$WORK/signed.json.sig"
tar -C "$WORK" --owner=0 --group=0 --numeric-owner -rf "$BUNDLE" signed.json.sig
( cd "$(dirname "$BUNDLE")" && sha256sum "$(basename "$BUNDLE")" > "$(basename "$BUNDLE").sha256" )
echo "signed: $BUNDLE"
cat "$BUNDLE.sha256"
