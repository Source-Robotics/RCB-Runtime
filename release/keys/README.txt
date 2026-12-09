The public keys a robot box accepts release bundles from: one Ed25519 key per file, PEM, named <who>.pem. The name is
what the updater shows ("signature: made by key <who>").

The updater (updater/rcb_update.py) checks a bundle against the keys of the runtime that is INSTALLED, never against
keys inside the bundle. A bundle without a signature, or with one none of these keys made, is refused unless the
person installing it says they trust the file ("I trust this file" in the dashboard, --allow-unsigned).

source-robotics-release-2026.pem (made 2026-12-09, on the user's word: "yes make it, sign only release tags")
  - Its private key is the secret RCB_RELEASE_SIGNING_KEY of the GitHub environment "release" of
    Source-Robotics/RCB-Runtime. That environment may be used by tags v* only, so only a release tag's build is
    signed (.github/workflows/release.yml, job "release"); every branch build stays unsigned. A GitHub secret cannot
    be read back: the maintainer keeps the other copy of the private key, offline.
  - A box learns this key when it installs a runtime that has this file (or from the image): the first signed
    release still needs "I trust this file" on a box that runs an older runtime.

A fork or a company with its own builds can add its own <who>.pem here (on its boxes) and sign with its own key.

To replace the key (lost or leaked): make a new pair, add the new .pem here next to the old one, put the new private
key into the environment's secret, release; once the boxes run that release, remove the old .pem in a later one.

    openssl genpkey -algorithm ed25519 -out <who>.key                  # private: never commit it
    openssl pkey -in <who>.key -pubout -out release/keys/<who>.pem
    release/sign_bundle.sh <bundle.rcb> <who>.key                      # by hand; the workflow does it for a tag
