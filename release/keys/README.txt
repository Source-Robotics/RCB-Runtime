The public keys a robot box accepts release bundles from: one Ed25519 key per file, PEM, named <who>.pem.

The updater (updater/rcb_update.py) checks a bundle against the keys of the runtime that is INSTALLED, never against
keys inside the bundle. A bundle without a signature, or with one none of these keys made, is refused unless the
person installing it says they trust the file.

The private key is kept by the maintainer and, for the release build, in the repository's Actions secret
RCB_RELEASE_SIGNING_KEY. To make a pair:

    openssl genpkey -algorithm ed25519 -out rcb-release-signing.key     # private: never commit it
    openssl pkey -in rcb-release-signing.key -pubout -out release/keys/<who>.pem

No key is here yet (2026-12-09): the release build makes unsigned bundles until there is one.
