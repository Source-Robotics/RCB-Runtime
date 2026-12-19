#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON:-python3}"
VENV_DIR="${ROOT_DIR}/.venv"
REQUIREMENTS="${ROOT_DIR}/requirements.txt"

say() { printf '
[rcb-runtime] %s
' "$*"; }
warn() { printf '
[rcb-runtime][warn] %s
' "$*" >&2; }

confirm() {
    local prompt="$1"
    read -r -p "${prompt} [y/N] " answer
    case "${answer}" in
        y|Y|yes|YES) return 0 ;;
        *) return 1 ;;
    esac
}

say "Installing from ${ROOT_DIR}"

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
    printf 'python3 was not found. Install Python 3.11+ first.
' >&2
    exit 1
fi

"${PYTHON_BIN}" - <<'PY_CHECK'
import sys
if sys.version_info < (3, 11):
    raise SystemExit(f"Python 3.11+ is required, found {sys.version.split()[0]}")
print(f"Python OK: {sys.version.split()[0]}")
PY_CHECK

if [[ -f /etc/os-release ]]; then
    . /etc/os-release
    say "Detected OS: ${PRETTY_NAME:-unknown}"
fi

if [[ -r /proc/device-tree/model ]]; then
    MODEL="$(tr -d '\\000' < /proc/device-tree/model)"
    say "Detected board: ${MODEL}"
    if [[ "${MODEL}" != *"Raspberry Pi 5"* ]]; then
        warn "First public runtime target is Raspberry Pi 5; continuing anyway."
    fi
else
    warn "Could not read Raspberry Pi model; continuing for development/non-Pi install."
fi

FREE_KB="$(df -Pk "${ROOT_DIR}" | awk 'NR==2 {print $4}')"
if [[ "${FREE_KB}" -lt 1048576 ]]; then
    warn "Less than 1GB free on the target filesystem. Dependency install may fail."
fi

if confirm "Install/update recommended apt packages?"; then
    sudo apt-get update
    sudo apt-get install -y         python3-venv python3-pip python3-dev build-essential         iproute2 net-tools can-utils i2c-tools
else
    warn "Skipping apt package install. Make sure Python venv, CAN, and I2C tools are present."
fi

say "Creating virtual environment at ${VENV_DIR}"
"${PYTHON_BIN}" -m venv "${VENV_DIR}"
# shellcheck source=/dev/null
source "${VENV_DIR}/bin/activate"

# requirements-lock.txt (2026-12-11): every package at the version the robot box has, also the ones requirements.txt
# does not name. It is pip's choice on the box (Linux aarch64, Python 3.11); another machine installs without it.
LOCK="${ROOT_DIR}/requirements-lock.txt"
LOCK_ARGS=()
if [[ -f "${LOCK}" && "$(uname -m)" == "aarch64" ]] && python -c 'import sys; sys.exit(sys.version_info[:2] != (3, 11))'; then
    LOCK_ARGS=(-c "${LOCK}")
    say "Package versions: requirements-lock.txt (as on the robot box)"
else
    warn "Not Linux aarch64 with Python 3.11: requirements.txt's pins only, the other packages the newest that fit"
fi

say "Installing Python tooling"
python -m pip install --upgrade ${LOCK_ARGS[@]+"${LOCK_ARGS[@]}"} pip wheel

say "Removing the old robotics-toolbox fork, if this .venv has it"
# (2026-11-15) The fork and the official package write the same roboticstoolbox/ folder: installing over the fork
# leaves its files behind, and removing it later deletes files the new one needs.
python -m pip uninstall -y roboticstoolbox-python-source-robotics || true

say "Verifying required binary wheels are available"
RTB_REQUIREMENT="$(grep '^roboticstoolbox-python==' "${REQUIREMENTS}")"
python -m pip install --only-binary=:all: --no-deps "${RTB_REQUIREMENT}"

say "Downloading the wheels that are not on PyPI (release/extra-wheels.txt)"
# None since 2026-12-11 (pinokin was the only one). Each file is checked against its pinned SHA-256.
EXTRA_WHEELS="$(mktemp -d)"
trap 'rm -rf "${EXTRA_WHEELS}"' EXIT
while read -r sha url; do
    case "${sha}" in ""|"#"*) continue ;; esac
    f="${EXTRA_WHEELS}/$(basename "${url}")"
    if [ "$(uname -m)" != "aarch64" ] && [[ "${url}" == *aarch64* ]]; then
        warn "skipping $(basename "${url}"): it is for aarch64, this machine is $(uname -m)"
        continue
    fi
    curl -fsSL --retry 3 -o "${f}" "${url}"
    echo "${sha}  ${f}" | sha256sum --check --quiet - || { warn "$(basename "${url}"): checksum differs"; exit 1; }
done < "${ROOT_DIR}/release/extra-wheels.txt"

say "Installing Python dependencies from requirements.txt"
# --build-constraint: ruckig's source needs an older scikit-build-core to build (release/build-constraints.txt).
python -m pip install --build-constraint "${ROOT_DIR}/release/build-constraints.txt" \
    --find-links "${EXTRA_WHEELS}" ${LOCK_ARGS[@]+"${LOCK_ARGS[@]}"} -r "${REQUIREMENTS}"

say "Getting the PAR6 description package (URDFs + meshes, next to this folder)"
if ! "${VENV_DIR}/bin/python" "${ROOT_DIR}/scripts/get_description.py"; then
    warn "The arm works without it, but the dashboard cannot show the gripper's jaws. Try again later: .venv/bin/python scripts/get_description.py"
fi

say "Creating runtime directories"
mkdir -p "${ROOT_DIR}/logs" "${ROOT_DIR}/temp_data"
touch "${ROOT_DIR}/logs/.gitkeep" "${ROOT_DIR}/temp_data/.gitkeep"

say "Running system check"
if ! "${VENV_DIR}/bin/python" "${ROOT_DIR}/scripts/check_system.py"; then
    warn "System check reported issues. Review the messages above before running the robot."
fi

say "Install finished"
printf '
Next steps:
'
printf '  1. Review config/system.xml and robots/<name>.xml
'
printf '  2. Run: ./scripts/check_system.py
'
printf '  3. Install the service (autorun.service, the only one): sudo bash scripts/setup_system.sh
'
printf '  4. Start manually first: .venv/bin/python supervisor.py
'
