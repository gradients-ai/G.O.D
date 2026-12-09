#!/bin/bash
# Set up and start a trainer on a Lium pod (a sysbox container: Docker runs inside it, systemd does not).
# Idempotent, so it also serves as the pod's start command after a restart:
#   bash /root/G.O.D/ops/trainer_ops/lium/setup.sh && sleep infinity
# Needs .trainer.env in the repo root. TRAINER_PORT must be one of the pod's published internal ports (default 20000);
# register the trainer with the validator as <ip>:<external port of TRAINER_PORT>.
# Run as root from anywhere.

set -euo pipefail
cd "$(dirname "$0")/../../.."

if [[ ! -f .trainer.env ]]; then
  echo "lium setup: .trainer.env is missing in $(pwd)" >&2
  exit 1
fi

export DEBIAN_FRONTEND=noninteractive
export PATH="$HOME/.local/bin:$PATH"

need_apt=()
for pkg in python3-venv python3-dev build-essential nodejs npm jq acl curl wget git; do
  dpkg -s "$pkg" >/dev/null 2>&1 || need_apt+=("$pkg")
done
if (( ${#need_apt[@]} )); then
  apt-get update -qq
  apt-get install -y -qq "${need_apt[@]}"
fi

command -v pm2 >/dev/null || npm i -g -q pm2
command -v task >/dev/null || sh -c "$(curl -fsSL https://taskfile.dev/install.sh)" -- -d -b "$HOME/.local/bin"

if [[ ! -x "$HOME/.venv/bin/python" ]]; then
  python3 -m venv "$HOME/.venv"
fi
. "$HOME/.venv/bin/activate"
if ! python -c "import trainer.asgi" >/dev/null 2>&1; then
  pip install -q -U pip setuptools wheel
  task install
  pip install -q "$(grep -oE 'nvidia-ml-py==[0-9.]+' pyproject.toml)"
fi

# Same images as ops/trainer_ops/trainer.service.
for img in gradientsio/trainer-uploader:latest gradientsio/trainer-downloader:latest \
           gradientsio/trainer-cacher-cleaner:latest gradientsio/model-prep-text:latest; do
  docker pull -q "$img" >/dev/null || echo "lium setup: pull failed for $img" >&2
done

exec bash ops/trainer_ops/lium/start.sh
