#!/bin/bash
# Start (or restart) DCGM, log shipping and the trainer on a Lium pod that setup.sh has prepared.
# TRAINER_PORT: published internal port for the trainer API (default 20000).

set -euo pipefail
cd "$(dirname "$0")/../../.."
export PATH="$HOME/.local/bin:$PATH"
. "$HOME/.venv/bin/activate"

TRAINER_PORT="${TRAINER_PORT:-20000}"

# Starts nv-hostengine directly when systemd is not PID 1.
bash ops/trainer_ops/install_dcgm.sh || echo "lium start: DCGM unavailable; the trainer will use NVML health checks" >&2

# Log shipping is best effort: a failure here must not keep the trainer down.
if grep -qE '^LOKI_PASSWORD=.' .trainer.env && grep -qE '^LOKI_ENDPOINT=.' .trainer.env; then
  if task deploy-trainer-logs; then
    chmod 600 .env.trainer-logs
  else
    echo "lium start: log shipping failed to deploy; starting the trainer without it" >&2
  fi
else
  echo "lium start: LOKI_ENDPOINT or LOKI_PASSWORD missing in .trainer.env, skipping log shipping" >&2
fi

task trainer TRAINER_PORT="$TRAINER_PORT"
echo "lium start: trainer on port $TRAINER_PORT"
