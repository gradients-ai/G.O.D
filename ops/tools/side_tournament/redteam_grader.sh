#!/usr/bin/env bash
# Red team of the side tournament's code grader (build plan W1-a, test N5). Run on the code grader host (or any docker
# host) from a checkout of the branch under test:
#
#   ops/tools/side_tournament/redteam_grader.sh
#
# 1. Builds a red-team image: the grader image (SIDE_CODE_GRADER_IMAGE, default gradientsio/grpo-evaluator:basilica)
#    with pytest and this checkout's code over /app. Tag: CODE_GRADER_REDTEAM_IMAGE (default god-code-grader-redteam).
# 2. Runs tests/validator/tasks/test_code_tests_exploits.py and test_code_tests_reward.py inside a container started with
#    exactly the grader's docker flags (DockerNetworkNoneRunner.container_flags, SIDE_CODE_GRADER_CPUS CPUs, default 4),
#    as root, after the grader's preflight and with SIDE_CODE_REQUIRE_ISOLATION=1: every program gets a uid of its own,
#    so the cases that need the grader's sandbox run for real, and the gigabyte cases run inside the container's bounds.
# 3. When this host's python can import the repo (its venv), runs the docker-marked tests of
#    tests/validator/evaluation/test_code_grader_exploits.py: the same exploit run, and a whole grading job with
#    attackers next to honest samples through the real runner and entrypoint.
#
# Needs: docker, network for the image build (pip install pytest). Side effects: builds (or rebuilds) the red-team image;
# the containers are removed. Exit status: 0 when every step passed.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
BASE_IMAGE="${SIDE_CODE_GRADER_IMAGE:-gradientsio/grpo-evaluator:basilica}"
TAG="${CODE_GRADER_REDTEAM_IMAGE:-god-code-grader-redteam}"
CPUS="${SIDE_CODE_GRADER_CPUS:-4}"
PYTHON="${PYTHON:-python3}"

echo "== host: $(uname -r), docker $(docker version --format '{{.Server.Version}}'), repo $(git -C "$REPO" rev-parse --short HEAD)"

echo "== building $TAG from $BASE_IMAGE"
docker build -t "$TAG" -f - "$REPO" <<EOF
FROM $BASE_IMAGE
RUN pip install --no-cache-dir pytest pytest-asyncio
COPY . /app
WORKDIR /app
EOF

FLAGS="$(docker run --rm --network none "$TAG" python -c \
  "import shlex; from validator.evaluation.code_grader import DockerNetworkNoneRunner as R; print(shlex.join(R(cpus=$CPUS).container_flags()))")"
eval "flags=($FLAGS)"
echo "== grader flags: $FLAGS"

echo "== exploit and reward tests inside a grading container"
name="code-redteam-$$"
status=0
docker run --rm --name "$name" "${flags[@]}" --env CODE_EXPLOITS_IN_GRADER=1 --workdir /app "$TAG" \
  python -m pytest -o addopts= -p no:cacheprovider -q -rs \
  tests/validator/tasks/test_code_tests_exploits.py tests/validator/tasks/test_code_tests_reward.py || status=$?
docker rm -f "$name" >/dev/null 2>&1 || true

if (cd "$REPO" && "$PYTHON" -c "import pytest, validator.evaluation.code_grader" >/dev/null 2>&1); then
  echo "== docker-marked tests from this host"
  (cd "$REPO" && CODE_GRADER_REDTEAM_IMAGE="$TAG" "$PYTHON" -m pytest -o addopts= -q -rs -m docker \
    tests/validator/evaluation/test_code_grader_exploits.py) || status=$?
else
  echo "== skipped the host-side docker tests: $PYTHON cannot import the repo (set PYTHON to its venv's python)"
fi

if [ "$status" -eq 0 ]; then echo "== red team: every case held"; else echo "== red team: FAILED (status $status)"; fi
exit "$status"
