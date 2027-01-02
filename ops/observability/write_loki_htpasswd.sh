#!/usr/bin/env bash
# Write ops/observability/nginx/.htpasswd (the loki-gateway push login) from an env file.
#
#   ops/observability/write_loki_htpasswd.sh [ENV_FILE]   (default .vali.env)
#
# The login is LOKI_USERNAME (default "trainer") / LOKI_PASSWORD from ENV_FILE; trainers must ship
# logs with the same pair. Run before anything starts loki-gateway: if .htpasswd is missing when the
# container starts, Docker creates a directory in its place and every push fails with HTTP 500.
# An empty directory left behind that way is replaced; anything else that is not a file is refused.
# Without LOKI_PASSWORD it writes a random one, so pushes are refused but the gateway still starts.
# Uses htpasswd when installed, else the httpd:alpine image. The password is passed on stdin only.
set -euo pipefail

ENV_FILE="${1:-.vali.env}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_DIR="${LOKI_HTPASSWD_DIR:-$ROOT/ops/observability/nginx}"
OUT="$OUT_DIR/.htpasswd"

die() { echo "write_loki_htpasswd: $*" >&2; exit 1; }

[ -f "$ENV_FILE" ] || die "$ENV_FILE not found"

# Last assignment wins, like a shell would; surrounding quotes are stripped. Nothing is exported or echoed.
env_value() {
  local key="$1" line val=""
  while IFS= read -r line || [ -n "$line" ]; do
    line="${line%$'\r'}"
    case "$line" in
      "$key="*) val="${line#"$key="}" ;;
      "export $key="*) val="${line#"export $key="}" ;;
    esac
  done < "$ENV_FILE"
  val="${val#\"}"; val="${val%\"}"
  val="${val#\'}"; val="${val%\'}"
  printf '%s' "$val"
}

USERNAME="$(env_value LOKI_USERNAME)"
USERNAME="${USERNAME:-trainer}"
PASSWORD="$(env_value LOKI_PASSWORD)"
if [ -z "$PASSWORD" ]; then
  # A validator that collects no trainer logs still runs loki-gateway: lock pushes with a random
  # password nobody knows rather than fail to start.
  echo "write_loki_htpasswd: WARNING LOKI_PASSWORD is not set in $ENV_FILE; trainer log pushes will be refused (401)." >&2
  echo "write_loki_htpasswd: set it to the trainers' LOKI_PASSWORD and re-run to accept them." >&2
  PASSWORD="$(head -c 32 /dev/urandom | base64 | tr -d '\n')"
fi
case "$USERNAME" in *:*|*[[:space:]]*) die "LOKI_USERNAME must not contain ':' or whitespace" ;; esac

mkdir -p "$OUT_DIR"
if [ -d "$OUT" ]; then
  # Docker creates root-owned dirs; rmdir only succeeds if it is empty.
  rmdir "$OUT" 2>/dev/null || sudo -n rmdir "$OUT" 2>/dev/null \
    || die "$OUT is a directory and could not be removed (not empty, or no permission)"
elif [ -e "$OUT" ] && [ ! -f "$OUT" ]; then
  die "$OUT exists and is not a regular file"
fi

TMP="$(mktemp "$OUT_DIR/.htpasswd.XXXXXX")"
trap 'rm -f "$TMP"' EXIT
if command -v htpasswd >/dev/null 2>&1; then
  printf '%s' "$PASSWORD" | htpasswd -i -B -n "$USERNAME" > "$TMP"
else
  printf '%s' "$PASSWORD" | docker run --rm -i httpd:alpine htpasswd -i -B -n "$USERNAME" > "$TMP"
fi
# htpasswd -n prints "user:hash" and a blank line.
sed -i '/^$/d' "$TMP"
grep -q "^$USERNAME:\\\$2y\\\$" "$TMP" || die "htpasswd did not produce a bcrypt entry for $USERNAME"
chmod 644 "$TMP"
mv -f "$TMP" "$OUT"
trap - EXIT
echo "write_loki_htpasswd: wrote $OUT for user $USERNAME"
