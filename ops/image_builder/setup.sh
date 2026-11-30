#!/usr/bin/env bash
# Set up or update the tournament image build box. Run as root from this directory, with .env filled in (env.example).
#
#   ./setup.sh                  certificate, registry users and config, bucket lifecycle, metadata block, BuildKit builder, Zot and Woodpecker (idempotent)
#   ./setup.sh renew            renew the certificate and restart the services that serve it (daily cron)
#   ./setup.sh configure-repo   after the first Woodpecker login: enable the snapshot repo, add its secret, push the recipe
#
# Secrets it generates stay in ./state (mode 700): registry passwords, agent secret, certificate.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
DIR=$(pwd)
STATE=$DIR/state
LEGO_VERSION=v5.7.0
BUILDKIT_IMAGE=moby/buildkit:v0.35.1

[ -f .env ] || { echo "missing .env (copy env.example)"; exit 1; }
set -a; . ./.env; set +a
: "${BUILD_BOX_HOST:?}"
mkdir -p "$STATE/certs"; chmod 700 "$STATE"

is_ip() { [[ $1 =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]]; }

certificate() {
  if ! command -v lego >/dev/null; then
    curl -sSL "https://github.com/go-acme/lego/releases/download/$LEGO_VERSION/lego_${LEGO_VERSION}_linux_amd64.tar.gz" \
      | tar xz -C /usr/local/bin lego
  fi
  # A certificate for a bare IP is only issued with the short-lived profile (about 6 days); a name gets 90 days.
  local profile=(); is_ip "$BUILD_BOX_HOST" && profile=(--profile shortlived)
  lego run --accept-tos --http --domains "$BUILD_BOX_HOST" "${profile[@]}" --path "$STATE/lego" --log.format text >/dev/null
  cp "$STATE/lego/certificates/$BUILD_BOX_HOST.crt" "$STATE/certs/server.crt"
  cp "$STATE/lego/certificates/$BUILD_BOX_HOST.key" "$STATE/certs/server.key"
}

secrets() {
  for user in builder trainer; do
    [ -s "$STATE/$user.pass" ] || (umask 077; openssl rand -hex 24 > "$STATE/$user.pass")
  done
  [ -s "$STATE/agent.secret" ] || (umask 077; openssl rand -hex 32 > "$STATE/agent.secret")
  : > "$STATE/htpasswd"
  for user in builder trainer; do
    docker run --rm -i httpd:2.4-alpine htpasswd -niB "$user" < "$STATE/$user.pass" | grep . >> "$STATE/htpasswd"
  done
  chmod 644 "$STATE/htpasswd"
}

zot_config() {
  (umask 077; python3 - "$DIR/zot-config.template.json" > "$STATE/zot-config.json" <<'PY'
import json, os, re, sys
text = open(sys.argv[1]).read()
text = re.sub(r"\$\{(\w+)\}", lambda m: json.dumps(os.environ[m.group(1)])[1:-1], text)
json.loads(text)
print(text)
PY
  )
}

bucket_lifecycle() {
  # Backblaze B2 keeps a deleted file as a hidden version, still billed. Keep only the latest version of each file, so the
  # images the registry deletes stop being billed a day later. Other providers delete outright.
  [[ $S3_ENDPOINT == *backblazeb2.com* ]] || return 0
  python3 - <<'PY'
import base64, json, os, urllib.request
def post(url, body=None, auth=None):
    request = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None)
    request.add_header("Authorization", auth)
    return json.load(urllib.request.urlopen(request, timeout=30))
basic = base64.b64encode(f"{os.environ['S3_ACCESS_KEY']}:{os.environ['S3_SECRET_KEY']}".encode()).decode()
account = post("https://api.backblazeb2.com/b2api/v3/b2_authorize_account", auth=f"Basic {basic}")
api, token = account["apiInfo"]["storageApi"]["apiUrl"] + "/b2api/v3", account["authorizationToken"]
bucket = post(f"{api}/b2_list_buckets", {"accountId": account["accountId"], "bucketName": os.environ["S3_BUCKET"]}, token)["buckets"][0]
# Also drop uploads left unfinished (a push that died) after a day: their parts are billed too.
rule = {"fileNamePrefix": "", "daysFromHidingToDeleting": 1, "daysFromUploadingToHiding": None,
        "daysFromStartingToCancelingUnfinishedLargeFiles": 1}
if not any(all(r.get(k) == v for k, v in rule.items()) for r in bucket["lifecycleRules"]):
    rules = [r for r in bucket["lifecycleRules"] if r["fileNamePrefix"] != ""] + [rule]
    post(f"{api}/b2_update_bucket", {"accountId": account["accountId"], "bucketId": bucket["bucketId"], "lifecycleRules": rules}, token)
    print("bucket: keeping only the latest version of each file")
PY
}

loopback() {
  # On a NATed box the public IP is not on any interface, so pushes to it would leave the box and come back. Answer it
  # locally instead (persisted with a systemd unit).
  local ip=$BUILD_BOX_HOST
  is_ip "$ip" || ip=$(getent ahostsv4 "$ip" | awk 'NR==1{print $1}')
  ip -o addr | grep -q " $ip/" && return 0
  cat > /etc/systemd/system/god-image-builder-loopback.service <<EOF
[Unit]
Description=Answer this box's public IP locally (god-image-builder)
After=network-online.target
[Service]
Type=oneshot
ExecStart=/bin/sh -c 'ip addr add $ip/32 dev lo || true'
RemainAfterExit=yes
[Install]
WantedBy=multi-user.target
EOF
  systemctl daemon-reload && systemctl enable --now god-image-builder-loopback.service >/dev/null
}

block_metadata() {
  # Builds run miners' code. Cloud providers serve instance metadata at 169.254.169.254, often with the provisioning
  # script and its root password: nothing on this box may reach it, from the host (builds share its network) or from
  # a container. Re-applied at boot by a systemd unit.
  cat > /etc/systemd/system/god-image-builder-block-metadata.service <<'EOF'
[Unit]
Description=Block the cloud metadata address (god-image-builder)
After=docker.service
Wants=docker.service
[Service]
Type=oneshot
ExecStart=/bin/sh -c 'iptables -C OUTPUT -d 169.254.169.254 -j DROP 2>/dev/null || iptables -I OUTPUT -d 169.254.169.254 -j DROP'
ExecStart=/bin/sh -c 'iptables -C DOCKER-USER -d 169.254.169.254 -j DROP 2>/dev/null || iptables -I DOCKER-USER -d 169.254.169.254 -j DROP'
RemainAfterExit=yes
[Install]
WantedBy=multi-user.target
EOF
  systemctl daemon-reload && systemctl enable god-image-builder-block-metadata.service >/dev/null
  systemctl restart god-image-builder-block-metadata.service
}

builder() {
  if ! docker buildx inspect god >/dev/null 2>&1; then
    docker buildx create --name god --driver docker-container --driver-opt "image=$BUILDKIT_IMAGE" \
      --driver-opt network=host --buildkitd-config "$DIR/buildkitd.toml" --bootstrap >/dev/null
  fi
  docker login "$BUILD_BOX_HOST:5000" -u builder --password-stdin < "$STATE/builder.pass" >/dev/null
}

cron() {
  echo "17 4 * * * root $DIR/setup.sh renew >> /var/log/god-image-builder-renew.log 2>&1" > /etc/cron.d/god-image-builder
}

start() {
  WOODPECKER_AGENT_SECRET=$(cat "$STATE/agent.secret") docker compose up -d
}

case "${1:-setup}" in
  setup)
    certificate; secrets; zot_config; bucket_lifecycle; loopback; start; block_metadata; builder; cron
    echo "Ready. Registry: https://$BUILD_BOX_HOST:5000 (users builder, trainer: $STATE/*.pass)"
    echo "Next: log in at https://$BUILD_BOX_HOST, create an API token, set WOODPECKER_TOKEN in .env, run ./setup.sh configure-repo"
    ;;
  renew)
    # lego renews only when due (about halfway through a short-lived certificate); restart only when it did.
    before=$(sha256sum "$STATE/certs/server.crt" 2>/dev/null || true)
    certificate
    [ "$before" = "$(sha256sum "$STATE/certs/server.crt")" ] || docker restart zot woodpecker-server >/dev/null
    ;;
  configure-repo)
    exec python3 "$DIR/configure_repo.py"
    ;;
  *)
    echo "usage: $0 [setup|renew|configure-repo]"; exit 2
    ;;
esac
