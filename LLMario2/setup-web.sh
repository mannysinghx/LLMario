#!/bin/bash
set -eu
name=llmario2-searxng
if docker container inspect "$name" >/dev/null 2>&1; then
    docker start "$name"
    exit 0
fi
root="${1:-$HOME/Library/Application Support/LLMario2/Web}"
if [[ "$root" == /Volumes/* ]]; then
    python3.13 -c 'import os,sys; sys.exit(0 if os.path.ismount("/".join(sys.argv[1].split("/")[:3])) else "Connect the selected volume first")' "$root"
fi
umask 077
mkdir -p "$root/searxng"
if [[ ! -e "$root/searxng/settings.yml" ]]; then
cat > "$root/searxng/settings.yml" <<EOF
use_default_settings: true
server:
  secret_key: "$(openssl rand -hex 32)"
  limiter: false
  image_proxy: false
  method: POST
search:
  formats: [html, json]
outgoing:
  request_timeout: 5.0
  max_request_timeout: 8.0
EOF
fi
docker run -d --name "$name" --restart unless-stopped \
  -p 127.0.0.1:18483:8080 -v "$root/searxng:/etc/searxng" \
  --tmpfs /var/cache/searxng:rw,size=64m \
  --log-opt max-size=2m --log-opt max-file=2 \
  searxng/searxng@sha256:fef6fc765bbf465797b1aa22373b0f034ed2b92943f39ded6d91ab6a7704b84d
