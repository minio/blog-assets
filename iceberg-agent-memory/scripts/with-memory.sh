#!/bin/sh
# Run a command with AIStor Memory attached:
# the Memory Bucket is mounted at /workspace, and the working memory and the
# vector index are kept there (AGENTMEM_STATE_DIR), so they outlive the
# container.
#
#   docker compose run --rm lab-memory agentmem run
#
# The demo uses root credentials for the mount. Outside a demo, issue
# credentials scoped to the bucket with `aimem credentials <bucket>`.
set -eu

BUCKET="${AGENTMEM_MEMORY_BUCKET:-agent-memory}"
export AIMEM_ENDPOINT_URL="$AISTOR_URL"

mkdir -p /workspace /var/cache/aimem
cat >/tmp/aimem-mount.yaml <<YAML
version: "1.0"
local: /var/cache/aimem
endpoint_url:
  - $AISTOR_URL
YAML
aimem "$BUCKET" /workspace --config /tmp/aimem-mount.yaml
trap 'umount /workspace 2>/dev/null || true' EXIT

export AGENTMEM_STATE_DIR=/workspace/agentmem
"$@"
