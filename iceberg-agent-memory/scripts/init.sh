#!/bin/sh
# One-shot setup, run by the minio-init service with root credentials:
# the AIStor Tables warehouse and the agent-svc user scoped to it.
set -eu

i=0
until curl -fsS "$AISTOR_URL/minio/health/live" >/dev/null 2>&1; do
	i=$((i + 1))
	[ "$i" -gt 60 ] && { echo "AIStor did not become healthy at $AISTOR_URL" >&2; exit 1; }
	sleep 1
done

mc alias set local "$AISTOR_URL" "$MINIO_ROOT_USER" "$MINIO_ROOT_PASSWORD" >/dev/null
mc table warehouse create --ignore-existing local/agentmem
mc admin policy create local agent-memory /app/policies/agent-memory.json
mc admin user add local agent-svc agent-svc-secret
mc admin policy attach local agent-memory --user agent-svc 2>/dev/null ||
	mc admin user info local agent-svc | grep -q agent-memory
echo "AIStor is ready: warehouse agentmem, user agent-svc."
