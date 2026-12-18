#!/bin/sh
# Set up AIStor Memory for the agent: a Memory Bucket, and the model API key
# in its Vault. Needs an AIStor Enterprise license.
#
# Exit codes: 0 ready, 3 the license does not include AIStor Memory, anything
# else is a real failure. run.sh falls back to a local volume only on 3.
#
# Run by the minio-init service (root credentials):
#   docker compose run --rm minio-init sh /app/scripts/memory.sh
# ./scripts/run.sh runs it for you and falls back to a local volume if it fails.
set -eu

BUCKET="${AGENTMEM_MEMORY_BUCKET:-agent-memory}"
export AIMEM_ENDPOINT_URL="$AISTOR_URL"
export AIMEM_ACCESS_KEY="$MINIO_ROOT_USER"
export AIMEM_SECRET_KEY="$MINIO_ROOT_PASSWORD"

if ! out=$(aimem get "$BUCKET" 2>&1); then
	if ! out=$(aimem create "$BUCKET" 2>&1); then
		echo "$out" >&2
		case "$out" in
		*XMinioFeatureNotLicensed*)
			echo >&2
			echo "This AIStor license does not include AIStor Memory." >&2
			echo "Put a license with the Memory feature in .env (MINIO_LICENSE), then run:" >&2
			echo "  docker compose up -d --force-recreate minio && ./scripts/run.sh" >&2
			echo "The Iceberg tables and every benchmark work without it." >&2
			exit 3
			;;
		esac
		echo "Could not create Memory Bucket $BUCKET." >&2
		exit 1
	fi
	echo "Created Memory Bucket $BUCKET."
else
	echo "Memory Bucket $BUCKET exists."
fi

if [ -n "${ANTHROPIC_API_KEY:-}" ]; then
	# The value goes in on stdin so it never shows in the process list.
	printf '%s' "$ANTHROPIC_API_KEY" | aimem secret put "$BUCKET" anthropic
	echo "Stored the model API key in the Vault as 'anthropic'."
else
	echo "ANTHROPIC_API_KEY is not set, so nothing was stored in the Vault."
fi
