#!/bin/sh
# Turn on AIStor's server-side maintenance for the memory tables. This is the
# compaction schedule: the server rewrites small files and expires old
# snapshots on an interval, without pausing writers.
#
#   maintenance.sh [namespace] [compaction-interval-minutes] [snapshot-max-age-hours]
#
# Run by the minio-init service (root credentials):
#   docker compose run --rm minio-init sh /app/scripts/maintenance.sh
set -eu

NAMESPACE="${1:-memory}"
COMPACT_EVERY="${2:-5}"
SNAPSHOT_MAX_AGE_HOURS="${3:-24}"

mc alias set local "$AISTOR_URL" "$MINIO_ROOT_USER" "$MINIO_ROOT_PASSWORD" >/dev/null

# Run a maintenance command and stop the script if it fails.
must() {
	if ! out=$("$@" 2>&1); then
		echo "$out" >&2
		echo "Failed: $*" >&2
		exit 1
	fi
}

# Table overrides: `set` creates one, `update` changes one that exists.
# The script stops if neither works.
configure() {
	table="$1"
	shift
	if ! mc table maintenance set "$@" "$table" >/dev/null 2>&1; then
		must mc table maintenance update "$@" "$table"
	fi
}

# Maintenance is off for a new warehouse. Turn it on there first, then set
# the per-table schedule. Warehouse-level settings apply to every table in
# the warehouse, so run the benchmarks before this, or on a fresh stack.
# `set` at this level can be repeated.
must mc table warehouse maintenance set --type icebergCompaction local/agentmem
must mc table warehouse maintenance set --type icebergSnapshotManagement \
	--max-age-hours "$SNAPSHOT_MAX_AGE_HOURS" --min-snapshots 20 local/agentmem

for name in session_events action_log inference_cache; do
	table="local/agentmem/$NAMESPACE/$name"
	# Skip a table only when the server says it does not exist.
	if ! out=$(mc table info "$table" 2>&1); then
		case "$out" in
		*NoSuchTableException* | *NoSuchNamespaceException*)
			echo "skip $name: no such table"
			continue
			;;
		esac
		echo "$out" >&2
		echo "Could not inspect $table." >&2
		exit 1
	fi
	configure "$table" --type icebergCompaction --target-file-size-mb 64 --interval "$COMPACT_EVERY"
	# Snapshots are what replay reads. Keep a day of them, and never fewer
	# than 20, so recent runs stay replayable after compaction.
	configure "$table" --type icebergSnapshotManagement \
		--max-age-hours "$SNAPSHOT_MAX_AGE_HOURS" --min-snapshots 20 --interval 60
	configure "$table" --type icebergUnreferencedFileRemoval --unreferenced-days 1
	echo "$name: compaction every $COMPACT_EVERY min, snapshots kept $SNAPSHOT_MAX_AGE_HOURS h (min 20)"
done
