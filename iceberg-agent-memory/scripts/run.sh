#!/usr/bin/env bash
# Agent memory in two tiers: a fast store in front, Iceberg behind.
#
#   ./scripts/run.sh            start AIStor, create the tables, run the agent demo
#   ./scripts/run.sh bench      run the benchmarks (results/*.json)
#   ./scripts/run.sh test       run the test suite against the running stack
#   ./scripts/run.sh maintain   turn on scheduled server-side compaction
#   ./scripts/run.sh lab CMD    run any command in the lab container
#   ./scripts/run.sh down       stop everything and delete the data
#
# With a license that includes AIStor Memory, the working memory lives in a
# Memory Bucket. Without one, it lives on a local Docker volume.
set -euo pipefail
cd "$(dirname "$0")/.."

[ -f .env ] || { echo "No .env file. Run: cp .env.example .env   then set MINIO_LICENSE." >&2; exit 1; }

# Only starting the server needs a license. `down` must work without one.
need_license() {
	grep -q '^MINIO_LICENSE=.\+' .env || { echo "MINIO_LICENSE is empty in .env." >&2; exit 1; }
}

LAB=lab
lab() { docker compose run --rm "$LAB" "$@"; }
init() { docker compose run --rm minio-init "$@"; }

# Decide where the working memory lives. The local volume is used only when
# the server says the license has no Memory feature (memory.sh exits 3). Any
# other failure stops here: switching stores silently would strand rows that
# are waiting for a flush in the store that was in use before.
select_tier() {
	local out rc=0
	out=$(init sh /app/scripts/memory.sh 2>&1) || rc=$?
	case "$rc" in
	0)
		LAB=lab-memory
		echo "Working memory: AIStor Memory Bucket agent-memory, mounted at /workspace."
		;;
	3)
		LAB=lab
		echo "Working memory: local Docker volume (this license does not include AIStor Memory)."
		;;
	*)
		echo "$out" >&2
		echo "AIStor Memory setup failed (exit $rc). Not falling back to a local volume." >&2
		exit 1
		;;
	esac
}

up() {
	need_license
	docker compose build -q lab
	docker compose up -d minio
	init sh /app/scripts/init.sh
	select_tier
	lab agentmem init
}

case "${1:-demo}" in
demo)
	up
	lab agentmem reset >/dev/null
	lab agentmem init >/dev/null
	echo; echo "== 1. The agent works four on-call sessions (fast store, flushed in batches) =="
	lab agentmem run
	echo; echo "== 2. Working memory: one session from the fast store =="
	lab agentmem recall working oncall-thu
	echo; echo "== 3. Iceberg, by key: the same session from the table =="
	lab agentmem recall key oncall-thu
	echo; echo "== 4. Iceberg, by time window: the last 30 minutes, all sessions =="
	lab agentmem recall window 30
	echo; echo "== 5. Iceberg, by similarity: vector index, then rows from the table =="
	lab agentmem recall similar "a volume is filling up"
	echo; echo "== 6. Replay a session from snapshots =="
	lab agentmem replay oncall-mon
	echo; echo "== 7. The same tables from DuckDB =="
	lab agentmem sql "SELECT tool, count(*) AS calls, round(avg(latency_ms), 1) AS avg_ms FROM mem.memory.action_log GROUP BY tool ORDER BY calls DESC"
	echo; echo "== 8. Table health =="
	lab agentmem stats
	;;
bench)
	up
	shift
	for b in "${@:-recall_latency flush_interval small_files contention cache_spend}"; do
		for name in $b; do
			echo; echo "== bench: $name =="
			lab python "bench/$name.py"
		done
	done
	;;
test)
	up
	docker compose run --rm -e AGENTMEM_LLM=sim lab pytest -q
	;;
maintain)
	init sh /app/scripts/maintenance.sh "${2:-memory}" "${3:-5}" "${4:-24}"
	;;
lab)
	shift
	select_tier >&2
	lab "$@"
	;;
down)
	docker compose --profile lab --profile init --profile memory down -v --remove-orphans
	;;
*)
	sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
	exit 1
	;;
esac
