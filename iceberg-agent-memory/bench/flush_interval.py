"""How often to flush the working memory to Iceberg.

Writes the same events through the working memory with different flush
thresholds, and measures both sides of the trade:

    what the agent pays   time to write a row, time a flush blocks the turn
    what the table pays   commits, data files, read latency afterwards
    what is at risk       rows that exist only in the working memory

Then it times the same read on each tier: one session's latest 12 events from
the working memory, and from the Iceberg table. It checks that both return
the same events.

Run it where the working memory really lives. With AIStor Memory attached
(docker compose run --rm lab-memory python bench/flush_interval.py) the
working memory is a file on the Memory Bucket mount.
"""
from __future__ import annotations

import argparse
import random
import statistics
import time
from pathlib import Path

from agentmem.benchutil import print_table, summarize, timed, write_result
from agentmem.config import Settings
from agentmem.maintenance import file_stats
from agentmem.store import MemoryStore, make_event
from agentmem.working import WorkingMemory

from _common import fresh_settings, synthetic_text


READ_LIMIT = 12  # events per read, the same on both tiers


def where(path: Path) -> str:
    """Describe the filesystem a path is on, from /proc/mounts."""
    best = ("", "unknown")
    try:
        for line in Path("/proc/mounts").read_text().splitlines():
            device, mount, fstype = line.split()[:3]
            if str(path).startswith(mount) and len(mount) > len(best[0]):
                best = (mount, f"{fstype} ({device}) at {mount}")
    except OSError:
        pass
    return best[1]


def run(threshold: int, events: int, sessions: int, state_dir: Path) -> dict:
    settings = fresh_settings(f"bench_flush_{threshold}")
    store = MemoryStore(settings)
    path = state_dir / f"bench-flush-{threshold}.db"
    for stale in state_dir.glob(f"{path.name}*"):
        stale.unlink()
    working = WorkingMemory(path)
    rng = random.Random(5)
    appends, flushes = [], []

    def flush() -> None:
        # The whole flush: read the queue, commit to Iceberg, mark the rows.
        started = time.perf_counter()
        through, rows, actions = working.pending()
        if rows:
            store.append_rows(rows, actions)
            working.mark_flushed(through)
            flushes.append((time.perf_counter() - started) * 1000)

    loop_started = time.perf_counter()
    for i in range(events):
        row = make_event("agent-0", f"s{i % sessions:03d}", i // sessions, 0, "user", synthetic_text(rng))
        appends.append(timed(working.append, "event", row)[0])
        if working.pending_count() >= threshold:
            flush()
    flush()
    write_total_s = time.perf_counter() - loop_started  # wall time of the whole write loop

    stats = file_stats(store.events)
    # The same read on each tier: the latest READ_LIMIT events of one session.
    from_iceberg = [e["event_id"] for e in store.recall_session("s000", limit=READ_LIMIT)]
    from_working = [e["event_id"] for e in working.recent("s000", READ_LIMIT)]
    if from_iceberg != from_working:
        raise SystemExit("The two tiers returned different events for the same read.")
    iceberg_read = [timed(store.recall_session, f"s{i % sessions:03d}", READ_LIMIT)[0] for i in range(20)]
    working_read = [timed(working.recent, f"s{i % sessions:03d}", READ_LIMIT)[0] for i in range(200)]
    working.close()
    return {
        "flush_every": threshold,
        "rows_at_risk": threshold,
        "commits": len(flushes),
        "data_files": stats["data_files"],
        "append_p50_ms": summarize(appends)["p50_ms"],
        "flush_p50_ms": round(statistics.median(flushes), 1),
        "flush_max_ms": round(max(flushes), 1),
        "write_total_s": round(write_total_s, 2),
        "iceberg_read_p50_ms": round(statistics.median(iceberg_read), 1),
        "working_read_p50_ms": summarize(working_read)["p50_ms"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", type=int, default=1000)
    ap.add_argument("--sessions", type=int, default=20)
    ap.add_argument("--thresholds", type=int, nargs="+", default=[1, 5, 25, 100, 500])
    args = ap.parse_args()

    state_dir = Path(Settings().state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    location = where(state_dir)
    print(f"Working memory lives on: {location}")
    rows = []
    for threshold in args.thresholds:
        rows.append(run(threshold, args.events, args.sessions, state_dir))
        print(f"  {rows[-1]}")
    print_table(f"Flush interval ({args.events} events, working memory on {location})", rows)
    write_result("flush_interval", {"params": vars(args), "working_memory_on": location, "runs": rows})


if __name__ == "__main__":
    main()
