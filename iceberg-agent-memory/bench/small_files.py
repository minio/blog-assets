"""Small-file buildup from frequent writes, and what compaction buys back.

This writes straight to Iceberg, with no fast store in front, to show what
the two-tier design avoids. bench/flush_interval.py covers the batched case.

Writes the same events three ways and measures the table and the reads:
    commit per event   what a naive agent does: one commit per message
    commit per turn    buffer a turn of events, commit once
    compacted          the per-event table after compaction + snapshot expiry
"""
from __future__ import annotations

import argparse
import random
import statistics

from agentmem.benchutil import print_table, timed, write_result
from agentmem.maintenance import compact, expire_snapshots, file_stats
from agentmem.store import MemoryStore

from _common import fresh_settings, synthetic_text


def write_events(store: MemoryStore, events: int, per_commit: int, sessions: int) -> float:
    rng = random.Random(3)
    total_ms = 0.0
    for i in range(events):
        store.add_event(f"s{i % sessions:03d}", i // sessions, "user" if i % 2 == 0 else "assistant", synthetic_text(rng))
        if (i + 1) % per_commit == 0:
            total_ms += timed(store.flush, {"session_id": "bench"})[0]
    total_ms += timed(store.flush, {"session_id": "bench"})[0]
    return total_ms


def measure(store: MemoryStore, sessions: int, repeats: int) -> dict:
    by_key = [timed(store.recall_session, f"s{i % sessions:03d}")[0] for i in range(repeats)]
    full = [timed(lambda: store.events.scan().to_arrow())[0] for _ in range(max(3, repeats // 4))]
    return {"by_key_p50_ms": round(statistics.median(by_key), 1), "full_scan_p50_ms": round(statistics.median(full), 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", type=int, default=1000)
    ap.add_argument("--sessions", type=int, default=20)
    ap.add_argument("--per-turn", type=int, default=5, help="events buffered per commit in the per-turn case")
    ap.add_argument("--repeats", type=int, default=20)
    args = ap.parse_args()

    rows = []

    def record(label: str, store: MemoryStore, write_ms: float | None) -> None:
        stats = file_stats(store.events)
        rows.append({
            "layout": label,
            "data_files": stats["data_files"],
            "snapshots": stats["snapshots"],
            "median_file_kb": stats["median_file_kb"],
            "write_total_s": "-" if write_ms is None else round(write_ms / 1000, 1),
            "ms_per_event": "-" if write_ms is None else round(write_ms / args.events, 1),
            **measure(store, args.sessions, args.repeats),
        })
        print(f"  {label}: {rows[-1]}")

    print(f"Writing {args.events} events three ways...")
    per_event = MemoryStore(fresh_settings("bench_small_event"))
    record("commit per event", per_event, write_events(per_event, args.events, 1, args.sessions))

    per_turn = MemoryStore(fresh_settings("bench_small_turn"))
    record(f"commit per turn ({args.per_turn} events)", per_turn,
           write_events(per_turn, args.events, args.per_turn, args.sessions))

    compaction = compact(per_event.events)
    expired = expire_snapshots(per_event.events, keep_last=1)
    record("per event, then compacted", per_event, None)

    print_table(f"Small files ({args.events} events)", rows)
    print(f"\nCompaction rewrote {compaction['rows_rewritten']} rows in {compaction['seconds']} s "
          f"and expired {expired} snapshots. Expired snapshots can no longer be replayed.")
    write_result("small_files", {"params": vars(args), "layouts": rows, "compaction": compaction,
                                 "snapshots_expired": expired})


if __name__ == "__main__":
    main()
