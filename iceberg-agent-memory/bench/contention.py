"""Commit contention when parallel agents write to the same table.

Iceberg commits are optimistic: a writer that loses the race refreshes and
retries. PyIceberg retries a few times, then raises. This runs W writer
processes against one table and counts commits, retries and failures:
    commit per event   every writer commits every row
    commit per turn    every writer buffers a turn and commits once
    flush every N      every writer batches N events, as a working memory does

A failed commit here is not lost data: the store keeps the rows buffered and
the writer commits them with its next flush.
"""
from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
import time

from agentmem.benchutil import print_table, write_result
from agentmem.maintenance import file_stats
from agentmem.store import MemoryStore, RetryCounter

from _common import fresh_settings


def writer(namespace: str, worker: int, events: int, per_commit: int, start_at: float, out) -> None:
    import dataclasses

    from pyiceberg.exceptions import CommitFailedException

    from agentmem.config import Settings

    # PyIceberg logs each retry once, on a child of the "pyiceberg" logger.
    # Attach to that logger only: a second handler on the root logger would
    # see the same record again and count every retry twice.
    counter = RetryCounter()
    logging.getLogger("pyiceberg").addHandler(counter)
    store = MemoryStore(dataclasses.replace(Settings(), namespace=namespace), agent_id=f"agent-{worker}")
    time.sleep(max(0.0, start_at - time.time()))  # start all writers together
    failed = 0
    started = time.perf_counter()

    def flush() -> None:
        nonlocal failed
        try:
            store.flush({"session_id": f"w{worker}"})
        except CommitFailedException:
            failed += 1

    for i in range(events):
        store.add_event(f"w{worker}", i // per_commit, "user", f"writer {worker} event {i}")
        if (i + 1) % per_commit == 0:
            flush()
    for _ in range(20):  # drain rows left buffered by failed commits
        if not store._pending["session_events"]:
            break
        flush()
    out.put({
        "worker": worker,
        "seconds": time.perf_counter() - started,
        "commits": store.stats.commits,
        "retries": counter.retries,
        "failed": failed,
        "unwritten": len(store._pending["session_events"]),
    })


def run(writers: int, events: int, per_commit: int) -> dict:
    namespace = f"bench_contention_{writers}_{per_commit}"
    settings = fresh_settings(namespace)
    MemoryStore(settings)  # create the tables before the writers race to
    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    start_at = time.time() + 4 + writers * 0.3
    procs = [ctx.Process(target=writer, args=(namespace, w, events, per_commit, start_at, out)) for w in range(writers)]
    for p in procs:
        p.start()
    results = [out.get(timeout=900) for _ in procs]
    for p in procs:
        p.join()
    wall = max(r["seconds"] for r in results)
    commits = sum(r["commits"] for r in results)
    stats = file_stats(MemoryStore(settings).events)
    return {
        "writers": writers,
        "commits_ok": commits,
        "retries": sum(r["retries"] for r in results),
        "failed_commits": sum(r["failed"] for r in results),
        "rows_expected": writers * events,
        "rows_in_table": stats["rows"],
        "wall_s": round(wall, 1),
        "commits_per_s": round(commits / wall, 1),
        "events_per_s": round(stats["rows"] / wall, 1),
        "data_files": stats["data_files"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--writers", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--events", type=int, default=100, help="events per writer")
    ap.add_argument("--per-turn", type=int, default=5)
    ap.add_argument("--per-flush", type=int, default=25, help="events per commit when a fast store batches them")
    args = ap.parse_args()

    results = {}
    modes = (
        ("commit per event", 1),
        (f"commit per turn ({args.per_turn} events)", args.per_turn),
        (f"flush every {args.per_flush} events", args.per_flush),
    )
    for label, per_commit in modes:
        rows = []
        for writers in args.writers:
            rows.append(run(writers, args.events, per_commit))
            print(f"  {label}, {writers} writers: {rows[-1]}")
        results[label] = rows
        print_table(f"Commit contention: {label}, {args.events} events per writer", rows)
    write_result("contention", {"params": vars(args), "results": results})


if __name__ == "__main__":
    main()
