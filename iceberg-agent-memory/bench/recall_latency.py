"""Read latency for the three recall patterns.

    by key          one session's events            (filter on session_id)
    by time window  the last hour, the last day     (partition pruning on ts)
    by similarity   embed query -> vector index -> fetch rows from Iceberg

Each sample opens nothing new: the catalog and table handles are warm, the
way a long-running agent process would hold them. The first read through a
new handle is reported separately as the cold number.
"""
from __future__ import annotations

import argparse
import datetime as dt
import random
import tempfile

from agentmem.benchutil import print_table, summarize, timed, write_result
from agentmem.maintenance import file_stats
from agentmem.store import MemoryStore
from agentmem.vector import Embedder, VectorIndex

from _common import fresh_settings, seed_events, synthetic_text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", type=int, default=20000)
    ap.add_argument("--sessions", type=int, default=400)
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--samples", type=int, default=100)
    ap.add_argument("-k", type=int, default=5)
    args = ap.parse_args()

    settings = fresh_settings("bench_recall")
    store = MemoryStore(settings)
    print(f"Seeding {args.events} events over {args.days} days, {args.sessions} sessions...")
    seed_ms, events = timed(seed_events, store, args.events, args.sessions, args.days)
    embedder = Embedder(settings.embed_model)
    index = VectorIndex(embedder, tempfile.mkdtemp())
    index_ms, _ = timed(index.rebuild, events)
    layout = file_stats(store.events)
    print(f"Seeded in {seed_ms / 1000:.1f} s, indexed {len(index)} vectors in {index_ms / 1000:.1f} s. Layout: {layout}")

    rng = random.Random(11)
    now = dt.datetime.now(dt.timezone.utc)
    sessions = [f"s{rng.randrange(args.sessions):04d}" for _ in range(args.samples)]
    queries = [synthetic_text(rng) for _ in range(args.samples)]

    # First read through a store that has not read anything yet.
    cold = {"by_key": timed(MemoryStore(settings).recall_session, sessions[0])[0]}

    samples: dict[str, list[float]] = {n: [] for n in (
        "by_key", "by_window_1h", "by_window_1d", "similarity_total",
        "similarity_embed", "similarity_index", "similarity_fetch")}
    rows_returned: dict[str, int] = {}
    for i in range(args.samples):
        ms, rows = timed(store.recall_session, sessions[i])
        samples["by_key"].append(ms)
        rows_returned["by_key"] = len(rows)
        ms, rows = timed(store.recall_window, now - dt.timedelta(hours=1), now)
        samples["by_window_1h"].append(ms)
        rows_returned["by_window_1h"] = len(rows)
        ms, rows = timed(store.recall_window, now - dt.timedelta(days=1), now)
        samples["by_window_1d"].append(ms)
        rows_returned["by_window_1d"] = len(rows)

        embed_ms, vector = timed(lambda q: embedder.embed([q])[0], queries[i])
        index_ms, pointers = timed(index.search_vector, vector, args.k)
        fetch_ms, rows = timed(store.fetch_events, pointers)
        samples["similarity_embed"].append(embed_ms)
        samples["similarity_index"].append(index_ms)
        samples["similarity_fetch"].append(fetch_ms)
        samples["similarity_total"].append(embed_ms + index_ms + fetch_ms)
        rows_returned["similarity_total"] = len(rows)

    results = {name: summarize(values) for name, values in samples.items()}
    print_table(
        f"Recall latency, warm ({args.events} events, {layout['data_files']} data files)",
        [{"pattern": n, **{k: v for k, v in r.items() if k != "n"}, "rows": rows_returned.get(n, "")}
         for n, r in results.items()],
    )
    print_table("First read through a new table handle (cold)", [{"pattern": n, "ms": round(v, 1)} for n, v in cold.items()])
    write_result("recall_latency", {
        "params": vars(args), "layout": layout, "warm": results,
        "cold_first_call_ms": {k: round(v, 1) for k, v in cold.items()}, "rows_returned": rows_returned,
        "embed_model": settings.embed_model,
    })


if __name__ == "__main__":
    main()
