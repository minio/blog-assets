"""Token and inference spend with and without the Iceberg inference cache.

Runs the sample workload three times:
    no cache      every runbook summary is a model call
    cache, cold   empty cache: first use of a summary is a model call
    cache, warm   the workload again in new sessions and a new process state:
                  summaries come from the table

Only single-shot calls (runbook summaries) are cached. The agent's own turns
are never cached, so the saving is bounded by the share of spend that goes to
repeatable sub-calls. Then it times a cache lookup against the table and
against the working-memory front, because that gap is the cost of a hit.

With AGENTMEM_LLM=sim the token counts are estimates. Use AGENTMEM_LLM=anthropic
for numbers worth quoting.
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from agentmem.benchutil import print_table, summarize, timed, write_result
from agentmem.cache import InferenceCache
from agentmem.catalog import INFERENCE_CACHE
from agentmem.cli import build_agent, run_workload
from agentmem.vector import Embedder, VectorIndex
from agentmem.working import WorkingMemory

from _common import fresh_settings


def settings_state() -> str:
    """The configured state directory, so the front is timed where it really lives."""
    from agentmem.config import Settings

    return Settings().state_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workload", default="data/workload.json")
    ap.add_argument("--lookups", type=int, default=50)
    args = ap.parse_args()
    workload = json.loads(Path(args.workload).read_text())
    embedder = None

    def run(namespace_settings, suffix: str, use_cache: bool) -> dict:
        nonlocal embedder
        embedder = embedder or Embedder(namespace_settings.embed_model)
        index = VectorIndex(embedder, tempfile.mkdtemp())
        # A new working memory per run, so a warm run starts with an empty
        # front and has to find its hits in the table. It is created under the
        # configured state directory, so the run uses the real storage tier.
        state_dir = Path(namespace_settings.state_dir)
        state_dir.mkdir(parents=True, exist_ok=True)
        run_dir = Path(tempfile.mkdtemp(prefix="bench-cache-", dir=state_dir))
        working = WorkingMemory(run_dir / "wm.db")
        try:
            agent = build_agent(namespace_settings, use_cache=use_cache, front=True, index=index, working=working)
            return run_workload(agent, workload, suffix, echo=False)
        finally:
            working.close()
            shutil.rmtree(run_dir, ignore_errors=True)

    off = fresh_settings("bench_cache_off")
    on = fresh_settings("bench_cache_on")
    runs = {
        "no cache": run(off, "", False),
        "cache, cold": run(on, "", True),
        "cache, warm": run(on, "-r2", True),
    }

    base = runs["no cache"]
    rows = []
    for name, r in runs.items():
        cache = r.get("cache", {})
        tokens = r["input_tokens"] + r["output_tokens"]
        rows.append({
            "run": name,
            "model_calls": r["calls"],
            "input_tokens": r["input_tokens"],
            "output_tokens": r["output_tokens"],
            "cost_usd": r["cost_usd"],
            "vs_no_cache": f"{(tokens / (base['input_tokens'] + base['output_tokens']) - 1) * 100:+.1f}% tokens",
            "cache_hits": cache.get("hits", "-"),
            "cache_misses": cache.get("misses", "-"),
            "wall_s": r["wall_seconds"],
        })
    print_table(f"Inference spend (backend: {base['backend']}, model: {base['model']})", rows)

    # What a hit costs: the table read, against the working-memory front.
    from agentmem.store import MemoryStore
    table = MemoryStore(on).catalog.load_table(f"{on.namespace}.{INFERENCE_CACHE}")
    keys = [r["cache_key"] for r in table.scan(selected_fields=("cache_key",)).to_arrow().to_pylist()]
    if not keys:
        print("\nThe agent made no cacheable calls, so there is no lookup to time.")
        write_result("cache_spend", {"runs": runs})
        return
    table_only = InferenceCache(table)
    fronted = InferenceCache(table, front=WorkingMemory(Path(settings_state()) / "cache-front-probe.db"))
    for key in keys:
        fronted.get(key)  # first touch reads the table and fills the front
    t_table = [timed(table_only.get, keys[i % len(keys)])[0] for i in range(args.lookups)]
    t_front = [timed(fronted.get, keys[i % len(keys)])[0] for i in range(args.lookups)]
    t_miss = [timed(table_only.get, f"{i:064x}")[0] for i in range(args.lookups)]
    lookup = {
        "hit, Iceberg table": summarize(t_table),
        "hit, working memory front": summarize(t_front),
        "miss, Iceberg table": summarize(t_miss),
    }
    print_table(f"Cache lookup latency ({len(keys)} cached entries)",
                [{"lookup": n, **{k: v for k, v in s.items() if k != "n"}} for n, s in lookup.items()])
    if base["backend"] == "sim":
        print("\nBackend is 'sim': token counts are estimates (characters / 4) and the model takes no time.")
    write_result("cache_spend", {"runs": runs, "lookup_latency": lookup, "cached_entries": len(keys)})


if __name__ == "__main__":
    main()
