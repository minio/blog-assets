"""agentmem command line."""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import sys
import time
from pathlib import Path

from .config import Settings


def _store(settings: Settings, agent_id: str = "agent-0"):
    from .store import MemoryStore

    return MemoryStore(settings, agent_id=agent_id)


def _index(settings: Settings, load: bool = True):
    """The namespace's vector index. `load=False` starts empty, for a rebuild."""
    from .vector import Embedder, VectorIndex

    return VectorIndex(Embedder(settings.embed_model), settings.state_dir, settings.index_name, load=load)


def build_agent(settings: Settings, use_cache: bool = True, front: bool = True, flush_events: int | None = None,
                agent_id: str = "agent-0", runbooks_dir: str = "data/runbooks", index=None, working=None):
    from .agent import Agent, load_runbooks
    from .cache import CachedLLM, InferenceCache
    from .catalog import INFERENCE_CACHE
    from .llm import make_llm
    from .working import WorkingMemory

    store = _store(settings, agent_id)
    if working is None:
        working = WorkingMemory(settings.working_path)
    cache = None
    if use_cache:
        cache = InferenceCache(store.catalog.load_table(f"{settings.namespace}.{INFERENCE_CACHE}"),
                               front=working if front else None)
    llm = CachedLLM(make_llm(settings.llm_backend, settings.model), cache)
    if index is None:
        index = _index(settings)
    return Agent(store, working, index, llm, load_runbooks(runbooks_dir),
                 settings.flush_events if flush_events is None else flush_events)


def run_workload(agent, workload: dict, session_suffix: str = "", echo: bool = True) -> dict:
    started = time.perf_counter()
    turns = 0
    for session in workload["sessions"]:
        sid = session["session_id"] + session_suffix
        for turn, text in enumerate(session["turns"]):
            answer = agent.handle(sid, turn, text)
            turns += 1
            if echo:
                print(f"\n[{sid} turn {turn}] user: {text}\n  agent: {' '.join(answer.split())[:300]}")
    agent.flush()  # whatever is still waiting in the working memory
    llm, cache = agent.llm, agent.llm.cache
    report = {
        "backend": llm.llm.name,
        "model": llm.llm.model,
        "turns": turns,
        "wall_seconds": round(time.perf_counter() - started, 2),
        "flushes": agent.flushes,
        "commits": agent.store.stats.commits,
        "commit_seconds": round(agent.store.stats.seconds, 3),
        **llm.usage.as_dict(llm.llm.model),
    }
    if cache is not None:
        report["cache"] = dataclasses.asdict(cache.stats)
        report["cache"]["lookup_seconds"] = round(cache.stats.lookup_seconds, 4)
    return report


def cmd_init(args, settings):
    _store(settings)
    print(f"Tables ready in warehouse {settings.warehouse}, namespace {settings.namespace}:")
    for name, table in _tables(settings).items():
        print(f"  {settings.namespace}.{name}  {table.location()}")


def cmd_run(args, settings):
    agent = build_agent(settings, use_cache=not args.no_cache, flush_events=args.flush_events,
                        agent_id=args.agent_id)
    report = run_workload(agent, json.loads(Path(args.workload).read_text()), args.session_suffix)
    print("\n" + json.dumps(report, indent=2))
    if report["backend"] == "sim":
        print("\nBackend is 'sim': answers are canned and token counts are estimates. "
              "Set AGENTMEM_LLM=anthropic for real inference.")


def cmd_ask(args, settings):
    agent = build_agent(settings)
    seen = agent.working.recent(args.session, 1) or agent.store.recall_session(args.session)
    turn = 1 + max((r["turn"] for r in seen), default=-1)
    print(agent.handle(args.session, turn, args.text))
    if args.flush:
        agent.flush()


def _print_events(rows):
    for r in rows:
        print(f"{r['ts']:%Y-%m-%d %H:%M:%S}  {r['session_id']:<14} turn {r['turn']} {r['role']:<9} "
              f"{' '.join(r['content'].split())[:120]}")
    print(f"({len(rows)} rows)")


def cmd_recall(args, settings):
    store = _store(settings)
    started = time.perf_counter()
    if args.pattern == "working":
        from .working import WorkingMemory

        working = WorkingMemory(settings.working_path)
        started = time.perf_counter()
        rows = working.recent(args.value, 50)
    elif args.pattern == "key":
        rows = store.recall_session(args.value)
    elif args.pattern == "window":
        end = dt.datetime.now(dt.timezone.utc)
        rows = store.recall_window(end - dt.timedelta(minutes=float(args.value)), end)
    else:
        index = _index(settings)
        started = time.perf_counter()  # exclude loading the embedding model
        rows = store.fetch_events(index.search(args.value, args.k))
    elapsed = (time.perf_counter() - started) * 1000
    _print_events(rows)
    print(f"{elapsed:.2f} ms")


def cmd_flush(args, settings):
    agent = build_agent(settings)
    print(f"Flushed {agent.flush()} rows from the working memory to Iceberg.")


def cmd_replay(args, settings):
    from .replay import format_replay, replay

    print(format_replay(replay(_store(settings), args.session)))


def _tables(settings, names=None):
    from .catalog import TABLES

    store = _store(settings)
    return {n: store.catalog.load_table(f"{settings.namespace}.{n}") for n in (names or TABLES)}


def cmd_stats(args, settings):
    from .benchutil import print_table
    from .maintenance import file_stats

    print_table("Table health", [{"table": n, **file_stats(t)} for n, t in _tables(settings).items()])
    if Path(settings.working_path).exists():
        from .working import WorkingMemory

        print(f"\nWorking memory {settings.working_path}: "
              f"{WorkingMemory(settings.working_path).pending_count()} rows waiting for a flush")


def cmd_compact(args, settings):
    from .maintenance import compact, expire_snapshots, file_stats

    for name, table in _tables(settings, args.tables or None).items():
        before = file_stats(table)
        if before["data_files"] == 0:
            continue
        result = compact(table)
        expired = expire_snapshots(table, args.keep_snapshots) if args.keep_snapshots is not None else 0
        after = file_stats(table)
        print(f"{name}: files {before['data_files']} -> {after['data_files']}, "
              f"snapshots {before['snapshots']} -> {after['snapshots']} ({expired} expired), "
              f"{result['seconds']} s")


def cmd_index(args, settings):
    # Start empty: a damaged index on disk must not stop the command that repairs it.
    store, index = _store(settings), _index(settings, load=False)
    store.events.refresh()
    count = index.rebuild(store.events.scan().to_arrow().to_pylist())
    print(f"Rebuilt the vector index from the table: {count} vectors in {index.dir}")


def cmd_sql(args, settings):
    from .sql import connect

    con = connect(settings)
    con.sql(args.query).show(max_rows=50, max_width=160)


def cmd_reset(args, settings):
    import shutil

    from .catalog import TABLES, open_catalog

    catalog = open_catalog(settings)
    for name in TABLES:
        try:
            catalog.drop_table(f"{settings.namespace}.{name}")
            print(f"dropped {settings.namespace}.{name}")
        except Exception as exc:
            print(f"skip {name}: {type(exc).__name__}")
    shutil.rmtree(Path(settings.state_dir) / settings.index_name, ignore_errors=True)
    for path in Path(settings.state_dir).glob(f"working-memory-{settings.namespace}.db*"):
        path.unlink()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="agentmem", description=__doc__)
    parser.add_argument("--namespace", help="Iceberg namespace (default: memory)")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init", help="create the memory tables").set_defaults(fn=cmd_init)

    p = sub.add_parser("run", help="run the sample workload through the agent")
    p.add_argument("--workload", default="data/workload.json")
    p.add_argument("--no-cache", action="store_true", help="do not use the inference cache")
    p.add_argument("--flush-events", type=int,
                   help="flush to Iceberg when this many rows are waiting (default 10; 1 commits every row)")
    p.add_argument("--agent-id", default="agent-0")
    p.add_argument("--session-suffix", default="", help="appended to session ids, to run the workload again")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("ask", help="send one message in a session")
    p.add_argument("session")
    p.add_argument("text")
    p.add_argument("--flush", action="store_true", help="flush to Iceberg after the turn")
    p.set_defaults(fn=cmd_ask)

    sub.add_parser("flush", help="move waiting rows from the working memory to Iceberg").set_defaults(fn=cmd_flush)

    p = sub.add_parser("recall", help="read memory: working (fast store), or Iceberg by key, window or similarity")
    p.add_argument("pattern", choices=("working", "key", "window", "similar"))
    p.add_argument("value", help="session id, minutes back, or query text")
    p.add_argument("-k", type=int, default=3)
    p.set_defaults(fn=cmd_recall)

    p = sub.add_parser("replay", help="replay a session step by step from snapshots")
    p.add_argument("session")
    p.set_defaults(fn=cmd_replay)

    sub.add_parser("stats", help="files, rows and snapshots per table").set_defaults(fn=cmd_stats)

    p = sub.add_parser("compact", help="rewrite small files (pause writers first)")
    p.add_argument("tables", nargs="*")
    p.add_argument("--keep-snapshots", type=int, help="also expire all but the newest N snapshots")
    p.set_defaults(fn=cmd_compact)

    p = sub.add_parser("index", help="rebuild the vector index from the table")
    p.add_argument("action", choices=("rebuild",))
    p.set_defaults(fn=cmd_index)

    p = sub.add_parser("sql", help="query the memory tables with DuckDB (catalog alias: mem)")
    p.add_argument("query")
    p.set_defaults(fn=cmd_sql)

    sub.add_parser("reset", help="drop the memory tables and the vector index").set_defaults(fn=cmd_reset)

    args = parser.parse_args(argv)
    settings = Settings()
    if args.namespace:
        settings = dataclasses.replace(settings, namespace=args.namespace)
    args.fn(args, settings)
    return 0


if __name__ == "__main__":
    sys.exit(main())
