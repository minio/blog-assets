"""Tests against a running AIStor (./scripts/run.sh test). Skipped without one."""
import dataclasses
import datetime as dt
import uuid

import pytest

from agentmem.catalog import INFERENCE_CACHE, TABLES, open_catalog
from agentmem.config import Settings


@pytest.fixture()
def settings():
    settings = dataclasses.replace(Settings(), namespace=f"test_{uuid.uuid4().hex[:8]}", llm_backend="sim")
    try:
        catalog = open_catalog(settings)
        catalog.list_namespaces()
    except Exception as exc:
        pytest.skip(f"AIStor is not reachable: {type(exc).__name__}")
    yield settings
    for name in TABLES:
        try:
            catalog.drop_table(f"{settings.namespace}.{name}")
        except Exception:
            pass
    try:
        catalog.drop_namespace(settings.namespace)
    except Exception:
        pass


def test_recall_by_key_and_window(settings):
    from agentmem.store import MemoryStore, now

    store = MemoryStore(settings)
    old = now() - dt.timedelta(days=3)
    store.add_event("a", 0, "user", "old question", ts=old)
    store.add_event("a", 1, "user", "new question")
    store.add_event("b", 0, "user", "other session")
    store.flush({"session_id": "a", "turn": 1})

    assert [r["content"] for r in store.recall_session("a")] == ["old question", "new question"]
    recent = store.recall_window(now() - dt.timedelta(hours=1), now())
    assert sorted(r["content"] for r in recent) == ["new question", "other session"]


def test_fetch_events_resolves_pointers_in_order(settings):
    from agentmem.store import MemoryStore

    store = MemoryStore(settings)
    rows = [store.add_event("a", i, "user", f"message {i}") for i in range(5)]
    store.flush()
    pointers = [{"event_id": rows[i]["event_id"], "ts": rows[i]["ts"].isoformat()} for i in (3, 0)]
    assert [r["content"] for r in store.fetch_events(pointers)] == ["message 3", "message 0"]


def test_replay_shows_what_each_commit_added(settings):
    from agentmem.replay import replay
    from agentmem.store import MemoryStore

    store = MemoryStore(settings)
    for turn in range(3):
        store.add_event("a", turn, "user", f"q{turn}")
        store.add_event("a", turn, "assistant", f"a{turn}")
        store.flush({"session_id": "a", "turn": turn})
    steps = [s for s in replay(store, "a") if s["kind"] == "event"]
    assert [s["turns"] for s in steps] == [[0], [1], [2]]
    assert [s["rows_visible"] for s in steps] == [2, 4, 6]
    assert [r["content"] for r in steps[1]["added"]] == ["q1", "a1"]


def test_cache_hit_survives_a_new_process_state(settings):
    from agentmem.cache import CachedLLM, InferenceCache
    from agentmem.llm import SimLLM
    from agentmem.store import MemoryStore

    table = MemoryStore(settings).catalog.load_table(f"{settings.namespace}.{INFERENCE_CACHE}")
    first = CachedLLM(SimLLM("m"), InferenceCache(table))
    answer = first.complete("test", "sys", "Summarize.\n\nOne. Two. Three. Four.")
    first.cache.flush()

    second = CachedLLM(SimLLM("m"), InferenceCache(table))  # nothing in memory
    assert second.complete("test", "sys", "Summarize.\n\nOne. Two. Three. Four.") == answer
    assert second.usage.calls == 0 and second.cache.stats.hits == 1


def test_compaction_keeps_rows_and_cuts_files(settings):
    from agentmem.maintenance import compact, expire_snapshots, file_stats
    from agentmem.store import MemoryStore

    store = MemoryStore(settings)
    for i in range(10):
        store.add_event("a", i, "user", f"message {i}")
        store.flush()
    assert file_stats(store.events)["data_files"] == 10
    compact(store.events)
    expire_snapshots(store.events, keep_last=1)
    after = file_stats(store.events)
    assert (after["data_files"], after["rows"], after["snapshots"]) == (1, 10, 1)
    assert len(store.recall_session("a")) == 10


def _agent(settings, tmp_path, name="wm", **kwargs):
    from agentmem.cli import build_agent
    from agentmem.vector import Embedder, VectorIndex
    from agentmem.working import WorkingMemory

    index = VectorIndex(Embedder(settings.embed_model), str(tmp_path / f"{name}-index"))
    return build_agent(settings, index=index, working=WorkingMemory(tmp_path / f"{name}.db"), **kwargs)


def test_turn_lands_in_working_memory_then_flush_moves_it_to_iceberg(settings, tmp_path):
    agent = _agent(settings, tmp_path, flush_events=100)
    agent.handle("s1", 0, "Node storage-7 is alerting for disk pressure. What do I check first?")

    assert [r["role"] for r in agent.working.recent("s1", 10)] == ["user", "assistant"]
    assert agent.store.recall_session("s1") == []  # nothing committed yet
    assert agent.flush() == 4  # 2 events + 2 tool calls, in one commit per table
    assert [r["role"] for r in agent.store.recall_session("s1")] == ["user", "assistant"]
    assert [a["tool"] for a in agent.store.actions_for("s1")] == ["search_memory", "summarize_runbook"]
    assert agent.working.pending_count() == 0
    assert agent.store.stats.commits == 2


def test_flush_threshold_batches_turns_into_one_commit(settings, tmp_path):
    from agentmem.maintenance import file_stats
    from agentmem.replay import replay

    # Each turn writes 3 rows here: the question, one tool call, the answer.
    agent = _agent(settings, tmp_path, flush_events=9, use_cache=False)
    for turn in range(3):
        assert agent.working.pending_count() == 3 * turn
        agent.handle("s1", turn, f"question {turn}")
    assert agent.working.pending_count() == 0  # the third turn crossed the threshold
    assert file_stats(agent.store.events)["snapshots"] == 1
    steps = [s for s in replay(agent.store, "s1") if s["kind"] == "event"]
    assert [s["turns"] for s in steps] == [[0, 1, 2]]


def test_a_flush_repeated_after_a_crash_does_not_duplicate_recall(settings, tmp_path):
    agent = _agent(settings, tmp_path, flush_events=100, use_cache=False)
    agent.handle("s1", 0, "question")
    _, events, actions = agent.working.pending()
    agent.store.append_rows(events, actions)  # committed, but never marked as flushed
    agent.flush()  # the retry commits the same rows again
    assert len(agent.store.recall_session("s1")) == 2


def test_new_working_memory_reads_the_session_back_from_iceberg(settings, tmp_path):
    first = _agent(settings, tmp_path, "first", use_cache=False)
    first.handle("s1", 0, "Node storage-7 is alerting for disk pressure.")
    first.flush()

    second = _agent(settings, tmp_path, "second", use_cache=False)  # empty working memory
    assert second.working.recent("s1", 10) == []
    second.handle("s1", 1, "And what next?")
    # The restored turn is kept next to the new one, so the turn after this
    # still sees it. It is not queued again.
    assert [r["turn"] for r in second.working.recent("s1", 10)] == [0, 0, 1, 1]
    assert second.working.pending_count() == 3  # only the new turn: question, tool call, answer
    second.handle("s1", 2, "Anything else?")
    assert [r["turn"] for r in second.working.recent("s1", 10)] == [0, 0, 1, 1, 2, 2]
    second.flush()
    assert [r["turn"] for r in second.store.recall_session("s1")] == [0, 0, 1, 1, 2, 2]


def test_second_session_recalls_the_first_by_meaning_after_a_flush(settings, tmp_path):
    agent = _agent(settings, tmp_path)
    agent.handle("s1", 0, "Node storage-7 is alerting for disk pressure. What do I check first?")
    agent.flush()
    agent.handle("s2", 0, "Have we seen disk pressure recently?")
    agent.flush()
    assert "storage-7" in agent.store.actions_for("s2")[0]["output"]


def test_cached_result_reaches_the_table_from_a_later_process(settings, tmp_path):
    from agentmem.cache import InferenceCache
    from agentmem.working import WorkingMemory

    first = _agent(settings, tmp_path, flush_events=100)
    first.handle("s1", 0, "Walk me through the failed deploy steps.")  # computes a runbook summary
    first.working.close()  # the process exits without flushing

    second = _agent(settings, tmp_path, flush_events=100)  # same working memory file
    second.flush()
    table_only = InferenceCache(second.llm.cache.table)
    assert table_only.table.scan().to_arrow().num_rows == 1
    assert second.working.cache_pending() == []


def test_cache_rows_stay_queued_when_the_append_fails(settings, tmp_path, monkeypatch):
    from agentmem.cache import InferenceCache
    from agentmem.llm import Usage
    from agentmem.store import MemoryStore

    table = MemoryStore(settings).catalog.load_table(f"{settings.namespace}.inference_cache")
    cache = InferenceCache(table)  # no fast store in front

    def fail(*args, **kwargs):
        raise RuntimeError("commit rejected")

    cache.put("k", "m", "test", "response", Usage(1, 10, 5))
    monkeypatch.setattr(type(table), "append", fail)
    try:
        cache.flush()
    except RuntimeError:
        pass
    monkeypatch.undo()
    assert cache.flush() == 1  # the retry still has the row
    assert cache.flush() == 0


def test_index_work_is_retried_when_it_fails_after_the_commit(settings, tmp_path, monkeypatch):
    agent = _agent(settings, tmp_path, flush_events=100, use_cache=False)
    agent.handle("s1", 0, "Node storage-7 is alerting for disk pressure.")

    def fail():
        raise OSError("index volume is full")

    monkeypatch.setattr(agent.index, "save", fail)
    try:
        agent.flush()
    except OSError:
        pass
    monkeypatch.undo()
    assert agent.working.pending_count() > 0  # the batch is still waiting
    agent.flush()
    assert agent.working.pending_count() == 0
    assert len(agent.index) == 2 and len(agent.store.recall_session("s1")) == 2  # indexed and recalled once each


def test_replay_shows_a_repeated_row_once(settings):
    from agentmem.replay import replay
    from agentmem.store import MemoryStore, make_event

    store = MemoryStore(settings)
    row = make_event("agent-0", "a", 0, 0, "user", "question")
    store.append_rows([row, row], [])  # both copies land in the same snapshot
    steps = [s for s in replay(store, "a") if s["kind"] == "event"]
    assert [len(s["added"]) for s in steps] == [1]


def test_vector_index_is_separate_per_namespace(settings):
    import dataclasses

    other = dataclasses.replace(settings, namespace=settings.namespace + "_b")
    assert settings.index_name != other.index_name
