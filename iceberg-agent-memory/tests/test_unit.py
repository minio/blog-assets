"""Tests that need no AIStor: cache keys, the sim backend, the vector index."""
import datetime as dt

import numpy as np

from agentmem.cache import cache_key
from agentmem.llm import OllamaLLM, SimLLM, Usage
from agentmem.vector import VectorIndex


class FakeEmbedder:
    """Maps a text to a one-hot vector by its first word."""

    ndim = 8
    words = ["disk", "deploy", "cert", "lag", "oom", "a", "b", "c"]

    def embed(self, texts):
        out = np.zeros((len(texts), self.ndim), dtype=np.float32)
        for i, text in enumerate(texts):
            out[i, self.words.index(text.split()[0])] = 1.0
        return out


def event(i, content, role="user"):
    return {"event_id": f"e{i}", "session_id": "s", "role": role, "content": content,
            "ts": dt.datetime(2026, 12, 1, tzinfo=dt.timezone.utc) + dt.timedelta(minutes=i)}


def test_cache_key_is_stable_and_request_specific():
    a = cache_key("m", "sys", "prompt", 100)
    assert a == cache_key("m", "sys", "prompt", 100)
    assert len({a, cache_key("m2", "sys", "prompt", 100), cache_key("m", "sys", "prompt!", 100),
                cache_key("m", "sys", "prompt", 101)}) == 4


def test_usage_cost_uses_list_prices():
    usage = Usage(calls=1, input_tokens=1_000_000, output_tokens=1_000_000)
    assert usage.cost_usd("claude-opus-5-5") == 24.0
    assert usage.cost_usd("unknown-model") is None


def test_sim_backend_is_deterministic_and_plans_tools():
    tools = [{"name": "summarize_runbook",
              "input_schema": {"properties": {"name": {"enum": ["disk-pressure", "failed-deploy"]}}}}]
    messages = [{"role": "user", "content": "Walk me through the failed deploy steps."}]
    first = SimLLM("m").agent_turn("sys", messages, tools)
    second = SimLLM("m").agent_turn("sys", messages, tools)
    assert [c.name for c in first.tool_calls] == ["search_memory", "summarize_runbook"]
    assert first.tool_calls[1].input == {"name": "failed-deploy"}
    assert first.content == second.content and first.usage == second.usage


def test_vector_index_stores_pointers_not_text(tmp_path):
    index = VectorIndex(FakeEmbedder(), str(tmp_path))
    added = index.add([event(0, "disk is full"), event(1, "deploy stalled"),
                       event(2, "disk tool output", role="tool")])
    assert added == 2  # tool output is not indexed
    hit = index.search("disk pressure again", k=1)[0]
    assert hit["event_id"] == "e0" and "content" not in hit


def test_vector_index_survives_save_and_load(tmp_path):
    index = VectorIndex(FakeEmbedder(), str(tmp_path))
    index.add([event(0, "cert expires"), event(1, "lag is growing")])
    index.save()
    reloaded = VectorIndex(FakeEmbedder(), str(tmp_path))
    assert len(reloaded) == 2
    assert reloaded.search("lag", k=1)[0]["event_id"] == "e1"


def test_ollama_conversation_translation():
    reply = {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "search_memory", "arguments": {"query": "disk"}}}]}
    messages = [
        {"role": "user", "content": "earlier question"},
        {"role": "assistant", "content": "earlier answer"},
        {"role": "user", "content": "disk pressure again?"},
        {"role": "assistant", "content": [{"type": "ollama_message", "message": reply}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "search_memory#0", "content": "found it", "is_error": False}]},
    ]
    out = OllamaLLM.to_ollama_messages("sys", messages)
    assert [m["role"] for m in out] == ["system", "user", "assistant", "user", "assistant", "tool"]
    assert out[4] is reply
    assert out[5] == {"role": "tool", "tool_name": "search_memory", "content": "found it"}


def test_working_memory_queue_and_pruning(tmp_path):
    from agentmem.working import WorkingMemory

    wm = WorkingMemory(tmp_path / "wm.db")
    for i in range(6):
        wm.append("event", event(i, f"message {i}"))
    assert [r["content"] for r in wm.recent("s", 2)] == ["message 4", "message 5"]
    through, events, actions = wm.pending()
    assert (len(events), actions) == (6, [])
    assert events[0]["ts"] == event(0, "")["ts"]  # timestamps survive the round trip
    wm.mark_flushed(through, keep_per_session=3)
    assert wm.pending_count() == 0
    assert [r["content"] for r in wm.recent("s", 10)] == ["message 3", "message 4", "message 5"]


def test_working_memory_survives_reopen(tmp_path):
    from agentmem.working import WorkingMemory

    wm = WorkingMemory(tmp_path / "wm.db")
    wm.append("event", event(0, "kept"))
    wm.cache_put("k", {"response": "cached", "input_tokens": 1})
    wm.close()
    again = WorkingMemory(tmp_path / "wm.db")
    assert again.pending_count() == 1 and again.cache_get("k")["response"] == "cached"
