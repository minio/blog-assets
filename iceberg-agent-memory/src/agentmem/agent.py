"""The agent: an on-call assistant with two tiers of memory.

    working memory (fast store)   what it reads and writes during a turn
    Iceberg tables (behind)       everything, flushed in batches

A turn reads the session's recent events from the working memory and writes
its own events and tool calls there. When enough rows have built up, one
flush commits them to Iceberg and adds them to the vector index. Recall across
sessions (by meaning, or by time window) reads the Iceberg tier.
"""
from __future__ import annotations

import datetime as dt
import time
from pathlib import Path

from .cache import CachedLLM
from .store import MemoryStore, make_action, make_event, now
from .vector import VectorIndex
from .working import WorkingMemory

SYSTEM = (
    "You are an on-call assistant for a storage platform team. Answer the engineer's "
    "question in a few short sentences. Use search_memory to check whether the team has "
    "handled something similar before, and summarize_runbook when a runbook applies. "
    "Say so plainly when memory has nothing relevant."
)
SUMMARY_SYSTEM = "You write short, exact summaries of operations runbooks for on-call engineers."
MAX_MODEL_CALLS = 6
HISTORY_EVENTS = 12


def load_runbooks(directory: str | Path) -> dict[str, str]:
    return {p.stem: p.read_text() for p in sorted(Path(directory).glob("*.md"))}


class Agent:
    def __init__(
        self,
        store: MemoryStore,
        working: WorkingMemory,
        index: VectorIndex,
        llm: CachedLLM,
        runbooks: dict[str, str],
        flush_events: int = 10,
    ) -> None:
        self.store = store
        self.working = working
        self.index = index
        self.llm = llm
        self.runbooks = runbooks
        # Flush to Iceberg once this many rows are waiting. 1 commits every
        # row as it happens, which is the pattern the benchmarks warn about.
        self.flush_events = flush_events
        self.flushes = 0
        self.tools = [
            {
                "name": "search_memory",
                "description": "Find past messages from any session that are similar in meaning to the query.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "k": {"type": "integer", "description": "How many results, 1 to 5."},
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "recent_activity",
                "description": "List messages from all sessions in the last N minutes.",
                "input_schema": {
                    "type": "object",
                    "properties": {"minutes": {"type": "integer"}},
                    "required": ["minutes"],
                },
            },
            {
                "name": "summarize_runbook",
                "description": "Return a short summary of one runbook.",
                "input_schema": {
                    "type": "object",
                    "properties": {"name": {"type": "string", "enum": sorted(runbooks)}},
                    "required": ["name"],
                },
            },
        ]

    # ---- tools ------------------------------------------------------------

    def _search_memory(self, query: str, k: int = 3) -> str:
        pointers = self.index.search(query, max(1, min(int(k), 5)))
        rows = self.store.fetch_events(pointers)
        if not rows:
            return "No similar past messages."
        return "\n".join(f"[{r['session_id']} turn {r['turn']} {r['role']}] {r['content']}" for r in rows)

    def _recent_activity(self, minutes: int) -> str:
        end = now()
        start = end - dt.timedelta(minutes=int(minutes))
        # Iceberg has what was flushed, the working memory has what was not.
        rows = self.store.recall_window(start, end) + self.working.unflushed_events_since(start)
        rows = sorted({r["event_id"]: r for r in rows}.values(), key=lambda r: r["ts"])
        rows = [r for r in rows if r["role"] in ("user", "assistant")][-10:]
        if not rows:
            return "No activity in that window."
        return "\n".join(f"[{r['session_id']} {r['role']}] {r['content'][:200]}" for r in rows)

    def _summarize_runbook(self, name: str) -> str:
        if name not in self.runbooks:
            return f"No runbook named {name}."
        prompt = f"Summarize this runbook in three sentences.\n\n{self.runbooks[name]}"
        return self.llm.complete("runbook-summary", SUMMARY_SYSTEM, prompt, max_tokens=600)

    def _run_tool(self, name: str, tool_input: dict) -> tuple[str, str]:
        handlers = {
            "search_memory": self._search_memory,
            "recent_activity": self._recent_activity,
            "summarize_runbook": self._summarize_runbook,
        }
        try:
            return handlers[name](**tool_input), "ok"
        except Exception as exc:  # the model sees the failure and can adjust
            return f"{type(exc).__name__}: {exc}", "error"

    # ---- one turn ---------------------------------------------------------

    def flush(self) -> int:
        """Move everything waiting in the working memory to Iceberg. One commit per table."""
        if self.llm.cache is not None:
            self.llm.cache.flush()  # cached results can be waiting even when no rows are
        through, events, actions = self.working.pending()
        if not events and not actions:
            return 0
        self.store.append_rows(events, actions)
        self.index.add(events)
        self.index.save()
        # The rows are marked last. If anything above fails, or the process
        # dies before this line, the next flush does the batch again: recall
        # drops repeated rows by id, and the index skips ids it already has.
        self.working.mark_flushed(through)
        self.flushes += 1
        return len(events) + len(actions)

    def _maybe_flush(self) -> None:
        if self.working.pending_count() >= self.flush_events:
            self.flush()

    def _record_event(self, session_id: str, turn: int, seq: int, role: str, content: str) -> None:
        self.working.append("event", make_event(self.store.agent_id, session_id, turn, seq, role, content))
        if self.flush_events == 1:
            self.flush()

    def handle(self, session_id: str, turn: int, user_text: str) -> str:
        history = self.working.recent(session_id, HISTORY_EVENTS)
        if not history:  # a session this working memory has not seen: read it back from Iceberg
            history = self.store.recall_session(session_id, limit=HISTORY_EVENTS)
            self.working.restore(history)  # and keep it, so the next turn still has it
        messages = [
            {"role": r["role"], "content": r["content"]} for r in history if r["role"] in ("user", "assistant")
        ]
        messages.append({"role": "user", "content": user_text})
        self._record_event(session_id, turn, 0, "user", user_text)

        answer, step = "", 0
        for _ in range(MAX_MODEL_CALLS):
            reply = self.llm.agent_turn(SYSTEM, messages, self.tools)
            messages.append({"role": "assistant", "content": reply.content})
            if not reply.tool_calls:
                answer = reply.text
                break
            results = []
            for call in reply.tool_calls:
                started = time.perf_counter()
                output, status = self._run_tool(call.name, call.input)
                latency_ms = int((time.perf_counter() - started) * 1000)
                self.working.append(
                    "action",
                    make_action(self.store.agent_id, session_id, turn, step, call.name, call.input, output,
                                status, latency_ms),
                )
                if self.flush_events == 1:
                    self.flush()
                step += 1
                results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": call.id,
                        "content": output,
                        "is_error": status == "error",
                    }
                )
            messages.append({"role": "user", "content": results})
        else:
            answer = "I could not finish this request within the step limit."

        answer = answer.strip() or "(no answer)"
        self._record_event(session_id, turn, 1, "assistant", answer)
        self._maybe_flush()
        return answer
