"""Inference cache in an Iceberg table.

Single-shot model calls are keyed by a hash of the exact request. A repeat of
the same request is answered from the table instead of the model.

The table is the durable, shared copy. The working memory can sit in front of
it: after the first lookup of a key, repeats are answered from the fast store
and skip the table read. The cache-spend benchmark measures both, because a
table lookup costs milliseconds and that is the line this project is finding.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass

import pyarrow as pa
from pyiceberg.expressions import EqualTo
from pyiceberg.table import Table

from .catalog import INFERENCE_CACHE, arrow_schema
from .llm import Usage
from .store import now


@dataclass
class CacheStats:
    hits: int = 0
    front_hits: int = 0
    misses: int = 0
    lookup_seconds: float = 0.0
    saved_input_tokens: int = 0
    saved_output_tokens: int = 0


def cache_key(backend: str, model: str, system: str, prompt: str, max_tokens: int) -> str:
    """Hash of the exact request. The backend is part of it, so a result from
    one backend is never served for another that shares a model name."""
    payload = json.dumps([backend, model, system, prompt, max_tokens], ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


class InferenceCache:
    def __init__(self, table: Table, front=None) -> None:
        self.table = table
        self.front = front  # a WorkingMemory, or None to read the table every time
        self._pending: list[dict] = []
        self.stats = CacheStats()

    def get(self, key: str) -> dict | None:
        started = time.perf_counter()
        try:
            if self.front is not None:
                row = self.front.cache_get(key)
                if row is not None:
                    self.stats.front_hits += 1
                    return row
            for row in self._pending:
                if row["cache_key"] == key:
                    return row
            self.table.refresh()
            rows = self.table.scan(row_filter=EqualTo("cache_key", key), limit=1).to_arrow().to_pylist()
            if rows and self.front is not None:
                self.front.cache_put(key, rows[0])
            return rows[0] if rows else None
        finally:
            self.stats.lookup_seconds += time.perf_counter() - started

    def put(self, key: str, model: str, purpose: str, response: str, usage: Usage) -> None:
        row = {
            "cache_key": key,
            "model": model,
            "created_at": now(),
            "purpose": purpose,
            "response": response,
            "input_tokens": usage.input_tokens + usage.cache_read_tokens + usage.cache_write_tokens,
            "output_tokens": usage.output_tokens,
        }
        if self.front is not None:
            # The front keeps the row marked as waiting, so a later process
            # can still write it to the table if this one exits first.
            self.front.cache_put(key, row, pending=True)
        else:
            self._pending.append(row)

    def flush(self) -> int:
        """Write waiting rows to the table. They stay queued if the append fails."""
        rows = self.front.cache_pending() if self.front is not None else list(self._pending)
        if not rows:
            return 0
        self.table.append(pa.Table.from_pylist(rows, schema=arrow_schema(INFERENCE_CACHE)))
        if self.front is not None:
            self.front.cache_mark_written([r["cache_key"] for r in rows])
        else:
            del self._pending[: len(rows)]
        return len(rows)


class CachedLLM:
    """Wraps a model backend. `complete()` goes through the cache when one is set."""

    def __init__(self, llm, cache: InferenceCache | None) -> None:
        self.llm = llm
        self.cache = cache
        self.model = llm.model
        self.usage = Usage()

    def complete(self, purpose: str, system: str, prompt: str, max_tokens: int = 2000) -> str:
        key = cache_key(self.llm.name, self.model, system, prompt, max_tokens)
        if self.cache is not None:
            row = self.cache.get(key)
            if row is not None:
                self.cache.stats.hits += 1
                self.cache.stats.saved_input_tokens += row["input_tokens"]
                self.cache.stats.saved_output_tokens += row["output_tokens"]
                return row["response"]
            self.cache.stats.misses += 1
        text, usage = self.llm.complete(system, prompt, max_tokens)
        self.usage.add(usage)
        if self.cache is not None:
            self.cache.put(key, self.model, purpose, text, usage)
        return text

    def agent_turn(self, system: str, messages: list, tools: list):
        reply = self.llm.agent_turn(system, messages, tools)
        self.usage.add(reply.usage)
        return reply
