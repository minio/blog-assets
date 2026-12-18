"""The vector index: kept only for recall by meaning.

It stores embeddings and pointers (event id, session id, timestamp), never the
text. The text stays in the Iceberg table, so the index is a disposable
accelerator: `rebuild()` recreates it from the table at any time.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from usearch.index import Index

INDEXED_ROLES = ("user", "assistant")


class Embedder:
    def __init__(self, model: str) -> None:
        from fastembed import TextEmbedding  # slow import, so done on first use

        self._model = TextEmbedding(model)
        self.ndim = len(self.embed(["dimension probe"])[0])

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(list(self._model.embed(texts)), dtype=np.float32)


class VectorIndex:
    def __init__(self, embedder: Embedder, state_dir: str) -> None:
        self.embedder = embedder
        self.dir = Path(state_dir) / "vector-index"
        self.index = Index(ndim=embedder.ndim, metric="cos", dtype="f32")
        self.pointers: list[dict] = []
        if (self.dir / "pointers.jsonl").exists():
            self.load()

    def __len__(self) -> int:
        return len(self.pointers)

    def add(self, events: list[dict]) -> int:
        events = [e for e in events if e["role"] in INDEXED_ROLES and e["content"].strip()]
        if not events:
            return 0
        vectors = self.embedder.embed([e["content"] for e in events])
        keys = np.arange(len(self.pointers), len(self.pointers) + len(events), dtype=np.uint64)
        self.index.add(keys, vectors)
        for e in events:
            self.pointers.append(
                {"event_id": e["event_id"], "session_id": e["session_id"], "ts": e["ts"].isoformat()}
            )
        return len(events)

    def search_vector(self, vector: np.ndarray, k: int) -> list[dict]:
        if not self.pointers:
            return []
        matches = self.index.search(vector, min(k, len(self.pointers)))
        return [
            {**self.pointers[int(key)], "score": round(1.0 - float(dist), 4)}
            for key, dist in zip(matches.keys, matches.distances)
        ]

    def search(self, query: str, k: int = 3) -> list[dict]:
        return self.search_vector(self.embedder.embed([query])[0], k)

    def save(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        # Write to a temporary name, then rename, so a crash mid-save leaves
        # the previous index in place.
        tmp = self.dir / "index.usearch.tmp"
        self.index.save(str(tmp))
        os.replace(tmp, self.dir / "index.usearch")
        tmp = self.dir / "pointers.jsonl.tmp"
        tmp.write_text("".join(json.dumps(p) + "\n" for p in self.pointers))
        os.replace(tmp, self.dir / "pointers.jsonl")

    def load(self) -> None:
        self.pointers = [
            json.loads(line) for line in (self.dir / "pointers.jsonl").read_text().splitlines() if line
        ]
        self.index = Index(ndim=self.embedder.ndim, metric="cos", dtype="f32")
        self.index.load(str(self.dir / "index.usearch"))

    def rebuild(self, events: list[dict], batch: int = 256) -> int:
        self.index = Index(ndim=self.embedder.ndim, metric="cos", dtype="f32")
        self.pointers = []
        events = sorted(events, key=lambda e: e["ts"])
        for i in range(0, len(events), batch):
            self.add(events[i : i + batch])
        self.save()
        return len(self.pointers)
