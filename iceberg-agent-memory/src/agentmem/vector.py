"""The vector index: kept only for recall by meaning.

It stores embeddings and pointers (event id, session id, timestamp), never the
text. The text stays in the Iceberg table, so the index is a disposable
accelerator: `rebuild()` recreates it from the table at any time.
"""
from __future__ import annotations

import json
import os
import shutil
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
    """On disk, each save is a new generation directory holding the index and
    its pointers together. A one-line CURRENT file names the generation in
    use, and replacing that file is what publishes a save. A save that stops
    part way leaves CURRENT, and the complete pair it names, untouched."""

    def __init__(self, embedder: Embedder, state_dir: str, name: str = "vector-index", load: bool = True) -> None:
        self.embedder = embedder
        self.dir = Path(state_dir) / name
        self.index = Index(ndim=embedder.ndim, metric="cos", dtype="f32")
        self.pointers: list[dict] = []
        self._ids: set[str] = set()
        if load and (self.dir / "CURRENT").exists():
            self.load()

    def __len__(self) -> int:
        return len(self.pointers)

    def add(self, events: list[dict]) -> int:
        """Index events. An event id already in the index is skipped, so a
        repeated flush or a table with repeated rows adds each event once."""
        fresh: dict[str, dict] = {}
        for e in events:
            if e["role"] in INDEXED_ROLES and e["content"].strip() and e["event_id"] not in self._ids:
                fresh.setdefault(e["event_id"], e)
        events = list(fresh.values())
        if not events:
            return 0
        vectors = self.embedder.embed([e["content"] for e in events])
        keys = np.arange(len(self.pointers), len(self.pointers) + len(events), dtype=np.uint64)
        self.index.add(keys, vectors)
        for e in events:
            self._ids.add(e["event_id"])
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
        current = self.dir / "CURRENT"
        previous = current.read_text().strip() if current.exists() else ""
        generation = f"gen-{int(previous.split('-')[1]) + 1 if previous else 1:06d}"
        target = self.dir / generation
        shutil.rmtree(target, ignore_errors=True)  # left by a save that did not finish
        target.mkdir()
        self.index.save(str(target / "index.usearch"))
        (target / "pointers.jsonl").write_text("".join(json.dumps(p) + "\n" for p in self.pointers))
        tmp = self.dir / "CURRENT.tmp"
        tmp.write_text(generation + "\n")
        os.replace(tmp, current)  # the publish: readers now get the new pair
        for old in self.dir.glob("gen-*"):
            if old.name != generation:
                shutil.rmtree(old, ignore_errors=True)

    def load(self) -> None:
        source = self.dir / (self.dir / "CURRENT").read_text().strip()
        self.pointers = [json.loads(line) for line in (source / "pointers.jsonl").read_text().splitlines() if line]
        self._ids = {p["event_id"] for p in self.pointers}
        self.index = Index(ndim=self.embedder.ndim, metric="cos", dtype="f32")
        self.index.load(str(source / "index.usearch"))

    def rebuild(self, events: list[dict], batch: int = 256) -> int:
        self.index = Index(ndim=self.embedder.ndim, metric="cos", dtype="f32")
        self.pointers = []
        self._ids = set()
        events = sorted(events, key=lambda e: e["ts"])
        for i in range(0, len(events), batch):
            self.add(events[i : i + batch])  # skips event ids it has already indexed
        self.save()
        return len(self.pointers)
