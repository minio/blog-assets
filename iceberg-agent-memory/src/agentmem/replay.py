"""Replay an agent run from Iceberg snapshots.

Every flush is a snapshot, and its summary lists the sessions in the batch.
Reading the tables "as of" each snapshot in order shows what the durable
memory held at each flush, without any replay log of our own. Within a flush,
the rows carry their own turn, step and timestamp, so the order of events is
exact even though several turns share one snapshot.
"""
from __future__ import annotations

import datetime as dt

from pyiceberg.expressions import EqualTo
from pyiceberg.table import Table

from .store import MemoryStore


def _session_snapshots(table: Table, session_id: str) -> list:
    table.refresh()
    return sorted(
        (
            s
            for s in table.snapshots()
            if s.summary
            and (
                s.summary.get("agent.session_id") == session_id
                or f",{session_id}," in (s.summary.get("agent.sessions") or "")
            )
        ),
        key=lambda s: s.timestamp_ms,
    )


def _rows_at(table: Table, snapshot_id: int, session_id: str) -> list[dict]:
    scan = table.scan(row_filter=EqualTo("session_id", session_id), snapshot_id=snapshot_id)
    return scan.to_arrow().to_pylist()


def replay(store: MemoryStore, session_id: str) -> list[dict]:
    """One entry per commit to the session, with the rows that commit added."""
    steps: list[dict] = []
    for kind, table, id_col in (("event", store.events, "event_id"), ("action", store.actions, "action_id")):
        seen: set[str] = set()
        for snap in _session_snapshots(table, session_id):
            rows = _rows_at(table, snap.snapshot_id, session_id)
            new = []
            for r in rows:  # a repeated flush can put the same id in one snapshot twice
                if r[id_col] not in seen:
                    seen.add(r[id_col])
                    new.append(r)
            new.sort(key=lambda r: (r["turn"], r.get("seq", r.get("step", 0))))
            if not new:
                continue
            steps.append(
                {
                    "kind": kind,
                    "snapshot_id": snap.snapshot_id,
                    "committed_at": dt.datetime.fromtimestamp(snap.timestamp_ms / 1000, dt.timezone.utc),
                    "turns": sorted({r["turn"] for r in new}),
                    "rows_visible": len(rows),
                    "added": new,
                }
            )
    steps.sort(key=lambda s: (s["committed_at"], s["kind"] == "event"))
    return steps


def format_replay(steps: list[dict]) -> str:
    lines = []
    for n, step in enumerate(steps, 1):
        lines.append(
            f"flush {n}  {step['committed_at']:%H:%M:%S.%f}  {step['kind']} snapshot {step['snapshot_id']}  "
            f"turns {step['turns']}  ({step['rows_visible']} rows visible)"
        )
        for row in step["added"]:
            if step["kind"] == "event":
                lines.append(f"    + turn {row['turn']} {row['role']:<9} {' '.join(row['content'].split())[:100]}")
            else:
                lines.append(
                    f"    + turn {row['turn']} tool      {row['tool']}({row['input'][:55]}) -> {row['status']}, "
                    f"{row['latency_ms']} ms"
                )
    return "\n".join(lines) if lines else "No snapshots found for that session (they may have expired)."
