"""Write and recall agent memory in Iceberg tables: the tier behind.

The agent does not write here directly. It writes to the working memory
(working.py), and a flush moves a batch here with `append_rows()`.

Writes are buffered and committed by `flush()`. Each flush is one Iceberg
commit per table: one snapshot, and at least one new data file. How often you
flush is the main lever on small-file buildup and commit contention.

Three recall patterns:
    by key          every event of one session
    by time window  every event in a time range, across sessions
    by similarity   the vector index returns pointers, Iceberg returns the rows
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import time
import uuid
from dataclasses import dataclass

import pyarrow as pa
from pyiceberg.exceptions import CommitFailedException
from pyiceberg.expressions import And, EqualTo, GreaterThanOrEqual, In, LessThan
from pyiceberg.table import Table

from .catalog import ACTION_LOG, SESSION_EVENTS, arrow_schema, ensure_tables, open_catalog
from .config import Settings

UTC = dt.timezone.utc


def now() -> dt.datetime:
    return dt.datetime.now(UTC)


def _iso(ts: dt.datetime) -> str:
    return ts.astimezone(UTC).isoformat()


def make_event(
    agent_id: str, session_id: str, turn: int, seq: int, role: str, content: str, ts: dt.datetime | None = None
) -> dict:
    return {
        "event_id": uuid.uuid4().hex,
        "session_id": session_id,
        "agent_id": agent_id,
        "turn": turn,
        "seq": seq,
        "ts": ts or now(),
        "role": role,
        "content": content,
    }


def make_action(
    agent_id: str, session_id: str, turn: int, step: int, tool: str, tool_input: dict, output: str,
    status: str, latency_ms: int,
) -> dict:
    return {
        "action_id": uuid.uuid4().hex,
        "session_id": session_id,
        "agent_id": agent_id,
        "turn": turn,
        "step": step,
        "ts": now(),
        "tool": tool,
        "input": json.dumps(tool_input, sort_keys=True),
        "output": output,
        "status": status,
        "latency_ms": latency_ms,
    }


def _unique(rows: list[dict], key: str) -> list[dict]:
    """Drop repeats. A flush that is retried after a crash can write a row twice."""
    return list({r[key]: r for r in rows}.values())


class RetryCounter(logging.Handler):
    """Counts PyIceberg's commit retries, which it reports only in the log."""

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.retries = 0

    def emit(self, record: logging.LogRecord) -> None:
        if "retrying" in record.getMessage():
            self.retries += 1


@dataclass
class FlushStats:
    commits: int = 0
    rows: int = 0
    seconds: float = 0.0
    failed: int = 0


class MemoryStore:
    def __init__(self, settings: Settings | None = None, agent_id: str = "agent-0") -> None:
        self.settings = settings or Settings()
        self.agent_id = agent_id
        self.catalog = open_catalog(self.settings)
        tables = ensure_tables(self.catalog, self.settings.namespace)
        self.events: Table = tables[SESSION_EVENTS]
        self.actions: Table = tables[ACTION_LOG]
        self._pending: dict[str, list[dict]] = {SESSION_EVENTS: [], ACTION_LOG: []}
        self._seq: dict[str, int] = {}
        self.stats = FlushStats()

    # ---- writes -----------------------------------------------------------

    def add_event(
        self, session_id: str, turn: int, role: str, content: str, ts: dt.datetime | None = None
    ) -> dict:
        seq = self._seq.get(session_id, 0)
        self._seq[session_id] = seq + 1
        row = make_event(self.agent_id, session_id, turn, seq, role, content, ts)
        self._pending[SESSION_EVENTS].append(row)
        return row

    def add_action(
        self,
        session_id: str,
        turn: int,
        step: int,
        tool: str,
        tool_input: dict,
        output: str,
        status: str,
        latency_ms: int,
    ) -> dict:
        row = make_action(self.agent_id, session_id, turn, step, tool, tool_input, output, status, latency_ms)
        self._pending[ACTION_LOG].append(row)
        return row

    def flush(self, label: dict[str, str] | None = None) -> list[dict]:
        """Commit buffered rows. Returns the session events that were written.

        `label` is stored in the snapshot summary, so a snapshot can be traced
        back to the session and turn that produced it (see replay.py).
        """
        props = {f"agent.{k}": str(v) for k, v in (label or {}).items()}
        props["agent.id"] = self.agent_id
        written = list(self._pending[SESSION_EVENTS])
        for name, table in ((SESSION_EVENTS, self.events), (ACTION_LOG, self.actions)):
            rows = self._pending[name]
            if not rows:
                continue
            batch = pa.Table.from_pylist(rows, schema=arrow_schema(name))
            started = time.perf_counter()
            try:
                table.append(batch, snapshot_properties=props)
            except CommitFailedException:
                # PyIceberg already retried. The rows stay buffered for the
                # next flush, so a lost commit race does not lose memory.
                self.stats.failed += 1
                raise
            finally:
                self.stats.seconds += time.perf_counter() - started
            self.stats.commits += 1
            self.stats.rows += len(rows)
            self._pending[name] = []
        return written

    def append_rows(self, events: list[dict], actions: list[dict]) -> None:
        """Commit a batch that was buffered somewhere else (the working memory).

        One commit per table, however many sessions and turns the batch spans.
        The snapshot summary lists the sessions in it, so replay can find it.
        """
        self._pending[SESSION_EVENTS] += events
        self._pending[ACTION_LOG] += actions
        sessions = sorted({r["session_id"] for r in events + actions})
        self.flush({"sessions": "," + ",".join(sessions) + ","})

    # ---- recall -----------------------------------------------------------

    def recall_session(self, session_id: str, limit: int | None = None) -> list[dict]:
        """By key: one session's history, oldest first."""
        self.events.refresh()
        rows = self.events.scan(row_filter=EqualTo("session_id", session_id)).to_arrow().to_pylist()
        rows = _unique(rows, "event_id")
        rows.sort(key=lambda r: (r["turn"], r["ts"], r["seq"]))
        return rows[-limit:] if limit else rows

    def recall_window(self, start: dt.datetime, end: dt.datetime) -> list[dict]:
        """By time window: every event in [start, end), across sessions."""
        self.events.refresh()
        row_filter = And(GreaterThanOrEqual("ts", _iso(start)), LessThan("ts", _iso(end)))
        rows = _unique(self.events.scan(row_filter=row_filter).to_arrow().to_pylist(), "event_id")
        rows.sort(key=lambda r: r["ts"])
        return rows

    def fetch_events(self, pointers: list[dict]) -> list[dict]:
        """Resolve vector-index pointers to rows.

        Each pointer carries the event's timestamp, so the lookup is bounded
        to the days that hold those events instead of scanning the table.
        """
        if not pointers:
            return []
        self.events.refresh()
        stamps = [dt.datetime.fromisoformat(p["ts"]) for p in pointers]
        lo = min(stamps)
        hi = max(stamps) + dt.timedelta(microseconds=1)
        row_filter = And(
            In("event_id", [p["event_id"] for p in pointers]),
            And(GreaterThanOrEqual("ts", _iso(lo)), LessThan("ts", _iso(hi))),
        )
        by_id = {r["event_id"]: r for r in self.events.scan(row_filter=row_filter).to_arrow().to_pylist()}
        return [by_id[p["event_id"]] for p in pointers if p["event_id"] in by_id]

    def actions_for(self, session_id: str) -> list[dict]:
        self.actions.refresh()
        rows = self.actions.scan(row_filter=EqualTo("session_id", session_id)).to_arrow().to_pylist()
        rows = _unique(rows, "action_id")
        rows.sort(key=lambda r: (r["turn"], r["step"]))
        return rows
