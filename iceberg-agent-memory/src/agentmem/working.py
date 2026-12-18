"""Working memory: the small fast store in front of the Iceberg tables.

A SQLite file. Point it at the AIStor Memory workspace (the Memory Bucket
mount) and it is staged on local disk and stored in the bucket, so reads and
writes take well under a millisecond and the file outlives the container.

It holds three things:
    recent events per session   what the agent reads at the start of a turn
    the flush queue             rows not yet committed to Iceberg
    the inference cache front   cached model results, so a hit skips the table

One writer per file. Each agent gets its own.
"""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS rows (
    seq        INTEGER PRIMARY KEY AUTOINCREMENT,
    kind       TEXT NOT NULL,          -- 'event' or 'action'
    session_id TEXT NOT NULL,
    ts         TEXT NOT NULL,
    body       TEXT NOT NULL,          -- the row as JSON
    flushed    INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS rows_session ON rows (session_id, kind, seq);
CREATE INDEX IF NOT EXISTS rows_pending ON rows (flushed, seq);
CREATE TABLE IF NOT EXISTS cache (
    key     TEXT PRIMARY KEY,
    body    TEXT NOT NULL,
    pending INTEGER NOT NULL DEFAULT 0   -- 1 until the row is in the Iceberg table
);
"""


def _dump(row: dict) -> str:
    return json.dumps({k: v.isoformat() if isinstance(v, dt.datetime) else v for k, v in row.items()})


def _load(body: str, time_field: str = "ts") -> dict:
    row = json.loads(body)
    if time_field in row:
        row[time_field] = dt.datetime.fromisoformat(row[time_field])
    return row


class WorkingMemory:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript(_SCHEMA)
        columns = {row[1] for row in self.db.execute("PRAGMA table_info(cache)")}
        if "pending" not in columns:  # a file created before the column existed
            self.db.execute("ALTER TABLE cache ADD COLUMN pending INTEGER NOT NULL DEFAULT 0")

    def close(self) -> None:
        self.db.close()

    # ---- rows ------------------------------------------------------------

    def append(self, kind: str, row: dict, flushed: bool = False) -> None:
        self.db.execute(
            "INSERT INTO rows (kind, session_id, ts, body, flushed) VALUES (?, ?, ?, ?, ?)",
            (kind, row["session_id"], row["ts"].isoformat(), _dump(row), int(flushed)),
        )

    def restore(self, events: list[dict]) -> None:
        """Keep history read back from Iceberg, so later turns see it too.

        The rows are stored as already flushed: they are never queued again.
        """
        with self.db:
            self.db.execute("BEGIN")
            for row in events:
                self.append("event", row, flushed=True)

    def recent(self, session_id: str, limit: int) -> list[dict]:
        """The session's latest events, oldest first."""
        found = self.db.execute(
            "SELECT body FROM rows WHERE session_id = ? AND kind = 'event' ORDER BY seq DESC LIMIT ?",
            (session_id, limit),
        ).fetchall()
        return [_load(body) for (body,) in reversed(found)]

    def unflushed_events_since(self, since: dt.datetime) -> list[dict]:
        found = self.db.execute(
            "SELECT body FROM rows WHERE flushed = 0 AND kind = 'event' AND ts >= ? ORDER BY seq",
            (since.isoformat(),),
        ).fetchall()
        return [_load(body) for (body,) in found]

    def pending_count(self) -> int:
        return self.db.execute("SELECT count(*) FROM rows WHERE flushed = 0").fetchone()[0]

    def pending(self) -> tuple[int, list[dict], list[dict]]:
        """Rows waiting for Iceberg: (highest seq, events, actions)."""
        found = self.db.execute("SELECT seq, kind, body FROM rows WHERE flushed = 0 ORDER BY seq").fetchall()
        events = [_load(body) for _, kind, body in found if kind == "event"]
        actions = [_load(body) for _, kind, body in found if kind == "action"]
        return (found[-1][0] if found else 0), events, actions

    def mark_flushed(self, through_seq: int, keep_per_session: int = 50) -> None:
        """Mark rows as committed, and drop old ones that Iceberg now holds."""
        self.db.execute("UPDATE rows SET flushed = 1 WHERE seq <= ?", (through_seq,))
        self.db.execute(
            """
            DELETE FROM rows WHERE flushed = 1 AND seq NOT IN (
                SELECT seq FROM (
                    SELECT seq, row_number() OVER (PARTITION BY session_id, kind ORDER BY seq DESC) AS n
                    FROM rows
                ) WHERE n <= ?
            )
            """,
            (keep_per_session,),
        )

    # ---- inference cache front ---------------------------------------------

    def cache_get(self, key: str) -> dict | None:
        found = self.db.execute("SELECT body FROM cache WHERE key = ?", (key,)).fetchone()
        return _load(found[0], "created_at") if found else None

    def cache_put(self, key: str, row: dict, pending: bool = False) -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO cache (key, body, pending) VALUES (?, ?, ?)", (key, _dump(row), int(pending))
        )

    def cache_pending(self) -> list[dict]:
        found = self.db.execute("SELECT body FROM cache WHERE pending = 1 ORDER BY rowid").fetchall()
        return [_load(body, "created_at") for (body,) in found]

    def cache_mark_written(self, keys: list[str]) -> None:
        self.db.executemany("UPDATE cache SET pending = 0 WHERE key = ?", [(k,) for k in keys])
