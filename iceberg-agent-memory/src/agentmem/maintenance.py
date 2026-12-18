"""Table health: how many files and snapshots, and how to bring them down.

The fix that runs in production is AIStor's server-side maintenance, which
compacts and expires snapshots on a schedule (scripts/maintenance.sh sets it).
`compact()` here is the same idea done from the client, so the benchmarks can
measure before and after without waiting for the schedule.
"""
from __future__ import annotations

import statistics
import time

import pyarrow as pa
from pyiceberg.table import Table


def file_stats(table: Table) -> dict:
    table.refresh()
    if table.current_snapshot() is None:
        return {"data_files": 0, "rows": 0, "snapshots": 0, "median_file_kb": 0, "total_mb": 0}
    files = table.inspect.files().to_pylist()
    sizes = [f["file_size_in_bytes"] for f in files]
    return {
        "data_files": len(files),
        "rows": sum(f["record_count"] for f in files),
        "snapshots": len(table.snapshots()),
        "median_file_kb": round(statistics.median(sizes) / 1024, 1) if sizes else 0,
        "total_mb": round(sum(sizes) / 1024 / 1024, 3),
    }


def compact(table: Table) -> dict:
    """Rewrite the table's rows into as few files as the writer produces.

    This reads a snapshot and replaces the whole table, so rows committed by
    another writer in between would be dropped. Run it only when writers are
    paused. Server-side compaction does not have this restriction.
    """
    table.refresh()
    started = time.perf_counter()
    rows: pa.Table = table.scan().to_arrow()
    table.overwrite(rows, snapshot_properties={"agent.maintenance": "compact"})
    return {"rows_rewritten": rows.num_rows, "seconds": round(time.perf_counter() - started, 3)}


def expire_snapshots(table: Table, keep_last: int = 1) -> int:
    """Expire all but the newest `keep_last` snapshots. Returns how many expired.

    Expired snapshots can no longer be replayed. That is the trade: every
    snapshot you keep for time travel is metadata every reader has to load.
    """
    table.refresh()
    snapshots = sorted(table.snapshots(), key=lambda s: s.timestamp_ms)
    doomed = [s.snapshot_id for s in snapshots[:-keep_last]] if keep_last else [s.snapshot_id for s in snapshots]
    if doomed:
        table.maintenance.expire_snapshots().by_ids(doomed).commit()
    return len(doomed)
