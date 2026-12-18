"""Setup shared by the benchmarks: an isolated namespace and synthetic events."""
from __future__ import annotations

import dataclasses
import datetime as dt
import random

from pyiceberg.exceptions import NoSuchNamespaceError, NoSuchTableError

from agentmem.catalog import TABLES, open_catalog
from agentmem.config import Settings
from agentmem.store import MemoryStore

SUBJECTS = ["storage-{n}", "the payments deploy", "the checkout service", "the west replica",
            "the api gateway", "worker-{n}", "pool-{n}", "the ingest job"]
SYMPTOMS = ["reports disk pressure above 85 percent", "stalled during rollout", "restarts with exit code 137",
            "is ninety seconds behind on replication", "serves a certificate that expires soon",
            "shows a growing replication queue", "has abandoned multipart uploads", "fails its readiness probe"]
ACTIONS = ["Cleared uploads older than seven days.", "Rolled back to the last good revision.",
           "Capped the batch size.", "Raised the replication workers.", "Rotated the certificate on one node first.",
           "Paused bulk jobs until the queue drained.", "Opened a bug with a heap profile.",
           "Moved the fastest growing tenant to another pool."]


def fresh_settings(namespace: str) -> Settings:
    """Settings for a namespace whose tables have just been dropped."""
    settings = dataclasses.replace(Settings(), namespace=namespace)
    catalog = open_catalog(settings)
    for name in TABLES:
        try:
            catalog.drop_table(f"{namespace}.{name}")
        except (NoSuchTableError, NoSuchNamespaceError):
            pass  # nothing to clean up. Any other failure stops the benchmark.
    return settings


def synthetic_text(rng: random.Random) -> str:
    subject = rng.choice(SUBJECTS).format(n=rng.randint(1, 40))
    return f"{subject.capitalize()} {rng.choice(SYMPTOMS)}. {rng.choice(ACTIONS)}"


def seed_events(store: MemoryStore, events: int, sessions: int, days: int, seed: int = 7) -> list[dict]:
    """Write `events` rows spread evenly over `days`, one commit per day.

    One commit per day gives each day partition a single data file: the
    well-maintained layout. The small-files benchmark covers the other case.
    """
    rng = random.Random(seed)
    end = dt.datetime.now(dt.timezone.utc)
    start = end - dt.timedelta(days=days)
    step = (end - start) / events
    written: list[dict] = []
    current_day = None
    for i in range(events):
        ts = start + step * i
        if current_day is not None and ts.date() != current_day:
            written += store.flush({"seed": "day"})
        current_day = ts.date()
        role = "user" if i % 2 == 0 else "assistant"
        store.add_event(f"s{rng.randrange(sessions):04d}", i // sessions, role, synthetic_text(rng), ts=ts)
    written += store.flush({"seed": "day"})
    return written
