"""The three memory tables and how to open them.

    session_events   what was said: one row per message in a session
    action_log       what was done: one row per tool call
    inference_cache  what was already computed: one row per cached model call
"""
from __future__ import annotations

import pyarrow as pa
from pyiceberg.catalog import Catalog, load_catalog
from pyiceberg.partitioning import PartitionField, PartitionSpec
from pyiceberg.schema import Schema
from pyiceberg.table import Table
from pyiceberg.transforms import BucketTransform, DayTransform
from pyiceberg.types import (
    IntegerType,
    LongType,
    NestedField,
    StringType,
    TimestamptzType,
)

from .config import Settings

SESSION_EVENTS = "session_events"
ACTION_LOG = "action_log"
INFERENCE_CACHE = "inference_cache"
TABLES = (SESSION_EVENTS, ACTION_LOG, INFERENCE_CACHE)

CACHE_BUCKETS = 16

_SCHEMAS: dict[str, Schema] = {
    SESSION_EVENTS: Schema(
        NestedField(1, "event_id", StringType(), required=True),
        NestedField(2, "session_id", StringType(), required=True),
        NestedField(3, "agent_id", StringType(), required=True),
        NestedField(4, "turn", IntegerType(), required=True),
        NestedField(5, "seq", IntegerType(), required=True),
        NestedField(6, "ts", TimestamptzType(), required=True),
        NestedField(7, "role", StringType(), required=True),
        NestedField(8, "content", StringType(), required=True),
    ),
    ACTION_LOG: Schema(
        NestedField(1, "action_id", StringType(), required=True),
        NestedField(2, "session_id", StringType(), required=True),
        NestedField(3, "agent_id", StringType(), required=True),
        NestedField(4, "turn", IntegerType(), required=True),
        NestedField(5, "step", IntegerType(), required=True),
        NestedField(6, "ts", TimestamptzType(), required=True),
        NestedField(7, "tool", StringType(), required=True),
        NestedField(8, "input", StringType(), required=True),
        NestedField(9, "output", StringType(), required=True),
        NestedField(10, "status", StringType(), required=True),
        NestedField(11, "latency_ms", LongType(), required=True),
    ),
    INFERENCE_CACHE: Schema(
        NestedField(1, "cache_key", StringType(), required=True),
        NestedField(2, "model", StringType(), required=True),
        NestedField(3, "created_at", TimestamptzType(), required=True),
        NestedField(4, "purpose", StringType(), required=True),
        NestedField(5, "response", StringType(), required=True),
        NestedField(6, "input_tokens", LongType(), required=True),
        NestedField(7, "output_tokens", LongType(), required=True),
    ),
}

# Time-ordered tables are partitioned by day, so a time-window read prunes to
# the days it needs. The cache is looked up by key, so it is bucketed by key.
_PARTITIONS: dict[str, PartitionSpec] = {
    SESSION_EVENTS: PartitionSpec(
        PartitionField(source_id=6, field_id=1000, transform=DayTransform(), name="ts_day")
    ),
    ACTION_LOG: PartitionSpec(
        PartitionField(source_id=6, field_id=1000, transform=DayTransform(), name="ts_day")
    ),
    INFERENCE_CACHE: PartitionSpec(
        PartitionField(
            source_id=1, field_id=1000, transform=BucketTransform(CACHE_BUCKETS), name="key_bucket"
        )
    ),
}


def arrow_schema(table: str) -> pa.Schema:
    """Arrow schema matching the Iceberg schema, with required fields non-null."""
    ts = pa.timestamp("us", tz="UTC")
    types = {StringType: pa.string(), IntegerType: pa.int32(), LongType: pa.int64(), TimestamptzType: ts}
    return pa.schema(
        [pa.field(f.name, types[type(f.field_type)], nullable=not f.required) for f in _SCHEMAS[table].fields]
    )


def open_catalog(settings: Settings | None = None) -> Catalog:
    settings = settings or Settings()
    return load_catalog("aistor", **settings.catalog_properties())


def ensure_tables(catalog: Catalog, namespace: str) -> dict[str, Table]:
    """Create the namespace and tables if they do not exist, and return them."""
    catalog.create_namespace_if_not_exists(namespace)
    return {
        name: catalog.create_table_if_not_exists(
            f"{namespace}.{name}", schema=_SCHEMAS[name], partition_spec=_PARTITIONS[name]
        )
        for name in TABLES
    }
