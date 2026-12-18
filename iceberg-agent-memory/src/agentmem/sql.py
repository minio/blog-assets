"""DuckDB over the same tables, through the same AIStor Tables catalog.

The point of keeping agent memory in Iceberg is that any engine can read it.
`connect()` attaches the warehouse as `mem`, so `mem.memory.action_log` is a
normal table you can join with the rest of your analytical data.
"""
from __future__ import annotations

from urllib.parse import urlparse

import duckdb

from .config import Settings


def _lit(value: str) -> str:
    """A SQL string literal. CREATE SECRET and ATTACH take no bound parameters."""
    return "'" + str(value).replace("'", "''") + "'"


def connect(settings: Settings | None = None) -> duckdb.DuckDBPyConnection:
    settings = settings or Settings()
    url = urlparse(settings.endpoint)
    con = duckdb.connect()
    con.execute("INSTALL iceberg; LOAD iceberg; INSTALL httpfs; LOAD httpfs;")
    con.execute(
        f"""
        CREATE SECRET aistor_s3 (
            TYPE S3,
            KEY_ID {_lit(settings.access_key)},
            SECRET {_lit(settings.secret_key)},
            ENDPOINT {_lit(url.netloc)},
            URL_STYLE 'path',
            USE_SSL {1 if url.scheme == 'https' else 0},
            REGION 'local'
        );
        ATTACH {_lit(settings.warehouse)} AS mem (
            TYPE ICEBERG,
            ENDPOINT {_lit(settings.endpoint + '/_iceberg')},
            AUTHORIZATION_TYPE 'sigv4',
            SIGV4_SERVICE 's3tables',
            SIGV4_REGION 'local',
            SECRET aistor_s3
        );
        """
    )
    return con
