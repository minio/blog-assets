"""Settings, read from the environment. Defaults match docker-compose.yaml."""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    endpoint: str = field(default_factory=lambda: _env("AISTOR_URL", "http://minio:9000"))
    warehouse: str = field(default_factory=lambda: _env("AGENTMEM_WAREHOUSE", "agentmem"))
    namespace: str = field(default_factory=lambda: _env("AGENTMEM_NAMESPACE", "memory"))
    access_key: str = field(default_factory=lambda: _env("AISTOR_ACCESS_KEY", "agent-svc"))
    secret_key: str = field(default_factory=lambda: _env("AISTOR_SECRET_KEY", "agent-svc-secret"))
    # Where the working memory and the vector index live. On the AIStor Memory
    # mount this is /workspace/agentmem (see scripts/with-memory.sh).
    state_dir: str = field(default_factory=lambda: _env("AGENTMEM_STATE_DIR", "/state"))
    # How many rows the working memory holds before a flush to Iceberg.
    flush_events: int = field(default_factory=lambda: int(_env("AGENTMEM_FLUSH_EVENTS", "10")))
    embed_model: str = field(
        default_factory=lambda: _env("AGENTMEM_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
    )
    # "ollama" calls a local model (set AGENTMEM_OLLAMA_MODEL and OLLAMA_URL).
    # "anthropic" calls the Claude API. "sim" is a deterministic offline
    # stand-in with estimated token counts, for tests and dry runs.
    llm_backend: str = field(default_factory=lambda: _env("AGENTMEM_LLM", "sim"))
    model: str = field(default_factory=lambda: _env("AGENTMEM_MODEL", "claude-opus-5-5"))

    @property
    def working_path(self) -> str:
        return f"{self.state_dir}/working-memory-{self.namespace}.db"

    @property
    def index_name(self) -> str:
        return f"vector-index-{self.namespace}"

    def catalog_properties(self) -> dict[str, str]:
        """PyIceberg properties for the AIStor Tables REST catalog (SigV4)."""
        return {
            "type": "rest",
            "uri": f"{self.endpoint}/_iceberg",
            "warehouse": self.warehouse,
            "rest.sigv4-enabled": "true",
            "rest.signing-name": "s3tables",
            "rest.signing-region": "local",  # required by SigV4, value unused
            "client.region": "local",
            "client.access-key-id": self.access_key,
            "client.secret-access-key": self.secret_key,
            "s3.endpoint": self.endpoint,
            "s3.path-style-access": "true",
            "s3.region": "local",
            "s3.access-key-id": self.access_key,
            "s3.secret-access-key": self.secret_key,
        }
