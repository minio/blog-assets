# Lab image: the agent, the benchmarks and the AIStor Memory client (aimem).
# aimem is Linux-only, so everything runs here instead of on the host.
ARG AISTOR_IMAGE=quay.io/minio/aistor/minio:11.0.12-edge
FROM ${AISTOR_IMAGE} AS aistor

FROM python:3.12-slim

# mc, the AIStor client, at the same version as the server.
COPY --from=aistor /usr/bin/mc /usr/local/bin/mc

ARG TARGETARCH
# aimem release to install. Releases: https://dl.min.io/aistor/aimem/release/
ARG AIMEM_VERSION=20261210061059.0.0

RUN apt-get update \
 && apt-get install -y --no-install-recommends curl ca-certificates fuse3 \
 && rm -rf /var/lib/apt/lists/*

# Install aimem from the versioned package and verify it against its checksum.
RUN set -eux; \
    pkg="aimem_${AIMEM_VERSION}_${TARGETARCH}.deb"; \
    base="https://dl.min.io/aistor/aimem/release/linux-${TARGETARCH}"; \
    cd /tmp; \
    curl -fsSLO "${base}/${pkg}"; \
    curl -fsSLO "${base}/${pkg}.sha256sum"; \
    echo "$(cut -d' ' -f1 "${pkg}.sha256sum")  ${pkg}" | sha256sum -c -; \
    apt-get update; apt-get install -y --no-install-recommends "./${pkg}"; \
    rm -rf "${pkg}" "${pkg}.sha256sum" /var/lib/apt/lists/*; \
    aimem --version

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_ROOT_USER_ACTION=ignore PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/opt/fastembed

WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir -e ".[dev]"

# Bake the embedding model into the image so the demo runs without a download.
ARG EMBED_MODEL=BAAI/bge-small-en-v1.5
ENV AGENTMEM_EMBED_MODEL=${EMBED_MODEL}
RUN python -c "import os; from fastembed import TextEmbedding; TextEmbedding(os.environ['AGENTMEM_EMBED_MODEL'])"

COPY . .
ENTRYPOINT ["/bin/sh", "-c", "exec \"$@\"", "--"]
CMD ["agentmem", "--help"]
