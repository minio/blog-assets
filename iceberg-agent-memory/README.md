# Agent memory in two tiers: fast store in front, Iceberg behind

> [!NOTE]
> This is the demo for a lightning talk, and a self-contained test
> environment. The passwords and keys are demo values. Use your own TLS,
> secrets and scoped users anywhere else.

An agent needs two kinds of memory. Working memory has to come back in
milliseconds, and Apache Iceberg is the wrong place for it: every write is a
commit, frequent small writes pile up files, and a point lookup has to plan
through table metadata.

Most of what an agent remembers is cold, though. Session history, the action
log, cached inference results and traces are append-heavy, read in bulk, and
need to be replayed and audited. That is the workload open table formats were
built for.

This repo is that two-tier design on [MinIO AIStor](https://www.min.io/product/aistor),
with benchmarks for where to draw the line between the tiers:

```
                         agent
                           │ reads and writes during a turn: under 1 ms
                           ▼
   ┌─ working memory: the fast store in front ─────────────────────────┐
   │  SQLite file in an AIStor Memory Bucket (mounted, staged on disk)  │
   │    recent events per session · flush queue · inference cache front │
   └───────────────────────────────┬────────────────────────────────────┘
                                   │ flush in batches: one commit per table
                                   ▼
   ┌─ Iceberg tables in AIStor Tables: the tier behind ─────────────────┐
   │    memory.session_events    what was said                          │
   │    memory.action_log        what was done                          │
   │    memory.inference_cache   what was already computed              │
   └───────┬───────────────────────┬────────────────────────┬───────────┘
           │                       │                        │
   recall by key, time      every flush is a          any engine reads
   window, or meaning       snapshot: replay          the same tables
   (vector index holds      a run as it happened      (DuckDB, Spark, Trino)
   pointers, not text)
```

## The two tiers

| | Working memory (front) | Iceberg tables (behind) |
|---|---|---|
| Lives in | SQLite file in an [AIStor Memory](https://docs.min.io/aimem/) Bucket | [AIStor Tables](https://docs.min.io/aistor/administration/aistor-tables/), the Iceberg catalog built into AIStor |
| Holds | Recent events per session, rows waiting for a flush, cached model results | Everything, permanently |
| Read by | The agent, at the start of every turn | Recall across sessions, replay, audit, analytics |
| Written | Every event, as it happens | In batches, one commit per table per flush |
| Writers | One agent per file | Any number, with optimistic commits |

The agent is an on-call assistant with three tools: search memory by meaning,
list recent activity, and summarize a runbook. A turn reads the session's
recent events from the working memory and writes its events and tool calls
there. When 10 rows are waiting (`AGENTMEM_FLUSH_EVENTS`), one flush commits
them to Iceberg and adds them to the vector index.

Three consequences of the split are worth knowing:

- **Rows not yet flushed exist only in the working memory.** The flush
  threshold is the number of rows at risk if the fast store is lost.
- **Recall by meaning sees only flushed rows.** The vector index
  (usearch, with `bge-small-en-v1.5` embeddings) holds an embedding, an event
  id and a timestamp. A search returns pointers, and the rows come from
  Iceberg. If the index is lost, `agentmem index rebuild` recreates it.
- **A flush can repeat.** If the agent dies between the commit and marking the
  rows as flushed, the next flush writes them again. Recall and replay drop
  repeats by id, and the vector index adds each event id once.

Without a license that includes AIStor Memory, the working memory is the same
SQLite file on a local Docker volume. Everything else is unchanged.

## Prerequisites

- Docker with Compose v2, and about 4 GB of free disk for the images
- An AIStor license from [SUBNET](https://subnet.min.io). AIStor Memory needs
  the Memory feature (Enterprise) and the edge release

## Quick start

```bash
cp .env.example .env        # set MINIO_LICENSE
./scripts/run.sh            # start AIStor, create the tables, run the demo
./scripts/run.sh bench      # run the five benchmarks, write results/*.json
./scripts/run.sh test       # run the tests against the running stack
./scripts/run.sh down       # stop everything and delete the data
```

The demo runs the agent through four on-call sessions, then reads one session
from each tier, shows recall by time window and by meaning, replays a session
from snapshots, and queries the same tables from DuckDB.

The agent has three model backends, set by `AGENTMEM_LLM` in `.env`:

| Backend | What runs | Token counts |
|---|---|---|
| `sim` (default) | A deterministic offline stand-in with canned answers. For tests and dry runs | Estimates (characters / 4) |
| `ollama` | A local model on your own hardware. Nothing leaves the machine | Real, from the model server |
| `anthropic` | The Claude API | Real, from the API |

For a local model, install [Ollama](https://ollama.com) on the host, so it can
use the GPU, and pull a model that supports tool calling:

```bash
brew install ollama && brew services start ollama
ollama pull qwen3:8b
```

Then set this in `.env`:

```bash
AGENTMEM_LLM=ollama
AGENTMEM_OLLAMA_MODEL=qwen3:8b
```

The lab container reaches Ollama at `http://host.docker.internal:11434`
(`OLLAMA_URL`). For the Claude API, set `AGENTMEM_LLM=anthropic` and
`ANTHROPIC_API_KEY`. The agent then calls `claude-opus-5-5` unless you change
`AGENTMEM_MODEL`, and requests opt in to the API's server-side refusal
fallback.

## Commands

Run any of these with `./scripts/run.sh lab <command>`.

| Command | What it does |
|---|---|
| `agentmem run` | Run the sample workload (`data/workload.json`) through the agent |
| `agentmem ask <session> "<text>"` | Send one message in a session |
| `agentmem flush` | Move waiting rows from the working memory to Iceberg |
| `agentmem recall working <session>` | A session's recent events from the fast store |
| `agentmem recall key <session>` | A session's full history from Iceberg |
| `agentmem recall window <minutes>` | Every session's events in the last N minutes, from Iceberg |
| `agentmem recall similar "<text>"` | Vector index, then the rows from Iceberg |
| `agentmem replay <session>` | Step through a session, one snapshot at a time |
| `agentmem sql "<query>"` | DuckDB over the same catalog, attached as `mem` |
| `agentmem stats` | Data files, rows and snapshots per table, and rows waiting for a flush |
| `agentmem compact --keep-snapshots 20` | Rewrite small files, expire old snapshots |
| `agentmem index rebuild` | Recreate the vector index from the table |
| `agentmem reset` | Drop the tables, the index and the working memory |

## Results

Measured 2026-12-17 on one machine (Apple M4 Pro, 10 cores): single-node
AIStor `11.0.12-edge` in Docker, PyIceberg 0.12.0, client on the same Docker
network, working memory on the AIStor Memory mount. See
[Reading the numbers](#reading-the-numbers) before quoting any of these. The
raw output is in `results/`.

### Where to draw the line: the same read on each tier

| Read | Tier | p50 |
|---|---|---|
| One session's recent events | Working memory | 0.02 ms |
| One session's history | Iceberg, by key | 16.6 ms |
| Last hour, all sessions | Iceberg, by time window | 7.6 ms |
| Last day, all sessions (2,850 rows) | Iceberg, by time window | 14.2 ms |
| Five messages similar in meaning | Vector index, then Iceberg | 33.6 ms |

The Iceberg numbers are from 20,000 events over 7 days in 8 data files, 100
samples each, with a warm table handle. The first read through a new handle
took 39.9 ms.

The working memory answers about 800 times faster than the best Iceberg point
lookup, and that gap is the line. Anything the agent reads on every turn
belongs in front. Everything in the right-hand column is a read an agent makes
occasionally, where 8 to 34 ms disappears next to a model call.

Inside the similarity read, the index is not the cost: embedding the query
takes 12.1 ms, searching the index 0.2 ms, and fetching the five rows from
Iceberg 21.1 ms. The time window is the cheapest Iceberg read because the day
partition prunes it. The key lookup is slower because `session_id` is not a
partition column, so every day's file is opened.

### How often to flush

1,000 events through the working memory, flushed to Iceberg at different
thresholds.

| Flush every | Rows at risk | Commits and data files | Agent write p50 | Flush p50 | Total write time | Iceberg by-key read after |
|---|---|---|---|---|---|---|
| 1 row | 1 | 1,000 | 0.67 ms | 174.4 ms | 179.0 s | 678.2 ms |
| 5 rows | 5 | 200 | 0.60 ms | 53.3 ms | 11.1 s | 172.4 ms |
| 25 rows | 25 | 40 | 0.57 ms | 29.2 ms | 1.9 s | 62.4 ms |
| 100 rows | 100 | 10 | 0.57 ms | 24.3 ms | 0.9 s | 19.0 ms |
| 500 rows | 500 | 2 | 0.56 ms | 27.3 ms | 0.7 s | 7.7 ms |

A flush is timed end to end: reading the queue, the Iceberg commit, and
marking the rows as flushed. Total write time is the wall time of the loop.
The read is the same on both tiers, a session's latest 12 events, and the
benchmark checks that both tiers return the same events. From the working
memory it took 0.02 ms at every threshold.

The agent's own write costs about 0.6 ms whatever the threshold. What changes
is everything behind it. Flushing every row took 179 seconds and left a table
that reads in 678 ms. Flushing every 25 rows took 1.9 seconds. Past 100 rows
there is little left to gain on the write side, and each step up puts more
rows at risk if the fast store is lost. The demo flushes every 10 rows.

### What happens without batching: small files

1,000 events committed straight to Iceberg, with no fast store.

| Layout | Data files | Snapshots | Write time per event | By-key read p50 | Full scan p50 |
|---|---|---|---|---|---|
| Commit per event | 1,000 | 1,000 | 178.3 ms | 693.4 ms | 1,277.2 ms |
| Commit per turn (5 events) | 200 | 200 | 11.0 ms | 175.2 ms | 263.2 ms |
| Per event, then compacted | 1 | 1 | | 7.4 ms | 4.6 ms |

Compaction rewrote the 1,000 rows in 3.2 seconds. By-key reads got about 90
times faster and full scans about 280 times faster. Writes suffer from small
files too: the first commits to a table take 20 to 40 ms, and the average over
1,000 commits was 178 ms.

### Parallel agents: commit contention

Parallel writer processes on one table, 100 events each. Iceberg commits are
optimistic: a writer that loses the race refreshes and retries, and PyIceberg
gives up after four retries.

| Writers | Per event: retries | failed | events/s | Per turn (5): retries | failed | events/s | Every 25: retries | failed | events/s |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0 | 0 | 24.0 | 0 | 0 | 165.9 | 0 | 0 | 714.3 |
| 2 | 24 | 2 | 17.4 | 3 | 0 | 128.9 | 1 | 0 | 687.3 |
| 4 | 266 | 17 | 11.5 | 31 | 1 | 76.6 | 6 | 0 | 373.0 |
| 8 | 1,346 | 122 | 8.8 | 137 | 10 | 82.1 | 24 | 2 | 326.6 |

Eight agents committing per event wrote fewer events per second in total than
one agent alone. Batching 25 rows per commit cut retries from 1,346 to 24 and
raised throughput 37 times. Batching does not remove contention: throughput
still falls as writers are added, in every column. No rows were lost in any
run, because a failed commit stays queued and goes out with the next flush.

### Cached inference results

The 12-turn sample workload on a local model (`qwen3:8b` through Ollama, on
the same machine). Token counts are the model server's own. There is no dollar
cost, because the model is local. Only single-shot sub-calls (runbook
summaries) are cached. The agent's own turns never are.

| Run | Model calls | Input tokens | Output tokens | Total tokens | Wall time | Cache hits |
|---|---|---|---|---|---|---|
| No cache | 37 | 19,792 | 10,161 | 29,953 | 279 s | |
| Cache, cold | 30 | 17,142 | 7,854 | 24,996 | 214 s | 5 of 10 |
| Cache, warm (workload repeated) | 24 | 15,376 | 6,323 | 21,699 | 186 s | 10 of 10 |

In this run a warm cache used 28 percent fewer tokens than no cache. Treat
that as an upper estimate. The model decides how many tools to call, and the
no-cache baseline moved between runs: an earlier run of the same workload
used 24,233 tokens, against which the warm cache saves 10 percent. The two
cached rows came out identical in both runs.

| Cache lookup | p50 | p95 |
|---|---|---|
| Hit, working memory front | 0.005 ms | 0.008 ms |
| Hit, read from the Iceberg table | 8.0 ms | 10.1 ms |
| Miss, read from the Iceberg table | 4.3 ms | 5.8 ms |

The same line as before: the table is the durable, shared copy of the cache,
and the working memory absorbs the repeats.

### Where the line is

| Put it in the fast store | Put it in Iceberg |
|---|---|
| What the agent reads every turn: the current session's recent events | Full session history, across all sessions |
| Rows not yet flushed | The action log and traces, for replay, audit and evals |
| Cache entries the agent has already looked up once | The durable, shared copy of the inference cache |
| Anything that needs an answer in under a millisecond | Anything you want to join with other data, or query from another engine |

Flush in batches of tens of rows, not single rows. Let the server compact.
Keep enough snapshots to replay what you need to replay.

## What snapshots give you for free

Every flush is an Iceberg commit, and the snapshot summary lists the sessions
in the batch. `agentmem replay` needs nothing else: it reads the tables as of
each snapshot, in order. Within a flush, the rows carry their own turn, step
and timestamp, so the order of events is exact even when several turns share
one snapshot.

```
$ agentmem replay oncall-mon
flush 1  05:47:32.805  event snapshot 7173585892136748002  turns [0, 1, 2]  (6 rows visible)
    + turn 0 user      Node storage-7 is alerting for disk pressure. What do I check first?
    + turn 0 assistant ...
flush 2  05:47:32.833  action snapshot 6041284797361189766  turns [0, 1, 2]  (5 rows visible)
    + turn 0 tool      search_memory({"k": 3, "query": "Node storage-7 ..."}) -> ok, 20 ms
    + turn 0 tool      summarize_runbook({"name": "disk-pressure"}) -> ok, 4 ms
```

Two costs come with it. Replay is as fine-grained as your flushes: a snapshot
is the state at a flush, not at every event. And replay and maintenance pull
in opposite directions: a snapshot you expire can no longer be replayed, and
every snapshot you keep is metadata that readers load.
`scripts/maintenance.sh` keeps a day of snapshots and never fewer than 20.

## What compaction has to do

Batching cuts the number of commits, but every flush still adds at least one
small file per table. Compaction has to rewrite those into a few large files,
and snapshot expiry has to stop the metadata from growing without limit.

AIStor Tables runs both on the server, per table, without pausing writers:

```bash
./scripts/run.sh maintain          # memory tables, compaction every 5 minutes
```

That turns maintenance on for the warehouse, then runs
`mc table maintenance set --type icebergCompaction --interval 5` and the
matching snapshot settings on each table. `agentmem compact` does the same
rewrite from the client. It replaces the whole table from one snapshot, so run
it only while writers are paused.

Tested 2026-12-17 on single-node AIStor `11.0.12-edge`. Server-side
compaction turned a table of 150 single-row files into 1 file with all 150
rows, while the table stayed open for writes. All 151 snapshots stayed
readable, so the session could still be replayed. Two things to plan for:

- **Maintenance runs on the server's schedule.** By default the server looks
  for maintenance work once a day. `docker-compose.yaml` shortens that to one
  minute for the demo (`MINIO_TABLES_MAINTENANCE_POLL_INTERVAL`,
  `MINIO_TABLES_COMPACTION_INTERVAL`). The first run is not immediate: in this
  test it started within about an hour of the settings being applied, and
  compaction then ran every minute.
- **Compaction is another Iceberg writer.** Like any Iceberg committer, its
  commits can race with the agent's. In a single-agent run this showed up as
  a few commit retries, all of which succeeded on the first retry.

## How AIStor Memory is used

[AIStor Memory](https://docs.min.io/aimem/) gives an agent a Memory Bucket: a
workspace mounted as a folder, and a secrets vault. `scripts/with-memory.sh`
mounts the bucket at `/workspace` for every lab command.

| Piece | Where it lives | Why |
|---|---|---|
| Working memory (SQLite) | Memory Bucket workspace | Staged on local disk, so reads and writes take under a millisecond, and stored in the bucket, so it outlives the container |
| Vector index files | Memory Bucket workspace | A working file the agent rewrites at each flush |
| Model API key (Claude backend only) | Memory Bucket Vault | Injected into the agent process only, never written to disk |
| Session history, action log, inference cache | AIStor Tables (Iceberg) | Rows you filter, join and time travel |

The mount uses FUSE, so the `lab-memory` container runs with `/dev/fuse` and
`SYS_ADMIN`. A mount assumes one writer, which is why each agent gets its own
working-memory file.

Tested 2026-12-17 with AIStor `11.0.12-edge` and `aimem`
`RELEASE.2026-12-10T06-10-59Z`: the agent ran the workload with its working
memory in the bucket, later containers read that working memory and the vector
index back, and a secret stored in the Vault reached the agent process as
`ANTHROPIC_API_KEY` with the store credentials removed from its environment.

AIStor Memory also has Agent Biography (`aimem bio serve`), a collector that
writes an agent's OpenTelemetry traces, logs and metrics to Iceberg tables in
the Memory Bucket, with compaction and snapshot expiry built in. It is the
managed version of the `action_log` table here, and a natural next step.

## Layout

```
src/agentmem/
  working.py      the fast store: recent events, flush queue, cache front
  store.py        the Iceberg tier: batch commits, recall by key and window
  catalog.py      table schemas, partitioning, AIStor Tables connection
  agent.py        the agent loop, its tools, and when it flushes
  vector.py       embeddings and the pointer-only vector index
  cache.py        inference cache in Iceberg, with the working memory in front
  llm.py          model backends: local (Ollama), Claude API, offline sim
  replay.py       step through a session from snapshots
  maintenance.py  file statistics, compaction, snapshot expiry
  sql.py          DuckDB attached to the same catalog
bench/            recall_latency, flush_interval, small_files, contention, cache_spend
scripts/          run.sh, init.sh, maintenance.sh, memory.sh, with-memory.sh
data/             sample runbooks and the on-call workload
tests/            unit tests, and integration tests against AIStor
```

## Reading the numbers

- Everything runs on one machine: a single-node AIStor in Docker, with the
  client in a second container on the same Docker network. There is no real
  network between them. Expect higher latency across a network, and different
  contention behavior on a multi-node deployment.
- The slow numbers are Iceberg commit behavior under a write pattern this
  design avoids, not a measure of AIStor. They would look similar on any
  Iceberg catalog and object store at this scale.
- The tables are small. Recall latency here is dominated by fixed per-read
  costs (catalog round trip, manifest reads, opening Parquet files), which is
  the regime agent memory lives in. It says nothing about large scans.
- The working memory was measured with one agent and a file of a few hundred
  kilobytes on the AIStor Memory mount.
- The cached-inference numbers come from a small local model and one run per
  configuration. A larger model will spend differently.
- Server-side maintenance was off during all benchmarks.
- Nothing here measures storage cost.
- Each results file records the versions, the machine and the run time.
