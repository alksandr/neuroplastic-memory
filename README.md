# Neuroplastic Memory Provider

A local-first experimental memory provider for Hermes Agent. It records compact episodes, stages instruction/output training candidates for future LoRA or adapter fine-tuning, registers adapter versions, and exposes a lightweight retrieval sidecar.

No model training or weight updates happen in this module. It is a bookkeeping and retrieval layer for memory experiments.

## Current scope, honestly

This is not yet a full brain-like consolidation system. The current implementation provides:

- SQLite-backed episode and candidate storage
- human-in-the-loop training candidate lifecycle: `staged → approved → rejected → trained`
- JSONL export for later offline adapter/LoRA training
- local retrieval over stored episodes/candidates
- a dependency-free semantic concept vector sidecar for basic paraphrase recall
- salience-aware ranking with gentle time decay and reinforcement on re-access
- tombstones that suppress exact-term and semantic-alias retrieval matches

The name "neuroplastic" is aspirational. The code now has the first plasticity primitives — salience, decay, reinforcement, and retrieval-driven strengthening — but production-grade consolidation/replay/pruning and model embedding indexes are still roadmap items.

## What is included

- `neuroplastic/` — Hermes memory-provider plugin code
- `plugin.yaml` — Hermes plugin manifest
- `tests/` — unit tests for the SQLite store, provider tool, retrieval scoring, semantic recall, salience reinforcement, tokenizer, tombstones, exports, adapter registry, and standalone import behavior

## Retrieval design

Retrieval combines three local signals:

1. **Lexical ranking** — token overlap with IDF weighting and document-length normalization.
2. **Semantic sidecar** — deterministic concept vectors for known aliases such as `celiac ↔ gluten-free` and `cross-contact ↔ contamination`. This gives basic paraphrase recall without adding a cloud dependency.
3. **Plasticity multiplier** — salience boosts ranking, old memories decay gently, and returned hits are reinforced by incrementing `access_count`, `last_accessed_at`, and salience.

This is intentionally small and inspectable. The semantic sidecar is a seam for a real vector backend later (`sqlite-vec`, FAISS, Chroma, etc.).

## Enable in Hermes

Copy or symlink this checkout into your Hermes plugin directory, then configure the provider:

```bash
mkdir -p "${HERMES_HOME:-$HOME/.hermes}/plugins"
ln -s /path/to/neuroplastic-memory "${HERMES_HOME:-$HOME/.hermes}/plugins/neuroplastic"
```

```yaml
# $HERMES_HOME/config.yaml
memory:
  provider: neuroplastic
```

If `HERMES_HOME` is unset, Hermes defaults to `~/.hermes`.

## Storage

Runtime data is local and profile-scoped:

- SQLite database: `$HERMES_HOME/neuroplastic_memory.db`
- JSONL exports: `$HERMES_HOME/neuroplastic/datasets/`

These runtime artifacts are intentionally excluded from git.

## Tool: `neuroplastic_memory`

| action | required args | description |
|---|---|---|
| `record_episode` | `summary` | Store a compact episode with salience and metadata |
| `propose_training_candidate` | `instruction`, `output` | Stage an instruction/output example |
| `list_candidates` | — | List candidates; optionally filter by `status` |
| `mark_candidate` | `candidate_id`, `status` | Set status: staged / approved / rejected / trained |
| `export_dataset` | — | Write approved/staged rows to JSONL |
| `register_adapter` | `adapter_name`, `adapter_path` | Record an adapter checkpoint |
| `list_adapters` | — | List registered adapters |
| `retrieve_memory` | `query` | Query the local retrieval sidecar |
| `forget_retrieval_term` | `term` | Tombstone sensitive or stale retrieval text |

## Run tests

The core test suite is now standalone; it does not require Hermes Agent internals on `PYTHONPATH`:

```bash
cd /path/to/neuroplastic-memory
python -m pytest tests -q
```

On the original development machine this was verified with:

```bash
python -m pytest tests -q
```

## Roadmap

1. Replace the tiny semantic sidecar with real embeddings and a local vector index.
2. Add explicit consolidation/replay jobs that promote repeated high-salience memories into durable summaries.
3. Add salience-driven pruning policies with audit logs and hard privacy gates.
4. Decouple Hermes integration further behind a narrow protocol/adapter so CI can run most tests with no Hermes checkout.
5. Add GitHub Actions CI once the external Hermes dependency story is pinned down.

## License

MIT
