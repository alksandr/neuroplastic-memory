# Neuroplastic Memory Provider

A local-first experimental memory provider for Hermes Agent. It records compact episodes, stages instruction/output training candidates for future LoRA or adapter fine-tuning, registers adapter versions, and exposes a lightweight lexical retrieval sidecar.

No model training or weight updates happen in this module. It is a bookkeeping and retrieval layer for memory experiments.

## What is included

- `neuroplastic/` — Hermes memory-provider plugin code
- `plugin.yaml` — Hermes plugin manifest
- `tests/` — core unit tests for the SQLite store, provider tool, retrieval scoring, tokenizer, tombstones, exports, and adapter registry

## Enable in Hermes

Copy or symlink this checkout into your Hermes plugin directory, then configure the provider:

```bash
mkdir -p "$HERMES_HOME/plugins"
ln -s /path/to/neuroplastic-memory "$HERMES_HOME/plugins/neuroplastic"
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

The provider imports Hermes Agent internals (`agent.memory_provider`, `hermes_constants`), so run tests with a Hermes Agent checkout on `PYTHONPATH`:

```bash
cd /path/to/neuroplastic-memory
PYTHONPATH=/path/to/hermes-agent:. python -m pytest tests -q
```

On the original development machine this was verified with:

```bash
PYTHONPATH=/Users/rcts/.hermes/hermes-agent:. python -m pytest tests -q
```

## License

MIT
