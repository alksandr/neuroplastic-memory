"""Neuroplastic memory provider — explicit staging for future adapter/LoRA training.

Local-first, no network calls. Stores episodes, training candidates, and
adapter version records in a profile-scoped SQLite database.

EXPERIMENTAL: this provider tracks data that could inform future fine-tuning
but performs no model training or weight updates itself.

Enable via config.yaml:
  memory:
    provider: neuroplastic
"""

from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path
from typing import Any, Dict, List

try:  # Hermes Agent integration path
    from agent.memory_provider import MemoryProvider
except ImportError as exc:  # Standalone import path for tests/docs outside Hermes
    warnings.warn(
        f"neuroplastic: using standalone fallback for Hermes MemoryProvider ({exc})",
        RuntimeWarning,
        stacklevel=2,
    )
    class MemoryProvider:  # type: ignore[no-redef]
        pass

try:
    from hermes_constants import get_hermes_home
except ImportError as exc:
    warnings.warn(
        f"neuroplastic: using standalone fallback for Hermes home resolution ({exc})",
        RuntimeWarning,
        stacklevel=2,
    )
    def get_hermes_home() -> Path:  # type: ignore[no-redef]
        return Path.home() / ".hermes"

logger = logging.getLogger(__name__)

_PREFETCH_KEYWORDS = frozenset(
    {"neuroplastic", "lora", "adapter", "training", "fine-tune", "finetune", "fine_tune"}
)

_TOOL_NAME = "neuroplastic_memory"

_TOOL_SCHEMA: Dict[str, Any] = {
    "name": _TOOL_NAME,
    "description": (
        "Manage the neuroplastic memory experiment: record episodes, stage training "
        "candidates for future LoRA/adapter fine-tuning, manage adapter versions, and "
        "export approved examples to JSONL datasets. No model training happens here — "
        "this is an explicit bookkeeping layer for future tuning workflows."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "description": "Operation to perform.",
                "enum": [
                    "record_episode",
                    "propose_training_candidate",
                    "list_candidates",
                    "mark_candidate",
                    "export_dataset",
                    "register_adapter",
                    "list_adapters",
                    "retrieve_memory",
                    "forget_retrieval_term",
                ],
            },
            # record_episode
            "summary": {
                "type": "string",
                "description": "(record_episode) Compact episode summary to store.",
            },
            "source": {
                "type": "string",
                "description": "(record_episode) Source label, e.g. 'cli', 'web', 'cron'.",
            },
            "salience": {
                "type": "number",
                "description": "(record_episode) Salience score 0.0–1.0. Default 0.5.",
                "minimum": 0.0,
                "maximum": 1.0,
            },
            "metadata": {
                "type": "object",
                "description": "(record_episode) Arbitrary structured metadata.",
            },
            # propose_training_candidate
            "instruction": {
                "type": "string",
                "description": "(propose_training_candidate) The instruction/system prompt for the example.",
            },
            "input": {
                "type": "string",
                "description": "(propose_training_candidate) The user input for the example. May be empty.",
            },
            "output": {
                "type": "string",
                "description": "(propose_training_candidate) The ideal assistant output for the example.",
            },
            "source_episode_ids": {
                "type": "array",
                "items": {"type": "integer"},
                "description": "(propose_training_candidate) Episode IDs that informed this example.",
            },
            "notes": {
                "type": "string",
                "description": "(propose_training_candidate / mark_candidate) Curation notes.",
            },
            # list_candidates / mark_candidate
            "status": {
                "type": "string",
                "description": (
                    "(list_candidates) Filter by status. "
                    "(mark_candidate) New status: staged | approved | rejected | trained."
                ),
                "enum": ["staged", "approved", "rejected", "trained"],
            },
            "candidate_id": {
                "type": "integer",
                "description": "(mark_candidate) ID of the training candidate to update.",
            },
            # export_dataset
            "export_statuses": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "(export_dataset) Statuses to include. Default: ['approved', 'staged']."
                ),
            },
            "export_dir": {
                "type": "string",
                "description": "(export_dataset) Output directory path. Defaults to $HERMES_HOME/neuroplastic/datasets/.",
            },
            # register_adapter
            "adapter_name": {
                "type": "string",
                "description": "(register_adapter) Human-readable name for this adapter version.",
            },
            "adapter_path": {
                "type": "string",
                "description": "(register_adapter) Filesystem path to the adapter checkpoint.",
            },
            "eval_score": {
                "type": "number",
                "description": "(register_adapter) Optional evaluation score.",
            },
            "adapter_status": {
                "type": "string",
                "description": "(register_adapter) Status: registered | active | retired. Default: registered.",
                "enum": ["registered", "active", "retired"],
            },
            "query": {
                "type": "string",
                "description": "(retrieve_memory) Query text for the local retrieval sidecar.",
            },
            "limit": {
                "type": "integer",
                "description": "(retrieve_memory) Maximum retrieval hits to return. Default: 5.",
                "minimum": 1,
            },
            "namespace": {
                "type": "string",
                "description": "(retrieve_memory / forget_retrieval_term) Retrieval namespace. Default: default.",
            },
            "term": {
                "type": "string",
                "description": "(forget_retrieval_term) Exact sensitive/stale term to tombstone from retrieval.",
            },
            "reason": {
                "type": "string",
                "description": "(forget_retrieval_term) Human-readable reason for tombstone.",
            },
        },
        "required": ["action"],
    },
}

_SYSTEM_PROMPT = """
## Neuroplastic Memory (experiment)

This agent session has the neuroplastic memory provider active. It maintains
a local SQLite store of three record types:

- **Episodes** — compact summaries of notable interactions, tagged with
  salience scores and source metadata.
- **Training candidates** — curated instruction/input/output triples staged
  for potential future LoRA or adapter fine-tuning. Status lifecycle:
  staged → approved → trained (or rejected).
- **Adapter versions** — registry of fine-tuned adapter checkpoints with
  paths and eval scores.

**Important:** No model training or weight updates happen in this session.
This provider is a bookkeeping layer only — a structured pipeline for
capturing high-quality examples that a human operator can later use to
run actual fine-tuning offline.

Use `neuroplastic_memory` to record episodes, propose training candidates,
review and approve/reject candidates, export approved examples to JSONL,
and register adapter versions.
""".strip()


class NeuroplasticMemoryProvider(MemoryProvider):
    """Local SQLite-backed neuroplastic memory provider."""

    def __init__(self) -> None:
        self._store: "NeuroplasticStore | None" = None
        self._session_id = ""
        self._hermes_home: Path | None = None

    @property
    def name(self) -> str:
        return "neuroplastic"

    def is_available(self) -> bool:
        return True

    def initialize(self, session_id: str, **kwargs) -> None:
        from .store import NeuroplasticStore

        self._session_id = session_id
        hermes_home_str = kwargs.get("hermes_home") or str(get_hermes_home())
        self._hermes_home = Path(hermes_home_str)
        db_path = self._hermes_home / "neuroplastic_memory.db"
        self._store = NeuroplasticStore(db_path)
        self._store.open()
        logger.debug("NeuroplasticMemoryProvider initialized: db=%s", db_path)

    def shutdown(self) -> None:
        if self._store:
            self._store.close()
            self._store = None

    def system_prompt_block(self) -> str:
        return _SYSTEM_PROMPT

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        lower = query.lower()
        if not any(kw in lower for kw in _PREFETCH_KEYWORDS):
            return ""
        if not self._store:
            return ""
        try:
            s = self._store.stats()
            return (
                f"[Neuroplastic memory status] "
                f"episodes={s['episodes']} "
                f"candidates={s['candidates_total']} "
                f"(staged={s['candidates_staged']}, approved={s['candidates_approved']}) "
                f"adapters={s['adapters']}"
            )
        except Exception as exc:
            logger.debug("prefetch stats error: %s", exc)
            return ""

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        return [_TOOL_SCHEMA]

    def handle_tool_call(self, tool_name: str, args: Dict[str, Any], **kwargs) -> str:
        if tool_name != _TOOL_NAME:
            raise NotImplementedError(f"Unknown tool: {tool_name}")
        if not self._store:
            return json.dumps({"error": "Store not initialized. Call initialize() first."})

        action = args.get("action", "")
        try:
            return self._dispatch(action, args)
        except Exception as exc:
            logger.warning("neuroplastic_memory action=%s error: %s", action, exc)
            return json.dumps({"error": str(exc)})

    # ── Dispatch ─────────────────────────────────────────────────────────────

    def _dispatch(self, action: str, args: Dict[str, Any]) -> str:
        if action == "record_episode":
            return self._record_episode(args)
        if action == "propose_training_candidate":
            return self._propose_candidate(args)
        if action == "list_candidates":
            return self._list_candidates(args)
        if action == "mark_candidate":
            return self._mark_candidate(args)
        if action == "export_dataset":
            return self._export_dataset(args)
        if action == "register_adapter":
            return self._register_adapter(args)
        if action == "list_adapters":
            return self._list_adapters()
        if action == "retrieve_memory":
            return self._retrieve_memory(args)
        if action == "forget_retrieval_term":
            return self._forget_retrieval_term(args)
        return json.dumps({"error": f"Unknown action: {action!r}"})

    def _record_episode(self, args: Dict[str, Any]) -> str:
        summary = args.get("summary", "").strip()
        if not summary:
            return json.dumps({"error": "summary is required for record_episode"})
        eid = self._store.record_episode(
            summary,
            session_id=args.get("session_id") or self._session_id,
            source=args.get("source", ""),
            salience=float(args.get("salience", 0.5)),
            metadata=args.get("metadata") or {},
        )
        return json.dumps({"ok": True, "episode_id": eid})

    def _propose_candidate(self, args: Dict[str, Any]) -> str:
        instruction = args.get("instruction", "").strip()
        output = args.get("output", "").strip()
        if not instruction or not output:
            return json.dumps({"error": "instruction and output are required for propose_training_candidate"})
        cid = self._store.propose_training_candidate(
            instruction=instruction,
            output=output,
            input=args.get("input", ""),
            source_episode_ids=args.get("source_episode_ids") or [],
            notes=args.get("notes", ""),
        )
        return json.dumps({"ok": True, "candidate_id": cid})

    def _list_candidates(self, args: Dict[str, Any]) -> str:
        status = args.get("status")
        candidates = self._store.list_candidates(status=status)
        return json.dumps({"candidates": candidates, "count": len(candidates)})

    def _mark_candidate(self, args: Dict[str, Any]) -> str:
        candidate_id = args.get("candidate_id")
        status = args.get("status", "").strip()
        if candidate_id is None:
            return json.dumps({"error": "candidate_id is required for mark_candidate"})
        if not status:
            return json.dumps({"error": "status is required for mark_candidate"})
        updated = self._store.mark_candidate(int(candidate_id), status)
        if not updated:
            return json.dumps({"error": f"No candidate found with id={candidate_id}"})
        return json.dumps({"ok": True, "candidate_id": candidate_id, "status": status})

    def _export_dataset(self, args: Dict[str, Any]) -> str:
        statuses = args.get("export_statuses") or None
        export_dir_str = args.get("export_dir") or str(
            (self._hermes_home or get_hermes_home()) / "neuroplastic" / "datasets"
        )
        export_dir = Path(export_dir_str)
        out_path = self._store.export_dataset(export_dir, statuses=statuses)
        return json.dumps({"ok": True, "path": str(out_path)})

    def _register_adapter(self, args: Dict[str, Any]) -> str:
        name = args.get("adapter_name", "").strip()
        path = args.get("adapter_path", "").strip()
        if not name or not path:
            return json.dumps({"error": "adapter_name and adapter_path are required for register_adapter"})
        aid = self._store.register_adapter(
            name=name,
            path=path,
            eval_score=args.get("eval_score"),
            status=args.get("adapter_status", "registered"),
            metadata=args.get("metadata") or {},
        )
        return json.dumps({"ok": True, "adapter_id": aid})

    def _list_adapters(self) -> str:
        adapters = self._store.list_adapters()
        return json.dumps({"adapters": adapters, "count": len(adapters)})

    def _retrieve_memory(self, args: Dict[str, Any]) -> str:
        query = args.get("query", "").strip()
        if not query:
            return json.dumps({"error": "query is required for retrieve_memory"})
        namespace = args.get("namespace") or "default"
        limit = int(args.get("limit") or 5)
        hits = self._store.search_retrieval(query, namespace=namespace, limit=limit)
        return json.dumps({"hits": hits, "count": len(hits), "namespace": namespace})

    def _forget_retrieval_term(self, args: Dict[str, Any]) -> str:
        term = args.get("term", "").strip()
        if not term:
            return json.dumps({"error": "term is required for forget_retrieval_term"})
        namespace = args.get("namespace") or "default"
        tombstone_id = self._store.add_retrieval_tombstone(
            term,
            namespace=namespace,
            reason=args.get("reason", ""),
        )
        return json.dumps({"ok": True, "tombstone_id": tombstone_id, "namespace": namespace})

    def get_config_schema(self) -> List[Dict[str, Any]]:
        return []


def register(ctx) -> None:
    """Register NeuroplasticMemoryProvider with the plugin system."""
    ctx.register_memory_provider(NeuroplasticMemoryProvider())
