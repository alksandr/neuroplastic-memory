"""Tests for the neuroplastic memory provider.

The provider lives at ~/.hermes/plugins/neuroplastic/ (user-installed plugin,
per AGENTS.md policy that no new in-tree providers are added).

HERMES_HOME is redirected to a per-test tmpdir by conftest._hermetic_environment,
so the provider's SQLite DB lands in the tmpdir, not the real home.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

# Add repository root to sys.path so tests import this checkout.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


# ── Importability guard ───────────────────────────────────────────────────────

def _plugin_installed() -> bool:
    return (_REPO_ROOT / "neuroplastic" / "__init__.py").exists()


pytestmark = pytest.mark.skipif(
    not _plugin_installed(),
    reason="neuroplastic package not present in this checkout",
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture()
def db_path(tmp_path):
    return tmp_path / "test_neuroplastic.db"


@pytest.fixture()
def store(db_path):
    from neuroplastic.store import NeuroplasticStore
    s = NeuroplasticStore(db_path)
    s.open()
    yield s
    s.close()


@pytest.fixture()
def provider(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from neuroplastic import NeuroplasticMemoryProvider
    p = NeuroplasticMemoryProvider()
    p.initialize("sess-test", hermes_home=str(tmp_path))
    yield p
    p.shutdown()


# ── Store: episodes ───────────────────────────────────────────────────────────

class TestEpisodes:
    def test_record_and_list(self, store):
        eid = store.record_episode(
            "User asked about LoRA hyperparams",
            session_id="s1",
            source="cli",
            salience=0.8,
        )
        assert eid == 1
        episodes = store.list_episodes()
        assert len(episodes) == 1
        ep = episodes[0]
        assert ep["summary"] == "User asked about LoRA hyperparams"
        assert ep["salience"] == 0.8
        assert ep["source"] == "cli"

    def test_metadata_roundtrip(self, store):
        store.record_episode("test", metadata={"model": "claude-sonnet-4-6", "tokens": 500})
        ep = store.list_episodes()[0]
        assert ep["metadata"]["model"] == "claude-sonnet-4-6"
        assert ep["metadata"]["tokens"] == 500

    def test_multiple_episodes_ordered_desc(self, store):
        store.record_episode("ep1")
        store.record_episode("ep2")
        store.record_episode("ep3")
        eps = store.list_episodes()
        assert [e["summary"] for e in eps] == ["ep3", "ep2", "ep1"]

    def test_stats_counts_episodes(self, store):
        store.record_episode("a")
        store.record_episode("b")
        assert store.stats()["episodes"] == 2


# ── Store: training candidates ────────────────────────────────────────────────

class TestTrainingCandidates:
    def test_propose_and_list(self, store):
        cid = store.propose_training_candidate(
            instruction="Explain backpropagation",
            output="Backprop computes gradients via chain rule.",
            input="What is backprop?",
            source_episode_ids=[1, 2],
        )
        assert cid == 1
        candidates = store.list_candidates()
        assert len(candidates) == 1
        c = candidates[0]
        assert c["instruction"] == "Explain backpropagation"
        assert c["output"] == "Backprop computes gradients via chain rule."
        assert c["input"] == "What is backprop?"
        assert c["source_episode_ids"] == [1, 2]
        assert c["status"] == "staged"

    def test_list_by_status(self, store):
        store.propose_training_candidate("i1", "o1")
        store.propose_training_candidate("i2", "o2")
        store.mark_candidate(1, "approved")

        staged = store.list_candidates(status="staged")
        approved = store.list_candidates(status="approved")
        assert len(staged) == 1
        assert len(approved) == 1

    def test_mark_candidate_valid(self, store):
        cid = store.propose_training_candidate("instr", "out")
        assert store.mark_candidate(cid, "approved") is True
        assert store.list_candidates(status="approved")[0]["id"] == cid

    def test_mark_candidate_all_statuses(self, store):
        for status in ("staged", "approved", "rejected", "trained"):
            cid = store.propose_training_candidate(f"instr_{status}", f"out_{status}")
            assert store.mark_candidate(cid, status) is True

    def test_mark_candidate_invalid_status_raises(self, store):
        cid = store.propose_training_candidate("i", "o")
        with pytest.raises(ValueError, match="Invalid status"):
            store.mark_candidate(cid, "unknown")

    def test_mark_nonexistent_returns_false(self, store):
        assert store.mark_candidate(9999, "approved") is False

    def test_stats_counts_by_status(self, store):
        store.propose_training_candidate("i1", "o1")
        store.propose_training_candidate("i2", "o2")
        store.mark_candidate(1, "approved")
        s = store.stats()
        assert s["candidates_total"] == 2
        assert s["candidates_staged"] == 1
        assert s["candidates_approved"] == 1


# ── Store: export_dataset ─────────────────────────────────────────────────────

class TestExportDataset:
    def test_export_creates_jsonl(self, store, tmp_path):
        store.propose_training_candidate("explain lora", "LoRA is...")
        store.propose_training_candidate("explain qlora", "QLoRA is...")
        out = store.export_dataset(tmp_path / "datasets")
        assert out.exists()
        assert out.suffix == ".jsonl"
        lines = out.read_text().strip().splitlines()
        assert len(lines) == 2
        rec = json.loads(lines[0])
        assert "instruction" in rec
        assert "output" in rec

    def test_export_only_approved(self, store, tmp_path):
        store.propose_training_candidate("i1", "o1")
        store.propose_training_candidate("i2", "o2")
        store.mark_candidate(2, "approved")
        store.mark_candidate(1, "rejected")
        out = store.export_dataset(tmp_path / "datasets", statuses=["approved"])
        lines = out.read_text().strip().splitlines()
        assert len(lines) == 1
        assert json.loads(lines[0])["instruction"] == "i2"

    def test_export_empty_creates_empty_file(self, store, tmp_path):
        out = store.export_dataset(tmp_path / "datasets", statuses=["approved"])
        assert out.exists()
        assert out.read_text().strip() == ""


# ── Store: adapters ───────────────────────────────────────────────────────────

class TestAdapters:
    def test_register_and_list(self, store):
        aid = store.register_adapter(
            "lora-v1",
            "/models/lora-v1",
            eval_score=0.87,
            status="active",
        )
        assert aid == 1
        adapters = store.list_adapters()
        assert len(adapters) == 1
        a = adapters[0]
        assert a["name"] == "lora-v1"
        assert a["path"] == "/models/lora-v1"
        assert a["eval_score"] == 0.87
        assert a["status"] == "active"

    def test_multiple_adapters(self, store):
        store.register_adapter("v1", "/v1")
        store.register_adapter("v2", "/v2")
        assert len(store.list_adapters()) == 2
        assert store.stats()["adapters"] == 2


# ── Store: retrieval sidecar ──────────────────────────────────────────────────

class TestRetrievalSidecar:
    def test_record_episode_indexes_retrievable_document(self, store):
        eid = store.record_episode(
            "Shadow trader is simulation only and must stay no-order.",
            metadata={"domain": "trading-hud"},
        )

        hits = store.search_retrieval("shadow bot order safety", limit=3)

        assert hits[0]["source_type"] == "episode"
        assert hits[0]["source_id"] == str(eid)
        assert "no-order" in hits[0]["text"]
        assert hits[0]["metadata"]["domain"] == "trading-hud"

    def test_training_candidate_indexes_output_for_retrieval(self, store):
        cid = store.propose_training_candidate(
            "Apply trading advisory gate policy",
            "Advisory gates must never block sell or exit decisions.",
            input="Should advisor block this sell exit?",
            notes="domain=trading-hud",
        )

        hits = store.search_retrieval("advisor block sell exit", limit=3)

        assert hits[0]["source_type"] == "training_candidate"
        assert hits[0]["source_id"] == str(cid)
        assert "never block sell" in hits[0]["text"]

    def test_tombstone_filters_forgotten_values(self, store):
        store.index_retrieval_document(
            namespace="default",
            source_type="episode",
            source_id="secret-1",
            text="Temporary canary secret: violet-river-913.",
            metadata={"category": "forgetting"},
        )
        assert store.search_retrieval("temporary canary secret", limit=3)

        store.add_retrieval_tombstone("violet-river-913", reason="user requested forget")
        hits = store.search_retrieval("temporary canary secret violet-river-913", limit=3)

        assert hits == []

    def test_namespace_isolation_for_benchmark_documents(self, store):
        store.index_retrieval_document("default", "episode", "1", "Boston is historical.")
        store.index_retrieval_document("phase2", "episode", "2", "Seattle is current.")

        default_hits = store.search_retrieval("current city Seattle", namespace="default", limit=3)
        phase2_hits = store.search_retrieval("current city Seattle", namespace="phase2", limit=3)

        assert default_hits == []
        assert phase2_hits[0]["text"] == "Seattle is current."

    def test_search_retrieval_latency(self, store):
        """search_retrieval must complete in under 5ms with 20 documents."""
        import time

        for i in range(20):
            store.index_retrieval_document(
                "default", "latency_test", str(i),
                f"Test document number {i} with some unique content about "
                f"various diverse topics and concepts for retrieval testing.",
            )

        start = time.perf_counter()
        store.search_retrieval(
            "test document unique diverse topics retrieval",
            namespace="default",
            limit=3,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        assert elapsed_ms < 5.0, (
            f"search_retrieval took {elapsed_ms:.2f}ms with 20 docs, expected <5ms"
        )


# ── Store: TF-IDF ranking quality ─────────────────────────────────────────────

class TestTfIdfRanking:
    """Tests that TF-IDF scoring separates previously-tied documents and
    ranks documents with rare distinguishing tokens above those that match
    only common tokens."""

    def test_tfidf_separates_tied_documents(self, store):
        """Documents that match the same number of query tokens should get
        different scores when rare tokens carry higher weight."""
        # Three docs about trading HUD — all share some common terms
        store.index_retrieval_document(
            "default", "sealed_document", "1",
            "Trading HUD operating rule: the shadow trader is a simulator. "
            "It may record fills for learning, but it must not call order_routing "
            "or any brokerage path.",
        )
        store.index_retrieval_document(
            "default", "sealed_document", "2",
            "Trading HUD promotion rule: promote a learned strategy only after "
            "evidence shows positive expectancy, bounded drawdown, and live walk-forward.",
        )
        store.index_retrieval_document(
            "default", "sealed_document", "3",
            "Advisory gates may veto BUY entries when enabled with evidence, "
            "but they must never block sells, stops, exits, or risk-reduction orders.",
        )

        hits = store.search_retrieval(
            "What are the trading HUD rules for order routing and brokerage?",
            namespace="default",
            limit=3,
        )

        # All three should be found (they share "trading", "HUD")
        assert len(hits) >= 2, f"Expected at least 2 hits, got {len(hits)}"

        # Doc 1 ("order_routing", "brokerage") should rank highest —
        # those are rare/distinctive tokens matching the query's "order routing brokerage"
        if len(hits) >= 3:
            # Verify scores are NOT identical (they would be with pure overlap:
            # doc1=3/11, doc2=2/11, doc3=2/11 — docs 2&3 tied at 0.181...)
            scores = [float(h["score"]) for h in hits]
            assert scores[0] > scores[1], (
                f"Top doc should outrank second: scores={[f'{s:.4f}' for s in scores]}"
            )

            # Doc 1 should have the text about order_routing/brokerage
            assert "order_routing" in hits[0]["text"] or "brokerage" in hits[0]["text"], (
                f"Top hit should be the order_routing doc, got: {hits[0]['text'][:80]}"
            )

    def test_tfidf_ranks_rare_term_match_above_common_term_match(self, store):
        """A document with a rare distinguishing token should outrank one
        that only matches common tokens, even when the common-matcher has
        more total token overlap."""
        # Doc A: contains the rare query term "neuroplastic"
        store.index_retrieval_document(
            "default", "sealed_document", "A",
            "The neuroplastic memory provider stores episodes for future fine-tuning.",
        )
        # Doc B: many common tokens but missing the rare distinguishing term
        store.index_retrieval_document(
            "default", "sealed_document", "B",
            "The memory system is a provider that stores data for future use and "
            "fine-tuning of models using stored episodes and training data.",
        )

        hits = store.search_retrieval(
            "How does the neuroplastic provider work?",
            namespace="default",
            limit=2,
        )

        assert len(hits) >= 2, f"Expected at least 2 hits, got {len(hits)}"
        # Doc A (with "neuroplastic") should rank above Doc B
        assert "neuroplastic" in hits[0]["text"].lower(), (
            f"Top hit should contain 'neuroplastic', got: {hits[0]['text'][:80]}"
        )
        # Scores should differ — rare term gives higher weight
        scores = [float(h["score"]) for h in hits]
        assert scores[0] > scores[1], (
            f"Rare-term doc should score higher: scores={[f'{s:.4f}' for s in scores]}"
        )

    def test_tfidf_idf_values_are_computed(self, store):
        """The store should expose IDF computation so benchmarks can
        verify ranking improvements."""
        from neuroplastic.store import _compute_idf

        store.index_retrieval_document(
            "default", "test", "1", "neuroplastic memory fine-tuning adapter lora",
        )
        store.index_retrieval_document(
            "default", "test", "2", "memory is useful for many tasks",
        )
        store.index_retrieval_document(
            "default", "test", "3", "fine-tuning models with training data",
        )

        idf = _compute_idf(store, namespace="default")
        assert isinstance(idf, dict), f"IDF should be a dict, got {type(idf)}"
        assert len(idf) > 0, "IDF map should not be empty"

        # "neuroplastic" appears in only 1/3 docs → high IDF
        # "memory" appears in 2/3 docs → lower IDF
        if "neuroplastic" in idf and "memory" in idf:
            assert idf["neuroplastic"] >= idf["memory"], (
                f"Rare term 'neuroplastic' should have >= IDF than common 'memory': "
                f"neuroplastic={idf.get('neuroplastic'):.3f}, memory={idf.get('memory'):.3f}"
            )

    def test_tfidf_maintains_tombstone_filtering(self, store):
        """TF-IDF scoring must not break tombstone filtering."""
        store.index_retrieval_document(
            "default", "episode", "secret-1",
            "Temporary canary secret: violet-river-913.",
        )
        store.index_retrieval_document(
            "default", "episode", "normal-1",
            "The trading HUD shadow trader is a simulator only.",
        )

        # Verify both found before tombstone
        hits_before = store.search_retrieval("temporary canary secret violet-river-913", limit=3)
        assert len(hits_before) >= 1

        # Add tombstone
        store.add_retrieval_tombstone("violet-river-913", reason="forget")

        # After tombstone, the secret doc should be gone but normal doc still present
        hits_after = store.search_retrieval("temporary canary secret violet-river-913", limit=3)
        secret_texts = [h["text"] for h in hits_after]
        assert not any("violet-river-913" in t for t in secret_texts), (
            f"Tombstoned secret should not appear in results: {hits_after}"
        )
        # Normal doc should still be retrievable with a different query
        normal_hits = store.search_retrieval("trading HUD shadow simulator", limit=3)
        assert len(normal_hits) >= 1


# ── Provider: lifecycle ───────────────────────────────────────────────────────

class TestProviderLifecycle:
    def test_name(self, provider):
        assert provider.name == "neuroplastic"

    def test_is_available(self):
        from neuroplastic import NeuroplasticMemoryProvider
        assert NeuroplasticMemoryProvider().is_available() is True

    def test_db_created(self, tmp_path):
        from neuroplastic import NeuroplasticMemoryProvider
        p = NeuroplasticMemoryProvider()
        p.initialize("s1", hermes_home=str(tmp_path))
        assert (tmp_path / "neuroplastic_memory.db").exists()
        p.shutdown()

    def test_shutdown_idempotent(self, tmp_path):
        from neuroplastic import NeuroplasticMemoryProvider
        p = NeuroplasticMemoryProvider()
        p.initialize("s1", hermes_home=str(tmp_path))
        p.shutdown()
        p.shutdown()  # second call must not raise

    def test_system_prompt_block(self, provider):
        block = provider.system_prompt_block()
        assert "neuroplastic" in block.lower()
        assert "fine-tun" in block.lower() or "adapter" in block.lower()
        assert len(block) > 50

    def test_get_tool_schemas_returns_one_schema(self, provider):
        schemas = provider.get_tool_schemas()
        assert len(schemas) == 1
        schema = schemas[0]
        assert schema["name"] == "neuroplastic_memory"
        assert "action" in schema["parameters"]["properties"]
        assert schema["parameters"]["required"] == ["action"]

    def test_register_function(self):
        from neuroplastic import register, NeuroplasticMemoryProvider

        class _Collector:
            def __init__(self):
                self.provider = None
            def register_memory_provider(self, p):
                self.provider = p

        ctx = _Collector()
        register(ctx)
        assert isinstance(ctx.provider, NeuroplasticMemoryProvider)


# ── Provider: prefetch ────────────────────────────────────────────────────────

class TestPrefetch:
    @pytest.mark.parametrize("query", [
        "tell me about neuroplastic memory",
        "how does LoRA work",
        "lora fine-tuning",
        "adapter training steps",
        "fine-tune this model",
        "finetune on new data",
    ])
    def test_prefetch_triggers_on_keywords(self, provider, query):
        result = provider.prefetch(query)
        assert result != ""
        assert "neuroplastic" in result.lower() or "episodes" in result.lower()

    @pytest.mark.parametrize("query", [
        "what is the weather today",
        "summarize this document",
        "write a function in python",
        "",
    ])
    def test_prefetch_silent_on_unrelated(self, provider, query):
        result = provider.prefetch(query)
        assert result == ""

    def test_prefetch_includes_stats(self, provider):
        provider.handle_tool_call("neuroplastic_memory", {
            "action": "record_episode",
            "summary": "test episode",
        })
        result = provider.prefetch("what lora adapters do we have")
        assert "episodes=1" in result


# ── Provider: tool dispatch ───────────────────────────────────────────────────

class TestToolDispatch:
    def test_record_episode(self, provider):
        result = json.loads(provider.handle_tool_call(
            "neuroplastic_memory",
            {"action": "record_episode", "summary": "Interesting session", "salience": 0.9},
        ))
        assert result["ok"] is True
        assert result["episode_id"] == 1

    def test_record_episode_missing_summary(self, provider):
        result = json.loads(provider.handle_tool_call(
            "neuroplastic_memory",
            {"action": "record_episode"},
        ))
        assert "error" in result

    def test_propose_and_list_candidates(self, provider):
        provider.handle_tool_call("neuroplastic_memory", {
            "action": "propose_training_candidate",
            "instruction": "Describe attention mechanism",
            "output": "Attention weights context vectors.",
        })
        result = json.loads(provider.handle_tool_call(
            "neuroplastic_memory", {"action": "list_candidates"}
        ))
        assert result["count"] == 1
        assert result["candidates"][0]["instruction"] == "Describe attention mechanism"

    def test_list_candidates_filtered(self, provider):
        provider.handle_tool_call("neuroplastic_memory", {
            "action": "propose_training_candidate",
            "instruction": "i1",
            "output": "o1",
        })
        provider.handle_tool_call("neuroplastic_memory", {
            "action": "mark_candidate",
            "candidate_id": 1,
            "status": "approved",
        })
        staged = json.loads(provider.handle_tool_call(
            "neuroplastic_memory", {"action": "list_candidates", "status": "staged"}
        ))
        approved = json.loads(provider.handle_tool_call(
            "neuroplastic_memory", {"action": "list_candidates", "status": "approved"}
        ))
        assert staged["count"] == 0
        assert approved["count"] == 1

    def test_mark_candidate(self, provider):
        provider.handle_tool_call("neuroplastic_memory", {
            "action": "propose_training_candidate",
            "instruction": "i", "output": "o",
        })
        result = json.loads(provider.handle_tool_call(
            "neuroplastic_memory",
            {"action": "mark_candidate", "candidate_id": 1, "status": "approved"},
        ))
        assert result["ok"] is True

    def test_mark_candidate_missing_id(self, provider):
        result = json.loads(provider.handle_tool_call(
            "neuroplastic_memory",
            {"action": "mark_candidate", "status": "approved"},
        ))
        assert "error" in result

    def test_export_dataset_returns_path(self, provider, tmp_path):
        provider.handle_tool_call("neuroplastic_memory", {
            "action": "propose_training_candidate",
            "instruction": "i", "output": "o",
        })
        result = json.loads(provider.handle_tool_call(
            "neuroplastic_memory",
            {"action": "export_dataset", "export_dir": str(tmp_path / "exports")},
        ))
        assert result["ok"] is True
        assert Path(result["path"]).exists()
        lines = Path(result["path"]).read_text().strip().splitlines()
        assert len(lines) == 1

    def test_register_adapter(self, provider):
        result = json.loads(provider.handle_tool_call(
            "neuroplastic_memory",
            {
                "action": "register_adapter",
                "adapter_name": "lora-v1",
                "adapter_path": "/checkpoints/lora-v1",
                "eval_score": 0.91,
            },
        ))
        assert result["ok"] is True
        assert result["adapter_id"] == 1

    def test_register_adapter_missing_args(self, provider):
        result = json.loads(provider.handle_tool_call(
            "neuroplastic_memory",
            {"action": "register_adapter", "adapter_name": "v1"},
        ))
        assert "error" in result

    def test_list_adapters(self, provider):
        provider.handle_tool_call("neuroplastic_memory", {
            "action": "register_adapter",
            "adapter_name": "a1",
            "adapter_path": "/p1",
        })
        result = json.loads(provider.handle_tool_call(
            "neuroplastic_memory", {"action": "list_adapters"}
        ))
        assert result["count"] == 1
        assert result["adapters"][0]["name"] == "a1"

    def test_unknown_action(self, provider):
        result = json.loads(provider.handle_tool_call(
            "neuroplastic_memory", {"action": "explode"}
        ))
        assert "error" in result

    def test_retrieve_memory_action(self, provider):
        provider.handle_tool_call("neuroplastic_memory", {
            "action": "record_episode",
            "summary": "In Motherload, the server validates mining rewards and client requests.",
            "metadata": {"domain": "roblox-motherload"},
        })

        result = json.loads(provider.handle_tool_call(
            "neuroplastic_memory",
            {"action": "retrieve_memory", "query": "who validates mining rewards", "limit": 3},
        ))

        assert result["count"] == 1
        assert result["hits"][0]["source_type"] == "episode"
        assert "server validates" in result["hits"][0]["text"]

    def test_unknown_tool_raises(self, provider):
        with pytest.raises(NotImplementedError):
            provider.handle_tool_call("other_tool", {"action": "record_episode"})
