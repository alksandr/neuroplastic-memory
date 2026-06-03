"""Regression tests for reviewer feedback: semantic recall, plasticity, and decoupling."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


@pytest.fixture()
def store(tmp_path):
    from neuroplastic.store import NeuroplasticStore

    s = NeuroplasticStore(tmp_path / "memory.db")
    s.open()
    yield s
    s.close()


def test_semantic_retrieval_hits_paraphrase_without_keyword_overlap(store):
    """Memory recall should not be lexical-only.

    The query intentionally avoids the document's distinctive terms. A vector-ish
    semantic sidecar should bridge celiac ↔ gluten-free and cross-contact ↔
    contamination.
    """
    store.index_retrieval_document(
        "default",
        "episode",
        "diet-1",
        "User needs celiac-safe restaurants and asks staff about cross-contact.",
        metadata={"salience": 0.5},
    )

    hits = store.search_retrieval(
        "where can I eat gluten free without contamination",
        namespace="default",
        limit=3,
    )

    assert hits, "semantic paraphrase should retrieve the celiac/cross-contact memory"
    assert hits[0]["source_id"] == "diet-1"
    assert hits[0]["score_components"]["semantic"] > 0


def test_salience_boosts_ranking_when_relevance_is_otherwise_similar(store):
    store.index_retrieval_document(
        "default", "episode", "low", "Remember project deployment preference: use Vercel.",
        metadata={"salience": 0.1},
    )
    store.index_retrieval_document(
        "default", "episode", "high", "Remember project deployment preference: use Railway.",
        metadata={"salience": 0.95},
    )

    hits = store.search_retrieval("project deployment preference", namespace="default", limit=2)

    assert [h["source_id"] for h in hits] == ["high", "low"]
    assert hits[0]["score_components"]["salience_multiplier"] > hits[1]["score_components"]["salience_multiplier"]


def test_retrieval_reinforces_access_count_and_salience(store):
    store.index_retrieval_document(
        "default", "episode", "reinforce-me", "Roblox remotes must validate server-side.",
        metadata={"salience": 0.2},
    )

    first = store.search_retrieval("roblox server validation", limit=1)[0]
    second = store.search_retrieval("roblox server validation", limit=1)[0]

    assert second["metadata"]["access_count"] == first["metadata"].get("access_count", 0) + 1
    assert second["metadata"]["salience"] > first["metadata"]["salience"]


def test_tombstone_suppresses_semantic_paraphrase_too(store):
    store.index_retrieval_document(
        "default", "episode", "secret-diet", "Private canary: user has celiac disease.",
        metadata={"salience": 0.8},
    )
    store.add_retrieval_tombstone("gluten free", reason="semantic forget probe")

    hits = store.search_retrieval("gluten free restaurants", limit=3)

    assert not any(h["source_id"] == "secret-diet" for h in hits)


def test_provider_import_does_not_require_hermes_agent_on_pythonpath():
    """The package should import without Hermes Agent internals installed.

    Integration still needs Hermes at runtime, but standalone tests/docs should
    not require agent.memory_provider just to import the package.
    """
    code = "import neuroplastic; print(neuroplastic.NeuroplasticMemoryProvider().name)"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(_REPO_ROOT),
        env={"PYTHONPATH": str(_REPO_ROOT)},
        text=True,
        capture_output=True,
        check=False,
    )

    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "neuroplastic"
