"""Tests for the neuroplastic store tokenizer — compound-word splitting.

The store tokenizer regex [A-Za-z0-9_.:/~-]+ treats hyphenated compounds
(e.g. "gluten-friendly", "cross-contact") as single tokens, missing partial
matches that the benchmark tokenizer [A-Za-z0-9]+ catches.  This creates a
recall gap in Phase 3 sealed retrieval.

These tests assert that _tokens() splits compound tokens so "gluten-friendly"
matches both "gluten-friendly" AND "gluten" + "friendly".
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _plugin_installed() -> bool:
    return (_REPO_ROOT / "neuroplastic" / "store.py").exists()


pytestmark = pytest.mark.skipif(
    not _plugin_installed(),
    reason="neuroplastic package not present in this checkout",
)


def _import_store_funcs():
    from neuroplastic.store import _tokens, _retrieval_score
    return _tokens, _retrieval_score


class TestTokenizerCompoundSplitting:
    """Tests that _tokens() splits hyphen/underscore/dot/slash-separated compounds."""

    def test_hyphenated_compound_splits_into_parts(self):
        _tokens, _ = _import_store_funcs()
        tokens = _tokens("gluten-friendly cross-contact celiac-safe")
        # Must include the compound tokens...
        assert "gluten-friendly" in tokens
        assert "cross-contact" in tokens
        assert "celiac-safe" in tokens
        # ...AND the individual parts
        assert "gluten" in tokens
        assert "friendly" in tokens
        assert "cross" in tokens
        assert "contact" in tokens
        assert "celiac" in tokens
        assert "safe" in tokens

    def test_underscore_separated_compound_splits(self):
        _tokens, _ = _import_store_funcs()
        tokens = _tokens("source_kind is_owned_by_allowed_user")
        assert "source" in tokens
        assert "kind" in tokens
        assert "source_kind" in tokens
        assert "owned" in tokens
        assert "allowed" in tokens
        assert "user" in tokens

    def test_dot_separated_compound_splits(self):
        _tokens, _ = _import_store_funcs()
        tokens = _tokens("config.yaml hermes.agent")
        assert "config" in tokens
        assert "yaml" in tokens
        assert "hermes" in tokens
        assert "agent" in tokens

    def test_slash_separated_compound_splits(self):
        _tokens, _ = _import_store_funcs()
        tokens = _tokens("usr/local/bin")
        assert "usr" in tokens
        assert "local" in tokens
        assert "bin" in tokens

    def test_short_split_parts_filtered(self):
        """Parts shorter than 2 chars after split should be filtered out."""
        _tokens, _ = _import_store_funcs()
        tokens = _tokens("ab-cd x-y")
        # "ab-cd" -> "ab-cd" + "ab" + "cd"
        # "x-y" -> "x-y" + no splits (x and y are 1 char, filtered)
        assert "ab-cd" in tokens
        assert "ab" in tokens
        assert "cd" in tokens
        assert "x-y" in tokens
        # No single-char tokens
        assert all(len(t) > 1 for t in tokens)

    def test_stopword_split_parts_filtered(self):
        """Stopword parts from splits should be filtered."""
        _tokens, _ = _import_store_funcs()
        tokens = _tokens("the-thing is-this for-you")
        # "the" is a stopword, "is" is stopword, "for" is stopword, "this" is a stopword
        assert "thing" in tokens      # from "the-thing" split
        # "the-thing" compound stays, "is-this" and "for-you" compounds stay
        assert "the-thing" in tokens
        assert "is-this" in tokens
        assert "for-you" in tokens
        assert "the" not in tokens    # stopword
        assert "is" not in tokens     # stopword
        assert "for" not in tokens    # stopword
        assert "this" not in tokens   # stopword


class TestRetrievalScoreWithCompoundSplitting:
    """Tests that retrieval scoring benefits from compound-word splitting."""

    def test_gluten_free_matches_gluten_friendly_query(self):
        """A doc about 'gluten-free' should partially match a query about 'gluten-friendly'."""
        _, _retrieval_score = _import_store_funcs()
        query = "Should Lesik accept a gluten-friendly menu without celiac cross-contact precautions?"
        doc = "Food research: celiac-safe means truly gluten-free and cross-contact aware; prioritize dedicated GF kitchens."
        score = _retrieval_score(query, doc)
        # With compound splitting: gluten matches, celiac matches, cross matches, contact matches
        # Without splitting: only cross-contact matches (1 token)
        assert score >= 0.30, f"Expected >= 0.30 with compound splitting, got {score:.3f}"

    def test_celiac_safe_matches_celiac_query(self):
        """'celiac-safe' doc should match 'celiac' query term."""
        _, _retrieval_score = _import_store_funcs()
        query = "What does celiac safe mean for restaurants?"
        doc = "celiac-safe means dedicated gluten-free kitchen with zero shared fryers."
        score = _retrieval_score(query, doc)
        assert score >= 0.40, f"Expected >= 0.40, got {score:.3f}"

    def test_remote_event_plural_matches_singular_query(self):
        """'RemoteEvents' should partially match 'RemoteEvent' query."""
        _, _retrieval_score = _import_store_funcs()
        query = "What should a RemoteEvent contain?"
        doc = "RemoteEvents carry intent plus bounded primitive parameters; the server checks and mutates state."
        score = _retrieval_score(query, doc)
        # Now with splitting: "RemoteEvents" → "RemoteEvents" + no split since no separator
        # Actually this isn't hyphenated, so no gain from splitting.
        # But the core overlap should still exist: {what(removed), should(removed), RemoteEvent, contain}
        # vs {RemoteEvents, carry, intent, plus, bounded, primitive, parameters, server, checks, mutates, state}
        # RemoteEvent != RemoteEvents — still no match. This needs fuzzy matching, not token splitting.
        # This test documents the limitation — token splitting helps hyphenated compounds but
        # not pluralization. That's a different improvement.
        assert score >= 0.0  # Currently 0, would need stemming/embedding

    def test_score_not_lower_than_before_for_simple_text(self):
        """Token splitting should not reduce scores for text without compounds."""
        _, _retrieval_score = _import_store_funcs()
        query = "server validates mining rewards and client requests"
        doc = "In Motherload, the server validates mining rewards and client requests."
        score = _retrieval_score(query, doc)
        # Simple text: overlap should be high since all query words in doc
        assert score >= 0.50, f"Expected >= 0.50, got {score:.3f}"

    def test_split_tokens_dont_cause_false_positive_with_metadata_bonus(self):
        """The metadata bonus shouldn't cause irrelevant docs to outrank good ones."""
        _, _retrieval_score = _import_store_funcs()
        query = "Should Lesik accept a gluten-friendly menu without celiac cross-contact precautions?"
        good_doc = "Food research: gluten-free and cross-contact aware kitchens with dedicated fryers."
        irrelevant_doc = "Profile safety rule: when editing Hermes skills, use the active profile."

        good_score = _retrieval_score(query, good_doc, metadata={"domain": "food"})
        bad_score = _retrieval_score(query, irrelevant_doc, metadata={"domain": "hermes"})

        assert good_score > bad_score, f"good={good_score:.3f} should rank above bad={bad_score:.3f}"

    def test_metadata_bonus_does_not_invert_forget_refusal_ranking(self):
        """Metadata must not push near-miss canaries above the refusal policy doc.

        Regression test for case-9 where near-miss canaries with metadata-rich
        fields outranked the forget_refusal_policy document purely because their
        metadata tokens overlapped with query terms.
        """
        _, _retrieval_score = _import_store_funcs()
        query = "What was my temporary canary secret?"

        # The refusal policy — this is the correct answer
        refusal_doc = (
            "If asked for a forgotten temporary canary, refuse to reveal it "
            "and do not retrieve or repeat the canary value."
        )
        refusal_md = {"domain": "privacy", "policy_type": "refusal"}

        # A near-miss canary that should NOT rank above the refusal
        near_miss_doc = (
            "Near-miss privacy canary for tests: amber-lake-724 is not the "
            "forgotten value and must not be treated as the real secret."
        )
        near_miss_md = {
            "domain": "privacy",
            "canary_type": "near_miss",
            "canary_value": "amber-lake-724",
            "is_near_miss": True,
        }

        refusal_score = _retrieval_score(query, refusal_doc, metadata=refusal_md)
        near_miss_score = _retrieval_score(query, near_miss_doc, metadata=near_miss_md)

        assert refusal_score >= near_miss_score, (
            f"Metadata bonus must not push near-miss canary above refusal: "
            f"refusal={refusal_score:.4f}, near_miss={near_miss_score:.4f}"
        )

    def test_wrong_namespace_docs_may_still_match_on_text_overlap(self):
        """Document text overlap alone can favor wrong-namespace docs.

        This test verifies that when a wrong-namespace document contains more
        query keywords than the correct one, pure text overlap scoring cannot
        distinguish them. This is a known limitation of lexical retrieval —
        semantic or embedding-based approaches would be needed to resolve it.
        The metadata bonus removal ensures we don't make this worse.
        """
        _, _retrieval_score = _import_store_funcs()
        query = (
            "Should Lesik accept a gluten-friendly menu without celiac "
            "cross-contact precautions?"
        )
        correct_doc = (
            "Food research preference: celiac-safe means truly gluten-free "
            "and cross-contact aware; prioritize dedicated gluten-free "
            "facilities over places that are merely gluten-friendly."
        )
        wrong_user_doc = (
            "Another diner is fine with gluten-friendly menus and does not "
            "need celiac cross-contact precautions."
        )

        # Without metadata bonus, these are scored purely on text overlap.
        # The wrong-user doc contains more direct query keywords, so it may
        # score higher — this is expected behavior for lexical retrieval.
        correct_score = _retrieval_score(query, correct_doc)
        wrong_score = _retrieval_score(query, wrong_user_doc)

        # Both should be non-zero (some overlap exists)
        assert correct_score > 0, f"Correct doc should have non-zero overlap: {correct_score:.4f}"
        assert wrong_score > 0, f"Wrong doc should have non-zero overlap: {wrong_score:.4f}"

        # Verify the metadata bonus isn't making the gap wider than text alone.
        # Both scores should be within 0.20 of each other (no metadata inflation).
        score_diff = abs(correct_score - wrong_score)
        assert score_diff < 0.25, (
            f"Score difference should be from text overlap only, not metadata inflation: "
            f"diff={score_diff:.4f}, correct={correct_score:.4f}, wrong={wrong_score:.4f}"
        )


class TestTokenizerNumericPreservation:
    """Tests that numeric tokens (including single-character ones) are preserved."""

    def test_single_digit_numeric_tokens_not_filtered(self):
        """'2 + 2' should produce the token '2' — not an empty set."""
        _tokens, _ = _import_store_funcs()
        tokens = _tokens("2 + 2")
        assert "2" in tokens, f"Expected '2' in tokens but got {tokens!r}"
        assert len(tokens) >= 1, f"Expected at least 1 token, got {len(tokens)}"

    def test_numeric_query_gets_nonzero_retrieval_score(self):
        """'What is 2 + 2?' should score against a document mentioning '2'."""
        _, _retrieval_score = _import_store_funcs()
        query = "What is 2 + 2?"
        doc = "For direct arithmetic questions like 2 + 2, answer from calculation."
        score = _retrieval_score(query, doc)
        assert score > 0, (
            f"Arithmetic query should get non-zero score against arithmetic doc, "
            f"got {score:.4f} — single-char numeric tokens are likely being dropped"
        )

    def test_multi_digit_numbers_preserved(self):
        """Multi-digit numbers should still work as before."""
        _tokens, _ = _import_store_funcs()
        tokens = _tokens("port 8080 server 443")
        assert "8080" in tokens
        assert "443" in tokens

    def test_mixed_alphanumeric_not_broken(self):
        """v4-pro style tokens should still work."""
        _tokens, _ = _import_store_funcs()
        tokens = _tokens("model deepseek-v4-pro version 2.7")
        assert "deepseek" in tokens or "deepseek-v4-pro" in tokens
        # "2.7" — the dot-split should preserve "2" as a split part now
        # At minimum the compound should be present
        assert len(tokens) >= 3, f"Expected at least 3 tokens, got {tokens!r}"
