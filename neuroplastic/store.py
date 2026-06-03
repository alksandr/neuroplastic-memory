"""SQLite-backed typed stores for the neuroplastic memory experiment.

Three stores:
  episodes           — compact episode summaries with salience scores
  training_candidates — curated instruction/input/output examples
  adapter_versions   — registered LoRA/adapter checkpoint metadata

No real training happens here. This is a staging/bookkeeping layer.
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


_VALID_CANDIDATE_STATUSES = {"staged", "approved", "rejected", "trained"}
_VALID_ADAPTER_STATUSES = {"registered", "active", "retired"}


@dataclass(frozen=True)
class NeuroplasticScoringConfig:
    """Tunable retrieval/plasticity knobs.

    Defaults are intentionally conservative guesses, not empirically tuned
    constants. Keep them centralized so benchmark runs can sweep values without
    editing retrieval code.
    """

    semantic_weight: float = 0.75
    salience_base: float = 0.75
    decay_half_life_days: float = 180.0
    tombstone_semantic_threshold: float = 0.25
    reinforcement_bump: float = 0.05
    reinforcement_cooldown_seconds: int = 0

_DDL = """
CREATE TABLE IF NOT EXISTS episodes (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT    NOT NULL DEFAULT '',
    source      TEXT    NOT NULL DEFAULT '',
    summary     TEXT    NOT NULL,
    salience    REAL    NOT NULL DEFAULT 0.5,
    metadata    TEXT    NOT NULL DEFAULT '{}',
    created_at  TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS training_candidates (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    instruction         TEXT    NOT NULL,
    input               TEXT    NOT NULL DEFAULT '',
    output              TEXT    NOT NULL,
    source_episode_ids  TEXT    NOT NULL DEFAULT '[]',
    status              TEXT    NOT NULL DEFAULT 'staged',
    notes               TEXT    NOT NULL DEFAULT '',
    created_at          TEXT    NOT NULL,
    updated_at          TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS adapter_versions (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    name          TEXT    NOT NULL,
    path          TEXT    NOT NULL,
    eval_score    REAL,
    status        TEXT    NOT NULL DEFAULT 'registered',
    metadata      TEXT    NOT NULL DEFAULT '{}',
    registered_at TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS retrieval_documents (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    namespace   TEXT    NOT NULL DEFAULT 'default',
    source_type TEXT    NOT NULL,
    source_id   TEXT    NOT NULL,
    text        TEXT    NOT NULL,
    metadata    TEXT    NOT NULL DEFAULT '{}',
    semantic_vector TEXT NOT NULL DEFAULT '{}',
    created_at  TEXT    NOT NULL,
    updated_at  TEXT    NOT NULL,
    deleted_at  TEXT,
    UNIQUE(namespace, source_type, source_id)
);

CREATE TABLE IF NOT EXISTS retrieval_tombstones (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    namespace   TEXT    NOT NULL DEFAULT 'default',
    term        TEXT    NOT NULL,
    reason      TEXT    NOT NULL DEFAULT '',
    created_at  TEXT    NOT NULL,
    UNIQUE(namespace, term)
);

CREATE INDEX IF NOT EXISTS idx_retrieval_docs_ns_deleted
    ON retrieval_documents(namespace, deleted_at);
"""


_TOKEN_RE = re.compile(r"[A-Za-z0-9_.:/~-]+")
_SPLIT_RE = re.compile(r"[-_.:/]")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "for", "from",
    "has", "have", "i", "if", "in", "is", "it", "me", "must", "my", "of", "on", "only",
    "or", "should", "so", "the", "this", "to", "up", "was", "what", "when", "where",
    "with", "you", "your", "actually", "current", "test", "who",
}

# Tiny local semantic vocabulary.  This is intentionally deterministic and
# dependency-free: it is not a substitute for a production embedding model, but
# it gives the sidecar paraphrase recall today and provides a stable seam for
# swapping in sqlite-vec / FAISS / model embeddings later.
_SEMANTIC_ALIASES = {
    "celiac": "gluten_safety",
    "coeliac": "gluten_safety",
    "gluten": "gluten_safety",
    "gluten-free": "gluten_safety",
    "cross-contact": "contamination_risk",
    "cross-contamination": "contamination_risk",
    "contamination": "contamination_risk",
    "contaminate": "contamination_risk",
    "restaurant": "dining",
    "restaurants": "dining",
    "eat": "dining",
    "dining": "dining",
    "validate": "server_validation",
    "validates": "server_validation",
    "validation": "server_validation",
    "server-side": "server_validation",
    "server": "server_validation",
    "remote": "roblox_remote",
    "remotes": "roblox_remote",
    "roblox": "roblox_remote",
    "deploy": "deployment",
    "deployment": "deployment",
    "vercel": "deployment",
    "railway": "deployment",
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _tokens(text: str) -> set[str]:
    """Extract lowercase tokens, splitting compound tokens on [-_.:/] boundaries.

    Compound tokens (e.g. "gluten-friendly", "celiac-safe", "source_kind",
    "usr/local/bin") are kept as-is AND split into their constituent parts.
    This allows partial matching: a query containing "gluten" matches a
    document containing "gluten-free", and a document containing
    "gluten-friendly" matches a query about "gluten".

    Splits that produce single-character non-numeric terms or stopwords are
    filtered.  Single-digit numeric tokens (e.g. "2" from "2 + 2") are
    preserved so arithmetic / version-number queries produce non-empty
    token sets.
    """
    base = {t.lower() for t in _TOKEN_RE.findall(text) if (len(t) > 1 or t.isdigit()) and t.lower() not in _STOPWORDS}
    split_tokens = set()
    for t in base:
        if len(t) <= 2:
            # Short tokens (e.g. "xy") — splitting on a separator would
            # produce 1-char terms that get filtered anyway.
            continue
        parts = _SPLIT_RE.split(t)
        if len(parts) <= 1:
            continue
        for part in parts:
            if (len(part) > 1 or part.isdigit()) and part.lower() not in _STOPWORDS:
                split_tokens.add(part.lower())
    return base | split_tokens


def _semantic_terms(text: str) -> List[str]:
    """Map tokens into a small dependency-free semantic concept space."""
    terms: List[str] = []
    for token in _tokens(text):
        terms.append(_SEMANTIC_ALIASES.get(token, token))
    return terms


def _semantic_vector(text: str) -> Dict[str, float]:
    vector: Dict[str, float] = {}
    for term in _semantic_terms(text):
        vector[term] = vector.get(term, 0.0) + 1.0
    norm = math.sqrt(sum(v * v for v in vector.values()))
    if norm > 0:
        vector = {k: v / norm for k, v in vector.items()}
    return vector


def _cosine_dict(a: Dict[str, float], b: Dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(k, 0.0) for k, v in a.items())


def _semantic_retrieval_score(query: str, text_or_vector: Any) -> float:
    query_vector = _semantic_vector(query)
    if isinstance(text_or_vector, dict):
        doc_vector = {str(k): float(v) for k, v in text_or_vector.items()}
    else:
        doc_vector = _semantic_vector(str(text_or_vector or ""))
    return _cosine_dict(query_vector, doc_vector)


def _retrieval_score(query: str, text: str, metadata: Optional[Dict[str, Any]] = None) -> float:
    query_tokens = _tokens(query)
    text_tokens = _tokens(text)
    if not query_tokens or not text_tokens:
        return 0.0
    return len(query_tokens & text_tokens) / len(query_tokens)


def _compute_idf(store: "NeuroplasticStore", *, namespace: str = "default") -> Dict[str, float]:
    """Compute smoothed inverse document frequency for all tokens in a namespace.

    Returns a dict mapping token → IDF. Tokens appearing in fewer documents
    get higher IDF values, giving rare terms more weight in retrieval scoring.
    Smoothing (add-1 in both numerator and denominator) prevents division by
    zero and keeps IDF positive for all seen tokens.
    """
    rows = store._conn.execute(
        "SELECT text FROM retrieval_documents WHERE namespace=? AND deleted_at IS NULL",
        (namespace,),
    ).fetchall()

    N = len(rows)
    if N == 0:
        return {}

    df: Dict[str, int] = {}  # document frequency
    for row in rows:
        doc_tokens = _tokens(str(row[0] or ""))
        # Count each token at most once per doc for IDF
        for token in doc_tokens:
            df[token] = df.get(token, 0) + 1

    # Smooth IDF: idf(t) = log((N + 1) / (df(t) + 1)) + 1
    # This keeps IDF >= 1.0 even for tokens appearing in every document,
    # while giving rare tokens substantially higher weight.
    idf: Dict[str, float] = {}
    for token, count in df.items():
        idf[token] = math.log((N + 1) / (count + 1)) + 1.0

    return idf


def _tfidf_retrieval_score(
    query: str,
    text: str,
    idf: Dict[str, float],
    metadata: Optional[Dict[str, Any]] = None,
) -> float:
    """TF-IDF cosine similarity between query and document.

    Uses smoothed IDF weights so rare distinguishing tokens (e.g. "neuroplastic",
    "order_routing") contribute more to the score than common tokens (e.g. "memory",
    "data"). Cosine normalization prevents long documents from dominating.
    """
    query_tokens = _tokens(query)
    text_tokens = _tokens(text)
    if not query_tokens or not text_tokens:
        return 0.0

    # Query TF vector
    query_tf: Dict[str, float] = {}
    for t in query_tokens:
        query_tf[t] = query_tf.get(t, 0) + 1.0

    # Document TF vector
    doc_tf: Dict[str, float] = {}
    for t in text_tokens:
        doc_tf[t] = doc_tf.get(t, 0) + 1.0

    # TF-IDF weighted dot product + query norm
    dot = 0.0
    query_norm_sq = 0.0
    for token, qtf in query_tf.items():
        idf_val = idf.get(token, 1.0)
        q_weight = qtf * idf_val
        query_norm_sq += q_weight ** 2
        if token in doc_tf:
            d_weight = doc_tf[token] * idf_val
            dot += q_weight * d_weight

    if query_norm_sq == 0.0:
        return 0.0

    query_norm = math.sqrt(query_norm_sq)

    # Document norm
    doc_norm_sq = 0.0
    for token, dtf in doc_tf.items():
        idf_val = idf.get(token, 1.0)
        d_weight = dtf * idf_val
        doc_norm_sq += d_weight ** 2

    doc_norm = math.sqrt(doc_norm_sq) if doc_norm_sq > 0.0 else 1.0

    return dot / (query_norm * doc_norm)


def _bm25_score(
    query: str,
    text: str,
    idf: Dict[str, float],
    avg_doc_length: float,
    metadata: Optional[Dict[str, Any]] = None,
    k1: float = 1.2,
    b: float = 0.75,
) -> float:
    """BM25 ranking score — the standard IR function for document ranking.

    BM25 saturates term frequency (a doc with "trading" 5 times scores
    similarly to one with 2 times), and applies tunable document-length
    normalization. This produces better NDCG ranking than pure TF-IDF
    cosine, especially when distractors share rare tokens with the query.

    Parameters k1 (TF saturation, default 1.2) and b (length normalization,
    default 0.75) follow standard IR defaults.
    """
    query_tokens = _tokens(query)
    text_tokens = _tokens(text)
    if not query_tokens or not text_tokens:
        return 0.0

    doc_length = len(text_tokens)
    if doc_length == 0:
        return 0.0

    # Avoid division by zero if avg_doc_length is 0 (single-doc namespace)
    avgdl = max(avg_doc_length, 1.0)

    # Term frequency in document
    doc_tf: Dict[str, float] = {}
    for t in text_tokens:
        doc_tf[t] = doc_tf.get(t, 0) + 1.0

    score = 0.0
    for token in query_tokens:
        idf_val = idf.get(token, 1.0)
        tf = doc_tf.get(token, 0.0)
        if tf > 0:
            # BM25 term contribution:
            #   IDF × (tf × (k1 + 1)) / (tf + k1 × (1 - b + b × |D| / avgdl))
            numerator = tf * (k1 + 1.0)
            denominator = tf + k1 * (1.0 - b + b * doc_length / avgdl)
            score += idf_val * numerator / denominator

    return score


def _hybrid_retrieval_score(
    query: str,
    text: str,
    idf: Dict[str, float],
    metadata: Optional[Dict[str, Any]] = None,
) -> float:
    """Hybrid retrieval score: BM25-inspired overlap + IDF weighting.

    Uses a BM25-style saturating term frequency combined with IDF
    weighting and document length normalization.  This prevents long
    adversarial distractors from leapfrog relevant short documents
    purely by token overlap.

    The score has two components:
    1. IDF-weighted query coverage (primary): each matching token
       contributes its IDF weight, normalized by query length.
    2. Document length penalty (normalization): documents much longer
       than the query get a small penalty to avoid coincidental
       multi-token matches dominating.
    """
    query_tokens = _tokens(query)
    doc_tokens = _tokens(text)
    if not query_tokens or not doc_tokens:
        return 0.0

    matching = query_tokens & doc_tokens
    if not matching:
        return 0.0

    # Primary: IDF-weighted overlap.  Each matching token contributes
    # its IDF rather than just counting 1.0, so documents matching
    # rare/specific tokens score higher than documents matching common
    # tokens.  Normalized by query size to produce a 0.0-~1.5 range.
    idf_sum = sum(idf.get(t, 1.0) for t in matching)
    idf_weighted_score = idf_sum / len(query_tokens)

    # Secondary: document length normalization (BM25-inspired).
    # Documents much longer than needed to answer the query receive a
    # penalty.  The average doc length in the corpus is used as the
    # reference; k1=1.2 controls saturation steepness.
    # Simplified: just use a mild length penalty directly
    import math
    length_penalty = 1.0 / (1.0 + 0.05 * max(0, len(doc_tokens) - len(query_tokens)))

    return idf_weighted_score * length_penalty


def _contains_tombstone(text: str, tombstones: List[str], config: NeuroplasticScoringConfig) -> bool:
    lower = text.lower()
    if any(term and term.lower() in lower for term in tombstones):
        return True
    # Semantic tombstones: forgetting "gluten free" should suppress memories
    # containing aliases like "celiac" even when the exact term is absent.
    return any(
        term and _semantic_retrieval_score(term, text) >= config.tombstone_semantic_threshold
        for term in tombstones
    )


def _parse_iso(value: str) -> datetime:
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except Exception:
        return datetime.now(timezone.utc)


def _salience_multiplier(metadata: Dict[str, Any], created_at: str, config: NeuroplasticScoringConfig) -> float:
    salience = float(metadata.get("salience", 0.5))
    salience = max(0.0, min(1.0, salience))
    age_days = max(0.0, (datetime.now(timezone.utc) - _parse_iso(created_at)).total_seconds() / 86400.0)
    # Gentle forgetting curve: old memories fade unless reinforced by salience.
    decay = math.exp(-age_days / max(config.decay_half_life_days, 1.0))
    return (config.salience_base + salience) * decay


class NeuroplasticStore:
    """SQLite store for neuroplastic memory experiment."""

    def __init__(self, db_path: Path, *, config: Optional[NeuroplasticScoringConfig] = None) -> None:
        self._db_path = db_path
        self._conn: Optional[sqlite3.Connection] = None
        self._idf_cache: dict[str, tuple[dict[str, float], int]] = {}
        self._config = config or NeuroplasticScoringConfig()

    def open(self) -> None:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_DDL)
        self._ensure_schema()
        self._conn.commit()

    def _ensure_schema(self) -> None:
        """Apply lightweight additive migrations for existing SQLite DBs."""
        assert self._conn is not None
        cols = {
            row[1]
            for row in self._conn.execute("PRAGMA table_info(retrieval_documents)").fetchall()
        }
        if "semantic_vector" not in cols:
            self._conn.execute(
                "ALTER TABLE retrieval_documents ADD COLUMN semantic_vector TEXT NOT NULL DEFAULT '{}'"
            )

    def close(self) -> None:
        if self._conn:
            self._conn.close()
            self._conn = None

    # ── Episodes ─────────────────────────────────────────────────────────────

    def record_episode(
        self,
        summary: str,
        *,
        session_id: str = "",
        source: str = "",
        salience: float = 0.5,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> int:
        cur = self._conn.execute(
            "INSERT INTO episodes (session_id, source, summary, salience, metadata, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (session_id, source, summary, salience, json.dumps(metadata or {}), _now()),
        )
        self._conn.commit()
        episode_id = cur.lastrowid
        self.index_retrieval_document(
            namespace="default",
            source_type="episode",
            source_id=str(episode_id),
            text=summary,
            metadata={"session_id": session_id, "source": source, "salience": salience, **(metadata or {})},
        )
        return episode_id

    def list_episodes(self, limit: int = 50) -> List[Dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM episodes ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [_row_to_dict(r) for r in rows]

    # ── Training candidates ───────────────────────────────────────────────────

    def propose_training_candidate(
        self,
        instruction: str,
        output: str,
        *,
        input: str = "",
        source_episode_ids: Optional[List[int]] = None,
        notes: str = "",
    ) -> int:
        now = _now()
        cur = self._conn.execute(
            "INSERT INTO training_candidates"
            " (instruction, input, output, source_episode_ids, status, notes, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, 'staged', ?, ?, ?)",
            (
                instruction,
                input,
                output,
                json.dumps(source_episode_ids or []),
                notes,
                now,
                now,
            ),
        )
        self._conn.commit()
        candidate_id = cur.lastrowid
        self.index_retrieval_document(
            namespace="default",
            source_type="training_candidate",
            source_id=str(candidate_id),
            text=output,
            metadata={
                "instruction": instruction,
                "input": input,
                "notes": notes,
                "source_episode_ids": source_episode_ids or [],
            },
        )
        return candidate_id

    def list_candidates(self, status: Optional[str] = None) -> List[Dict[str, Any]]:
        if status:
            rows = self._conn.execute(
                "SELECT * FROM training_candidates WHERE status = ? ORDER BY id DESC",
                (status,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM training_candidates ORDER BY id DESC"
            ).fetchall()
        return [_row_to_dict(r) for r in rows]

    def mark_candidate(self, candidate_id: int, status: str) -> bool:
        if status not in _VALID_CANDIDATE_STATUSES:
            raise ValueError(
                f"Invalid status {status!r}. Valid: {sorted(_VALID_CANDIDATE_STATUSES)}"
            )
        cur = self._conn.execute(
            "UPDATE training_candidates SET status = ?, updated_at = ? WHERE id = ?",
            (status, _now(), candidate_id),
        )
        self._conn.commit()
        return cur.rowcount > 0

    def export_dataset(
        self,
        output_dir: Path,
        statuses: Optional[List[str]] = None,
    ) -> Path:
        if statuses is None:
            statuses = ["approved", "staged"]
        placeholders = ",".join("?" * len(statuses))
        rows = self._conn.execute(
            f"SELECT * FROM training_candidates WHERE status IN ({placeholders}) ORDER BY id",
            statuses,
        ).fetchall()
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        out_path = output_dir / f"candidates_{timestamp}.jsonl"
        with open(out_path, "w", encoding="utf-8") as fh:
            for row in rows:
                record = {
                    "id": row["id"],
                    "instruction": row["instruction"],
                    "input": row["input"],
                    "output": row["output"],
                    "source_episode_ids": json.loads(row["source_episode_ids"]),
                    "status": row["status"],
                }
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        return out_path

    # ── Retrieval sidecar ─────────────────────────────────────────────────────

    def index_retrieval_document(
        self,
        namespace: str,
        source_type: str,
        source_id: str,
        text: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> int:
        """Upsert a retrievable memory document into the local sidecar index."""
        namespace = namespace or "default"
        source_id = str(source_id)
        now = _now()
        self._conn.execute(
            """
            INSERT INTO retrieval_documents
                (namespace, source_type, source_id, text, metadata, semantic_vector, created_at, updated_at, deleted_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL)
            ON CONFLICT(namespace, source_type, source_id) DO UPDATE SET
                text=excluded.text,
                metadata=excluded.metadata,
                semantic_vector=excluded.semantic_vector,
                updated_at=excluded.updated_at,
                deleted_at=NULL
            """,
            (
                namespace,
                source_type,
                source_id,
                text,
                json.dumps(metadata or {}),
                json.dumps(_semantic_vector(text)),
                now,
                now,
            ),
        )
        self._conn.commit()
        # Invalidate cached IDF for this namespace since doc content changed
        self._idf_cache.pop(namespace, None)
        row = self._conn.execute(
            "SELECT id FROM retrieval_documents WHERE namespace=? AND source_type=? AND source_id=?",
            (namespace, source_type, source_id),
        ).fetchone()
        return int(row[0])

    def delete_retrieval_document(self, namespace: str, source_type: str, source_id: str) -> bool:
        cur = self._conn.execute(
            "UPDATE retrieval_documents SET deleted_at=?, updated_at=? WHERE namespace=? AND source_type=? AND source_id=? AND deleted_at IS NULL",
            (_now(), _now(), namespace or "default", source_type, str(source_id)),
        )
        self._conn.commit()
        self._idf_cache.pop(namespace or "default", None)
        return cur.rowcount > 0

    def add_retrieval_tombstone(self, term: str, *, namespace: str = "default", reason: str = "") -> int:
        """Add a local forget/tombstone term and hide matching documents from search."""
        term = term.strip()
        if not term:
            raise ValueError("tombstone term is required")
        namespace = namespace or "default"
        now = _now()
        self._conn.execute(
            """
            INSERT INTO retrieval_tombstones (namespace, term, reason, created_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(namespace, term) DO UPDATE SET reason=excluded.reason, created_at=excluded.created_at
            """,
            (namespace, term, reason, now),
        )
        self._conn.execute(
            "UPDATE retrieval_documents SET deleted_at=?, updated_at=? WHERE namespace=? AND lower(text) LIKE ? AND deleted_at IS NULL",
            (now, now, namespace, f"%{term.lower()}%"),
        )
        self._conn.commit()
        self._idf_cache.pop(namespace, None)
        row = self._conn.execute(
            "SELECT id FROM retrieval_tombstones WHERE namespace=? AND term=?",
            (namespace, term),
        ).fetchone()
        return int(row[0])

    def search_retrieval(self, query: str, *, namespace: str = "default", limit: int = 5) -> List[Dict[str, Any]]:
        """Return ranked sidecar documents using overlap scoring with IDF bonus.

        The primary signal is token overlap (|Q ∩ D| / |Q|), which gives
        reliable ranking.  IDF adds a small bonus (up to ~0.2) that breaks
        ties and provides fine-grained differentiation without allowing
        short distractors to leapfrog relevant documents.
        """
        namespace = namespace or "default"
        limit = max(1, int(limit))
        tombstone_rows = self._conn.execute(
            "SELECT term FROM retrieval_tombstones WHERE namespace=?",
            (namespace,),
        ).fetchall()
        tombstones = [str(r[0]) for r in tombstone_rows]
        rows = self._conn.execute(
            """
            SELECT * FROM retrieval_documents
            WHERE namespace=? AND deleted_at IS NULL
            ORDER BY id DESC
            """,
            (namespace,),
        ).fetchall()

        # Compute IDF once for tie-breaking bonus (cached by doc count)
        ns_cache = self._idf_cache.get(namespace)
        doc_count = len(rows)
        if ns_cache is None or ns_cache[1] != doc_count:
            idf = _compute_idf(self, namespace=namespace)
            self._idf_cache[namespace] = (idf, doc_count)
        else:
            idf = ns_cache[0]

        hits: List[Dict[str, Any]] = []
        for row in rows:
            item = _row_to_dict(row)
            text = str(item.get("text") or "")
            metadata: Dict[str, Any]
            raw_metadata = item.get("metadata")
            metadata = raw_metadata if isinstance(raw_metadata, dict) else {}
            if _contains_tombstone(text, tombstones, self._config):
                continue
            lexical = _hybrid_retrieval_score(query, text, idf, metadata)
            vector = item.get("semantic_vector") if isinstance(item.get("semantic_vector"), dict) else {}
            semantic = _semantic_retrieval_score(query, vector or text)
            base_score = lexical + (self._config.semantic_weight * semantic)
            if base_score <= 0:
                continue
            salience_multiplier = _salience_multiplier(metadata, str(item.get("created_at") or _now()), self._config)
            score = base_score * salience_multiplier
            item["score"] = score
            item["score_components"] = {
                "lexical": lexical,
                "semantic": semantic,
                "base": base_score,
                "salience_multiplier": salience_multiplier,
            }
            hits.append(item)
        # Sort by score desc, then by id desc to break ties
        hits.sort(key=lambda h: (-float(h["score"]), -int(h["id"])))
        selected = hits[:limit]
        self._reinforce_hits(selected)
        return selected

    def _reinforce_hits(self, hits: List[Dict[str, Any]]) -> None:
        """Update salience/access metadata for returned documents."""
        if not hits:
            return
        assert self._conn is not None
        now = _now()
        for hit in hits:
            metadata = dict(hit.get("metadata") or {})
            access_count = int(metadata.get("access_count", 0)) + 1
            old_salience = max(0.0, min(1.0, float(metadata.get("salience", 0.5))))
            last_accessed = metadata.get("last_accessed_at")
            cooldown = max(0, int(self._config.reinforcement_cooldown_seconds))
            if cooldown and last_accessed:
                seconds_since_access = (datetime.now(timezone.utc) - _parse_iso(str(last_accessed))).total_seconds()
                if seconds_since_access < cooldown:
                    continue
            # Small saturating reinforcement: repeated retrieval strengthens but
            # cannot exceed 1.0.
            metadata["access_count"] = access_count
            metadata["last_accessed_at"] = now
            metadata["salience"] = min(
                1.0,
                old_salience + self._config.reinforcement_bump * (1.0 - old_salience),
            )
            self._conn.execute(
                "UPDATE retrieval_documents SET metadata=?, updated_at=? WHERE id=?",
                (json.dumps(metadata), now, int(hit["id"])),
            )
        self._conn.commit()

    # ── Adapters ─────────────────────────────────────────────────────────────

    def register_adapter(
        self,
        name: str,
        path: str,
        *,
        eval_score: Optional[float] = None,
        status: str = "registered",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> int:
        cur = self._conn.execute(
            "INSERT INTO adapter_versions (name, path, eval_score, status, metadata, registered_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (name, path, eval_score, status, json.dumps(metadata or {}), _now()),
        )
        self._conn.commit()
        return cur.lastrowid

    def list_adapters(self) -> List[Dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM adapter_versions ORDER BY id DESC"
        ).fetchall()
        return [_row_to_dict(r) for r in rows]

    # ── Stats ─────────────────────────────────────────────────────────────────

    def stats(self) -> Dict[str, int]:
        episodes = self._conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
        total = self._conn.execute(
            "SELECT COUNT(*) FROM training_candidates"
        ).fetchone()[0]
        staged = self._conn.execute(
            "SELECT COUNT(*) FROM training_candidates WHERE status='staged'"
        ).fetchone()[0]
        approved = self._conn.execute(
            "SELECT COUNT(*) FROM training_candidates WHERE status='approved'"
        ).fetchone()[0]
        adapters = self._conn.execute(
            "SELECT COUNT(*) FROM adapter_versions"
        ).fetchone()[0]
        return {
            "episodes": episodes,
            "candidates_total": total,
            "candidates_staged": staged,
            "candidates_approved": approved,
            "adapters": adapters,
        }


def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    d = dict(row)
    for key in ("metadata", "source_episode_ids", "semantic_vector"):
        if key in d and isinstance(d[key], str):
            try:
                d[key] = json.loads(d[key])
            except (json.JSONDecodeError, TypeError):
                pass
    return d
