import json
import hashlib
import time

import numpy as np
import redis as _redis
from langchain_ollama import OllamaEmbeddings

from config import (
    CACHE_TTL, SEMANTIC_THRESHOLD,
    REDIS_PREFIX_EXACT, REDIS_PREFIX_VEC, REDIS_VEC_INDEX_KEY,
)
from pipeline.retriever import strip_lang_directive
from setup_logger import setup_logger

logger = setup_logger()


# ══════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════
def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two embedding vectors."""
    va, vb   = np.array(a, dtype=np.float32), np.array(b, dtype=np.float32)
    norm_a   = np.linalg.norm(va)
    norm_b   = np.linalg.norm(vb)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(va, vb) / (norm_a * norm_b))


def make_exact_key(question: str) -> str:
    """
    Redis key for exact cache. Uses the full lowercased question so
    "What is X?" and "What is X? answer in english" get different keys
    (they need different answers).
    """
    return REDIS_PREFIX_EXACT + hashlib.sha256(
        question.strip().lower().encode()
    ).hexdigest()


def make_semantic_key(question: str) -> str:
    """Redis key for a semantic cache entry."""
    return REDIS_PREFIX_VEC + hashlib.sha256(
        question.strip().lower().encode()
    ).hexdigest()


# ══════════════════════════════════════════════════════════════════
# RAG CACHE
# ══════════════════════════════════════════════════════════════════
class RAGCache:
    """
    Two-layer Redis cache for RAG query answers.

    Layer 1 — Exact cache:
        SHA-256 hash of the full lowercased question → answer string.
        O(1) lookup, sub-millisecond. Identical questions served instantly.

    Layer 2 — Semantic cache:
        BGE-M3 embedding of the question → cosine similarity scan over
        all cached question embeddings. If best similarity ≥ SEMANTIC_THRESHOLD
        (0.85) AND the language directive matches, return the cached answer.
        Catches paraphrased versions of the same question.

    Language directive guard:
        "What is X?" and "What is X? answer in english" are semantically
        almost identical (sim ~0.93) but need different answers. The semantic
        cache skips any cached entry whose lang directive differs from the
        current query's directive, forcing a cache miss and a fresh LLM call.

    In-memory embedding cache:
        BGE-M3 embed calls take 5–15s. Within a session, if the same question
        string is looked up twice, the embedding is served from a local dict
        rather than re-computing it.
    """

    def __init__(self, redis_client: _redis.Redis, embeddings: OllamaEmbeddings):
        self.r          = redis_client
        self.emb        = embeddings
        self._emb_cache: dict = {}   # session-scoped in-memory embedding cache

    # ── Embedding ─────────────────────────────────────────────────
    def _embed(self, text: str) -> list[float]:
        key = text.strip().lower()
        if key not in self._emb_cache:
            t0 = time.perf_counter()
            self._emb_cache[key] = self.emb.embed_query(text)
            elapsed = time.perf_counter() - t0
            logger.log(
                "TIMING",
                f"[TIMER] {'BGE-M3 embed (' + str(len(text)) + ' chars)':<45} {elapsed:.3f}s"
            )
            logger.debug(f"[CACHE] Embedding computed for: {text[:60]!r}")
        else:
            logger.debug(f"[CACHE] Embedding from in-memory cache: {text[:60]!r}")
        return self._emb_cache[key]

    # ── Exact cache ───────────────────────────────────────────────
    def _exact_get(self, question: str) -> str | None:
        key = make_exact_key(question)
        t0  = time.perf_counter()
        raw = self.r.get(key)
        logger.log(
            "TIMING",
            f"[TIMER] {'Redis GET (exact cache)':<45} {time.perf_counter()-t0:.3f}s"
        )
        if raw:
            logger.info(f"[CACHE] Exact HIT  → key=...{key[-8:]}")
            return raw.decode("utf-8")
        logger.debug(f"[CACHE] Exact MISS → key=...{key[-8:]}")
        return None

    def _exact_set(self, question: str, answer: str) -> None:
        key = make_exact_key(question)
        t0  = time.perf_counter()
        if CACHE_TTL:
            self.r.setex(key, CACHE_TTL, answer)
        else:
            self.r.set(key, answer)
        logger.log(
            "TIMING",
            f"[TIMER] {'Redis SET (exact cache)':<45} {time.perf_counter()-t0:.3f}s"
        )
        logger.debug(f"[CACHE] Exact stored → key=...{key[-8:]} | TTL={CACHE_TTL}s")

    # ── Semantic cache ────────────────────────────────────────────
    @staticmethod
    def _extract_directive(question: str) -> str:
        """Return the trailing language directive, lowercased, or empty string."""
        lowered   = question.strip().lower()
        stripped  = strip_lang_directive(lowered)
        directive = lowered[len(stripped):].strip(" ,;")
        return directive

    def _semantic_get(self, question: str) -> str | None:
        query_vec = self._embed(question)
        q_dir     = self._extract_directive(question)

        t0       = time.perf_counter()
        all_keys = self.r.lrange(REDIS_VEC_INDEX_KEY, 0, -1)
        logger.log(
            "TIMING",
            f"[TIMER] {'Redis LRANGE (vec index)':<45} {time.perf_counter()-t0:.3f}s"
        )

        if not all_keys:
            logger.debug("[CACHE] Semantic cache is empty")
            return None

        logger.debug(f"[CACHE] Scanning {len(all_keys)} vectors | q_dir={q_dir!r}")

        best_score, best_answer, best_key = -1.0, None, None
        t_scan = time.perf_counter()

        for raw_key in all_keys:
            key = raw_key.decode("utf-8") if isinstance(raw_key, bytes) else raw_key
            raw = self.r.get(key)
            if not raw:
                continue
            try:
                entry      = json.loads(raw.decode("utf-8"))
                cached_q   = entry["question"]

                # ── Directive guard ───────────────────────────────
                # The directive of the current question and the cached
                # question MUST match exactly.
                # "What is X?"                  → only matches no-directive cache entries
                # "What is X? answer in english" → only matches english-directive entries
                cached_dir = self._extract_directive(cached_q)
                if q_dir != cached_dir:
                    logger.debug(
                        f"[CACHE]   SKIP directive mismatch: "
                        f"want={q_dir!r} cached={cached_dir!r} | q={cached_q[:50]!r}"
                    )
                    continue

                score = cosine_similarity(query_vec, entry["embedding"])
                logger.debug(f"[CACHE]   sim={score:.4f} | q={cached_q[:60]!r}")
                if score > best_score:
                    best_score  = score
                    best_key    = key
                    best_answer = entry["answer"] if score >= SEMANTIC_THRESHOLD else None
            except Exception as e:
                logger.warning(f"[CACHE] Corrupt entry {key}: {e}")

        scan_elapsed = time.perf_counter() - t_scan
        logger.log(
            "TIMING",
            f"[TIMER] {'Semantic cache scan':<45} {scan_elapsed:.3f}s ({len(all_keys)} vectors)"
        )

        if best_answer:
            logger.info(
                f"[CACHE] Semantic HIT  → sim={best_score:.4f} "
                f"(threshold={SEMANTIC_THRESHOLD}) | key=...{best_key[-8:]}"
            )
        else:
            logger.info(
                f"[CACHE] Semantic MISS → best_sim={best_score:.4f} "
                f"(threshold={SEMANTIC_THRESHOLD})"
            )
        return best_answer

    def _semantic_set(self, question: str, answer: str) -> None:
        embedding = self._embed(question)
        vec_key   = make_semantic_key(question)
        entry     = json.dumps({
            "question":  question,
            "embedding": embedding,
            "answer":    answer,
        })
        t0 = time.perf_counter()
        if CACHE_TTL:
            self.r.setex(vec_key, CACHE_TTL, entry)
        else:
            self.r.set(vec_key, entry)
        logger.log(
            "TIMING",
            f"[TIMER] {'Redis SET (semantic cache)':<45} {time.perf_counter()-t0:.3f}s"
        )

        existing = [
            k.decode() if isinstance(k, bytes) else k
            for k in self.r.lrange(REDIS_VEC_INDEX_KEY, 0, -1)
        ]
        if vec_key not in existing:
            self.r.rpush(REDIS_VEC_INDEX_KEY, vec_key)
            if CACHE_TTL:
                self.r.expire(REDIS_VEC_INDEX_KEY, CACHE_TTL)
        logger.debug(f"[CACHE] Semantic stored → key=...{vec_key[-8:]} | TTL={CACHE_TTL}s")

    # ── Public API ────────────────────────────────────────────────
    def get(self, question: str) -> str | None:
        """Check exact cache then semantic cache. Returns answer or None."""
        logger.debug(f"[CACHE] Looking up: {question!r}")
        answer = self._exact_get(question)
        if answer:
            return answer
        return self._semantic_get(question)

    def set(self, question: str, answer: str) -> None:
        """Write answer to both exact and semantic cache."""
        logger.debug(f"[CACHE] Storing answer for: {question!r}")
        self._exact_set(question, answer)
        self._semantic_set(question, answer)
        logger.info("[CACHE] Answer stored (exact + semantic)")