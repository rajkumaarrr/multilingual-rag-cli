import time

from langchain_core.documents import Document
from langsmith import traceable

from config import (
    RERANKER_ENABLED, RERANKER_MODEL,
    RERANKER_TOP_N, RERANKER_USE_FP16,
)
from setup_logger import setup_logger

logger = setup_logger()

# ── Optional dependency guard ─────────────────────────────────────────────────
try:
    from FlagEmbedding import FlagReranker as _FlagReranker
    _AVAILABLE = True
except ImportError:
    _AVAILABLE = False


def load_reranker():
    """
    Load the BGE reranker model. Returns the model instance or None if
    reranking is disabled or FlagEmbedding is not installed.

    Call this once during startup and pass the result to rerank_docs().
    """
    if not RERANKER_ENABLED:
        logger.info("[RERANKER] Disabled via RERANKER_ENABLED=False")
        return None

    if not _AVAILABLE:
        logger.warning(
            "[RERANKER] FlagEmbedding not installed — reranking disabled. "
            "Run: pip install FlagEmbedding"
        )
        return None

    logger.info(f"[RERANKER] Loading {RERANKER_MODEL} ...")
    try:
        model = _FlagReranker(RERANKER_MODEL, use_fp16=RERANKER_USE_FP16)
        logger.success(
            f"[RERANKER] {RERANKER_MODEL} ready "
            f"(fp16={RERANKER_USE_FP16}, top_n={RERANKER_TOP_N})"
        )
        return model
    except Exception as e:
        logger.warning(f"[RERANKER] Failed to load — reranking disabled: {e}")
        return None


@traceable(
    run_type="retriever",
    name="BGE Reranker v2-m3",
    tags=["reranker", "bge", "multilingual"],
)
def rerank_docs(
    question: str,
    docs: list[Document],
    model,
    top_n: int = RERANKER_TOP_N,
) -> dict:
    """
    Cross-encoder reranker using BAAI/bge-reranker-v2-m3.

    Takes the retrieved docs, scores each (question, chunk) pair with the
    cross-encoder, re-orders by score descending, and returns the top_n.

    Decorated with @traceable so LangSmith shows this as a child span under
    the parent RAG Query trace, with the following fields visible:
      - scores_before  : original retrieval order with reranker scores
      - scores_after   : reranked order with scores
      - rank_delta     : per-chunk old_rank → new_rank and score
      - dropped        : sources of chunks that didn't make the top_n cutoff
      - reranker_used  : bool, False if model is None or docs is empty

    Args:
        question : the user's question string
        docs     : retrieved documents to rerank
        model    : FlagReranker instance from load_reranker(), or None
        top_n    : how many top-ranked docs to return
    """
    if model is None or not docs:
        logger.debug("[RERANKER] Skipped (model=None or no docs)")
        return {
            "reranked_docs": docs,
            "scores_before": [],
            "scores_after":  [],
            "rank_delta":    [],
            "dropped":       [],
            "reranker_used": False,
        }

    t0     = time.perf_counter()
    pairs  = [[question, doc.page_content] for doc in docs]

    raw    = model.compute_score(pairs, normalize=True)
    scores = raw if isinstance(raw, list) else [raw]

    # ── Capture state before reranking ───────────────────────────
    scores_before = [
        {
            "rank":    i + 1,
            "source":  doc.metadata.get("source", "?"),
            "score":   round(float(s), 4),
            "preview": doc.page_content.strip()[:80].replace("\n", " "),
        }
        for i, (doc, s) in enumerate(zip(docs, scores))
    ]

    # ── Sort and split ────────────────────────────────────────────
    ranked   = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
    top_docs = [doc for doc, _ in ranked[:top_n]]
    dropped  = [doc for doc, _ in ranked[top_n:]]

    scores_after = [
        {
            "rank":    i + 1,
            "source":  doc.metadata.get("source", "?"),
            "score":   round(float(s), 4),
            "preview": doc.page_content.strip()[:80].replace("\n", " "),
        }
        for i, (doc, s) in enumerate(ranked[:top_n])
    ]

    # ── Compute rank deltas ───────────────────────────────────────
    before_order = {
        doc.page_content[:40]: i
        for i, (doc, _) in enumerate(zip(docs, scores))
    }
    rank_delta = []
    for new_rank, (doc, score) in enumerate(ranked[:top_n]):
        old_rank = before_order.get(doc.page_content[:40], new_rank)
        delta    = old_rank - new_rank   # positive = chunk moved up
        rank_delta.append({
            "source":   doc.metadata.get("source", "?"),
            "old_rank": old_rank + 1,
            "new_rank": new_rank + 1,
            "delta":    delta,
            "score":    round(float(score), 4),
        })

    elapsed = time.perf_counter() - t0

    # ── Logging ───────────────────────────────────────────────────
    logger.debug("[RERANKER] ── Before ────────────────────────────────────")
    for item in scores_before:
        logger.debug(f"[RERANKER]   #{item['rank']} score={item['score']:.4f} | {item['source']}")

    logger.debug("[RERANKER] ── After ─────────────────────────────────────")
    for item in scores_after:
        logger.debug(f"[RERANKER]   #{item['rank']} score={item['score']:.4f} | {item['source']}")

    logger.debug("[RERANKER] ── Rank deltas ───────────────────────────────")
    for d in rank_delta:
        arrow = "↑" if d["delta"] > 0 else ("↓" if d["delta"] < 0 else "=")
        logger.debug(
            f"[RERANKER]   {arrow} {d['source']} "
            f"#{d['old_rank']}→#{d['new_rank']} (Δ{d['delta']:+d}) "
            f"score={d['score']:.4f}"
        )

    logger.log(
        "TIMING",
        f"[TIMER] {'BGE reranker':<45} {elapsed:.3f}s "
        f"({len(docs)} chunks → {top_n} kept)"
    )
    logger.info(
        f"[RERANKER] {len(docs)} → top-{top_n} kept "
        f"| best={scores_after[0]['score']:.4f} "
        f"| worst kept={scores_after[-1]['score']:.4f}"
    )

    return {
        "reranked_docs": top_docs,
        "scores_before": scores_before,
        "scores_after":  scores_after,
        "rank_delta":    rank_delta,
        "dropped":       [d.metadata.get("source", "?") for d in dropped],
        "reranker_used": True,
    }