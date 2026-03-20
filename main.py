"""
main.py — RAG pipeline entry point.

Startup sequence:
  1. Connect Qdrant + Redis + validate LangSmith
  2. Load documents → chunk → embed → upsert to Qdrant
  3. Init LLM + reranker
  4. Build QA chain
  5. Run chat loop

All configuration lives in config.py.
All pipeline logic lives in pipeline/ and cache/.
"""

# config.py must be imported first — it sets LangSmith env vars before
# any LangChain module is imported.
import config  # noqa: F401 (side-effect import)

import os
import time
from contextlib import contextmanager

import redis as _redis
from langsmith import traceable
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, HnswConfigDiff
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_qdrant import QdrantVectorStore

from config import (
    COLLECTION_NAME, QDRANT_URL, VECTOR_SIZE, HNSW_M, HNSW_EF_CONSTRUCT,
    EMBEDDING_MODEL, LLM_MODEL, LLM_TEMPERATURE,
    REDIS_HOST, REDIS_PORT, REDIS_DB, DATA_DIR,
)
from setup_logger import setup_logger
from pipeline.loader import load_documents
from pipeline.chunker import chunk_documents, chunk_web_docs
from pipeline.reranker import load_reranker
from pipeline.chain import build_qa_chain, run_rag_chain
from cache.rag_cache import RAGCache
from web_scraper import scrape_url, is_valid_url

logger = setup_logger()


# ══════════════════════════════════════════════════════════════════
# TIMING UTILITY
# ══════════════════════════════════════════════════════════════════
@contextmanager
def timer(label: str):
    """Log duration of any block to the TIMING level (log file only)."""
    t0 = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - t0
        logger.log("TIMING", f"[TIMER] {label:<45} {elapsed:.3f}s")


# ══════════════════════════════════════════════════════════════════
# STARTUP
# ══════════════════════════════════════════════════════════════════
_pipeline_start = time.perf_counter()

logger.info("=" * 60)
logger.info("RAG pipeline starting up")
logger.info(f"Collection : {COLLECTION_NAME}")
logger.info(f"Data dir   : {DATA_DIR}")
logger.info("=" * 60)

# ── Qdrant ────────────────────────────────────────────────────────
logger.info(f"[QDRANT] Connecting to {QDRANT_URL} ...")
with timer("Qdrant connection"):
    try:
        qdrant_client = QdrantClient(url=QDRANT_URL)
        qdrant_client.get_collections()
        logger.success("[QDRANT] Connected")
    except Exception as e:
        logger.critical(f"[QDRANT] Failed: {e}")
        raise

# ── Redis ─────────────────────────────────────────────────────────
logger.info(f"[REDIS] Connecting to {REDIS_HOST}:{REDIS_PORT} ...")
with timer("Redis connection"):
    try:
        redis_client = _redis.Redis(host=REDIS_HOST, port=REDIS_PORT, db=REDIS_DB)
        redis_client.ping()
        logger.success("[REDIS] Connected")
    except Exception as e:
        logger.critical(f"[REDIS] Failed: {e}")
        raise

# ── LangSmith ────────────────────────────────────────────────────
logger.info("[LANGSMITH] Validating connection...")
try:
    from langsmith import Client as _LSClient
    _ls_client  = _LSClient()
    _ls_project = os.environ.get("LANGCHAIN_PROJECT", "rag-sea-lion")
    if not _ls_client.has_project(_ls_project):
        _ls_client.create_project(_ls_project, description="RAG SEA-LION pipeline")
        logger.debug(f"[LANGSMITH] Created project: {_ls_project!r}")
    logger.success(
        f"[LANGSMITH] Connected — project={_ls_project!r} | "
        f"https://smith.langchain.com/projects/{_ls_project}"
    )
except Exception as e:
    logger.warning(f"[LANGSMITH] Could not connect ({e}). Tracing disabled.")
    os.environ["LANGCHAIN_TRACING_V2"] = "false"

# ── Documents ─────────────────────────────────────────────────────
docs   = load_documents(DATA_DIR)
chunks = chunk_documents(docs)

if not chunks:
    logger.critical("[STARTUP] No chunks produced — aborting.")
    raise RuntimeError("No chunks to index.")

# ── Embeddings ────────────────────────────────────────────────────
logger.info(f"[EMBEDDINGS] Loading {EMBEDDING_MODEL} via Ollama...")
with timer("Embedding model init"):
    try:
        embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
        logger.success(f"[EMBEDDINGS] {EMBEDDING_MODEL} ready")
    except Exception as e:
        logger.critical(f"[EMBEDDINGS] Failed: {e}")
        raise

# ── Cache ─────────────────────────────────────────────────────────
cache = RAGCache(redis_client, embeddings)
logger.success("[CACHE] RAGCache ready (exact + semantic, Redis backend)")

# ── Vector store ──────────────────────────────────────────────────
logger.info("[VECTORSTORE] Setting up Qdrant collection...")
try:
    collection_exists = qdrant_client.collection_exists(COLLECTION_NAME)
    if not collection_exists:
        qdrant_client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
            hnsw_config=HnswConfigDiff(m=HNSW_M, ef_construct=HNSW_EF_CONSTRUCT),
        )
        logger.debug(f"[VECTORSTORE] Collection created (m={HNSW_M}, ef={HNSW_EF_CONSTRUCT})")

    with timer(f"Qdrant upsert ({len(chunks)} chunks)"):
        vectorstore = QdrantVectorStore.from_documents(
            chunks, embeddings,
            url=QDRANT_URL,
            collection_name=COLLECTION_NAME,
            force_recreate=True,   # always recreate to prevent duplicate Excel rows
        )
    logger.success(f"[VECTORSTORE] Ready — {len(chunks)} chunks indexed")

except Exception as e:
    logger.critical(f"[VECTORSTORE] Failed: {e}")
    raise

# ── LLM ──────────────────────────────────────────────────────────
logger.info(f"[LLM] Loading {LLM_MODEL} via Ollama...")
with timer("LLM model init"):
    try:
        llm = OllamaLLM(model=LLM_MODEL, temperature=LLM_TEMPERATURE)
        logger.success(f"[LLM] {LLM_MODEL} ready")
    except Exception as e:
        logger.critical(f"[LLM] Failed: {e}")
        raise

# ── Reranker ─────────────────────────────────────────────────────
with timer("Reranker model init"):
    reranker = load_reranker()

# ── QA chain ──────────────────────────────────────────────────────
qa_chain = build_qa_chain(vectorstore, llm, chunks)

_startup_elapsed = time.perf_counter() - _pipeline_start
logger.log("TIMING", f"[TIMER] {'Total pipeline startup':<45} {_startup_elapsed:.3f}s")
logger.success(f"[STARTUP] Pipeline ready in {_startup_elapsed:.1f}s")


# ══════════════════════════════════════════════════════════════════
# CACHE-HIT LANGSMITH TRACE
# ══════════════════════════════════════════════════════════════════
@traceable(run_type="retriever", name="Cache Hit", tags=["cache"])
def _log_cache_hit(question: str, latency_s: float) -> dict:
    """Lightweight LangSmith span for cache hits — tracks hit rate and latency."""
    return {"question": question, "served_from": "redis_cache", "latency_s": latency_s}


# ══════════════════════════════════════════════════════════════════
# CHAT LOOP
# ══════════════════════════════════════════════════════════════════
logger.info("=" * 60)
logger.info("  Paste a URL     → scrape & index")
logger.info("  Ask a question  → RAG query")
logger.info("  Prefix with '!' → bypass cache")
logger.info("  'exit' / 'quit' → shutdown")
logger.info("=" * 60)
print("\nChatbot ready. Type your question (prefix '!' to bypass cache).\n")

scraped_urls: set = set()
query_count       = 0

while True:
    user_input = input("You: ").strip()

    if user_input.lower() in ["quit", "exit"]:
        logger.info("[CHAT] Shutdown requested.")
        logger.success("[CHAT] Shutting down cleanly.")
        break

    if not user_input:
        continue

    # ── URL → scrape & index ──────────────────────────────────────
    if is_valid_url(user_input):
        logger.info(f"[WEB] URL received: {user_input}")
        print(f"\nScraping {user_input} ...\n")

        t0 = time.perf_counter()
        with timer(f"Web scrape: {user_input[:60]}"):
            web_docs = scrape_url(url=user_input, visited=scraped_urls, max_depth=1)

        if not web_docs:
            logger.warning(f"[WEB] No content extracted from {user_input}")
            print("⚠ No content extracted.\n")
            continue

        web_chunks = chunk_web_docs(web_docs)
        pages      = sum(1 for d in web_docs if d.metadata.get("type") == "webpage")
        tables     = sum(1 for d in web_docs if d.metadata.get("type") == "table")
        logger.debug(f"[WEB] {pages} pages, {tables} tables → {len(web_chunks)} chunks")

        try:
            with timer(f"Qdrant upsert (web, {len(web_chunks)} chunks)"):
                QdrantVectorStore.from_documents(
                    web_chunks, embeddings,
                    url=QDRANT_URL,
                    collection_name=COLLECTION_NAME,
                    force_recreate=False,
                )
            elapsed = time.perf_counter() - t0
            logger.success(
                f"[WEB] Indexed {len(web_chunks)} chunks from {user_input} "
                f"({pages} pages, {tables} tables) in {elapsed:.2f}s"
            )
            print(f"✓ Indexed {len(web_chunks)} chunks in {elapsed:.2f}s\n")
            qa_chain = build_qa_chain(vectorstore, llm, chunks)
        except Exception as e:
            logger.error(f"[WEB] Index error: {e}")
            print(f"Error: {e}\n")
        continue

    # ── Question → cache → RAG ────────────────────────────────────
    bypass_cache = user_input.startswith("!")
    question     = user_input[1:].strip() if bypass_cache else user_input

    if bypass_cache:
        logger.info(f"[CHAT] Cache bypass: {question!r}")
        print("[Cache bypassed — fetching fresh answer]\n")

    if not question:
        print("Empty question after '!'\n")
        continue

    query_count  += 1
    q_wall_start  = time.perf_counter()

    logger.info("─" * 60)
    logger.info(f"[QUERY #{query_count}] {question!r}")
    logger.info(f"[QUERY #{query_count}] bypass={bypass_cache} | chars={len(question)}")

    # ── Cache lookup ──────────────────────────────────────────────
    if not bypass_cache:
        t_cache = time.perf_counter()
        cached  = cache.get(question)
        logger.log(
            "TIMING",
            f"[TIMER] {'Cache lookup (total)':<45} {time.perf_counter()-t_cache:.3f}s"
        )
        if cached:
            wall = time.perf_counter() - q_wall_start
            logger.info(f"[QUERY #{query_count}] Served from cache in {wall:.3f}s")
            try:
                _log_cache_hit(question, wall)
            except Exception:
                pass
            print(f"\nAI: {cached}")
            print(f"\n[Cached — use '!{question}' to force fresh]")
            print(f"Response time: {wall:.3f}s\n")
            continue

    # ── RAG chain ─────────────────────────────────────────────────
    logger.debug(f"[QUERY #{query_count}] Cache miss — running RAG chain")

    try:
        t_chain = time.perf_counter()

        traced_result = run_rag_chain(
            chain=qa_chain,
            question=question,
            reranker_model=reranker,
            query_num=query_count,
        )

        chain_elapsed = time.perf_counter() - t_chain
        logger.log(
            "TIMING",
            f"[TIMER] {'Full RAG chain (retrieval + rerank + LLM)':<45} {chain_elapsed:.3f}s"
        )

        source_docs   = traced_result["source_documents"]
        rerank_result = traced_result.get("rerank_result", {})
        answer        = traced_result["answer"]

        # Strip internal LLM reasoning blocks if present
        if "<think>" in answer:
            think_part = answer.split("</think>")[0].replace("<think>", "").strip()
            answer     = answer.split("</think>")[-1].strip()
            logger.debug(f"[LLM] <think> stripped ({len(think_part)} chars)")

        # Log reranker summary to terminal
        if rerank_result.get("reranker_used"):
            logger.success(
                f"[RERANKER] Applied — "
                f"{len(rerank_result['scores_before'])} chunks → "
                f"{len(rerank_result['scores_after'])} kept"
            )

        # Log full context to file
        for i, doc in enumerate(source_docs, 1):
            src     = doc.metadata.get("source", "?")
            sheet   = doc.metadata.get("sheet", "")
            label   = f" [{sheet}]" if sheet else ""
            content = doc.page_content.strip()
            logger.debug(f"[CONTEXT] Chunk {i} | {src}{label} ({len(content)} chars)")
            logger.debug(f"[CONTEXT]\n{content}\n")

        sources = [doc.metadata.get("source", "unknown") for doc in source_docs[:2]]
        wall    = time.perf_counter() - q_wall_start

        logger.log("TIMING", f"[TIMER] {'Query wall time (total)':<45} {wall:.3f}s")
        logger.debug(f"[LLM] Answer ({len(answer)} chars): {answer!r}")
        logger.info(
            f"[QUERY #{query_count}] DONE | "
            f"wall={wall:.2f}s | chain={chain_elapsed:.2f}s | "
            f"answer_len={len(answer)}"
        )

        # Store answer in cache
        try:
            t_store = time.perf_counter()
            cache.set(question, answer)
            logger.log(
                "TIMING",
                f"[TIMER] {'Cache store (exact + semantic)':<45} "
                f"{time.perf_counter()-t_store:.3f}s"
            )
        except Exception as ce:
            logger.warning(f"[CACHE] Store failed: {ce}")

        print(f"\nAI: {answer}")
        print("\nSources:")
        for src in sources:
            print(f"  - {src}")
        print(f"\nResponse time: {wall:.2f}s\n")

    except Exception as e:
        logger.error(f"[QUERY #{query_count}] Chain failed | {type(e).__name__}: {e}")
        print("Error processing request.\n")

logger.success("[SHUTDOWN] RAG pipeline shut down cleanly.")