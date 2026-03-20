import re
import hashlib

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_qdrant import QdrantVectorStore

from config import MIN_RELEVANCE_SCORE, MMR_FETCH_K, MMR_K
from setup_logger import setup_logger

logger = setup_logger()


# ── Language directive stripping ──────────────────────────────────────────────
# Used by both the retriever (keyword gate) and the cache (lang-directive guard).
# Kept here so it can be imported by cache/rag_cache.py without circular deps.

_LANG_DIRECTIVES: set = {
    "answer in english", "answer in indonesian", "answer in thai",
    "answer in vietnamese", "answer in tagalog", "answer in malay",
    "answer in filipino", "in english", "in indonesian", "in thai",
    "in vietnamese", "in tagalog", "in malay",
    "jawab dalam bahasa indonesia", "jawab dalam bahasa inggris",
    "ตอบเป็นภาษาไทย", "ตอบเป็นภาษาอังกฤษ",
}


def strip_lang_directive(text: str) -> str:
    """
    Remove a trailing language directive from a question string.
    Used for cache key normalisation and keyword token extraction.
    e.g. "What is X? answer in english" → "What is X?"
    """
    lowered = text.strip().lower()
    for directive in _LANG_DIRECTIVES:
        if lowered.endswith(directive):
            lowered = lowered[: -len(directive)].rstrip(" ,;")
    return lowered


# ── Keyword matching constants ────────────────────────────────────────────────
# Kept at module level (not inside the Pydantic model) because Pydantic v2
# wraps class-level annotated attributes as ModelPrivateAttr, which breaks
# 'x in frozenset' membership checks with TypeError.

_KEYWORD_STOP_WORDS: frozenset = frozenset({
    # English
    "answer", "english", "indonesian", "thai", "vietnamese",
    "tagalog", "filipino", "malay", "chinese", "japanese", "korean",
    "the", "for", "what", "when", "where", "who", "how", "why",
    "is", "are", "was", "were", "did", "does", "and", "or",
    "in", "on", "at", "of", "to", "a", "an",
    "please", "tell", "me", "give", "find", "show",
    "been", "have", "has", "had", "this", "that", "with",
    "year", "quarter", "month", "week", "time", "about",
    "many", "much", "some", "any", "all", "first", "last",
    "which", "their", "they", "them", "from", "into", "will",
    # Indonesian / Malay
    "bahasa", "dalam", "jawab", "apa", "kapan", "siapa",
    "dari", "yang", "dengan", "ada", "ini", "itu", "juga",
    "untuk", "oleh", "pada", "adalah", "negara", "kota",
    # Filipino / Tagalog
    "ilang", "pulo", "ang", "mga", "ng", "sa", "na", "ay",
    "ano", "sino", "saan", "kailan", "bakit", "paano",
    "bilang", "bansa", "pilipinas", "pilipino", "binubuo",
    "nito", "nila", "niya", "siya", "kami", "tayo", "kayo",
    # Vietnamese
    "viet", "nam", "bao", "nhieu", "nao", "dau", "khi", "the",
})

# Keyword pass activates ONLY when the query contains a structured ID code.
# This prevents all natural-language prose questions (including multilingual ones)
# from accidentally matching Excel rows via common word overlap.
_STRUCTURED_ID_PATTERN = re.compile(
    r"(?:[A-Z]{2,}-[A-Z0-9]{2,}-[0-9]+|[A-Z]{2,}-[0-9]{3,}|[A-Z][0-9]{4,})",
    re.IGNORECASE,
)


class FilteredRetriever(BaseRetriever):
    """
    Hybrid retriever combining keyword-exact search for structured Excel data
    and vector similarity search for prose documents.

    Why hybrid:
      BGE-M3 embeds every Excel row with the same field-name structure, making
      all rows nearly identical in vector space. DSAI-NODE-1001 and DSAI-NODE-1008
      score ~0.58 for any query. Keyword matching on the ID code is unambiguous.

    Flow:
      1. Keyword pass  — runs only when query contains a structured ID code.
                         Substring-matches Excel rows, sorted by token hit count.
      2. Vector pass   — Qdrant cosine search, drops chunks below min_score.
      3. Merge + dedup — keyword hits first, vector fills remaining slots,
                         deduplicated by MD5 hash of content.
    """

    vectorstore: QdrantVectorStore
    excel_docs:  list          # all Excel Document objects kept in memory
    k:           int   = MMR_K
    fetch_k:     int   = MMR_FETCH_K
    min_score:   float = MIN_RELEVANCE_SCORE

    class Config:
        arbitrary_types_allowed = True

    # ── Token extraction ──────────────────────────────────────────
    @staticmethod
    def _extract_tokens(query: str) -> list[str]:
        """
        Returns ID tokens only when the query contains a structured code
        (e.g. DSAI-NODE-1001, TXN-051). Returns [] for all prose questions,
        which skips the keyword pass entirely.
        """
        clean = strip_lang_directive(query)
        if not _STRUCTURED_ID_PATTERN.search(clean):
            logger.debug("[RETRIEVAL] No structured ID — skipping keyword pass")
            return []

        codes   = _STRUCTURED_ID_PATTERN.findall(clean)
        numbers = re.findall(r"[0-9]{3,}", clean)
        tokens  = [t.lower() for t in codes] + numbers

        seen, unique = set(), []
        for t in tokens:
            if t not in seen:
                seen.add(t)
                unique.append(t)
        return unique

    # ── Keyword pass ──────────────────────────────────────────────
    def _keyword_search(self, query: str) -> list[Document]:
        if not self.excel_docs:
            return []

        tokens = self._extract_tokens(query)
        if not tokens:
            return []

        logger.debug(f"[RETRIEVAL] Keyword tokens: {tokens}")

        scored = []
        for doc in self.excel_docs:
            text  = doc.page_content.lower()
            score = sum(1 for t in tokens if t in text)
            if score > 0:
                scored.append((doc, score))

        scored.sort(key=lambda x: x[1], reverse=True)

        for doc, sc in scored[:5]:
            preview = doc.page_content.strip()[:120].replace("\n", " ")
            logger.debug(f"[RETRIEVAL] KW hit score={sc} | {preview!r}")

        logger.info(
            f"[RETRIEVAL] Keyword: {len(scored)}/{len(self.excel_docs)} rows matched"
        )
        return [doc for doc, _ in scored[:self.k]]

    # ── Vector pass ───────────────────────────────────────────────
    def _vector_search(self, query: str) -> list[tuple]:
        results = self.vectorstore.similarity_search_with_score(query, k=self.fetch_k)

        if not results:
            logger.warning("[RETRIEVAL] Qdrant returned 0 results")
            return []

        logger.debug("[RETRIEVAL] ── All vector scores ──────────────────────")
        for rank, (doc, score) in enumerate(results, 1):
            src   = doc.metadata.get("source", "?")
            sheet = doc.metadata.get("sheet", "")
            label = f" [{sheet}]" if sheet else ""
            logger.debug(f"[RETRIEVAL]   #{rank:02d} score={score:.4f}  {src}{label}")

        filtered = [(doc, score) for doc, score in results if score >= self.min_score]
        if not filtered:
            logger.warning(
                f"[RETRIEVAL] All scores below min={self.min_score} "
                f"(top={results[0][1]:.4f}). Using top-{self.k} as fallback."
            )
            filtered = results

        filtered.sort(key=lambda x: x[1], reverse=True)
        return filtered

    # ── Main retrieval entry point ────────────────────────────────
    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun = None,
    ) -> list[Document]:

        kw_docs     = self._keyword_search(query)
        vec_results = self._vector_search(query)
        vec_docs    = [doc for doc, _ in vec_results[:self.k]]

        # Merge: keyword hits take priority, vector fills the rest
        seen_hashes: set          = set()
        merged:      list[Document] = []

        for doc in kw_docs + vec_docs:
            h = hashlib.md5(doc.page_content.encode()).hexdigest()
            if h not in seen_hashes:
                seen_hashes.add(h)
                merged.append(doc)
            if len(merged) >= self.k:
                break

        logger.debug("[RETRIEVAL] ── Final chunks → LLM ───────────────────")
        for i, doc in enumerate(merged, 1):
            src     = doc.metadata.get("source", "?")
            dtype   = doc.metadata.get("doc_type", "prose")
            preview = doc.page_content.strip()[:200].replace("\n", " ")
            logger.debug(f"[RETRIEVAL]   [{i}] type={dtype} | {src}")
            logger.debug(f"[RETRIEVAL]       {preview!r}")

        kw_count  = sum(1 for d in merged if d.metadata.get("doc_type") == "excel_row")
        vec_count = len(merged) - kw_count
        logger.info(
            f"[RETRIEVAL] {len(merged)} chunks → "
            f"{kw_count} keyword (Excel) + {vec_count} vector (prose)"
        )
        return merged