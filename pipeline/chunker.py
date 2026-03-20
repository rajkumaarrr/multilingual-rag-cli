import time

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHUNK_SIZE, CHUNK_OVERLAP, CHUNK_SEPARATORS
from setup_logger import setup_logger

logger = setup_logger()

# Module-level splitter — shared across all calls so it isn't recreated
# on every chunk_documents() invocation (e.g. after web scraping).
splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=CHUNK_SEPARATORS,
)


def chunk_documents(docs: list[Document]) -> list[Document]:
    """
    Split prose documents into overlapping chunks.
    Excel rows (doc_type='excel_row') are kept unsplit — their content
    is already row-sized and splitting would destroy the key:value structure
    that the hybrid retriever relies on for keyword matching.

    Returns a flat list of Document chunks ready for embedding and indexing.
    """
    chunks     = []
    excel_kept = 0
    text_split = 0

    t0 = time.perf_counter()
    for doc in docs:
        if doc.metadata.get("doc_type") == "excel_row":
            chunks.append(doc)
            excel_kept += 1
        else:
            split = splitter.split_documents([doc])
            chunks.extend(split)
            text_split += len(split)

    elapsed   = time.perf_counter() - t0
    avg_chars = sum(len(c.page_content) for c in chunks) // max(len(chunks), 1)

    logger.log("TIMING", f"[TIMER] {'Document chunking':<45} {elapsed:.3f}s")
    logger.success(
        f"[CHUNKER] {len(chunks)} chunks "
        f"({text_split} text, {excel_kept} excel rows, ~{avg_chars} chars avg)"
    )
    return chunks


def chunk_web_docs(docs: list[Document]) -> list[Document]:
    """
    Chunk web-scraped documents. Tables from the scraper are kept intact;
    everything else is split normally.
    """
    chunks = []
    for doc in docs:
        if doc.metadata.get("type") == "table":
            chunks.append(doc)
        else:
            chunks.extend(splitter.split_documents([doc]))
    return chunks