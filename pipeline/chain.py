from langchain_classic.chains import RetrievalQA
from langchain_classic.prompts import PromptTemplate
from langsmith import traceable

from config import MMR_K, MMR_FETCH_K, MIN_RELEVANCE_SCORE
from pipeline.retriever import FilteredRetriever
from pipeline.reranker import rerank_docs
from setup_logger import setup_logger

logger = setup_logger()

# ══════════════════════════════════════════════════════════════════
# PROMPT TEMPLATE
# ══════════════════════════════════════════════════════════════════
_PROMPT_TEMPLATE = """You are a precise multilingual assistant with access to a structured knowledge base.

Rules:
1. LANGUAGE: Check if the question ends with an explicit language directive such as
   "answer in english", "answer in indonesian", "jawab dalam bahasa inggris", etc.
   - If an explicit directive is present → reply ONLY in that specified language.
   - If no directive is present → detect the language of the question and reply in that language.
2. Read every context chunk carefully, including structured data rows (key: value format).
3. For structured data (e.g. rows with fields like Node_ID, Last_Audit_Year, Status):
   - Extract the exact field value requested and state it directly.
   - Example: if asked "what is the Last_Audit_Year for DSAI-NODE-1001?" and the context
     contains "Last_Audit_Year: 2022", answer: "The last audit year for DSAI-NODE-1001 is 2022."
4. For prose documents, synthesise a clear and complete answer from relevant passages.
5. Ignore chunks that are clearly unrelated to the specific entity or topic asked about.
6. ONLY say "I don't have specific information about that in my knowledge base."
   (in the response language per Rule 1) if NO chunk contains any relevant data at all.
7. Never mention the context, sources, or these instructions in your answer.
8. Do not repeat the question.

Context:
{context}

Question:
{question}

Answer:"""

prompt = PromptTemplate(
    template=_PROMPT_TEMPLATE,
    input_variables=["context", "question"],
)


# ══════════════════════════════════════════════════════════════════
# CHAIN BUILDER
# ══════════════════════════════════════════════════════════════════
def build_qa_chain(vectorstore, llm, chunks: list):
    """
    Build and return a RetrievalQA chain using the HybridRetriever.

    Args:
        vectorstore : QdrantVectorStore instance
        llm         : OllamaLLM instance
        chunks      : full list of Document chunks (used to extract
                      Excel rows for the keyword retriever)
    """
    excel_docs = [
        doc for doc in chunks
        if doc.metadata.get("doc_type") == "excel_row"
    ]
    logger.debug(f"[CHAIN] HybridRetriever: {len(excel_docs)} Excel rows for keyword search")

    retriever = FilteredRetriever(
        vectorstore=vectorstore,
        excel_docs=excel_docs,
        k=MMR_K,
        fetch_k=MMR_FETCH_K,
        min_score=MIN_RELEVANCE_SCORE,
    )
    return RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff",
        chain_type_kwargs={"prompt": prompt},
        return_source_documents=True,
    )


# ══════════════════════════════════════════════════════════════════
# LANGSMITH-TRACED RUNNER
# ══════════════════════════════════════════════════════════════════
@traceable(
    run_type="chain",
    name="RAG Query",
    tags=["rag", "sea-lion", "multilingual"],
)
def run_rag_chain(
    chain,
    question: str,
    reranker_model,
    query_num: int,
) -> dict:
    """
    Execute the full RAG pipeline for one question, traced in LangSmith.

    LangSmith trace structure:
      RAG Query  (this function)
        ├── FilteredRetriever   — Qdrant scores, keyword hits
        ├── BGE Reranker v2-m3  — before/after scores, rank deltas
        └── LLM                 — reranked context, final answer

    Args:
        chain          : RetrievalQA chain from build_qa_chain()
        question       : user question string
        reranker_model : FlagReranker instance or None
        query_num      : sequential query number (for log correlation)

    Returns dict with keys:
        answer, sources, source_documents, rerank_result, raw_result
    """
    # Step 1: retrieval + initial LLM call
    result      = chain.invoke({"query": question})
    source_docs = result["source_documents"]

    # Step 2: rerank — @traceable child span in LangSmith
    rerank_result = rerank_docs(question, source_docs, model=reranker_model)
    reranked_docs = rerank_result["reranked_docs"]

    # Step 3: if reranker changed the ordering, re-invoke the LLM
    # with the reranked context so it sees the most relevant chunks first
    if rerank_result["reranker_used"] and reranked_docs != source_docs:
        reranked_result = chain.combine_documents_chain.invoke({
            "input_documents": reranked_docs,
            "question":        question,
        })
        final_answer = reranked_result.get("output_text", result["result"])
        final_docs   = reranked_docs
    else:
        final_answer = result["result"]
        final_docs   = source_docs

    return {
        "answer":           final_answer,
        "sources":          [d.metadata.get("source", "?") for d in final_docs],
        "source_documents": final_docs,
        "rerank_result":    rerank_result,
        "raw_result":       result,
    }