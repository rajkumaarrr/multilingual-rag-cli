import os

# ══════════════════════════════════════════════════════════════════
# LANGSMITH
# Must be set before any LangChain import. Use setdefault so shell
# environment variables always take precedence over these defaults.
# Get your API key at https://smith.langchain.com → Settings → API Keys
# ══════════════════════════════════════════════════════════════════
os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
os.environ.setdefault("LANGCHAIN_ENDPOINT",   "https://api.smith.langchain.com")
os.environ.setdefault("LANGCHAIN_API_KEY",    "YOUR_LANGSMITH_KEY")
os.environ.setdefault("LANGCHAIN_PROJECT",    "rag-sea-lion")

# ══════════════════════════════════════════════════════════════════
# PATHS
# ══════════════════════════════════════════════════════════════════
DATA_DIR            = "./data"
TESSERACT_CMD       = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# ══════════════════════════════════════════════════════════════════
# VECTOR STORE
# ══════════════════════════════════════════════════════════════════
COLLECTION_NAME     = "testing_the_hydre"
QDRANT_URL          = "http://localhost:6333"
EMBEDDING_MODEL     = "bge-m3"
VECTOR_SIZE         = 1024                  # BGE-M3 output dimension
HNSW_M              = 16
HNSW_EF_CONSTRUCT   = 256

# ══════════════════════════════════════════════════════════════════
# LLM
# ══════════════════════════════════════════════════════════════════
LLM_MODEL           = "aisingapore/Llama-SEA-LION-v3.5-8B-R"
LLM_TEMPERATURE     = 0.1

# ══════════════════════════════════════════════════════════════════
# CHUNKING
# ══════════════════════════════════════════════════════════════════
CHUNK_SIZE          = 800
CHUNK_OVERLAP       = 150
CHUNK_SEPARATORS    = ["\n\n", "\n", "।", "॥", "ฯ", ". ", " ", ""]

# ══════════════════════════════════════════════════════════════════
# RETRIEVAL
# ══════════════════════════════════════════════════════════════════
MIN_RELEVANCE_SCORE = 0.40   # chunks below this score are dropped
MMR_FETCH_K         = 30     # candidates fetched from Qdrant
MMR_K               = 5      # kept after score filtering

# ══════════════════════════════════════════════════════════════════
# RERANKER
# BGE reranker v2-m3 — multilingual cross-encoder, same family as BGE-M3.
# Set RERANKER_ENABLED = False to skip reranking on CPU-only machines.
# Install: pip install FlagEmbedding
# ══════════════════════════════════════════════════════════════════
RERANKER_ENABLED    = True
RERANKER_MODEL      = "BAAI/bge-reranker-v2-m3"
RERANKER_TOP_N      = 3      # keep top-N after reranking from MMR_K candidates
RERANKER_USE_FP16   = True   # faster on GPU; set False for CPU

# ══════════════════════════════════════════════════════════════════
# REDIS CACHE
# ══════════════════════════════════════════════════════════════════
REDIS_HOST          = "localhost"
REDIS_PORT          = 6379
REDIS_DB            = 0
CACHE_TTL           = 60 * 60 * 24   # 24 hours; set None for no expiry
SEMANTIC_THRESHOLD  = 0.85            # cosine similarity cutoff for semantic cache

REDIS_PREFIX_EXACT  = "rag:exact:"
REDIS_PREFIX_VEC    = "rag:vec:"
REDIS_VEC_INDEX_KEY = "rag:vec:index"

# ══════════════════════════════════════════════════════════════════
# SUPPORTED FILE EXTENSIONS
# ══════════════════════════════════════════════════════════════════
SUPPORTED_EXTENSIONS = {
    ".pdf", ".txt", ".docx", ".md",
    ".xlsx", ".xls", ".csv",
    ".png", ".jpeg", ".jpg",
}