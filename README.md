# 🌏 Multilingual RAG Pipeline

A production-ready Retrieval-Augmented Generation (RAG) pipeline built for Southeast Asian languages, powered by **SEA-LION**, **BGE-M3**, and **Qdrant**. Supports a terminal chat interface via `main.py`.

---

## ✨ Features

- **Multilingual** — Thai, Indonesian, Vietnamese, Filipino, Malay, Hindi, Tamil, Bengali, English, and more
- **Hybrid retriever** — keyword-exact search for structured Excel data + vector similarity for prose documents
- **BGE-M3 embeddings** — 1024-dim multilingual embeddings via Ollama
- **SEA-LION 8B LLM** — Llama-based model fine-tuned for Southeast Asian languages
- **BGE Reranker v2-m3** — cross-encoder reranker trims retrieved chunks to top-3 before LLM inference
- **Two-layer Redis cache** — exact SHA-256 cache + semantic cosine similarity cache with language-directive guard
- **LangSmith tracing** — full observability for every retrieval, rerank, and LLM call
- **URL scraping** — scrape and index any website directly from the chat loop
- **Clean split-file architecture** — each concern lives in its own module

---

## 🗂 Project Structure

```
rag_project/
├── main.py                  # Startup + terminal chat loop
├── config.py                # All constants, model names, thresholds
├── setup_logger.py          # Loguru logger (terminal + file output)
├── web_scraper.py           # URL scraping and HTML table extraction
├── docker-compose.yml       # Redis + Qdrant services
├── requirements.txt         # Python dependencies
├── .gitignore
│
├── pipeline/
│   ├── __init__.py
│   ├── loader.py            # Document loading (PDF, DOCX, Excel, images, OCR)
│   ├── chunker.py           # Text splitting, Excel rows kept unsplit
│   ├── retriever.py         # FilteredRetriever — hybrid keyword + vector search
│   ├── reranker.py          # BGE reranker, LangSmith-traced
│   └── chain.py             # Prompt template, QA chain builder, run_rag_chain()
│
└── cache/
    ├── __init__.py
    └── rag_cache.py         # RAGCache — exact + semantic Redis cache
```

---

## 🖥 System Requirements

| Component | Requirement |
|---|---|
| Python | 3.11.3 or higher |
| OS | Windows 10/11, macOS, or Linux |
| RAM | 8 GB minimum, 16 GB recommended |
| GPU | Optional but strongly recommended for LLM inference |
| Docker | Required for Redis and Qdrant |

---

## ⚙️ Prerequisites — Install Before Running

### 1. Docker Desktop
Download and install from [https://www.docker.com/products/docker-desktop](https://www.docker.com/products/docker-desktop)

### 2. Ollama
Download and install from [https://ollama.com](https://ollama.com)

After installing, pull the required models:
```bash
ollama pull bge-m3
ollama pull aisingapore/Llama-SEA-LION-v3.5-8B-R
```

### 3. Tesseract OCR *(only needed for scanned PDFs and image files)*

**Windows:**
Download the installer from [https://github.com/UB-Mannheim/tesseract/wiki](https://github.com/UB-Mannheim/tesseract/wiki)
Default install path: `C:\Program Files\Tesseract-OCR\tesseract.exe`

**macOS:**
```bash
brew install tesseract
```

**Linux (Ubuntu/Debian):**
```bash
sudo apt install tesseract-ocr
```

### 4. Poppler *(only needed for scanned PDF OCR)*

**Windows:**
Download from [https://github.com/oschwartz10612/poppler-windows/releases](https://github.com/oschwartz10612/poppler-windows/releases), extract, and note the `bin/` folder path.

**macOS:**
```bash
brew install poppler
```

**Linux:**
```bash
sudo apt install poppler-utils
```

---

## 🚀 Setup & Installation

### Step 1 — Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
cd YOUR_REPO_NAME
```

### Step 2 — Create a virtual environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### Step 3 — Install Python dependencies
```bash
pip install -r requirements.txt
```

> **Note:** `FlagEmbedding` (the reranker) is optional. The pipeline runs without it — reranking is automatically disabled if not installed.

### Step 4 — Start Redis and Qdrant
```bash
docker compose up -d
```

Verify both containers are running:
```bash
docker ps
```
You should see `rag-redis` and `rag-qdrant` listed.

### Step 5 — Configure paths and API keys

Open `config.py` and update:

```python
# Tesseract path — Windows only (macOS/Linux auto-detected)
TESSERACT_CMD = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# LangSmith API key — optional, get one at https://smith.langchain.com
# Settings → API Keys → Create API Key
```

Also update in `config.py`:
```python
os.environ.setdefault("LANGCHAIN_API_KEY", "YOUR_LANGSMITH_API_KEY_HERE")
```

### Step 6 — Add your documents
Create a `data/` folder in the project root and place your files inside:
```bash
mkdir data
# copy your PDFs, Word docs, Excel files, CSVs, images etc. into data/
```

Supported file types: `.pdf` `.txt` `.docx` `.md` `.xlsx` `.xls` `.csv` `.png` `.jpg` `.jpeg`

---

## ▶️ Running the Pipeline

```bash
python main.py
```

This will:
1. Connect to Qdrant and Redis
2. Validate LangSmith connection
3. Load all documents from `./data`
4. Chunk, embed, and index them into Qdrant
5. Start the terminal chat loop

**Chat commands:**

| Input | Action |
|---|---|
| Type a question | Get an answer via RAG |
| `!your question` | Bypass cache — force fresh retrieval |
| Paste a URL | Scrape and index that website |
| `exit` or `quit` | Shut down |

---

## 🌐 Language Directives

Append a directive to your question to force the response language:

| Directive | Response language |
|---|---|
| `answer in english` | English |
| `answer in indonesian` / `jawab dalam bahasa indonesia` | Indonesian |
| `answer in thai` / `ตอบเป็นภาษาไทย` | Thai |
| `answer in vietnamese` | Vietnamese |
| `answer in malay` | Malay |
| `answer in filipino` / `answer in tagalog` | Filipino |
| `answer in hindi` | Hindi |

**Example:**
```
ประชากรของประเทศไทยในปี 2567 มีกี่คน answer in english
```

---

## 🧠 How It Works

```
User question
      │
      ▼
Redis cache lookup
  ├── Exact match   (SHA-256 hash → instant O(1) lookup)
  └── Semantic match (BGE-M3 cosine similarity scan)
      │ cache miss
      ▼
Hybrid Retriever (pipeline/retriever.py)
  ├── Keyword pass  → exact substring match on Excel row IDs
  └── Vector pass   → Qdrant cosine similarity (BGE-M3, 1024-dim)
      │
      ▼
BGE Reranker v2-m3 (pipeline/reranker.py)
  └── top-5 chunks re-scored → top-3 kept
      │
      ▼
SEA-LION 8B LLM (pipeline/chain.py)
  └── answer generated with reranked context
      │
      ▼
Redis cache store (exact + semantic)
      │
      ▼
Answer returned to user
```

---

## 🔧 Configuration

All tunable parameters live in `config.py`:

```python
COLLECTION_NAME     = "testing_the_hydre"   # Qdrant collection name
CHUNK_SIZE          = 800                    # Characters per chunk
CHUNK_OVERLAP       = 150                    # Overlap between chunks
MIN_RELEVANCE_SCORE = 0.40                   # Min Qdrant score to keep a chunk
MMR_FETCH_K         = 30                     # Candidates fetched from Qdrant
MMR_K               = 5                      # Kept after score filter
RERANKER_TOP_N      = 3                      # Kept after reranking
SEMANTIC_THRESHOLD  = 0.85                   # Cosine similarity for cache hit
CACHE_TTL           = 86400                  # Cache expiry in seconds (24h)
RERANKER_ENABLED    = True                   # Set False to disable reranker
RERANKER_USE_FP16   = True                   # Set False for CPU-only machines
```

---

## 📊 LangSmith Tracing (Optional)

Get a free API key at [https://smith.langchain.com](https://smith.langchain.com) → Settings → API Keys.

Set it in `config.py`:
```python
os.environ.setdefault("LANGCHAIN_API_KEY", "lsv2_pt_...")
```

Each query creates a trace showing:
- Retrieval scores for all Qdrant candidates
- Reranker before/after scores and rank deltas
- LLM input context and final output
- Full latency breakdown per step

---

## 🐳 Docker Services

| Service | Port | Purpose |
|---|---|---|
| Qdrant | 6333 (HTTP), 6334 (gRPC) | Vector store for document embeddings |
| Redis | 6379 | Exact + semantic answer cache |

**Useful commands:**
```bash
# Start services
docker compose up -d

# Stop services
docker compose down

# Clear Redis cache (run after code updates)
docker exec rag-redis redis-cli FLUSHDB

# View logs
docker logs rag-redis
docker logs rag-qdrant
```

---

## ⚡ Performance Notes

| Component | Typical time |
|---|---|
| BGE-M3 embedding | 5–15s per call (cached in-memory after first call) |
| Qdrant vector search | ~0.1s |
| BGE Reranker scoring | 0.5–2s |
| SEA-LION LLM inference | ~250s on CPU · ~3–8s on GPU |
| Redis cache hit | <1s total |

For best performance, run Ollama with GPU acceleration:
```bash
nvidia-smi    # verify GPU is visible
ollama ps     # shows whether models are on GPU or CPU
```

---

## 📁 Supported File Types

| Extension | Loader | Notes |
|---|---|---|
| `.pdf` | PyMuPDF | Falls back to Tesseract OCR for scanned PDFs |
| `.docx` | Unstructured | |
| `.txt` | TextLoader | UTF-8 encoding |
| `.md` | Unstructured | |
| `.xlsx` / `.xls` | pandas | Each row becomes a separate document for keyword search |
| `.csv` | CSVLoader | |
| `.png` / `.jpg` / `.jpeg` | Tesseract OCR | Requires Tesseract installed |

---

## 🛠 Troubleshooting

**Qdrant / Redis not connecting**
```bash
docker compose up -d
docker ps    # verify rag-redis and rag-qdrant are running
```

**Tesseract not found (Windows)**

Update `TESSERACT_CMD` in `config.py`:
```python
TESSERACT_CMD = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
```

**Reranker disabled on startup**
```bash
pip install FlagEmbedding
```

**Cache returning wrong language after a code update**
```bash
docker exec rag-redis redis-cli FLUSHDB
```

**LLM running on CPU (very slow)**
```bash
ollama ps    # check if model is loaded on GPU
```
Ensure your GPU drivers and CUDA are installed and that Ollama can detect your GPU.

**`NameError` or `ImportError` on startup**

Make sure you are running from inside the `rag_project/` directory:
```bash
cd rag_project
python main.py
```

---

## 📄 License

MIT License — free to use, modify, and distribute.