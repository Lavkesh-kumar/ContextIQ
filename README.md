
# ContextIQ - A Local RAG Based Secure Document Q&A System

ContextIQ is a fully local Retrieval-Augmented Generation (RAG) system that allows users to upload documents and ask AI-powered questions about their content — without using any external APIs. All processing happens on your machine.

## Features

- **Multi-format Document Support**: PDF, Word (.docx), Excel (.xlsx), PowerPoint (.pptx), and Text (.txt)
- **Two-Stage Retrieval**: Vector similarity search (FAISS) + Knowledge Graph neighbor expansion for richer context
- **AI-Powered Answers**: Leverages OpenVINO Phi-3 mini (int4 quantized) for fast local inference
- **Client-Server Architecture**: FastAPI backend + Streamlit frontend
- **Source Attribution**: Shows which document chunks were used to generate each answer
- **Conversation History**: Tracks all Q&A pairs in the session

## Architecture

```
User Upload → Document Parser → Text Chunker → Embedding Generator → FAISS Index
                                                                            ↓
User Question → Query Embedder → FAISS Search → Graph Expansion → LLM (Phi-3) → Answer
```

### RAG Pipeline Detail

1. Document is parsed and split into chunks (default: 500 chars, 100 overlap)
2. Chunks are embedded using `sentence-transformers/all-MiniLM-L6-v2`
3. Embeddings are stored in a FAISS index
4. A knowledge graph (RDFLib) links adjacent chunks as neighbors
5. At query time: top-k chunks are retrieved via vector search, then expanded with graph neighbors
6. The expanded context is passed to OpenVINO Phi-3 to generate the final answer

## Project Structure

```
ContextIQ/
│
├── client/
│   └── app.py                  # Streamlit frontend (port 8501)
│
├── server/
│   ├── main.py                 # FastAPI backend (port 7860)
│   ├── requirements.txt        # backend-only dependencies (Docker + local backend)
│   ├── start.sh                # container entrypoint — sets OpenVINO LD_LIBRARY_PATH,
│   │                           # starts uvicorn on ${PORT:-7860}
│   ├── download_model.py       # script to download Phi-3 OpenVINO model locally
│   └── scripts/
│       ├── document_parser.py  # PDF, DOCX, XLSX, PPTX, TXT parsers
│       ├── text_processor.py   # chunking + embedding generation
│       ├── vector_store.py     # FAISS index wrapper
│       └── rag_engine.py       # RAG pipeline + knowledge graph + LLM
│
├── model/
│   └── phi-3-openvino/         # ❌ NOT included in GitHub — must be downloaded (see Step 4)
│
├── requirements.txt            # frontend-only dependencies (streamlit, requests)
│                               # used by Streamlit Community Cloud and local client runs
├── Dockerfile                  # backend-only image (python:3.11-slim base,
│                               # installs server/requirements.txt, downloads Phi-3 at
│                               # build time, runs server/start.sh on port 7860)
└── README.md
```

---

## Prerequisites

- Python 3.10+
- ~2 GB disk space for the Phi-3 OpenVINO model
- ~16 GB disk space if building the Docker image (pip deps + model baked into the image)
- Internet connection for first-time model and embedding downloads

---

## Method 1: Local Setup (Recommended for Development)

### Step 1 — Clone the repository

```bash
git clone https://github.com/Lavkesh-kumar/ContextIQ
cd ContextIQ
```

### Step 2 — Create and activate a virtual environment

**Windows:**
```cmd
python -m venv venv
venv\Scripts\activate
```

**macOS/Linux:**
```bash
python -m venv venv
source venv/bin/activate
```

### Step 3 — Install dependencies

Backend (FastAPI, RAG engine, OpenVINO, FAISS, parsers):
```bash
pip install -r server/requirements.txt
```

Frontend (Streamlit client only):
```bash
pip install -r requirements.txt
```

### Step 4 — Download the Phi-3 OpenVINO model

Run this from the `server/` directory:

```bash
cd server
python download_model.py
cd ..
```

This downloads `OpenVINO/Phi-3-mini-4k-instruct-int4-ov` from Hugging Face into `model/phi-3-openvino/`. The model is ~2 GB. This step is only needed once.

### Step 5 — Start the FastAPI server

```bash
cd server
uvicorn main:app --host 0.0.0.0 --port 7860 --workers 1
```

The server starts at `http://localhost:7860`. The model loads on the first document upload (not at startup), so the first ingest call will be slow.

### Step 6 — Start the Streamlit client (new terminal)

```bash
streamlit run client/app.py
```

Opens at `http://localhost:8501`. The sidebar shows **API: Online** when the backend is reachable.

---

## Method 2: Docker (Local Container)

The Dockerfile builds a backend-only image. The Streamlit frontend runs separately on the host.

### Step 1 — Build the image

Run from the repository root (the `.` build context is required):

```bash
docker build -t contextiq-api .
```

The build installs all backend dependencies and downloads the Phi-3 model (~2 GB) into the image at build time.

### Step 2 — Run the container

```bash
docker run -d --name contextiq-api -p 7860:7860 contextiq-api
```

### Step 3 — Verify

```bash
docker logs contextiq-api
# expect: Uvicorn running on http://0.0.0.0:7860

curl http://localhost:7860/health
# expect: {"status":"ok"}
```

### Step 4 — Run the Streamlit frontend against the container

```bash
# Windows PowerShell
$env:API_URL = "http://localhost:7860"; streamlit run client/app.py

# macOS/Linux
API_URL=http://localhost:7860 streamlit run client/app.py
```

### Step 5 — Container operations

```bash
docker stop contextiq-api       # stop
docker start contextiq-api      # restart (in-memory documents are cleared on restart)
docker rm -f contextiq-api      # remove before rebuilding with the same name
docker logs -f contextiq-api    # stream logs
```

---


## API Reference

### `GET /health`
Returns `{"status": "ok"}` when the server is running.

### `POST /v1/documents`
Upload and index a document.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `file` | file | required | Document file (pdf, docx, xlsx, pptx, txt) |
| `chunk_size` | int | 500 | Characters per chunk (100–2000) |
| `chunk_overlap` | int | 100 | Overlap between chunks (0 to chunk_size-1) |

Response:
```json
{
  "doc_id": "abc123",
  "filename": "report.pdf",
  "file_type": "pdf",
  "num_chunks": 42,
  "created_at": "2024-01-01T00:00:00+00:00"
}
```

### `POST /v1/query`
Query an indexed document.

```json
{
  "doc_id": "abc123",
  "question": "What are the key findings?",
  "k": 3
}
```

Response:
```json
{
  "doc_id": "abc123",
  "question": "What are the key findings?",
  "answer": "The key findings are...",
  "sources": ["chunk text 1", "chunk text 2"],
  "num_sources": 2
}
```

---

## Using the Streamlit UI

1. Upload a document from the sidebar (PDF, DOCX, PPTX, XLSX, TXT)
2. Wait for processing — a success message shows the chunk count
3. Type a question and click **Ask**
4. View the answer with expandable source chunks
5. Use **Clear Chat History** to reset Q&A history
6. Use **Reset Document** to upload a new document

The sidebar also shows live API status (Online/Unreachable).

---

## Configuration

The backend reads these environment variables at startup:

| Variable | Default | Description |
|---|---|---|
| `CONTEXTIQ_MODEL_PATH` | `../model/phi-3-openvino` | Path to the OpenVINO model directory |
| `CONTEXTIQ_DEVICE` | `CPU` | OpenVINO inference device |
| `CONTEXTIQ_MAX_NEW_TOKENS` | `512` (local) / `256` (Docker) | Max tokens per generated answer |
| `CONTEXTIQ_CORS_ALLOW_ORIGINS` | `*` | Allowed CORS origins |
| `PORT` | `7860` | Port uvicorn binds to (Docker/Spaces) |

The Streamlit frontend reads:

| Variable / Secret | Default | Description |
|---|---|---|
| `API_URL` | `http://localhost:7860` | Backend URL the frontend calls |

In the Streamlit sidebar you can also adjust **Number of chunks to retrieve** (1–10): higher values pass more context to the LLM but increase response time.

---

## Example Use Cases

1. **Research Papers**: Ask about methodologies, findings, and conclusions from PDFs
2. **Legal Documents**: Query contracts and agreements for specific clauses
3. **Business Reports**: Extract insights from quarterly reports and presentations
4. **Technical Documentation**: Search for procedures and configurations
5. **Academic Notes**: Ask questions about lecture slides and study materials

---

## Technical Stack

| Layer | Technology |
|---|---|
| Frontend | Streamlit |
| Backend | FastAPI + Uvicorn |
| Containerisation | Docker (`python:3.11-slim`) |
| Document Parsing | PyMuPDF, python-docx, python-pptx, pandas |
| Text Chunking | LangChain text splitters |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`) |
| Vector Store | FAISS (CPU) |
| Knowledge Graph | RDFLib |
| LLM | OpenVINO Phi-3 mini int4 (`openvino-genai`) |

---

## Quick Reference

```
┌─────────────────────────────────────────────────────────┐
│  QUICK REFERENCE                                        │
├─────────────────────────────────────────────────────────┤
│  Backend deps:   pip install -r server/requirements.txt │
│  Frontend deps:  pip install -r requirements.txt        │
│  Start Server:   cd server && uvicorn main:app          │
│                  --host 0.0.0.0 --port 7860             │
│  Start Client:   streamlit run client/app.py            │
│  Docker build:   docker build -t contextiq-api .        │
│  Docker run:     docker run -d --name contextiq-api     │
│                  -p 7860:7860 contextiq-api             │
│  Health check:   curl http://localhost:7860/health      │
│  Upload Doc:     Sidebar → Browse files → Select file   │
│  Ask Question:   Type → Click Ask                       │
│  Adjust Chunks:  Drag slider (1-10)                     │
│  Clear History:  Click "Clear Chat History"             │
│  New Document:   Click "Reset Document"                 │
│  Stop:           Ctrl+C in terminal                     │
└─────────────────────────────────────────────────────────┘
```

---

## Author

**Lavkesh Kumar**
GitHub: [github.com/Lavkesh-kumar](https://github.com/Lavkesh-kumar)
