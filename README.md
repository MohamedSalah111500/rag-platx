# PLATX RAG API

Multi-tenant Retrieval Augmented Generation (RAG) API for the PLATX education platform.

Upload content with a tenant ID, it gets chunked and stored as vectors in Pinecone. Then ask questions and get AI-generated answers based on that content.

## How It Works

```
Ingest:  Content → Chunk Text → Embed (sentence-transformers) → Store in Pinecone
Ask:     Question → Embed → Search Pinecone → Build Context → DeepSeek LLM → Answer
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/tenants/{tenant_id}/ingest` | Upload and index content |
| `POST` | `/tenants/{tenant_id}/ask` | Ask a question using RAG |
| `GET` | `/health` | Health check |

## Run Locally

### 1. Clone the repository

```bash
git clone <repo-url>
cd rag-platx
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

- **Windows:** `.venv\Scripts\activate`
- **Linux/Mac:** `source .venv/bin/activate`

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set up environment variables

```bash
cp .env.example .env
```

Edit `.env` and add your API keys:

- `PINECONE_API_KEY` — get from [pinecone.io](https://www.pinecone.io/)
- `DEEPSEEK_API_KEY` — get from [platform.deepseek.com](https://platform.deepseek.com/)

### 5. Run the server

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`

Swagger docs at `http://localhost:8000/docs`

## Usage Examples

### Ingest content

```bash
curl -X POST http://localhost:8000/tenants/my-profile/ingest \
  -H "Content-Type: application/json" \
  -d '{
    "data_type": "news",
    "content": "Python 3.12 introduces improved error messages and performance optimizations.",
    "source_id": "news-001"
  }'
```

### Ask a question

```bash
curl -X POST http://localhost:8000/tenants/my-profile/ask \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is new in Python 3.12?"
  }'
```

## Tech Stack

- **FastAPI** — web framework
- **Pinecone** — vector database
- **sentence-transformers** — local text embeddings (all-MiniLM-L6-v2)
- **DeepSeek** — LLM for answer generation
- **httpx** — async HTTP client
