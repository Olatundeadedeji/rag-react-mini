# Backend - rag-react-mini (v1)

Minimal RAG API with FastAPI, LangChain, Chroma, and Hugging Face (OpenAI optional).

## Features
- Simple HTTP API for question answering over local `.txt` docs
- Automatic document loading and persistent Chroma vector store
- Hugging Face Inference embeddings/LLM by default (can switch to OpenAI)
- Latency logging

## Setup
```bash
cd v1-basic-rag/backend
python -m venv venv
venv\Scripts\activate           # Windows
# source venv/bin/activate      # macOS/Linux
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` (defaults use Hugging Face Inference):
```
LLM_PROVIDER=huggingface
HUGGINGFACEHUB_API_TOKEN=your-hf-token
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
LLM_MODEL=HuggingFaceH4/zephyr-7b-beta
LLM_TASK=conversational
VECTOR_DB_DIR=.chroma_db
DOCS_DIR=data/docs
```
If you prefer OpenAI, set `LLM_PROVIDER=openai` and add `OPENAI_API_KEY`.

Add `.txt` files under `data/docs/`, then run:
```bash
uvicorn app.main:app --reload
```
API lives at http://localhost:8000. Swagger: http://localhost:8000/docs

### Quick test
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is RAG?", "k": 3}'
```

## Configuration
| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_PROVIDER` | `huggingface` | `huggingface` or `openai` |
| `HUGGINGFACEHUB_API_TOKEN` | (required for HF) | HF Inference token |
| `OPENAI_API_KEY` | (required for OpenAI) | OpenAI key |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model |
| `LLM_MODEL` | `HuggingFaceH4/zephyr-7b-beta` | HF repo ID or OpenAI model |
| `LLM_TASK` | `conversational` | HF task (e.g., `conversational`, `text-generation`) |
| `VECTOR_DB_DIR` | `.chroma_db` | Vector DB directory |
| `DOCS_DIR` | `data/docs` | Docs directory |

## How it works
1) Load `.txt` docs from `data/docs/`  
2) Chunk (1000 chars, 200 overlap)  
3) Embed with HF (or OpenAI)  
4) Persist to Chroma  
5) `/ask` retrieves top-k chunks and sends context to the LLM  

## Troubleshooting
- Missing token/key: set `HUGGINGFACEHUB_API_TOKEN` (or `OPENAI_API_KEY` with `LLM_PROVIDER=openai`).
- No docs: add `.txt` files to `data/docs/`.
- Rebuild index: delete `.chroma_db` and restart.
