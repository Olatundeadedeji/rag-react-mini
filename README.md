# rag-react-mini · v1-basic-rag

Minimal Retrieval-Augmented Generation (RAG) project with a FastAPI backend and a React + TypeScript frontend. This version focuses on a simple pipeline over local `.txt` documents exposed via an API and a small playground UI.

## Stack
- Backend: Python, FastAPI, LangChain, Chroma (persistent), OpenAI embeddings + LLM
- Frontend: React + TypeScript, Vite

## Layout
```
v1-basic-rag/
  backend/
    app/               # config, rag_pipeline, FastAPI app
    data/docs/         # local .txt knowledge base
    requirements.txt
    README.md
  frontend/
    src/               # App.tsx, api.ts, main.tsx, styles
    package.json
    README.md
```

## Quickstart
1) Backend
```
cd v1-basic-rag/backend
python -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env         # or create manually
```
Set your API key and paths in `.env` (minimum):
```
OPENAI_API_KEY=sk-...
VECTOR_DB_DIR=.chroma_db
DOCS_DIR=data/docs
```
Add one or more `.txt` files to `data/docs/` (the pipeline builds/loads the index at startup), then run:
```
uvicorn app.main:app --reload
```
Key endpoint: `POST /ask` with body `{"question": "your question", "k": 4}`.

2) Frontend
```
cd v1-basic-rag/frontend
npm install
```
Optional `.env` in the frontend root to point at your backend:
```
VITE_API_URL=http://localhost:8000
```
Start dev server:
```
npm run dev
```
Open the printed URL (usually http://localhost:5173) and use the RAG playground. Make sure the backend is running first.


## What v1 shows
- Loads local text docs into a persistent Chroma store.
- RAG pipeline that embeds, retrieves top-k chunks, builds a context prompt, and queries an LLM.
- UI to enter a question and k, then view answer and latency returned by the backend.
