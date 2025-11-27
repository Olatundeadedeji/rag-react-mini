"""
FastAPI application for RAG-based question answering.
"""
import time
from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app import config
from app.rag_pipeline import RAGPipeline

config.validate_config()


app = FastAPI(
    title="RAG API",
    description="Retrieval-Augmented Generation API for question answering over documents",
    version="1.0.0"
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize RAG pipeline (global instance)
print("\n" + "="*60)
print("Starting RAG API v1")
print("="*60 + "\n")

pipeline = RAGPipeline()

print("\n" + "="*60)
print("RAG API is ready to accept requests")
print("="*60 + "\n")


# Request/Response Models
class AskRequest(BaseModel):
    """Request model for /ask endpoint."""
    question: str = Field(..., description="The question to answer", min_length=1)
    k: Optional[int] = Field(4, description="Number of documents to retrieve", ge=1, le=10)


class AskResponse(BaseModel):
    """Response model for /ask endpoint."""
    answer: str = Field(..., description="The generated answer")
    latency_ms: float = Field(..., description="Response latency in milliseconds")
    used_k: int = Field(..., description="Number of documents used for context")


class HealthResponse(BaseModel):
    """Response model for /health endpoint."""
    status: str = Field(..., description="Health status")


# API Endpoints
@app.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint.
    
    Returns:
        Health status of the API.
    """
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
async def ask_question(request: AskRequest):
    """
    Answer a question using RAG.
    
    Args:
        request: Question and retrieval parameters.
    
    Returns:
        Generated answer with metadata.
    """

    start_time = time.perf_counter()
    
    try:
       
        answer = pipeline.answer(question=request.question, k=request.k)
        
        
        end_time = time.perf_counter()
        latency_ms = (end_time - start_time) * 1000
        
      
        print(f"[RAG v1] question='{request.question[:50]}...' latency_ms={latency_ms:.2f}")
        
        return AskResponse(
            answer=answer,
            latency_ms=round(latency_ms, 2),
            used_k=request.k
        )
    
    except Exception as e:
      
        end_time = time.perf_counter()
        latency_ms = (end_time - start_time) * 1000
        
        print(f"[RAG v1] ERROR: question='{request.question[:50]}...' latency_ms={latency_ms:.2f} error={str(e)}")
        
        raise HTTPException(
            status_code=500,
            detail=f"Failed to process question: {str(e)}"
        )


@app.get("/")
async def root():
    """
    Root endpoint with API information.
    """
    return {
        "name": "RAG API",
        "version": "1.0.0",
        "description": "Retrieval-Augmented Generation API for question answering",
        "endpoints": {
            "health": "/health",
            "ask": "/ask (POST)",
            "docs": "/docs"
        }
    }

