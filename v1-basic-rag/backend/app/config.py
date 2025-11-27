"""
Configuration module for RAG API.
Loads environment variables and validates required settings.
"""
"""Configuration and validation for the RAG backend."""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "huggingface").lower()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
HUGGINGFACE_API_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN") or os.getenv("HF_API_TOKEN")
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)
LLM_MODEL = os.getenv(
    "LLM_MODEL",
    "HuggingFaceH4/zephyr-7b-beta",
)
LLM_TASK = os.getenv("LLM_TASK", "conversational")  

VECTOR_DB_DIR = os.getenv("VECTOR_DB_DIR", ".chroma_db")
DOCS_DIR = os.getenv("DOCS_DIR", "data/docs")


def validate_config() -> None:
    """
    Validate that all required configuration is present.
    
    Raises:
        ValueError: If provider-specific credentials are missing.
    """
    if LLM_PROVIDER not in {"huggingface", "openai"}:
        raise ValueError("LLM_PROVIDER must be either 'huggingface' or 'openai'")

    if LLM_PROVIDER == "openai":
        if not OPENAI_API_KEY:
            raise ValueError(
                "OPENAI_API_KEY is not set. Please set it in your .env file or environment variables.\n"
                "Example: OPENAI_API_KEY=sk-..."
            )
        if not OPENAI_API_KEY.startswith("sk-"):
            raise ValueError(
                "OPENAI_API_KEY appears to be invalid. It should start with 'sk-'."
            )

    if LLM_PROVIDER == "huggingface" and not HUGGINGFACE_API_TOKEN:
        raise ValueError(
            "HUGGINGFACEHUB_API_TOKEN is required when LLM_PROVIDER=huggingface. "
            "Create one at https://huggingface.co/settings/tokens and set it in your .env."
        )
    
    
    Path(VECTOR_DB_DIR).mkdir(parents=True, exist_ok=True)      
    Path(DOCS_DIR).mkdir(parents=True, exist_ok=True)
    
    print("✓ Configuration validated successfully")
    print(f"  - Provider: {LLM_PROVIDER}")
    print(f"  - Embedding Model: {EMBEDDING_MODEL}")
    print(f"  - LLM Model: {LLM_MODEL}")
    print(f"  - Vector DB Directory: {VECTOR_DB_DIR}")
    print(f"  - Documents Directory: {DOCS_DIR}")
