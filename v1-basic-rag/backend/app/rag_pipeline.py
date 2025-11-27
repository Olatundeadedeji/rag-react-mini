"""RAG pipeline implementation using LangChain, Chroma, and OpenAI / Hugging Face."""

import json
import shutil
from pathlib import Path
from typing import List, Optional

from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_huggingface import ChatHuggingFace, HuggingFaceEmbeddings, HuggingFaceEndpoint
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app import config


class RAGPipeline:
    """
    Retrieval-Augmented Generation pipeline for question answering over documents.
    """

    def __init__(self):
        """Initialize the RAG pipeline with embeddings and LLM based on provider."""
        print("Initializing RAG Pipeline...")

        provider = config.LLM_PROVIDER

        if provider == "openai":
            self.embeddings = OpenAIEmbeddings(
                openai_api_key=config.OPENAI_API_KEY,
                model=config.EMBEDDING_MODEL,
            )
            self.llm = ChatOpenAI(
                openai_api_key=config.OPENAI_API_KEY,
                model=config.LLM_MODEL,
                temperature=0.1,
            )
        else:
            self.embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
            base_llm = HuggingFaceEndpoint(
                repo_id=config.LLM_MODEL,
                huggingfacehub_api_token=config.HUGGINGFACE_API_TOKEN,
                task=config.LLM_TASK,
                temperature=0.1,
                max_new_tokens=512,
            )
            self.llm = ChatHuggingFace(llm=base_llm, temperature=0.1)

        
        self.vectorstore: Optional[Chroma] = None

        # Ensure vectorstore is ready (load existing or build new)
        self._ensure_vectorstore()

        print("✓ RAG Pipeline initialized successfully")

    # -------------------------------------------------------------------------
    # Document loading
    # -------------------------------------------------------------------------
    def load_docs(self, docs_path: str = None) -> List[Document]:
        """
        Load all .txt files from the specified directory.

        Args:
            docs_path: Path to directory containing .txt files.
                       Defaults to config.DOCS_DIR.

        Returns:
            List of LangChain Document objects with metadata.
        """
        if docs_path is None:
            docs_path = config.DOCS_DIR

        docs_dir = Path(docs_path)
        if not docs_dir.exists():
            raise FileNotFoundError(f"Documents directory not found: {docs_path}")

        documents: List[Document] = []
        txt_files = list(docs_dir.glob("*.txt"))

        if not txt_files:
            raise ValueError(f"No .txt files found in {docs_path}")

        print(f"Loading {len(txt_files)} document(s) from {docs_path}...")

        for txt_file in txt_files:
            with open(txt_file, "r", encoding="utf-8") as f:
                content = f.read()

            # Create a Document with source metadata
            doc = Document(
                page_content=content,
                metadata={"source": txt_file.name},
            )
            documents.append(doc)
            print(f"  ✓ Loaded: {txt_file.name} ({len(content)} chars)")

        return documents

    # -------------------------------------------------------------------------
    # Index metadata helpers
    # -------------------------------------------------------------------------
    def _meta_path(self) -> Path:
        return Path(config.VECTOR_DB_DIR) / "index_meta.json"

    def _load_meta(self) -> Optional[dict]:
        path = self._meta_path()
        if path.exists():
            try:
                return json.loads(path.read_text())
            except Exception as e:
                print(f"Warning: failed to read index metadata: {e}")
        return None

    def _write_meta(self) -> None:
        meta = {
            "provider": config.LLM_PROVIDER,
            "embedding_model": config.EMBEDDING_MODEL,
            "llm_model": config.LLM_MODEL,
            "llm_task": config.LLM_TASK,
        }
        self._meta_path().write_text(json.dumps(meta, indent=2))

    def _meta_matches(self) -> bool:
        meta = self._load_meta()
        if not meta:
            return False
        return (
            meta.get("provider") == config.LLM_PROVIDER
            and meta.get("embedding_model") == config.EMBEDDING_MODEL
            and meta.get("llm_task") == config.LLM_TASK
        )

    # -------------------------------------------------------------------------
    # Index building / loading
    # -------------------------------------------------------------------------
    def build_index(self, docs_path: str = None, force: bool = False) -> None:
        """
        Build a new Chroma vector store from documents and persist to disk.

        Args:
            docs_path: Path to directory containing .txt files.
                      Defaults to config.DOCS_DIR.
            force: If False and a persisted index already exists and matches,
                   skip rebuild.
        """
        db_path = Path(config.VECTOR_DB_DIR)

        if (
            not force
            and db_path.exists()
            and any(db_path.iterdir())
            and self._meta_matches()
        ):
            print(
                "Vector index already exists and matches current embedding "
                "settings; skipping rebuild (use force=True to rebuild)."
            )
            self.load_index()
            return

        if db_path.exists() and any(db_path.iterdir()):
            print("Existing vector index detected with different settings; rebuilding...")
            shutil.rmtree(db_path, ignore_errors=True)

        print("Building new vector index...")


        documents = self.load_docs(docs_path)


        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
        )
        splits = text_splitter.split_documents(documents)
        print(f"Split into {len(splits)} chunk(s)")

        self.vectorstore = Chroma.from_documents(
            documents=splits,
            embedding=self.embeddings,
            persist_directory=config.VECTOR_DB_DIR,
        )

     
        self.vectorstore.persist()
        self._write_meta()

        print(f"✓ Vector index built and persisted to {config.VECTOR_DB_DIR}")

    def load_index(self) -> None:
        """Load an existing Chroma vector store from disk."""
        print(f"Loading existing vector index from {config.VECTOR_DB_DIR}...")

        self.vectorstore = Chroma(
            persist_directory=config.VECTOR_DB_DIR,
            embedding_function=self.embeddings,
        )

        print("✓ Vector index loaded successfully")

    def _ensure_vectorstore(self) -> None:
        """
        Ensure vectorstore is loaded. If it doesn't exist, build a new one.
        """
        db_path = Path(config.VECTOR_DB_DIR)

       
        if db_path.exists() and any(db_path.iterdir()) and self._meta_matches():
            try:
                self.load_index()
                return
            except Exception as e:
                print(f"Warning: Failed to load existing index: {e}")
                print("Building new index...")
        elif db_path.exists() and any(db_path.iterdir()):
            print("Index metadata missing or mismatched; rebuilding index...")
            shutil.rmtree(db_path, ignore_errors=True)

    
        self.build_index()

    # -------------------------------------------------------------------------
    # QA / Inference
    # -------------------------------------------------------------------------
    def answer(self, question: str, k: int = 4) -> str:
        """
        Answer a question using retrieval-augmented generation.

        Args:
            question: The question to answer.
            k: Number of documents to retrieve for context.

        Returns:
            The generated answer as a string.
        """
        if self.vectorstore is None:
          
            self._ensure_vectorstore()
            if self.vectorstore is None:
                raise RuntimeError(
                    "Vector store not initialized; check embeddings "
                    "credentials and docs directory."
                )

       
        retrieved_docs = self.vectorstore.similarity_search(question, k=k)


        context_parts: List[str] = []
        for i, doc in enumerate(retrieved_docs, 1):
            source = doc.metadata.get("source", "unknown")
            context_parts.append(f"[{source}]\n{doc.page_content}")

        context = "\n\n".join(context_parts)

        # Build prompt
        prompt = f"""You are a helpful assistant that answers questions based only on the provided context.

Context:
{context}

Question: {question}

Instructions:
- Answer the question using ONLY the information from the context above.
- If the context doesn't contain enough information to answer the question, say "I don't know based on the provided documents."
- Be concise and accurate.
- Cite the source document when relevant (e.g., "According to [filename]...").

Answer:"""

        # Get response from LLM
        response = self.llm.invoke(prompt)

      
        answer_text = response.content if hasattr(response, "content") else str(response)

        return answer_text
