"""Tool 1, document search: reuses the hybrid retriever (E5 + ChromaDB + BM25) of the classic RAG."""

import contextlib
import json
import sys
import threading
from pathlib import Path

from ..config import ROOT

SRC_DIR = str(ROOT / "src")
MAX_CHARS_PER_PASSAGE = 800


class DocumentSearch:
    def __init__(self, chunks_path: str, chroma_dir: str, retriever=None):
        self.chunks_path = Path(chunks_path)
        self.chroma_dir = Path(chroma_dir)
        self._retriever = retriever
        self.method = "hybrid" if retriever is not None else None
        self.warning = ""
        self._lock = threading.Lock()

    def _load(self):
        with self._lock:
            if self._retriever is not None:
                return self._retriever
            if not self.chunks_path.exists():
                raise FileNotFoundError(
                    f"Document index not found ({self.chunks_path}). Run: python scripts/build_index.py"
                )
            if SRC_DIR not in sys.path:
                sys.path.append(SRC_DIR)
            chunks = json.loads(self.chunks_path.read_text(encoding="utf-8"))
            # The classic modules print to stdout: keep it clean (needed later for the MCP server).
            with contextlib.redirect_stdout(sys.stderr):
                from retriever import MedicalRetriever

                vector_store = embedder = None
                try:
                    if not self.chroma_dir.exists():
                        raise FileNotFoundError(f"{self.chroma_dir} does not exist")
                    from embeddings import MultilingualEmbedder
                    from vector_store import ChromaVectorStore

                    embedder = MultilingualEmbedder()
                    vector_store = ChromaVectorStore(persist_directory=str(self.chroma_dir))
                    vector_store.create_collection(reset=False)
                    if vector_store.collection.count() == 0:
                        raise ValueError("the vector collection is empty")
                    self.method = "hybrid"
                except Exception as error:  # dense search unavailable: keep working with BM25
                    vector_store = embedder = None
                    self.method = "sparse"
                    self.warning = f"Dense search unavailable, using BM25 only ({error})"
                    print(self.warning, file=sys.stderr)
                self._retriever = MedicalRetriever(vector_store=vector_store, embedder=embedder, documents=chunks)
            return self._retriever

    def search(self, query: str, top_k: int = 5) -> list:
        retriever = self._load()
        results = retriever.retrieve(query=query, method=self.method, top_k=top_k)
        sources = []
        for doc in results:
            if self.method == "sparse" and doc.get("score", 0) <= 0:
                continue  # BM25 score 0 means no word in common with the query
            metadata = doc.get("metadata", {})
            sources.append({
                "type": "documents",
                "key": f"documents:{doc['id']}",
                "title": metadata.get("original_question") or doc["id"],
                "content": doc["content"][:MAX_CHARS_PER_PASSAGE],
                "url": metadata.get("source_url") or "https://github.com/abachaa/MedQuAD",
                "score": round(float(doc.get("score", 0)), 3),
                "query": query,
            })
        return sources
