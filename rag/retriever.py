"""
rag/retriever.py
Dash — ChromaDB RAG Retriever

Takes a query string, embeds it with MiniLM-L6-v2, queries the ChromaDB
collection 'clutch_notes', and returns the top-k most similar text chunks.

Usage:
    from rag.retriever import retrieve
    chunks = retrieve("What is a binary search tree?", k=3)
"""

import os
import sys
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).parent.parent))
from dotenv import load_dotenv
load_dotenv()

import chromadb
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CHROMA_PATH     = os.getenv("CHROMA_PATH", "./db")
COLLECTION_NAME = "clutch_notes"
EMBEDDER_MODEL  = os.getenv("EMBEDDER_MODEL", "all-MiniLM-L6-v2")
DEFAULT_K       = int(os.getenv("TOP_K_CHUNKS", "3"))
USE_RERANKER    = os.getenv("USE_RERANKER", "1") != "0"   # disable via env if needed

# ---------------------------------------------------------------------------
# Singletons
# ---------------------------------------------------------------------------
_embedder   = None
_client     = None
_collection = None   # cached after first verified fetch
_reranker   = None   # CrossAttentionReranker — loaded lazily
_reranker_loaded = False


def _get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        print(f"[RETRIEVE] Loading embedder: {EMBEDDER_MODEL} ...")
        _embedder = SentenceTransformer(EMBEDDER_MODEL)
        print("[RETRIEVE] Embedder loaded ✓")
    return _embedder


def _get_client() -> chromadb.PersistentClient:
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=CHROMA_PATH)
    return _client


def _get_collection():
    """Returns cached collection; loads on first call."""
    global _collection
    if _collection is not None:
        return _collection
    client = _get_client()
    try:
        _collection = client.get_collection(COLLECTION_NAME)
    except Exception:
        raise RuntimeError(
            f"ChromaDB collection '{COLLECTION_NAME}' not found at '{CHROMA_PATH}'. "
            "Run 'python ingest/ingest.py' first to ingest your notes."
        )
    print(f"[RETRIEVE] Collection '{COLLECTION_NAME}' ({_collection.count()} chunks) loaded ✓")
    return _collection


def _get_reranker():
    """Lazily loads the cross-attention reranker. Returns None if not trained."""
    global _reranker, _reranker_loaded
    if _reranker_loaded:
        return _reranker
    _reranker_loaded = True
    if not USE_RERANKER:
        return None
    try:
        from rag.reranker import load_reranker
        _reranker = load_reranker()
        if _reranker is not None:
            print("[RETRIEVE] Cross-attention reranker loaded ✓")
        else:
            print("[RETRIEVE] Reranker not trained — using cosine similarity ranking.")
    except Exception as e:
        print(f"[RETRIEVE] Reranker load failed ({e}) — using cosine similarity ranking.")
        _reranker = None
    return _reranker


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def retrieve(query: str, k: int = DEFAULT_K) -> List[str]:
    """
    Returns the top-k relevant text chunks from ChromaDB for the given query.

    Args:
        query: The question/transcript to find context for.
        k:     Number of top chunks to return (default: 3).

    Returns:
        List of strings (the retrieved document chunks).

    Raises:
        RuntimeError: If the ChromaDB collection is not found (ingest.py not run).
    """
    embedder   = _get_embedder()
    collection = _get_collection()

    # Embed query
    query_emb = embedder.encode([query], show_progress_bar=False)
    query_vec = query_emb.tolist()

    # Retrieve more candidates than needed so reranker has room to reorder
    reranker  = _get_reranker()
    fetch_k   = min(max(k * 3, 10), collection.count()) if reranker else min(k, collection.count())

    include = ["documents", "embeddings"] if reranker else ["documents"]
    results = collection.query(
        query_embeddings=query_vec,
        n_results=fetch_k,
        include=include,
    )

    chunk_texts = results["documents"][0] if results["documents"] else []

    # Rerank if available
    if reranker and chunk_texts:
        from rag.reranker import rerank
        chunk_embs = results["embeddings"][0]
        chunk_texts, scores = rerank(query_emb[0], chunk_embs, chunk_texts, reranker)
        print(f"[RETRIEVE] Reranked {len(chunk_texts)} → returning top {k}")

    return chunk_texts[:k]


def verify_collection_exists() -> bool:
    """Returns True if the ChromaDB collection exists and has documents."""
    try:
        client = _get_client()
        col = client.get_collection(COLLECTION_NAME)
        return col.count() > 0
    except Exception:
        return False


def retrieve_resume(query: str, k: int = 6) -> List[str]:
    """
    Retrieves chunks specifically from the candidate's resume (filtered by source metadata).
    Used for personal/behavioral questions so the LLM has accurate personal context.

    Falls back to unfiltered retrieve() if no resume chunks exist.
    """
    embedder   = _get_embedder()
    collection = _get_collection()

    query_vec = embedder.encode([query], show_progress_bar=False).tolist()

    # Filter to only resume document chunks by source path. ChromaDB 0.6.x has
    # no substring operator, so over-fetch candidates and filter in Python.
    try:
        fetch_k = min(max(k * 5, 20), collection.count())
        results = collection.query(
            query_embeddings=query_vec,
            n_results=fetch_k,
            include=["documents", "metadatas"],
        )
        docs  = results["documents"][0] if results["documents"] else []
        metas = results["metadatas"][0] if results["metadatas"] else []
        chunks = [
            doc for doc, meta in zip(docs, metas)
            if "resume" in str(meta.get("source", "")).lower()
        ][:k]
        if chunks:
            print(f"[RETRIEVE] Got {len(chunks)} resume chunk(s) for personal query.")
            return chunks
    except Exception as e:
        print(f"[RETRIEVE] Resume filter failed ({e}), using unfiltered fallback.")

    # Fallback: unfiltered search (resume content will still score high for personal Qs)
    return retrieve(query, k=k)





# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    test_queries = [
        "What is a binary search tree?",
        "How does TCP handle packet loss?",
        "Explain the difference between SQL and NoSQL.",
    ]

    print("\n--- Dash RAG Retriever Test ---")
    for q in test_queries:
        print(f"\nQuery: {q}")
        chunks = retrieve(q, k=3)
        for i, chunk in enumerate(chunks, 1):
            preview = chunk[:150].replace("\n", " ")
            print(f"  [{i}] {preview} ...")
