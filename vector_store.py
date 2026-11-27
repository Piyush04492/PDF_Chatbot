"""
Vector Database Module
Provides Vector Store implementations:
1. FAISS Vector Store (using faiss-cpu IndexFlatIP for exact cosine similarity)
2. InMemory Vector Store (using vectorized NumPy dot products for cosine similarity)
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict, Any
import numpy as np
from chunking import TextChunk


@dataclass
class SearchResult:
    """Represents a retrieved chunk with its similarity score."""
    chunk: TextChunk
    score: float  # Cosine similarity in range [-1.0, 1.0], typically [0.0, 1.0]
    rank: int


class BaseVectorStore(ABC):
    """Abstract interface for Vector Store."""

    @abstractmethod
    def add_chunks(self, chunks: List[TextChunk], embeddings: np.ndarray):
        """Add chunks and their corresponding embedding vectors."""
        pass

    @abstractmethod
    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 4,
        score_threshold: float = 0.0,
        filter_source: Optional[str] = None
    ) -> List[SearchResult]:
        """Retrieve top_k most similar chunks for a query vector."""
        pass

    @abstractmethod
    def count(self) -> int:
        """Total number of vectors in store."""
        pass

    @abstractmethod
    def clear(self):
        """Reset the vector store."""
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        """Store backend name."""
        pass


class FAISSVectorStore(BaseVectorStore):
    """
    FAISS-backed vector store using IndexFlatIP (Inner Product).
    Since embedding vectors are L2-normalized, Inner Product = Cosine Similarity.
    """

    def __init__(self, dimension: int):
        try:
            import faiss
            self.faiss = faiss
        except ImportError:
            raise ImportError("faiss is not installed. Install with `pip install faiss-cpu`.")

        self.dimension = dimension
        self.index = self.faiss.IndexFlatIP(dimension)
        self.chunks: List[TextChunk] = []

    @property
    def name(self) -> str:
        return f"FAISS (IndexFlatIP, {self.dimension}-d)"

    def add_chunks(self, chunks: List[TextChunk], embeddings: np.ndarray):
        if len(chunks) == 0:
            return
        if embeddings.shape[1] != self.dimension:
            raise ValueError(f"Embedding dimension {embeddings.shape[1]} doesn't match index {self.dimension}")

        # Ensure float32
        embeddings = embeddings.astype(np.float32)
        self.index.add(embeddings)
        self.chunks.extend(chunks)

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 4,
        score_threshold: float = 0.0,
        filter_source: Optional[str] = None
    ) -> List[SearchResult]:
        if self.count() == 0:
            return []

        # FAISS search expects shape (1, D)
        query = query_vector.reshape(1, -1).astype(np.float32)
        fetch_k = min(top_k * 3 if filter_source else top_k, self.count())
        distances, indices = self.index.search(query, fetch_k)

        results: List[SearchResult] = []
        rank = 1
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            score = float(dist)
            if score < score_threshold:
                continue
            chunk = self.chunks[idx]
            if filter_source and chunk.source_name != filter_source:
                continue

            results.append(SearchResult(chunk=chunk, score=round(score, 4), rank=rank))
            rank += 1
            if len(results) >= top_k:
                break

        return results

    def count(self) -> int:
        return self.index.ntotal if hasattr(self.index, "ntotal") else 0

    def clear(self):
        self.index.reset()
        self.chunks.clear()


class InMemoryVectorStore(BaseVectorStore):
    """
    High-performance NumPy Vector Store with exact Cosine Similarity.
    Zero external C++ dependencies required, fully portable across all operating systems.
    """

    def __init__(self, dimension: Optional[int] = None):
        self.dimension = dimension
        self.embeddings: Optional[np.ndarray] = None
        self.chunks: List[TextChunk] = []

    @property
    def name(self) -> str:
        dim_str = f"{self.dimension}-d" if self.dimension else "dynamic"
        return f"NumPy Cosine Vector Store ({dim_str})"

    def add_chunks(self, chunks: List[TextChunk], embeddings: np.ndarray):
        if len(chunks) == 0:
            return
        embeddings = embeddings.astype(np.float32)

        if self.embeddings is None:
            self.embeddings = embeddings
            self.dimension = embeddings.shape[1]
        else:
            if embeddings.shape[1] != self.dimension:
                raise ValueError(f"Embedding dimension {embeddings.shape[1]} doesn't match {self.dimension}")
            self.embeddings = np.vstack([self.embeddings, embeddings])

        self.chunks.extend(chunks)

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 4,
        score_threshold: float = 0.0,
        filter_source: Optional[str] = None
    ) -> List[SearchResult]:
        if self.embeddings is None or len(self.chunks) == 0:
            return []

        # Vectorized cosine similarity (inner product of L2-normalized vectors)
        q = query_vector.astype(np.float32)
        # Compute dot products across all vectors
        scores = np.dot(self.embeddings, q)

        # Get indices sorted by score descending
        sorted_indices = np.argsort(scores)[::-1]

        results: List[SearchResult] = []
        rank = 1
        for idx in sorted_indices:
            score = float(scores[idx])
            if score < score_threshold:
                break
            chunk = self.chunks[idx]
            if filter_source and chunk.source_name != filter_source:
                continue

            results.append(SearchResult(chunk=chunk, score=round(score, 4), rank=rank))
            rank += 1
            if len(results) >= top_k:
                break

        return results

    def count(self) -> int:
        return len(self.chunks)

    def clear(self):
        self.embeddings = None
        self.chunks.clear()


def create_vector_store(store_type: str = "auto", dimension: int = 384) -> BaseVectorStore:
    """
    Factory function to instantiate the preferred vector database.
    - 'faiss': Uses FAISS if available.
    - 'numpy': Uses pure NumPy vector store.
    - 'auto': Attempts FAISS first; if not installed, gracefully falls back to NumPy.
    """
    if store_type.lower() == "faiss":
        return FAISSVectorStore(dimension)
    elif store_type.lower() == "numpy":
        return InMemoryVectorStore(dimension)
    else:  # auto
        try:
            return FAISSVectorStore(dimension)
        except ImportError:
            return InMemoryVectorStore(dimension)
