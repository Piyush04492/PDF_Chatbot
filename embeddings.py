"""
Embeddings Module
Provides multiple embedding backends:
1. Sentence Transformers (local HuggingFace model e.g. all-MiniLM-L6-v2)
2. OpenAI Embeddings (text-embedding-3-small)
3. Google Gemini Embeddings (text-embedding-004)
4. Local Scikit-Learn TF-IDF Embeddings (fast, zero-dependency offline fallback)
"""

from abc import ABC, abstractmethod
from typing import List, Optional
import numpy as np


class BaseEmbeddings(ABC):
    """Abstract Base Class for embedding providers."""

    @abstractmethod
    def embed_documents(self, texts: List[str]) -> np.ndarray:
        """Embed a list of text chunks. Returns float32 numpy array of shape (N, D)."""
        pass

    @abstractmethod
    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query string. Returns float32 1D numpy array of shape (D,)."""
        pass

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Embedding dimension."""
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        """Display name of the embedding engine."""
        pass


class SentenceTransformerEmbeddings(BaseEmbeddings):
    """Local Sentence Transformers embeddings (e.g. all-MiniLM-L6-v2)."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
            self._model_name = model_name
            self.model = SentenceTransformer(model_name)
            self._dim = self.model.get_sentence_embedding_dimension()
        except ImportError:
            raise ImportError(
                "sentence-transformers is not installed. Run `pip install sentence-transformers`."
            )

    @property
    def name(self) -> str:
        return f"SentenceTransformers ({self._model_name})"

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_documents(self, texts: List[str]) -> np.ndarray:
        embeddings = self.model.encode(texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
        return embeddings.astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        embedding = self.model.encode(query, convert_to_numpy=True, normalize_embeddings=True)
        return embedding.astype(np.float32)


class OpenAIEmbeddings(BaseEmbeddings):
    """OpenAI API embeddings (e.g. text-embedding-3-small)."""

    def __init__(self, api_key: str, model: str = "text-embedding-3-small"):
        try:
            from openai import OpenAI
            self.client = OpenAI(api_key=api_key)
            self.model = model
            # Test dimension with a dummy embedding
            resp = self.client.embeddings.create(input=["hello"], model=model)
            self._dim = len(resp.data[0].embedding)
        except ImportError:
            raise ImportError("openai is not installed. Run `pip install openai`.")

    @property
    def name(self) -> str:
        return f"OpenAI ({self.model})"

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_documents(self, texts: List[str]) -> np.ndarray:
        clean_texts = [t.replace("\n", " ") for t in texts]
        resp = self.client.embeddings.create(input=clean_texts, model=self.model)
        embeddings = np.array([item.embedding for item in resp.data], dtype=np.float32)
        # Normalize to unit length for cosine similarity
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1e-12
        return embeddings / norms

    def embed_query(self, query: str) -> np.ndarray:
        clean_query = query.replace("\n", " ")
        resp = self.client.embeddings.create(input=[clean_query], model=self.model)
        vec = np.array(resp.data[0].embedding, dtype=np.float32)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec


class GeminiEmbeddings(BaseEmbeddings):
    """Google Gemini Embeddings (e.g. text-embedding-004)."""

    def __init__(self, api_key: str, model: str = "text-embedding-004"):
        try:
            from google import genai
            self.client = genai.Client(api_key=api_key)
            self.model = model
            res = self.client.models.embed_content(
                model=self.model,
                contents="test dimension"
            )
            self._dim = len(res.embeddings[0].values)
        except Exception as e:
            raise RuntimeError(f"Failed to initialize Gemini Embeddings: {e}")

    @property
    def name(self) -> str:
        return f"Gemini ({self.model})"

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_documents(self, texts: List[str]) -> np.ndarray:
        vectors = []
        for text in texts:
            res = self.client.models.embed_content(
                model=self.model,
                contents=text
            )
            vec = np.array(res.embeddings[0].values, dtype=np.float32)
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            vectors.append(vec)
        return np.array(vectors, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        res = self.client.models.embed_content(
            model=self.model,
            contents=query
        )
        vec = np.array(res.embeddings[0].values, dtype=np.float32)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec


class TFIDFEmbeddings(BaseEmbeddings):
    """
    Scikit-Learn TF-IDF N-gram Embeddings.
    Zero-network, zero-download, lightning-fast semantic vector representation.
    Produces L2-normalized sparse-to-dense vectors ideal for exact Cosine Similarity.
    """

    def __init__(self, max_features: int = 1536, ngram_range: tuple = (1, 2)):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            sublinear_tf=True,
            stop_words='english',
            norm='l2'
        )
        self._is_fitted = False
        self._dim = max_features

    @property
    def name(self) -> str:
        return f"TF-IDF Semantic Vectorizer ({self._dim}-d)"

    @property
    def dimension(self) -> int:
        return self._dim

    def fit(self, texts: List[str]):
        """Fit vectorizer vocabulary on document collection."""
        if not texts:
            return
        self.vectorizer.fit(texts)
        self._dim = len(self.vectorizer.get_feature_names_out())
        self._is_fitted = True

    def embed_documents(self, texts: List[str]) -> np.ndarray:
        if not self._is_fitted:
            self.fit(texts)
        sparse_mat = self.vectorizer.transform(texts)
        dense = sparse_mat.toarray().astype(np.float32)
        # Ensure unit L2 normalization
        norms = np.linalg.norm(dense, axis=1, keepdims=True)
        norms[norms == 0] = 1e-12
        return dense / norms

    def embed_query(self, query: str) -> np.ndarray:
        if not self._is_fitted:
            # If not yet fitted, fit temporarily
            self.fit([query])
        sparse_mat = self.vectorizer.transform([query])
        dense = sparse_mat.toarray().astype(np.float32)[0]
        norm = np.linalg.norm(dense)
        if norm > 0:
            dense = dense / norm
        return dense
