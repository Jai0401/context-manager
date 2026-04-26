"""
TF-IDF based embeddings for semantic memory search.
"""
import pickle
import numpy as np
from typing import List, Dict, Any, Optional, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class EmbeddingsIndex:
    """In-memory TF-IDF index for documents."""

    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=5000,
        )
        self.documents: List[str] = []
        self.ids: List[str] = []
        self.vectors = None
        self._fitted = False

    def fit(self, documents: List[str], ids: List[str]) -> None:
        """Build the TF-IDF index from documents."""
        self.documents = documents
        self.ids = ids
        self.vectors = self.vectorizer.fit_transform(documents)
        self._fitted = True

    def search(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """Search for most similar documents. Returns list of (id, score) tuples."""
        if not self._fitted or not self.documents:
            return []

        query_vec = self.vectorizer.transform([query])

        # Handle case where query has no terms in common with indexed vocabulary
        if query_vec.shape[1] != self.vectors.shape[1]:
            return []

        similarities = cosine_similarity(query_vec, self.vectors).flatten()
        top_indices = similarities.argsort()[-top_k:][::-1]

        results = []
        for idx in top_indices:
            if similarities[idx] > 0:
                results.append((self.ids[idx], float(similarities[idx])))
        return results

    def add_documents(self, documents: List[str], ids: List[str]) -> None:
        """Add new documents to the existing index."""
        if not self._fitted:
            self.fit(documents, ids)
            return

        new_vectors = self.vectorizer.transform(documents)
        self.documents.extend(documents)
        self.ids.extend(ids)
        self.vectors = np.vstack([self.vectors, new_vectors])

    def remove_document(self, id: str) -> None:
        """Remove a document from the index by rebuilding without it."""
        if not self._fitted or id not in self.ids:
            return
        idx = self.ids.index(id)
        self.documents.pop(idx)
        self.ids.pop(idx)
        if self.documents:
            self.vectors = self.vectorizer.fit_transform(self.documents)
        else:
            self.vectors = None
            self._fitted = False

    def to_bytes(self) -> bytes:
        """Serialize the index to bytes."""
        return pickle.dumps(self)

    @staticmethod
    def from_bytes(data: bytes) -> "EmbeddingsIndex":
        """Deserialize from bytes."""
        return pickle.loads(data)
