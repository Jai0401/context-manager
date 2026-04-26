"""
Simple TF-IDF based embeddings for memory similarity matching.
Uses scikit-learn's TfidfVectorizer for lightweight semantic search.
"""

import pickle
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class EmbeddingsIndex:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words='english',
            ngram_range=(1, 2),
            max_features=5000
        )
        self.documents: List[str] = []
        self.ids: List[str] = []
        self.vectors = None
        self._fitted = False
    
    def fit(self, documents: List[str], ids: List[str]):
        """Build the TF-IDF index from documents."""
        self.documents = documents
        self.ids = ids
        self.vectors = self.vectorizer.fit_transform(documents)
        self._fitted = True
    
    def search(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """Search for most similar documents. Returns list of (id, score) tuples."""
        if not self._fitted:
            return []
        
        query_vec = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, self.vectors).flatten()
        
        # Get top-k indices sorted by similarity
        top_indices = similarities.argsort()[-top_k:][::-1]
        
        results = []
        for idx in top_indices:
            if similarities[idx] > 0:
                results.append((self.ids[idx], float(similarities[idx])))
        
        return results
    
    def add_documents(self, documents: List[str], ids: List[str]):
        """Add new documents to existing index."""
        if not self._fitted:
            self.fit(documents, ids)
            return
        
        new_vectors = self.vectorizer.transform(documents)
        self.documents.extend(documents)
        self.ids.extend(ids)
        self.vectors = np.vstack([self.vectors, new_vectors])
    
    def to_bytes(self) -> bytes:
        """Serialize the index to bytes."""
        return pickle.dumps(self)
    
    @staticmethod
    def from_bytes(data: bytes) -> 'EmbeddingsIndex':
        """Deserialize from bytes."""
        return pickle.loads(data)


class MemoryEmbeddings:
    """Manages embeddings for all memory types."""
    
    def __init__(self, db_path: str):
        self.db_path = db_path
        self.index = EmbeddingsIndex()
        self._memory_ids: List[str] = []
        self._rebuild_index()
    
    def _rebuild_index(self):
        """Rebuild the index from database."""
        import sqlite3
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        c = conn.cursor()
        
        c.execute("SELECT id, content, type FROM memories ORDER BY created_at DESC")
        rows = c.fetchall()
        
        documents = [row['content'] for row in rows]
        ids = [row['id'] for row in rows]
        
        if documents:
            self.index.fit(documents, ids)
            self._memory_ids = ids
        else:
            self._memory_ids = []
        
        conn.close()
    
    def search_memories(self, query: str, memory_type: Optional[str] = None, top_k: int = 10) -> List[Dict[str, Any]]:
        """Search memories and return with relevance scores."""
        results = self.index.search(query, top_k * 2 if memory_type else top_k)
        
        # Filter by type if specified
        if memory_type:
            import sqlite3
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            c = conn.cursor()
            
            type_filtered = []
            for mem_id, score in results:
                c.execute("SELECT type FROM memories WHERE id = ?", (mem_id,))
                row = c.fetchone()
                if row and row['type'] == memory_type:
                    type_filtered.append((mem_id, score))
            results = type_filtered
            conn.close()
        
        # Get full memory details
        import sqlite3
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        c = conn.cursor()
        
        memories = []
        for mem_id, score in results[:top_k]:
            c.execute("SELECT * FROM memories WHERE id = ?", (mem_id,))
            row = c.fetchone()
            if row:
                mem = dict(row)
                mem['relevance_score'] = score
                # Parse tags
                mem['tags_list'] = mem['tags'].split(',') if mem['tags'] else []
                memories.append(mem)
        
        conn.close()
        return memories
    
    def update_memory(self, memory_id: str, content: str):
        """Update a memory's content and re-index."""
        self._rebuild_index()
    
    def add_memory(self, memory_id: str, content: str):
        """Add a new memory to the index."""
        self.index.add_documents([content], [memory_id])
        self._memory_ids.append(memory_id)