"""
Vector Store - Stores embeddings for fast similarity search

Uses pgvector (PostgreSQL) for production, in-memory for testing.
Embeddings are stored alongside text and metadata for retrieval.
"""

from typing import List, Dict, Optional, Tuple
import numpy as np


class VectorStore:
    """Stores and retrieves embeddings - pgvector for prod, in-memory for testing."""
    
    def __init__(self, use_pgvector: bool = False, connection_string: Optional[str] = None):
        self.use_pgvector = use_pgvector
        self.connection_string = connection_string
        self.connection = None
        self.in_memory_store = {}
        
        if use_pgvector:
            self._connect_pgvector()
    
    def _connect_pgvector(self):
        """Connect to PostgreSQL with pgvector (Week 2)."""
        try:
            import psycopg2
            self.connection = psycopg2.connect(self.connection_string)
            print("Connected to PostgreSQL with pgvector")
            self._create_table()
        except ImportError:
            print("Need psycopg2 - run: pip install psycopg2-binary")
            self.use_pgvector = False
        except Exception as e:
            print(f"PostgreSQL connection failed: {e}")
            self.use_pgvector = False
    
    def _create_table(self):
        """Create embeddings table (Week 2)."""
        pass
    
    def add_embeddings(
        self,
        embeddings: np.ndarray,
        texts: List[str],
        metadata: Optional[List[Dict]] = None
    ) -> List[str]:
        """Store embeddings with their text and metadata."""
        if self.use_pgvector and self.connection:
            return self._add_embeddings_pgvector(embeddings, texts, metadata)
        else:
            return self._add_embeddings_in_memory(embeddings, texts, metadata)
    
    def _add_embeddings_pgvector(
        self,
        embeddings: np.ndarray,
        texts: List[str],
        metadata: Optional[List[Dict]] = None
    ) -> List[str]:
        """Add to pgvector (Week 2)."""
        raise NotImplementedError("pgvector coming in Week 2")
    
    def _add_embeddings_in_memory(
        self,
        embeddings: np.ndarray,
        texts: List[str],
        metadata: Optional[List[Dict]] = None
    ) -> List[str]:
        """Add to in-memory store for testing."""
        ids = []
        for i, (embedding, text) in enumerate(zip(embeddings, texts)):
            doc_id = f"doc_{i}"
            self.in_memory_store[doc_id] = {
                "embedding": embedding,
                "text": text,
                "metadata": metadata[i] if metadata else {}
            }
            ids.append(doc_id)
        
        return ids
    
    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        filter_metadata: Optional[Dict] = None
    ) -> List[Dict]:
        """Find similar embeddings using cosine similarity."""
        if self.use_pgvector and self.connection:
            return self._search_pgvector(query_embedding, top_k, filter_metadata)
        else:
            return self._search_in_memory(query_embedding, top_k, filter_metadata)
    
    def _search_pgvector(
        self,
        query_embedding: np.ndarray,
        top_k: int,
        filter_metadata: Optional[Dict]
    ) -> List[Dict]:
        """Search pgvector (Week 2)."""
        raise NotImplementedError("pgvector coming in Week 2")
    
    def _search_in_memory(
        self,
        query_embedding: np.ndarray,
        top_k: int,
        filter_metadata: Optional[Dict]
    ) -> List[Dict]:
        """Search in-memory store with cosine similarity."""
        from sklearn.metrics.pairwise import cosine_similarity
        
        results = []
        query_embedding = query_embedding.reshape(1, -1)
        
        for doc_id, doc_data in self.in_memory_store.items():
            if filter_metadata:
                match = all(
                    doc_data["metadata"].get(k) == v
                    for k, v in filter_metadata.items()
                )
                if not match:
                    continue
            
            embedding = doc_data["embedding"].reshape(1, -1)
            similarity = cosine_similarity(query_embedding, embedding)[0][0]
            
            results.append({
                "id": doc_id,
                "text": doc_data["text"],
                "score": similarity,
                "metadata": doc_data["metadata"]
            })
        
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]
    
    def delete(self, doc_ids: List[str]) -> bool:
        """Remove documents by their IDs."""
        for doc_id in doc_ids:
            if doc_id in self.in_memory_store:
                del self.in_memory_store[doc_id]
        return True
    
    def clear(self) -> bool:
        """Wipe all embeddings from the store."""
        self.in_memory_store.clear()
        return True


if __name__ == "__main__":
    vector_store = VectorStore(use_pgvector=False)
    
    embeddings = np.random.rand(3, 384)
    texts = ["Text 1", "Text 2", "Text 3"]
    
    ids = vector_store.add_embeddings(embeddings, texts)
    print(f"Added: {ids}")
    
    query = np.random.rand(384)
    results = vector_store.search(query, top_k=2)
    print(f"\nSearch results: {len(results)}")
    for result in results:
        print(f"  - {result['id']}: score={result['score']:.4f}")
