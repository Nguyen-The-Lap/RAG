"""
Retriever - Finds relevant documents for user queries

Combines embedding and vector search to find the best matching chunks.
Returns results with scores for the LLM to use as context.
"""

from typing import List, Dict, Optional
import numpy as np


class Retriever:
    """Finds relevant document chunks for a query."""
    
    def __init__(self, embedder, vector_store, top_k: int = 5):
        self.embedder = embedder
        self.vector_store = vector_store
        self.top_k = top_k
    
    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        filter_metadata: Optional[Dict] = None,
        min_score: float = 0.0
    ) -> List[Dict]:
        """Find relevant chunks for the query."""
        query_embedding = self.embedder.embed(query)
        
        k = top_k if top_k else self.top_k
        results = self.vector_store.search(
            query_embedding,
            top_k=k,
            filter_metadata=filter_metadata
        )
        
        return [r for r in results if r["score"] >= min_score]
    
    def retrieve_with_reranking(
        self,
        query: str,
        top_k: int = 10,
        rerank_top_k: int = 5
    ) -> List[Dict]:
        """Retrieve with reranking (Week 2+)."""
        raise NotImplementedError("Reranking coming in Week 2+")
    
    def format_for_context(self, results: List[Dict]) -> str:
        """Format results for the LLM to use as context."""
        context_parts = []
        
        for i, result in enumerate(results, 1):
            context_parts.append(
                f"[Document {i}] (Score: {result['score']:.4f})\n"
                f"{result['text']}\n"
            )
        
        return "\n".join(context_parts)
    
    def get_source_citations(self, results: List[Dict]) -> List[Dict]:
        """Extract citation info from results."""
        citations = []
        
        for result in results:
            citations.append({
                "id": result["id"],
                "text": result["text"][:200] + "...",
                "score": result["score"],
                "metadata": result.get("metadata", {})
            })
        
        return citations


if __name__ == "__main__":
    from embedder import Embedder
    from vector_store import VectorStore
    
    embedder = Embedder()
    vector_store = VectorStore(use_pgvector=False)
    retriever = Retriever(embedder, vector_store, top_k=3)
    
    test_embeddings = np.random.rand(5, 384)
    test_texts = [
        "Machine learning is a field of AI.",
        "Deep learning uses neural networks.",
        "Natural language processing deals with text.",
        "Computer vision processes images.",
        "Reinforcement learning learns from rewards."
    ]
    
    vector_store.add_embeddings(test_embeddings, test_texts)
    
    try:
        query = "What is deep learning?"
        results = retriever.retrieve(query)
        print(f"\nQuery: {query}")
        print(f"Retrieved {len(results)} documents:")
        for result in results:
            print(f"  - Score: {result['score']:.4f}, Text: {result['text']}")
    except RuntimeError as e:
        print(f"Error: {e}")
