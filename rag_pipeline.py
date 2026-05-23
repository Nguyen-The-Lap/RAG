"""
RAG Pipeline - Puts everything together

Orchestrates the full flow: chunking → embedding → storage → retrieval → answer.
This is the main entry point for the RAG system.
"""

from typing import List, Dict, Optional
from chunker import Chunker
from embedder import Embedder
from vector_store import VectorStore
from retriever import Retriever


class RAGPipeline:
    """Main RAG pipeline - chunk, embed, store, retrieve, answer."""
    
    def __init__(
        self,
        chunker: Optional[Chunker] = None,
        embedder: Optional[Embedder] = None,
        vector_store: Optional[VectorStore] = None,
        retriever: Optional[Retriever] = None
    ):
        self.chunker = chunker or Chunker()
        self.embedder = embedder or Embedder()
        self.vector_store = vector_store or VectorStore()
        self.retriever = retriever or Retriever(
            self.embedder,
            self.vector_store,
            top_k=5
        )
    
    def ingest_document(
        self,
        text: str,
        metadata: Optional[Dict] = None,
        chunking_method: str = "fixed"
    ) -> List[str]:
        """Add a document to the system."""
        chunks = self.chunker.chunk_text(text, method=chunking_method)
        embeddings = self.embedder.embed_batch(chunks)
        chunk_metadata = [metadata or {} for _ in chunks]
        chunk_ids = self.vector_store.add_embeddings(
            embeddings,
            chunks,
            chunk_metadata
        )
        return chunk_ids
    
    def query(
        self,
        question: str,
        top_k: int = 5,
        min_score: float = 0.0,
        include_citations: bool = True
    ) -> Dict:
        """Ask a question and get an answer with sources."""
        results = self.retriever.retrieve(
            question,
            top_k=top_k,
            min_score=min_score
        )
        
        context = self.retriever.format_for_context(results)
        citations = self.retriever.get_source_citations(results) if include_citations else []
        answer = self._generate_answer(question, context)
        
        return {
            "question": question,
            "answer": answer,
            "context": context,
            "citations": citations,
            "num_retrieved": len(results)
        }
    
    def _generate_answer(self, question: str, context: str) -> str:
        """Generate answer using LLM (Week 2)."""
        return "Answer generation coming in Week 2 with LLM integration"
    
    def batch_ingest(
        self,
        documents: List[Dict[str, str]],
        chunking_method: str = "fixed"
    ) -> Dict[str, List[str]]:
        """Add multiple documents at once."""
        all_chunk_ids = {}
        
        for i, doc in enumerate(documents):
            text = doc["text"]
            metadata = doc.get("metadata", {})
            metadata["doc_id"] = f"doc_{i}"
            
            chunk_ids = self.ingest_document(text, metadata, chunking_method)
            all_chunk_ids[f"doc_{i}"] = chunk_ids
        
        return all_chunk_ids
    
    def clear_store(self) -> bool:
        """Wipe all documents from the store."""
        return self.vector_store.clear()


if __name__ == "__main__":
    pipeline = RAGPipeline()
    
    test_text = """
    Machine learning is a subset of artificial intelligence that focuses on
    building systems that can learn from data. Deep learning is a specialized
    branch of machine learning that uses neural networks with many layers.
    Natural language processing is another important field that deals with
    the interaction between computers and human language.
    """
    
    print("Ingesting document...")
    chunk_ids = pipeline.ingest_document(test_text, metadata={"source": "test"})
    print(f"Created {len(chunk_ids)} chunks")
    
    print("\nQuerying the system...")
    try:
        result = pipeline.query("What is deep learning?")
        print(f"\nQuestion: {result['question']}")
        print(f"Answer: {result['answer']}")
        print(f"Retrieved {result['num_retrieved']} documents")
    except RuntimeError as e:
        print(f"Error: {e}")
