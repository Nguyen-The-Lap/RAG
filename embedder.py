"""
Embedder - Turns text into numbers (embeddings) for RAG

Uses sentence-transformers to convert text chunks into vectors.
Similar texts end up with similar vectors, which lets us find related content.
"""

from typing import List, Union
import numpy as np


class Embedder:
    """Converts text to embeddings using sentence-transformers."""
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load the model from HuggingFace."""
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.model_name)
            print(f"Loaded: {self.model_name}")
        except ImportError:
            print("Need to install sentence-transformers first")
            self.model = None
    
    def embed(self, texts: Union[str, List[str]]) -> np.ndarray:
        """Turn text(s) into embedding vectors."""
        if self.model is None:
            raise RuntimeError("Model not loaded")
        
        if isinstance(texts, str):
            texts = [texts]
        
        return self.model.encode(texts, convert_to_numpy=True)
    
    def embed_batch(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Process multiple texts at once - faster for large batches."""
        if self.model is None:
            raise RuntimeError("Model not loaded")
        
        return self.model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            show_progress_bar=True
        )
    
    def get_embedding_dimension(self) -> int:
        """Return the size of the embedding vectors (e.g., 384)."""
        if self.model is None:
            raise RuntimeError("Model not loaded")
        
        return self.model.get_sentence_embedding_dimension()


if __name__ == "__main__":
    embedder = Embedder()
    test_sentences = [
        "The quick brown fox jumps over the lazy dog.",
        "Machine learning is a subset of artificial intelligence.",
        "RAG combines retrieval with generation for better answers."
    ]
    
    try:
        embeddings = embedder.embed(test_sentences)
        print(f"Shape: {embeddings.shape}")
        print(f"Dimension: {embedder.get_embedding_dimension()}")
    except RuntimeError as e:
        print(f"Error: {e}")
