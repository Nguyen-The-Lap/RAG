"""
Chunker - Splits documents into smaller pieces for RAG

Large documents can't be embedded all at once, so we break them into chunks.
Different strategies: fixed-size, sentence-based, or semantic (coming in Week 2).
"""

from typing import List, Optional
import re


class Chunker:
    """Splits text into manageable chunks for embedding."""
    
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def chunk_text(self, text: str, method: str = "fixed") -> List[str]:
        """Split text using the specified method."""
        if method == "fixed":
            return self._fixed_size_chunk(text)
        elif method == "sentence":
            return self._sentence_chunk(text)
        elif method == "semantic":
            return self._semantic_chunk(text)
        else:
            raise ValueError(f"Unknown method: {method}")
    
    def _fixed_size_chunk(self, text: str) -> List[str]:
        """Split at fixed character intervals with overlap."""
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + self.chunk_size
            chunk = text[start:end]
            chunks.append(chunk)
            start = end - self.chunk_overlap
        
        return chunks
    
    def _sentence_chunk(self, text: str) -> List[str]:
        """Split at sentence boundaries - keeps sentences intact."""
        sentences = re.split(r'(?<=[.!?])\s+', text)
        chunks = []
        current_chunk = ""
        
        for sentence in sentences:
            if len(current_chunk) + len(sentence) < self.chunk_size:
                current_chunk += sentence + " "
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = sentence + " "
        
        if current_chunk:
            chunks.append(current_chunk.strip())
        
        return chunks
    
    def _semantic_chunk(self, text: str) -> List[str]:
        """Split based on meaning using embeddings (Week 2)."""
        raise NotImplementedError("Semantic chunking coming in Week 2")


if __name__ == "__main__":
    chunker = Chunker(chunk_size=100, chunk_overlap=20)
    test_text = "This is a test document. It contains multiple sentences. The chunker will split this text into smaller pieces. Each piece can then be embedded and stored in the vector database."
    
    chunks = chunker.chunk_text(test_text, method="fixed")
    print(f"Generated {len(chunks)} chunks:")
    for i, chunk in enumerate(chunks):
        print(f"\nChunk {i+1}: {chunk}")
