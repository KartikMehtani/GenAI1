from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

class DocumentChunker:
    """
    Handles chunking of documents into smaller manageable pieces for embedding.
    Supports configuring different chunk sizes and overlaps to evaluate their impact.
    """
    
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            is_separator_regex=False,
        )

    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """
        Splits the given documents into chunks.
        """
        chunks = self.text_splitter.split_documents(documents)
        print(f"Split {len(documents)} documents into {len(chunks)} chunks "
              f"(chunk_size={self.chunk_size}, overlap={self.chunk_overlap}).")
        return chunks

if __name__ == "__main__":
    # Test script
    sample_doc = [Document(page_content="This is a test document. " * 50, metadata={"source": "test.txt"})]
    
    # Test different sizes as required by assignment
    chunker_small = DocumentChunker(chunk_size=100, chunk_overlap=10)
    small_chunks = chunker_small.chunk_documents(sample_doc)
    
    chunker_large = DocumentChunker(chunk_size=500, chunk_overlap=50)
    large_chunks = chunker_large.chunk_documents(sample_doc)
