import os
from typing import List
from langchain_core.documents import Document
from langchain_community.document_loaders import (
    DirectoryLoader,
    PyPDFLoader,
    UnstructuredMarkdownLoader,
    TextLoader
)

class DataIngestion:
    """
    Handles ingestion of various document formats for the RAG system.
    Supports PDF, Markdown, and flat Text files from a specific directory.
    """
    
    def __init__(self, data_path: str = "data/"):
        self.data_path = data_path
        if not os.path.exists(self.data_path):
            os.makedirs(self.data_path, exist_ok=True)
            print(f"Created data directory at {self.data_path}. Please place your documents here.")

    def load_documents(self) -> List[Document]:
        """
        Loads all supported documents from the data directory.
        Returns a list of LangChain Document objects.
        """
        documents = []
        
        # Load PDFs
        pdf_loader = DirectoryLoader(
            self.data_path, 
            glob="**/*.pdf", 
            loader_cls=PyPDFLoader
        )
        pdf_docs = pdf_loader.load()
        documents.extend(pdf_docs)
        print(f"Loaded {len(pdf_docs)} PDF documents.")

        # Load Markdown
        md_loader = DirectoryLoader(
            self.data_path, 
            glob="**/*.md", 
            loader_cls=UnstructuredMarkdownLoader
        )
        md_docs = md_loader.load()
        documents.extend(md_docs)
        print(f"Loaded {len(md_docs)} Markdown documents.")
        
        # Load Text
        txt_loader = DirectoryLoader(
            self.data_path, 
            glob="**/*.txt", 
            loader_cls=TextLoader
        )
        txt_docs = txt_loader.load()
        documents.extend(txt_docs)
        print(f"Loaded {len(txt_docs)} Text documents.")

        return documents

if __name__ == "__main__":
    # Test execution
    ingestor = DataIngestion()
    docs = ingestor.load_documents()
    print(f"Total documents loaded: {len(docs)}")
    if len(docs) > 0:
        print(f"Sample content: {docs[0].page_content[:200]}...")
