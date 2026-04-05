import os
from typing import List, Any
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_community.vectorstores import FAISS

class VectorStoreManager:
    """
    Manages creation and retrieval of Vector Databases.
    Supports Chroma and FAISS as required by the assignment.
    """
    
    def __init__(self, db_type: str = "chroma", persist_dir: str = "db/"):
        self.db_type = db_type.lower()
        self.persist_dir = persist_dir
        
        if self.db_type not in ["chroma", "faiss"]:
            raise ValueError("db_type must be either 'chroma' or 'faiss'.")
            
        os.makedirs(self.persist_dir, exist_ok=True)

    def create_and_save(self, documents: List[Document], embeddings: Any) -> Any:
        """
        Creates a vector database from documents and saves it to disk.
        """
        print(f"Creating {self.db_type} vector database...")
        db_path = os.path.join(self.persist_dir, self.db_type)
        
        if self.db_type == "chroma":
            vectorstore = Chroma.from_documents(
                documents=documents,
                embedding=embeddings,
                persist_directory=db_path
            )
            print(f"Saved Chroma DB to {db_path}")
            return vectorstore
            
        elif self.db_type == "faiss":
            vectorstore = FAISS.from_documents(
                documents=documents,
                embedding=embeddings
            )
            # FAISS saves index and pkl separately
            vectorstore.save_local(db_path)
            print(f"Saved FAISS DB to {db_path}")
            return vectorstore

    def load_db(self, embeddings: Any) -> Any:
        """
        Loads an existing vector database from disk.
        """
        db_path = os.path.join(self.persist_dir, self.db_type)
        print(f"Loading {self.db_type} vector database from {db_path}...")
        
        if self.db_type == "chroma":
            return Chroma(
                persist_directory=db_path, 
                embedding_function=embeddings
            )
        elif self.db_type == "faiss":
            return FAISS.load_local(
                folder_path=db_path, 
                embeddings=embeddings,
                allow_dangerous_deserialization=True  # Required for FAISS locally in Langchain >=0.0.300
            )

    def get_retriever(self, vectorstore: Any, search_type: str = "similarity", k: int = 4) -> Any:
        """
        Returns a retriever interface for the vectorstore.
        search_type can be 'similarity', 'mmr' (Maximal Marginal Relevance) etc.
        """
        return vectorstore.as_retriever(
            search_type=search_type,
            search_kwargs={"k": k}
        )

if __name__ == "__main__":
    from embeddings import EmbeddingFactory
    from langchain_core.documents import Document
    
    # Test
    docs = [Document(page_content="Vector stores are essential for RAG.", metadata={"source": "test"})]
    embedder = EmbeddingFactory.get_embedding_model("all-mini")
    
    # Test Chroma
    vsm_chroma = VectorStoreManager("chroma", persist_dir="test_db")
    db_chroma = vsm_chroma.create_and_save(docs, embedder)
    
    # Test FAISS
    vsm_faiss = VectorStoreManager("faiss", persist_dir="test_db")
    db_faiss = vsm_faiss.create_and_save(docs, embedder)
