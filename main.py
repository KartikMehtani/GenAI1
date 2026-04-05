import sys
import os

# Ensure src is in Python path for imports to work nicely
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from data_ingestion import DataIngestion
from chunking import DocumentChunker
from embeddings import EmbeddingFactory
from vector_store import VectorStoreManager
from llm_generation import LLMFactory
from rag_pipeline import RAGPipeline

def interactive_demo():
    print("Welcome to the Modular RAG System for Technical Documentation\n")
    
    # Defaults
    chunk_size = 500
    embed_model = "all-mini"
    db_type = "chroma"
    llm_provider = "groq"
    llm_model = "llama-3.1-8b-instant" 
    
    # Check if Ollama is preferred by the user locally
    # Change these defaults to 'ollama' and 'llama3.1' if running local models
    # llm_provider = "ollama"
    # llm_model = "llama3.1"
    
    # 1. Ingest
    ingestor = DataIngestion("data/")
    docs = ingestor.load_documents()
    if not docs:
        print("No documents found in data/. Please run `python src/setup_data.py` first.")
        return
        
    # 2. Chunk
    chunker = DocumentChunker(chunk_size=chunk_size)
    chunks = chunker.chunk_documents(docs)
    
    # 3. Embed and Store
    embedder = EmbeddingFactory.get_embedding_model(embed_model)
    vsm = VectorStoreManager(db_type=db_type, persist_dir="db_demo")
    vectorstore = vsm.create_and_save(chunks, embedder)
    
    # 4. LLM & Pipeline
    print(f"\nInitializing LLM Pipeline ({llm_provider}: {llm_model})...")
    print("NOTE: If using groq, ensure GROQ_API_KEY is set in environment vars.")
    print("NOTE: If using ollama, ensure ollama is running and the model is pulled locally.")
    try:
        llm = LLMFactory.get_llm(llm_provider, llm_model)
        retriever = vsm.get_retriever(vectorstore)
        pipeline = RAGPipeline(retriever, llm)
    except Exception as e:
        print(f"Error initializing LLM/Pipeline. Details: {e}")
        return

    print("\nSystem ready! Type 'exit' or 'quit' to stop.")
    while True:
        query = input("\n[User Query]: ")
        if query.lower() in ["exit", "quit"]:
            break
            
        print("[RAG Thinking...]")
        try:
            answer = pipeline.run(query)
            print(f"\n[Answer]:\n{answer}")
        except Exception as e:
            print(f"[Error Generate response]: {e}")

if __name__ == "__main__":
    interactive_demo()
