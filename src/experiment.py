import time
import pandas as pd
from typing import Dict, Any

from data_ingestion import DataIngestion
from chunking import DocumentChunker
from embeddings import EmbeddingFactory
from vector_store import VectorStoreManager
from llm_generation import LLMFactory
from rag_pipeline import RAGPipeline

def run_experiment_config(
        config_name: str,
        docs: Any,
        chunk_size: int,
        embed_model_name: str,
        db_type: str,
        llm_provider: str,
        llm_model: str,
        test_queries: list
    ) -> Dict[str, Any]:
    
    print(f"\n{'='*50}\nRunning Configuration: {config_name}\n{'='*50}")
    
    # 1. Chunking
    chunker = DocumentChunker(chunk_size=chunk_size, chunk_overlap=int(chunk_size * 0.1))
    chunks = chunker.chunk_documents(docs)
    
    # 2. Embedding
    embedder = EmbeddingFactory.get_embedding_model(embed_model_name)
    
    # 3. Vector Store
    db_manager = VectorStoreManager(db_type=db_type, persist_dir=f"db_{config_name}")
    start_time = time.time()
    vectorstore = db_manager.create_and_save(chunks, embedder)
    indexing_time = time.time() - start_time
    
    # 4. LLM
    try:
        llm = LLMFactory.get_llm(llm_provider, llm_model)
    except Exception as e:
        print(f"Failed to load LLM: {e}. Returning incomplete metrics.")
        return {"Config": config_name, "IndexingTime": indexing_time, "Error": str(e)}

    # 5. RAG Pipeline
    retriever = db_manager.get_retriever(vectorstore)
    pipeline = RAGPipeline(retriever=retriever, llm=llm)
    
    results = []
    avg_latency = 0.0
    
    for q in test_queries:
        start_q = time.time()
        try:
            ans = pipeline.run(q)
        except Exception as e:
            ans = f"Error: {e}"
        latency = time.time() - start_q
        avg_latency += latency
        
        results.append({
            "Query": q,
            "Response": ans,
            "Latency": latency
        })
        print(f"Q: {q}\nA: {ans}\n(Latency: {latency:.2f}s)\n")
        
    avg_latency /= len(test_queries)
    
    return {
        "Config": config_name,
        "ChunkSize": chunk_size,
        "Embedding": embed_model_name,
        "VectorDB": db_type,
        "LLM": llm_model,
        "IndexingTime": indexing_time,
        "AvgQueryLatency": avg_latency,
        "SampleResponse": results[0]["Response"] if results else "N/A"
    }

def main():
    ingestion = DataIngestion("data/")
    docs = ingestion.load_documents()
    
    if not docs:
        print("No documents found. Please add docs to data/ directory.")
        return

    # To run successfully without heavy constraints, we test combinations of:
    # Chunk Sizes: 500, 1000
    # Embeddings: all-mini, bge-small
    # Vector DBs: Chroma, FAISS
    # We will assume you test with a small local LLM or API endpoint.
    # Replace 'provider' and 'model' according to your environment.
    
    queries = [
        "What is the maximum line length recommended by PEP 8?",
        "According to PEP 20, what is the zen of python?",
    ]
    
    configurations = [
        {
            "name": "Config_A",
            "chunk_size": 500,
            "embed": "all-mini",
            "db": "chroma",
            "provider": "groq",
            "llm": "llama-3.1-8b-instant"
        },
        {
            "name": "Config_B",
            "chunk_size": 1000,
            "embed": "bge-small",
            "db": "faiss",
            "provider": "groq",
            "llm": "llama-3.1-8b-instant"
        }
    ]

    metrics = []
    
    for conf in configurations:
        res = run_experiment_config(
            config_name=conf["name"],
            docs=docs,
            chunk_size=conf["chunk_size"],
            embed_model_name=conf["embed"],
            db_type=conf["db"],
            llm_provider=conf["provider"],
            llm_model=conf["llm"],
            test_queries=queries
        )
        metrics.append(res)
        
    df = pd.DataFrame(metrics)
    print("\n--- Experimental Results ---")
    print(df.drop(columns=["SampleResponse", "Error"], errors='ignore').to_markdown(index=False))
    df.to_csv("experiment_results.csv", index=False)
    print("\nSaved full results to experiment_results.csv")

if __name__ == "__main__":
    main()
