
from typing import Any
from langchain_huggingface import HuggingFaceEmbeddings

class EmbeddingFactory:
    """
    Factory for generating different embedding models to test the impact of 
    embedding dimensions and architectures on RAG performance.
    """
    
    SUPPORTED_MODELS = {
        "all-mini": {
            "name": "sentence-transformers/all-MiniLM-L6-v2",
            "dim": 384,
            "description": "Fast and good quality compact model."
        },
        "bge-small": {
            "name": "BAAI/bge-small-en-v1.5",
            "dim": 384,
            "description": "High performance compact model."
        },
        "bge-large": {
            "name": "BAAI/bge-large-en-v1.5",
            "dim": 1024,
            "description": "Larger dimension, higher precision."
        }
    }

    @staticmethod
    def get_embedding_model(model_key: str = "all-mini", device: str = "cpu") -> HuggingFaceEmbeddings:
        """
        Returns an instance of HuggingFaceEmbeddings for the specified key.
        """
        if model_key not in EmbeddingFactory.SUPPORTED_MODELS:
            raise ValueError(f"Model key '{model_key}' not supported. " 
                             f"Supported models: {list(EmbeddingFactory.SUPPORTED_MODELS.keys())}")
        
        model_info = EmbeddingFactory.SUPPORTED_MODELS[model_key]
        print(f"Loading embedding model: {model_info['name']} (Dim: {model_info['dim']}) on {device}")
        
        # Using HuggingFaceEmbeddings from langchain-huggingface
        embeddings = HuggingFaceEmbeddings(
            model_name=model_info["name"],
            model_kwargs={'device': device},
            encode_kwargs={'normalize_embeddings': True}
        )
        return embeddings

if __name__ == "__main__":
    # Test
    embedder = EmbeddingFactory.get_embedding_model("all-mini")
    vector = embedder.embed_query("This is a test query.")
    print(f"Generated vector length: {len(vector)}")
