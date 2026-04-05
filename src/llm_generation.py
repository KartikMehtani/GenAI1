import os
from typing import Any
from dotenv import load_dotenv

from langchain_community.chat_models import ChatOllama
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_groq import ChatGroq

# Load environment variables from .env file (like GROQ_API_KEY)
load_dotenv()

class LLMFactory:
    """
    Factory for generating different LLM instances for generation.
    Supports local execution via Ollama, HuggingFace Inference Endpoints, 
    and Groq Cloud.
    """
    
    @staticmethod
    def get_llm(provider: str = "groq", model_name: str = "llama-3.1-8b-instant", temperature: float = 0.1) -> BaseChatModel:
        """
        Returns an instance of a LangChain Chat Model.
        """
        provider = provider.lower()
        print(f"Initializing LLM: provider={provider}, model={model_name}")
        
        if provider == "ollama":
            # Requires Ollama to be running locally with the model pulled
            # Ex: `ollama run llama3.1` or `ollama run gemma:2b`
            return ChatOllama(
                model=model_name,
                temperature=temperature,
            )
        elif provider == "huggingface":
            # Requires HUGGINGFACEHUB_API_TOKEN environment variable
            llm_endpoint = HuggingFaceEndpoint(
                repo_id=model_name,
                temperature=temperature,
            )
            return ChatHuggingFace(llm=llm_endpoint)
        elif provider == "groq":
            # Requires GROQ_API_KEY environment variable (loaded from .env)
            return ChatGroq(
                model=model_name,
                temperature=temperature
            )
        else:
            raise ValueError(f"Provider '{provider}' not supported. Use 'ollama', 'huggingface', or 'groq'.")

if __name__ == "__main__":
    # Test
    try:
        llm = LLMFactory.get_llm("groq", "llama-3.1-8b-instant")
        print("LLM successfully initialized.")
    except Exception as e:
        print(f"Error testing LLM: {e}")
