from typing import Any
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

class RAGPipeline:
    """
    RAG Pipeline orchestration class.
    Combines Retriever, Prompt Engineering, and LLM Generation.
    """
    
    def __init__(self, retriever: Any, llm: Any):
        self.retriever = retriever
        self.llm = llm
        self.prompt = self._build_prompt()
        self.pipeline = self._build_pipeline()

    def _build_prompt(self) -> ChatPromptTemplate:
        """
        Prompt engineering component as required by assignment.
        Injects context and query into a system instruction.
        """
        template = """You are a highly knowledgeable technical documentation assistant.
Use the following pieces of retrieved documentation to answer the user's question.
If the answer is not contained within the provided context, gracefully state that you do not know.
Do not hallucinate technical details.

Context:
{context}

Question: {question}

Detailed Answer:"""
        return ChatPromptTemplate.from_template(template)

    def _format_docs(self, docs):
        """Helper to combine document chunks into a single string."""
        return "\n\n".join(doc.page_content for doc in docs)

    def _build_pipeline(self) -> Any:
        """
        Constructs the LCEL (LangChain Expression Language) pipeline.
        """
        rag_chain = (
            {"context": self.retriever | self._format_docs, "question": RunnablePassthrough()}
            | self.prompt
            | self.llm
            | StrOutputParser()
        )
        return rag_chain

    def run(self, query: str) -> str:
        """
        Executes the RAG pipeline for a given query.
        """
        print(f"Executing RAG query: {query}")
        return self.pipeline.invoke(query)

if __name__ == "__main__":
    print("RAGPipeline initialized.")
