# Experimental Analysis Report: RAG for Domain-Specific Question Answering

**Domain:** Technical Documentation (Python PEPs)
**Author:** [Your Name]
**Date:** [Date]

## 1. Introduction
*Problem Statement:* Large Language Models lack domain-specific or updated knowledge. Retrieval-Augmented Generation (RAG) resolves this by augmenting prompts with external knowledge.
*Objective:* This report evaluates a RAG system built for understanding Technical Documentation using open-source models, multiple vector databases, and various text-chunking configurations.

## 2. System Architecture
The system consists of the following modular components:
1. **Document Ingestion:** Handled by LangChain's Directory loaders for Markdown, PDF, and Text.
2. **Chunking Strategy:** RecursiveCharacterTextSplitter with varied chunk sizes (e.g., 500, 1000) to test granularity.
3. **Embeddings:** Utilizing HuggingFace sentence-transformers (`all-MiniLM-L6-v2` and `bge-small-en-v1.5`).
4. **Vector Stores:** Comparing `ChromaDB` (built for high performance) vs `FAISS` (Facebook AI Similarity Search).
5. **LLM Generator:** Open weights models executed locally using `Ollama` (e.g., `LLaMA-3.1`, `Gemma-3`).

## 3. Experimental Design
### 3.1 Configurations Evaluated
We tested minimum of two configurations to identify the optimal mix of latency and retrieval accuracy.
* **Configuration A:** Chunk Size = 500, Embedding = `all-mini`, VectorDB = `Chroma`, LLM = `llama3.1`
* **Configuration B:** Chunk Size = 1000, Embedding = `bge-small`, VectorDB = `FAISS`, LLM = `llama3.1`

### 3.2 Evaluation Metrics
* **Indexing Latency (seconds):** Time taken to embed and store chunks.
* **Query Latency (seconds):** Time taken to retrieve context and generate response.
* **Qualitative Accuracy:** Correctness of the answer based on provided ground-truth context.

## 4. Results & Comparative Evaluation

| Configuration | Chunk Size | Embedding Provider | Vector DB | Indexing Time (s) | Avg Query Latency (s) |
|---------------|------------|---------------------|-----------|--------------------|------------------------|
| Config_A      | 500        | all-mini           | Chroma    | [Fill Data]        | [Fill Data]            |
| Config_B      | 1000       | bge-small          | FAISS     | [Fill Data]        | [Fill Data]            |

### Analysis
*Which embedding model provided better contextual vectors? How did Chroma compare to FAISS in local indexing? Did smaller chunk sizes retrieve more pointed context?*
[Insert your 8-10 page detailed qualitative analysis, graphs if any, and deep dive here]

## 5. Example Outputs

### Query 1
**Question:** What is the maximum line length recommended by PEP 8?
**Generated Answer (Config A):** [Insert Output]

### Query 2
**Question:** According to PEP 20, what is the zen of python?
**Generated Answer (Config B):** [Insert Output]

## 6. Conclusion
[Summarize the findings, which configuration is best, and potential future improvements]
