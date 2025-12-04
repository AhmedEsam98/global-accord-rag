# Modular RAG Pipeline with Docker

This project implements a Retrieval-Augmented Generation (RAG) pipeline that ingests PDF documents, chunks them, embeds them using HuggingFace models, and stores them in a Chroma vector database. It includes an advanced merged retriever to search across multiple document stores simultaneously.



## 📂 Project Structure

```text
/my-rag-project
├── Dockerfile              # Docker image definition
├── docker-compose.yml      # Container orchestration and volume mounting
├── requirements.txt        # Python dependencies
├── main.py                 # Ingestion script (PDF -> Vector Store)
├── query.py                # Retrieval script (Vector Store -> Search Results)
├── embeddings.py           # Model initialization logic
├── data_processing.py      # PDF loading and text splitting logic
├── vector_store.py         # ChromaDB creation logic
├── data/                   # Place your PDF files here
└── stores/                 # Persisted Vector Stores (generated automatically)