"""
5_rag_retrieval.py
RAG Retrieval System - Retrieves relevant chunks for queries
"""

import os
from langchain_chroma import Chroma
from langchain.retrievers.merger_retriever import MergerRetriever
from langchain_community.document_transformers import LongContextReorder
from embeddings import get_embedding_model

def load_store(persist_directory, embedding_model):
    """
    Loads an existing Chroma vector store from disk.
    """
    if not os.path.exists(persist_directory):
        raise FileNotFoundError(f"Store not found at {persist_directory}. Did you run main.py?")
        
    db = Chroma(
        persist_directory=persist_directory, 
        embedding_function=embedding_model,
        collection_metadata={'hnsw:space': 'cosine'}
    )
    return db

def simple_search(persist_directory, query, k=3):
    """
    Performs a standard similarity search on a single specific store.
    """
    hf = get_embedding_model()
    try:
        db = load_store(persist_directory, hf)
    except FileNotFoundError as e:
        print(e)
        return

    print(f"\n--- Simple Search in: {persist_directory} ---")
    print(f"Query: {query}")
    
    results = db.similarity_search(query, k=k)
    
    for i, doc in enumerate(results):
        print(f"\nResult {i+1}:")
        print(f"Content: {doc.page_content[:200]}...") # Preview first 200 chars
        print(f"Source: {doc.metadata.get('source', 'Unknown')}")
        print(f"Page: {doc.metadata.get('page', 'N/A')}")

def advanced_merged_search(store_directories, query):
    """
    1. Loads multiple vector stores.
    2. Merges them into a single retriever (MergerRetriever).
    3. Reorders results to optimize performance (LongContextReorder).
    """
    hf = get_embedding_model()
    retrievers = []
    
    print(f"\n--- Advanced Merged Search across {len(store_directories)} stores ---")
    print(f"Query: {query}")
    
    # 1. Initialize retrievers for each store path provided
    for directory in store_directories:
        if os.path.exists(directory):
            db = load_store(directory, hf)
            # Create a retriever for this specific store
            retrievers.append(db.as_retriever(search_kwargs={"k": 5}))
        else:
            print(f"Warning: Skipping missing directory {directory}")

    if not retrievers:
        print("No valid stores found. Exiting.")
        return

    # 2. Merge Retrievers
    # This tool (imported in your notebook) combines results from multiple sources
    lotr = MergerRetriever(retrievers=retrievers)
    
    # 3. Get documents
    docs = lotr.invoke(query)
    
    # 4. Reorder Documents (LongContextReorder)
    # Models often struggle to use information in the middle of a long context.
    # This transformer reorders docs so the most relevant are at the start and end.
    reordering = LongContextReorder()
    reordered_docs = reordering.transform_documents(docs)

    # 5. Display Results
    for i, doc in enumerate(reordered_docs):
        print(f"\n[Merged Result {i+1}]")
        print(f"Content: {doc.page_content[:200]}...")
        print(f"Source: {doc.metadata.get('source', 'Unknown')}")

if __name__ == "__main__":
    # Define your query
    test_query = "What are the targets for climate change mitigation?"
    
    # OPTION 1: Search only the Paris Agreement
    # simple_search("stores/paris_chroma_cosine", test_query)
    
    # OPTION 2: Search BOTH UN SDG and Paris Agreement (Recommended)
    stores_to_merge = [
        "stores/un_sdg_chroma_cosine",
        "stores/paris_chroma_cosine"
    ]
    
    advanced_merged_search(stores_to_merge, test_query)