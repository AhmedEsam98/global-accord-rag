"""
4_vector_store.py
Create embeddings and store in vector database
"""
from langchain_chroma import Chroma
from tqdm import tqdm
import os

def create_vector_store(documents, embedding_model, persist_directory, collection_name="default"):
    """
    Creates a Chroma vector store from documents and saves it to disk.
    """
    # Create directory if it doesn't exist
    os.makedirs(persist_directory, exist_ok=True)
    
    print(f"Creating Vector Store in {persist_directory}...")
    
    # Using tqdm for progress visualization as seen in the notebook
    with tqdm(total=len(documents), desc="Storing Documents") as pbar:
        vector_store = Chroma.from_documents(
            documents=documents,
            embedding=embedding_model,
            collection_metadata={'hnsw:space': 'cosine'},
            persist_directory=persist_directory
        )
        pbar.update(len(documents))
        
    print(f"Vector store saved to {persist_directory}")
    return vector_store