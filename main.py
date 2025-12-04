import os
import config
from embeddings import get_embedding_model
from chunking import load_and_chunk_pdf
from vector_store import create_vector_store

def main():
    # 1. Initialize Embedding Model (uses config internally)
    hf_embeddings = get_embedding_model()

    # --- Pipeline 1: UN SDG Document ---
    un_sdg_path = os.path.join(config.DATA_DIR, 'UN SDG.pdf')
    
    if os.path.exists(un_sdg_path):
        # Load and chunk using config settings
        un_sdg_chunks = load_and_chunk_pdf(
            un_sdg_path, 
            chunk_size=config.CHUNK_SIZE, 
            chunk_overlap=config.CHUNK_OVERLAP
        )
        
        # Create Vector Store
        create_vector_store(
            documents=un_sdg_chunks,
            embedding_model=hf_embeddings,
            persist_directory=config.STORE_NAMES["UN_SDG"]
        )
    else:
        print(f"File not found: {un_sdg_path}")

    # --- Pipeline 2: Paris Agreement ---
    paris_path = os.path.join(config.DATA_DIR, 'english_paris_agreement.pdf')
    
    if os.path.exists(paris_path):
        paris_chunks = load_and_chunk_pdf(
            paris_path,
            chunk_size=config.CHUNK_SIZE, 
            chunk_overlap=config.CHUNK_OVERLAP
        )
        
        create_vector_store(
            documents=paris_chunks,
            embedding_model=hf_embeddings,
            persist_directory=config.STORE_NAMES["PARIS"]
        )
    else:
        print(f"File not found: {paris_path}")

if __name__ == "__main__":
    main()