from langchain_community.embeddings import HuggingFaceBgeEmbeddings
import config

def get_embedding_model():
    """
    Loads and returns the HuggingFace BGE Embedding model using settings from config.py.
    """
    print(f"Loading embedding model: {config.EMBEDDING_MODEL_NAME}")
    
    hf = HuggingFaceBgeEmbeddings(
        model_name=config.EMBEDDING_MODEL_NAME,
        model_kwargs={'device': config.DEVICE_TYPE},
        encode_kwargs={'normalize_embeddings': config.NORMALIZE_EMBEDDINGS}
    )
    
    print("Embedding model loaded successfully.")
    return hf