"""
config.py
Configuration settings for RAG Chatbot
All project settings centralized in one place
"""
import os

# --- Paths ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
STORE_DIR = os.path.join(BASE_DIR, "stores")

# --- Model Settings ---
DEVICE_TYPE = os.getenv("DEVICE_TYPE", "cuda") 
EMBEDDING_MODEL_NAME = "BAAI/bge-large-en"
NORMALIZE_EMBEDDINGS = False

# --- Data chunking ---
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100

# --- Vector Database ---
COLLECTION_METADATA = {"hnsw:space": "cosine"}

# --- Document Specific Stores ---
# Map filenames to specific store path names
STORE_NAMES = {
    "UN_SDG": os.path.join(STORE_DIR, "un_sdg_chroma_cosine"),
    "PARIS": os.path.join(STORE_DIR, "paris_chroma_cosine"),
    "POLICY": os.path.join(STORE_DIR, "policy_chroma_cosine"),
}