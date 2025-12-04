"""
3_chunking.py
Chunking - Splits recipe documents into optimal chunks for embeddings
"""
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from tqdm import tqdm

def load_and_chunk_pdf(file_path, chunk_size=1000, chunk_overlap=100):
    """
    Loads a PDF and splits it into chunks.
    """
    print(f"Loading PDF: {file_path}")
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, 
        chunk_overlap=chunk_overlap
    )
    
    texts = text_splitter.split_documents(documents)
    print(f"Split {file_path} into {len(texts)} chunks.")
    return texts