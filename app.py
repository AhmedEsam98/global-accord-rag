import os
import uvicorn
from fastapi import FastAPI, Request, Form
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
from langchain_chroma import Chroma
from langchain.retrievers.merger_retriever import MergerRetriever
from langchain_community.document_transformers import LongContextReorder

# Custom modules
import config
from embeddings import get_embedding_model

app = FastAPI()

# Setup templates directory
templates = Jinja2Templates(directory="templates")

# Initialize model once at startup to save time per request
# The model settings (device, model name) are loaded from config.py
hf_embeddings = get_embedding_model()

def get_merged_retriever():
    """
    Dynamically loads all vector stores defined in config.STORE_NAMES.
    This allows the app to automatically detect new stores added to config.py.
    """
    retrievers = []
    
    # Loop through all stores defined in config.py
    for name, directory in config.STORE_NAMES.items():
        if os.path.exists(directory):
            print(f"Loading store: {name}")
            db = Chroma(
                persist_directory=directory, 
                embedding_function=hf_embeddings,
                collection_metadata=config.COLLECTION_METADATA
            )
            # You can adjust 'k' here to change how many docs each store retrieves
            retrievers.append(db.as_retriever(search_kwargs={"k": 3}))
        else:
            # It is normal to skip stores (like POLICY) that haven't been ingested yet
            print(f"Store not found for {name} at {directory}. Skipping.")
    
    if not retrievers:
        return None
        
    # Merge results from all loaded stores
    return MergerRetriever(retrievers=retrievers)

@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    """
    Serves the HTML frontend.
    """
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/get_response")
async def get_response(query: str = Form(...)):
    """
    Handles the search query from the frontend.
    1. Merges retrievers.
    2. Fetches documents.
    3. Reorders them to avoid 'lost in the middle'.
    4. Returns the top result.
    """
    retriever = get_merged_retriever()
    if not retriever:
        return {
            "answer": "Error: No vector stores found. Please ensure you have run main.py to ingest documents.", 
            "source_document": "", 
            "doc": "",
            "page": ""
        }

    # 1. Retrieve docs
    docs = retriever.invoke(query)
    
    # 2. Reorder results (LongContextReorder)
    # This moves the most relevant documents to the start and end of the list
    reordering = LongContextReorder()
    reordered_docs = reordering.transform_documents(docs)

    if not reordered_docs:
        return {
            "answer": "No relevant documents found for your query.", 
            "source_document": "", 
            "doc": "",
            "page": ""
        }

    # 3. Format top result
    # In a full RAG system, you would pass these docs to an LLM here.
    # For now, we return the most relevant document chunk as the answer.
    top_doc = reordered_docs[0]
    
    return {
        "answer": top_doc.page_content,
        "source_document": top_doc.page_content,
        "doc": top_doc.metadata.get('source', 'Unknown Source'),
        "page": top_doc.metadata.get('page', 'N/A')
    }

if __name__ == "__main__":
    print("Starting SDG & Paris Agreement Assistant Server...")
    
    # FIX: We print localhost so it is clickable in your terminal
    print(f"Access the app at http://localhost:8000") 
    
    # We still use 0.0.0.0 in run() so the server listens on all network interfaces
    # (Required for Docker and Network access)
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)