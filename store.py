from pathlib import Path
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

DB_DIR = Path("chroma_db")
COLLECTION_NAME = "company_docs"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

def get_vectorstore() -> Chroma:
    if not DB_DIR.exists():
        raise FileNotFoundError("chroma_db not found. Run ingest.py first.")
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL),
        persist_directory=str(DB_DIR),
    )