import shutil
from pathlib import Path
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import unicodedata

DOCS_DIR = Path("data/docs")
DB_DIR = "chroma_db"

def load_pdfs():
    pages = []
    for pdf in sorted(DOCS_DIR.glob("*.pdf")):
        reader = PdfReader(pdf)
        for page_num, page in enumerate(reader.pages, start=1):
            text = unicodedata.normalize("NFKC", page.extract_text() or "").strip()
            if text:
                pages.append(Document(
                    page_content=text,
                    metadata={"source": pdf.name, "page": page_num},
                ))
    return pages

if __name__ == "__main__":
    shutil.rmtree(DB_DIR, ignore_errors=True)  # fresh index each run, no duplicates
    pages = load_pdfs()
    print(f"loaded {len(pages)} pages")

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = splitter.split_documents(pages)
    print(f"made {len(chunks)} chunks")

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    Chroma.from_documents(
        chunks, embeddings,
        collection_name="company_docs",
        persist_directory=DB_DIR,
    )
    print("done")