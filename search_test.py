from pathlib import Path
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

DB_DIR = Path("chroma_db")
COLLECTION_NAME = "company_docs"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

QUESTIONS = [
    "How long do customers have to request a refund?",
    "How many leave days can be carried forward?",
    "Can I get my money back after cancelling?",
    "What does the premium tier cost?",
    "What is the remote work policy?",
    "How does our pricing compare with competitors?",
    "What is the capital of Australia?",
]


def get_vectorstore() -> Chroma:
    if not DB_DIR.exists():
        raise FileNotFoundError(
            f"Vector store directory '{DB_DIR}' not found. Run ingest.py first."
        )

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(DB_DIR),
    )


def run_search_test(questions: list[str], k: int = 4) -> None:
    db = get_vectorstore()

    for q in questions:
        print("\nQ:", q)
        results = db.similarity_search_with_score(q, k=k)
        for i, (doc, score) in enumerate(results):
            source = doc.metadata.get("source", "unknown")
            page = doc.metadata.get("page", "?")
            print(f"  [{score:.3f}] {source} p{page}")
            if i == 0:
                snippet = " ".join(doc.page_content.split())
                print("     TOP CHUNK:", snippet[:240])


if __name__ == "__main__":
    run_search_test(QUESTIONS, k=4)