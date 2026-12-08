from store import get_vectorstore

QUESTIONS = [
    "How long do customers have to request a refund?",
    "How many leave days can be carried forward?",
    "Can I get my money back after cancelling?",
    "What does the premium tier cost?",
    "What is the remote work policy?",
    "How does our pricing compare with competitors?",
    "What is the capital of Australia?",
]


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