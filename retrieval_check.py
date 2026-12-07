from search_test import get_vectorstore

GOLD = {
    "How long do customers have to request a refund?": "14 calendar days",
    "How many leave days can be carried forward?": "7 unused earned leave days",
    "What does the premium tier cost?": "4,890",
    "How many days of Earned Leave do employees accrue?": "22 days",
    "What fee is deducted from refunds?": "₹115",
}


def run_retrieval_check() -> None:
    db = get_vectorstore()
    hits = 0

    for q, fact in GOLD.items():
        docs = db.similarity_search(q, k=4)
        combined_text = " ".join(" ".join(d.page_content.split()) for d in docs).lower()
        found = fact.lower() in combined_text
        hits += int(found)
        print("HIT " if found else "MISS", "|", q, "->", fact)

        if not found:
            print("   --- TOP CHUNK FULL TEXT ---")
            print("  ", " ".join(docs[0].page_content.split()))
            print("   ---------------------------")

    print(f"\nhit@4: {hits}/{len(GOLD)}")


if __name__ == "__main__":
    run_retrieval_check()