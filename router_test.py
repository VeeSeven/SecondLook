from router import route_question

EXPECTED = {
    "How long do customers have to request a refund?": {"documents"},
    "How many leave days can be carried forward?": {"documents"},
    "Can I get my money back after cancelling?": {"documents"},
    "What does the premium tier cost?": {"documents"},
    "What is the remote work policy?": {"documents"},
    "How does our pricing compare with competitors?": {"documents", "web"},
    "What is the capital of Australia?": {"web", "direct"},
    "Hi there!": {"direct"},
}


def run_router_test() -> None:
    correct = 0
    for q, ok in EXPECTED.items():
        d = route_question(q)
        good = d.route in ok
        correct += int(good)
        print("OK  " if good else "BAD ", f"{d.route:<9}", "|", q, "|", d.reason)

    print(f"\nrouting accuracy: {correct}/{len(EXPECTED)}")


if __name__ == "__main__":
    run_router_test()