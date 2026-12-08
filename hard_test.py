from graph import ask

HARD = [
    "Can I get a refund 20 days after I signed up?",
    "How much is deducted from a refund and how long does it take to arrive?",
    "What does the premium tier cost?",
    "I'm a new hire. How many earned leave days do I get per year, and when is my first checkpoint meeting?",
    "Do employees get paid maternity leave?",
    "What is the price of the Pro plan and how many vehicles does it support?",
    "Does VeloceGrid provide health, dental, or vision insurance coverage for employees?",
]

for q in HARD:
    out = ask(q)
    print("\nQ:", q)
    for step in out["trace"]:
        print("  ·", step)
    print("A:", out["draft"])