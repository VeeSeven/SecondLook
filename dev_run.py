import json
import os
import time
from graph import ask

DEV = [
    ("d1", "Can I get a refund 20 days after I signed up?"),
    ("d2", "How much is deducted from a refund and how long does it take to arrive?"),
    ("d3", "What does the premium tier cost?"),
    ("d4", "I'm a new hire. How many earned leave days do I get per year, and when is my first checkpoint meeting?"),
    ("d5", "Do employees get paid maternity leave?"),
    ("d6", "What is the price of the Pro plan and how many vehicles does it support?"),
    ("d7", "Do employees get health, dental, or vision insurance?"),
]
RUNS = 2
rows = []

for qid, q in DEV:
    for critic in (True,):
        for run in range(RUNS):
            t = time.time()
            try:
                out = ask(q, use_critic=critic)
            except Exception as e:
                time.sleep(20)  # likely a rate limit; wait and retry once
                out = ask(q, use_critic=critic)
            rows.append({
                "id": qid,
                "critic": critic,
                "run": run + 1,
                "answer": out["draft"],
                "trace": out["trace"],
                "seconds": round(time.time() - t, 1),
            })
            print(
                f"{qid} critic={'on ' if critic else 'off'} run{run + 1} ({rows[-1]['seconds']}s): "
                f"{out['draft'][:160]!r}"
            )
            time.sleep(3)

os.makedirs("eval", exist_ok=True)
with open("eval/dev_runs_round3.json", "w", encoding="utf-8") as f:
    json.dump(rows, f, indent=2, ensure_ascii=False)