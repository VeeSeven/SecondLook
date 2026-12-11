# SecondLook build notes

## What this is

An agent that answers questions over a small set of private PDFs. It routes between the documents and web search, drafts an answer with citations, checks its own answer, and retries if the check fails. The goal is something I can explain as well as RapidSummarize: measured, with the failures written down.

## Setup

- Python, LangGraph, LangChain wrappers
- LLM: Groq, model `openai/gpt-oss-120b`
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2` (local, free)
- Vector store: local ChromaDB, 800-char chunks with 100 overlap. RapidSummarize used 3000/300, but these docs are short, so smaller chunks match more precisely.
- Web search: `ddgs` (the old `duckduckgo_search` package was renamed)
- Corpus: 4 PDFs I invented for a fake company (VeloceGrid Analytics): refund and cancellation, employee leave, pricing tiers, onboarding. Invented on purpose so the web can't answer them and I know every correct answer.

## Where I am

- Block 1: toy graph (counter loop) + first Groq call. Done.
- Block 2: ingest PDFs, search them. Done.
- Block 3: router with structured output. Done.
- Block 4: graph with route, retrieve/search and draft, no critic. Done. This is the baseline.
- Block 5: critic + query rewrite + retry cap. Tested across dev rounds 1-3 and frozen (`critic v1 frozen before held-out eval`) ahead of running the held-out set.

## Retrieval findings

Distances are Chroma's default (squared L2 as far as I know), so lower is closer.

- direct matches: 0.82 to 0.86
- paraphrased questions: 1.08 to 1.13
- "remote work policy" (not in the docs): 1.27
- competitor pricing: 1.55
- off-topic (capital of Australia): 1.85+
- Problem: "premium tier" is answerable-ish at 1.13 and "remote work" is unanswerable at 1.27. Too close to use a threshold. I log the distance in the trace but don't gate on it.
- Retrieval check: 5/5 gold facts found in the top 4 chunks. That's a smoke test on my own facts, not a result.
- The refund PDF has a table that splits across two pages, so one chunk is mostly the repeated header and ranks first. Every table fact also appears in prose, so this didn't hurt answers.

## Router

- Structured output with `method="json_schema"`. The default method failed on my model, so this depends on the model.
- 8/8 on my smoke test. These were easy cases, so it isn't an accuracy number.
- Limitation: the list of what the documents cover is hardcoded in the router prompt. A new PDF means editing the prompt.

## Baseline (critic off), 7 dev questions

Graded with the rubric in `eval/RUBRIC.md`. I checked the questionable ones against the PDFs.

| #   | Question                      | Grade           | What happened                                                                                    |
| --- | ----------------------------- | --------------- | ------------------------------------------------------------------------------------------------ |
| 1   | Refund 20 days after signup   | Correct         |                                                                                                  |
| 2   | Refund deduction and timing   | Correct         |                                                                                                  |
| 3   | "Premium tier" cost           | Unsupported     | Output `"premium (Pro)"` across runs; re-measuring confirmed baseline shift from earlier refusal |
| 4   | New hire leave and checkpoint | Incomplete      | Left out that new hires can't apply for earned leave until day 121                               |
| 5   | Paid maternity leave          | Unsupported     | Said parental leave "includes maternity leave". The documents never say that.                    |
| 6   | Pro price and vehicles        | Correct         |                                                                                                  |
| 7   | Health insurance              | Correct refusal |                                                                                                  |

- 4/7 fine, 2 unsupported, 1 incomplete on re-measured baseline (and earlier baseline had 4/7 with Q3 as an unhelpful refusal).
- The drafter already refuses properly when the sources don't have the answer (remote work, insurance).
- The failures aren't retrieval problems. The right chunks were retrieved every time. They're drafting problems: an unhelpful or forced mapping, a dropped condition, and an inference the sources don't state.
- Same outcomes across 2 runs at temperature 0, though wording varies slightly. Repeatable in outcome, not guaranteed byte-for-byte deterministic.
- Prediction to test: the critic may let #5 through because it sounds plausible.

## Critic dev runs (Rounds 1-3)

Ran `dev_run.py` (2 runs per question, `critic=True`) across three dev iterations before freezing for held-out eval.

- **Round 1 (`eval/dev_runs_round1.json`):** Fixed Q4 (day-121 rule) in both runs, missed Q3 (`"premium (Pro)"`), and hit a bug on Q7 where `critic_node` treated `"I couldn't find this in the provided sources."` as an unsupported claim, causing retries and a false caveat.
- **Round 2 (`eval/dev_runs_round2.json`):** Added refusal exemption, term-vs-question check, and Unicode normalization (`\u202f`, `\u00a0`, `\u2011`). Q7 refusal caveat disappeared; Q4 stayed fixed; Q3 fell back to a blanket refusal because `DRAFT_SYSTEM` conflicted with explaining missing terms; Q5 got a false caveat because a statement about what sources do not mention was treated as a `NONE` claim.
- **Round 3 (`eval/dev_runs_round3.json`):** Added `REVISE_SYSTEM` for retries (leaving `DRAFT_SYSTEM` unchanged for attempt 1) plus rules excluding absence statements from `claims` and requiring explicit source numbers in feedback.

| #   | Question                      | Critic off (2 runs)             | Critic on, Round 3 (2 runs)                                                                | Calls (R1 / R2) |
| --- | ----------------------------- | ------------------------------- | ------------------------------------------------------------------------------------------ | --------------- |
| 1   | Refund 20 days after signup   | Correct                         | Correct (both runs)                                                                        | 3 / 3           |
| 2   | Refund deduction and timing   | Correct                         | Correct (both runs)                                                                        | 3 / 3           |
| 3   | "Premium tier" cost           | Unsupported (`"premium (Pro)"`) | Run 1: Correct (notes term not in docs, cites Pro); Run 2: Unsupported (`"premium (Pro)"`) | 5 / 3           |
| 4   | New hire leave and checkpoint | Incomplete (no day-121 rule)    | Correct (both runs include day-121 rule and checkpoint)                                    | 5 / 5           |
| 5   | Paid maternity leave          | Unsupported ("includes...")     | Correct (both runs; no false caveat)                                                       | 7 / 5           |
| 6   | Pro price and vehicles        | Correct                         | Correct (both runs)                                                                        | 3 / 3           |
| 7   | Health insurance              | Correct refusal                 | Correct refusal (both runs; no false caveat)                                               | 3 / 3           |

- **Cost (model calls):** Critic off uses 2 model calls per question (`route` + `draft`). Round 3 critic on used 3 calls on first-pass accepts, 5 calls with 1 revision cycle, and 7 calls with 2 revision cycles (`3.93` calls average across the 14 Round 3 runs).
- **Latency caveat:** Seconds are noisy due to Groq rate limits (for example, Q2 took `2.8s` in run 1 and `31.5s` in run 2 with `3` calls each). Model calls are the primary cost measure.

## Eval plan

- Dev set: the 7 questions above. I use them to design the critic.
- Held-out set: 20 questions in `eval/questions_heldout.json`, written from the PDFs before looking at critic behavior. I don't run the agent on them or tune anything until the critic prompt is frozen with a git commit.
- Labels: Correct, Correct refusal, Incomplete, Unsupported or wrong.
- Compare critic off vs on: label counts, regressions (right without the critic, wrong with it), extra model calls, latency.
- Only 20 questions, so results are indicative, not conclusive. If the critic doesn't help, I'll write down why.

## Block 5 design decisions

- The critic checks claims against numbered sources, missing conditions/limits, refusal fairness, and exact term matching against the question wording.
- Rules stay general rather than hardcoding dev test cases, though improvements were shaped by dev observations prior to freezing.
- Revision passes use `REVISE_SYSTEM` while attempt 1 keeps `DRAFT_SYSTEM` so the critic-off baseline stays comparable.
- Max 2 retries. Then it returns the best draft with an "unverified" note and the trace shows what happened.

## What broke / lessons

1. Gemini and Claude disagreed about a retrieved chunk. Gemini said the chunk ended mid-sentence at "monthly plan may". That was my print slice cutting it off, not the chunking. I checked with a retrieval test instead of trusting either answer.
2. Groq's default structured output failed. `json_schema` fixed it.
3. The model writes citations in different formats (`[2]`, `【2】`, `【2†L1-L3】`) and emits narrow no-break / non-breaking spaces and non-breaking hyphens (`\u202f`, `\u00a0`, `\u2011`). `clean_citations` normalizes both before grading.
4. My retrieval check had "premium tier" mapped to 4,890 (the Enterprise price), which is the same wrong mapping I was trying to catch. Fixed by asking about "Enterprise tier".
5. The Hugging Face token warning is harmless.
6. Enforcing unsupported-claim rejection without exempting refusals caused wasted retries and a false caveat on Q7 in Round 1.
7. Treating statements about what sources do not contain as claims with `source: NONE` caused false caveats (Q5 in Round 2).
8. `DRAFT_SYSTEM`'s strict refusal wording boxed out critic feedback on Q3 in Round 2 until `REVISE_SYSTEM` was introduced for retries.
9. Same-model critic blind spots showed up in Round 2 (asking for an inference on Q5 run 2) and Round 3 (accepting `"premium (Pro)"` on Q3 run 2). Using a different, stronger critic model is a clear future follow-up.

## AI tools on this project

I used Claude and Gemini for code and review. When they disagreed or graded generously, I checked against the PDFs. That caught the chunk-truncation claim and the maternity grade.

## Limitations so far

- Router prompt hardcodes the corpus description
- Small eval (7 dev, 20 held-out), graded by me
- Single invented corpus
- Same model used for drafting and critiquing (`openai/gpt-oss-120b`)
- `ddgs` can be rate-limited or return junk; Groq rate limits make wall-clock latency noisy

## TODO

- [ ] Fix the gold fact in the retrieval check
- [x] Run block 5 on dev Q1-Q7 across rounds 1-3 and log the traces/results
- [ ] Freeze the critic prompt (`git commit -m "critic v1 frozen before held-out eval"`), then run held-out with the critic off and on
- [ ] Grade held-out by hand
- [ ] README with diagram, results and what broke
- [ ] Demo video, deploy
