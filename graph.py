import os
import re
import operator
from typing import Annotated, Literal, TypedDict
from dotenv import load_dotenv
from ddgs import DDGS
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END

from router import route_question
from store import get_vectorstore

load_dotenv()
llm = ChatGroq(model=os.getenv("GROQ_MODEL"), temperature=0)
db = get_vectorstore()
MAX_RETRIES = 2


class AgentState(TypedDict):
    question: str
    query: str
    route: str
    sources: list[dict]
    draft: str
    attempts: int
    verdict: str
    fix: str
    feedback: str
    use_critic: bool
    trace: Annotated[list[str], operator.add]


class Claim(BaseModel):
    claim: str
    source: str = Field(description="Number of the source that explicitly states this, or NONE")


class Critique(BaseModel):
    claims: list[Claim] = Field(description="Every factual claim in the draft")
    missing: str = Field(description="Conditions or limits in the sources that change the answer but are missing from the draft, or 'none'")
    verdict: Literal["accept", "revise"]
    problem: str = Field(description="What to fix, in one or two sentences, or 'none'")
    fix: Literal["redraft", "search_again", "none"]


critic_llm = llm.with_structured_output(Critique, method="function_calling")


def format_sources(sources: list[dict]) -> str:
    return "\n\n".join(
        f"[{i}] ({s['label']}) {s['text']}" for i, s in enumerate(sources, 1)
    ) or "(no sources)"


def clean_citations(text: str) -> str:
    text = text.replace("\u202f", " ").replace("\u00a0", " ").replace("\u2011", "-")
    return re.sub(r"【(\d+)(?:†[^】]*)?】", r"[\1]", text)


def route_node(state: AgentState) -> dict:
    d = route_question(state["question"])
    return {"route": d.route, "trace": [f"route -> {d.route} ({d.reason})"]}


def retrieve_docs_node(state: AgentState) -> dict:
    q = state.get("query") or state["question"]
    results = db.similarity_search_with_score(q, k=4)
    sources = [
        {
            "label": f"{doc.metadata.get('source')} p{doc.metadata.get('page')}",
            "text": " ".join(doc.page_content.split()),
            "score": round(float(score), 3),
        }
        for doc, score in results
    ]
    best = sources[0]["score"] if sources else None
    return {"sources": sources, "trace": [f"retrieve_docs('{q}') -> {len(sources)} chunks, best {best}"]}


def search_web_node(state: AgentState) -> dict:
    q = state.get("query") or state["question"]
    try:
        hits = DDGS().text(q, max_results=4)
    except Exception as e:
        return {"sources": [], "trace": [f"search_web -> failed: {e}"]}
    sources = [{"label": h.get("href", "web"), "text": h.get("body", ""), "score": None} for h in hits]
    return {"sources": sources, "trace": [f"search_web('{q}') -> {len(sources)} results"]}


DRAFT_SYSTEM = """You answer questions using ONLY the numbered sources provided.
- Cite sources in the form [1], [2]. No other citation format.
- If the sources do not contain the answer, say exactly: "I couldn't find this in the provided sources."
- Do not use outside knowledge. Be concise."""

REVISE_SYSTEM = """You are correcting a draft answer using ONLY the numbered sources provided.
- Cite sources in the form [1], [2]. No other citation format.
- Follow the reviewer's feedback, but never add anything the sources do not state.
- If the question uses a term the sources do not contain, say plainly that the sources do not mention that term, then give the closest information the sources do contain, without claiming they are the same thing.
- If the sources contain nothing relevant, say exactly: "I couldn't find this in the provided sources."
- Be concise."""

def draft_node(state: AgentState) -> dict:
    if state["route"] == "direct":
        reply = llm.invoke([("system", "Reply briefly and politely."), ("human", state["question"])])
        return {"draft": reply.content, "trace": ["draft -> direct reply"]}

    sources = state.get("sources", [])
    human = f"Sources:\n{format_sources(sources)}\n\nQuestion: {state['question']}"
    retrying = state.get("attempts", 0) > 0 and state.get("feedback")
    if retrying:
        human += (
            f"\n\nA reviewer rejected your previous draft for this reason: {state['feedback']}\n"
            f"Previous draft: {state['draft']}\n"
            "Write a corrected answer using only the sources."
        )
    system = REVISE_SYSTEM if retrying else DRAFT_SYSTEM
    reply = llm.invoke([("system", system), ("human", human)])
    return {
        "draft": clean_citations(reply.content),
        "trace": [f"draft (attempt {state.get('attempts', 0) + 1}) -> {len(sources)} sources"],
    }

CRITIC_SYSTEM = """You review a draft answer against numbered sources.

Step 1: list every factual claim in the draft. For each, give the number of the source that explicitly states it, or NONE. A claim the sources only imply, or one that treats a name as equal to a different name the sources never equate, gets NONE.
Step 2: note any condition, exception, waiting period or eligibility limit in the sources that changes the answer but is missing from the draft.
Step 3: if the draft says it could not find the answer, check whether the sources contain it, or contain closely related information the user needs (for example the question uses a different name than the sources do). A correct refusal, where the sources truly do not contain the answer, is acceptable.
Step 4: compare the draft with the exact wording of the question. If the question uses a name, plan, role or benefit that does not appear in the sources, the draft must say that term is not in the sources instead of answering as if a similar item were the same thing. Treating the question's term as equal to something in the sources, when the sources never say they are the same, is an unsupported claim: list it in claims with source NONE.
If the draft is a refusal, return an empty claims list.
A statement about what the sources do NOT contain or name is not a factual claim. Do not list it in claims.
Only ask the writer to add information that a numbered source explicitly states, and name that source number in "problem". Never ask the writer to add an inference or an equivalence the sources do not state.

Return verdict "accept" only if every claim has a source, nothing important is missing, and any refusal is fair.
If the sources contain what is needed but the draft is wrong or incomplete, set fix to "redraft". If the sources are about unrelated topics and the draft could not answer, set fix to "search_again".
In "problem", tell the writer exactly what to fix."""

REFUSAL = "couldn't find this in the provided sources"

def critic_node(state: AgentState) -> dict:
    messages = [
        ("system", CRITIC_SYSTEM),
        (
            "human",
            f"Sources:\n{format_sources(state.get('sources', []))}\n\n"
            f"Question: {state['question']}\n\nDraft answer:\n{state['draft']}",
        ),
    ]
    c, err = None, "no response"
    for _ in range(2):  # one retry on a malformed response
        try:
            c = critic_llm.invoke(messages)
            if c is not None:
                break
        except Exception as e:
            err = str(e)[:120]

    if c is None:
        return {
            "verdict": "accept",
            "fix": "none",
            "feedback": "",
            "trace": [f"critic -> ERROR, accepted draft by default ({err})"],
        }
    draft_is_refusal = REFUSAL in state["draft"].lower()
    unsupported = [] if draft_is_refusal else [
        x.claim for x in c.claims if x.source.strip().upper() == "NONE"
        ]
    
    verdict, fix, problem = c.verdict, c.fix, c.problem
    if unsupported and verdict == "accept":  # enforce the model's own claim check
        verdict, fix = "revise", "redraft"
        problem = "These claims are not stated in any source: " + "; ".join(unsupported)

    attempts = state.get("attempts", 0) + (1 if verdict == "revise" else 0)
    return {
        "verdict": verdict,
        "fix": fix,
        "feedback": problem,
        "attempts": attempts,
        "trace": [f"critic -> {verdict}/{fix} ({len(c.claims)} claims, {len(unsupported)} unsupported): {problem}"],
    }


def rewrite_node(state: AgentState) -> dict:
    r = llm.invoke([
        ("system", "Rewrite the user's question as a better search query. Use different wording and likely synonyms. Return only the query."),
        ("human", f"Question: {state['question']}\nProblem with the last attempt: {state['feedback']}"),
    ])
    q = r.content.strip()
    return {"query": q, "trace": [f"rewrite -> {q}"]}


def give_up_node(state: AgentState) -> dict:
    note = f"\n\n(Could not fully verify this answer: {state['feedback']})"
    return {"draft": state["draft"] + note, "trace": ["give_up -> returning best draft with caveat"]}


def pick_branch(state: AgentState) -> str:
    return {"documents": "retrieve_docs", "web": "search_web", "direct": "draft"}[state["route"]]


def after_rewrite(state: AgentState) -> str:
    return "retrieve_docs" if state["route"] == "documents" else "search_web"


def after_draft(state: AgentState) -> str:
    if state["route"] == "direct" or not state.get("use_critic", True):
        return "end"
    return "critic"


def after_critic(state: AgentState) -> str:
    if state["verdict"] == "accept":
        return "end"
    if state["attempts"] > MAX_RETRIES:
        return "give_up"
    return "rewrite" if state["fix"] == "search_again" else "draft"


g = StateGraph(AgentState)
g.add_node("route", route_node)
g.add_node("retrieve_docs", retrieve_docs_node)
g.add_node("search_web", search_web_node)
g.add_node("draft", draft_node)
g.add_node("critic", critic_node)
g.add_node("rewrite", rewrite_node)
g.add_node("give_up", give_up_node)

g.add_edge(START, "route")
g.add_conditional_edges(
    "route",
    pick_branch,
    {"retrieve_docs": "retrieve_docs", "search_web": "search_web", "draft": "draft"},
)
g.add_edge("retrieve_docs", "draft")
g.add_edge("search_web", "draft")
g.add_conditional_edges("draft", after_draft, {"critic": "critic", "end": END})
g.add_conditional_edges(
    "critic",
    after_critic,
    {"end": END, "give_up": "give_up", "rewrite": "rewrite", "draft": "draft"},
)
g.add_conditional_edges(
    "rewrite",
    after_rewrite,
    {"retrieve_docs": "retrieve_docs", "search_web": "search_web"},
)
g.add_edge("give_up", END)

app = g.compile()


def ask(question: str, use_critic: bool = True) -> dict:
    return app.invoke({"question": question, "trace": [], "attempts": 0, "use_critic": use_critic})


if __name__ == "__main__":
    for q in ["What does the premium tier cost?", "What is the remote work policy?"]:
        for flag in (False, True):
            out = ask(q, use_critic=flag)
            print(f"\nQ: {q}  [critic {'on' if flag else 'off'}]")
            for step in out["trace"]:
                print("  ·", step)
            print("A:", out["draft"])