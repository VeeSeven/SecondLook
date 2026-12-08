import re
import os
import operator
from typing import Annotated, TypedDict
from dotenv import load_dotenv
from ddgs import DDGS
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END

from router import route_question
from store import get_vectorstore

load_dotenv()
llm = ChatGroq(model=os.getenv("GROQ_MODEL"), temperature=0)
db = get_vectorstore()


class AgentState(TypedDict):
    question: str
    route: str
    sources: list[dict]
    draft: str
    trace: Annotated[list[str], operator.add]   # reducer: append, don't overwrite


def route_node(state: AgentState) -> dict:
    d = route_question(state["question"])
    return {"route": d.route, "trace": [f"route -> {d.route} ({d.reason})"]}


def retrieve_docs_node(state: AgentState) -> dict:
    results = db.similarity_search_with_score(state["question"], k=4)
    sources = [
        {
            "label": f"{doc.metadata.get('source')} p{doc.metadata.get('page')}",
            "text": " ".join(doc.page_content.split()),
            "score": round(float(score), 3),
        }
        for doc, score in results
    ]
    best = sources[0]["score"] if sources else None
    return {"sources": sources, "trace": [f"retrieve_docs -> {len(sources)} chunks, best distance {best}"]}


def search_web_node(state: AgentState) -> dict:
    try:
        hits = DDGS().text(state["question"], max_results=4)
    except Exception as e:
        return {"sources": [], "trace": [f"search_web -> failed: {e}"]}
    sources = [
        {"label": h.get("href", "web"), "text": h.get("body", ""), "score": None}
        for h in hits
    ]
    return {"sources": sources, "trace": [f"search_web -> {len(sources)} results"]}


DRAFT_SYSTEM = """You answer questions using ONLY the numbered sources provided.
- Cite sources like [1] after each claim.
- If the sources do not contain the answer, say exactly: "I couldn't find this in the provided sources."
- Do not use outside knowledge. Be concise."""


def draft_node(state: AgentState) -> dict:
    if state["route"] == "direct":
        reply = llm.invoke([("system", "Reply briefly and politely."), ("human", state["question"])])
        return {"draft": reply.content, "trace": ["draft -> direct reply"]}

    sources = state.get("sources", [])
    context = "\n\n".join(
        f"[{i}] ({s['label']}) {s['text']}" for i, s in enumerate(sources, 1)
    ) or "(no sources)"
    reply = llm.invoke([
        ("system", DRAFT_SYSTEM),
        ("human", f"Sources:\n{context}\n\nQuestion: {state['question']}"),
    ])
    text = re.sub(r"【(\d+)】", r"[\1]", reply.content)
    return {"draft": text, "trace": [f"draft -> answered from {len(sources)} sources"]}


def pick_branch(state: AgentState) -> str:
    return {"documents": "retrieve_docs", "web": "search_web", "direct": "draft"}[state["route"]]


g = StateGraph(AgentState)
g.add_node("route", route_node)
g.add_node("retrieve_docs", retrieve_docs_node)
g.add_node("search_web", search_web_node)
g.add_node("draft", draft_node)

g.add_edge(START, "route")
g.add_conditional_edges(
    "route",
    pick_branch,
    {"retrieve_docs": "retrieve_docs", "search_web": "search_web", "draft": "draft"},
)
g.add_edge("retrieve_docs", "draft")
g.add_edge("search_web", "draft")
g.add_edge("draft", END)

app = g.compile()


def ask(question: str) -> dict:
    return app.invoke({"question": question, "trace": []})


if __name__ == "__main__":
    for q in [
        "How long do customers have to request a refund?",
        "What is the remote work policy?",
        "What is the capital of Australia?",
        "Hi there!",
    ]:
        out = ask(q)
        print("\nQ:", q)
        for step in out["trace"]:
            print("  ·", step)
        print("A:", out["draft"])