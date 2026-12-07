import os
from typing import Literal
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq

load_dotenv()

CORPUS = (
    "VeloceGrid Analytics internal documents: refund and cancellation policy, "
    "employee leave policy, subscription pricing tiers and limits, employee onboarding guide."
)


class RouteDecision(BaseModel):
    route: Literal["documents", "web", "direct"] = Field(
        description="Where to look for the answer"
    )
    reason: str = Field(description="One short sentence explaining the choice")


SYSTEM = f"""You route user questions. The document store contains: {CORPUS}

Choose "documents" if the question is about this company's policies, pricing, plans, leave, refunds or onboarding.
Choose "web" if it needs general world knowledge or information about other companies.
Choose "direct" only for greetings or small talk that need no sources."""

llm = ChatGroq(model=os.getenv("GROQ_MODEL"), temperature=0)
router = llm.with_structured_output(RouteDecision, method="json_schema")


def route_question(question: str) -> RouteDecision:
    return router.invoke([("system", SYSTEM), ("human", question)]) 