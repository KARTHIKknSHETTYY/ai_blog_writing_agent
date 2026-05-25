from __future__ import annotations

import json
import os
import re
from datetime import date, timedelta
from pathlib import Path
from typing import TypedDict, List, Optional, Literal

from pydantic import BaseModel, Field

from langgraph.graph import StateGraph, START, END

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from dotenv import load_dotenv

load_dotenv()

# ============================================================
# BLOG WRITER
# ============================================================


# -----------------------------
# 1) Schemas
# -----------------------------
class Task(BaseModel):
    id: int
    title: str
    goal: str

    bullets: List[str] = Field(
        default_factory=list
    )

    target_words: int = 200


class Plan(BaseModel):
    blog_title: str

    audience: str

    tone: str

    blog_kind: Literal[
        "explainer",
        "tutorial",
        "news_roundup",
        "comparison",
        "system_design",
    ] = "explainer"

    tasks: List[Task] = Field(
        default_factory=list
    )


class EvidenceItem(BaseModel):
    title: str

    url: str

    published_at: Optional[str] = None

    snippet: Optional[str] = None

    source: Optional[str] = None


class State(TypedDict):
    topic: str

    mode: str

    needs_research: bool

    queries: List[str]

    evidence: List[EvidenceItem]

    plan: Optional[Plan]

    as_of: str

    recency_days: int

    sections: List[tuple[int, str]]

    merged_md: str

    final: str


# -----------------------------
# 2) GROQ LLM
# -----------------------------
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0,
    max_tokens=512,
)


# -----------------------------
# 3) Router
# -----------------------------
ROUTER_SYSTEM = """
You are a routing module.

Return ONLY valid JSON.

Schema:
{
  "needs_research": true,
  "mode": "closed_book",
  "queries": []
}
"""


def router_node(state: State) -> dict:

    response = llm.invoke(
        [
            SystemMessage(
                content=ROUTER_SYSTEM
            ),

            HumanMessage(
                content=f"""
Topic:
{state['topic']}
"""
            ),
        ]
    ).content.strip()

    response = (
        response
        .replace(
            "```json",
            ""
        )
        .replace(
            "```",
            ""
        )
        .strip()
    )

    try:

        data = json.loads(
            response
        )

    except Exception:

        data = {
            "needs_research": True,
            "mode": "hybrid",
            "queries": [
                state["topic"]
            ],
        }

    needs_research = data.get(
        "needs_research",
        True
    )

    if isinstance(
        needs_research,
        str
    ):

        needs_research = (
            needs_research.lower()
            == "true"
        )

    mode = data.get(
        "mode",
        "hybrid"
    )

    if mode == "open_book":
        recency_days = 7

    elif mode == "hybrid":
        recency_days = 45

    else:
        recency_days = 3650

    return {
        "needs_research":
            needs_research,

        "mode":
            mode,

        "queries":
            data.get(
                "queries",
                [state["topic"]]
            ),

        "recency_days":
            recency_days,
    }


def route_next(
    state: State
) -> str:

    return (
        "research"
        if state["needs_research"]
        else "orchestrator"
    )


# -----------------------------
# 4) Tavily Research
# -----------------------------
def _tavily_search(
    query: str,
    max_results: int = 3
) -> List[dict]:

    if not os.getenv(
        "TAVILY_API_KEY"
    ):
        return []

    try:

        from langchain_community.tools.tavily_search import (
            TavilySearchResults,
        )

        tool = TavilySearchResults(
            max_results=max_results
        )

        results = tool.invoke(
            {"query": query}
        )

        out = []

        for r in results or []:

            out.append(
                {
                    "title":
                        r.get("title")
                        or "",

                    "url":
                        r.get("url")
                        or "",

                    "snippet":
                        r.get("content")
                        or "",

                    "published_at":
                        r.get(
                            "published_date"
                        ),

                    "source":
                        r.get("source"),
                }
            )

        return out

    except Exception:
        return []


def _iso_to_date(
    s: Optional[str]
) -> Optional[date]:

    if not s:
        return None

    try:
        return date.fromisoformat(
            s[:10]
        )

    except Exception:
        return None


def research_node(
    state: State
) -> dict:

    queries = (
        state.get("queries")
        or []
    )[:3]

    raw = []

    for q in queries:

        raw.extend(
            _tavily_search(
                q,
                max_results=3
            )
        )

    if not raw:
        return {
            "evidence": []
        }

    evidence = []

    for r in raw[:5]:

        try:

            evidence.append(
                EvidenceItem(
                    title=r.get(
                        "title",
                        ""
                    ),

                    url=r.get(
                        "url",
                        ""
                    ),

                    snippet=r.get(
                        "snippet",
                        ""
                    ),

                    published_at=r.get(
                        "published_at"
                    ),

                    source=r.get(
                        "source"
                    ),
                )
            )

        except Exception:
            continue

    return {
        "evidence": evidence
    }


# -----------------------------
# 5) Orchestrator
# -----------------------------
def orchestrator_node(
    state: State
) -> dict:

    mode = state.get(
        "mode",
        "closed_book"
    )

    evidence = state.get(
        "evidence",
        []
    )

    evidence_text = "\n".join(
        f"- {e.title}: {e.url}"
        for e in evidence[:5]
    )

    response = llm.invoke(
        [
            SystemMessage(
                content="""
You are a technical blog planner.

Return ONLY valid JSON.

Schema:
{
  "blog_title": str,
  "audience": str,
  "tone": str
}
"""
            ),

            HumanMessage(
                content=f"""
Topic:
{state['topic']}

Mode:
{mode}

Evidence:
{evidence_text}
"""
            ),
        ]
    ).content.strip()

    response = (
        response
        .replace(
            "```json",
            ""
        )
        .replace(
            "```",
            ""
        )
        .strip()
    )

    try:

        data = json.loads(
            response
        )

    except Exception:

        data = {
            "blog_title":
                state["topic"],

            "audience":
                "general",

            "tone":
                "informative",
        }

    plan = Plan(
        blog_title=data.get(
            "blog_title",
            state["topic"]
        ),

        audience=data.get(
            "audience",
            "general"
        ),

        tone=data.get(
            "tone",
            "informative"
        ),

        tasks=[],
    )

    return {
        "plan": plan,
        "sections": []
    }


# -----------------------------
# 6) Blog Writer
# -----------------------------
WORKER_SYSTEM = """
You are a professional
technical blog writer.

Write:
- concise markdown blog
- headings
- markdown formatting
"""


def worker_node(
    payload: dict
) -> dict:

    topic = payload["topic"]

    plan = payload["plan"]

    # FIXED
    evidence = payload.get(
        "evidence",
        []
    )

    evidence_text = "\n".join(
        f"- {e.title}: {e.url}"
        for e in evidence[:3]
    )

    response = llm.invoke(
        [
            SystemMessage(
                content=WORKER_SYSTEM
            ),

            HumanMessage(
                content=f"""
Topic:
{topic}

Blog title:
{plan.blog_title}

Evidence:
{evidence_text}

Write a complete markdown blog.

Keep it under 600 words.
"""
            ),
        ]
    ).content.strip()

    return {
        "sections": [
            (1, response)
        ]
    }


# -----------------------------
# 7) Reducer
# -----------------------------
def merge_content(
    state: State
) -> dict:

    ordered_sections = [
        md for _, md in sorted(
            state["sections"],
            key=lambda x: x[0],
        )
    ]

    body = "\n\n".join(
        ordered_sections
    ).strip()

    return {
        "merged_md":
            body
    }


# -----------------------------
# 8) Static Image Attachment
# -----------------------------
def _safe_slug(
    title: str
) -> str:

    s = title.strip().lower()

    s = re.sub(
        r"[^a-z0-9 _-]+",
        "",
        s,
    )

    s = re.sub(
        r"\s+",
        "_",
        s,
    ).strip("_")

    return s or "blog"


def generate_and_place_images(
    state: State
) -> dict:

    plan = state["plan"]

    assert plan is not None

    md = state["merged_md"]

    img_md = (
        "\n\n"
        "![AI Illustration]"
        "(images/ai_future.png)\n"
        "*AI Generated Illustration*"
    )

    md += img_md

    filename = (
        f"{_safe_slug(plan.blog_title)}.md"
    )

    Path(filename).write_text(
        md,
        encoding="utf-8",
    )

    return {
        "final": md
    }


# -----------------------------
# 9) Build Graph
# -----------------------------
g = StateGraph(State)

g.add_node(
    "router",
    router_node
)

g.add_node(
    "research",
    research_node
)

g.add_node(
    "orchestrator",
    orchestrator_node
)

g.add_node(
    "worker",
    worker_node
)

g.add_node(
    "merge_content",
    merge_content
)

g.add_node(
    "generate_and_place_images",
    generate_and_place_images
)

g.add_edge(
    START,
    "router"
)

g.add_conditional_edges(
    "router",
    route_next,
    {
        "research":
            "research",

        "orchestrator":
            "orchestrator",
    },
)

g.add_edge(
    "research",
    "orchestrator"
)

g.add_edge(
    "orchestrator",
    "worker"
)

g.add_edge(
    "worker",
    "merge_content"
)

g.add_edge(
    "merge_content",
    "generate_and_place_images"
)

g.add_edge(
    "generate_and_place_images",
    END,
)

app = g.compile()