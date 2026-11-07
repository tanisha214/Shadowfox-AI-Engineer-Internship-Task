"""LangGraph agentic RAG: rewrite -> retrieve -> rerank -> generate -> grade (-> retry | fallback)."""
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from app.core.config import settings
from app.services import llm
from app.services.index import get_index
from app.services.reranker import rerank

NO_ANSWER = "I cannot find the answer in the provided documents."


class GraphState(TypedDict, total=False):
    query: str
    history: list[dict]
    top_k: int
    rewritten: str
    candidates: list[dict]
    docs: list[dict]
    answer: str
    grounded: bool
    attempts: int


def rewrite_node(state: GraphState) -> dict[str, Any]:
    history = state.get("history") or []
    if not history:
        return {"rewritten": state["query"], "attempts": 0}
    convo = "\n".join(f"{t['role']}: {t['content']}" for t in history[-6:])
    prompt = (f"Conversation:\n{convo}\n\nLatest question: {state['query']}\n\n"
              "Rewrite the latest question as a standalone search query, resolving pronouns and "
              "references. Output only the rewritten query.")
    return {"rewritten": llm.generate(prompt) or state["query"], "attempts": 0}


def retrieve_node(state: GraphState) -> dict[str, Any]:
    k = settings.retrieve_k * (1 + state.get("attempts", 0))  # widen the net on retry
    return {"candidates": get_index().search(state["rewritten"], k)}


def rerank_node(state: GraphState) -> dict[str, Any]:
    return {"docs": rerank(state["rewritten"], state.get("candidates", []), state["top_k"])}


def generate_node(state: GraphState) -> dict[str, Any]:
    context = "\n\n".join(f"[{i}] ({d['source']}) {d['content']}" for i, d in enumerate(state["docs"], 1))
    prompt = (f"Context:\n{context}\n\nQuestion: {state['query']}\n\n"
              "Instructions: Answer strictly using the provided context and cite sources inline like [1]. "
              f"If the answer is not in the context, say exactly: \"{NO_ANSWER}\" Do not speculate.")
    return {"answer": llm.generate(prompt)}


def grade_node(state: GraphState) -> dict[str, Any]:
    attempts = state.get("attempts", 0) + 1
    if state["answer"].startswith(NO_ANSWER[:30]):
        return {"grounded": True, "attempts": attempts}  # an honest refusal is not a hallucination
    context = "\n\n".join(d["content"] for d in state["docs"])
    prompt = (f"Context:\n{context}\n\nAnswer:\n{state['answer']}\n\n"
              "Is every claim in the answer supported by the context? Reply with only 'yes' or 'no'.")
    verdict = llm.generate(prompt, temperature=0.0).lower()
    return {"grounded": verdict.startswith("yes"), "attempts": attempts}


def fallback_node(state: GraphState) -> dict[str, Any]:
    if not state.get("docs"):
        msg = NO_ANSWER + " Try uploading a relevant document or rephrasing your question."
    else:
        msg = ("I couldn't produce an answer I can fully verify against your documents. "
               "Could you rephrase or be more specific? The closest passages are listed below.")
    return {"answer": msg, "grounded": False}


def route_after_rerank(state: GraphState) -> str:
    return "generate" if state.get("docs") else "fallback"


def route_after_grade(state: GraphState) -> str:
    if state.get("grounded"):
        return END
    return "retrieve" if state["attempts"] <= settings.max_retries else "fallback"


def build_graph():
    g = StateGraph(GraphState)
    for name, fn in [("rewrite", rewrite_node), ("retrieve", retrieve_node), ("rerank", rerank_node),
                     ("generate", generate_node), ("grade", grade_node), ("fallback", fallback_node)]:
        g.add_node(name, fn)
    g.add_edge(START, "rewrite")
    g.add_edge("rewrite", "retrieve")
    g.add_edge("retrieve", "rerank")
    g.add_conditional_edges("rerank", route_after_rerank, {"generate": "generate", "fallback": "fallback"})
    g.add_edge("generate", "grade")
    g.add_conditional_edges("grade", route_after_grade,
                            {END: END, "retrieve": "retrieve", "fallback": "fallback"})
    g.add_edge("fallback", END)
    return g.compile()


rag_graph = build_graph()
