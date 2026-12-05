"""LangGraph Cyclic State Machine for RBI Regulatory Compliance Engine."""

import logging
import os
from typing import Any, Dict, List, Literal, Optional, Tuple

from langgraph.graph import END, START, StateGraph

from src.agent.nodes import (
    fallback_node,
    generator_node,
    grader_node,
    out_of_scope_node,
    retrieve_node,
    rewriter_node,
    router_node,
)
from src.agent.state import AgentState
from src.config import settings

logger = logging.getLogger(__name__)

_LANGFUSE_CLIENT_CACHE: Dict[Tuple[str, str], Any] = {}
_PLACEHOLDER_PREFIXES = ("pk-lf-your", "sk-lf-your", "your_", "placeholder")


def _is_usable_key(value: Optional[str]) -> bool:
    if not value:
        return False
    cleaned = value.strip()
    if not cleaned or cleaned in {"pk-lf-...", "sk-lf-..."}:
        return False
    lowered = cleaned.lower()
    return not any(lowered.startswith(prefix) for prefix in _PLACEHOLDER_PREFIXES)


def _resolve_langfuse_credentials() -> Optional[Tuple[str, str, str]]:
    """Return (public_key, secret_key, host) when usable Langfuse keys are configured."""
    pub = os.getenv("LANGFUSE_PUBLIC_KEY") or settings.LANGFUSE_PUBLIC_KEY
    env_sec = os.getenv("LANGFUSE_SECRET_KEY")
    cfg_sec = settings.LANGFUSE_SECRET_KEY.get_secret_value() if settings.LANGFUSE_SECRET_KEY else None
    sec = env_sec or cfg_sec
    host = (os.getenv("LANGFUSE_HOST") or settings.LANGFUSE_HOST or "https://cloud.langfuse.com").strip()
    if _is_usable_key(pub) and _is_usable_key(sec):
        return pub.strip(), sec.strip(), host
    return None


def is_langfuse_configured() -> bool:
    """Return True when valid Langfuse observability credentials are available."""
    return _resolve_langfuse_credentials() is not None


def get_langfuse_callbacks() -> List[Any]:
    """Build LangChain/LangGraph Langfuse CallbackHandler instances when configured."""
    creds = _resolve_langfuse_credentials()
    if not creds:
        return []
    pub, sec, host = creds
    try:
        from langfuse import Langfuse
        from langfuse.langchain import CallbackHandler

        cache_key = (pub, host)
        if cache_key not in _LANGFUSE_CLIENT_CACHE:
            _LANGFUSE_CLIENT_CACHE[cache_key] = Langfuse(
                public_key=pub,
                secret_key=sec,
                host=host,
                tracing_enabled=True,
            )
        return [CallbackHandler(public_key=pub)]
    except Exception as exc:
        logger.warning("Langfuse CallbackHandler unavailable: %s", exc)
        return []


def build_langfuse_run_config(
    tags: Optional[List[str]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build LangGraph RunnableConfig with Langfuse callbacks when observability is active."""
    callbacks = get_langfuse_callbacks()
    if not callbacks:
        return {}
    config: Dict[str, Any] = {"callbacks": callbacks}
    if tags:
        config["tags"] = tags
    if metadata:
        config["metadata"] = {k: v for k, v in metadata.items() if v is not None}
    return config


def flush_langfuse() -> None:
    """Flush buffered Langfuse spans without failing request/shutdown paths."""
    for client in list(_LANGFUSE_CLIENT_CACHE.values()):
        try:
            client.flush()
        except Exception as exc:
            logger.debug("Langfuse flush skipped: %s", exc)


def route_by_intent(state: AgentState) -> Literal["out_of_scope_node", "retrieve_node"]:
    """Conditional edge routing based on classified intent."""
    query_type = state.get("query_type", "compliance_qa")
    if query_type == "out_of_scope":
        return "out_of_scope_node"
    return "retrieve_node"


def decide_to_generate_or_rewrite(
    state: AgentState,
) -> Literal["generator_node", "rewriter_node", "fallback_node"]:
    """
    Conditional edge deciding between answer synthesis, acronym query rewrite,
    or terminating via fallback when retries exceed the limit.
    """
    graded_parents = state.get("graded_parents", [])
    retry_count = state.get("retry_count", 0)

    if len(graded_parents) > 0:
        return "generator_node"

    # Self-correction loop: max 2 retry attempts
    if retry_count < 2:
        return "rewriter_node"

    return "fallback_node"


def build_compliance_graph() -> StateGraph:
    """Construct and assemble the compiled LangGraph compliance workflow."""
    workflow = StateGraph(AgentState)

    # Add all agent nodes
    workflow.add_node("router_node", router_node)
    workflow.add_node("out_of_scope_node", out_of_scope_node)
    workflow.add_node("retrieve_node", retrieve_node)
    workflow.add_node("grader_node", grader_node)
    workflow.add_node("rewriter_node", rewriter_node)
    workflow.add_node("generator_node", generator_node)
    workflow.add_node("fallback_node", fallback_node)

    # Wire edges
    workflow.add_edge(START, "router_node")

    workflow.add_conditional_edges(
        "router_node",
        route_by_intent,
        {
            "out_of_scope_node": "out_of_scope_node",
            "retrieve_node": "retrieve_node",
        },
    )

    workflow.add_edge("out_of_scope_node", END)
    workflow.add_edge("retrieve_node", "grader_node")

    workflow.add_conditional_edges(
        "grader_node",
        decide_to_generate_or_rewrite,
        {
            "generator_node": "generator_node",
            "rewriter_node": "rewriter_node",
            "fallback_node": "fallback_node",
        },
    )

    # Cyclic feedback loop
    workflow.add_edge("rewriter_node", "retrieve_node")
    workflow.add_edge("generator_node", END)
    workflow.add_edge("fallback_node", END)

    return workflow.compile()


# Compiled singleton instance
compliance_agent = build_compliance_graph()
