"""
Multi-agent orchestrator using LangGraph.

Coordinates corpus building, model training, and evaluation agents.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, TypedDict

from src.core.logger import get_logger

log = get_logger(__name__)


class OrchestratorState(TypedDict, total=False):
    """State shared across agent nodes."""
    task: str
    stage: str
    config: Dict[str, Any]
    results: Dict[str, Any]
    errors: List[str]
    completed_stages: List[str]


def route_task(state: OrchestratorState) -> str:
    """Route to the appropriate agent based on current stage."""
    stage = state.get("stage", "corpus")
    if stage == "corpus":
        return "corpus_agent"
    elif stage == "training":
        return "training_agent"
    elif stage == "evaluation":
        return "eval_agent"
    return "done"


def build_orchestrator_graph():
    """Build the multi-agent orchestrator graph."""
    from src.core.agent_base import build_state_graph
    from agents.corpus_agent import run_corpus_pipeline
    from agents.training_agent import run_training_pipeline
    from agents.eval_agent import run_evaluation_pipeline

    def advance_stage(state: OrchestratorState) -> OrchestratorState:
        completed = state.get("completed_stages", [])
        current = state.get("stage", "corpus")
        completed.append(current)

        if current == "corpus":
            state["stage"] = "training"
        elif current == "training":
            state["stage"] = "evaluation"
        else:
            state["stage"] = "done"

        state["completed_stages"] = completed
        return state

    nodes = {
        "corpus_agent": run_corpus_pipeline,
        "training_agent": run_training_pipeline,
        "eval_agent": run_evaluation_pipeline,
        "advance": advance_stage,
    }

    edges = [
        ("corpus_agent", "advance"),
        ("training_agent", "advance"),
        ("eval_agent", "advance"),
        ("advance", route_task, {
            "corpus_agent": "corpus_agent",
            "training_agent": "training_agent",
            "eval_agent": "eval_agent",
            "done": "END",
        }),
    ]

    return build_state_graph(nodes, edges, "corpus_agent", OrchestratorState)
