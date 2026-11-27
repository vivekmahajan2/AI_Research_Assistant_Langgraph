"""
graph.py
========
Constructs, configures, and compiles the LangGraph workflow.

Architecture:
    START
      │
      ▼
    Analyze Question Node
      │
      ▼
    Generate Answer Node  ◄──────┐
      │                          │
      ▼                          │ (If is_good == False
    Evaluate Answer Node         │  and attempts < 2)
      │                          │
      ▼                          │
    [Is Answer Good?] ─── NO ────┘
      │
     YES (or attempts >= 2)
      │
      ▼
     END
"""

from typing import Literal
from langgraph.graph import StateGraph, START, END
from langgraph.graph.state import CompiledStateGraph

from state import ResearchState
from nodes import analyze_question, generate_answer, evaluate_answer

# Maximum number of generation attempts allowed before forcing termination
MAX_ATTEMPTS = 2


def decide_next_step(state: ResearchState) -> Literal["end", "generate"]:
    """
    Conditional routing function (Conditional Edge).

    Evaluates whether the graph should terminate (END) or cycle back to the
    'generate_answer' node for revision.

    Rules:
        1. If state["is_good"] is True -> route to "end".
        2. If state["attempts"] >= MAX_ATTEMPTS -> route to "end" (prevents infinite loop).
        3. If state["is_good"] is False and attempts < MAX_ATTEMPTS -> route to "generate".

    Args:
        state (ResearchState): Current shared state from the evaluator node.

    Returns:
        Literal["end", "generate"]: Target node key or termination signal.
    """
    is_good = state.get("is_good", False)
    attempts = state.get("attempts", 0)

    # If the answer is verified as high-quality, or we hit our retry cap, terminate
    if is_good or attempts >= MAX_ATTEMPTS:
        return "end"

    # Otherwise, loop back to regenerate an improved answer
    return "generate"


def build_research_graph() -> CompiledStateGraph:
    """
    Assembles and compiles the StateGraph for the AI Research Assistant.

    Steps:
        1. Initialize StateGraph with the ResearchState TypedDict schema.
        2. Register nodes (analyze_question, generate_answer, evaluate_answer).
        3. Define linear sequence: START -> analyze_question -> generate_answer -> evaluate_answer.
        4. Attach conditional routing from evaluate_answer:
           - "end" -> END
           - "generate" -> generate_answer
        5. Compile the graph to produce an executable runnable.

    Returns:
        CompiledStateGraph: Executable LangGraph application.
    """
    workflow = StateGraph(ResearchState)

    # 1. Register Nodes
    workflow.add_node("analyze_question", analyze_question)
    workflow.add_node("generate_answer", generate_answer)
    workflow.add_node("evaluate_answer", evaluate_answer)

    # 2. Add Fixed Edges
    workflow.add_edge(START, "analyze_question")
    workflow.add_edge("analyze_question", "generate_answer")
    workflow.add_edge("generate_answer", "evaluate_answer")

    # 3. Add Conditional Edge for Self-Correction Feedback Loop
    workflow.add_conditional_edges(
        "evaluate_answer",
        decide_next_step,
        {
            "end": END,
            "generate": "generate_answer"
        }
    )

    # 4. Compile into a runnable graph
    compiled_app = workflow.compile()
    return compiled_app


# Pre-built graph instance ready for import
research_app = build_research_graph()
