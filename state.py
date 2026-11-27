"""
state.py
========
Defines the shared state for the LangGraph AI Research Assistant workflow.

In LangGraph, the 'State' is a central data structure (typically a TypedDict)
that passes between nodes. Each node reads from this state and returns
updates to it.
"""

from typing import TypedDict, Optional


class ResearchState(TypedDict):
    """
    Shared state object representing the workflow context across all graph nodes.

    Attributes:
        question (str): The original research question submitted by the user.
        analysis (Optional[str]): The preliminary breakdown, intent, and research
                                  guidance identified by the Analyze Question Node.
        answer (Optional[str]): The draft or revised answer produced by the Generate Answer Node.
        feedback (Optional[str]): Detailed constructive critique from the Evaluate Answer Node.
        is_good (bool): Quality evaluation flag. True if the answer meets standards, False otherwise.
        attempts (int): Counter tracking the number of answer generation iterations (Max 2).
    """
    question: str
    analysis: Optional[str]
    answer: Optional[str]
    feedback: Optional[str]
    is_good: bool
    attempts: int
