"""
nodes.py
========
Defines the functional node handlers for the LangGraph workflow.

Each node in LangGraph is a Python callable (function) that accepts the current
shared state as input and returns a dictionary with state updates.
"""

import os
import json
from typing import Dict, Any, Optional
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from state import ResearchState

# Load environment variables from .env file
load_dotenv()


def get_llm(temperature: float = 0.2, model_name: Optional[str] = None) -> ChatGroq:
    """
    Instantiates and returns a ChatGroq LLM instance.

    Args:
        temperature (float): Sampling temperature for generation randomness.
        model_name (Optional[str]): Name of the Groq model to use.

    Returns:
        ChatGroq: Configured LangChain ChatGroq model wrapper.

    Raises:
        ValueError: If GROQ_API_KEY is not set in environment or arguments.
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key or api_key.strip() == "" or "your_groq_api_key_here" in api_key:
        raise ValueError(
            "GROQ_API_KEY is missing or invalid. Please set your GROQ_API_KEY in the .env "
            "file or through the Streamlit sidebar."
        )

    selected_model = model_name or os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    return ChatGroq(
        api_key=api_key,
        model=selected_model,
        temperature=temperature,
        max_retries=2,
    )


# ---------------------------------------------------------------------------
# Node 1: Analyze Question Node
# ---------------------------------------------------------------------------
def analyze_question(state: ResearchState) -> Dict[str, Any]:
    """
    Analyzes the user's research query to determine core topic, intent, and structure.

    Args:
        state (ResearchState): Current graph state containing the user query.

    Returns:
        Dict[str, Any]: State update containing the 'analysis' string.
    """
    question = state.get("question", "").strip()
    if not question:
        return {
            "analysis": "No valid question provided to analyze.",
            "feedback": "Question was empty.",
            "is_good": False
        }

    llm = get_llm(temperature=0.1)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a Senior Research Analyst. Your job is to dissect user questions "
            "and prepare a focused research brief for an expert writer.\n\n"
            "Analyze the question and output a concise breakdown including:\n"
            "1. Primary Topic & Domain\n"
            "2. User Intent (e.g., conceptual understanding, comparison, implementation guide)\n"
            "3. Key Aspects to Address (core concepts, nuances, practical examples needed)\n"
            "4. Recommended Output Format (bulleted takeaways, code snippets, or step-by-step breakdown)"
        ),
        ("human", "User Question: {question}")
    ])

    chain = prompt | llm | StrOutputParser()
    analysis_result = chain.invoke({"question": question})

    return {"analysis": analysis_result}


# ---------------------------------------------------------------------------
# Node 2: Generate Answer Node
# ---------------------------------------------------------------------------
def generate_answer(state: ResearchState) -> Dict[str, Any]:
    """
    Generates a detailed, comprehensive answer to the user query based on the analysis.
    If previous feedback exists (iteration 2), addresses all critique points to improve the answer.

    Args:
        state (ResearchState): Current graph state.

    Returns:
        Dict[str, Any]: State update containing the 'answer' and updated 'attempts' count.
    """
    question = state.get("question", "")
    analysis = state.get("analysis", "")
    feedback = state.get("feedback", "")
    current_attempts = state.get("attempts", 0) + 1

    llm = get_llm(temperature=0.3)

    if feedback and current_attempts > 1:
        # Revision mode: Incorporate evaluator feedback
        system_instructions = (
            "You are an expert technical researcher and educator. You previously drafted "
            "an answer that required improvement based on evaluation feedback.\n\n"
            "Carefully review the previous feedback and regenerate a significantly improved, "
            "rigorous, and complete answer that fully addresses all critique items.\n"
            "- Ensure clear headings, clear technical explanations, and realistic examples.\n"
            "- Fix any inaccuracies, omissions, or ambiguity pointed out in the feedback."
        )
        human_template = (
            "Original Question:\n{question}\n\n"
            "Research Brief:\n{analysis}\n\n"
            "Previous Draft Feedback / Critique:\n{feedback}\n\n"
            "Please generate the improved revised answer now."
        )
        prompt_inputs = {
            "question": question,
            "analysis": analysis,
            "feedback": feedback
        }
    else:
        # Initial draft mode
        system_instructions = (
            "You are an expert technical researcher and educator. Based on the provided "
            "question and research brief, generate an exceptionally clear, comprehensive, "
            "and well-structured answer.\n\n"
            "Guidelines:\n"
            "- Use clean Markdown with structured headings and bullet points.\n"
            "- Provide accurate technical definitions and conceptual depth.\n"
            "- Include concrete examples, scenarios, or code snippets where applicable.\n"
            "- Conclude with a summary of key takeaways."
        )
        human_template = (
            "Original Question:\n{question}\n\n"
            "Research Brief:\n{analysis}\n\n"
            "Please provide your complete, detailed answer."
        )
        prompt_inputs = {
            "question": question,
            "analysis": analysis
        }

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_instructions),
        ("human", human_template)
    ])

    chain = prompt | llm | StrOutputParser()
    answer_result = chain.invoke(prompt_inputs)

    return {
        "answer": answer_result,
        "attempts": current_attempts
    }


# ---------------------------------------------------------------------------
# Node 3: Evaluate Answer Node
# ---------------------------------------------------------------------------
class EvaluationSchema(BaseModel):
    """Schema for structured evaluation response."""
    is_good: bool = Field(
        description="True if the answer satisfies relevance, clarity, completeness, and correctness. False if it has major gaps or needs revision."
    )
    feedback: str = Field(
        description="Specific, actionable feedback detailing strengths and exact improvements needed if is_good is False."
    )


def evaluate_answer(state: ResearchState) -> Dict[str, Any]:
    """
    Evaluates the generated answer against standard quality metrics:
    Relevance, Clarity, Completeness, and Correctness.

    Args:
        state (ResearchState): Current graph state containing the answer to evaluate.

    Returns:
        Dict[str, Any]: State update containing 'is_good' (bool) and 'feedback' (str).
    """
    question = state.get("question", "")
    answer = state.get("answer", "")
    attempts = state.get("attempts", 1)

    llm = get_llm(temperature=0.0)

    # Use structured output with fallback
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a rigorous Quality Assurance Evaluator for technical research answers.\n"
            "Evaluate the provided answer against the user's original question across 4 metrics:\n"
            "1. Relevance: Does it directly and thoroughly answer the user's prompt?\n"
            "2. Clarity: Is it well-organized, readable, with clear headings and formatting?\n"
            "3. Completeness: Does it provide sufficient depth and real-world examples?\n"
            "4. Correctness: Are facts, terminology, and logic accurate?\n\n"
            "Evaluation Rules:\n"
            "- If the answer is already comprehensive, high quality, and accurate, set is_good=True.\n"
            "- If the answer is lacking depth, has vague explanations, or misses key context, set is_good=False.\n"
            "- Always provide concise, actionable feedback highlighting strengths and any needed improvements.\n\n"
            "Respond ONLY with a valid JSON object matching this schema:\n"
            "{{\n"
            '  "is_good": true,\n'
            '  "feedback": "Detailed critique explanation"\n'
            "}}"
        ),
        (
            "human",
            "Question:\n{question}\n\nGenerated Answer (Attempt {attempts}):\n{answer}\n\nReturn the JSON evaluation."
        )
    ])

    prompt_inputs = {
        "question": question,
        "attempts": attempts,
        "answer": answer
    }

    try:
        # Attempt structured output using LangChain's with_structured_output
        structured_llm = llm.with_structured_output(EvaluationSchema)
        eval_result: EvaluationSchema = (prompt | structured_llm).invoke(prompt_inputs)
        return {
            "is_good": eval_result.is_good,
            "feedback": eval_result.feedback
        }
    except Exception:
        # Fallback to standard text generation + JSON parser
        chain = prompt | llm | StrOutputParser()
        raw_output = chain.invoke(prompt_inputs)
        try:
            cleaned = raw_output.strip()
            if "```json" in cleaned:
                cleaned = cleaned.split("```json")[1].split("```")[0].strip()
            elif "```" in cleaned:
                cleaned = cleaned.split("```")[1].split("```")[0].strip()
            parsed = json.loads(cleaned)
            return {
                "is_good": bool(parsed.get("is_good", True)),
                "feedback": str(parsed.get("feedback", "Answer meets acceptable quality standards."))
            }
        except Exception:
            # Safe default fallback if model returns unstructured text
            is_acceptable = "pass" in raw_output.lower() or "good" in raw_output.lower()
            return {
                "is_good": is_acceptable,
                "feedback": raw_output[:300]
            }
