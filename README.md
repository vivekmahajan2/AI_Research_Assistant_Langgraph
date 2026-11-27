# 🧠 AI Research Assistant Using LangGraph & Groq

A beginner-friendly, production-ready AI Research Assistant powered by **LangGraph**, **LangChain**, **Groq** (Llama 3.3 70B), and **Streamlit**.

This application demonstrates how to build an intelligent, self-correcting agent workflow using state graphs. It analyzes user questions, generates comprehensive research answers, evaluates the output using an automated QA evaluator, and conditionally regenerates improved answers if quality thresholds are not met (up to a safe maximum of 2 attempts).

---

## 📑 Table of Contents

1. [What is LangGraph & Why Use It?](#-what-is-langgraph--why-use-it)
2. [LangGraph Core Concepts](#-langgraph-core-concepts)
3. [Workflow Architecture](#-workflow-architecture)
4. [Project Folder Structure](#-project-folder-structure)
5. [Prerequisites & Technology Stack](#-prerequisites--technology-stack)
6. [Step-by-Step Setup Guide (Windows & VS Code)](#-step-by-step-setup-guide-windows--vs-code)
7. [Configuring Your Groq API Key](#-configuring-your-groq-api-key)
8. [Running the Application](#-running-the-application)
9. [Detailed Code Walkthrough](#-detailed-code-walkthrough)
10. [Example Inputs & Expected Outputs](#-example-inputs--expected-outputs)
11. [Error Handling & Security Best Practices](#-error-handling--security-best-practices)
12. [Troubleshooting Guide](#-troubleshooting-guide)

---

## 💡 What is LangGraph & Why Use It?

### The Problem with Traditional LLM Chains
Traditional LLM chains (like standard LangChain `Chain` or simple sequential pipelines) are **Directed Acyclic Graphs (DAGs)**. They execute strictly in one direction from input to output:

```
Input ───► Prompt ───► LLM ───► Output
```

However, real-world research and reasoning tasks are inherently **iterative and cyclic**:
- An initial draft often misses nuances or lacks depth.
- Human researchers draft $\rightarrow$ critique $\rightarrow$ revise.
- Traditional chains struggle with loops, conditional branching, and persisting mutable state across iterations without messy manual loops.

### The LangGraph Solution
**LangGraph** is an open-source orchestration library designed by LangChain for building cyclic, stateful multi-actor applications with LLMs. 

Key advantages:
1. **Cycles and Loops**: Easily route backwards to repeat steps (e.g., *Generate $\rightarrow$ Evaluate $\rightarrow$ Regenerate*).
2. **Centralized State**: Uses Python's native `TypedDict` or `Pydantic` models as a single source of truth passed across all nodes.
3. **Controllability**: Define explicit conditional gates (`add_conditional_edges`) to prevent infinite loops and control execution flow precisely.
4. **Streaming & Observability**: Stream intermediate node steps in real-time to frontends like Streamlit.

---

## 🧩 LangGraph Core Concepts

Understanding these five concepts is all you need to master LangGraph fundamentals:

| Concept | Explanation | Real-World Analogy |
| :--- | :--- | :--- |
| **State** | A shared schema (such as `TypedDict`) that holds the data for the entire workflow. Each node receives this state and returns updates to it. | A shared project clipboard or notebook passed between team members. |
| **Nodes** | Plain Python functions that perform a specific unit of work (e.g., call an LLM, query an API, transform data). They take the state as input and return updated state fields. | Individual team specialists (e.g., Analyst, Writer, QA Reviewer). |
| **Edges** | Fixed transitions connecting one node directly to the next. | Standard conveyor belt transferring work from Step A to Step B. |
| **Conditional Edges** | Decision routers that inspect the current state and dynamically decide which node to route to next. | A supervisor deciding whether a document is approved or needs revision. |
| **Graph Compilation** | Calling `.compile()` on `StateGraph` to validate connections and produce an executable `Runnable` supporting `.invoke()` and `.stream()`. | Compiling code into a runnable executable program. |

---

## 🏛️ Workflow Architecture

The AI Research Assistant implements the following cyclic state machine:

```
                 ┌─────────────────┐
                 │      START      │
                 └────────┬────────┘
                          │
                          ▼
            ┌───────────────────────────┐
            │   Analyze Question Node   │
            │ (Extracts Intent & Scope) │
            └─────────────┬─────────────┘
                          │
                          ▼
        ┌───────────────────────────────────┐
   ┌───►│       Generate Answer Node        │
   │    │  (Drafts or revises with LLM)     │
   │    └─────────────────┬─────────────────┘
   │                      │
   │                      ▼
   │        ┌───────────────────────────┐
   │        │   Evaluate Answer Node    │
   │        │ (QA: Relevance & Quality) │
   │        └─────────────┬─────────────┘
   │                      │
   │                      ▼
   │             [Conditional Edge]
   │             Is Answer Good OR
   │            Attempts >= 2 Max?
   │                      │
   │           ┌──────────┴──────────┐
   │        NO │                     │ YES
   └───────────┘                     │
                                     ▼
                            ┌─────────────────┐
                            │       END       │
                            └─────────────────┘
```

---

## 📁 Project Folder Structure

```
langgraph-research-assistant/
│
├── app.py              # Streamlit frontend & execution streaming UI
├── graph.py            # LangGraph workflow definition, router, & compilation
├── state.py            # Shared TypedDict state schema definition
├── nodes.py            # Node implementations (Analyze, Generate, Evaluate)
├── requirements.txt    # Project dependencies
├── .env.example        # Template for environment variables
├── .gitignore          # Git exclusion rules (keeps API keys & venv private)
└── README.md           # Complete documentation and setup manual
```

---

## 🛠️ Prerequisites & Technology Stack

- **OS**: Windows 10/11, macOS, or Linux
- **Python**: Version `3.10`, `3.11`, or `3.12`
- **LangGraph**: `>= 0.2.0`
- **LangChain Core & Groq**: `langchain-groq >= 0.2.0`
- **LLM Provider**: [Groq Cloud](https://console.groq.com/) (Free fast inference)
- **Model**: `llama-3.3-70b-versatile` (or `llama-3.1-70b-versatile`)
- **Frontend**: Streamlit `>= 1.35.0`

---

## 💻 Step-by-Step Setup Guide (Windows & VS Code)

Open **PowerShell** or your VS Code integrated terminal (`Ctrl + \``) in your project directory:

### Step 1: Open Terminal in Workspace
```powershell
cd d:\research_agent
```

### Step 2: Create a Python Virtual Environment
Creating a virtual environment ensures project dependencies do not conflict with other Python installations:

```powershell
python -m venv venv
```

### Step 3: Activate the Virtual Environment
On Windows (PowerShell):
```powershell
.\venv\Scripts\Activate.ps1
```

> **Note for Windows PowerShell Users:**
> If you encounter `Execution_Policies` script restriction errors, run this command once to permit local script execution:
> ```powershell
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
> ```
> Then run `.\venv\Scripts\Activate.ps1` again. You will see `(venv)` at the beginning of your prompt.

### Step 4: Upgrade Pip & Install Dependencies
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## 🔑 Configuring Your Groq API Key

Groq provides blazing fast inference for open-weights models like Llama 3.3.

1. Go to [Groq Console](https://console.groq.com/keys) and create a free account.
2. Click **Create API Key**, copy the key (starts with `gsk_...`).
3. Create your `.env` file from the provided template:

```powershell
Copy-Item .env.example .env
```

4. Open `.env` and insert your key:
```ini
GROQ_API_KEY=gsk_your_actual_key_here
GROQ_MODEL=llama-3.3-70b-versatile
```

*(Alternatively, you can also paste your key directly into the Streamlit sidebar at runtime.)*

---

## 🚀 Running the Application

Ensure your virtual environment is active (`(venv)` visible), then run:

```powershell
streamlit run app.py
```

Streamlit will launch local web servers and automatically open your default browser at:
```
http://localhost:8501
```

---

## 🔍 Detailed Code Walkthrough

### 1. `state.py`: The Shared Memory

```python
from typing import TypedDict, Optional

class ResearchState(TypedDict):
    question: str              # User's raw question
    analysis: Optional[str]    # Analysis brief prepared by Analyze Node
    answer: Optional[str]      # Latest generated or revised answer
    feedback: Optional[str]    # Feedback from the QA Evaluator
    is_good: bool              # True if evaluation passed, False otherwise
    attempts: int              # Iteration counter (1, 2)
```
- **Why `TypedDict`?** LangGraph uses Python types to validate state dictionaries at runtime while allowing nodes to update only specific keys without having to overwrite the entire state.

### 2. `nodes.py`: The Specialists

- **`analyze_question(state)`**:
  - Inspects `state["question"]`.
  - Prompts Groq to act as a Senior Analyst, identifying core concepts, user intent, and recommended structure.
  - Returns `{"analysis": ...}`.

- **`generate_answer(state)`**:
  - Checks if `state["feedback"]` exists and `state["attempts"] > 1`.
  - If in revision mode: explicitly tells the LLM to address all critique points from the evaluator.
  - Increments `attempts += 1`.
  - Returns `{"answer": ..., "attempts": ...}`.

- **`evaluate_answer(state)`**:
  - Acts as an unbiased QA auditor.
  - Scores the draft against: *Relevance*, *Clarity*, *Completeness*, and *Correctness*.
  - Uses structured JSON output with Pydantic (`EvaluationSchema`).
  - Returns `{"is_good": bool, "feedback": str}`.

### 3. `graph.py`: The Coordinator & Edges

```python
def decide_next_step(state: ResearchState) -> Literal["end", "generate"]:
    # Guard condition: stop if answer passed OR reached 2 max attempts
    if state.get("is_good", False) or state.get("attempts", 0) >= 2:
        return "end"
    return "generate"
```

- **Graph Assembly**:
```python
workflow = StateGraph(ResearchState)
workflow.add_node("analyze_question", analyze_question)
workflow.add_node("generate_answer", generate_answer)
workflow.add_node("evaluate_answer", evaluate_answer)

workflow.add_edge(START, "analyze_question")
workflow.add_edge("analyze_question", "generate_answer")
workflow.add_edge("generate_answer", "evaluate_answer")

# Dynamic loop back or termination
workflow.add_conditional_edges(
    "evaluate_answer",
    decide_next_step,
    {
        "end": END,
        "generate": "generate_answer"
    }
)
app = workflow.compile()
```

### 4. `app.py`: Real-Time Streaming UI

Uses `app.stream(initial_state)` to display live progress bars as each node executes, giving full visibility into whether the agent completed on attempt 1 or self-corrected on attempt 2.

---

## 🧪 Example Inputs & Expected Outputs

### Test Case 1: Architectural Comparison
**Input:**
> "Explain how LangGraph manages state and cycles compared to traditional DAG workflows, with a clear code example."

**Execution Flow:**
1. `analyze_question`: Identifies key contrast points (DAG vs Cyclic, state persistence).
2. `generate_answer` (Attempt 1): Drafts explanation with code snippets comparing linear pipelines vs state graphs.
3. `evaluate_answer`: Checks technical accuracy, code snippet validity, and clarity.
4. `decide_next_step`: Returns `end` $\rightarrow$ Workflow concludes in 1 attempt.

### Test Case 2: Deep Technical Concept with Feedback Revision
**Input:**
> "What is Vector Database Indexing? Compare HNSW and IVF indexing algorithms with real-world use cases."

**Execution Flow:**
1. `analyze_question`: Outlines vector embeddings, indexing purpose, HNSW graph structures, and IVF Voronoi partitions.
2. `generate_answer` (Attempt 1): Drafts technical summary.
3. `evaluate_answer`: Evaluator notes that real-world memory tradeoffs or build-time nuances need clearer examples $\rightarrow$ `is_good: False`.
4. `decide_next_step`: Routes to `generate_answer` (Attempt 2).
5. `generate_answer` (Attempt 2): Incorporates critique, adds memory vs latency comparison table.
6. `evaluate_answer`: Verifies additions $\rightarrow$ `is_good: True` $\rightarrow$ Terminated at `END`.

---

## 🔒 Error Handling & Security Best Practices

1. **API Key Security**:
   - Keys are loaded strictly via `python-dotenv` or masked password inputs.
   - `.env` is explicitly listed in `.gitignore` to prevent leaking secrets to Git repositories.
2. **Infinite Loop Protection**:
   - `decide_next_step` strictly enforces `attempts >= 2` termination regardless of evaluation outcome.
3. **Structured Fallback Parsing**:
   - In `nodes.py`, if structured JSON output parsing fails due to model variation, a regex/string fallback ensures the graph never crashes unhandled.
4. **Input Validation**:
   - UI validates that questions are non-empty before triggering graph execution.

---

## 🛠️ Troubleshooting Guide

| Problem | Cause | Solution |
| :--- | :--- | :--- |
| `ValueError: GROQ_API_KEY is missing` | `.env` file does not exist or key is empty | Create `.env` from `.env.example` and set `GROQ_API_KEY=gsk_...` or type it into the sidebar. |
| `ImportError: cannot import name 'StateGraph'` | Outdated or incomplete `langgraph` package | Run `pip install --upgrade langgraph langchain-core`. |
| PowerShell script activation error | Windows execution policy restricts scripts | Run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`. |
| RateLimitError (429) from Groq | Free tier token-per-minute limit reached | Wait 60 seconds, or switch model in sidebar to `llama-3.1-8b-instant`. |

---

## 📄 License
This project is open-source and available under the [MIT License](LICENSE).
