"""
app.py
======
Streamlit Interactive Dashboard for the LangGraph AI Research Assistant.

Provides an intuitive UI to:
1. Submit research queries.
2. Observe real-time execution across the LangGraph state machine.
3. Review question analysis, generation attempts, and evaluator critiques.
4. Inspect the underlying LangGraph shared state for educational insights.
"""

import os
import streamlit as st
from dotenv import load_dotenv

# Ensure environment variables are loaded
load_dotenv()

# Streamlit Page Configuration
st.set_page_config(
    page_title="AI Research Assistant | LangGraph & Groq",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for polished typography, badges, and card styling
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #F8FAFC;
        border-radius: 8px;
        padding: 16px;
        border: 1px solid #E2E8F0;
        margin-bottom: 12px;
    }
    .status-badge {
        display: inline-block;
        padding: 4px 12px;
        font-size: 0.85rem;
        font-weight: 600;
        border-radius: 9999px;
    }
    .badge-success {
        background-color: #DEF7EC;
        color: #03543F;
        border: 1px solid #84E1BC;
    }
    .badge-warning {
        background-color: #FEF08A;
        color: #713F12;
        border: 1px solid #FDE047;
    }
    .step-box {
        border-left: 4px solid #3B82F6;
        padding-left: 12px;
        margin-bottom: 8px;
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Sidebar Configuration & Diagnostics
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # Check for existing env key
    default_env_key = os.getenv("GROQ_API_KEY", "")
    has_env_key = bool(default_env_key and "your_groq_api_key_here" not in default_env_key)

    api_key_input = st.text_input(
        "Groq API Key",
        value=default_env_key if has_env_key else "",
        type="password",
        help="Enter your Groq API key. Get one for free at https://console.groq.com/keys",
        placeholder="gsk_..."
    )

    if api_key_input:
        os.environ["GROQ_API_KEY"] = api_key_input.strip()

    model_options = [
        "openai/gpt-oss-120b",
        "qwen/qwen3.8-27b",
        "openai/gpt-oss-20b",
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant"
    ]
    current_default_model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    default_index = model_options.index(current_default_model) if current_default_model in model_options else 0

    selected_model = st.selectbox(
        "Groq Model",
        options=model_options,
        index=default_index,
        help="Select the Groq-hosted LLM to power the agent."
    )
    os.environ["GROQ_MODEL"] = selected_model

    st.markdown("---")
    st.markdown("### 🔄 LangGraph Flow")
    st.markdown("""
    1. **Analyze Question**: Extracts intent and structure.
    2. **Generate Answer**: LLM writes comprehensive response.
    3. **Evaluate Answer**: QA checks clarity & completeness.
    4. **Loop / Terminate**:
       - ✅ Passed $\\rightarrow$ **END**
       - ❌ Needs work $\\rightarrow$ **Regenerate** (Max 2 Attempts)
    """)

    st.markdown("---")
    st.caption("Powered by **LangGraph**, **LangChain**, and **Groq**.")


# ---------------------------------------------------------------------------
# Main Application Header
# ---------------------------------------------------------------------------
st.markdown('<div class="main-title">🧠 AI Research Assistant</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">'
    'An intelligent self-correcting research agent powered by <b>LangGraph</b> state machines '
    'and ultra-fast <b>Groq</b> Llama 3 models.'
    '</div>',
    unsafe_allow_html=True
)

# Initialize Session State
if "history" not in st.session_state:
    st.session_state.history = None
if "input_question" not in st.session_state:
    st.session_state.input_question = ""


# Preset Sample Questions for Quick Testing
st.write("##### 💡 Try an Example Question:")
col_ex1, col_ex2, col_ex3 = st.columns(3)

def set_question(q: str):
    st.session_state.input_question = q

with col_ex1:
    if st.button("📌 How LangGraph handles cycles", use_container_width=True):
        set_question("Explain how LangGraph manages state and cycles compared to traditional DAG workflows, with a clear code example.")

with col_ex2:
    if st.button("⚡ Async vs Sync in Python", use_container_width=True):
        set_question("Explain the difference between synchronous and asynchronous programming in Python with practical code examples.")

with col_ex3:
    if st.button("🔍 Vector Database Indexing", use_container_width=True):
        set_question("What is Vector Database Indexing? Compare HNSW and IVF indexing algorithms with real-world use cases.")


# Input Text Area
question = st.text_area(
    "Enter your research question:",
    value=st.session_state.input_question,
    height=120,
    placeholder="e.g., Explain the architecture of Transformer neural networks and why self-attention is effective...",
    help="Be as specific or open-ended as you like."
)

col_btn1, col_btn2 = st.columns([1, 5])
with col_btn1:
    generate_btn = st.button("🚀 Generate Answer", type="primary", use_container_width=True)
with col_btn2:
    if st.button("🗑️ Clear / Reset", use_container_width=False):
        st.session_state.history = None
        st.session_state.input_question = ""
        st.rerun()


# ---------------------------------------------------------------------------
# Graph Execution Logic
# ---------------------------------------------------------------------------
if generate_btn:
    # 1. Validation Checks
    current_key = os.getenv("GROQ_API_KEY", "").strip()
    if not current_key or "your_groq_api_key_here" in current_key:
        st.error("⚠️ **Missing Groq API Key!** Please provide your Groq API key in the sidebar or set `GROQ_API_KEY` in your `.env` file.")
        st.stop()

    if not question.strip():
        st.warning("⚠️ Please enter a question before clicking Generate Answer.")
        st.stop()

    # Import graph builder dynamically
    try:
        from graph import build_research_graph
        app = build_research_graph()
    except Exception as import_err:
        st.error(f"Failed to build LangGraph workflow: {str(import_err)}")
        st.stop()

    # Initial State
    initial_state = {
        "question": question.strip(),
        "analysis": None,
        "answer": None,
        "feedback": None,
        "is_good": False,
        "attempts": 0
    }

    # Visual Workflow Status Container
    status_container = st.status("🚀 Initializing LangGraph Workflow...", expanded=True)
    step_log = []

    try:
        final_state = dict(initial_state)

        # Stream graph nodes execution
        for event in app.stream(initial_state):
            for node_name, node_output in event.items():
                final_state.update(node_output)

                if node_name == "analyze_question":
                    status_container.write("📋 **Analyze Question Node**: Extracted core intent and research outline.")
                    step_log.append("Analyze Question")

                elif node_name == "generate_answer":
                    current_attempt = final_state.get("attempts", 1)
                    if current_attempt == 1:
                        status_container.write(f"✍️ **Generate Answer Node (Attempt 1)**: Drafted initial comprehensive response.")
                    else:
                        status_container.write(f"🔄 **Generate Answer Node (Attempt {current_attempt})**: Revised answer using evaluation critique.")
                    step_log.append(f"Generate Answer (Attempt {current_attempt})")

                elif node_name == "evaluate_answer":
                    is_good = final_state.get("is_good", False)
                    attempt = final_state.get("attempts", 1)
                    if is_good:
                        status_container.write(f"✅ **Evaluate Answer Node**: Answer met quality benchmarks on Attempt {attempt}.")
                    else:
                        status_container.write(f"⚠️ **Evaluate Answer Node**: Evaluator requested improvements on Attempt {attempt}.")
                    step_log.append(f"Evaluate Answer ({'Passed' if is_good else 'Critiqued'})")

        status_container.update(label="🎉 LangGraph Workflow Completed!", state="complete", expanded=False)
        st.session_state.history = final_state

    except Exception as e:
        status_container.update(label="❌ Execution Error", state="error", expanded=True)
        st.error(f"**An error occurred during workflow execution:** {str(e)}")
        st.info("💡 **Tip:** Verify that your Groq API key is valid and you have not exceeded your Groq rate limits.")
        st.stop()


# ---------------------------------------------------------------------------
# Output Display
# ---------------------------------------------------------------------------
if st.session_state.history:
    state_data = st.session_state.history
    attempts_count = state_data.get("attempts", 1)
    is_good = state_data.get("is_good", False)

    st.markdown("---")
    st.subheader("📊 Research Results")

    # Metrics row
    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric("Total Generation Attempts", f"{attempts_count} / 2")
    with m2:
        status_label = "Passed Quality Evaluation" if is_good else "Max Attempts Reached"
        st.metric("Final Verification Status", "✅ Verified" if is_good else "⚠️ Best Effort")
    with m3:
        st.metric("Engine", os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"))

    # Tabs for structured viewing
    tab_answer, tab_feedback, tab_analysis, tab_state = st.tabs([
        "📄 Generated Answer",
        "🎯 Evaluation Feedback",
        "🔍 Question Analysis",
        "⚙️ LangGraph State"
    ])

    with tab_answer:
        st.markdown(state_data.get("answer", "No answer generated."))

    with tab_feedback:
        st.write("### Quality Assurance Assessment")
        if is_good:
            st.markdown(
                '<span class="status-badge badge-success">✓ Quality Passed</span>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                '<span class="status-badge badge-warning">! Improvements Recommended</span>',
                unsafe_allow_html=True
            )
        st.write("")
        st.info(state_data.get("feedback", "No feedback provided."))

    with tab_analysis:
        st.write("### Research Brief & Intent Analysis")
        st.markdown(state_data.get("analysis", "No analysis performed."))

    with tab_state:
        st.write("### Shared State Inspection (`TypedDict`)")
        st.caption("This represents the exact data structure transferred between LangGraph nodes:")
        st.json(state_data)
