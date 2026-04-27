"""
Streamlit UI for SEC AI Analytics.

Changes vs. the original:
    - insight summarizer now tells the user when it is narrating over a sample
    - the router returns a tier_trace so the UI shows which tiers were tried
    - cache stats are visible in the sidebar for observability
    - connection failures surface with a helpful message, not a silent None
    - unresolved companies (requested but not known to the resolver) warn
      instead of silently dropping
"""

from __future__ import annotations

import traceback
from typing import Any, Dict, Optional

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from analysis_router import run_analysis
from cache import LLM_INTENT_CACHE, QUERY_RESULT_CACHE
from config import INSIGHT_SAMPLE_MAX_ROWS
from db_runner import get_engine
from llm_analyst import generate_insight_summary
from logger import get_logger

log = get_logger(__name__)
load_dotenv()

st.set_page_config(
    page_title="SEC AI Analytics",
    page_icon="📊",
    layout="wide",
)

st.title("📊 SEC AI Analytics")
st.caption(
    "Natural-language analytics over SEC filings. "
    "Deterministic SQL first, LLM fallback last."
)

# --- Session state ----------------------------------------------------------

if "history" not in st.session_state:
    st.session_state.history = []

if "engine" not in st.session_state:
    try:
        st.session_state.engine = get_engine()
        st.session_state.engine_status = "Connected"
    except Exception as exc:  # noqa: BLE001 - surface to UI
        log.error("engine.connect.failed", extra={"error": str(exc)})
        st.session_state.engine = None
        st.session_state.engine_status = f"Connection failed: {exc}"


# --- Helpers ----------------------------------------------------------------

def apply_display_columns(df: pd.DataFrame, display_columns: Optional[Dict[str, str]]) -> pd.DataFrame:
    if df is None or df.empty or not display_columns:
        return df
    valid_map = {
        raw: friendly
        for raw, friendly in display_columns.items()
        if raw in df.columns and isinstance(friendly, str) and friendly.strip()
    }
    if not valid_map:
        return df
    return df.rename(columns=valid_map)


def render_tier_trace(trace: list[dict[str, Any]]) -> None:
    if not trace:
        return
    with st.expander("Routing trace"):
        for entry in trace:
            status = entry.get("status", "?")
            tier = entry.get("tier", "?")
            if status == "ok":
                st.success(f"{tier}: ok")
            else:
                st.warning(
                    f"{tier}: {entry.get('error_type', 'error')} — {entry.get('error', '')}"
                )


def render_result(question: str, result: Dict[str, Any], key_prefix: str = "latest") -> None:
    mode = result.get("mode", "unknown")
    df = result.get("df")
    display_columns = result.get("display_columns")
    insight_focus = result.get("insight_focus")
    unresolved = result.get("unresolved_companies") or []

    st.subheader("Result")
    st.write(f"**Mode:** `{mode}`")

    if result.get("metric"):
        st.write(f"**Metric:** {result['metric']}")
    if result.get("metrics"):
        st.write(f"**Metrics:** {', '.join(result['metrics'])}")

    if unresolved:
        st.warning(
            "These names weren't recognized and were ignored: "
            + ", ".join(unresolved)
        )

    if "intent" in result and result["intent"]:
        with st.expander("Parsed Intent"):
            st.json(result["intent"])

    if display_columns:
        with st.expander("Displayed Columns"):
            st.json(display_columns)

    if insight_focus:
        with st.expander("Insight Focus"):
            st.write(", ".join(insight_focus))

    render_tier_trace(result.get("tier_trace", []))

    if isinstance(df, pd.DataFrame):
        df = apply_display_columns(df, display_columns)

    if isinstance(df, pd.DataFrame) and not df.empty:
        with st.spinner("Generating insight summary..."):
            try:
                summary, was_sampled = generate_insight_summary(
                    df=df,
                    question=question,
                    mode=mode,
                    insight_focus=insight_focus,
                    sample_rows=INSIGHT_SAMPLE_MAX_ROWS,
                )
                st.subheader("💡 Insight Summary")
                if was_sampled:
                    st.info(
                        f"Narration reflects the top {INSIGHT_SAMPLE_MAX_ROWS} rows only "
                        f"(result has {len(df)} rows)."
                    )
                st.write(summary)
            except Exception as exc:  # noqa: BLE001
                st.warning(f"Could not generate insight summary: {exc}")

        st.subheader("Data")
        st.dataframe(df, use_container_width=True, key=f"df_{key_prefix}")

        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download results as CSV",
            data=csv,
            file_name="sec_analysis_results.csv",
            mime="text/csv",
            key=f"dl_csv_{key_prefix}",
        )
    else:
        st.warning("No rows returned.")

    if result.get("sql"):
        with st.expander("Generated SQL"):
            st.code(result["sql"], language="sql")


# --- Sidebar ----------------------------------------------------------------

with st.sidebar:
    st.header("Status")
    st.write(st.session_state.engine_status)

    st.header("Cache")
    q_stats = QUERY_RESULT_CACHE.stats()
    i_stats = LLM_INTENT_CACHE.stats()
    st.write(f"Queries: {q_stats['hits']} hits / {q_stats['misses']} misses")
    st.write(f"Intents: {i_stats['hits']} hits / {i_stats['misses']} misses")

    st.header("Example questions")
    examples = [
        "Top 10 companies by revenue",
        "Bottom 10 companies by revenue growth",
        "Top 10 companies by current ratio",
        "Companies with low debt and high returns",
        "Which companies are financially strong?",
        "Quarterly summary for Apple, Amazon, Meta, Netflix, and Alphabet in 2025",
        "How did Apple and Amazon perform financially in 2025 and what were the key differences?",
    ]
    for q in examples:
        if st.button(q, use_container_width=True):
            st.session_state["selected_question"] = q


# --- Main form --------------------------------------------------------------

default_question = st.session_state.get("selected_question", "")
question = st.text_area(
    "Enter your question",
    value=default_question,
    height=100,
    placeholder="Example: Top 10 companies by revenue",
)

col1, col2 = st.columns([1, 1])
with col1:
    run_clicked = st.button("Run Analysis", type="primary", use_container_width=True)
with col2:
    clear_clicked = st.button("Clear", use_container_width=True)

if clear_clicked:
    st.session_state["selected_question"] = ""
    st.session_state.history = []
    st.rerun()

if run_clicked:
    if st.session_state.engine is None:
        st.error(
            "Snowflake engine is not available. "
            "Check your .env file (see .env.example) and re-run."
        )
    elif not question.strip():
        st.warning("Enter a question first.")
    else:
        with st.spinner("Running analysis..."):
            try:
                result = run_analysis(question.strip(), st.session_state.engine)
                st.session_state.history.insert(
                    0, {"question": question.strip(), "result": result}
                )
            except Exception as exc:  # noqa: BLE001 - surface to UI
                log.error("run_analysis.failed", extra={"error": str(exc)})
                st.error(f"{type(exc).__name__}: {exc}")
                with st.expander("Full traceback"):
                    st.code(traceback.format_exc())

if st.session_state.history:
    latest = st.session_state.history[0]
    st.markdown("---")
    st.write(f"**Question:** {latest['question']}")
    render_result(latest["question"], latest["result"])

    if len(st.session_state.history) > 1:
        st.markdown("---")
        st.subheader("Previous Runs")
        for i, item in enumerate(st.session_state.history[1:], start=2):
            with st.expander(f"{i}. {item['question']}"):
                render_result(item["question"], item["result"], key_prefix=f"hist{i}")