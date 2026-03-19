"""Streamlit dashboard for Vāk-Parīkṣā evaluation results.

Run with: streamlit run dashboard.py
"""

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.domain_accuracy import analyze_code_switch_errors, analyze_domain_accuracy
from src.tts_roundtrip import EvaluationResults

st.set_page_config(page_title="Vāk-Parīkṣā Dashboard", layout="wide")

st.title("Vāk-Parīkṣā (वाक् परीक्षा)")
st.markdown("**Indian Code-Switching Voice AI Evaluation**")


@st.cache_data
def load_results(path: str) -> EvaluationResults:
    return EvaluationResults.from_json(Path(path))


# Find available results files
results_dir = Path("results")
result_files = sorted(results_dir.glob("results_*.json")) if results_dir.exists() else []

if not result_files:
    st.warning("No evaluation results found. Run `python evaluate.py` first.")
    st.stop()

# Select results file
selected_file = st.sidebar.selectbox(
    "Results file",
    result_files,
    format_func=lambda p: p.stem,
)

results = load_results(str(selected_file))
analysis = analyze_domain_accuracy(results)
cs_analysis = analyze_code_switch_errors(results)

# Overview metrics
st.header("Overview")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Cases", analysis.overall.num_cases)
col2.metric("Overall WER", f"{analysis.overall.mean_wer:.1%}")
col3.metric("Domain Term WER", f"{analysis.overall.mean_domain_term_wer:.1%}")
col4.metric("Term Survival Rate", f"{analysis.overall.domain_term_survival_rate:.1%}")

# WER by domain bar chart
st.header("WER by Domain")
domain_data = []
for name in ["general", "legal", "healthcare"]:
    stats = analysis.by_domain.get(name)
    if stats:
        domain_data.append({"Domain": name.title(), "Mean WER": stats.mean_wer})

if domain_data:
    df_domain = pd.DataFrame(domain_data)
    fig_wer = px.bar(
        df_domain,
        x="Domain",
        y="Mean WER",
        color="Domain",
        title="Mean Word Error Rate by Domain",
        color_discrete_sequence=["#636EFA", "#EF553B", "#00CC96"],
    )
    fig_wer.update_layout(yaxis_tickformat=".0%", showlegend=False)
    st.plotly_chart(fig_wer, use_container_width=True)

# Domain term accuracy
st.header("Domain Term Accuracy")
term_data = []
for name in ["general", "legal", "healthcare"]:
    stats = analysis.by_domain.get(name)
    if stats:
        term_data.append({
            "Domain": name.title(),
            "Survival Rate": stats.domain_term_survival_rate,
            "Survived": stats.total_survived,
            "Missed": stats.total_missed,
        })

if term_data:
    df_terms = pd.DataFrame(term_data)
    fig_terms = px.bar(
        df_terms,
        x="Domain",
        y="Survival Rate",
        color="Domain",
        title="Domain Term Survival Rate",
        color_discrete_sequence=["#636EFA", "#EF553B", "#00CC96"],
    )
    fig_terms.update_layout(yaxis_tickformat=".0%", showlegend=False)
    st.plotly_chart(fig_terms, use_container_width=True)

# Most failed terms table
st.header("Most Failed Terms")
col_legal, col_health = st.columns(2)

with col_legal:
    st.subheader("Legal")
    legal_stats = analysis.by_domain.get("legal")
    if legal_stats and legal_stats.most_missed_terms:
        df_legal = pd.DataFrame(legal_stats.most_missed_terms, columns=["Term", "Failures"])
        st.dataframe(df_legal, use_container_width=True, hide_index=True)

with col_health:
    st.subheader("Healthcare")
    health_stats = analysis.by_domain.get("healthcare")
    if health_stats and health_stats.most_missed_terms:
        df_health = pd.DataFrame(health_stats.most_missed_terms, columns=["Term", "Failures"])
        st.dataframe(df_health, use_container_width=True, hide_index=True)

# Code-switch density vs WER scatter
st.header("Code-Switch Density vs WER")
scatter_data = []
for r in results.results:
    scatter_data.append({
        "Test ID": r.test_id,
        "Domain": r.domain.title(),
        "WER": r.wer,
        "Code-Switch Density": r.code_switch_density,
        "Difficulty": r.difficulty,
    })

if scatter_data:
    df_scatter = pd.DataFrame(scatter_data)
    fig_scatter = px.scatter(
        df_scatter,
        x="Code-Switch Density",
        y="WER",
        color="Domain",
        hover_data=["Test ID", "Difficulty"],
        title="WER vs Code-Switch Density",
        color_discrete_sequence=["#636EFA", "#EF553B", "#00CC96"],
    )
    fig_scatter.update_layout(yaxis_tickformat=".0%")
    st.plotly_chart(fig_scatter, use_container_width=True)

# Audio player for individual test cases
st.header("Test Case Explorer")
test_ids = [r.test_id for r in results.results]
selected_id = st.selectbox("Select test case", test_ids)

if selected_id:
    result = next(r for r in results.results if r.test_id == selected_id)
    col_orig, col_trans = st.columns(2)
    with col_orig:
        st.markdown("**Original Text:**")
        st.info(result.original_text)
    with col_trans:
        st.markdown("**Transcribed Text:**")
        st.info(result.transcribed_text)

    col_m1, col_m2, col_m3 = st.columns(3)
    col_m1.metric("WER", f"{result.wer:.1%}")
    col_m2.metric("Domain Term WER", f"{result.domain_term_wer:.1%}")
    col_m3.metric("Code-Switch Density", f"{result.code_switch_density:.2f}")

    if result.missed_domain_terms:
        st.markdown(f"**Missed terms:** {', '.join(result.missed_domain_terms)}")

    if result.error_details:
        with st.expander("Error Details"):
            for err_type, errors in result.error_details.items():
                if errors:
                    st.markdown(f"**{err_type.title()}:** {', '.join(errors)}")

    # Audio player
    audio_path = Path(result.audio_file)
    if audio_path.exists():
        st.audio(str(audio_path))
