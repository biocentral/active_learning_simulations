from __future__ import annotations

import streamlit as st

from ..dashboard_models import DashboardExperimentData
from ..paths import RESULTS_DIR
from .data import get_run_files, load_compressed
from .setups import filter_by
from .views.ablations_view import render_ablations_tab
from .views.campaigns_view import render_campaigns_tab
from .views.dataset_view import render_dataset_tab
from .views.single_campaign_view import render_single_campaign_tab


def run() -> None:
    st.set_page_config(page_title="AL Simulation Dashboard", layout="wide")

    # ---------------------------------------------------------------------------
    # Sidebar
    # ---------------------------------------------------------------------------
    st.sidebar.header("Simulation Results")

    # ---------------------------------------------------------------------------
    # Main area
    # ---------------------------------------------------------------------------
    st.title("Active Learning Simulation Dashboard")

    _available_runs = get_run_files()
    all_compressed_data = load_compressed(_available_runs)
    if len(all_compressed_data) > 0:
        st.sidebar.success("Loaded all results.")
    else:
        st.error(
            f"Compressed data files not found at `{RESULTS_DIR}`. "
            "Run `uv run python -m biocentral_al_sim.compress_reports` first."
        )
        st.stop()

    st.sidebar.subheader("Select Run")
    selected_run = st.sidebar.selectbox(
        "Select Run", sorted(all_compressed_data.keys()), label_visibility="collapsed"
    )

    compressed_data = all_compressed_data[selected_run]
    by_dataset: dict[str, list[DashboardExperimentData]] = {}
    for exp in compressed_data.experiments:
        by_dataset.setdefault(exp.dataset_id.name, []).append(exp)

    st.sidebar.subheader("Select Dataset")
    selected_dataset = st.sidebar.selectbox(
        "Select Dataset", sorted(by_dataset), label_visibility="collapsed"
    )
    exps = by_dataset[selected_dataset]

    st.sidebar.subheader("Campaign Setup")
    with st.sidebar:
        same_throughput = filter_by(exps, "Throughput")
        subset = filter_by(
            filter_by(same_throughput, "Candidate generation"), "Delta embeddings"
        )
    st.sidebar.subheader("Display")
    error_metric = st.sidebar.radio("Error metric", ["RMSE", "MAE"], horizontal=True)

    main_tabs = st.tabs(
        ["Dataset statistics", "Campaigns", "Ablations", "Single campaign"]
    )

    with main_tabs[0]:
        render_dataset_tab(selected_dataset, exps)

    with main_tabs[1]:
        render_campaigns_tab(subset, error_metric)

    with main_tabs[2]:
        render_ablations_tab(same_throughput, error_metric)

    with main_tabs[3]:
        render_single_campaign_tab(subset, error_metric)
