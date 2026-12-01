"""Cached loaders for compressed runs, dataset pools and projections."""

from __future__ import annotations

from pathlib import Path

import streamlit as st
from biocentral_api import ProjectionResult
from biotrainer_core.data_classes import SequenceData

from ..dashboard_models import DashboardCompressedData
from ..datasets import ALSimulatorDataset
from ..paths import PROJECTIONS_DIR, RESULTS_DIR
from ..splits import substitutions


@st.cache_data(show_spinner=True)
def get_run_files():
    return list(RESULTS_DIR.glob("compressed_dashboard_data_*.json"))


@st.cache_resource(show_spinner=True)
def load_pool(selected_dataset: str) -> list[SequenceData]:
    """Sequences the dataset's campaigns drew from."""
    return ALSimulatorDataset[selected_dataset].pool()


@st.cache_data(show_spinner=True)
def load_depths(selected_dataset: str) -> dict[str, int] | None:
    """Get number of mutations of each sequence. Returns None if there is no parent sequence."""
    reference = ALSimulatorDataset[selected_dataset].reference_sequence()
    if reference is None:
        return None
    return {
        data_point.seq_id: len(substitutions(data_point.seq, reference))
        for data_point in load_pool(selected_dataset)
    }


@st.cache_data(show_spinner=False)
def load_compressed(run_file_paths: list[Path]) -> dict[str, DashboardCompressedData]:
    result = {}  # name to compressed data
    for path in run_file_paths:
        try:
            compressed_data = DashboardCompressedData.model_validate_json(
                path.read_text()
            )
            result[compressed_data.run_name] = compressed_data
        except (OSError, ValueError) as exc:
            st.sidebar.error(f"Failed to load compressed data: {exc}")
            continue
    return result


@st.cache_data(show_spinner=False)
def load_projection(
    dataset_id: ALSimulatorDataset, embedder_name: str
) -> ProjectionResult | None:
    embedder_name = embedder_name.replace("/", "-")
    projection_path = (
        PROJECTIONS_DIR / f"projection_result_{dataset_id.name}_{embedder_name}.json"
    )
    if projection_path.exists():
        return ProjectionResult.model_validate_json(projection_path.read_text())
    return None
