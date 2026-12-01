"""Labels and descriptions of campaign setups, and the sidebar filters that pick them."""

from __future__ import annotations

from collections.abc import Callable

import streamlit as st
from biocentral_api import CommonEmbedder

from ..dashboard_models import DashboardCampaignSetup, DashboardExperimentData
from ..settings import THROUGHPUTS

ENCODER_LABELS = {
    CommonEmbedder.RANDOM_EMBEDDER.value: "random",
    CommonEmbedder.LENGTH_EMBEDDER.value: "length",
    CommonEmbedder.ONE_HOT_ENCODING.value: "OHE",
    CommonEmbedder.BLOSUM62.value: "Blosum62",
    CommonEmbedder.ESM2_8M.value: "ESM-2 (8M)",
    CommonEmbedder.ESM2_650M.value: "ESM-2 (650M)",
    CommonEmbedder.ProtT5.value: "ProtT5",
}
ENCODER_ORDER = list(ENCODER_LABELS.values())


def get_encoder_label(embedder: str) -> str:
    return ENCODER_LABELS.get(embedder, embedder)


def describe_candidate_source(setup: DashboardCampaignSetup) -> str:
    if not setup.generate_candidates:
        return "Pool"
    plural = "" if setup.n_substitutions == 1 else "s"
    return f"Generated ({setup.n_substitutions} substitution{plural})"


def describe_throughput(setup: DashboardCampaignSetup) -> str:
    """Shape of the campaign, led by the name of the throughput preset it follows."""
    shape = (
        f"{setup.n_start} + {setup.n_max_iterations} × "
        f"{setup.n_suggestions_per_iteration}"
    )
    for preset in THROUGHPUTS.values():
        if (
            preset.n_start,
            preset.n_iterations,
            preset.n_suggestions_per_iteration,
        ) == (
            setup.n_start,
            setup.n_max_iterations,
            setup.n_suggestions_per_iteration,
        ):
            return f"{preset.short_name} ({shape})"
    return shape


ABLATIONS: dict[str, Callable[[DashboardCampaignSetup], bool]] = {
    "Delta embeddings": lambda setup: setup.use_delta_embeddings,
    "Generated candidates": lambda setup: setup.generate_candidates,
}


def filter_throughput(
    experiments: list[DashboardExperimentData],
) -> list[DashboardExperimentData]:
    """Narrow a dataset's experiments to one throughput."""
    by_size = sorted(
        experiments,
        key=lambda e: (e.setup.n_start, e.setup.n_suggestions_per_iteration),
    )
    throughput = st.sidebar.radio(
        "Throughput",
        list(dict.fromkeys(describe_throughput(e.setup) for e in by_size)),
        help="Starting set + rounds × sequences chosen per round",
    )
    return [e for e in experiments if describe_throughput(e.setup) == throughput]


def filter_experiments(
    experiments: list[DashboardExperimentData],
) -> list[DashboardExperimentData]:
    """Filter experiments to one candidate source and embedding variant."""
    by_source = sorted(experiments, key=lambda e: e.setup.n_substitutions or 0)
    source = st.sidebar.radio(
        "Candidate generation",
        list(dict.fromkeys(describe_candidate_source(e.setup) for e in by_source)),
        help="Pool: random unseen variants of the landscape. Generated: mutants of the "
        "variants measured so far.",
    )
    experiments = [
        e for e in experiments if describe_candidate_source(e.setup) == source
    ]

    if not any(e.setup.use_delta_embeddings for e in experiments):
        return experiments
    delta = st.sidebar.radio(
        "Delta embeddings",
        ["Off", "On"],
        horizontal=True,
    )
    # The random model has no delta variant and stays in as the baseline
    return [
        e
        for e in experiments
        if e.setup.use_delta_embeddings == (delta == "On") or e.model == "RANDOM"
    ]
