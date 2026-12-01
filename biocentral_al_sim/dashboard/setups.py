"""Labels and descriptions of campaign setups, and the filters that pick them."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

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


def _rank_encoder(embedder: str) -> tuple[int, str]:
    """Sort key of the encoders in ENCODER_LABELS order, then the others by name."""
    known = list(ENCODER_LABELS)
    return known.index(embedder) if embedder in known else len(known), embedder


class Dimension(NamedTuple):
    """A way campaigns differ, to filter them by or group them along."""

    get_value: Callable[[DashboardExperimentData], str]
    sort_key: Callable[[DashboardExperimentData], Any]
    help: str | None = None
    horizontal: bool = False


DIMENSIONS: dict[str, Dimension] = {
    "Encoder": Dimension(
        lambda exp: get_encoder_label(exp.embedder),
        lambda exp: _rank_encoder(exp.embedder),
    ),
    "Surrogate model": Dimension(lambda exp: exp.model, lambda exp: exp.model),
    "Throughput": Dimension(
        lambda exp: describe_throughput(exp.setup),
        lambda exp: (exp.setup.n_start, exp.setup.n_suggestions_per_iteration),
        help="Starting set + rounds × sequences chosen per round",
    ),
    "Candidate generation": Dimension(
        lambda exp: describe_candidate_source(exp.setup),
        lambda exp: exp.setup.n_substitutions or 0,
        help="Pool: random unseen variants of the landscape. Generated: mutants of the "
        "variants measured so far.",
    ),
    "Delta embeddings": Dimension(
        lambda exp: "On" if exp.setup.use_delta_embeddings else "Off",
        lambda exp: exp.setup.use_delta_embeddings,
        horizontal=True,
    ),
}


def get_values(experiments: list[DashboardExperimentData], name: str) -> list[str]:
    """Values of a dimension among the experiments, in display order."""
    dimension = DIMENSIONS[name]
    return list(
        dict.fromkeys(
            dimension.get_value(e) for e in sorted(experiments, key=dimension.sort_key)
        )
    )


def filter_by(
    experiments: list[DashboardExperimentData], name: str
) -> list[DashboardExperimentData]:
    """Narrow the experiments to a dimension's value, picked with a radio button where the
    surrogate models differ in it. The random model stays in as the baseline where it
    doesn't vary along the dimension, e.g. encoder."""
    dimension = DIMENSIONS[name]
    values = get_values([e for e in experiments if e.model != "RANDOM"], name)
    if not values:
        return experiments
    value = (
        values[0]
        if len(values) == 1
        else st.radio(
            name, values, help=dimension.help, horizontal=dimension.horizontal
        )
    )
    random = [e for e in experiments if e.model == "RANDOM"]
    random_varies = len(get_values(random, name)) > 1
    return [
        e
        for e in experiments
        if dimension.get_value(e) == value
        or (e.model == "RANDOM" and not random_varies)
    ]
