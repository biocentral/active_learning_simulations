from __future__ import annotations

import numpy as np
import streamlit as st

from ...dashboard_models import DashboardExperimentData
from ...datasets import ALSimulatorDataset
from ..data import load_depths, load_pool
from ..plots import build_label_distribution_chart, build_mutation_depth_chart, draw


def _describe_hits(exp: DashboardExperimentData) -> str:
    match exp.summary["optimization_mode"]:
        case "MAXIMIZE":
            return f"Pool members in the top {exp.setup.hit_percentile:g}% of the pool's labels."
        case "MINIMIZE":
            return f"Pool members in the bottom {exp.setup.hit_percentile:g}% of the pool's labels."
        case _:
            return "Pool members that meet the target."


def _compute_hit_threshold(
    exp: DashboardExperimentData, labels: list[float]
) -> float | None:
    """Compute hit threshold of annotations from servec's percentile rule."""
    match exp.summary["optimization_mode"]:
        case "MAXIMIZE":
            return float(np.percentile(labels, 100 - exp.setup.hit_percentile))
        case "MINIMIZE":
            return float(np.percentile(labels, exp.setup.hit_percentile))
        case _:
            return None


def _summarize_potential_hits(exp: DashboardExperimentData, n_pool: int) -> str:
    n_potential_hits = len(exp.potential_hits)
    return f"{n_potential_hits} ({100 * n_potential_hits / n_pool:.2f} % of the pool)"


def render_dataset_tab(selected_dataset: str, exps):
    pool = load_pool(selected_dataset)
    definition = ALSimulatorDataset[selected_dataset].definition()
    exp = exps[0]
    st.metric(
        "Number of hits",
        value=_summarize_potential_hits(exp, len(pool)),
        help=_describe_hits(exp),
    )

    labels = [data_point.label for data_point in pool if data_point.label is not None]
    maximize = exp.summary["optimization_mode"] == "MAXIMIZE"
    try:
        values = [float(label) for label in labels]
    except ValueError:
        values = None
    threshold = None if values is None else _compute_hit_threshold(exp, values)
    # Labels that are not numbers are categories named after themselves
    label_names = definition.label_names or (
        None if values is not None else {label: label for label in set(labels)}
    )

    st.markdown("**Label Distribution**")
    draw(
        build_label_distribution_chart(labels, threshold, maximize, label_names),
        width="stretch",
    )
    notes = []
    if values is not None and label_names is None:
        notes.append(
            f"Mean {np.mean(values):.2f} · median {np.median(values):.2f} · "
            f"SD {np.std(values, ddof=1):.2f}"
        )
    if threshold is not None:
        value = (
            ""
            if label_names
            else f" at {np.format_float_positional(threshold, precision=4, fractional=False, trim='-')}"
        )
        notes.append(f"Dashed line: hit threshold{value}. {_describe_hits(exp)}")
    if notes:
        st.caption("  \n".join(notes))

    depths = load_depths(selected_dataset)
    if depths is not None:
        st.markdown(
            "**Mutational Depth**",
            help="Substitutions of each variant from the dataset's parent sequence.",
        )
        draw(
            build_mutation_depth_chart(
                {
                    "Full landscape": list(depths.values()),
                    "Hits": [depths[hit] for hit in exp.potential_hits],
                }
            ),
            width="stretch",
        )
