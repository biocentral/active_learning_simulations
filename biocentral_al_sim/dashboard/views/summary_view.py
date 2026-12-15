from __future__ import annotations

import numpy as np
import polars as pl
import streamlit as st

from ...dashboard_models import DashboardExperimentData
from ..frames import extract_unique_hits
from ..plots import compute_convergence_stats
from ..setups import DIMENSIONS, get_values

_GROUPINGS = ("Encoder", "Surrogate model")


def _summarize(group: str, exps: list[DashboardExperimentData]) -> dict[str, str]:
    """One table row for the campaigns of a group."""
    hits = sum(exp.aggregated_hits for exp in exps)
    suggestions = sum(exp.aggregated_suggestions for exp in exps)
    unique_hits, unique_hits_std = extract_unique_hits(exps)
    n_campaigns = sum(len(exp.per_sim_is_success) for exp in exps)
    # Success needs a hit threshold to be measured against
    with_threshold = [
        exp for exp in exps if exp.summary["n_hits_threshold"] is not None
    ]
    convergence = [
        iteration
        for exp in with_threshold
        for iteration in compute_convergence_stats(
            exp.per_sim_n_hits, exp.summary["n_hits_threshold"]
        )[0]
    ]
    n_with_threshold = sum(len(exp.per_sim_is_success) for exp in with_threshold)
    n_successful = sum(sum(exp.per_sim_is_success) for exp in with_threshold)
    return {
        "Group": group,
        "Campaigns": str(n_campaigns),
        "Total hits": str(hits),
        "Unique hits": f"{len(unique_hits)} ± {unique_hits_std:.2f}",
        "Hit rate": f"{hits / suggestions:.2%}" if suggestions else "–",
        "Avg. hits per campaign": f"{hits / n_campaigns:.2f}",
        "Successful campaigns": f"{n_successful / n_with_threshold:.1%}"
        if n_with_threshold
        else "–",
        "Avg. convergence round": f"{np.mean(convergence):.2f}" if convergence else "–",
    }


def render_summary_tab(subset: list[DashboardExperimentData]) -> None:
    grouping = st.radio("Group by", _GROUPINGS, horizontal=True)
    dimension = DIMENSIONS[grouping]
    # The random model has no encoder of its own
    exps = [exp for exp in subset if grouping != "Encoder" or exp.model != "RANDOM"]
    st.dataframe(
        pl.DataFrame(
            [
                _summarize(
                    group, [exp for exp in exps if dimension.get_value(exp) == group]
                )
                for group in get_values(exps, grouping)
            ]
        ).rename({"Group": grouping}),
        hide_index=True,
    )
    st.caption(
        "Unique hits: distinct landscape members found by any campaign of the group, "
        "± the standard deviation over bootstrapped campaigns. Successful campaigns and "
        "convergence round: for datasets with a hit threshold, the share of campaigns that "
        "reached it and the mean round they did."
        + (" The random model is left out." if grouping == "Encoder" else "")
    )
