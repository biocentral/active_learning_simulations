from __future__ import annotations

import numpy as np
import polars as pl
import streamlit as st
from biocentral_api import ProjectionResult
from biocentral_vis import BiocentralChart

from ...dashboard_models import DashboardCampaignSetup, DashboardExperimentData
from ...datasets import ALSimulatorDataset
from ...paths import PROJECTIONS_DIR
from ..data import load_pool, load_projection
from ..frames import build_seed_rounds_frame, extract_unique_hits, get_round_errors
from ..plots import (
    build_consecutive_failures_chart,
    build_n_hits_chart,
    build_performance_summary_chart,
    build_replicate_rounds_chart,
    compute_convergence_stats,
    draw,
)
from ..setups import ENCODER_LABELS, get_encoder_label


def _describe_stopping_criteria(setup: DashboardCampaignSetup) -> str:
    criteria = []
    if setup.max_labels_budget is not None:
        criteria.append(f"a budget of {setup.max_labels_budget} labels")
    if setup.n_max_iterations is not None:
        criteria.append(f"{setup.n_max_iterations} rounds")
    if setup.n_hits is not None:
        criteria.append(f"{setup.n_hits} hits")
    if setup.max_consecutive_failures is not None:
        criteria.append(f"{setup.max_consecutive_failures} rounds without a hit")
    return "Stops at whichever comes first: " + ", ".join(criteria)


def _render_simulations_aggregate(
    exp: DashboardExperimentData,
    error_metric: str,
    projection_result: ProjectionResult | None,
) -> None:
    summary = exp.summary
    threshold = summary["n_hits_threshold"]

    # Success needs a hit threshold to be measured against
    if threshold is not None:
        total_sims = len(exp.per_sim_is_success)
        success_count = sum(1 for s in exp.per_sim_is_success if s)
        st.metric("Success rate", f"{success_count / total_sims:.1%}")

        convergence_iterations, _, _ = compute_convergence_stats(
            per_sim_n_hits=exp.per_sim_n_hits,
            n_hits_threshold=threshold,
        )
        perf_summary_chart = build_performance_summary_chart(
            success_count=success_count,
            total_runs=total_sims,
            convergence_iterations=convergence_iterations,
            max_iterations=max((len(m) for m in exp.per_sim_metrics_total), default=0),
        )
        draw(perf_summary_chart, width="stretch")

    seeds = [single_sim.seed for single_sim in exp.single_sims]
    st.subheader("Cumulative Hits")
    draw(
        build_replicate_rounds_chart(
            build_seed_rounds_frame(
                seeds, [np.cumsum(n_hits).tolist() for n_hits in exp.per_sim_n_hits]
            ),
            "Cumulative hits",
            mean_line=False,
            target=threshold,
        ),
        width="stretch",
    )

    metric_name = "Accuracy" if summary["is_discrete"] else error_metric
    panels = {"Chosen sequences": "suggestions", "Unseen variants": "scored"}
    errors = pl.concat(
        [
            build_seed_rounds_frame(
                seeds, get_round_errors(exp, subset, error_metric)
            ).with_columns(panel=pl.lit(panel))
            for panel, subset in panels.items()
        ]
    )
    st.subheader(f"{metric_name} Evolution")
    draw(
        build_replicate_rounds_chart(
            errors, metric_name, mean_line=True, log_y=metric_name != "Accuracy"
        )
    )
    st.caption(
        "Points: the replicates, line: their mean"
        + (
            "; y axis linear up to the smallest value, logarithmic above"
            if metric_name != "Accuracy"
            else ""
        )
        + ". Unseen variants as on the Campaigns tab."
    )

    if projection_result is None:
        return
    unique_hits, _ = extract_unique_hits([exp])
    chart_projection = BiocentralChart.projection_result(
        projection_result=projection_result,
        dataset=load_pool(exp.dataset_id.name),
        highlight_ids=unique_hits,
        highlight_name="Unique Hits",
    )
    draw(chart_projection.chart.interactive(), width="stretch")


def _render_single_simulation(
    exp: DashboardExperimentData,
    sim_data,
    projection_result: ProjectionResult | None,
) -> None:
    """One replicate: why it stopped, its hits and failures per round, its raw stats and,
    when there is one, its projection."""
    seed = sim_data.seed
    stop_reasons = sim_data.stop_reasons
    st.subheader(f"Seed {seed}")
    status = f"Stopped: {stop_reasons[0]}"
    if sim_data.n_hits_threshold is not None:
        status += " · successful" if sim_data.is_success else " · not successful"
    st.caption(status)

    n_iteration_hits = list(map(len, sim_data.iteration_hits))

    # Keyed per seed, as replicates can draw identical charts
    col_left, col_right = st.columns(2)
    with col_left:
        draw(
            build_n_hits_chart(n_iteration_hits=n_iteration_hits),
            width="stretch",
            key=f"hits_{seed}",
        )
    with col_right:
        draw(
            build_consecutive_failures_chart(
                iteration_consecutive_failures=sim_data.iteration_consecutive_failures,
                stop_reasons=stop_reasons,
            ),
            width="stretch",
            key=f"failures_{seed}",
        )

    with st.expander("Raw stats"):
        st.markdown(f"- **Stop reasons:** {stop_reasons}")
        st.markdown(f"- **Total rounds:** {sim_data.iteration_results_count}")
        st.markdown(
            f"- **iteration_metrics_total:** `{sim_data.iteration_metrics_total}`"
        )
        st.markdown(
            f"- **iteration_metrics_suggestions:** `{sim_data.iteration_metrics_suggestions}`"
        )
        st.markdown(
            f"- **iteration_consecutive_failures:** `{sim_data.iteration_consecutive_failures}`"
        )
        st.markdown(f"- **n_iteration_hits:** `{n_iteration_hits}`")
        st.markdown(f"- **iteration_hits:** `{sim_data.iteration_hits}`")

    if projection_result is None:
        return
    dataset_sequences = load_pool(exp.dataset_id.name)
    projection_options = ["Full Dataset"] + [
        f"Iteration {i + 1}" for i in range(len(sim_data.iteration_hits))
    ]
    view = f"projection_view_idx_{seed}"
    if view not in st.session_state:
        st.session_state[view] = 0

    iteration_projections = []
    all_iteration_hits = set()
    for iteration_hits in sim_data.iteration_hits:
        all_iteration_hits.update(iteration_hits)
        iteration_projections.append(
            BiocentralChart.projection_result(
                projection_result=projection_result,
                dataset=dataset_sequences,
                highlight_ids=set(iteration_hits),
                highlight_name="Iteration Hits",
            )
        )
    chart_projection_full = BiocentralChart.projection_result(
        projection_result=projection_result,
        dataset=dataset_sequences,
        highlight_ids=all_iteration_hits,
        highlight_name="All Hits",
    )
    projections = [chart_projection_full] + iteration_projections

    col1, col2, col3 = st.columns([1, 2, 1])
    with col1:
        if st.button(
            "← Previous", disabled=st.session_state[view] == 0, key=f"previous_{seed}"
        ):
            st.session_state[view] -= 1
            st.rerun()
    with col2:
        st.markdown(f"**{projection_options[st.session_state[view]]}**")
    with col3:
        if st.button(
            "Next →",
            disabled=st.session_state[view] == len(projection_options) - 1,
            key=f"next_{seed}",
        ):
            st.session_state[view] += 1
            st.rerun()

    draw(
        projections[st.session_state[view]].chart.interactive(),
        width="stretch",
        key=f"projection_{seed}",
    )


def _render_header(exp: DashboardExperimentData) -> None:
    summary = exp.summary
    st.caption(f"`{exp.name}` · {summary['n_simulations']} replicates")
    st.caption(_describe_stopping_criteria(exp.setup))
    if summary["n_hits_threshold"] is not None:
        cols = st.columns(2)
        cols[0].metric(
            "Successful", f"{summary['n_successful']}/{summary['n_simulations']}"
        )
        cols[1].metric("Target threshold", summary["n_hits_threshold"])


def render_single_campaign_tab(
    subset: list[DashboardExperimentData], error_metric: str
) -> None:
    encoders = list(
        dict.fromkeys(
            [e for e in ENCODER_LABELS if any(x.embedder == e for x in subset)]
            + sorted(x.embedder for x in subset)
        )
    )
    col_encoder, col_model = st.columns(2)
    encoder = col_encoder.selectbox("Encoder", encoders, format_func=get_encoder_label)
    model = col_model.selectbox(
        "Surrogate model",
        sorted({x.model for x in subset if x.embedder == encoder}),
    )
    candidates = [x for x in subset if x.embedder == encoder and x.model == model]
    # Several experiments only differ in what the filters leave open, e.g. the split
    if len(candidates) > 1:
        chosen = st.selectbox("Results file", [x.name for x in candidates])
        candidates = [x for x in candidates if x.name == chosen]
    exp = candidates[0]

    _render_header(exp)

    # Engineering landscapes are too large to project
    projection_result = None
    if exp.dataset_id in ALSimulatorDataset.screening():
        projection_result = load_projection(
            dataset_id=exp.dataset_id, embedder_name=exp.embedder
        )
        if projection_result is None:
            st.warning(
                f"No projection of {exp.dataset_id.name} with {get_encoder_label(exp.embedder)} "
                f"found in `{PROJECTIONS_DIR}`."
            )
    sub_tabs = st.tabs(["All replicates", "Single replicate"])
    with sub_tabs[0]:
        _render_simulations_aggregate(exp, error_metric, projection_result)
    with sub_tabs[1]:
        for sim_data in sorted(exp.single_sims, key=lambda s: s.seed):
            _render_single_simulation(exp, sim_data, projection_result)
