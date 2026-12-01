from __future__ import annotations

import polars as pl
import streamlit as st

from ...dashboard_models import DashboardExperimentData
from ..frames import (
    build_calibration_frame,
    build_replicate_frame,
    build_rounds_frame,
    get_dataset_metric_titles,
    get_round_errors,
)
from ..plots import (
    build_calibration_chart,
    build_grouped_metric_bars,
    build_rounds_by_model_chart,
    draw,
)
from ..setups import ENCODER_ORDER


def render_campaigns_tab(
    subset: list[DashboardExperimentData], error_metric: str
) -> None:
    random = [exp for exp in subset if exp.model == "RANDOM"]
    surrogates = [exp for exp in subset if exp.model != "RANDOM"]
    metric_name = "Accuracy" if subset[0].summary["is_discrete"] else error_metric
    hit_titles, prediction_titles = get_dataset_metric_titles(subset, error_metric)
    replicates = build_replicate_frame(surrogates, error_metric)
    baselines = build_replicate_frame(random, error_metric)
    present = set(replicates["metric"])
    n_replicates = sorted({len(exp.per_sim_n_hits) for exp in subset})
    random_note = (
        " Dashed line: the random model, which runs with one-hot encoding only."
        if random
        else ""
    )

    st.subheader("Hits")
    draw(
        build_grouped_metric_bars(
            replicates,
            baselines,
            {
                metric: title
                for metric, title in hit_titles.items()
                if metric in present
            },
            ENCODER_ORDER,
            columns=3,
        )
    )
    st.caption(
        f"Bars: mean over each campaign's {'/'.join(map(str, n_replicates))} replicates, "
        "dots: the replicates, whiskers: standard error." + random_note
    )

    prediction_titles = {
        metric: title
        for metric, title in prediction_titles.items()
        if metric in present
    }
    if prediction_titles:
        st.subheader("Predictions on the Whole Landscape\\*")
        draw(
            build_grouped_metric_bars(
                replicates, baselines, prediction_titles, ENCODER_ORDER, columns=2
            )
        )
        st.caption(
            "\\* For now on the variants the final round's model scored rather than the "
            "whole landscape: with pool candidates a random sample of up to 1,000 unseen "
            "variants, with generated candidates the generated mutants. NDCG ranks them by "
            "prediction, with the labels min-max scaled to [0, 1] as gains; NDCG@k% looks at "
            "the top k% of them. Spearman and NDCG leave out replicates whose predictions take "
            "at most two values (the GP with the length embedder). Bars, dots and whiskers as "
            "above." + random_note
        )

    st.subheader("Cumulative Hits")
    draw(
        build_rounds_by_model_chart(
            build_rounds_frame(
                surrogates, lambda exp: exp.per_sim_n_hits, cumulative=True
            ),
            build_rounds_frame(random, lambda exp: exp.per_sim_n_hits, cumulative=True),
            "Cumulative hits (mean)",
            ENCODER_ORDER,
        )
    )

    if subset[0].per_sim_suggested_label_means is not None:
        st.subheader("Mean Label of Chosen Sequences")
        draw(
            build_rounds_by_model_chart(
                build_rounds_frame(
                    surrogates,
                    lambda exp: exp.per_sim_suggested_label_means,
                    cumulative=False,
                ),
                build_rounds_frame(
                    random,
                    lambda exp: exp.per_sim_suggested_label_means,
                    cumulative=False,
                ),
                "Mean label (mean)",
                ENCODER_ORDER,
            )
        )

    panels = {
        "Chosen sequences": lambda exp: get_round_errors(
            exp, "suggestions", error_metric
        ),
        "Unseen variants": lambda exp: get_round_errors(exp, "scored", error_metric),
    }

    def build_panel_frame(exps: list[DashboardExperimentData]) -> pl.DataFrame:
        return pl.concat(
            [
                build_rounds_frame(exps, per_sim, cumulative=False).with_columns(
                    panel=pl.lit(panel)
                )
                for panel, per_sim in panels.items()
            ]
        )

    st.subheader(f"{metric_name} Evolution")
    draw(
        build_rounds_by_model_chart(
            build_panel_frame(surrogates),
            build_panel_frame(random),
            f"{metric_name} (mean)",
            ENCODER_ORDER,
            log_y=metric_name != "Accuracy",
        )
    )
    st.caption(
        (
            "y axis linear up to the smallest value, logarithmic above. "
            if metric_name != "Accuracy"
            else ""
        )
        + "Unseen variants: the candidates each round's model scored before choosing the "
        "sequences to measure. With pool candidates, a random sample of up to 1,000 variants the model "
        "has not seen; with generated candidates, mutants of the variants it has measured. "
        "The server does not record the error on the variants the model has learned."
    )

    calibration = build_calibration_frame(surrogates)
    if not calibration.is_empty():
        st.subheader("Uncertainty Calibration")
        draw(build_calibration_chart(calibration, ENCODER_ORDER))
        st.caption(
            "Share of the candidates each round's model scored whose label lies within the "
            "central interval of the predicted normal distribution, pooled over rounds and "
            "averaged over replicates. Below the diagonal, the uncertainties are too narrow. "
            "The random model's uncertainty is a constant, so it is left out."
        )
