from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import polars as pl
import streamlit as st

from ...dashboard_models import DashboardExperimentData
from ..frames import (
    REPLICATE_SCHEMA,
    ROUNDS_SCHEMA,
    collect_replicate_metrics,
    compute_miscalibration,
    get_dataset_metric_titles,
    get_round_errors,
    pad_rounds,
)
from ..plots import build_grouped_metric_bars, build_rounds_by_model_chart, draw
from ..setups import (
    ABLATIONS,
    ENCODER_ORDER,
    describe_candidate_source,
    get_encoder_label,
)

Pair = tuple[DashboardExperimentData, DashboardExperimentData]


def _pair_campaigns(
    experiments: list[DashboardExperimentData],
    reference: dict[str, bool],
    compared: dict[str, bool],
) -> list[Pair]:
    """(reference, compared) campaigns of each encoder and model that ran with both setups,
    each setup given as its ablations."""

    def index_by_config(setup: dict[str, bool]) -> dict[tuple, DashboardExperimentData]:
        found: dict[tuple, list[DashboardExperimentData]] = {}
        for exp in experiments:
            if all(ABLATIONS[name](exp.setup) == on for name, on in setup.items()):
                found.setdefault((exp.embedder, exp.model), []).append(exp)
        # Several campaigns per encoder and model would leave the pairing ambiguous
        return {config: exps[0] for config, exps in found.items() if len(exps) == 1}

    references, compareds = index_by_config(reference), index_by_config(compared)
    return [
        (references[config], compareds[config])
        for config in references
        if config in compareds
    ]


def _build_paired_frame(
    pairs: list[Pair],
    values: Callable[[DashboardExperimentData], Mapping[str, Sequence[float | None]]],
) -> pl.DataFrame:
    """Change from the reference to the compared campaign per metric and replicate."""
    rows = []
    for reference, compared in pairs:
        before, after = values(reference), values(compared)
        for metric in before.keys() & after.keys():
            # Replicate i runs on the same seed, and so starting set, in every setup
            for old, new in zip(before[metric], after[metric]):
                if old is not None and new is not None:
                    rows.append(
                        {
                            "metric": metric,
                            "encoder": get_encoder_label(compared.embedder),
                            "model": compared.model,
                            "value": new - old,
                        }
                    )
    return pl.DataFrame(rows, schema=REPLICATE_SCHEMA)


def _build_paired_rounds_frame(
    pairs: list[Pair],
    per_sim: Callable[[DashboardExperimentData], Sequence[Sequence[float]] | None],
    cumulative: bool,
) -> pl.DataFrame:
    """Mean change per round from the reference to the compared campaign, over replicates
    paired by seed. Leave out pairs where either campaign doesn't have the series."""
    rows = []
    for reference, compared in pairs:
        before, after = per_sim(reference), per_sim(compared)
        if before is None or after is None:
            continue
        n_pairs = min(len(before), len(after))
        before, after = before[:n_pairs], after[:n_pairs]
        n_rounds = max(map(len, [*before, *after]), default=0)
        change = pad_rounds(after, cumulative, n_rounds) - pad_rounds(
            before, cumulative, n_rounds
        )
        if not change.size:
            continue
        # Rounds where a replicate stopped early are NaN; null leaves them out of the mean
        means = pl.from_numpy(change).fill_nan(None).mean().row(0)
        rows += [
            {
                "model": compared.model,
                "encoder": get_encoder_label(compared.embedder),
                "round": i + 1,
                "value": value,
            }
            for i, value in enumerate(means)
            if value is not None
        ]
    return pl.DataFrame(rows, schema=ROUNDS_SCHEMA)


def render_ablations_tab(
    experiments: list[DashboardExperimentData], error_metric: str
) -> None:
    available = [
        name
        for name, is_on in ABLATIONS.items()
        if any(is_on(exp.setup) for exp in experiments)
    ]
    setups = []
    for column, side in zip(st.columns(2), ("Reference", "Compared setup")):
        column.markdown(f"**{side}**")
        setups.append(
            {name: column.toggle(name, key=f"{side}: {name}") for name in available}
        )
    reference, compared = setups
    st.caption(
        "Throughput and error metric follow the sidebar; its candidate generation and "
        "delta embeddings choices do not apply here."
    )
    if reference == compared:
        st.info("Pick two setups that differ in at least one ablation.")
        return
    pairs = _pair_campaigns(experiments, reference, compared)
    if not pairs:
        st.info("No encoder and surrogate model ran with both setups.")
        return

    random = [pair for pair in pairs if pair[1].model == "RANDOM"]
    surrogates = [pair for pair in pairs if pair[1].model != "RANDOM"]
    exps = [exp for pair in pairs for exp in pair]
    maximize = exps[0].summary["optimization_mode"] == "MAXIMIZE"
    metric_name = "Accuracy" if exps[0].summary["is_discrete"] else error_metric
    hit_titles, prediction_titles = get_dataset_metric_titles(exps, error_metric)
    lower_is_better = {"final_error", "miscalibration"} | (
        set() if maximize else {"best_label"}
    )

    def format_change_titles(
        titles: dict[str, str], present: set[str]
    ) -> dict[str, str]:
        return {
            metric: f"Δ {title}, {'↓' if metric in lower_is_better else '↑'} better"
            for metric, title in titles.items()
            if metric in present
        }

    def collect_metrics(
        exp: DashboardExperimentData,
    ) -> dict[str, Sequence[float | None]]:
        return collect_replicate_metrics(exp, error_metric)

    changes = _build_paired_frame(surrogates, collect_metrics)
    baselines = _build_paired_frame(random, collect_metrics)
    present = set(changes["metric"])
    other_candidates = any(
        describe_candidate_source(old.setup) != describe_candidate_source(new.setup)
        for old, new in pairs
    )
    candidates_note = (
        " The two setups score different candidates, pool variants or generated mutants, "
        "so these changes also reflect the candidates, not only the model."
        if other_candidates
        else ""
    )
    random_note = " Dashed line: the random model's change." if random else ""
    bars_note = (
        "Bars: mean change from the reference to the compared setup over replicates "
        "paired by seed, which share their starting set; dots: each pair's change; "
        "whiskers: standard error. Only encoders and models that ran with both setups "
        "appear."
    )

    st.subheader("Hits")
    draw(
        build_grouped_metric_bars(
            changes,
            baselines,
            format_change_titles(hit_titles, present),
            ENCODER_ORDER,
            columns=3,
        )
    )
    st.caption(bars_note + random_note)

    prediction_titles = format_change_titles(prediction_titles, present)
    if prediction_titles:
        st.subheader("Predictions on the Whole Landscape\\*")
        draw(
            build_grouped_metric_bars(
                changes, baselines, prediction_titles, ENCODER_ORDER, columns=2
            )
        )
        st.caption(
            "\\* As on Campaigns, for now on the variants the final round's model scored."
            + candidates_note
            + " Bars, dots and whiskers as above."
            + random_note
        )

    st.subheader("Cumulative Hits")
    draw(
        build_rounds_by_model_chart(
            _build_paired_rounds_frame(
                surrogates, lambda exp: exp.per_sim_n_hits, cumulative=True
            ),
            _build_paired_rounds_frame(
                random, lambda exp: exp.per_sim_n_hits, cumulative=True
            ),
            "Δ cumulative hits (mean)",
            ENCODER_ORDER,
            zero_line=True,
        )
    )

    if exps[0].per_sim_suggested_label_means is not None:
        st.subheader("Mean Label of Chosen Sequences")
        draw(
            build_rounds_by_model_chart(
                _build_paired_rounds_frame(
                    surrogates,
                    lambda exp: exp.per_sim_suggested_label_means,
                    cumulative=False,
                ),
                _build_paired_rounds_frame(
                    random,
                    lambda exp: exp.per_sim_suggested_label_means,
                    cumulative=False,
                ),
                "Δ mean label (mean)",
                ENCODER_ORDER,
                zero_line=True,
            )
        )

    panels = {
        "Chosen sequences": lambda exp: get_round_errors(
            exp, "suggestions", error_metric
        ),
        "Unseen variants": lambda exp: get_round_errors(exp, "scored", error_metric),
    }

    def build_panel_frame(pairs: list[Pair]) -> pl.DataFrame:
        return pl.concat(
            [
                _build_paired_rounds_frame(
                    pairs, per_sim, cumulative=False
                ).with_columns(panel=pl.lit(panel))
                for panel, per_sim in panels.items()
            ]
        )

    st.subheader(f"{metric_name} Evolution")
    draw(
        build_rounds_by_model_chart(
            build_panel_frame(surrogates),
            build_panel_frame(random),
            f"Δ {metric_name} (mean)",
            ENCODER_ORDER,
            zero_line=True,
        )
    )
    st.caption(
        ("Higher" if metric_name == "Accuracy" else "Lower")
        + " is better. Lines: the mean change per round over replicates paired by seed."
        + candidates_note
    )

    calibration = _build_paired_frame(surrogates, compute_miscalibration)
    if not calibration.is_empty():
        st.subheader("Uncertainty Calibration")
        draw(
            build_grouped_metric_bars(
                calibration,
                calibration.head(0),
                format_change_titles(
                    {"miscalibration": "Miscalibration"}, {"miscalibration"}
                ),
                ENCODER_ORDER,
            )
        )
        st.caption(
            "Miscalibration: the mean distance between the observed and expected coverage "
            "of the levels on Campaigns. Bars, dots and whiskers as above; the random model "
            "is left out." + candidates_note
        )
