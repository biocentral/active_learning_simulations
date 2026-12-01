"""Per-replicate metrics of experiments and the polars frames the charts draw."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import polars as pl

from ..compress_reports import percentage_cutoff
from ..dashboard_models import UNCERTAINTY_CALIBRATION_LEVELS, DashboardExperimentData
from .setups import get_encoder_label

REPLICATE_SCHEMA = {
    "metric": pl.String,
    "encoder": pl.String,
    "model": pl.String,
    "value": pl.Float64,
}
ROUNDS_SCHEMA = {
    "model": pl.String,
    "encoder": pl.String,
    "round": pl.Int64,
    "value": pl.Float64,
}


def build_seed_rounds_frame(
    seeds: list[int], per_sim: list[list[float]]
) -> pl.DataFrame:
    return pl.DataFrame(
        [
            {"seed": seed, "round": i + 1, "value": value}
            for seed, values in zip(seeds, per_sim)
            for i, value in enumerate(values)
        ],
        schema={"seed": pl.Int64, "round": pl.Int64, "value": pl.Float64},
    )


def extract_unique_hits(exps: list[DashboardExperimentData]) -> tuple[set[str], float]:
    """Get all unique hits and the std. dev. of all iteration hits found via bootstrapping."""
    all_hits = sum(e.aggregated_hits for e in exps)
    all_iteration_hits = []
    for e in exps:
        single_sim_res = e.single_sims
        for single_sim in single_sim_res:
            all_iteration_hits.extend(single_sim.iteration_hits)

    all_hits_flattened = [hit for sublist in all_iteration_hits for hit in sublist]
    all_unique_hits = set(all_hits_flattened)
    assert len(all_hits_flattened) == all_hits, (
        f"Number of iteration hits ({len(all_iteration_hits)}) "
        f"does not match total hits ({all_hits})"
    )  # TODO: Optimize compression

    # Bootstrap resampling over unique hits found to calculate std dev
    n_bootstrap = 30
    bootstrapped_n_unique_hits = []
    rng = np.random.RandomState(42)

    for _ in range(n_bootstrap):
        # Resample with replacement
        bootstrap_sample = rng.choice(
            len(all_iteration_hits), size=len(all_iteration_hits), replace=True
        )
        bootstrap_iteration_hits = [all_iteration_hits[i] for i in bootstrap_sample]
        bootstrap_iteration_hits_flattened = [
            hit for sublist in bootstrap_iteration_hits for hit in sublist
        ]
        bootstrap_unique_hits = set(bootstrap_iteration_hits_flattened)
        bootstrap_n_unique_hits = len(bootstrap_unique_hits)
        bootstrapped_n_unique_hits.append(bootstrap_n_unique_hits)

    bootstrap_std = float(np.std(bootstrapped_n_unique_hits))

    return all_unique_hits, bootstrap_std


def get_round_errors(
    exp: DashboardExperimentData, subset: str, error_metric: str
) -> list[list[float]]:
    """Per-round error of each replicate on its suggestions (`subset="suggestions"`) or every scored candidate (`subset="scored"`).
    Accuracy for discrete targets.
    """
    if exp.per_sim_round_errors is None:
        if subset == "suggestions":
            return exp.per_sim_metrics_suggestions
        return exp.per_sim_metrics_total
    return exp.per_sim_round_errors[f"{error_metric.lower()}_{subset}"]


def collect_replicate_metrics(
    exp: DashboardExperimentData, error_metric: str
) -> dict[str, Sequence[float | None]]:
    """Each replicate's total hits, hit rate, and best label (unless target is discrete),
    and the final round's prediction metrics, with `error_metric` as error. A ranking
    metric is None for a replicate whose predictions cannot rank."""
    hits = [sum(n_hits) for n_hits in exp.per_sim_n_hits]
    metrics: dict[str, Sequence[float | None]] = {
        "total_hits": hits,
        "hit_rate": [
            n_hits / n_suggestions if n_suggestions else 0.0
            for n_hits, n_suggestions in zip(hits, exp.per_sim_n_suggestions)
        ],
    }
    if exp.per_sim_best_label is not None:
        metrics["best_label"] = exp.per_sim_best_label
    final_round_metrics = exp.per_sim_final_round_metrics or []
    for name in (final_round_metrics or [{}])[0]:
        if name in ("mae", "rmse") and name != error_metric.lower():
            continue
        key = "final_error" if name in ("mae", "rmse") else f"final_{name}"
        metrics[key] = [replicate[name] for replicate in final_round_metrics]
    return metrics


def compute_miscalibration(exp: DashboardExperimentData) -> dict[str, list[float]]:
    """Each replicate's mean distance between observed and expected coverage."""
    if exp.per_sim_calibration is None:
        return {}
    return {
        "miscalibration": [
            float(np.mean(np.abs(np.array(observed) - UNCERTAINTY_CALIBRATION_LEVELS)))
            for observed in exp.per_sim_calibration
        ]
    }


def build_replicate_frame(
    exps: list[DashboardExperimentData], error_metric: str
) -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                "metric": metric,
                "encoder": get_encoder_label(exp.embedder),
                "model": exp.model,
                "value": v,
            }
            for exp in exps
            for metric, values in collect_replicate_metrics(exp, error_metric).items()
            for v in values
            if v is not None
        ],
        schema=REPLICATE_SCHEMA,
    )


def pad_rounds(
    per_sim: Sequence[Sequence[float]], cumulative: bool, n_rounds: int
) -> np.ndarray:
    """Replicates by rounds. A replicate that stopped early keeps its final total in
    cumulative series and is NaN in the others."""
    padded = []
    for values in per_sim:
        values = np.cumsum(values).tolist() if cumulative else list(values)
        fill = values[-1] if cumulative and values else np.nan
        padded.append(values + [fill] * (n_rounds - len(values)))
    return np.array(padded, dtype=float)


def _average_per_round(
    per_sim: Sequence[Sequence[float]], cumulative: bool
) -> list[float]:
    """Per-round mean over replicates. Stopped replicates' totals are kept in cumulative series."""
    n_rounds = max(map(len, per_sim), default=0)
    return np.nanmean(pad_rounds(per_sim, cumulative, n_rounds), axis=0).tolist()


def build_rounds_frame(
    subset: list[DashboardExperimentData],
    per_sim: Callable[[DashboardExperimentData], Sequence[Sequence[float]] | None],
    cumulative: bool,
) -> pl.DataFrame:
    """Each campaign's mean per round, leaving out campaigns without the series."""
    return pl.DataFrame(
        [
            {
                "model": exp.model,
                "encoder": get_encoder_label(exp.embedder),
                "round": i + 1,
                "value": v,
            }
            for exp in subset
            if (runs := per_sim(exp)) is not None
            for i, v in enumerate(_average_per_round(runs, cumulative))
        ],
        schema=ROUNDS_SCHEMA,
    )


def build_calibration_frame(exps: list[DashboardExperimentData]) -> pl.DataFrame:
    """Observed coverage per calibration level, averaged over replicates of each campaign."""
    return pl.DataFrame(
        [
            {
                "model": exp.model,
                "encoder": get_encoder_label(exp.embedder),
                "expected": level,
                "observed": float(observed),
            }
            for exp in exps
            if exp.per_sim_calibration is not None
            for level, observed in zip(
                UNCERTAINTY_CALIBRATION_LEVELS, np.mean(exp.per_sim_calibration, axis=0)
            )
        ],
        schema={
            "model": pl.String,
            "encoder": pl.String,
            "expected": pl.Float64,
            "observed": pl.Float64,
        },
    )


def _describe_ndcg_cutoffs(exps: list[DashboardExperimentData], percentage: int) -> str:
    """The n of NDCG@percentage% over the experiments' replicates, as a value or a range."""
    ns = sorted(
        {
            percentage_cutoff(n_scored, percentage)
            for exp in exps
            for n_scored in exp.per_sim_final_round_scored
        }
    )
    return f"n = {ns[0]}" if ns[0] == ns[-1] else f"n = {ns[0]}–{ns[-1]}"


def get_metric_titles(error_metric: str) -> dict[str, str]:
    """Subplot title of each per-replicate metric, in display order."""
    return {
        "total_hits": "Total Hits",
        "hit_rate": "Hit Rate",
        "best_label": "Best Label",
        "final_error": error_metric,
        "final_spearman": "Spearman Correlation",
        "final_ndcg@10": "NDCG@10",
        "final_ndcg@96": "NDCG@96",
        "final_ndcg@1%": "NDCG@1%",
        "final_ndcg@10%": "NDCG@10%",
        "miscalibration": "Miscalibration",
    }


def get_dataset_metric_titles(
    exps: list[DashboardExperimentData], error_metric: str
) -> tuple[dict[str, str], dict[str, str]]:
    """Subplot titles of the hit metrics and of the final round's prediction metrics,
    specifying the dataset's optimization direction and NDCG cutoffs."""
    maximize = exps[0].summary["optimization_mode"] == "MAXIMIZE"
    titles = get_metric_titles(error_metric) | {
        "best_label": "Maximum Fitness Achieved"
        if maximize
        else "Minimum Label Achieved",
        "final_ndcg@1%": f"NDCG@1% ({_describe_ndcg_cutoffs(exps, 1)})",
        "final_ndcg@10%": f"NDCG@10% ({_describe_ndcg_cutoffs(exps, 10)})",
    }
    hits = ("total_hits", "hit_rate", "best_label")
    return (
        {metric: titles[metric] for metric in hits},
        {
            metric: title
            for metric, title in titles.items()
            if metric.startswith("final_")
        },
    )
