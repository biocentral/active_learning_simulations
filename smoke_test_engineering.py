"""Runs the runner's own `main()` against the live server, on SACAS9 only, with one replicate
of two 5-variant rounds, and every grid axis switched on.
"""

import argparse
import logging
import sys
import tempfile
from pathlib import Path

from biocentral_api import ActiveLearningModelType, CommonEmbedder

import run_simulations_engineering as grid
from biocentral_al_sim.datasets import ALSimulatorDataset
from biocentral_al_sim.results import ActiveLearningMultipleSimulationResult
from biocentral_al_sim.settings import (
    CampaignSettings,
    SampleAroundMeasured,
    SampleFromPool,
)

logger = logging.getLogger("smoke_test_engineering")

SMOKE = CampaignSettings(
    n_start=10,
    n_suggestions_per_iteration=5,
    n_iterations=2,
    n_replicates=1,
)
EMBEDDERS = [CommonEmbedder.ONE_HOT_ENCODING, CommonEmbedder.ESM2_8M]
STRATEGIES = [
    SampleFromPool(n_candidates_per_iteration=100),
    SampleAroundMeasured(n_candidates_per_iteration=100),
]
LANDSCAPE_METRICS = {
    "mae",
    "rmse",
    "spearman",
    "ndcg_10",
    "ndcg_96",
    "ndcg_1pct",
    "ndcg_10pct",
}


def evaluation_problems(name: str, replicate) -> list[str]:
    """Every round was evaluated on each set a model campaign evaluates."""
    result = replicate.simulation_result
    targets = {"candidates", "picked"}
    if replicate.al_campaign_config.model_type != ActiveLearningModelType.RANDOM:
        targets |= {"train", "validation", "landscape"}
    rounds = range(1, len(result.iteration_results) + 1)
    expected = {(target, round_) for target in targets for round_ in rounds}
    found = {(e.target, e.iteration) for e in result.evaluations}

    problems = []
    if found != expected:
        problems.append(f"{name}: evaluations differ by {sorted(found ^ expected)}")
    for evaluation in result.evaluations:
        names = {metric.name for metric in evaluation.metrics}
        if evaluation.target == "landscape" and names != LANDSCAPE_METRICS:
            problems.append(f"{name}: landscape metrics {sorted(names)}")
    return problems


def checkpoint_problems(name: str, replicate, directory: Path) -> list[str]:
    """The last round's model of a model campaign was saved."""
    if replicate.al_campaign_config.model_type == ActiveLearningModelType.RANDOM:
        return []
    saved = directory / f"seed{replicate.al_campaign_config.seed}"
    missing = [
        file for file in ("out.json", "al_bundle.json") if not (saved / file).exists()
    ]
    if not list(saved.glob("*.safetensors")):
        missing.append("a checkpoint")
    return [f"{name}: {saved} lacks {', '.join(missing)}"] if missing else []


def run(results_dir: Path, jobs: int) -> int:
    # main() reads this module global at call time.
    grid.RESULTS_DIR = results_dir
    variants = [
        grid.engineering_settings(SMOKE, delta, strategy)
        for delta in (False, True)
        for strategy in STRATEGIES
    ]

    status = grid.main(
        variants,
        datasets=[ALSimulatorDataset.COMBINGYM_SACAS9],
        embedders=EMBEDDERS,
        model_types=list(ActiveLearningModelType),
        jobs=jobs,
    )

    experiments = sorted(results_dir.glob("al_eng_*"))
    # Per candidate source: onehot x 3 models, esm2-8M x 2 learned models, x 2 deltas.
    expected = 2 * (3 + 2 + 2)
    problems = []
    if len(experiments) != expected:
        problems.append(f"expected {expected} experiments, found {len(experiments)}")
    budget = SMOKE.max_labels_budget
    for path in experiments:
        result = ActiveLearningMultipleSimulationResult.from_directory(path)
        replicates = result.simulation_results
        if len(replicates) != SMOKE.n_replicates:
            problems.append(f"{path.name}: {len(replicates)} replicates")
        for replicate in replicates:
            measured = replicate.n_measured()
            if not 0 < measured <= budget:
                problems.append(f"{path.name}: measured {measured} of {budget}")
            problems += evaluation_problems(path.name, replicate)
            problems += checkpoint_problems(
                path.name, replicate, results_dir / "checkpoints" / path.name
            )

    for problem in problems:
        logger.error(problem)
    if status or problems:
        logger.error("Smoke test FAILED; results kept in %s", results_dir)
        return 1
    logger.info(
        "Smoke test passed: %d experiments in %s", len(experiments), results_dir
    )
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Where to write results; default a fresh temporary directory",
    )
    parser.add_argument("--jobs", type=int, default=2, metavar="N")
    args = parser.parse_args()
    results_dir = args.results_dir or Path(tempfile.mkdtemp(prefix="al_smoke_"))
    sys.exit(run(results_dir, args.jobs))
