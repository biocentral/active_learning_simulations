"""Runs screening experiments: every screening dataset with every embedder and model type.

Usage: uv run python run_simulations_screening.py configs/screening.yaml
(fields: biocentral_al_sim.settings.ScreeningGrid)

Each round ranks the unlabelled pool and measures the top suggestions; the server draws the
starting set. Result JSON filenames are named by the CampaignSettings fingerprint, and a saved
experiment only runs its missing replicates. Afterwards, each dataset and embedder gets a 2D
PCA projection for the dashboard.
"""

import logging
from pathlib import Path

from biocentral_api import ActiveLearningModelType
from biotrainer_core.input_files import read_FASTA

from biocentral_al_sim.datasets import ALSimulatorDataset
from biocentral_al_sim.paths import PROJECTIONS_DIR, RESULTS_DIR
from biocentral_al_sim.results import ActiveLearningMultipleSimulationResult
from biocentral_al_sim.settings import CampaignSettings, ScreeningGrid, load_grid
from biocentral_al_sim.simulators import biocentral_api, get_simulator
from run_simulations_engineering import (
    EMBEDDERS,
    MODEL_TYPES,
    RANDOM_BASELINE_EMBEDDER,
    get_current_commits,
)

logger = logging.getLogger("run_simulations_screening")


def result_file_name(
    dataset_id: ALSimulatorDataset,
    embedder_name: str,
    model_type: ActiveLearningModelType,
    settings: CampaignSettings,
) -> str:
    """Name of an experiment's result file."""
    return (
        f"al_sim_{dataset_id.name}_{embedder_name.replace('/', '-')}"
        f"_{model_type.value}_{settings.fingerprint()}.json"
    )


def run_experiment(
    dataset_id: ALSimulatorDataset,
    embedder_name: str,
    model_type: ActiveLearningModelType,
    settings: CampaignSettings,
    commits: dict[str, str | None],
) -> None:
    """Run and save one experiment's `settings.n_replicates` replicates, skipping those
    already saved."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    save_path = RESULTS_DIR / result_file_name(
        dataset_id, embedder_name, model_type, settings
    )
    # Replicate i always runs on seed first_seed + i, so a saved file holds a prefix of them
    done = (
        ActiveLearningMultipleSimulationResult.from_json(save_path).simulation_results
        if save_path.exists()
        else []
    )
    if len(done) >= settings.n_replicates:
        return

    simulator = get_simulator(dataset_id, settings=settings)
    for replicate in range(len(done), settings.n_replicates):
        logger.info(
            "%s (%s): replicate %d/%d",
            save_path.name,
            settings.regime,
            replicate + 1,
            settings.n_replicates,
        )
        result = simulator.run_replicate(
            model_type=model_type,
            embedder_name=embedder_name,
            seed=settings.first_seed + replicate,
            show_progress=False,
        )
        result.commits = commits
        done.append(result)
    ActiveLearningMultipleSimulationResult(done).save(save_path)


def create_projection(dataset_id: ALSimulatorDataset, embedder_name: str) -> None:
    """Save the 2D PCA projection of a dataset's embeddings, unless saved already."""
    path = (
        PROJECTIONS_DIR
        / f"projection_result_{dataset_id.name}_{embedder_name.replace('/', '-')}.json"
    )
    if path.exists():
        return
    projection = (
        biocentral_api()
        .project(
            embedder_name=embedder_name,
            method="pca",
            sequence_data=read_FASTA(dataset_id.to_path()),
            projection_config={"n_components": "2"},
        )
        .run()
    )
    PROJECTIONS_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(projection.model_dump_json())
    logger.info("Saved %s", path)


def main(settings: list[CampaignSettings], datasets: list[ALSimulatorDataset]) -> int:
    """Run each campaign setting on every dataset, embedder and model type, then project
    each dataset per embedder, skipping saved results.

    Returns:
        Exit code: 0 if every experiment and projection succeeded, 1 otherwise.
    """
    commits = get_current_commits()
    failures = []
    for dataset_id in datasets:
        for embedder_name in EMBEDDERS:
            for model_type in MODEL_TYPES:
                # The random model ignores its embedder, so it runs once
                if (
                    model_type == ActiveLearningModelType.RANDOM
                    and embedder_name != RANDOM_BASELINE_EMBEDDER
                ):
                    continue
                for campaign in settings:
                    name = result_file_name(
                        dataset_id, embedder_name, model_type, campaign
                    )
                    try:
                        run_experiment(
                            dataset_id, embedder_name, model_type, campaign, commits
                        )
                    except Exception as error:  # noqa: BLE001
                        failures.append(name)
                        logger.error("FAILED %s: %r", name, error)
            try:
                create_projection(dataset_id, embedder_name)
            except Exception as error:  # noqa: BLE001
                failures.append(f"projection {dataset_id.name} {embedder_name}")
                logger.error(
                    "FAILED projection %s %s: %r", dataset_id.name, embedder_name, error
                )

    logger.info("Screening grid finished with %d failures", len(failures))
    return 1 if failures else 0


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if len(sys.argv) != 2:
        raise SystemExit(f"Usage: {sys.argv[0]} CONFIG.yaml")
    grid = load_grid(Path(sys.argv[1]), ScreeningGrid)
    replicates = (
        {} if grid.n_replicates is None else {"n_replicates": grid.n_replicates}
    )
    settings = [
        throughput.campaign_settings(**replicates) for throughput in grid.throughputs
    ]
    raise SystemExit(main(settings, datasets=grid.datasets))
