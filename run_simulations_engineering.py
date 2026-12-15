"""Runs engineering experiments

Usage: uv run python run_simulations_engineering.py configs/engineering.yaml
(fields: biocentral_al_sim.settings.EngineeringGrid)

Starting variants always contain WT plus randomly drawn variants

Each experiment's replicates are saved in a directory under RESULTS_DIR, named by the
CampaignSettings fingerprint (see `ActiveLearningSingleSimulationResult.save`)

Each replicate also saves the last round's model under
RESULTS_DIR/checkpoints/<result directory>/seed<N>/ (not for the random baseline)
"""

import json
import logging
import subprocess
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import timedelta
from itertools import product
from pathlib import Path
from queue import Queue
from time import monotonic
from urllib.request import urlopen

from biocentral_api import ActiveLearningModelType, CommonEmbedder
from rich.logging import RichHandler
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    ProgressColumn,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.text import Text

from biocentral_al_sim.datasets import ALSimulatorDataset
from biocentral_al_sim.paths import RESULTS_DIR
from biocentral_al_sim.results import (
    ActiveLearningMultipleSimulationResult,
    ActiveLearningSingleSimulationResult,
    replicate_path,
)
from biocentral_al_sim.settings import (
    ActiveLearningFixedBaseConfig,
    CampaignSettings,
    EngineeringCampaignSettings,
    EngineeringGrid,
    MutationGenerationStrategy,
    SampleAroundMeasured,
    load_grid,
)
from biocentral_al_sim.simulators import (
    ActiveLearningEngineeringSimulator,
    biocentral_api,
    profile_summary,
)
from biocentral_al_sim.splits import (
    AllOf,
    ALSimulatorSplitDefinition,
    AnyOf,
    MutationCount,
    RandomSample,
    SelectorSplit,
)

logger = logging.getLogger("run_simulations_engineering")

EMBEDDERS = [
    CommonEmbedder.ONE_HOT_ENCODING.value,
    CommonEmbedder.LENGTH_EMBEDDER.value,
    CommonEmbedder.RANDOM_EMBEDDER.value,
    CommonEmbedder.BLOSUM62.value,
    CommonEmbedder.ESM2_8M.value,
    CommonEmbedder.ESM2_650M.value,
    CommonEmbedder.ProtT5.value,
]
# These don't make sense with delta embeddings
# length & random embedder don't have residue level
# one-hot & BLOSUM62 get constant shift without any residue information
BASELINE_EMBEDDERS = {
    CommonEmbedder.ONE_HOT_ENCODING.value,
    CommonEmbedder.LENGTH_EMBEDDER.value,
    CommonEmbedder.RANDOM_EMBEDDER.value,
    CommonEmbedder.BLOSUM62.value,
}
MODEL_TYPES = [
    ActiveLearningModelType.RANDOM,
    ActiveLearningModelType.GAUSSIAN_PROCESS,
    ActiveLearningModelType.FNN_MCD,
]
# Only needs to run once
RANDOM_BASELINE_EMBEDDER = CommonEmbedder.ONE_HOT_ENCODING.value


def engineering_settings(
    settings: CampaignSettings,
    use_delta_embeddings: bool,
    strategy: MutationGenerationStrategy,
) -> EngineeringCampaignSettings:
    return EngineeringCampaignSettings(
        **settings.model_dump(),
        use_delta_embeddings=use_delta_embeddings,
        mutation_generation_strategy=strategy,
    )


def starting_set(
    dataset_id: ALSimulatorDataset, pool, n_start: int, seed: int
) -> list[str]:
    """Wildtype plus `n_start - 1` variants drawn from the whole pool."""
    definition = ALSimulatorSplitDefinition(
        description=f"Wild type plus {n_start - 1} variants drawn from the whole pool.",
        strategy=SelectorSplit(
            selector=AnyOf(
                selectors=[
                    MutationCount(max_mutations=0),
                    AllOf(
                        selectors=[
                            MutationCount(min_mutations=1),
                            RandomSample(n=n_start - 1, seed=seed),
                        ]
                    ),
                ]
            )
        ),
    )
    _, assignment = definition.resolve(
        pool, explicit_reference=dataset_id.reference_sequence()
    )
    return assignment.train_ids


def result_dir_name(
    dataset_id: ALSimulatorDataset,
    embedder_name: str,
    model_type: ActiveLearningModelType,
    settings: EngineeringCampaignSettings,
) -> str:
    """Name of an experiment's result directory."""
    delta = "_delta" if settings.use_delta_embeddings else ""
    strategy = settings.mutation_generation_strategy
    # The fingerprint already separates the arms; the tag is so a directory listing reads
    generated = (
        f"_gen{strategy.n_substitutions}"
        if isinstance(strategy, SampleAroundMeasured)
        else ""
    )
    return (
        f"al_eng_{dataset_id.name}_{embedder_name.replace('/', '-')}"
        f"_{model_type.value}{delta}{generated}"
        f"_{settings.fingerprint()}"
    )


def run_experiment(
    dataset_id: ALSimulatorDataset,
    embedder_name: str,
    model_type: ActiveLearningModelType,
    settings: EngineeringCampaignSettings,
    show_progress: bool = True,
    on_replicate: Callable[[int], None] | None = None,
    commits: dict[str, str | None] | None = None,
) -> ActiveLearningMultipleSimulationResult:
    """Run one experiment over `settings.n_replicates` replicates, skipping those already saved.

    Args:
        show_progress: Print each replicate and show the client's progress bar.
        on_replicate: Called with the replicate index as each replicate starts.
        commits: Recorded on each replicate this call runs.

    Returns:
        The first `settings.n_replicates` replicates' results, saved under `result_dir_name`.
    """
    save_dir = Path(RESULTS_DIR) / result_dir_name(
        dataset_id, embedder_name, model_type, settings
    )
    # Replicate i always runs on seed first_seed + i
    seeds = [settings.first_seed + i for i in range(settings.n_replicates)]
    missing = [seed for seed in seeds if not replicate_path(save_dir, seed).exists()]
    if missing:
        pool = dataset_id.pool()
        definition = dataset_id.definition()
    for seed in missing:
        replicate = seed - settings.first_seed
        draw_seed = seed if settings.redraw_start_set else settings.first_seed
        base_config = ActiveLearningFixedBaseConfig(
            dataset_id=dataset_id,
            simulation_data=pool,
            settings=settings,
            start_ids=starting_set(dataset_id, pool, settings.n_start, draw_seed),
            optimization_mode=definition.optimization_mode,
            target_lb=definition.target_lb,
            target_ub=definition.target_ub,
            target_value=definition.target_value,
            discrete_targets=definition.discrete_targets,
        )
        if on_replicate is not None:
            on_replicate(replicate)
        if show_progress:
            logger.info(
                "Replicate %d/%d (campaign seed %d, draw seed %d)",
                replicate + 1,
                settings.n_replicates,
                seed,
                draw_seed,
            )
        # The random baseline has no model to keep
        checkpoint_dir = (
            None
            if model_type == ActiveLearningModelType.RANDOM
            else Path(RESULTS_DIR) / "checkpoints" / save_dir.name / f"seed{seed}"
        )
        result = ActiveLearningEngineeringSimulator(base_config).run_replicate(
            model_type=model_type,
            embedder_name=embedder_name,
            seed=seed,
            show_progress=show_progress,
            checkpoint_dir=checkpoint_dir,
        )
        result.commits = commits
        # Saved right away, so an interrupted experiment keeps its finished replicates
        result.save(save_dir)

    multi = ActiveLearningMultipleSimulationResult(
        [ActiveLearningSingleSimulationResult.load(save_dir, seed) for seed in seeds]
    )
    if show_progress and missing:
        multi.print_stats()
    return multi


def git_commit(repo: Path) -> str:
    """Full hash of the commit checked out in `repo`, plus `-dirty` if tracked files
    have uncommitted changes."""
    describe = ["describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"]
    return subprocess.run(
        ["git", "-C", str(repo), *describe], capture_output=True, text=True, check=True
    ).stdout.strip()


def get_current_commits() -> dict[str, str | None]:
    """Get commits of the code running the simulations.

    `active_learning` is this repo's checkout, `server` the commit the server's
    Docker image was built from (as its `/health` endpoint reports it).
    """
    server_url = next(
        url for url, healthy, _ in biocentral_api().get_health_status() if healthy
    )
    with urlopen(f"{server_url}/health") as response:
        server_commit = json.load(response).get("commit")
    commits = {
        "active_learning": git_commit(Path(__file__).parent),
        "server": server_commit,
    }
    logger.info("Commits: %s", commits)
    return commits


SHORT_EMBEDDER = {
    "one_hot_encoding": "onehot",
    "length_embedder": "length",
    "random_embedder": "random",
    "blosum62": "blosum",
    "facebook/esm2_t6_8M_UR50D": "esm2-8M",
    "facebook/esm2_t33_650M_UR50D": "esm2-650M",
    "Rostlab/prot_t5_xl_uniref50": "protT5",
}


Combination = tuple[
    EngineeringCampaignSettings, ALSimulatorDataset, str, ActiveLearningModelType
]


def _label(combination: Combination) -> str:
    """Progress row label in rich markup: dataset, embedder, model type and throughput."""
    settings, dataset_id, embedder_name, model_type = combination
    return (
        f"[cyan]{dataset_id.name.replace('COMBINGYM_', '')}[/]"
        f" [magenta]{SHORT_EMBEDDER.get(embedder_name, embedder_name)}[/]"
        f" [yellow]{model_type.value}[/] [dim]{settings.regime}[/]"
    )


@contextmanager
def _borrowed(slots: "Queue[int]"):
    """Hand a display row to a worker thread for the duration of one experiment."""
    slot = slots.get()
    try:
        yield slot
    finally:
        slots.put(slot)


class StepElapsedColumn(ProgressColumn):
    """Time spent on the current step.

    `TimeElapsedColumn` measures the whole task, which for a grid row spans every
    replicate. This one restarts whenever `step_started` is refreshed.
    """

    def render(self, task) -> Text:
        started = task.fields.get("step_started")
        if started is None:
            return Text("")
        return Text(str(timedelta(seconds=int(monotonic() - started))), style="cyan")


def _progress() -> Progress:
    return Progress(
        TextColumn("[progress.description]{task.description}"),
        TextColumn("{task.fields[step]}", style="dim"),
        StepElapsedColumn(),
        SpinnerColumn(style="cyan"),
        BarColumn(
            bar_width=None,
            style="grey30",
            complete_style="green",
            finished_style="bright_green",
        ),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        expand=True,
    )


def main(
    settings: list[EngineeringCampaignSettings],
    datasets: list[ALSimulatorDataset],
    embedders: list[CommonEmbedder],
    model_types: list[ActiveLearningModelType],
    jobs: int = 1,
) -> int:
    """Run each campaign setting on every dataset, embedder and model type, skipping saved results.

    Args:
        settings: Campaign settings to run.
        datasets: Datasets to run.
        embedders: Embedders to run.
        model_types: Surrogate models to run.
        jobs: Experiments run concurrently.

    Returns:
        Exit code: 0 if every experiment succeeded, 1 otherwise.
    """
    embedder_names = [embedder.value for embedder in embedders]
    combinations = [
        (settings, dataset_id, embedder_name, model_type)
        for settings in settings
        for dataset_id in datasets
        for embedder_name in embedder_names
        for model_type in model_types
        # Delta embeddings add nothing for the baseline embedders
        if not (settings.use_delta_embeddings and embedder_name in BASELINE_EMBEDDERS)
        and (
            model_type != ActiveLearningModelType.RANDOM
            or (
                embedder_name == RANDOM_BASELINE_EMBEDDER
                and not settings.use_delta_embeddings
            )
        )
    ]
    total = len(combinations)
    failures: list[tuple[str, str]] = []

    def name_of(combination: Combination) -> str:
        settings, dataset_id, embedder_name, model_type = combination
        return result_dir_name(dataset_id, embedder_name, model_type, settings)

    # The health check also warms the cached client before any worker starts
    commits = get_current_commits()

    with _progress() as progress:
        regimes = ", ".join(dict.fromkeys(settings.regime for settings in settings))
        overall = progress.add_task(
            f"[bold]grid[/] [dim]{regimes}[/]", total=total, step="", step_started=None
        )
        # Create one row row per concurrent job
        # from the start so display height doesn't change
        rows = [
            progress.add_task(
                "idle", total=1, visible=False, step="", step_started=None
            )
            for _ in range(jobs)
        ]
        slots: Queue[int] = Queue()
        for index in range(jobs):
            slots.put(index)

        def run_one(combination: Combination) -> None:
            settings = combination[0]
            with _borrowed(slots) as slot:
                row, label = rows[slot], _label(combination)
                progress.reset(
                    row,
                    total=settings.n_replicates,
                    description=label,
                    visible=True,
                    step="",
                    step_started=None,
                )
                try:
                    run_experiment(
                        *combination[1:],
                        settings,
                        # The client's own bar cannot share a terminal with this display.
                        show_progress=False,
                        commits=commits,
                        on_replicate=lambda index: progress.update(
                            row,
                            completed=index,
                            step=f"replicate {index + 1}/{settings.n_replicates}",
                            step_started=monotonic(),
                        ),
                    )
                    progress.update(row, completed=settings.n_replicates)
                finally:
                    progress.update(row, visible=False)

        with ThreadPoolExecutor(max_workers=jobs) as pool:
            futures = {pool.submit(run_one, c): c for c in combinations}
            for future in as_completed(futures):
                name = name_of(futures[future])
                try:
                    future.result()
                except Exception as error:  # noqa: BLE001
                    failures.append((name, repr(error)))
                    logger.error("FAILED %s: %r", name, error)
                progress.advance(overall)

    done = total - len(failures)
    logger.info(profile_summary())
    logger.info("Grid finished: %d/%d succeeded", done, total)
    for name, error in failures:
        logger.error("FAILED %s: %s", name, error)
    return 1 if failures else 0


if __name__ == "__main__":
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[RichHandler(show_path=False)],
    )
    if len(sys.argv) != 2:
        raise SystemExit(f"Usage: {sys.argv[0]} CONFIG.yaml")
    grid = load_grid(Path(sys.argv[1]), EngineeringGrid)
    replicates = (
        {} if grid.n_replicates is None else {"n_replicates": grid.n_replicates}
    )
    variants = [
        engineering_settings(
            throughput.campaign_settings(
                redraw_start_set=grid.redraw_start_set, **replicates
            ),
            delta,
            strategy,
        )
        for throughput, delta, strategy in product(
            grid.throughputs, grid.delta_embeddings, grid.mutation_generation_strategies
        )
    ]
    raise SystemExit(
        main(
            variants,
            datasets=grid.datasets,
            embedders=grid.embedders,
            model_types=grid.model_types,
            jobs=grid.jobs,
        )
    )
