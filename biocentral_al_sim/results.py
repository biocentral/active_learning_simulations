from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any, Literal

import polars as pl
from biocentral_api import (
    ActiveLearningEngineeringCampaignConfig,
    ActiveLearningEngineeringSimulationConfig,
    ActiveLearningModelType,
    ActiveLearningOptimizationMode,
    ActiveLearningScreeningCampaignConfig,
    ActiveLearningScreeningSimulationConfig,
    ActiveLearningScreeningSimulationResult,
    SequenceData,
)
from pydantic import BaseModel, Discriminator, Tag, TypeAdapter

from .datasets import ALSimulatorDataset
from .splits import ALSimulatorSplit

# The server's simulation config requires at least three pool sequences, but the pool is
# not saved with a result.
PLACEHOLDER_POOL = [
    SequenceData(seq_id="Dummy1", seq="MDUMMY").model_dump(),
    SequenceData(seq_id="Dummy2", seq="ADUMMY").model_dump(),
    SequenceData(seq_id="Dummy3", seq="GDUMMY").model_dump(),
]
# `prediction` is a string because discrete targets predict class labels
SCORE_SCHEMA = {
    "iteration": pl.Int32,
    "entity_id": pl.String,
    "prediction": pl.String,
    "uncertainty": pl.Float64,
    "score": pl.Float64,
}


def replicate_path(directory: Path, seed: int) -> Path:
    """Metadata file of the replicate run on `seed`, which exists once the replicate is saved."""
    return directory / f"seed{seed}.json"


class ActiveLearningSingleSimulationResult(BaseModel):
    """One simulated campaign; subclassed per campaign type.

    An experiment's replicates are saved in one directory, each as `seed<N>.json` and
    `seed<N>.parquet`, see `save`.
    """

    dataset_id: ALSimulatorDataset
    # Results written before splits existed are all full-pool runs
    split_id: ALSimulatorSplit = ALSimulatorSplit.FULL_POOL
    al_campaign_config: (
        ActiveLearningScreeningCampaignConfig | ActiveLearningEngineeringCampaignConfig
    )
    al_simulation_config: (
        ActiveLearningScreeningSimulationConfig
        | ActiveLearningEngineeringSimulationConfig
    )
    simulation_result: ActiveLearningScreeningSimulationResult
    # Results written before commits were recorded have none
    commits: dict[str, str | None] | None = None

    def save(self, directory: Path) -> None:
        """Save the replicate in `directory`.

        The per-candidate scores make up nearly all of a result's size, so they go to
        Parquet and everything else to JSON. Both files are written atomically, the JSON
        last: it exists only for a complete replicate.
        """
        seed = self.al_campaign_config.seed
        directory.mkdir(parents=True, exist_ok=True)
        scores = pl.DataFrame(
            [
                (r.iteration, s.entity_id, s.prediction, s.uncertainty, s.score)
                for r in self.simulation_result.iteration_results or []
                for s in r.results
            ],
            schema=SCORE_SCHEMA,
            orient="row",
        )
        metadata = self.model_dump_json(
            exclude={
                # The pool would make every replicate as large as the dataset
                "al_simulation_config": {"simulation_data"},
                "simulation_result": {
                    # The final model is saved next to the results, so it need not make them larger
                    "final_model": True,
                    "iteration_results": {"__all__": {"results"}},
                },
            }
        )
        parquet_path = directory / f"seed{seed}.parquet"
        parquet_tmp = parquet_path.with_name(parquet_path.name + ".tmp")
        scores.write_parquet(parquet_tmp)
        parquet_tmp.replace(parquet_path)
        json_path = replicate_path(directory, seed)
        json_tmp = json_path.with_name(json_path.name + ".tmp")
        json_tmp.write_text(metadata)
        json_tmp.replace(json_path)

    @classmethod
    def load(
        cls, directory: Path, seed: int, scores: bool = True
    ) -> ActiveLearningSingleSimulationResult:
        """Load the replicate run on `seed` from `directory`, as its saved subclass.

        Args:
            scores: Whether to read the per-candidate scores. Without them, every round's
                `results` is empty, which suffices to read a replicate's configuration.
        """
        data = json.loads(replicate_path(directory, seed).read_text())
        data["al_simulation_config"]["simulation_data"] = PLACEHOLDER_POOL
        by_round = (
            pl.read_parquet(directory / f"seed{seed}.parquet").partition_by(
                "iteration", as_dict=True, include_key=False, maintain_order=True
            )
            if scores
            else {}
        )
        for iteration in data["simulation_result"].get("iteration_results") or []:
            rows = by_round.get((iteration["iteration"],))
            iteration["results"] = [] if rows is None else rows.to_dicts()
        return SINGLE_SIMULATION_RESULT.validate_python(data)

    def get_total_number_of_suggestions(self):
        return sum(
            [
                len(it_res.suggestions)
                for it_res in self.simulation_result.iteration_results
            ]
        )

    def is_success(self):
        required_n_hits = self.al_simulation_config.stopping_config.n_hits
        if required_n_hits is None:
            return False  # No hit threshold to measure success against
        return (
            sum(map(len, self.simulation_result.iteration_hits or []))
            >= required_n_hits
        )

    def n_hits_found(self) -> int:
        return sum(map(len, self.simulation_result.iteration_hits or []))

    def n_measured(self) -> int:
        """Variants the campaign actually had labelled, excluding the starting set.

        Raises:
            ValueError: If the result has rounds but no iteration results to count.
        """
        per_round = self.simulation_result.iteration_results or []
        if self.simulation_result.iteration_hits and not per_round:
            raise ValueError("Result has rounds but no iteration results to count")
        return sum(len(result.suggestions or []) for result in per_round)

    def hit_rate(self) -> float | None:
        """Fraction of measured variants that turned out to be hits.

        Threshold-free, so it stays meaningful when no hit target is configured and the
        campaign spends its whole budget. None when nothing was measured.
        """
        measured = self.n_measured()
        return self.n_hits_found() / measured if measured else None

    def label(self) -> str:
        seed = self.al_campaign_config.seed
        model_type = getattr(
            self.al_campaign_config.model_type,
            "value",
            self.al_campaign_config.model_type,
        )
        label = f"seed={seed} | {model_type}"
        if self.al_simulation_config.stopping_config.n_hits is None:
            return label
        return f"{label} | success={self.is_success()}"


class ActiveLearningScreeningSingleSimulationResult(
    ActiveLearningSingleSimulationResult
):
    path: Literal["screening"] = "screening"
    al_campaign_config: ActiveLearningScreeningCampaignConfig
    al_simulation_config: ActiveLearningScreeningSimulationConfig


class ActiveLearningEngineeringSingleSimulationResult(
    ActiveLearningSingleSimulationResult
):
    path: Literal["engineering"] = "engineering"
    al_campaign_config: ActiveLearningEngineeringCampaignConfig
    al_simulation_config: ActiveLearningEngineeringSimulationConfig


def _result_kind(value: Any) -> str:
    """Campaign type of a result given as saved data or as an instance."""
    # Results written before engineering simulations existed are all screening runs
    return value.get("path", "screening") if isinstance(value, dict) else value.path


# Loading picks the subclass by `path`, which also gives it the matching config types
SINGLE_SIMULATION_RESULT = TypeAdapter(
    Annotated[
        Annotated[ActiveLearningScreeningSingleSimulationResult, Tag("screening")]
        | Annotated[
            ActiveLearningEngineeringSingleSimulationResult, Tag("engineering")
        ],
        Discriminator(_result_kind),
    ]
)


class ActiveLearningMultipleSimulationResult:
    def __init__(self, simulation_results: list[ActiveLearningSingleSimulationResult]):
        self.simulation_results = simulation_results
        self._validate()

    def _validate(self):
        results = self.simulation_results
        first_result = results[0]
        for result in results:
            assert (
                first_result.al_campaign_config.embedder_name
                == result.al_campaign_config.embedder_name
            ), "Embedder config must be the same"
            assert (
                first_result.al_campaign_config.optimization_mode
                == result.al_campaign_config.optimization_mode
            ), "Optimization mode must be the same"
            assert (
                first_result.al_simulation_config.stopping_config.n_hits
                == result.al_simulation_config.stopping_config.n_hits
            ), "Simulation configs must be the same"
            assert first_result.dataset_id == result.dataset_id, (
                "Dataset ID must be the same"
            )
            assert first_result.split_id == result.split_id, "Split ID must be the same"
            assert len(first_result.simulation_result.potential_hits) == len(
                result.simulation_result.potential_hits
            ), "Potential hits must be the same"

    @classmethod
    def from_directory(cls, directory: Path) -> ActiveLearningMultipleSimulationResult:
        """Load the replicates saved in `directory`, in order of their seeds."""
        seeds = sorted(
            int(path.stem.removeprefix("seed")) for path in directory.glob("seed*.json")
        )
        return cls(
            [
                ActiveLearningSingleSimulationResult.load(directory, seed)
                for seed in seeds
            ]
        )

    def dataset_id(self) -> ALSimulatorDataset:
        return self.simulation_results[0].dataset_id

    def split_id(self) -> ALSimulatorSplit:
        return self.simulation_results[0].split_id

    def embedder_name(self) -> str:
        return self.simulation_results[0].al_campaign_config.embedder_name

    def model_type(self) -> ActiveLearningModelType:
        return self.simulation_results[0].al_campaign_config.model_type

    def potential_hits(self) -> list[str]:
        return self.simulation_results[0].simulation_result.potential_hits

    def get_aggregated_hits(self):
        return sum(
            [
                sum(list(map(len, ssr.simulation_result.iteration_hits or [])))
                for ssr in self.simulation_results
            ]
        )

    def __get_aggreged_unique_hits(self):
        raise NotImplementedError  # TODO Needs to use the simulation dataset

    def get_aggregated_number_of_suggestions(self):
        return sum(
            [ssr.get_total_number_of_suggestions() for ssr in self.simulation_results]
        )

    def _percent_successful(self):
        return (
            sum([1 for ssr in self.simulation_results if ssr.is_success()])
            / len(self.simulation_results)
            * 100
        )

    def mean_hit_rate(self) -> float | None:
        rates = [
            rate
            for rate in (ssr.hit_rate() for ssr in self.simulation_results)
            if rate is not None
        ]
        return sum(rates) / len(rates) if rates else None

    def print_stats(self):
        print(f"Summary over {len(self.simulation_results)} simulations:")
        print(f"Percent successful: {self._percent_successful()}%")
        measured = [ssr.n_measured() for ssr in self.simulation_results]
        hits = [ssr.n_hits_found() for ssr in self.simulation_results]
        rate = self.mean_hit_rate()
        print(
            f"Mean hits: {sum(hits) / len(hits):.1f} of {sum(measured) / len(measured):.0f} "
            f"measured | mean hit rate: {'n/a' if rate is None else f'{rate:.2%}'}"
        )

    def summary(self) -> dict:
        """Return a small dict of summary values for the dashboard header."""
        first = self.simulation_results[0]
        is_discrete = (
            first.al_campaign_config.optimization_mode
            == ActiveLearningOptimizationMode.DISCRETE
        )
        return {
            "embedder_name": first.al_campaign_config.embedder_name,
            "model_type": getattr(
                first.al_campaign_config.model_type,
                "value",
                first.al_campaign_config.model_type,
            ),
            "optimization_mode": getattr(
                first.al_campaign_config.optimization_mode,
                "value",
                first.al_campaign_config.optimization_mode,
            ),
            "n_simulations": len(self.simulation_results),
            "n_successful": sum(
                1 for ssr in self.simulation_results if ssr.is_success()
            ),
            "n_hits_threshold": first.al_simulation_config.stopping_config.n_hits,
            "is_discrete": is_discrete,
            # Engineering configs have no discrete targets, as they never classify
            "discrete_targets": (
                first.al_campaign_config.discrete_targets if is_discrete else None
            ),
        }


class ActiveLearningSimulationComparer:
    pass  # TODO
