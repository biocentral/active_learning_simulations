from __future__ import annotations

import json
from pathlib import Path
from typing import ClassVar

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
from pydantic import BaseModel

from .datasets import ALSimulatorDataset
from .splits import ALSimulatorSplit


class ActiveLearningSingleSimulationResult:
    """One simulated campaign; subclassed per campaign type."""

    # Saved with the result, so loading can pick the subclass and its config types back
    path: ClassVar[str]
    campaign_config_cls: ClassVar[type[BaseModel]]
    simulation_config_cls: ClassVar[type[BaseModel]]

    def __init__(
        self,
        dataset_id: ALSimulatorDataset,
        al_campaign_config: ActiveLearningScreeningCampaignConfig
        | ActiveLearningEngineeringCampaignConfig,
        al_simulation_config: ActiveLearningScreeningSimulationConfig
        | ActiveLearningEngineeringSimulationConfig,
        simulation_result: ActiveLearningScreeningSimulationResult,
        split_id: ALSimulatorSplit = ALSimulatorSplit.FULL_POOL,
        commits: dict[str, str | None] | None = None,
    ):
        self.dataset_id = dataset_id
        self.al_campaign_config = al_campaign_config
        self.al_simulation_config = al_simulation_config
        self.simulation_result = simulation_result
        self.split_id = split_id
        self.commits = commits

    def get_total_number_of_suggestions(self):
        return sum(
            [
                len(it_res.suggestions)
                for it_res in self.simulation_result.iteration_results
            ]
        )

    def model_dump_json(self):
        """Serialize to JSON string"""
        return json.dumps(
            {
                "dataset_id": self.dataset_id.value,
                "split_id": self.split_id.value,
                "path": self.path,
                "al_campaign_config": json.loads(
                    self.al_campaign_config.model_dump_json()
                ),
                "al_simulation_config": json.loads(
                    self.al_simulation_config.model_dump_json()
                ),
                "simulation_result": json.loads(
                    self.simulation_result.model_dump_json()
                ),
                "commits": self.commits,
            }
        )

    @classmethod
    def model_validate_json(cls, json_str: str) -> ActiveLearningSingleSimulationResult:
        """Create an instance of the subclass the JSON string was saved from"""
        data = json.loads(json_str)
        # Results written before engineering simulations existed are all screening runs.
        result_cls = SINGLE_SIMULATION_RESULTS[
            data.get("path", ActiveLearningScreeningSingleSimulationResult.path)
        ]
        return result_cls(
            dataset_id=ALSimulatorDataset(data["dataset_id"]),
            # Results written before splits existed have no split_id; they are all full-pool runs.
            split_id=ALSimulatorSplit(
                data.get("split_id", ALSimulatorSplit.FULL_POOL.value)
            ),
            al_campaign_config=result_cls.campaign_config_cls.model_validate_json(
                json.dumps(data["al_campaign_config"])
            ),
            al_simulation_config=result_cls.simulation_config_cls.model_validate_json(
                json.dumps(data["al_simulation_config"])
            ),
            simulation_result=ActiveLearningScreeningSimulationResult.model_validate_json(
                json.dumps(data["simulation_result"])
            ),
            # Results written before commits were recorded have none
            commits=data.get("commits"),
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
    path = "screening"
    campaign_config_cls = ActiveLearningScreeningCampaignConfig
    simulation_config_cls = ActiveLearningScreeningSimulationConfig


class ActiveLearningEngineeringSingleSimulationResult(
    ActiveLearningSingleSimulationResult
):
    path = "engineering"
    campaign_config_cls = ActiveLearningEngineeringCampaignConfig
    simulation_config_cls = ActiveLearningEngineeringSimulationConfig


SINGLE_SIMULATION_RESULTS = {
    result_cls.path: result_cls
    for result_cls in (
        ActiveLearningScreeningSingleSimulationResult,
        ActiveLearningEngineeringSingleSimulationResult,
    )
}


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
    def from_json(cls, path: Path) -> ActiveLearningMultipleSimulationResult:
        """Load simulation results from JSON file"""
        with open(path, "r") as f:
            json_results = json.load(f)
            # Convert dict to JSON string first, then validate
            results = [
                ActiveLearningSingleSimulationResult.model_validate_json(
                    json.dumps(res)
                )
                for res in json_results
            ]
            return cls(results)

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

    def save(self, path: Path):
        """Save simulation results to JSON file, atomically so an interrupted save leaves no file"""
        json_results = []
        for result in self.simulation_results:
            # Parse the result into dict structure
            result_dict = json.loads(result.model_dump_json())

            # Remove simulation_data from al_simulation_config to reduce file size
            if (
                "al_simulation_config" in result_dict
                and "simulation_data" in result_dict["al_simulation_config"]
            ):
                result_dict["al_simulation_config"]["simulation_data"] = [
                    SequenceData(seq_id="Dummy1", seq="MDUMMY").model_dump(),
                    SequenceData(seq_id="Dummy2", seq="ADUMMY").model_dump(),
                    SequenceData(seq_id="Dummy3", seq="GDUMMY").model_dump(),
                ]

            # The final model is saved next to the results, so it need not make them larger
            result_dict["simulation_result"].pop("final_model", None)

            json_results.append(result_dict)

        tmp_path = path.with_name(path.name + ".tmp")
        with open(tmp_path, "w") as f:
            json.dump(json_results, f, indent=4)
        tmp_path.replace(path)


class ActiveLearningSimulationComparer:
    pass  # TODO
