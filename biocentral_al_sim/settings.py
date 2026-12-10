from __future__ import annotations

import hashlib
from enum import Enum
from pathlib import Path
from typing import Annotated, ClassVar, Literal

import yaml
from biocentral_api import (
    ActiveLearningModelType,
    ActiveLearningOptimizationMode,
    CommonEmbedder,
    SequenceData,
)
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .datasets import ALSimulatorDataset
from .splits import DEFAULT_SEED, ALSimulatorSplit


class CampaignSettings(BaseModel):
    """Defines how a simulated campaign acquires labelled variants.

    Models a lab budget: `n_iterations` experimental rounds of
    `n_suggestions_per_iteration` variants each.
    """

    model_config = ConfigDict(frozen=True)

    n_start: int = Field(description="Starting set size, including wildtype / parent")
    n_suggestions_per_iteration: int = Field(description="Variants measured per round")
    n_iterations: int = Field(default=8, description="Rounds a campaign is allowed")
    n_replicates: int = Field(default=5, description="Seeded repeats per experiment")
    first_seed: int = Field(
        default=DEFAULT_SEED,
        description="Seed of the first replicate",
    )
    redraw_start_set: bool = Field(
        default=True,
        description="Draw a fresh starting set per replicate. False shares one across all "
        "replicates, so they vary only in model stochasticity.",
    )
    # Stopping criteria. `n_iterations` always applies; these two are opt-in, so by default
    # a campaign spends its whole budget and the hit rate covers the full 8 rounds. The
    # server requires at least one of budget / hits / failed-rounds, which the derived
    # `max_labels_budget` always satisfies.
    stop_at_n_hits: int | None = Field(
        default=None,
        description="Stop once this many hits are found. Spends full budget if set to None.",
    )
    stop_after_failed_rounds: int | None = Field(
        default=None,
        description="Stop after this many consecutive rounds without a hit.",
    )

    @property
    def regime(self) -> str:
        """Label of the budget: starting set + rounds × variants per round."""
        return (
            f"{self.n_start} + {self.n_iterations} × {self.n_suggestions_per_iteration}"
        )

    @property
    def max_labels_budget(self) -> int:
        """Total variants a campaign may measure. Derived, so it cannot contradict the rounds."""
        return self.n_iterations * self.n_suggestions_per_iteration

    def fingerprint(self) -> str:
        """Hash fields without `n_replicates`

        Replicate i always runs on seed `first_seed + i`, so runs
        differing only in their replicate count share the same result file.
        """
        payload = self.model_dump_json(exclude={"n_replicates"})
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8]


class EngineeringCampaignSettings(CampaignSettings):
    """Campaign settings for a simulated engineering campaign.

    A subclass rather than extra fields on CampaignSettings: the fingerprint hashes the
    fields, so widening the base would rename every existing screening result file.
    """

    # Catch config typos
    model_config = ConfigDict(extra="forbid")

    n_candidates_per_iteration: int = Field(
        default=1000, description="Unlabelled landscape variants scored per round"
    )
    use_delta_embeddings: bool = Field(
        default=False,
        description="Subtract the wildtype embedding from each variant's (PLM embedders only)",
    )
    generate_candidates: bool = Field(
        default=False,
        description="Build each round's candidates by mutating the variants measured so far, "
        "restricted to the landscape's own design space",
    )
    n_substitutions: int = Field(
        default=1,
        description="Substitutions each generated candidate carries against its base sequence",
    )


class Throughput(BaseModel):
    """A campaign's budget: starting set + rounds × variants measured per round, with
    optional early stops."""

    model_config = ConfigDict(extra="forbid")

    n_start: int = Field(
        ge=1, description="Initial budget: starting set size, wild type included"
    )
    n_suggestions_per_round: int = Field(
        ge=1, description="Budget per round: variants measured each round"
    )
    n_rounds: int = Field(ge=1, description="Number of rounds")
    stop_at_n_hits: int | None = Field(
        default=None, ge=1, description="Stop once this many hits are found"
    )
    stop_after_failed_rounds: int | None = Field(
        default=None,
        ge=1,
        description="Stop after this many consecutive rounds without a hit",
    )

    def campaign_settings(self, **fields) -> CampaignSettings:
        """Campaign settings with this budget, plus `fields`."""
        return CampaignSettings(
            n_start=self.n_start,
            n_suggestions_per_iteration=self.n_suggestions_per_round,
            n_iterations=self.n_rounds,
            stop_at_n_hits=self.stop_at_n_hits,
            stop_after_failed_rounds=self.stop_after_failed_rounds,
            **fields,
        )


class MutationGenerationStrategyBase(BaseModel):
    """How to suggest mutations for surrogate model to score."""

    model_config = ConfigDict(extra="forbid")

    # TOOD get rid of this workaround as soon as possible when restructuring mutation generation on server
    generate_candidates: ClassVar[bool] = False
    n_candidates_per_iteration: int = Field(
        default=1000, ge=1, description="Unlabelled variants scored per round"
    )

    def settings_fields(self) -> dict:
        """Fields of `EngineeringCampaignSettings` that realize this strategy."""
        return self.model_dump(exclude={"kind"}) | {
            "generate_candidates": self.generate_candidates
        }


class SampleFromPool(MutationGenerationStrategyBase):
    """Randomly draw candidates from landscape."""

    kind: Literal["sample_from_pool"] = "sample_from_pool"


# TODO make this more expressive
class SampleAroundMeasured(MutationGenerationStrategyBase):
    """Randomly add `n_substitutions` to already revealed sequences"""

    kind: Literal["sample_around_measured"] = "sample_around_measured"
    generate_candidates: ClassVar[bool] = True
    n_substitutions: int = Field(
        default=1,
        ge=1,
        description="Substitutions each candidate carries against the sequence it is "
        "generated from",
    )


MutationGenerationStrategy = Annotated[
    SampleFromPool | SampleAroundMeasured, Field(discriminator="kind")
]


class EngineeringGrid(BaseModel):
    """Engineering experiment grid: every combination of throughput, delta embeddings and
    mutation generation strategy, run on each dataset, embedder and model type."""

    model_config = ConfigDict(extra="forbid")

    datasets: list[ALSimulatorDataset] = Field(
        min_length=1, description="Engineering datasets, by enum name"
    )
    throughputs: list[Throughput] = Field(min_length=1, description="Budgets to run")
    embedders: list[CommonEmbedder] = Field(
        min_length=1, description="Embedders, by enum name"
    )
    model_types: list[ActiveLearningModelType] = Field(
        min_length=1,
        description="Surrogate models. The random model ignores its embedder, so it "
        "runs once, on one-hot encoding, and only if that is among the embedders.",
    )
    redraw_start_set: bool = Field(
        default=True,
        description="Draw a fresh starting set per replicate. False shares one across "
        "replicates.",
    )
    n_replicates: int | None = Field(
        default=None,
        description="Seeded repeats per experiment. "
        "Increasing it on a saved experiment runs only the missing replicates.",
    )
    delta_embeddings: list[bool] = Field(
        default=[False],
        min_length=1,
        description="Subtract the wildtype embedding from each variant embedding. "
        "Skipped for baseline embedders, which the server rejects.",
    )
    mutation_generation_strategies: list[MutationGenerationStrategy] = Field(
        default=[SampleFromPool()],
        min_length=1,
        description="How each round's candidates are chosen, by `kind`",
    )
    jobs: int = Field(
        default=1,
        ge=1,
        description="Experiments run concurrently. Needs enough biocentral-worker "
        "replicas to avoid waiting and SERVER_DEBUG set on the server to avoid "
        "throttling.",
    )

    @field_validator("datasets", mode="before")
    @classmethod
    def _datasets_by_name(cls, names: list[str]) -> list[ALSimulatorDataset]:
        return _by_name(names, ALSimulatorDataset.engineering(), "datasets")

    @field_validator("embedders", mode="before")
    @classmethod
    def _embedders_by_name(cls, names: list[str]) -> list[CommonEmbedder]:
        return _by_name(names, list(CommonEmbedder), "embedders")


class ScreeningGrid(BaseModel):
    """Screening experiment grid: every throughput, run on each dataset."""

    model_config = ConfigDict(extra="forbid")

    datasets: list[ALSimulatorDataset] = Field(
        min_length=1, description="Screening datasets, by enum name"
    )
    throughputs: list[Throughput] = Field(min_length=1, description="Budgets to run")
    n_replicates: int | None = Field(
        default=None,
        description="Seeded repeats per experiment. "
        "Increasing it on a saved experiment runs only the missing replicates.",
    )

    @field_validator("datasets", mode="before")
    @classmethod
    def _datasets_by_name(cls, names: list[str]) -> list[ALSimulatorDataset]:
        return _by_name(names, ALSimulatorDataset.screening(), "datasets")


def _by_name[EnumT: Enum](
    names: list[str], choices: list[EnumT], kind: str
) -> list[EnumT]:
    """Map case-insensitive enum names to members, allowing only `choices`."""
    valid = {choice.name.lower(): choice for choice in choices}
    if unknown := [name for name in names if str(name).lower() not in valid]:
        raise ValueError(f"unknown {kind} {unknown}, choose from {[*valid]}")
    return [valid[str(name).lower()] for name in names]


def load_grid[GridT: BaseModel](path: Path, grid_cls: type[GridT]) -> GridT:
    """Validate the YAML file at `path` as a `grid_cls`."""
    return grid_cls.model_validate(yaml.safe_load(path.read_text()))


class ActiveLearningFixedBaseConfig(BaseModel):
    class Config:
        frozen = False

    """ Fixed base config for active learning simulations that does not change throughout simulation"""
    # dataset_id
    dataset_id: ALSimulatorDataset

    # Simulation config
    simulation_data: list[SequenceData]

    # Split config (see splits). FULL_POOL is the identity split and changes nothing.
    split_id: ALSimulatorSplit = ALSimulatorSplit.FULL_POOL
    start_ids: list[str] | None = None
    settings: CampaignSettings

    # Campaign config
    optimization_mode: ActiveLearningOptimizationMode
    target_lb: float | None = None
    target_ub: float | None = None
    target_value: float | None = None
    discrete_targets: list[str] | None = None
