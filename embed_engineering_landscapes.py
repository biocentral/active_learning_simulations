"""Embeds each engineering landscape with each PLM into the server's embeddings database.

Usage: uv run python embed_engineering_landscapes.py --workers 4
"""

import argparse
import logging
from concurrent.futures import ThreadPoolExecutor
from itertools import batched

import run_simulations_engineering as grid
from biocentral_al_sim.datasets import ALSimulatorDataset
from biocentral_al_sim.simulators import biocentral_api

logger = logging.getLogger("embed_engineering_landscapes")

CHUNK_SIZE = 1_000
PLM_EMBEDDERS = [e for e in grid.EMBEDDERS if e not in grid.BASELINE_EMBEDDERS]


def embed_landscape(
    dataset: ALSimulatorDataset, embedder_name: str, workers: int
) -> None:
    """Embed the dataset's pool with the embedder.
    """
    sequences = list({s.seq: s for s in dataset.pool()}.values())
    chunks = [list(chunk) for chunk in batched(sequences, CHUNK_SIZE)]

    def embed(chunk) -> None:
        if biocentral_api().embed(embedder_name, chunk).run() is None:
            raise RuntimeError(f"Embedding failed: {dataset.name} {embedder_name}")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for done, _ in enumerate(pool.map(embed, chunks), start=1):
            logger.info("%s %s: %d/%d", dataset.name, embedder_name, done, len(chunks))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, required=True, metavar="N")
    args = parser.parse_args()
    for dataset in ALSimulatorDataset.engineering():
        for embedder_name in PLM_EMBEDDERS:
            embed_landscape(dataset, embedder_name, args.workers)
