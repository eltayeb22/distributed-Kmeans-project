"""Execution backends for large-scale K-Means clustering (sequential, multicore, distributed)."""

from src.problems.sequential import KMeansResult, compute_chunk_stats, run_sequential_kmeans
from src.problems.multicore import run_multicore_kmeans, split_into_chunks
from src.problems.distributed import DistributedKMeans, run_distributed_kmeans

__all__ = [
    "KMeansResult",
    "compute_chunk_stats",
    "run_sequential_kmeans",
    "run_multicore_kmeans",
    "split_into_chunks",
    "DistributedKMeans",
    "run_distributed_kmeans",
]
