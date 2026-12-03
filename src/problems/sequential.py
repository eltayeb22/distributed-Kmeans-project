"""Sequential K-Means clustering implemented from scratch using NumPy.

Provides both the single-process baseline (`run_sequential_kmeans`) and shared
pure-NumPy chunk statistics / centroid update helpers reused by the multicore
and distributed execution backends so all three modes perform identical math.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class KMeansResult:
    """Container for K-Means outputs and execution telemetry across all modes.

    Attributes:
        centers: Final cluster centroids of shape ``(k, n_features)``.
        inertia: Final sum of squared Euclidean distances to nearest centroids.
        n_iterations: Number of Lloyd iterations executed.
        total_time: Total wall-clock execution time in seconds.
        iteration_times: Wall-clock duration in seconds of each iteration.
        converged: Whether the algorithm satisfied the convergence tolerance.
        mode: Execution mode (``"sequential"``, ``"multicore"``, or ``"distributed"``).
        scheduling: Scheduling strategy for multicore (``"static"`` or ``"dynamic"``).
        n_workers: Number of workers requested for execution.
        chunk_size: Number of points per chunk (for chunked parallel backends).
        worker_times: Mapping from worker identifier to cumulative compute seconds.
        worker_timeline: Per-task execution timeline entries for load-balance analysis.
        fault_events: Recorded worker failure and recovery events (distributed mode).
    """

    centers: np.ndarray
    inertia: float
    n_iterations: int
    total_time: float
    iteration_times: list[float]
    converged: bool
    mode: str = "sequential"
    scheduling: str | None = None
    n_workers: int = 1
    chunk_size: int | None = None
    worker_times: dict[str, float] = field(default_factory=dict)
    worker_timeline: list[dict[str, Any]] = field(default_factory=list)
    fault_events: list[dict[str, Any]] = field(default_factory=list)
    cancelled: bool = False


def validate_kmeans_inputs(
    data: np.ndarray,
    initial_centers: np.ndarray,
    max_iter: int,
    tol: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate and normalize K-Means array inputs to contiguous ``float64``."""
    data_arr = np.ascontiguousarray(data, dtype=np.float64)
    centers_arr = np.ascontiguousarray(initial_centers, dtype=np.float64)

    if data_arr.ndim != 2 or data_arr.shape[0] == 0:
        raise ValueError("data must be a non-empty 2D array.")
    if centers_arr.ndim != 2 or centers_arr.shape[0] == 0:
        raise ValueError("initial_centers must be a non-empty 2D array.")
    if centers_arr.shape[1] != data_arr.shape[1]:
        raise ValueError(
            f"Feature count mismatch: data has {data_arr.shape[1]} features, "
            f"initial_centers has {centers_arr.shape[1]}."
        )
    if centers_arr.shape[0] > data_arr.shape[0]:
        raise ValueError(
            f"Number of clusters ({centers_arr.shape[0]}) cannot exceed "
            f"number of samples ({data_arr.shape[0]})."
        )
    if max_iter <= 0:
        raise ValueError(f"max_iter must be positive, got {max_iter}.")
    if tol < 0:
        raise ValueError(f"tol must be non-negative, got {tol}.")

    return data_arr, centers_arr


def compute_effective_tol(data: np.ndarray, tol: float) -> float:
    """Scale relative tolerance by mean feature variance (matching scikit-learn)."""
    if tol == 0.0:
        return 0.0
    variances = np.var(data, axis=0)
    return float(np.mean(variances) * tol)


def compute_chunk_stats(
    chunk: np.ndarray,
    centers: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute partial cluster sums, counts, and inertia for a data chunk in pure NumPy.

    Processes ``chunk`` in memory-bounded sub-batches so computing distances against
    large datasets (up to 1,000,000 points) never allocates an oversized
    ``(n_samples, k, n_features)`` temporary tensor.

    Args:
        chunk: Data slice of shape ``(m, n_features)``.
        centers: Current centroids of shape ``(k, n_features)``.

    Returns:
        Tuple ``(partial_sums, partial_counts, partial_inertia)`` where
        ``partial_sums`` has shape ``(k, n_features)`` (``float64``),
        ``partial_counts`` has shape ``(k,)`` (``int64``), and
        ``partial_inertia`` is the float sum of squared distances to assigned centers.
    """
    n_samples, n_features = chunk.shape
    k = centers.shape[0]
    partial_sums = np.zeros((k, n_features), dtype=np.float64)
    partial_counts = np.zeros(k, dtype=np.int64)
    partial_inertia = 0.0

    if n_samples == 0:
        return partial_sums, partial_counts, partial_inertia

    # Keep the temporary (batch, k, n_features) diff array under ~16 MB.
    batch_size = max(1, min(n_samples, 2_000_000 // max(1, k * n_features)))

    for start in range(0, n_samples, batch_size):
        batch = chunk[start : start + batch_size]
        dists_sq = np.sum((batch[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        labels = np.argmin(dists_sq, axis=1)

        partial_inertia += float(np.sum(dists_sq[np.arange(len(batch)), labels]))
        partial_counts += np.bincount(labels, minlength=k)
        for col in range(n_features):
            partial_sums[:, col] += np.bincount(
                labels, weights=batch[:, col], minlength=k
            )

    return partial_sums, partial_counts, partial_inertia


def update_centers_from_stats(
    old_centers: np.ndarray,
    total_sums: np.ndarray,
    total_counts: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Compute updated centroids from aggregated sums/counts and return squared shift.

    Empty clusters (``total_counts[j] == 0``) retain their previous centroid.
    """
    new_centers = old_centers.copy()
    non_empty = total_counts > 0
    new_centers[non_empty] = total_sums[non_empty] / total_counts[non_empty, None]
    shift_sq = float(np.sum((new_centers - old_centers) ** 2))
    return new_centers, shift_sq


def run_sequential_kmeans(
    data: np.ndarray,
    initial_centers: np.ndarray,
    max_iter: int = 300,
    tol: float = 1e-4,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> KMeansResult:
    """Run single-process Lloyd K-Means clustering from scratch using NumPy.

    Args:
        data: Input dataset of shape ``(n_samples, n_features)``.
        initial_centers: Starting centroids of shape ``(k, n_features)``.
        max_iter: Maximum number of Lloyd iterations.
        tol: Relative convergence tolerance on squared centroid shift.
        progress_callback: Optional callback invoked after each iteration with
            live progress and timing telemetry.
        cancel_event: Optional ``threading.Event`` to stop execution gracefully.

    Returns:
        :class:`KMeansResult` containing final centers, final inertia,
        iteration count, total time, and per-iteration timings.
    """
    data_arr, centers = validate_kmeans_inputs(data, initial_centers, max_iter, tol)
    effective_tol = compute_effective_tol(data_arr, tol)

    run_start = time.perf_counter()
    iteration_times: list[float] = []
    worker_timeline: list[dict[str, Any]] = []
    converged = False
    cancelled = False
    n_iterations = 0
    last_inertia = 0.0
    last_shift_sq = float("inf")

    for iter_idx in range(max_iter):
        if cancel_event is not None and cancel_event.is_set():
            cancelled = True
            break

        iter_start = time.perf_counter()

        total_sums, total_counts, last_inertia = compute_chunk_stats(data_arr, centers)
        new_centers, last_shift_sq = update_centers_from_stats(
            centers, total_sums, total_counts
        )
        centers = new_centers
        n_iterations = iter_idx + 1

        iter_end = time.perf_counter()
        iter_duration = iter_end - iter_start
        iteration_times.append(iter_duration)

        timeline_entry = {
            "iter_idx": iter_idx,
            "chunk_idx": 0,
            "worker_id": "main",
            "pid": os.getpid(),
            "start_offset": iter_start - run_start,
            "end_offset": iter_end - run_start,
            "duration": iter_duration,
        }
        worker_timeline.append(timeline_entry)

        if progress_callback is not None:
            progress_callback(
                {
                    "mode": "sequential",
                    "iter_idx": iter_idx,
                    "max_iter": max_iter,
                    "active_workers": 1,
                    "completed_tasks_delta": 1,
                    "failed_tasks_delta": 0,
                    "timeline_entries": [timeline_entry],
                }
            )

        if last_shift_sq <= effective_tol:
            converged = True
            break

    # Recompute inertia against the final centers unless centers did not move or cancelled.
    if cancelled or last_shift_sq == 0.0:
        final_inertia = last_inertia
    else:
        _, _, final_inertia = compute_chunk_stats(data_arr, centers)

    total_time = time.perf_counter() - run_start

    return KMeansResult(
        centers=centers,
        inertia=float(final_inertia),
        n_iterations=n_iterations,
        total_time=total_time,
        iteration_times=iteration_times,
        converged=converged,
        mode="sequential",
        n_workers=1,
        worker_times={"main": total_time},
        worker_timeline=worker_timeline,
        cancelled=cancelled,
    )
