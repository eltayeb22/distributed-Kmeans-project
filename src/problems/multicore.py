"""Multi-core K-Means clustering using Python ``multiprocessing.Pool``.

Supports both static scheduling (``pool.map`` with fixed chunksize) and dynamic
scheduling (``pool.imap_unordered`` with ``chunksize=1``), while tracking per-worker
execution times and timeline timestamps to evaluate load balance.
"""

from __future__ import annotations

import math
import multiprocessing
import os
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from src.problems.sequential import (
    KMeansResult,
    compute_chunk_stats,
    compute_effective_tol,
    update_centers_from_stats,
    validate_kmeans_inputs,
)

# Per-process chunk cache populated once by ``_init_worker`` when the Pool spawns
# so dataset slices are not re-pickled across every K-Means iteration.
_WORKER_CHUNKS: list[np.ndarray] = []


def split_into_chunks(data: np.ndarray, chunk_size: int) -> list[np.ndarray]:
    """Split ``data`` into contiguous row chunks of up to ``chunk_size`` points.

    Handles sample counts not evenly divisible by ``chunk_size`` by creating a
    smaller remainder chunk at the end without dropping or duplicating any rows.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")
    n_samples = data.shape[0]
    return [
        np.ascontiguousarray(data[start : start + chunk_size])
        for start in range(0, n_samples, chunk_size)
    ]


def split_imbalanced_chunks(data: np.ndarray, n_workers: int) -> list[np.ndarray]:
    """Split ``data`` unevenly across ``n_workers`` to demonstrate load imbalance.

    Assigns ~50% of points to the first partition (or ~80% when ``n_workers == 2``)
    and splits the remaining points across the remaining workers.
    """
    n_samples = data.shape[0]
    if n_workers <= 1 or n_samples <= 1:
        return [np.ascontiguousarray(data)]

    heavy_size = (n_samples * 4) // 5 if n_workers == 2 else n_samples // 2
    heavy_size = max(1, min(n_samples - 1, heavy_size))

    chunks = [np.ascontiguousarray(data[:heavy_size])]
    for part in np.array_split(data[heavy_size:], n_workers - 1):
        if len(part) > 0:
            chunks.append(np.ascontiguousarray(part))
    return chunks


def _init_worker(chunks: list[np.ndarray]) -> None:
    """Pool initializer that stores dataset chunks once per worker process."""
    global _WORKER_CHUNKS
    _WORKER_CHUNKS = chunks


def _worker_chunk_task(
    task: tuple[int, np.ndarray, int, float],
) -> dict[str, Any]:
    """Compute partial sums, counts, and inertia for a single chunk inside a worker."""
    chunk_idx, centers, iter_idx, run_start = task
    t_start = time.perf_counter()

    partial_sums, partial_counts, partial_inertia = compute_chunk_stats(
        _WORKER_CHUNKS[chunk_idx], centers
    )

    t_end = time.perf_counter()
    proc = multiprocessing.current_process()
    worker_id = f"{proc.name} (pid={os.getpid()})"

    return {
        "chunk_idx": chunk_idx,
        "iter_idx": iter_idx,
        "worker_id": worker_id,
        "pid": os.getpid(),
        "start_offset": t_start - run_start,
        "end_offset": t_end - run_start,
        "duration": t_end - t_start,
        "sums": partial_sums,
        "counts": partial_counts,
        "inertia": partial_inertia,
    }


def _dispatch_chunk_tasks(
    pool: multiprocessing.pool.Pool,
    tasks: list[tuple[int, np.ndarray, int, float]],
    scheduling: str,
    n_workers: int,
) -> list[dict[str, Any]]:
    """Run one iteration's chunk tasks using static or dynamic Pool scheduling."""
    if scheduling == "static":
        pool_chunksize = max(1, math.ceil(len(tasks) / n_workers))
        return pool.map(_worker_chunk_task, tasks, chunksize=pool_chunksize)

    # Dynamic scheduling: dispatch one chunk at a time to whichever worker is free.
    results = list(pool.imap_unordered(_worker_chunk_task, tasks, chunksize=1))
    # Sort by chunk_idx before reduction so float64 summation order stays deterministic.
    results.sort(key=lambda entry: entry["chunk_idx"])
    return results


def run_multicore_kmeans(
    data: np.ndarray,
    initial_centers: np.ndarray,
    n_workers: int | None = None,
    chunk_size: int = 10_000,
    scheduling: str = "static",
    load_balancing: str = "balanced",
    max_iter: int = 300,
    tol: float = 1e-4,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> KMeansResult:
    """Run multi-process Lloyd K-Means clustering using ``multiprocessing.Pool``.

    Args:
        data: Input dataset of shape ``(n_samples, n_features)``.
        initial_centers: Starting centroids of shape ``(k, n_features)``.
        n_workers: Number of worker processes (defaults to ``os.cpu_count()``).
        chunk_size: Maximum number of rows per data chunk.
        scheduling: Either ``"static"`` (``pool.map`` with fixed chunksize) or
            ``"dynamic"`` (``pool.imap_unordered`` with ``chunksize=1``).
        max_iter: Maximum number of Lloyd iterations.
        tol: Relative convergence tolerance on squared centroid shift.

    Returns:
        :class:`KMeansResult` with centers, inertia, timings, per-worker compute
        totals, and task timeline entries.
    """
    data_arr, centers = validate_kmeans_inputs(data, initial_centers, max_iter, tol)
    if scheduling not in {"static", "dynamic"}:
        raise ValueError(
            f"scheduling must be 'static' or 'dynamic', got {scheduling!r}."
        )
    if load_balancing not in {"balanced", "imbalanced"}:
        raise ValueError(
            f"load_balancing must be 'balanced' or 'imbalanced', got {load_balancing!r}."
        )

    if n_workers is None:
        n_workers = os.cpu_count() or 2
    if n_workers <= 0:
        raise ValueError(f"n_workers must be positive, got {n_workers}.")

    if load_balancing == "imbalanced":
        chunks = split_imbalanced_chunks(data_arr, n_workers)
    else:
        chunks = split_into_chunks(data_arr, chunk_size)
    n_chunks = len(chunks)
    k, n_features = centers.shape
    effective_tol = compute_effective_tol(data_arr, tol)

    run_start = time.perf_counter()
    iteration_times: list[float] = []
    worker_times: dict[str, float] = {}
    worker_timeline: list[dict[str, Any]] = []
    converged = False
    cancelled = False
    n_iterations = 0
    last_inertia = 0.0
    last_shift_sq = float("inf")

    with multiprocessing.Pool(
        processes=n_workers,
        initializer=_init_worker,
        initargs=(chunks,),
    ) as pool:
        for iter_idx in range(max_iter):
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break

            iter_start = time.perf_counter()
            tasks = [
                (chunk_idx, centers, iter_idx, run_start)
                for chunk_idx in range(n_chunks)
            ]
            chunk_results = _dispatch_chunk_tasks(pool, tasks, scheduling, n_workers)

            total_sums = np.zeros((k, n_features), dtype=np.float64)
            total_counts = np.zeros(k, dtype=np.int64)
            iter_inertia = 0.0
            iter_timeline: list[dict[str, Any]] = []

            for res in chunk_results:
                total_sums += res["sums"]
                total_counts += res["counts"]
                iter_inertia += res["inertia"]

                wid = res["worker_id"]
                worker_times[wid] = worker_times.get(wid, 0.0) + res["duration"]
                entry = {
                    "iter_idx": iter_idx,
                    "chunk_idx": res["chunk_idx"],
                    "worker_id": wid,
                    "pid": res["pid"],
                    "start_offset": res["start_offset"],
                    "end_offset": res["end_offset"],
                    "duration": res["duration"],
                }
                worker_timeline.append(entry)
                iter_timeline.append(entry)

            new_centers, last_shift_sq = update_centers_from_stats(
                centers, total_sums, total_counts
            )
            centers = new_centers
            last_inertia = iter_inertia
            n_iterations = iter_idx + 1
            iteration_times.append(time.perf_counter() - iter_start)

            if progress_callback is not None:
                progress_callback(
                    {
                        "mode": "multicore",
                        "iter_idx": iter_idx,
                        "max_iter": max_iter,
                        # Count distinct worker processes that actually returned
                        # results for this iteration, rather than configured workers.
                        "active_workers": len({res["worker_id"] for res in chunk_results}),
                        "completed_tasks_delta": n_chunks,
                        "failed_tasks_delta": 0,
                        "timeline_entries": iter_timeline,
                    }
                )

            if last_shift_sq <= effective_tol:
                converged = True
                break

        # Recompute final inertia against final centers when centers moved on last step.
        if cancelled or last_shift_sq == 0.0:
            final_inertia = last_inertia
        else:
            final_tasks = [
                (chunk_idx, centers, n_iterations, run_start)
                for chunk_idx in range(n_chunks)
            ]
            final_results = _dispatch_chunk_tasks(
                pool, final_tasks, scheduling, n_workers
            )
            final_inertia = sum(res["inertia"] for res in final_results)

    total_time = time.perf_counter() - run_start

    return KMeansResult(
        centers=centers,
        inertia=float(final_inertia),
        n_iterations=n_iterations,
        total_time=total_time,
        iteration_times=iteration_times,
        converged=converged,
        mode="multicore",
        scheduling=scheduling,
        n_workers=n_workers,
        chunk_size=chunk_size,
        worker_times=worker_times,
        worker_timeline=worker_timeline,
        cancelled=cancelled,
    )
