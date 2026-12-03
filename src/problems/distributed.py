"""Distributed K-Means clustering using ``dask.distributed``.

Scatters data chunks to Dask workers once via ``client.scatter`` (and replicates
chunks across workers when multiple workers are present so tasks survive single-worker
failures), executes map-reduce Lloyd iterations, and supports simulating and
recovering from mid-computation worker failures.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np
from dask.distributed import Client, LocalCluster, get_worker

from src.problems.multicore import split_into_chunks
from src.problems.sequential import (
    KMeansResult,
    compute_chunk_stats,
    compute_effective_tol,
    update_centers_from_stats,
    validate_kmeans_inputs,
)

logger = logging.getLogger(__name__)


def _dask_chunk_task(
    chunk: np.ndarray,
    centers: np.ndarray,
    chunk_idx: int,
    iter_idx: int,
    run_start: float,
) -> dict[str, Any]:
    """Worker task that computes partial K-Means statistics for one scattered chunk."""
    t_start = time.perf_counter()
    partial_sums, partial_counts, partial_inertia = compute_chunk_stats(chunk, centers)
    t_end = time.perf_counter()

    try:
        worker_id = get_worker().address
    except ValueError:
        worker_id = f"pid={os.getpid()}"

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


class DistributedKMeans:
    """Dask Distributed K-Means runner with optional fault-tolerance simulation.

    Args:
        n_workers: Number of Dask worker processes to launch in ``LocalCluster``.
        chunk_size: Maximum number of rows per scattered chunk.
        threads_per_worker: Threads per Dask worker (default 1 to avoid GIL contention).
        silence_logs: Logging level passed to ``LocalCluster``.
    """

    def __init__(
        self,
        n_workers: int = 4,
        chunk_size: int = 10_000,
        threads_per_worker: int = 1,
        silence_logs: int = logging.ERROR,
    ) -> None:
        if n_workers <= 0:
            raise ValueError(f"n_workers must be positive, got {n_workers}.")
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}.")
        if threads_per_worker <= 0:
            raise ValueError(
                f"threads_per_worker must be positive, got {threads_per_worker}."
            )

        self.n_workers = n_workers
        self.chunk_size = chunk_size
        self.threads_per_worker = threads_per_worker
        self.silence_logs = silence_logs

    def _inject_and_detect_worker_failure(
        self,
        cluster: LocalCluster,
        client: Client,
        run_start: float,
        iter_idx: int,
    ) -> dict[str, Any]:
        """Close one worker mid-iteration, detect the drop, and log timestamps."""
        worker_keys = sorted(cluster.workers.keys())
        victim_key = worker_keys[-1]
        victim_addr = cluster.workers[victim_key].worker_address
        workers_before = sorted(client.scheduler_info()["workers"].keys())

        triggered_offset = time.perf_counter() - run_start
        triggered_wall = time.time()
        logger.warning(
            "Fault injection at iter=%d: closing worker %s (%s)",
            iter_idx,
            victim_key,
            victim_addr,
        )

        # Gracefully close the victim worker/nanny without waiting for its tasks to
        # drain, forcing Dask to detect the lost worker and reschedule unfinished tasks.
        cluster.sync(cluster.workers[victim_key].close)

        # Poll scheduler state briefly until the worker removal is registered.
        deadline = time.perf_counter() + 10.0
        workers_after = sorted(client.scheduler_info()["workers"].keys())
        while victim_addr in workers_after and time.perf_counter() < deadline:
            time.sleep(0.01)
            workers_after = sorted(client.scheduler_info()["workers"].keys())

        detected_offset = time.perf_counter() - run_start
        detected_wall = time.time()

        return {
            "iter_idx": iter_idx,
            "victim_worker_key": victim_key,
            "victim_worker_address": victim_addr,
            "workers_before": workers_before,
            "workers_after": workers_after,
            "initial_worker_count": len(workers_before),
            "remaining_worker_count": len(workers_after),
            "fault_triggered_at": triggered_offset,
            "failure_detected_at": detected_offset,
            "fault_triggered_wall_time": triggered_wall,
            "failure_detected_wall_time": detected_wall,
        }

    def fit(
        self,
        data: np.ndarray,
        initial_centers: np.ndarray,
        max_iter: int = 300,
        tol: float = 1e-4,
        simulate_fault_tolerance: bool = False,
        fault_iteration: int = 0,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> KMeansResult:
        """Run distributed Lloyd K-Means clustering on a Dask ``LocalCluster``.

        Args:
            data: Input dataset of shape ``(n_samples, n_features)``.
            initial_centers: Starting centroids of shape ``(k, n_features)``.
            max_iter: Maximum number of Lloyd iterations.
            tol: Relative convergence tolerance on squared centroid shift.
            simulate_fault_tolerance: If True, closes one worker mid-computation and
                verifies Dask reschedules unfinished tasks onto surviving workers.
            fault_iteration: Zero-based iteration index at which to inject the fault.

        Returns:
            :class:`KMeansResult` containing final centers, inertia, timings,
            worker compute telemetry, and any recorded fault/recovery events.
        """
        data_arr, centers = validate_kmeans_inputs(data, initial_centers, max_iter, tol)
        if simulate_fault_tolerance and self.n_workers < 2:
            raise ValueError(
                "simulate_fault_tolerance=True requires n_workers >= 2 so at least "
                "one surviving worker can finish rescheduled tasks."
            )
        if fault_iteration < 0:
            raise ValueError(
                f"fault_iteration must be non-negative, got {fault_iteration}."
            )

        chunks = split_into_chunks(data_arr, self.chunk_size)
        k, n_features = centers.shape
        effective_tol = compute_effective_tol(data_arr, tol)
        target_fault_iter = min(fault_iteration, max_iter - 1)

        run_start = time.perf_counter()
        iteration_times: list[float] = []
        worker_times: dict[str, float] = {}
        worker_timeline: list[dict[str, Any]] = []
        fault_events: list[dict[str, Any]] = []
        converged = False
        cancelled = False
        n_iterations = 0
        last_inertia = 0.0
        last_shift_sq = float("inf")

        with (
            LocalCluster(
                n_workers=self.n_workers,
                threads_per_worker=self.threads_per_worker,
                processes=True,
                silence_logs=self.silence_logs,
            ) as cluster,
            Client(cluster) as client,
        ):
            # Scatter data chunks once and replicate across >=2 workers when available
            # so scattered inputs remain recoverable if a worker dies mid-computation.
            chunk_futures = client.scatter(chunks)
            if self.n_workers >= 2:
                client.replicate(chunk_futures, n=min(2, self.n_workers))

            fault_injected = False

            for iter_idx in range(max_iter):
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    break

                iter_start = time.perf_counter()
                centers_future = client.scatter(centers, broadcast=True)
                task_futures = [
                    client.submit(
                        _dask_chunk_task,
                        cf,
                        centers_future,
                        chunk_idx,
                        iter_idx,
                        run_start,
                        pure=False,
                    )
                    for chunk_idx, cf in enumerate(chunk_futures)
                ]

                fault_event: dict[str, Any] | None = None
                if (
                    simulate_fault_tolerance
                    and not fault_injected
                    and iter_idx == target_fault_iter
                ):
                    fault_event = self._inject_and_detect_worker_failure(
                        cluster, client, run_start, iter_idx
                    )
                    fault_injected = True
                    if progress_callback is not None:
                        progress_callback(
                            {
                                "mode": "distributed",
                                "event_type": "fault_detected",
                                "iter_idx": iter_idx,
                                "max_iter": max_iter,
                                "active_workers": fault_event["remaining_worker_count"],
                                "completed_tasks_delta": 0,
                                "failed_tasks_delta": 1,
                                "fault_event": fault_event,
                            }
                        )

                chunk_results = client.gather(task_futures)

                if fault_event is not None:
                    recovery_offset = time.perf_counter() - run_start
                    fault_event["recovery_completed_at"] = recovery_offset
                    fault_event["recovery_wall_time"] = time.time()
                    fault_event["recovery_duration"] = (
                        recovery_offset - fault_event["fault_triggered_at"]
                    )
                    fault_events.append(fault_event)
                    logger.warning(
                        "Worker failure recovered at iter=%d in %.4fs; remaining workers=%d",
                        iter_idx,
                        fault_event["recovery_duration"],
                        fault_event["remaining_worker_count"],
                    )
                    if progress_callback is not None:
                        progress_callback(
                            {
                                "mode": "distributed",
                                "event_type": "fault_recovered",
                                "iter_idx": iter_idx,
                                "max_iter": max_iter,
                                "active_workers": fault_event["remaining_worker_count"],
                                "completed_tasks_delta": 0,
                                "failed_tasks_delta": 0,
                                "fault_event": fault_event,
                            }
                        )

                # Deterministic reduction order across chunks.
                chunk_results.sort(key=lambda entry: entry["chunk_idx"])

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
                    active_count = len(client.scheduler_info()["workers"])
                    progress_callback(
                        {
                            "mode": "distributed",
                            "iter_idx": iter_idx,
                            "max_iter": max_iter,
                            "active_workers": active_count,
                            "completed_tasks_delta": len(chunks),
                            "failed_tasks_delta": 0,
                            "timeline_entries": iter_timeline,
                        }
                    )

                if last_shift_sq <= effective_tol:
                    converged = True
                    break

            # Compute exact inertia for the final centroids if they shifted on the last step.
            if cancelled or last_shift_sq == 0.0:
                final_inertia = last_inertia
            else:
                final_centers_future = client.scatter(centers, broadcast=True)
                final_futures = [
                    client.submit(
                        _dask_chunk_task,
                        cf,
                        final_centers_future,
                        chunk_idx,
                        n_iterations,
                        run_start,
                        pure=False,
                    )
                    for chunk_idx, cf in enumerate(chunk_futures)
                ]
                final_results = client.gather(final_futures)
                final_inertia = sum(res["inertia"] for res in final_results)

        total_time = time.perf_counter() - run_start

        return KMeansResult(
            centers=centers,
            inertia=float(final_inertia),
            n_iterations=n_iterations,
            total_time=total_time,
            iteration_times=iteration_times,
            converged=converged,
            mode="distributed",
            n_workers=self.n_workers,
            chunk_size=self.chunk_size,
            worker_times=worker_times,
            worker_timeline=worker_timeline,
            fault_events=fault_events,
            cancelled=cancelled,
        )

    def simulate_fault_tolerance(
        self,
        data: np.ndarray,
        initial_centers: np.ndarray,
        max_iter: int = 300,
        tol: float = 1e-4,
        fault_iteration: int = 0,
    ) -> KMeansResult:
        """Convenience method to run distributed K-Means with mid-run worker failure."""
        return self.fit(
            data=data,
            initial_centers=initial_centers,
            max_iter=max_iter,
            tol=tol,
            simulate_fault_tolerance=True,
            fault_iteration=fault_iteration,
        )


def run_distributed_kmeans(
    data: np.ndarray,
    initial_centers: np.ndarray,
    n_workers: int = 4,
    chunk_size: int = 10_000,
    max_iter: int = 300,
    tol: float = 1e-4,
    simulate_fault_tolerance: bool = False,
    fault_iteration: int = 0,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> KMeansResult:
    """Functional wrapper around :class:`DistributedKMeans` for convenience."""
    runner = DistributedKMeans(n_workers=n_workers, chunk_size=chunk_size)
    return runner.fit(
        data=data,
        initial_centers=initial_centers,
        max_iter=max_iter,
        tol=tol,
        simulate_fault_tolerance=simulate_fault_tolerance,
        fault_iteration=fault_iteration,
        progress_callback=progress_callback,
        cancel_event=cancel_event,
    )
