"""Automated correctness, edge-case, and fault-tolerance tests for Phase 1 K-Means."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from sklearn.cluster import KMeans as SklearnKMeans

from src.data_generator import (
    generate_dataset,
    initialize_centers,
    load_csv_dataset,
)
from src.problems.distributed import DistributedKMeans, run_distributed_kmeans
from src.problems.multicore import (
    run_multicore_kmeans,
    split_imbalanced_chunks,
    split_into_chunks,
)
from src.problems.sequential import run_sequential_kmeans
from src.results_engine import build_experiment_dataframe


@pytest.fixture(scope="module")
def sample_problem() -> tuple[np.ndarray, np.ndarray]:
    """Reproducible 10,000-point dataset and K=5 initial centroids."""
    data = generate_dataset(n_samples=10_000, n_features=4, seed=123, n_centers=5)
    initial_centers = initialize_centers(data, k=5, seed=456)
    return data, initial_centers


def test_data_generator_and_csv_loader(tmp_path: Path) -> None:
    """Verify deterministic generation, initialization, and CSV loading."""
    d1 = generate_dataset(n_samples=500, n_features=3, seed=7)
    d2 = generate_dataset(n_samples=500, n_features=3, seed=7)
    np.testing.assert_array_equal(d1, d2)
    assert d1.shape == (500, 3)
    assert d1.dtype == np.float64

    c1 = initialize_centers(d1, k=4, seed=99)
    c2 = initialize_centers(d1, k=4, seed=99)
    np.testing.assert_array_equal(c1, c2)
    assert c1.shape == (4, 3)

    # Headerless CSV
    no_header_csv = tmp_path / "no_header.csv"
    np.savetxt(no_header_csv, d1[:20], delimiter=",")
    loaded_no_header = load_csv_dataset(no_header_csv)
    np.testing.assert_allclose(loaded_no_header, d1[:20], rtol=1e-12, atol=1e-12)

    # Headered CSV
    header_csv = tmp_path / "with_header.csv"
    np.savetxt(header_csv, d1[:20], delimiter=",", header="f0,f1,f2", comments="")
    loaded_header = load_csv_dataset(header_csv)
    np.testing.assert_allclose(loaded_header, d1[:20], rtol=1e-12, atol=1e-12)


def test_all_modes_match_each_other_and_sklearn(
    sample_problem: tuple[np.ndarray, np.ndarray],
) -> None:
    """Sequential, multicore (static & dynamic), distributed, and sklearn must agree."""
    data, initial_centers = sample_problem
    k = initial_centers.shape[0]
    tol = 1e-4
    max_iter = 300

    seq_res = run_sequential_kmeans(data, initial_centers, max_iter=max_iter, tol=tol)
    mc_static = run_multicore_kmeans(
        data,
        initial_centers,
        n_workers=2,
        chunk_size=2_500,
        scheduling="static",
        max_iter=max_iter,
        tol=tol,
    )
    mc_dynamic = run_multicore_kmeans(
        data,
        initial_centers,
        n_workers=2,
        chunk_size=1_000,
        scheduling="dynamic",
        max_iter=max_iter,
        tol=tol,
    )
    dist_res = run_distributed_kmeans(
        data,
        initial_centers,
        n_workers=2,
        chunk_size=2_500,
        max_iter=max_iter,
        tol=tol,
    )

    sklearn_model = SklearnKMeans(
        n_clusters=k,
        init=initial_centers.copy(),
        n_init=1,
        max_iter=max_iter,
        tol=tol,
        algorithm="lloyd",
    )
    sklearn_model.fit(data)

    for res in (seq_res, mc_static, mc_dynamic, dist_res):
        assert res.converged is True
        assert res.total_time > 0.0
        assert len(res.iteration_times) == res.n_iterations
        assert res.n_iterations == sklearn_model.n_iter_
        np.testing.assert_allclose(
            res.centers, sklearn_model.cluster_centers_, rtol=1e-10, atol=1e-10
        )
        np.testing.assert_allclose(
            res.inertia, sklearn_model.inertia_, rtol=1e-10, atol=1e-10
        )

    # Cross-check parallel implementations directly against sequential baseline.
    for parallel_res in (mc_static, mc_dynamic, dist_res):
        assert parallel_res.n_iterations == seq_res.n_iterations
        np.testing.assert_allclose(
            parallel_res.centers, seq_res.centers, rtol=1e-11, atol=1e-11
        )
        np.testing.assert_allclose(
            parallel_res.inertia, seq_res.inertia, rtol=1e-11, atol=1e-11
        )
        assert len(parallel_res.worker_times) >= 1
        assert len(parallel_res.worker_timeline) > 0


def test_uneven_chunk_sizes_preserve_all_points() -> None:
    """Dataset sizes not divisible by chunk_size (10,003 / 1,000) must match exactly."""
    data = generate_dataset(n_samples=10_003, n_features=3, seed=2025, n_centers=4)
    initial_centers = initialize_centers(data, k=4, seed=2025)

    chunks = split_into_chunks(data, chunk_size=1_000)
    assert [len(c) for c in chunks] == [1_000] * 10 + [3]
    assert sum(len(c) for c in chunks) == 10_003

    seq_res = run_sequential_kmeans(data, initial_centers)
    mc_static = run_multicore_kmeans(
        data, initial_centers, n_workers=3, chunk_size=1_000, scheduling="static"
    )
    mc_dynamic = run_multicore_kmeans(
        data, initial_centers, n_workers=3, chunk_size=1_000, scheduling="dynamic"
    )
    dist_res = run_distributed_kmeans(
        data, initial_centers, n_workers=3, chunk_size=1_000
    )

    for res in (mc_static, mc_dynamic, dist_res):
        assert res.n_iterations == seq_res.n_iterations
        np.testing.assert_allclose(res.centers, seq_res.centers, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(res.inertia, seq_res.inertia, rtol=1e-11, atol=1e-11)


def test_single_worker_edge_case() -> None:
    """Single-worker multicore and distributed runs must match sequential output."""
    data = generate_dataset(n_samples=2_505, n_features=3, seed=31, n_centers=3)
    initial_centers = initialize_centers(data, k=3, seed=31)

    seq_res = run_sequential_kmeans(data, initial_centers)
    mc_single = run_multicore_kmeans(
        data, initial_centers, n_workers=1, chunk_size=1_000, scheduling="static"
    )
    dist_single = run_distributed_kmeans(
        data, initial_centers, n_workers=1, chunk_size=1_000
    )

    for res in (mc_single, dist_single):
        assert res.n_iterations == seq_res.n_iterations
        np.testing.assert_allclose(res.centers, seq_res.centers, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(res.inertia, seq_res.inertia, rtol=1e-11, atol=1e-11)


def test_more_workers_than_chunks_edge_case() -> None:
    """Using more workers than chunks (e.g., 6 workers for 3 chunks) must succeed."""
    data = generate_dataset(n_samples=2_500, n_features=3, seed=77, n_centers=4)
    initial_centers = initialize_centers(data, k=4, seed=77)

    chunks = split_into_chunks(data, chunk_size=1_000)
    assert len(chunks) == 3

    seq_res = run_sequential_kmeans(data, initial_centers)
    mc_res = run_multicore_kmeans(
        data, initial_centers, n_workers=6, chunk_size=1_000, scheduling="dynamic"
    )
    dist_res = run_distributed_kmeans(
        data, initial_centers, n_workers=6, chunk_size=1_000
    )

    for res in (mc_res, dist_res):
        assert res.n_iterations == seq_res.n_iterations
        np.testing.assert_allclose(res.centers, seq_res.centers, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(res.inertia, seq_res.inertia, rtol=1e-11, atol=1e-11)


def test_distributed_fault_tolerance_recovery() -> None:
    """Killing a Dask worker mid-computation must recover and yield exact centers."""
    data = generate_dataset(n_samples=12_003, n_features=4, seed=909, n_centers=5)
    initial_centers = initialize_centers(data, k=5, seed=909)

    seq_res = run_sequential_kmeans(data, initial_centers)

    runner = DistributedKMeans(n_workers=3, chunk_size=1_000)
    fault_res = runner.simulate_fault_tolerance(
        data, initial_centers, fault_iteration=0
    )

    assert fault_res.converged is True
    assert fault_res.n_iterations == seq_res.n_iterations
    np.testing.assert_allclose(
        fault_res.centers, seq_res.centers, rtol=1e-11, atol=1e-11
    )
    np.testing.assert_allclose(
        fault_res.inertia, seq_res.inertia, rtol=1e-11, atol=1e-11
    )

    assert len(fault_res.fault_events) == 1
    event = fault_res.fault_events[0]
    assert event["initial_worker_count"] == 3
    assert event["remaining_worker_count"] == 2
    assert event["fault_triggered_at"] >= 0.0
    assert event["failure_detected_at"] >= event["fault_triggered_at"]
    assert event["recovery_completed_at"] >= event["failure_detected_at"]


def test_multicore_load_balancing_parity() -> None:
    """Balanced and imbalanced multicore partitions must produce identical results."""
    data = generate_dataset(n_samples=10_003, n_features=4, seed=55, n_centers=5)
    initial_centers = initialize_centers(data, k=5, seed=55)

    imbalanced_chunks = split_imbalanced_chunks(data, n_workers=3)
    assert len(imbalanced_chunks) == 3
    assert len(imbalanced_chunks[0]) == 5_001
    assert sum(len(c) for c in imbalanced_chunks) == 10_003

    seq_res = run_sequential_kmeans(data, initial_centers)
    balanced_res = run_multicore_kmeans(
        data,
        initial_centers,
        n_workers=3,
        chunk_size=1_000,
        scheduling="dynamic",
        load_balancing="balanced",
    )
    imbalanced_res = run_multicore_kmeans(
        data,
        initial_centers,
        n_workers=3,
        chunk_size=1_000,
        scheduling="static",
        load_balancing="imbalanced",
    )

    for res in (balanced_res, imbalanced_res):
        assert res.n_iterations == seq_res.n_iterations
        np.testing.assert_allclose(res.centers, seq_res.centers, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(res.inertia, seq_res.inertia, rtol=1e-11, atol=1e-11)


def test_one_million_points_scale_and_parity() -> None:
    """Verify 1,000,000-point dataset generation and K-Means parity with sklearn."""
    data = generate_dataset(n_samples=1_000_000, n_features=2, seed=42, n_centers=3)
    assert data.shape == (1_000_000, 2)
    initial_centers = initialize_centers(data, k=3, seed=42)

    seq_res = run_sequential_kmeans(data, initial_centers, max_iter=5, tol=1e-4)
    mc_res = run_multicore_kmeans(
        data,
        initial_centers,
        n_workers=2,
        chunk_size=250_000,
        scheduling="static",
        max_iter=5,
        tol=1e-4,
    )
    sklearn_model = SklearnKMeans(
        n_clusters=3,
        init=initial_centers.copy(),
        n_init=1,
        max_iter=5,
        tol=1e-4,
        algorithm="lloyd",
    ).fit(data)

    for res in (seq_res, mc_res):
        assert res.n_iterations == sklearn_model.n_iter_
        np.testing.assert_allclose(
            res.centers, sklearn_model.cluster_centers_, rtol=1e-10, atol=1e-10
        )
        np.testing.assert_allclose(
            res.inertia, sklearn_model.inertia_, rtol=1e-10, atol=1e-10
        )


def test_results_engine_baseline_lookup() -> None:
    """Non-sequential runs with baseline_time=0.0 must use matching Sequential mean."""
    records = [
        {
            "mode": "multicore",
            "scheduling": "static",
            "n_samples": 10_000,
            "n_features": 4,
            "k": 5,
            "n_workers": 4,
            "chunk_size": 1_000,
            "total_time": 0.5,
            "baseline_time": 0.0,
        },
        {
            "mode": "sequential",
            "scheduling": None,
            "n_samples": 10_000,
            "n_features": 4,
            "k": 5,
            "n_workers": 1,
            "chunk_size": None,
            "total_time": 1.8,
            "baseline_time": 0.0,
        },
        {
            "mode": "sequential",
            "scheduling": None,
            "n_samples": 10_000,
            "n_features": 4,
            "k": 5,
            "n_workers": 1,
            "chunk_size": None,
            "total_time": 2.2,
            "baseline_time": 0.0,
        },
    ]
    df = build_experiment_dataframe(records)
    mc_row = df[df["mode"] == "multicore"].iloc[0]
    # Matching sequential average is (1.8 + 2.2) / 2 = 2.0s -> S(4) = 4.0, E(4) = 1.0
    assert mc_row["speedup"] == pytest.approx(4.0)
    assert mc_row["efficiency"] == pytest.approx(1.0)


def test_monitor_distinguishes_configured_and_active_workers() -> None:
    """Configured workers are not reported as active before task telemetry arrives."""
    from src.monitor import ExperimentMonitor

    monitor = ExperimentMonitor(sample_interval=0.05)
    monitor.start(total_runs=1)
    monitor.begin_run(mode="multicore", n_workers=4, max_iter=10)

    starting = monitor.snapshot()
    assert starting["configured_workers"] == 4
    assert starting["active_workers"] == 0

    monitor.on_progress(
        {
            "mode": "multicore",
            "iter_idx": 0,
            "max_iter": 10,
            "active_workers": 2,
            "completed_tasks_delta": 2,
            "failed_tasks_delta": 0,
            "timeline_entries": [
                {
                    "iter_idx": 0,
                    "chunk_idx": 0,
                    "worker_id": "worker-1",
                    "start_offset": 0.01,
                    "end_offset": 0.03,
                    "duration": 0.02,
                }
            ],
        }
    )
    running = monitor.snapshot()
    assert running["configured_workers"] == 4
    assert running["active_workers"] == 2
    assert running["completed_tasks"] == 2
    assert len(running["worker_timeline"]) == 1

    monitor.stop()
    stopped = monitor.snapshot()
    assert stopped["active_workers"] == 0


def test_monitor_sequential_reports_one_active_worker() -> None:
    """The sequential baseline is one active execution process."""
    from src.monitor import ExperimentMonitor

    monitor = ExperimentMonitor(sample_interval=0.05)
    monitor.start(total_runs=1)
    monitor.begin_run(mode="sequential", n_workers=1, max_iter=5)
    snapshot = monitor.snapshot()
    assert snapshot["configured_workers"] == 1
    assert snapshot["active_workers"] == 1
    monitor.stop()
