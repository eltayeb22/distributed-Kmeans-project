# Large-Scale Distributed K-Means Clustering

A Python distributed processing benchmark solving **Large-Scale Lloyd K-Means Clustering** (up to **1,000,000 points**) across three execution paradigms—**Sequential (NumPy)**, **Multi-core (`multiprocessing.Pool`)**, and **Distributed (`dask.distributed`)**—with live system monitoring, fault-tolerance simulation, and an interactive Streamlit dashboard.

---

## Project Architecture

```text
distributed-processing-project/
├── requirements.txt             # Project dependencies
├── README.md                    # Documentation & team guide
├── src/
│   ├── __init__.py
│   ├── data_generator.py        # Synthetic data (up to 1M pts), CSV loader, deterministic init
│   ├── monitor.py               # Background psutil CPU/RAM & task timeline monitor
│   ├── results_engine.py        # Speedup/Efficiency math, 4 Plotly charts, CSV & PDF export
│   ├── gui.py                   # 3-tab Streamlit benchmark dashboard
│   └── problems/
│       ├── __init__.py
│       ├── sequential.py        # Scratch NumPy K-Means + shared chunk math helpers
│       ├── multicore.py         # multiprocessing.Pool (static & dynamic scheduling)
│       └── distributed.py       # Dask LocalCluster/Client + fault-tolerance recovery
└── tests/
    └── test_correctness.py      # Correctness, edge-case, sklearn & fault-tolerance tests
```

### How Execution Modes Share Identical Math
1. **Data & Centroid Seeding (`src/data_generator.py`)**: All modes use the exact same `np.ndarray` dataset and deterministic `initialize_centers(data, k, seed)` starting centroids.
2. **Map-Reduce Lloyd Step (`compute_chunk_stats` & `update_centers_from_stats` in `src/problems/sequential.py`)**:
   - **Map**: Each chunk computes `(partial_sums, partial_counts, partial_inertia)` in memory-bounded sub-batches using pure NumPy.
   - **Reduce**: The coordinator aggregates sums and counts globally, updates centroids, and checks variance-scaled convergence (`effective_tol = mean(var(X)) * tol`).
3. **Fault Tolerance (`src/problems/distributed.py`)**: `DistributedKMeans` scatters data chunks once via `client.scatter` and replicates them across workers (`client.replicate(..., n=min(2, n_workers))`). When `simulate_fault_tolerance=True`, one worker is gracefully closed mid-iteration, the drop is detected via scheduler state, and Dask reschedules unfinished tasks onto surviving workers while logging failure and recovery timestamps.

---

## Team Module Breakdown (5 Modules for 5 Team Members)

| Module | Owner Scope | Key Responsibilities |
| :--- | :--- | :--- |
| **1. Data & Core Setup** | `src/data_generator.py`, `tests/test_correctness.py` | Reproducible synthetic generation (`np.random.default_rng`), CSV ingestion, deterministic centroid initialization, and cross-mode verification against `scikit-learn`. |
| **2. Sequential Baseline** | `src/problems/sequential.py` | Pure-NumPy Lloyd K-Means baseline (`T(1)`), memory-bounded distance batching, per-iteration timing, and shared `KMeansResult` schema. |
| **3. Multi-core Parallel** | `src/problems/multicore.py` | `multiprocessing.Pool` worker pool, uneven chunk splitting (`split_into_chunks`), static (`pool.map`) vs. dynamic (`pool.imap_unordered`) scheduling, and per-worker timeline tracking. |
| **4. Distributed & Fault Tolerance** | `src/problems/distributed.py` | Dask `LocalCluster` & `Client` orchestration, one-time chunk scattering/replication, mid-computation worker failure simulation, and recovery timestamp logging. |
| **5. Monitoring, Analytics & UI** | `src/monitor.py`, `src/results_engine.py`, `src/gui.py` | Non-blocking `psutil` CPU/RAM monitor thread, Speedup $S(n)$ & Efficiency $E(n)$ metrics, 4 Plotly charts, CSV/PDF report export, and 3-tab Streamlit UI. |

---

## Installation

```bash
python -m pip install -r requirements.txt
```

*(On Windows with multiple Python installs, e.g. Python 3.14, you can use `py -m pip install -r requirements.txt`.)*

---

## Running Correctness Tests

Run the automated test suite verifying exact convergence parity across Sequential, Multi-core (static & dynamic), Distributed, `sklearn.cluster.KMeans`, uneven chunk sizes, edge cases, and Dask fault-tolerance recovery:

```bash
pytest -v tests/test_correctness.py
```

---

## Launching the GUI

Start the 3-tab Streamlit dashboard (`Configure & Run`, `Live Monitor`, `Results`):

```bash
streamlit run src/gui.py
```
