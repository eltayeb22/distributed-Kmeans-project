"""Dataset generation, CSV loading, and deterministic centroid initialization.

All three K-Means execution modes (sequential, multicore, and distributed) share
these utilities so benchmarks and correctness tests start from identical data
and initial centroids.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd

MAX_SAMPLES = 1_000_000


def generate_dataset(
    n_samples: int,
    n_features: int,
    seed: int = 42,
    n_centers: int = 5,
    cluster_std: float = 1.0,
    center_box: tuple[float, float] = (-10.0, 10.0),
) -> np.ndarray:
    """Generate a reproducible synthetic clustered dataset using ``np.random.default_rng``.

    Generates ``n_samples`` points (up to ``1,000,000``) in ``n_features`` dimensions
    drawn from isotropic Gaussian blobs around ``n_centers`` randomly placed centroids.
    Points are naturally interleaved across clusters so contiguous slices remain
    representative across workers.

    Args:
        n_samples: Number of data points to generate (1 to 1,000,000).
        n_features: Dimensionality (number of columns) of each point.
        seed: Random seed passed to ``np.random.default_rng``.
        n_centers: Number of underlying Gaussian centers used to synthesize blobs.
        cluster_std: Standard deviation of points around each synthetic center.
        center_box: ``(low, high)`` bounds for sampling synthetic blob centers.

    Returns:
        Contiguous ``float64`` NumPy array of shape ``(n_samples, n_features)``.

    Raises:
        ValueError: If input dimensions or sample count are out of valid bounds.
    """
    if n_samples <= 0 or n_samples > MAX_SAMPLES:
        raise ValueError(
            f"n_samples must be between 1 and {MAX_SAMPLES:,}, got {n_samples}."
        )
    if n_features <= 0:
        raise ValueError(f"n_features must be positive, got {n_features}.")
    if n_centers <= 0:
        raise ValueError(f"n_centers must be positive, got {n_centers}.")
    if cluster_std < 0:
        raise ValueError(f"cluster_std must be non-negative, got {cluster_std}.")

    rng = np.random.default_rng(seed)
    low, high = center_box
    true_centers = rng.uniform(low, high, size=(n_centers, n_features))

    # Assign each sample to a synthetic center and add Gaussian noise.
    assignments = rng.integers(0, n_centers, size=n_samples)
    noise = rng.normal(loc=0.0, scale=cluster_std, size=(n_samples, n_features))
    data = true_centers[assignments] + noise

    return np.ascontiguousarray(data, dtype=np.float64)


def _first_row_is_numeric(file_path: Path) -> bool:
    """Return True if every comma-separated token on the first non-empty line is numeric."""
    with file_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            tokens = [tok.strip() for tok in stripped.split(",")]
            try:
                for tok in tokens:
                    float(tok)
                return True
            except ValueError:
                return False
    return False


def load_csv_dataset(file_path: Union[str, Path]) -> np.ndarray:
    """Load a numerical CSV dataset into a contiguous ``float64`` NumPy array.

    Automatically handles CSV files both with and without a header row. Non-numeric
    columns (if present alongside numeric columns in a headered CSV) are ignored.

    Args:
        file_path: Path to the CSV file.

    Returns:
        Contiguous ``float64`` NumPy array of shape ``(n_samples, n_features)``.

    Raises:
        FileNotFoundError: If ``file_path`` does not exist.
        ValueError: If the file contains no numeric data or contains NaN/infinite values.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"CSV dataset not found: {path}")

    header = None if _first_row_is_numeric(path) else 0
    df = pd.read_csv(path, header=header)
    numeric_df = df.select_dtypes(include=[np.number])

    if numeric_df.empty or numeric_df.shape[0] == 0:
        raise ValueError(f"CSV file '{path}' contains no numeric rows/columns.")

    array = np.ascontiguousarray(numeric_df.to_numpy(dtype=np.float64))
    if not np.all(np.isfinite(array)):
        raise ValueError(f"CSV file '{path}' contains NaN or infinite values.")

    return array


def initialize_centers(
    data: np.ndarray,
    k: int,
    seed: int = 42,
) -> np.ndarray:
    """Deterministically pick ``k`` initial centroids from ``data`` using ``seed``.

    All execution backends (sequential, multicore, and distributed) call or receive
    the output of this function so they begin from the exact same initial centers.

    Args:
        data: Input dataset of shape ``(n_samples, n_features)``.
        k: Number of clusters / initial centroids to select.
        seed: Random seed passed to ``np.random.default_rng``.

    Returns:
        Contiguous ``float64`` NumPy array of shape ``(k, n_features)``.

    Raises:
        ValueError: If ``data`` is not 2D or ``k`` is not in ``[1, n_samples]``.
    """
    if data.ndim != 2 or data.shape[0] == 0:
        raise ValueError("data must be a non-empty 2D array.")
    n_samples = data.shape[0]
    if k <= 0 or k > n_samples:
        raise ValueError(f"k must be between 1 and {n_samples}, got {k}.")

    rng = np.random.default_rng(seed)
    chosen_indices = rng.choice(n_samples, size=k, replace=False)
    return np.ascontiguousarray(data[chosen_indices].copy(), dtype=np.float64)
