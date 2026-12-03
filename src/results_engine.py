"""Performance metric computation, interactive Plotly visualizations, and CSV/PDF export.

Computes Speedup S(n) = T(1) / T(n) and Parallel Efficiency E(n) = S(n) / n,
generates the 4 benchmark charts required for the Results dashboard, and exports
experiment history to CSV and a multi-page Matplotlib PDF performance report.
"""

from __future__ import annotations

import io
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from matplotlib.backends.backend_pdf import PdfPages
from plotly.subplots import make_subplots

# Force non-interactive backend so PDF rendering works safely from any thread/OS.
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def compute_speedup(baseline_time: float, parallel_time: float) -> float:
    """Compute speedup ``S(n) = T(1) / T(n)`` safely."""
    if baseline_time <= 0 or parallel_time <= 0:
        return 0.0
    return float(baseline_time / parallel_time)


def compute_efficiency(speedup: float, n_workers: int) -> float:
    """Compute parallel efficiency ``E(n) = S(n) / n`` safely."""
    if n_workers <= 0:
        return 0.0
    return float(speedup / n_workers)


def _format_mode_label(row: pd.Series) -> str:
    """Create a human-readable execution mode label including scheduling when set."""
    mode = str(row.get("mode", "unknown")).title()
    scheduling = row.get("scheduling")
    if mode.lower() == "multicore" and scheduling:
        return f"Multi-core ({scheduling})"
    if mode.lower() == "distributed" and row.get("fault_tolerance", False):
        return "Distributed (Fault-Tolerant)"
    return mode


def build_experiment_dataframe(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert raw experiment records into an enriched DataFrame with S(n) and E(n).

    Baselines ``T(1)`` are matched per ``(n_samples, n_features, k)`` group from
    Sequential runs (or ``n_workers == 1`` runs if no Sequential run is present).
    """
    if not records:
        return pd.DataFrame()

    df = pd.DataFrame(records).copy()
    if "mode_label" not in df.columns:
        df["mode_label"] = df.apply(_format_mode_label, axis=1)

    # Determine baseline T(1) per problem configuration (n_samples, n_features, k).
    group_cols = [c for c in ("n_samples", "n_features", "k") if c in df.columns]
    baselines: dict[tuple[Any, ...], float] = {}

    if group_cols:
        for key, group in df.groupby(group_cols, dropna=False):
            key_tuple = key if isinstance(key, tuple) else (key,)
            seq_rows = group[group["mode"].str.lower() == "sequential"]
            if not seq_rows.empty:
                baselines[key_tuple] = float(seq_rows["total_time"].mean())
            else:
                one_worker_rows = group[group["n_workers"] == 1]
                if not one_worker_rows.empty:
                    baselines[key_tuple] = float(one_worker_rows["total_time"].mean())

    speedups: list[float] = []
    efficiencies: list[float] = []
    for _, row in df.iterrows():
        key_tuple = tuple(row[c] for c in group_cols) if group_cols else ()
        raw_baseline = row.get("baseline_time", 0.0)
        row_baseline = 0.0 if pd.isna(raw_baseline) else float(raw_baseline)
        baseline = (
            row_baseline if row_baseline > 0.0 else baselines.get(key_tuple, 0.0)
        )
        if str(row.get("mode", "")).lower() == "sequential":
            sp = 1.0
            eff = 1.0
        elif baseline > 0:
            sp = compute_speedup(baseline, float(row["total_time"]))
            eff = compute_efficiency(sp, int(row.get("n_workers", 1)))
        else:
            raw_sp = row.get("speedup", 0.0)
            raw_eff = row.get("efficiency", 0.0)
            sp = 0.0 if pd.isna(raw_sp) else float(raw_sp)
            eff = 0.0 if pd.isna(raw_eff) else float(raw_eff)
        speedups.append(sp)
        efficiencies.append(eff)

    df["speedup"] = speedups
    df["efficiency"] = efficiencies
    df["efficiency_pct"] = df["efficiency"] * 100.0
    return df


def compute_kpis(df: pd.DataFrame) -> dict[str, Any]:
    """Compute summary KPI values for the Results dashboard cards."""
    if df.empty:
        return {
            "best_mode": "N/A",
            "best_time": 0.0,
            "max_speedup": 0.0,
            "best_efficiency_pct": 0.0,
            "peak_ram_mb": 0.0,
            "total_runs": 0,
        }

    grouped = (
        df.groupby("mode_label", as_index=False)["total_time"]
        .mean()
        .sort_values("total_time")
    )
    best_row = grouped.iloc[0]

    return {
        "best_mode": str(best_row["mode_label"]),
        "best_time": float(best_row["total_time"]),
        "max_speedup": float(df["speedup"].max()),
        "best_efficiency_pct": float(df["efficiency_pct"].max()),
        "peak_ram_mb": float(df["peak_ram_mb"].max())
        if "peak_ram_mb" in df.columns
        else 0.0,
        "total_runs": int(len(df)),
    }


def plot_execution_time_comparison(df: pd.DataFrame) -> go.Figure:
    """Chart 1: Bar chart comparing total execution time across execution modes."""
    fig = go.Figure()
    if df.empty:
        fig.update_layout(title="Execution Time Comparison (No data yet)")
        return fig

    agg = (
        df.groupby("mode_label", as_index=False)
        .agg(
            mean_time=("total_time", "mean"),
            std_time=("total_time", "std"),
            runs=("total_time", "count"),
        )
        .sort_values("mean_time")
    )
    agg["std_time"] = agg["std_time"].fillna(0.0)

    palette = px.colors.qualitative.Set2
    colors = [palette[i % len(palette)] for i in range(len(agg))]

    fig.add_trace(
        go.Bar(
            x=agg["mode_label"],
            y=agg["mean_time"],
            error_y=dict(type="data", array=agg["std_time"], visible=True),
            marker_color=colors,
            text=[f"{t:.3f}s" for t in agg["mean_time"]],
            textposition="outside",
            hovertemplate=(
                "Mode: %{x}<br>"
                "Mean Time: %{y:.4f}s<br>"
                "<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        title="1. Execution Time Comparison by Mode",
        xaxis_title="Execution Mode",
        yaxis_title="Total Execution Time (seconds)",
        template="plotly_white",
        height=400,
    )
    return fig


def plot_speedup_and_efficiency(df: pd.DataFrame) -> go.Figure:
    """Chart 2: Dual-axis chart of Speedup S(n) & Efficiency E(n) vs. worker count."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    if df.empty:
        fig.update_layout(title="Speedup & Efficiency vs. Workers (No data yet)")
        return fig

    agg = (
        df.groupby(["mode_label", "n_workers"], as_index=False)
        .agg(
            speedup=("speedup", "mean"),
            efficiency_pct=("efficiency_pct", "mean"),
        )
        .sort_values("n_workers")
    )

    worker_counts = sorted(agg["n_workers"].unique().tolist())
    if worker_counts:
        fig.add_trace(
            go.Scatter(
                x=worker_counts,
                y=worker_counts,
                mode="lines",
                name="Ideal Linear Speedup S(n) = n",
                line=dict(color="gray", dash="dash", width=2),
            ),
            secondary_y=False,
        )

    palette = px.colors.qualitative.Plotly
    for idx, (mode_label, grp) in enumerate(agg.groupby("mode_label")):
        color = palette[idx % len(palette)]
        fig.add_trace(
            go.Scatter(
                x=grp["n_workers"],
                y=grp["speedup"],
                mode="lines+markers",
                name=f"{mode_label} — Speedup S(n)",
                line=dict(color=color, width=2.5),
            ),
            secondary_y=False,
        )
        fig.add_trace(
            go.Scatter(
                x=grp["n_workers"],
                y=grp["efficiency_pct"],
                mode="lines+markers",
                name=f"{mode_label} — Efficiency (%)",
                line=dict(color=color, width=2, dash="dot"),
                marker=dict(symbol="diamond"),
            ),
            secondary_y=True,
        )

    fig.update_layout(
        title="2. Speedup S(n) & Parallel Efficiency E(n) vs. Number of Workers",
        xaxis_title="Number of Workers (n)",
        template="plotly_white",
        height=420,
        legend=dict(orientation="h", yanchor="bottom", y=-0.35),
    )
    fig.update_yaxes(title_text="Speedup S(n) = T(1) / T(n)", secondary_y=False)
    fig.update_yaxes(title_text="Parallel Efficiency E(n) (%)", secondary_y=True)
    return fig


def plot_chunk_size_effect(df: pd.DataFrame) -> go.Figure:
    """Chart 3: Impact of chunk size on total execution time across parallel modes."""
    fig = go.Figure()
    if df.empty or "chunk_size" not in df.columns:
        fig.update_layout(title="Effect of Chunk Size on Execution Time (No data yet)")
        return fig

    chunk_df = df[df["chunk_size"].notna() & (df["chunk_size"] > 0)].copy()
    if chunk_df.empty:
        fig.update_layout(
            title="3. Effect of Chunk Size (Run Multi-core or Distributed modes to populate)",
            template="plotly_white",
            height=400,
        )
        return fig

    agg = (
        chunk_df.groupby(["mode_label", "chunk_size"], as_index=False)
        .agg(mean_time=("total_time", "mean"))
        .sort_values("chunk_size")
    )

    for mode_label, grp in agg.groupby("mode_label"):
        fig.add_trace(
            go.Scatter(
                x=grp["chunk_size"].astype(str),
                y=grp["mean_time"],
                mode="lines+markers+text",
                name=str(mode_label),
                text=[f"{t:.3f}s" for t in grp["mean_time"]],
                textposition="top center",
            )
        )

    fig.update_layout(
        title="3. Effect of Chunk Size on Execution Time",
        xaxis_title="Chunk Size (points per chunk)",
        yaxis_title="Mean Execution Time (seconds)",
        template="plotly_white",
        height=400,
    )
    return fig


def plot_worker_timeline(
    worker_timeline: list[dict[str, Any]],
    title: str = "4. Worker Timeline (Load Balance)",
) -> go.Figure:
    """Chart 4: Gantt-style horizontal bar chart showing task execution per worker."""
    fig = go.Figure()
    if not worker_timeline:
        fig.update_layout(
            title=f"{title} (No timeline data yet)",
            template="plotly_white",
            height=400,
        )
        return fig

    tdf = pd.DataFrame(worker_timeline).copy()
    # Keep chart responsive if very small chunk sizes produced thousands of task bars.
    if len(tdf) > 1_500:
        max_iters_shown = sorted(tdf["iter_idx"].unique())[:10]
        tdf = tdf[tdf["iter_idx"].isin(max_iters_shown)]
        title = f"{title} (first {len(max_iters_shown)} iterations)"

    tdf["worker_id"] = tdf["worker_id"].astype(str)
    palette = px.colors.qualitative.Dark24

    for iter_idx, grp in tdf.groupby("iter_idx"):
        color = palette[int(iter_idx) % len(palette)]
        fig.add_trace(
            go.Bar(
                y=grp["worker_id"],
                x=grp["duration"],
                base=grp["start_offset"],
                orientation="h",
                name=f"Iter {int(iter_idx) + 1}",
                marker_color=color,
                customdata=np.stack(
                    [grp["chunk_idx"], grp["start_offset"], grp["end_offset"]], axis=-1
                ),
                hovertemplate=(
                    "Worker: %{y}<br>"
                    "Chunk: %{customdata[0]}<br>"
                    "Start: %{customdata[1]:.4f}s<br>"
                    "End: %{customdata[2]:.4f}s<br>"
                    "Duration: %{x:.4f}s<extra></extra>"
                ),
            )
        )

    n_workers = max(1, tdf["worker_id"].nunique())
    fig.update_layout(
        title=title,
        xaxis_title="Elapsed Time from Experiment Start (seconds)",
        yaxis_title="Worker",
        barmode="overlay",
        template="plotly_white",
        height=max(360, 140 + 45 * n_workers),
        showlegend=tdf["iter_idx"].nunique() <= 15,
    )
    return fig


def export_history_to_csv(records: list[dict[str, Any]] | pd.DataFrame) -> bytes:
    """Serialize experiment history records to UTF-8 CSV bytes."""
    df = (
        records.copy()
        if isinstance(records, pd.DataFrame)
        else build_experiment_dataframe(records)
    )
    drop_cols = [c for c in ("worker_timeline", "fault_events") if c in df.columns]
    export_df = df.drop(columns=drop_cols)
    return export_df.to_csv(index=False).encode("utf-8")


def export_pdf_report(
    records: list[dict[str, Any]] | pd.DataFrame,
    worker_timeline: list[dict[str, Any]] | None = None,
) -> bytes:
    """Generate a multi-page PDF Performance Report with KPIs, table, and charts."""
    df = (
        records.copy()
        if isinstance(records, pd.DataFrame)
        else build_experiment_dataframe(records)
    )
    kpis = compute_kpis(df)
    buffer = io.BytesIO()

    with PdfPages(buffer) as pdf:
        # Page 1: Title, KPI Summary, and Experiment History Table
        fig = plt.figure(figsize=(11, 8.5))
        fig.suptitle(
            "Large-Scale K-Means Clustering — Performance Report",
            fontsize=16,
            fontweight="bold",
            y=0.96,
        )

        ax_kpi = fig.add_axes([0.06, 0.72, 0.88, 0.16])
        ax_kpi.axis("off")
        kpi_lines = [
            f"Total Recorded Runs: {kpis['total_runs']}",
            f"Fastest Mode: {kpis['best_mode']} ({kpis['best_time']:.4f} s)",
            f"Peak Speedup S(n): {kpis['max_speedup']:.2f}x",
            f"Best Parallel Efficiency E(n): {kpis['best_efficiency_pct']:.1f}%",
            f"Peak Process-Tree RAM: {kpis['peak_ram_mb']:.1f} MB",
        ]
        ax_kpi.text(
            0.02,
            0.85,
            "\n".join(kpi_lines),
            fontsize=11,
            va="top",
            family="monospace",
            bbox=dict(boxstyle="round,pad=0.6", facecolor="#f4f6f8", edgecolor="#cccccc"),
        )

        ax_tbl = fig.add_axes([0.04, 0.08, 0.92, 0.60])
        ax_tbl.axis("off")
        if not df.empty:
            cols = [
                c
                for c in (
                    "mode_label",
                    "n_samples",
                    "k",
                    "n_workers",
                    "chunk_size",
                    "total_time",
                    "speedup",
                    "efficiency_pct",
                    "n_iterations",
                    "peak_ram_mb",
                )
                if c in df.columns
            ]
            tbl_df = df[cols].tail(16).copy()
            for num_col in ("total_time", "speedup", "efficiency_pct", "peak_ram_mb"):
                if num_col in tbl_df.columns:
                    tbl_df[num_col] = tbl_df[num_col].map(
                        lambda v: f"{v:.2f}" if pd.notna(v) else "-"
                    )
            table = ax_tbl.table(
                cellText=tbl_df.values,
                colLabels=tbl_df.columns,
                loc="center",
                cellLoc="center",
            )
            table.auto_set_font_size(False)
            table.set_fontsize(8)
            table.scale(1.0, 1.35)
        else:
            ax_tbl.text(0.5, 0.5, "No experiment results recorded.", ha="center")

        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        # Page 2: Execution Time, Speedup/Efficiency, and Chunk Size Effect
        if not df.empty:
            fig2, axes = plt.subplots(1, 3, figsize=(13, 4.8))
            fig2.suptitle("Benchmark Performance Charts", fontsize=14, fontweight="bold")

            # Subplot 1: Execution Time Comparison
            agg_time = df.groupby("mode_label", as_index=False)["total_time"].mean()
            axes[0].bar(agg_time["mode_label"], agg_time["total_time"], color="#4C78A8")
            axes[0].set_title("Execution Time by Mode")
            axes[0].set_ylabel("Time (s)")
            axes[0].tick_params(axis="x", rotation=20)

            # Subplot 2: Speedup vs Workers
            agg_sp = df.groupby(["mode_label", "n_workers"], as_index=False)[
                "speedup"
            ].mean()
            workers = sorted(agg_sp["n_workers"].unique())
            if workers:
                axes[1].plot(workers, workers, "k--", label="Ideal")
            for mode_lbl, grp in agg_sp.groupby("mode_label"):
                grp_s = grp.sort_values("n_workers")
                axes[1].plot(
                    grp_s["n_workers"], grp_s["speedup"], marker="o", label=mode_lbl
                )
            axes[1].set_title("Speedup S(n) vs. Workers")
            axes[1].set_xlabel("Workers (n)")
            axes[1].set_ylabel("Speedup S(n)")
            axes[1].legend(fontsize=7)

            # Subplot 3: Chunk Size Effect
            chunk_df = df[df["chunk_size"].notna() & (df["chunk_size"] > 0)]
            if not chunk_df.empty:
                agg_ch = chunk_df.groupby(["mode_label", "chunk_size"], as_index=False)[
                    "total_time"
                ].mean()
                for mode_lbl, grp in agg_ch.groupby("mode_label"):
                    grp_s = grp.sort_values("chunk_size")
                    axes[2].plot(
                        grp_s["chunk_size"].astype(str),
                        grp_s["total_time"],
                        marker="s",
                        label=mode_lbl,
                    )
                axes[2].legend(fontsize=7)
            else:
                axes[2].text(0.5, 0.5, "No chunked runs", ha="center", va="center")
            axes[2].set_title("Effect of Chunk Size")
            axes[2].set_xlabel("Chunk Size")
            axes[2].set_ylabel("Time (s)")

            fig2.tight_layout(rect=[0, 0, 1, 0.93])
            pdf.savefig(fig2, bbox_inches="tight")
            plt.close(fig2)

        # Page 3: Worker Timeline (if available)
        if worker_timeline:
            tdf = pd.DataFrame(worker_timeline)
            if len(tdf) > 1_000:
                tdf = tdf[tdf["iter_idx"] < 5]
            fig3, ax3 = plt.subplots(figsize=(11, 5.5))
            workers_unique = sorted(tdf["worker_id"].astype(str).unique())
            y_map = {w: idx for idx, w in enumerate(workers_unique)}
            for _, row in tdf.iterrows():
                ax3.barh(
                    y_map[str(row["worker_id"])],
                    row["duration"],
                    left=row["start_offset"],
                    height=0.55,
                    color="#54A24B",
                    edgecolor="white",
                    linewidth=0.4,
                )
            ax3.set_yticks(list(y_map.values()))
            ax3.set_yticklabels(workers_unique, fontsize=8)
            ax3.set_xlabel("Elapsed Time (s)")
            ax3.set_title("Worker Timeline (Load Balance)")
            fig3.tight_layout()
            pdf.savefig(fig3, bbox_inches="tight")
            plt.close(fig3)

    buffer.seek(0)
    return buffer.getvalue()
