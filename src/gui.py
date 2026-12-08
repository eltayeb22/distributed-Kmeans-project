"""Streamlit GUI for configuring, monitoring, and benchmarking Large-Scale K-Means.

Run from the project root with:
    streamlit run src/gui.py
"""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

# Ensure project root is importable when launched via `streamlit run src/gui.py`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_generator import (  # noqa: E402
    MAX_SAMPLES,
    generate_dataset,
    initialize_centers,
    load_csv_dataset,
)
from src.monitor import ExperimentMonitor  # noqa: E402
from src.problems.distributed import run_distributed_kmeans  # noqa: E402
from src.problems.multicore import run_multicore_kmeans  # noqa: E402
from src.problems.sequential import run_sequential_kmeans  # noqa: E402
from src.results_engine import (  # noqa: E402
    build_experiment_dataframe,
    compute_kpis,
    export_history_to_csv,
    export_pdf_report,
    plot_chunk_size_effect,
    plot_execution_time_comparison,
    plot_speedup_and_efficiency,
    plot_worker_timeline,
)


def _init_session_state() -> None:
    """Initialize Streamlit session state containers once per browser session."""
    if "experiment_history" not in st.session_state:
        st.session_state["experiment_history"] = []
    if "run_timelines" not in st.session_state:
        st.session_state["run_timelines"] = {}
    if "synth_n_samples" not in st.session_state:
        st.session_state["synth_n_samples"] = 10_000
    if "runner_state" not in st.session_state:
        st.session_state["runner_state"] = {
            "lock": threading.Lock(),
            "is_running": False,
            "finished_trigger": False,
            "monitor": ExperimentMonitor(sample_interval=0.25),
            "cancel_event": threading.Event(),
            "thread": None,
            "pending_records": [],
            "pending_timelines": {},
            "last_error": None,
            "last_status": "Ready",
        }


def _drain_pending_results() -> None:
    """Move completed run records from thread-safe buffer into ``st.session_state``."""
    runner = st.session_state["runner_state"]
    with runner["lock"]:
        if runner["pending_records"]:
            st.session_state["experiment_history"].extend(runner["pending_records"])
            runner["pending_records"].clear()
        if runner["pending_timelines"]:
            st.session_state["run_timelines"].update(runner["pending_timelines"])
            runner["pending_timelines"].clear()


def _execute_experiment_worker(
    runner: dict[str, Any],
    data: Any,
    initial_centers: Any,
    config: dict[str, Any],
) -> None:
    """Background worker thread executing one or all K-Means modes."""
    monitor: ExperimentMonitor = runner["monitor"]
    cancel_event: threading.Event = runner["cancel_event"]

    mode_choice = config["mode"]
    if mode_choice == "Run All Three Modes":
        modes_to_run = ["Sequential", "Multi-core", "Distributed"]
    else:
        modes_to_run = [mode_choice]

    repetitions = int(config["repetitions"])
    total_runs = len(modes_to_run) * repetitions
    monitor.start(total_runs=total_runs)

    seq_baseline_time: float | None = None
    run_counter = 0

    try:
        for rep in range(1, repetitions + 1):
            for mode_name in modes_to_run:
                if cancel_event.is_set():
                    break

                max_iter = int(config["max_iter"])
                n_workers = int(config["n_workers"])
                chunk_size = int(config["chunk_size"])
                scheduling = str(config["scheduling"])
                load_balancing = str(config.get("load_balancing", "balanced"))
                fault_tol = bool(config["simulate_fault_tolerance"])

                timeline_offset = len(monitor.snapshot()["worker_timeline"])

                if mode_name == "Sequential":
                    label = f"Sequential (rep {rep}/{repetitions})"
                    monitor.begin_run(
                        mode="sequential",
                        n_workers=1,
                        max_iter=max_iter,
                        run_index=run_counter,
                        label=label,
                    )
                    res = run_sequential_kmeans(
                        data=data,
                        initial_centers=initial_centers,
                        max_iter=max_iter,
                        tol=float(config["tol"]),
                        progress_callback=monitor.on_progress,
                        cancel_event=cancel_event,
                    )
                    if not res.cancelled:
                        seq_baseline_time = res.total_time
                elif mode_name == "Multi-core":
                    label = (
                        f"Multi-core ({scheduling}, {load_balancing}, "
                        f"rep {rep}/{repetitions})"
                    )
                    monitor.begin_run(
                        mode="multicore",
                        n_workers=n_workers,
                        max_iter=max_iter,
                        run_index=run_counter,
                        label=label,
                    )
                    res = run_multicore_kmeans(
                        data=data,
                        initial_centers=initial_centers,
                        n_workers=n_workers,
                        chunk_size=chunk_size,
                        scheduling=scheduling,
                        load_balancing=load_balancing,
                        max_iter=max_iter,
                        tol=float(config["tol"]),
                        progress_callback=monitor.on_progress,
                        cancel_event=cancel_event,
                    )
                else:
                    label = (
                        f"Distributed ({'FT' if fault_tol else 'normal'}, "
                        f"rep {rep}/{repetitions})"
                    )
                    monitor.begin_run(
                        mode="distributed",
                        n_workers=n_workers,
                        max_iter=max_iter,
                        run_index=run_counter,
                        label=label,
                    )
                    res = run_distributed_kmeans(
                        data=data,
                        initial_centers=initial_centers,
                        n_workers=n_workers,
                        chunk_size=chunk_size,
                        max_iter=max_iter,
                        tol=float(config["tol"]),
                        simulate_fault_tolerance=fault_tol,
                        fault_iteration=0,
                        progress_callback=monitor.on_progress,
                        cancel_event=cancel_event,
                    )

                monitor.finish_run(res, label=label)
                snap = monitor.snapshot()
                run_counter += 1

                if not res.cancelled:
                    lb_suffix = f" | {load_balancing}" if res.mode == "multicore" else ""
                    run_id = (
                        f"{time.strftime('%H:%M:%S')} | {res.mode} | "
                        f"w={res.n_workers} | ch={res.chunk_size or '-'}{lb_suffix} | rep={rep}"
                    )
                    record = {
                        "run_id": run_id,
                        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "mode": res.mode,
                        "scheduling": res.scheduling,
                        "n_samples": int(data.shape[0]),
                        "n_features": int(data.shape[1]),
                        "k": int(initial_centers.shape[0]),
                        "n_workers": int(res.n_workers),
                        "chunk_size": res.chunk_size,
                        "repetition": rep,
                        "total_time": float(res.total_time),
                        "n_iterations": int(res.n_iterations),
                        "inertia": float(res.inertia),
                        "converged": bool(res.converged),
                        "baseline_time": seq_baseline_time or 0.0,
                        "peak_ram_mb": float(snap["peak_ram_mb"]),
                        "peak_cpu_percent": float(snap["peak_cpu_percent"]),
                        "fault_tolerance": bool(
                            res.mode == "distributed" and fault_tol
                        ),
                        "fault_events_count": len(res.fault_events),
                    }
                    with runner["lock"]:
                        runner["pending_records"].append(record)
                        run_timeline = res.worker_timeline or snap["worker_timeline"][timeline_offset:]
                        if run_timeline:
                            runner["pending_timelines"][run_id] = run_timeline

        with runner["lock"]:
            runner["last_status"] = (
                "Cancelled by user" if cancel_event.is_set() else "Completed"
            )
            runner["last_error"] = None
    except Exception as exc:  # noqa: BLE001
        monitor.log_event(f"Experiment failed: {exc}", "ERROR")
        with runner["lock"]:
            runner["last_error"] = str(exc)
            runner["last_status"] = f"Error: {exc}"
    finally:
        monitor.stop()
        with runner["lock"]:
            runner["is_running"] = False
            runner["finished_trigger"] = True


def _render_configure_tab() -> None:
    """Tab 1: Dataset configuration, K-Means & execution settings, and run controls."""
    runner = st.session_state["runner_state"]
    is_running = bool(runner["is_running"])

    col_data, col_exec = st.columns(2)

    with col_data:
        st.subheader("1. Dataset Configuration")
        data_source = st.radio(
            "Dataset Source",
            options=["Synthetic Dataset", "Upload CSV File"],
            horizontal=True,
            disabled=is_running,
        )

        uploaded_file = None
        n_features = 4
        n_centers_gen = 5

        if data_source == "Synthetic Dataset":
            st.caption("Quick size presets:")
            p1, p2, p3 = st.columns(3)
            if p1.button("10,000 pts", use_container_width=True, disabled=is_running):
                st.session_state["synth_n_samples"] = 10_000
            if p2.button("100,000 pts", use_container_width=True, disabled=is_running):
                st.session_state["synth_n_samples"] = 100_000
            if p3.button("1,000,000 pts", use_container_width=True, disabled=is_running):
                st.session_state["synth_n_samples"] = 1_000_000

            n_samples = st.number_input(
                "Number of Points",
                min_value=100,
                max_value=MAX_SAMPLES,
                value=int(st.session_state["synth_n_samples"]),
                step=5_000,
                disabled=is_running,
            )
            st.session_state["synth_n_samples"] = int(n_samples)

            c_dim, c_blobs = st.columns(2)
            n_features = c_dim.number_input(
                "Dimensions (Features)",
                min_value=2,
                max_value=100,
                value=4,
                disabled=is_running,
            )
            n_centers_gen = c_blobs.number_input(
                "Synthetic Blob Centers",
                min_value=2,
                max_value=50,
                value=5,
                disabled=is_running,
            )
        else:
            uploaded_file = st.file_uploader(
                "Upload numerical CSV dataset",
                type=["csv"],
                disabled=is_running,
            )

        st.subheader("2. K-Means Parameters")
        c_k, c_iter, c_seed = st.columns(3)
        k_clusters = c_k.number_input(
            "Clusters (K)", min_value=2, max_value=50, value=5, disabled=is_running
        )
        max_iter = c_iter.number_input(
            "Max Iterations", min_value=5, max_value=500, value=50, disabled=is_running
        )
        seed = c_seed.number_input(
            "Random Seed", min_value=0, max_value=999_999, value=42, disabled=is_running
        )
        tol = st.number_input(
            "Convergence Tolerance (tol)",
            min_value=0.0,
            max_value=1e-1,
            value=1e-4,
            format="%.6f",
            disabled=is_running,
        )

    with col_exec:
        st.subheader("3. Execution Configuration")
        mode = st.selectbox(
            "Execution Mode",
            options=["Run All Three Modes", "Sequential", "Multi-core", "Distributed"],
            disabled=is_running,
        )

        max_cpu = max(16, (os.cpu_count() or 4) * 2)
        default_workers = min(4, os.cpu_count() or 2)
        c_w, c_rep = st.columns(2)
        n_workers = c_w.number_input(
            "Number of Workers",
            min_value=1,
            max_value=max_cpu,
            value=default_workers,
            disabled=is_running,
        )
        repetitions = c_rep.number_input(
            "Repetitions (minimum 3 per project requirements)",
            min_value=3,
            max_value=10,
            value=3,
            disabled=is_running,
        )

        chunk_preset = st.selectbox(
            "Chunk Size",
            options=["100", "1,000", "10,000", "50,000", "Custom"],
            index=2,
            disabled=is_running,
        )
        if chunk_preset == "Custom":
            chunk_size = st.number_input(
                "Custom Chunk Size",
                min_value=10,
                max_value=500_000,
                value=5_000,
                step=500,
                disabled=is_running,
            )
        else:
            chunk_size = int(chunk_preset.replace(",", ""))

        scheduling = st.radio(
            "Multi-core Scheduling Strategy",
            options=["static", "dynamic"],
            horizontal=True,
            disabled=is_running,
        )

        load_balancing = st.radio(
            "Multi-core Load Balancing",
            options=["balanced", "imbalanced"],
            horizontal=True,
            disabled=is_running,
        )

        simulate_ft = st.toggle(
            "Simulate Worker Failure (Dask Fault Tolerance)",
            value=False,
            disabled=is_running or mode in ("Sequential", "Multi-core"),
            help=(
                "Gracefully closes one Dask worker mid-computation to demonstrate "
                "failure detection and automatic task rescheduling."
            ),
        )
        if simulate_ft and int(n_workers) < 2:
            st.warning("Fault tolerance simulation requires at least 2 workers.")

    st.divider()
    b_start, b_stop, b_status = st.columns([2, 2, 4])

    start_clicked = b_start.button(
        "Start Experiment",
        type="primary",
        use_container_width=True,
        disabled=is_running or (simulate_ft and int(n_workers) < 2),
    )
    stop_clicked = b_stop.button(
        "Stop Experiment",
        use_container_width=True,
        disabled=not is_running,
    )

    if stop_clicked and is_running:
        runner["cancel_event"].set()
        runner["monitor"].log_event("Cancellation requested by user...", "WARNING")
        b_status.warning("Stopping experiment gracefully...")
    elif is_running:
        b_status.info("Experiment is running in the background. Open Tab 2: Live Monitor.")
    else:
        if runner["last_error"]:
            b_status.error(f"Last run error: {runner['last_error']}")
        else:
            b_status.success(f"Status: {runner['last_status']}")

    if start_clicked and not is_running:
        try:
            if data_source == "Synthetic Dataset":
                data = generate_dataset(
                    n_samples=int(st.session_state["synth_n_samples"]),
                    n_features=int(n_features),
                    seed=int(seed),
                    n_centers=int(n_centers_gen),
                )
            else:
                if uploaded_file is None:
                    st.error("Please upload a numerical CSV file before starting.")
                    return
                with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
                    tmp.write(uploaded_file.getvalue())
                    tmp_path = tmp.name
                try:
                    data = load_csv_dataset(tmp_path)
                finally:
                    Path(tmp_path).unlink(missing_ok=True)

            initial_centers = initialize_centers(
                data, k=int(k_clusters), seed=int(seed)
            )
        except Exception as exc:  # noqa: BLE001
            st.error(f"Dataset preparation error: {exc}")
            return

        config = {
            "mode": mode,
            "n_workers": int(n_workers),
            "chunk_size": int(chunk_size),
            "scheduling": scheduling,
            "load_balancing": load_balancing,
            "repetitions": int(repetitions),
            "max_iter": int(max_iter),
            "tol": float(tol),
            "simulate_fault_tolerance": bool(simulate_ft),
        }

        runner["cancel_event"].clear()
        with runner["lock"]:
            runner["is_running"] = True
            runner["finished_trigger"] = False
            runner["last_error"] = None
            runner["last_status"] = "Running"

        thread = threading.Thread(
            target=_execute_experiment_worker,
            args=(runner, data, initial_centers, config),
            name="KMeansExperimentThread",
            daemon=True,
        )
        runner["thread"] = thread
        thread.start()
        st.rerun()


def _render_live_monitor_body() -> None:
    """Render live telemetry metrics, progress bar, resource curves, and event log."""
    runner = st.session_state["runner_state"]
    _drain_pending_results()

    monitor: ExperimentMonitor = runner["monitor"]
    snap = monitor.snapshot()

    if snap["is_running"]:
        st.info(
            f"Running **{snap['active_mode']}** — Iteration "
            f"{snap['current_iteration']} / {snap['max_iterations']}"
        )
    elif snap["event_logs"]:
        st.success("Latest experiment finished. Inspect results in Tab 3: Results.")
    else:
        st.info("No active experiment. Configure parameters in Tab 1 and click Start.")

    st.progress(
        float(snap["progress"]),
        text=f"Overall Progress: {snap['progress'] * 100:.0f}%",
    )

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Active Mode", str(snap["active_mode"]))
    m2.metric("Configured Workers", int(snap["configured_workers"]))
    m3.metric("Active Workers", int(snap["active_workers"]))
    m4.metric(
        "Tasks (Done / Failed)",
        f"{snap['completed_tasks']} / {snap['failed_tasks']}",
    )
    m5.metric("System CPU %", f"{snap['cpu_percent']:.1f}%")
    m6.metric(
        "Process-Tree RAM / Elapsed",
        f"{snap['ram_mb']:.1f} MB",
        delta=f"{snap['elapsed_time']:.2f}s",
    )

    c_cpu, c_ram = st.columns(2)
    with c_cpu:
        st.caption("System-wide CPU Utilization (%) over Time")
        if snap["cpu_history"]:
            cpu_df = pd.DataFrame(snap["cpu_history"]).set_index("elapsed")
            st.line_chart(cpu_df["cpu_percent"], height=220)
        else:
            st.caption("Waiting for samples...")

    with c_ram:
        st.caption("Process-Tree RAM Usage (MB) over Time")
        if snap["ram_history"]:
            ram_df = pd.DataFrame(snap["ram_history"]).set_index("elapsed")
            st.line_chart(ram_df["ram_mb"], height=220)
        else:
            st.caption("Waiting for samples...")

    st.subheader("Live Event Log")
    if snap["event_logs"]:
        lines = []
        for entry in snap["event_logs"]:
            prefix = f"[{entry['timestamp']} | +{entry['elapsed']}] [{entry['level']}]"
            lines.append(f"{prefix} {entry['message']}")
        st.code("\n".join(lines), language="text")
    else:
        st.caption("Events, iteration completions, and Dask fault recovery logs appear here.")

    # When the background thread finishes while this fragment is polling, rerun the
    # full app once so Tab 1 buttons and Tab 3 Results immediately update.
    if runner["finished_trigger"] and not runner["is_running"]:
        with runner["lock"]:
            runner["finished_trigger"] = False
        st.rerun()


@st.fragment(run_every=0.5)
def _live_monitor_auto_fragment() -> None:
    """Auto-refreshing fragment active while an experiment runs in the background."""
    _render_live_monitor_body()


def _render_live_monitor_tab() -> None:
    """Tab 2: Live system & task execution monitor."""
    runner = st.session_state["runner_state"]
    if runner["is_running"]:
        _live_monitor_auto_fragment()
    else:
        _render_live_monitor_body()
        if st.button("Refresh Monitor Snapshot"):
            st.rerun()


def _render_results_tab() -> None:
    """Tab 3: KPI summary cards, 4 interactive benchmark charts, and CSV/PDF exports."""
    _drain_pending_results()
    history: list[dict[str, Any]] = st.session_state["experiment_history"]

    if not history:
        st.info("Run an experiment in Tab 1 to populate KPIs, charts, and exports.")
        return

    df = build_experiment_dataframe(history)
    kpis = compute_kpis(df)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Best Mode", kpis["best_mode"], delta=f"{kpis['best_time']:.3f}s avg")
    k2.metric("Max Speedup S(n)", f"{kpis['max_speedup']:.2f}x")
    k3.metric("Best Parallel Efficiency E(n)", f"{kpis['best_efficiency_pct']:.1f}%")
    k4.metric("Peak RAM", f"{kpis['peak_ram_mb']:.1f} MB")

    st.divider()

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(plot_execution_time_comparison(df), use_container_width=True)
    with c2:
        st.plotly_chart(plot_speedup_and_efficiency(df), use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(plot_chunk_size_effect(df), use_container_width=True)
    with c4:
        timelines: dict[str, list[dict[str, Any]]] = st.session_state["run_timelines"]
        selected_timeline: list[dict[str, Any]] = []
        if timelines:
            timeline_keys = list(reversed(list(timelines.keys())))
            chosen_run = st.selectbox(
                "Select Run for Worker Timeline",
                options=timeline_keys,
            )
            selected_timeline = timelines.get(chosen_run, [])
        st.plotly_chart(
            plot_worker_timeline(selected_timeline), use_container_width=True
        )

    st.subheader("Experiment History")
    display_cols = [
        c
        for c in (
            "timestamp",
            "mode_label",
            "n_samples",
            "n_features",
            "k",
            "n_workers",
            "chunk_size",
            "repetition",
            "total_time",
            "speedup",
            "efficiency_pct",
            "n_iterations",
            "inertia",
            "peak_ram_mb",
            "fault_tolerance",
            "fault_events_count",
        )
        if c in df.columns
    ]
    st.dataframe(df[display_cols], use_container_width=True, hide_index=True)

    exp_col1, exp_col2, exp_col3 = st.columns([2, 2, 1])
    csv_bytes = export_history_to_csv(df)
    exp_col1.download_button(
        label="Export Results to CSV",
        data=csv_bytes,
        file_name="kmeans_benchmark_results.csv",
        mime="text/csv",
        use_container_width=True,
    )

    latest_tl = (
        list(st.session_state["run_timelines"].values())[-1]
        if st.session_state["run_timelines"]
        else None
    )
    pdf_bytes = export_pdf_report(df, worker_timeline=latest_tl)
    exp_col2.download_button(
        label="Export PDF Performance Report",
        data=pdf_bytes,
        file_name="kmeans_performance_report.pdf",
        mime="application/pdf",
        use_container_width=True,
    )

    if exp_col3.button("Clear History", use_container_width=True):
        st.session_state["experiment_history"] = []
        st.session_state["run_timelines"] = {}
        st.rerun()


def main() -> None:
    """Entry point for the Streamlit benchmark application."""
    st.set_page_config(
        page_title="Distributed K-Means Benchmark",
        page_icon="📊",
        layout="wide",
    )
    _init_session_state()

    st.title("Large-Scale Distributed K-Means Clustering Benchmark")
    st.caption(
        "Compare Sequential NumPy, Multi-core (multiprocessing.Pool), and "
        "Distributed (Dask) execution up to 1,000,000 data points."
    )

    tab1, tab2, tab3 = st.tabs(["Configure & Run", "Live Monitor", "Results"])
    with tab1:
        _render_configure_tab()
    with tab2:
        _render_live_monitor_tab()
    with tab3:
        _render_results_tab()


if __name__ == "__main__":
    main()
