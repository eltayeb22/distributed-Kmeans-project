"""Background system and task telemetry monitor using ``psutil`` and threading.

``ExperimentMonitor`` samples live CPU (%) and process-tree RAM (MB) in a daemon
thread without blocking the Streamlit UI, while collecting per-iteration task
counts, active worker counts, worker task timestamps, and fault-recovery logs.
"""

from __future__ import annotations

import threading
import time
from typing import Any

import psutil


class ExperimentMonitor:
    """Thread-safe background monitor for CPU, RAM, task progress, and worker events.

    Args:
        sample_interval: Sampling period in seconds for the background ``psutil`` loop.
    """

    def __init__(self, sample_interval: float = 0.25) -> None:
        if sample_interval <= 0:
            raise ValueError(
                f"sample_interval must be positive, got {sample_interval}."
            )
        self.sample_interval = sample_interval
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._process = psutil.Process()

        self._is_running = False
        self._start_perf: float | None = None
        self._end_perf: float | None = None

        self._active_mode = "Idle"
        self._configured_workers = 0
        self._active_workers = 0
        self._completed_tasks = 0
        self._failed_tasks = 0
        self._current_iteration = 0
        self._max_iterations = 1
        self._current_run_index = 0
        self._total_runs = 1

        self._cpu_percent = 0.0
        self._peak_cpu_percent = 0.0
        self._ram_mb = 0.0
        self._peak_ram_mb = 0.0

        self._cpu_history: list[dict[str, float]] = []
        self._ram_history: list[dict[str, float]] = []
        self._worker_timeline: list[dict[str, Any]] = []
        self._event_logs: list[dict[str, str]] = []

    def _sample_process_tree_ram_mb(self) -> float:
        """Return RSS memory (MB) of the current process plus all live child workers."""
        total_bytes = 0
        try:
            total_bytes += self._process.memory_info().rss
            for child in self._process.children(recursive=True):
                try:
                    total_bytes += child.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
        return total_bytes / (1024.0 * 1024.0)

    def _sampler_loop(self) -> None:
        """Background daemon loop sampling CPU and RAM until ``stop()`` is called."""
        # Prime psutil cpu_percent so the first timed reading is meaningful.
        psutil.cpu_percent(interval=None)
        while not self._stop_event.is_set():
            cpu = float(psutil.cpu_percent(interval=None))
            ram_mb = self._sample_process_tree_ram_mb()

            with self._lock:
                elapsed = (
                    time.perf_counter() - self._start_perf
                    if self._start_perf is not None
                    else 0.0
                )
                self._cpu_percent = cpu
                self._peak_cpu_percent = max(self._peak_cpu_percent, cpu)
                self._ram_mb = ram_mb
                self._peak_ram_mb = max(self._peak_ram_mb, ram_mb)
                self._cpu_history.append({"elapsed": elapsed, "cpu_percent": cpu})
                self._ram_history.append({"elapsed": elapsed, "ram_mb": ram_mb})

            self._stop_event.wait(self.sample_interval)

    def start(self, total_runs: int = 1) -> None:
        """Reset counters and launch the background ``psutil`` sampling thread."""
        with self._lock:
            self._stop_event.clear()
            self._is_running = True
            self._start_perf = time.perf_counter()
            self._end_perf = None

            self._active_mode = "Starting"
            self._configured_workers = 0
            self._active_workers = 0
            self._completed_tasks = 0
            self._failed_tasks = 0
            self._current_iteration = 0
            self._max_iterations = 1
            self._current_run_index = 0
            self._total_runs = max(1, total_runs)

            self._cpu_percent = float(psutil.cpu_percent(interval=None))
            self._ram_mb = self._sample_process_tree_ram_mb()
            self._peak_cpu_percent = self._cpu_percent
            self._peak_ram_mb = self._ram_mb

            self._cpu_history = [{"elapsed": 0.0, "cpu_percent": self._cpu_percent}]
            self._ram_history = [{"elapsed": 0.0, "ram_mb": self._ram_mb}]
            self._worker_timeline = []
            self._event_logs = []

        self.log_event(f"Experiment started ({total_runs} scheduled run(s)).", "INFO")
        self._thread = threading.Thread(
            target=self._sampler_loop, name="ExperimentMonitorThread", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        """Stop the background sampling thread and freeze elapsed time."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        with self._lock:
            self._is_running = False
            self._active_workers = 0
            if self._end_perf is None:
                self._end_perf = time.perf_counter()

    def begin_run(
        self,
        mode: str,
        n_workers: int,
        max_iter: int,
        run_index: int = 0,
        label: str | None = None,
    ) -> None:
        """Update active run metadata when starting a mode/repetition."""
        with self._lock:
            self._active_mode = label or mode
            self._configured_workers = max(0, int(n_workers))
            # Sequential execution has one active process. Parallel backends report
            # their actually active worker count through progress events.
            self._active_workers = 1 if mode.lower() == "sequential" else 0
            self._current_iteration = 0
            self._max_iterations = max(1, max_iter)
            self._current_run_index = run_index
        self.log_event(
            f"Run {run_index + 1}/{self._total_runs}: started {self._active_mode} "
            f"(workers={n_workers}, max_iter={max_iter}).",
            "INFO",
        )

    def finish_run(self, result: Any, label: str | None = None) -> None:
        """Record completion or cancellation of a single K-Means execution."""
        run_label = label or getattr(result, "mode", self._active_mode)
        if getattr(result, "cancelled", False):
            self.log_event(
                f"{run_label} cancelled after {result.n_iterations} iteration(s).",
                "WARNING",
            )
        else:
            self.log_event(
                f"{run_label} finished in {result.total_time:.3f}s "
                f"({result.n_iterations} iterations, inertia={result.inertia:,.2f}).",
                "SUCCESS",
            )

    def log_event(self, message: str, level: str = "INFO") -> None:
        """Append a timestamped event message to the live log buffer."""
        with self._lock:
            elapsed = (
                time.perf_counter() - self._start_perf
                if self._start_perf is not None
                else 0.0
            )
            self._event_logs.append(
                {
                    "timestamp": time.strftime("%H:%M:%S"),
                    "elapsed": f"{elapsed:6.2f}s",
                    "level": level,
                    "message": message,
                }
            )

    def on_progress(self, event: dict[str, Any]) -> None:
        """Ingest per-iteration telemetry emitted by sequential/multicore/distributed."""
        with self._lock:
            event_type = event.get("event_type", "iteration")
            if "active_workers" in event:
                self._active_workers = int(event["active_workers"])
            if "max_iter" in event:
                self._max_iterations = max(1, int(event["max_iter"]))
            if "iter_idx" in event:
                self._current_iteration = int(event["iter_idx"]) + 1

            self._completed_tasks += int(event.get("completed_tasks_delta", 0))
            self._failed_tasks += int(event.get("failed_tasks_delta", 0))

            entries = event.get("timeline_entries")
            if entries:
                self._worker_timeline.extend(entries)

            fault = event.get("fault_event")
            if event_type == "fault_detected" and fault is not None:
                self.log_event(
                    f"[FAULT DETECTED] Worker {fault['victim_worker_address']} closed at "
                    f"iter={fault['iter_idx']} (t={fault['fault_triggered_at']:.3f}s, "
                    f"detected={fault['failure_detected_at']:.3f}s). "
                    f"Remaining workers={fault['remaining_worker_count']}. "
                    "Dask rescheduling unfinished tasks...",
                    "FAULT",
                )
            elif event_type == "fault_recovered" and fault is not None:
                self.log_event(
                    f"[RECOVERY COMPLETE] Unfinished tasks rescheduled and completed at "
                    f"t={fault['recovery_completed_at']:.3f}s "
                    f"(recovery={fault['recovery_duration']:.3f}s).",
                    "RECOVERY",
                )

    def snapshot(self) -> dict[str, Any]:
        """Return a thread-safe snapshot dictionary for non-blocking UI rendering."""
        with self._lock:
            if self._start_perf is None:
                elapsed = 0.0
            elif self._is_running or self._end_perf is None:
                elapsed = time.perf_counter() - self._start_perf
            else:
                elapsed = self._end_perf - self._start_perf

            iter_frac = min(1.0, self._current_iteration / max(1, self._max_iterations))
            overall_progress = min(
                1.0,
                (self._current_run_index + iter_frac) / max(1, self._total_runs),
            )
            if not self._is_running and self._start_perf is not None:
                overall_progress = 1.0

            return {
                "is_running": self._is_running,
                "elapsed_time": elapsed,
                "active_mode": self._active_mode,
                "configured_workers": self._configured_workers,
                "active_workers": self._active_workers,
                "completed_tasks": self._completed_tasks,
                "failed_tasks": self._failed_tasks,
                "current_iteration": self._current_iteration,
                "max_iterations": self._max_iterations,
                "current_run_index": self._current_run_index,
                "total_runs": self._total_runs,
                "progress": overall_progress,
                "cpu_percent": self._cpu_percent,
                "peak_cpu_percent": self._peak_cpu_percent,
                "ram_mb": self._ram_mb,
                "peak_ram_mb": self._peak_ram_mb,
                "cpu_history": list(self._cpu_history),
                "ram_history": list(self._ram_history),
                "worker_timeline": list(self._worker_timeline),
                "event_logs": list(self._event_logs),
            }
