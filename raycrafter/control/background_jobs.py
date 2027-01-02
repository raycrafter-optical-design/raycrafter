"""Long calculations as background jobs, for clients that time out on a long call (#256).

A calculation may take many minutes, longer than an MCP client waits for one reply.
``BackgroundJobs`` starts one in a worker process of its own and returns a job id at once;
``status`` says how far it has got, ``result`` gives the numbers when it is done, and ``cancel``
stops it. The design is copied when the job starts (it goes to the worker as ``state_to_dict``
data), so later edits do not touch it. Each job has its own process, killed when it ends, is
cancelled, or on ``close`` (also at exit); a worker also ends by itself if its parent dies.

A process takes seconds to load Optiland (some 10 s on a slow or busy computer). A window that is
likely to start a job calls ``keep_ready`` when it opens: one process then stands by for the next
job, and goes back to standing by after it, until ``let_go``, when the window closes.
``tolerance_jobs`` and ``gap_search_jobs`` are the kinds there are. No Qt, no MCP library.
"""

from __future__ import annotations

import atexit
import threading
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any

from raycrafter.worker_process import WorkerProcess, worker_command

MAX_RUNNING_JOBS = 2  # each takes a core for minutes, or several (``core.work_sharing``)
# What a worker is fed that is not what the user or the agent asked for
NO_INPUTS = {"state", "gap_names", "save_folder", "is_temporary", "designs_folder", "stop_file"}
MAX_KEPT_JOBS = 20  # finished jobs kept for ``result``; the oldest are forgotten


def _now() -> str:
    """ISO 8601, local time."""
    return datetime.now().isoformat(timespec="seconds")


@dataclass
class Job:
    """One job: its worker and what is known of it (guarded by ``BackgroundJobs._lock``)."""

    job_id: str
    worker: WorkerProcess
    design: dict  # the design it was started on (``state_to_dict`` data), before this run's changes
    started_at: str = field(default_factory=_now)
    started: float = field(default_factory=time.monotonic)
    finished: float | None = None
    state: str = "running"  # running, done, failed or cancelled
    fraction: float = 0.0
    text: str = "Starting"
    best_so_far: dict | None = None  # from a search that tells it
    news: dict = field(default_factory=dict)  # what else the progress lines said, by name
    result: dict | None = None
    error: str | None = None
    asked: Mapping[str, Any] = field(default_factory=dict)  # what it was started with, in short
    finished_at: str = ""  # as ``started_at``


class BackgroundJobs:
    """Starts, follows and stops background jobs of one kind. Thread-safe.

    Parameters
    ----------
    worker_module : str
        The module that is run as the worker (see ``raycrafter.worker_process``).
    what : str
        What one job is, for messages, e.g. "tolerance analysis".
    what_plural : str
        The same of several.
    status_tool, cancel_tool : str
        The agent tools that follow and stop such a job, for messages.
    """

    def __init__(
        self, worker_module: str, what: str, what_plural: str, status_tool: str, cancel_tool: str
    ) -> None:
        self.worker_command = worker_command(worker_module)
        self.what, self.what_plural = what, what_plural
        self.status_tool, self.cancel_tool = status_tool, cancel_tool
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._keeps_ready = False  # between ``keep_ready`` and ``let_go``
        self._ready: WorkerProcess | None = None  # the worker standing by
        atexit.register(self.close)

    def keep_ready(self) -> None:
        """Have a worker process stand by from now on, so that the next job starts at once."""
        with self._lock:
            self._keeps_ready = True
            if self._ready is None or not self._ready.is_running:
                self._ready = self._new_worker()
                self._ready.start()

    def let_go(self) -> None:
        """End the worker process that stands by, and keep none any more. A job under way goes on."""
        with self._lock:
            self._keeps_ready = False
            ready, self._ready = self._ready, None
        if ready is not None:
            ready.close()

    def _new_worker(self) -> WorkerProcess:
        return WorkerProcess(self.worker_command, f"The {self.what} process stopped")

    def _finish_with(self, worker: WorkerProcess) -> None:
        """A job is done with its worker: it stands by for the next one if that is wanted."""
        with self._lock:
            if self._keeps_ready and self._ready is None and worker.is_running:
                self._ready = worker
                return
        worker.close()

    def start_job(self, request: dict, design: dict) -> str:
        """Start a job and return its id: ``request`` is what its worker is fed, and ``design``
        (``state_to_dict`` data) the design it is started on.

        Raises
        ------
        ValueError
            If ``MAX_RUNNING_JOBS`` are running already.
        """
        with self._lock:
            if sum(job.state == "running" for job in self._jobs.values()) >= MAX_RUNNING_JOBS:
                raise ValueError(
                    f"{MAX_RUNNING_JOBS} {self.what_plural} are running already: wait for one "
                    f"({self.status_tool}) or cancel one ({self.cancel_tool})"
                )
            ready, self._ready = self._ready, None
            asked = {name: value for name, value in request.items() if name not in NO_INPUTS}
            job = Job(uuid.uuid4().hex[:8], ready or self._new_worker(), design, asked=asked)
            self._jobs[job.job_id] = job
            for old in [j for j in self._jobs.values() if j.state != "running"][:-MAX_KEPT_JOBS]:
                del self._jobs[old.job_id]
        threading.Thread(target=self._run, args=(job, request), daemon=True).start()
        return job.job_id

    def status(self, job_id: str) -> dict:
        """How a job stands: state (running, done, failed, cancelled), progress_percent, what
        it is doing, elapsed_s, and (while running, a rough guess from the pace so far)
        estimated_remaining_s; best_so_far, where the search tells it (its worker sends it with its
        progress); error says why a job failed."""
        with self._lock:
            job = self._job(job_id)
            end = job.finished if job.finished is not None else time.monotonic()
            elapsed = end - job.started
            status = {
                "job_id": job_id,
                "state": job.state,
                "progress_percent": round(100 * job.fraction, 1),
                "doing": job.text,
                "elapsed_s": round(elapsed, 1),
            }
            if job.state == "running" and job.fraction > 0.02:
                status["estimated_remaining_s"] = round(elapsed * (1 - job.fraction) / job.fraction)
            if job.best_so_far is not None:
                status["best_so_far"] = job.best_so_far
            if job.error is not None:
                status["error"] = job.error
            return status

    def news(self, job_id: str) -> dict:
        """The latest of each thing that a job's worker sent as ``news`` with its progress."""
        with self._lock:
            return dict(self._job(job_id).news)

    def kept_jobs(self) -> list[Job]:
        """Every job that is still known, in the order they were started, as they are now."""
        with self._lock:
            return [replace(job) for job in self._jobs.values()]

    def result(self, job_id: str) -> dict:
        """What a finished job's worker replied.

        Raises
        ------
        ValueError
            If the job is unknown, still running (the message says how far it is), failed or
            cancelled.
        """
        with self._lock:
            job = self._job(job_id)
            if job.state == "running":
                raise ValueError(
                    f"Job {job_id} is still running ({100 * job.fraction:.0f} % done, "
                    f"{job.text}): ask again with {self.status_tool}"
                )
            if job.state != "done":
                raise ValueError(f"Job {job_id} {job.state}: {job.error or 'no result'}")
            assert job.result is not None
            return job.result

    def cancel(self, job_id: str) -> dict:
        """Stop a running job (its worker is killed) and return its status; a job that has
        ended is left as it is."""
        with self._lock:
            job = self._job(job_id)
            if job.state == "running":
                job.state, job.finished, job.error = "cancelled", time.monotonic(), "cancelled"
                job.finished_at = _now()
        job.worker.close()  # outside the lock: it waits for the process to be gone
        return self.status(job_id)

    def close(self) -> None:
        """Cancel every running job, so that no process is left behind."""
        self.let_go()
        with self._lock:
            running = [job for job in self._jobs.values() if job.state == "running"]
        for job in running:
            self.cancel(job.job_id)

    def _job(self, job_id: str) -> Job:
        if job_id not in self._jobs:
            raise ValueError(f"There is no {self.what} job {job_id!r}")
        return self._jobs[job_id]

    def _run(self, job: Job, request: dict) -> None:
        """A job's thread: wait for the worker's reply, noting its progress."""

        def news(line: dict) -> None:
            with self._lock:
                job.fraction, job.text = line["progress"], line["text"]
                job.best_so_far = line.get("best_so_far", job.best_so_far)
                job.news.update(line.get("news") or {})
                cancelled = job.state != "running"
            if cancelled:
                # Cancelled before its process had started, so ``cancel`` found none to stop.
                job.worker.close()

        with self._lock:
            cancelled = job.state != "running"
        if cancelled:  # before it began
            job.worker.close()
            return
        state, result, error = "done", None, None
        try:
            reply = job.worker.exchange(request, on_progress=news)
            if "refused" in reply:
                state, error = "failed", reply["refused"]
            elif "error" in reply:
                state, error = "failed", reply["error"]
            else:
                result = reply["result"]
        except Exception as stopped:  # the worker stopped, or its reply made no sense
            # Any error must end the job, or it would count as running for good.
            state, error = "failed", str(stopped) or type(stopped).__name__
            job.worker.close()
        with self._lock:
            cancelled = job.state != "running"
        if cancelled:
            job.worker.close()
        else:
            self._finish_with(job.worker)
        with self._lock:
            if job.state == "running":  # not cancelled meanwhile
                job.state, job.result, job.error = state, result, error
                job.finished, job.finished_at = time.monotonic(), _now()
                if state == "done":
                    job.fraction, job.text = 1.0, "Done"
