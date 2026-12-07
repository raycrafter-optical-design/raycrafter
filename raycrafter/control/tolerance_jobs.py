"""Tolerance analyses as background jobs, for clients that time out on a long call (#256).

A tolerance analysis may take many minutes, longer than an MCP client waits for one reply.
``ToleranceJobs`` starts one in a worker process of its own (``tolerance_job_worker``) and
returns a job id at once; ``status`` says how far it has got, ``result`` gives the numbers when
it is done, and ``cancel`` stops it. The design is copied when the job starts (it goes to the
worker as ``state_to_dict`` data), so later edits do not touch it. Each job has its own
process, killed when it ends, is cancelled, or on ``close`` (also at exit); a worker also ends
by itself if its parent dies. No Qt, no MCP library.
"""

from __future__ import annotations

import atexit
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime

from raycrafter.control.tolerance_report_view import OpenToleranceReport, ReportSnapshot
from raycrafter.worker_process import WorkerProcess, worker_command

WORKER_COMMAND = worker_command("raycrafter.control.tolerance_job_worker")
MAX_RUNNING_JOBS = 2  # each takes a core for minutes
MAX_KEPT_JOBS = 20  # finished jobs kept for ``result``; the oldest are forgotten


@dataclass
class _Job:
    """One analysis: its worker and what is known of it (guarded by ``ToleranceJobs._lock``)."""

    job_id: str
    worker: WorkerProcess
    design: dict  # the design it was started on (``state_to_dict`` data), before this run's changes
    started_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    started: float = field(default_factory=time.monotonic)
    finished: float | None = None
    state: str = "running"  # running, done, failed or cancelled
    fraction: float = 0.0
    text: str = "Starting"
    result: dict | None = None
    error: str | None = None


class ToleranceJobs:
    """Starts, follows and stops background tolerance analyses. Thread-safe."""

    def __init__(self) -> None:
        self._jobs: dict[str, _Job] = {}
        self._lock = threading.Lock()
        atexit.register(self.close)

    def start(
        self,
        state_data: dict,
        monte_carlo: bool = True,
        include_builds: bool = False,
        design_before_changes: dict | None = None,
    ) -> str:
        """Start an analysis of a design (``state_to_dict`` data) and return its job id.

        ``design_before_changes`` is the design as it was before the tolerance settings this
        run changed (they are the run's own, not the design's): ``get_open_tolerance_report``
        compares the design with it to tell if the result is out of date. ``state_data`` if
        omitted.

        Raises
        ------
        ValueError
            If ``MAX_RUNNING_JOBS`` are running already.
        """
        with self._lock:
            if sum(job.state == "running" for job in self._jobs.values()) >= MAX_RUNNING_JOBS:
                raise ValueError(
                    f"{MAX_RUNNING_JOBS} tolerance analyses are running already: wait for one "
                    "(tolerance_status) or cancel one (cancel_tolerance_analysis)"
                )
            job = _Job(
                uuid.uuid4().hex[:8],
                WorkerProcess(WORKER_COMMAND, "The analysis process stopped"),
                design_before_changes if design_before_changes is not None else state_data,
            )
            self._jobs[job.job_id] = job
            for old in [j for j in self._jobs.values() if j.state != "running"][:-MAX_KEPT_JOBS]:
                del self._jobs[old.job_id]
        request = {
            "state": state_data,
            "monte_carlo": monte_carlo,
            "include_builds": include_builds,
        }
        threading.Thread(target=self._run, args=(job, request), daemon=True).start()
        return job.job_id

    def status(self, job_id: str) -> dict:
        """How a job stands: state (running, done, failed, cancelled), progress_percent, what
        it is doing, elapsed_s, and (while running, a rough guess from the pace so far)
        estimated_remaining_s; error says why a job failed."""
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
            if job.error is not None:
                status["error"] = job.error
            return status

    def result(self, job_id: str) -> dict:
        """The numbers of a finished job (as ``run_tolerance_analysis`` returns them).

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
                    f"{job.text}): ask again with tolerance_status"
                )
            if job.state != "done":
                raise ValueError(f"Job {job_id} {job.state}: {job.error or 'no result'}")
            assert job.result is not None
            return job.result

    def report_snapshot(self) -> ReportSnapshot:
        """The newest finished job as an open report (``get_open_tolerance_report`` when no
        window is open), and a note on the running ones, if any."""
        with self._lock:
            done = [job for job in self._jobs.values() if job.state == "done"]
            running = [job for job in self._jobs.values() if job.state == "running"]
            report = None
            if done:
                job = max(done, key=lambda job: job.finished or 0.0)
                assert job.result is not None
                report = OpenToleranceReport(
                    job.result,
                    job.design,
                    job.started_at,
                    f"background job {job.job_id}",
                )
            note = None
            if running:
                newest = running[-1]
                note = f"job {newest.job_id}, {100 * newest.fraction:.0f} % done: {newest.text}"
        return ReportSnapshot(report, note)

    def cancel(self, job_id: str) -> dict:
        """Stop a running job (its worker is killed) and return its status; a job that has
        ended is left as it is."""
        with self._lock:
            job = self._job(job_id)
            if job.state == "running":
                job.state, job.finished, job.error = "cancelled", time.monotonic(), "cancelled"
        job.worker.close()  # outside the lock: it waits for the process to be gone
        return self.status(job_id)

    def close(self) -> None:
        """Cancel every running job, so that no process is left behind."""
        with self._lock:
            running = [job for job in self._jobs.values() if job.state == "running"]
        for job in running:
            self.cancel(job.job_id)

    def _job(self, job_id: str) -> _Job:
        if job_id not in self._jobs:
            raise ValueError(f"There is no tolerance analysis job {job_id!r}")
        return self._jobs[job_id]

    def _run(self, job: _Job, request: dict) -> None:
        """A job's thread: wait for the worker's reply, noting its progress."""

        def news(line: dict) -> None:
            with self._lock:
                job.fraction, job.text = line["progress"], line["text"]
                cancelled = job.state != "running"
            if cancelled:
                # Cancelled before its process had started, so ``cancel`` found none to stop.
                job.worker.close()

        with self._lock:
            if job.state != "running":  # cancelled before it began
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
        finally:
            job.worker.close()
        with self._lock:
            if job.state == "running":  # not cancelled meanwhile
                job.state, job.result, job.error = state, result, error
                job.finished = time.monotonic()
                if state == "done":
                    job.fraction, job.text = 1.0, "Done"
