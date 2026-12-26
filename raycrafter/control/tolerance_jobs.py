"""Tolerance analyses as background jobs (``background_jobs``, #256), each run by
``tolerance_job_worker``. No Qt, no MCP library.
"""

from __future__ import annotations

from raycrafter.control.background_jobs import BackgroundJobs
from raycrafter.control.tolerance_report_view import OpenToleranceReport, ReportSnapshot


class ToleranceJobs(BackgroundJobs):
    """Starts, follows and stops background tolerance analyses. Thread-safe.

    A job's ``result`` is what ``run_tolerance_analysis`` returns.
    """

    def __init__(self) -> None:
        super().__init__(
            "raycrafter.control.tolerance_job_worker",
            "tolerance analysis",
            "tolerance analyses",
            "tolerance_status",
            "cancel_tolerance_analysis",
        )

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
            If ``background_jobs.MAX_RUNNING_JOBS`` are running already.
        """
        request = {
            "state": state_data,
            "monte_carlo": monte_carlo,
            "include_builds": include_builds,
        }
        design = design_before_changes if design_before_changes is not None else state_data
        return self.start_job(request, design)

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
