"""The agent tools that search the catalogue for lenses that make the light of a source parallel, as a
background job (#618): start, follow, end early, fetch and cancel. ``raycrafter.mcp_server.server``
publishes them. They need no design: the search starts from the request alone, and each design it
finds is saved as a project file that ``load_project`` opens.
"""

from __future__ import annotations

from collections.abc import Callable

from raycrafter.control.collimator_jobs import CollimatorJobs
from raycrafter.core.build_limits import SOURCE_LIMITS, limits_given
from raycrafter.core.collimator_request import CollimatorRequest
from raycrafter.core.tube_lens_request import SUPPLIERS

COLLIMATOR_TOOL_NAMES = [
    "start_collimator_search",
    "collimator_search_status",
    "collimator_search_result",
    "finish_collimator_search",
    "cancel_collimator_search",
]


def collimator_job_tools(jobs: CollimatorJobs) -> list[Callable]:
    """The five tools, on one set of jobs."""

    def start_collimator_search(
        numerical_aperture: float,
        beam_diameter_mm: float,
        wavelengths_nm: list[float],
        source_mm: float = 0.0,
        beam_tolerance_percent: float = 5.0,
        fewest_lenses: int = 1,
        most_lenses: int = 2,
        longest_mm: float | None = None,
        least_room_at_source_mm: float | None = None,
        suppliers: list[str] | None = None,
        preferred_supplier: str | None = None,
        any_coating: bool = False,
        leave_out: list[str] | None = None,
        free_space_mm: float | None = None,
        largest_gdd_fs2: float | None = None,
        pulse_fs: float | None = None,
        longest_pulse_fs: float | None = None,
        pulse_wavelength_nm: float | None = None,
        as_built: bool = True,
        adjustments: bool = True,
        build_errors: dict | None = None,
        save_folder: str | None = None,
    ) -> dict:
        """Find 1 to 3 catalogue lenses (Thorlabs, Edmund Optics) that make the light of a fibre, an
        LED or a small spot parallel. Runs in the background, about 1 to 5 minutes; returns a job_id at
        once. It does not use or change the design on the bench.

        Needed: numerical_aperture of the source's light (up to 0.6); beam_diameter_mm, the parallel
        beam wanted; wavelengths_nm (1 or more, in use together). source_mm: the width of the
        source, 0 for a point or a single-mode fibre. Ask for it: the light of a wide source
        spreads by source_mm / focal length whatever the lenses, and the designs are then compared
        by how little they add to that. The focal length is beam_diameter_mm / (2 x NA); where no
        gap gives it, up to beam_tolerance_percent off is taken. longest_mm: source to last glass
        (1.5 x focal length); least_room_at_source_mm: source to first glass (0.1 x).
        suppliers: "Thorlabs", "Edmund Optics" or both (the start); preferred_supplier: the other's
        lenses only where they are clearly better; any_coating false: only parts sold with a
        coating made for all the wavelengths; leave_out: part numbers not to use; free_space_mm: a
        length that stays empty between two of the lenses, glass to glass. Pulse stretching:
        largest_gdd_fs2, or pulse_fs with longest_pulse_fs (FWHM in front and behind), at
        pulse_wavelength_nm (the middle one). as_built false skips the tolerance analysis of each
        design and adjustments false the search for compensators: quicker, ranked on paper only.
        build_errors: how far parts may be off in the simulated builds, plus or minus; ask the user if
        they build in machined mounts. {"lens_mm": 0.15, "lens_along_mm": 0.5, "tilt_arcmin": 10} is
        what counts if left out (Thorlabs tubes and cages; machined: 0.05, 0.1, 3), and "source_mm",
        "source_along_mm" for the source (0.1 and 0.5).

        Then collimator_search_status(job_id) now and then, and collimator_search_result(job_id) once it is
        done. finish_collimator_search(job_id) ends it early with the best so far;
        cancel_collimator_search(job_id) stops it with no result. Each design of the result has a
        project_file: load_project(project_file) puts it on the bench. Give save_folder to keep the
        files; without it they are in a temporary folder that is removed when this server ends.
        """
        request = CollimatorRequest(
            numerical_aperture=numerical_aperture,
            beam_diameter_mm=beam_diameter_mm,
            wavelengths_nm=tuple(wavelengths_nm),
            source_mm=source_mm,
            beam_tolerance_percent=beam_tolerance_percent,
            fewest_lenses=fewest_lenses,
            most_lenses=most_lenses,
            longest_mm=longest_mm,
            least_room_at_source_mm=least_room_at_source_mm,
            suppliers=tuple(suppliers) if suppliers else SUPPLIERS,
            preferred_supplier=preferred_supplier,
            any_coating=any_coating,
            leave_out=tuple(leave_out or ()),
            free_space_mm=free_space_mm,
            largest_gdd_fs2=largest_gdd_fs2,
            pulse_fs=pulse_fs,
            longest_pulse_fs=longest_pulse_fs,
            pulse_wavelength_nm=pulse_wavelength_nm,
            as_built=as_built,
            adjustments=adjustments,
            build_limits=limits_given(build_errors, SOURCE_LIMITS),
        )
        return jobs.status(jobs.start(request, save_folder))

    def collimator_search_status(job_id: str) -> dict:
        """How a collimator search stands: state (running, done, failed or cancelled), progress_percent,
        what it is doing, elapsed_s and, while running, estimated_remaining_s (a rough guess). A
        failed job's error says why."""
        return jobs.status(job_id)

    def collimator_search_result(job_id: str) -> dict:
        """The result of a finished collimator search: as tube_lens_search_result's, but for what
        follows.

        designs: best first, each as it stands on the bench, the source on the left; parts, gaps_mm
        and adjustments are counted from the source, and pupil_distance_mm is the distance from the
        source to the first lens. Its measures (strehl, rms_spot_um, length_mm, room_behind_mm: the
        room at the source) are those of the same lenses used backwards, focusing a parallel beam
        onto the source, which have the same errors. focal_length_mm x 2 x NA is the beam's width.
        Designs for a wide source have as_built null and their Strehl ratios say little: they are
        ranked by how much of the beam's spread is the source's own (the last of notes says it), in
        the simulated builds given as parallel_share_as_built (0 to 1).

        single_achromat: the best single achromat for the same light. lens_count_advice, covered
        and each design's adjustments.advice are sentences to pass on; open a design with
        load_project(project_file).
        """
        return jobs.result(job_id)

    def finish_collimator_search(job_id: str) -> dict:
        """End a running collimator search early, keeping the best designs so far; returns its
        status. The result follows within seconds: designs not yet judged as built have as_built
        null (for a wide source, no parallel_share_as_built) and are ranked behind the others."""
        return jobs.finish_early(job_id)

    def cancel_collimator_search(job_id: str) -> dict:
        """Stop a running collimator search, with no result; returns its status."""
        return jobs.cancel(job_id)

    return [
        start_collimator_search,
        collimator_search_status,
        collimator_search_result,
        finish_collimator_search,
        cancel_collimator_search,
    ]
