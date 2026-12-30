"""The agent tools that search the catalogue for lenses that image an object as a background job (#618): start,
follow, end early, fetch and cancel. ``raycrafter.mcp_server.server`` publishes them. They need no
design: the search starts from the request alone, and each design it finds is saved as a project
file that ``load_project`` opens.
"""

from __future__ import annotations

from collections.abc import Callable

from raycrafter.control.imaging_lens_jobs import ImagingLensJobs
from raycrafter.core.build_limits import OBJECT_LIMITS, limits_given
from raycrafter.core.imaging_request import ImagingRequest
from raycrafter.core.tube_lens_request import SUPPLIERS

IMAGING_LENS_TOOL_NAMES = [
    "start_imaging_lens_search",
    "imaging_lens_search_status",
    "imaging_lens_search_result",
    "finish_imaging_lens_search",
    "cancel_imaging_lens_search",
]


def imaging_lens_job_tools(jobs: ImagingLensJobs) -> list[Callable]:
    """The five tools, on one set of jobs."""

    def start_imaging_lens_search(
        object_mm: float,
        numerical_aperture: float,
        magnification: float,
        wavelengths_nm: list[float],
        longest_mm: float,
        least_room_object_mm: float = 10.0,
        least_room_image_mm: float = 10.0,
        fewest_lenses: int = 1,
        most_lenses: int = 2,
        suppliers: list[str] | None = None,
        preferred_supplier: str | None = None,
        any_coating: bool = False,
        leave_out: list[str] | None = None,
        free_space_mm: float | None = None,
        largest_gdd_fs2: float | None = None,
        pulse_fs: float | None = None,
        longest_pulse_fs: float | None = None,
        pulse_wavelength_nm: float | None = None,
        designs: int = 10,
        as_built: bool = True,
        adjustments: bool = True,
        build_errors: dict | None = None,
        save_folder: str | None = None,
    ) -> dict:
        """Find 1 to 3 catalogue lenses (Thorlabs, Edmund Optics) that image an object at a finite
        distance, upside down, at a magnification. Runs in the background, 1 to 5 minutes; returns a
        job_id at once. It does not use or change the design on the bench.

        Needed: object_mm, the whole width of the object (0 for a point); numerical_aperture of the
        light taken in from it; magnification, image size over object size, without a sign; it is
        held to first order; wavelengths_nm (1 or more, one image together); longest_mm, the
        greatest length from object to image. least_room_object_mm and least_room_image_mm: to the
        nearest glass. The distances of object and image are found by the search. most_lenses 3 helps
        a wide object at a high NA, and takes about twice as long.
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
        "source_along_mm" for the object (0.1 and 0.5).
        designs: how many to return.

        Then imaging_lens_search_status(job_id) now and then, and imaging_lens_search_result(job_id) once it is
        done. finish_imaging_lens_search(job_id) ends it early with the best so far;
        cancel_imaging_lens_search(job_id) stops it with no result. Each design of the result has a
        project_file: load_project(project_file) puts it on the bench. Give save_folder to keep the
        files; without it they are in a temporary folder that is removed when this server ends.
        """
        request = ImagingRequest(
            object_mm=object_mm,
            numerical_aperture=numerical_aperture,
            magnification=magnification,
            wavelengths_nm=tuple(wavelengths_nm),
            longest_mm=longest_mm,
            least_room_object_mm=least_room_object_mm,
            least_room_image_mm=least_room_image_mm,
            fewest_lenses=fewest_lenses,
            most_lenses=most_lenses,
            suppliers=tuple(suppliers) if suppliers else SUPPLIERS,
            preferred_supplier=preferred_supplier,
            any_coating=any_coating,
            leave_out=tuple(leave_out or ()),
            free_space_mm=free_space_mm,
            largest_gdd_fs2=largest_gdd_fs2,
            pulse_fs=pulse_fs,
            longest_pulse_fs=longest_pulse_fs,
            pulse_wavelength_nm=pulse_wavelength_nm,
            designs=designs,
            as_built=as_built,
            adjustments=adjustments,
            build_limits=limits_given(build_errors, OBJECT_LIMITS),
        )
        return jobs.status(jobs.start(request, save_folder))

    def imaging_lens_search_status(job_id: str) -> dict:
        """How an imaging lens search stands: state (running, done, failed or cancelled), progress_percent,
        what it is doing, elapsed_s and, while running, estimated_remaining_s (a rough guess). A
        failed job's error says why."""
        return jobs.status(job_id)

    def imaging_lens_search_result(job_id: str) -> dict:
        """The result of a finished imaging lens search: as tube_lens_search_result's, but for what
        follows.

        designs: best first, the object on the left. pupil_distance_mm is the distance from the
        object to the first lens, length_mm from the first glass to the image, and room_behind_mm
        from the last glass to the image. Strehl ratios and spots are given for the middle of the
        object, half way to its edge and its edge. Above 1x the focus is set by moving the object
        (adjustments.focus_what). There is no single_achromat or bought_lens to compare with:
        by_lens_count has the best design with each number of lenses.

        lens_count_advice, covered and each design's adjustments.advice are sentences to pass on;
        open a design with load_project(project_file).
        """
        return jobs.result(job_id)

    def finish_imaging_lens_search(job_id: str) -> dict:
        """End a running imaging lens search early, keeping the best designs so far; returns its
        status. The result follows within seconds: designs not yet judged as built have as_built
        null and are ranked behind the others."""
        return jobs.finish_early(job_id)

    def cancel_imaging_lens_search(job_id: str) -> dict:
        """Stop a running imaging lens search, with no result; returns its status."""
        return jobs.cancel(job_id)

    return [
        start_imaging_lens_search,
        imaging_lens_search_status,
        imaging_lens_search_result,
        finish_imaging_lens_search,
        cancel_imaging_lens_search,
    ]
