"""The agent tools that search the catalogue for a tube lens as a background job (#593, recipe
E): start, follow, end early, fetch and cancel. ``raycrafter.mcp_server.server`` publishes them.
They need no design: the search starts from the request alone, and each design it finds is saved
as a project file that ``load_project`` opens.
"""

from __future__ import annotations

from collections.abc import Callable

from raycrafter.control.tube_lens_jobs import TubeLensJobs
from raycrafter.core.build_limits import OBJECTIVE_LIMITS, limits_given
from raycrafter.core.tube_lens_request import SUPPLIERS, TubeLensRequest

TUBE_LENS_TOOL_NAMES = [
    "start_tube_lens_search",
    "tube_lens_search_status",
    "tube_lens_search_result",
    "finish_tube_lens_search",
    "cancel_tube_lens_search",
]


def tube_lens_job_tools(jobs: TubeLensJobs) -> list[Callable]:
    """The five tools, on one set of jobs."""

    def start_tube_lens_search(
        focal_length_mm: float,
        beam_diameter_mm: float,
        field_deg: float,
        wavelengths_nm: list[float],
        colours_together: bool = True,
        focal_tolerance_percent: float = 1.0,
        pupil_distance_mm: float | None = None,
        longest_mm: float | None = None,
        least_room_behind_mm: float | None = None,
        fewest_lenses: int = 1,
        most_lenses: int = 3,
        suppliers: list[str] | None = None,
        preferred_supplier: str | None = None,
        preference_margin_percent: float = 5.0,
        smallest_diameter_mm: float | None = None,
        largest_diameter_mm: float | None = None,
        any_coating: bool = False,
        leave_out: list[str] | None = None,
        free_space_mm: float | None = None,
        free_space_at: str = "between",
        largest_gdd_fs2: float | None = None,
        pulse_fs: float | None = None,
        longest_pulse_fs: float | None = None,
        pulse_wavelength_nm: float | None = None,
        designs: int = 10,
        as_built: bool = True,
        adjustments: bool = True,
        build_errors: dict | None = None,
        flat_field: bool = True,
        save_folder: str | None = None,
    ) -> dict:
        """Find a tube lens made of 1 to 3 catalogue lenses (Thorlabs, Edmund Optics) that is
        better than one achromat. Runs in the background, 1 to 11 minutes (less with
        as_built false); returns a job_id at once. It does not use or change the design on the
        bench.

        Needed: focal_length_mm; beam_diameter_mm, the collimated beam at the pupil (the
        objective's back aperture); field_deg, the largest angle of the beam to the axis (half
        the full field); wavelengths_nm (1 or more; the middle one is the reference).
        colours_together: true if the wavelengths form one image at once (lateral colour then
        counts), false if they are used one at a time.

        Every design has the focal length asked for wherever a gap can give it; where none
        can, up to focal_tolerance_percent (1) off is taken, and its notes say so. Starting
        values of the rest: pupil_distance_mm (pupil to first lens) 0.75 x focal length;
        longest_mm (first glass to image) 1.5 x focal length; least_room_behind_mm (last
        glass to image) 0.1 x focal length; suppliers both ("Thorlabs", "Edmund Optics";
        give one for that supplier only); preferred_supplier: a design with another
        supplier's lens is listed only if better than the preferred one's best by more than
        preference_margin_percent (5) of the Strehl ratio; lens diameters: every lens wide
        enough for the whole light at the first lens, up to 2.2 x that width; any_coating
        false: only parts sold with a coating made for all the wavelengths (true: any part,
        up to 15 minutes; each design's transmission shows the loss, and other_coatings what
        they gain); leave_out: part numbers not to use;
        designs: how many to return (10). as_built false skips the tolerance analysis of
        each design, which takes most of the time: a quick look, ranked on paper only.
        adjustments false skips looking for compensators in each design (a minute in all).
        build_errors: how far parts may be off in the simulated builds, plus or minus; ask the user if
        they build in machined mounts. {"lens_mm": 0.15, "lens_along_mm": 0.5, "tilt_arcmin": 10} is
        what counts if left out (Thorlabs tubes and cages; machined: 0.05, 0.1, 3), and "source_mm",
        "source_along_mm" for the objective (1 and 0.5).

        Two more limits, each optional. free_space_mm: a length that stays empty for a dichroic, a
        cube or a mount (glass to glass, rims included), at free_space_at: "before" the first
        lens, "between" any two, "behind" the last, "gap 1" or "gap 2". Pulse stretching:
        largest_gdd_fs2, the most dispersion the glass may add, or pulse_fs with
        longest_pulse_fs (FWHM in front and behind), at pulse_wavelength_nm (the middle one). Ask
        for these rather than sort the designs yourself: the search finds the best WITH them.

        flat_field: true for a camera (default), false for scanning in thick tissue, where each
        angle is judged in its own focus and field curvature is not blur. ASK which it is for.

        Then tube_lens_search_status(job_id) now and then, and tube_lens_search_result(job_id)
        once it is done. finish_tube_lens_search(job_id) ends it early with the best so far;
        cancel_tube_lens_search(job_id) stops it with no result. Each design of the result has
        a project_file: load_project(project_file) puts it on the bench as an ordinary design.
        Give save_folder to keep the files; without it they are in a temporary folder that is
        removed when this server ends, so save an opened design elsewhere with save_project.
        """
        request = TubeLensRequest(
            focal_length_mm=focal_length_mm,
            beam_diameter_mm=beam_diameter_mm,
            field_deg=field_deg,
            wavelengths_nm=tuple(wavelengths_nm),
            colours_together=colours_together,
            focal_tolerance_percent=focal_tolerance_percent,
            pupil_distance_mm=pupil_distance_mm,
            longest_mm=longest_mm,
            least_room_behind_mm=least_room_behind_mm,
            fewest_lenses=fewest_lenses,
            most_lenses=most_lenses,
            suppliers=tuple(suppliers) if suppliers else SUPPLIERS,
            preferred_supplier=preferred_supplier,
            preference_margin_percent=preference_margin_percent,
            smallest_diameter_mm=smallest_diameter_mm,
            largest_diameter_mm=largest_diameter_mm,
            any_coating=any_coating,
            leave_out=tuple(leave_out or ()),
            free_space_mm=free_space_mm,
            free_space_at=free_space_at,
            largest_gdd_fs2=largest_gdd_fs2,
            pulse_fs=pulse_fs,
            longest_pulse_fs=longest_pulse_fs,
            pulse_wavelength_nm=pulse_wavelength_nm,
            designs=designs,
            as_built=as_built,
            adjustments=adjustments,
            build_limits=limits_given(build_errors, OBJECTIVE_LIMITS),
            flat_field=flat_field,
        )
        return jobs.status(jobs.start(request, save_folder))

    def tube_lens_search_status(job_id: str) -> dict:
        """How a tube lens search stands: state (running, done, failed or cancelled),
        progress_percent, what it is doing, elapsed_s and, while running, estimated_remaining_s
        (a rough guess). A failed job's error says why, e.g. that no lens is wide enough."""
        return jobs.status(job_id)

    def tube_lens_search_result(job_id: str) -> dict:
        """The result of a finished tube lens search.

        designs: best first, each with rank (designs with the same rank are a tie: present
        them as equal, and let lens count, length or room decide), name (the parts front to
        back), parts (vendor, part_number, reversed: turned round from the catalogue's
        orientation), gaps_mm between the lenses (vertex to vertex), pupil_distance_mm,
        lenses, suppliers, coatings, and RayCrafter's own analyses at the best flat image
        plane, given at the axis, half field and full field, each the worst of the
        wavelengths: rms_spot_um, strehl, rms_wavefront_waves; then focal_length_mm,
        airy_radius_um, tangential_focus_mm and sagittal_focus_mm (field curvature at full
        field), lateral_colour_um, length_mm (first glass to image), room_behind_mm,
        transmission (glass and coatings, per wavelength; null if unknown) and as_built:
        median_strehl, low_strehl (nine builds in ten reach it), high_strehl (one in ten
        reaches it) and share_good (builds with
        a Strehl ratio of 0.8 or more) from the tolerance analysis with the default
        tolerances (covered says which errors that takes), median_error (standard error of
        the median), builds (fewer for a design clearly behind the best); a build counts by
        its worst point of the field at its worst wavelength, refocused to one plane;
        design_strehl is the same measure without errors. Each Strehl ratio is of one
        wavelength at a time: lateral_colour_um counts beside it if the wavelengths are
        used together. spherical_sizes_waves is a warning sign: a design whose surfaces
        cancel more than about 2.5 waves of spherical aberration among themselves is hard
        to build. The designs are ranked by as_built.median_strehl: a design that is best
        on paper is often hard to build.

        Of every design too: gdd_fs2 (the glass's dispersion at gdd_wavelength_nm; null if unknown,
        gdd_note says why), pulse_behind_fs (if pulse_fs was given), and free_before_mm,
        free_between_mm and free_behind_mm, the empty lengths from glass to glass.

        adjustments (of every design; null if not worked out): the compensators, what to adjust when it is
        built. advice: sentences to pass on. strehl_focus_only: the median as built with nothing
        set but the distance to the image (focus_what, focus_travel_mm, focus_precision_mm).
        needed: what is worth adjusting too, the most useful first, each with what, kind ("gap"
        along the axis, "centring" of a lens across it), number, travel_mm (either way; a gap can be
        shortened by shorter_mm), precision_mm (how finely), strehl_before, strehl_with, gain and
        gain_error (scale_change_percent: of the focal length); empty: the focus is enough. tried: each adjustment by
        itself. fixed_gaps: gaps that can be plain spacers.

        by_lens_count: the best design with 1, 2 and 3 lenses (strehl, as_built, length_mm,
        light_passed, gdd_fs2, searched, note), and lens_count_advice, whether another lens is
        worth it: pass it on.

        single_achromat: the best single achromat for the same light, the design to beat.
        bought_lens: the catalogue's tube lens nearest in focal length that covers the
        wavelengths, set up the same way (its transmission is unknown); comparison_notes
        says so if there is none. covered: sentences to pass on, saying what was searched
        (all pairs, all triples among how many lens shapes), what was left out and whether
        it was stopped; with no design, why. notes of a design: e.g. a coating not made for
        the wavelengths, a focal length that is not the one asked for. project_file: open
        it with load_project; save_note says how long the files last. An error says so if
        the job is still running, failed or was cancelled.
        """
        return jobs.result(job_id)

    def finish_tube_lens_search(job_id: str) -> dict:
        """End a running tube lens search early, keeping the best designs so far; returns its
        status. The result follows within seconds (ask tube_lens_search_status until done):
        designs not yet judged as built have as_built null and are ranked behind the others,
        and covered says how far the search got."""
        return jobs.finish_early(job_id)

    def cancel_tube_lens_search(job_id: str) -> dict:
        """Stop a running tube lens search, with no result; returns its status."""
        return jobs.cancel(job_id)

    return [
        start_tube_lens_search,
        tube_lens_search_status,
        tube_lens_search_result,
        finish_tube_lens_search,
        cancel_tube_lens_search,
    ]
