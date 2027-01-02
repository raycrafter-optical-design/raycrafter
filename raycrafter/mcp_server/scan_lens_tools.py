"""The agent tools that search the catalogue for a scan lens as a background job (#593, recipe
C): start, follow, end early, fetch and cancel. ``raycrafter.mcp_server.server`` publishes them.
They need no design: the search starts from the request alone, and each design it finds is saved
as a project file that ``load_project`` opens.
"""

from __future__ import annotations

from collections.abc import Callable

from raycrafter.control.scan_lens_jobs import ScanLensJobs
from raycrafter.core.build_limits import SCANNER_LIMITS, limits_given
from raycrafter.core.scan_lens_request import DEFAULT_SCANNER, ScanLensRequest
from raycrafter.core.tube_lens_request import SUPPLIERS

SCAN_LENS_TOOL_NAMES = [
    "start_scan_lens_search",
    "scan_lens_search_status",
    "scan_lens_search_result",
    "finish_scan_lens_search",
    "cancel_scan_lens_search",
]


def scan_lens_job_tools(jobs: ScanLensJobs) -> list[Callable]:
    """The five tools, on one set of jobs."""

    def start_scan_lens_search(
        focal_length_mm: float,
        scanner: str | None = DEFAULT_SCANNER,
        mirror_width_mm: float | None = None,
        field_deg: float | None = None,
        beam_diameter_mm: float = 4.0,
        wavelengths_nm: list[float] | None = None,
        colours_together: bool = False,
        least_mirror_room_mm: float = 18.0,
        most_mirror_distance_mm: float | None = None,
        telecentric_limit_deg: float = 1.0,
        scan_law: str = "f-theta",
        scan_error_limit_percent: float = 3.0,
        focal_tolerance_percent: float = 1.0,
        longest_mm: float | None = None,
        least_room_behind_mm: float | None = None,
        fewest_lenses: int = 2,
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
        beam_profile: str = "gaussian",
        build_errors: dict | None = None,
        flat_field: bool = False,
        largest_bow_um: float | None = None,
        save_folder: str | None = None,
    ) -> dict:
        """Find a scan lens made of 2 to 5 catalogue lenses (Thorlabs, Edmund Optics) with an
        even, flat, telecentric field. Runs in the background, 1 to 30 minutes (less with
        as_built false); returns a job_id at once. It does not use or change the design on the
        bench.

        Needed: only focal_length_mm. Check with the user the rest of the light, which starts at
        a two-photon microscope with an 8 kHz resonant scanner: scanner (a part number of
        list_scanners, for its largest scan angle; null: give field_deg and, if known,
        mirror_width_mm, the width of its mirror as the beam sees it at 45 degrees); field_deg, the largest
        angle of the beam to the axis, half the optical scan angle peak to peak (13 for the
        CRS 8 kHz); beam_diameter_mm, the collimated beam at the scan mirror (4);
        wavelengths_nm (920, 980, 1040), used one at a time, the focus set for each, unless
        colours_together is true (then one focus serves all and lateral colour counts).
        One at a time, as_built.in_one_focus says what each two and all of them do at once.

        The mirror: least_mirror_room_mm (18), the least distance from the middle of the mirror
        to the first glass. 18 is only an assumption, and the best designs often use all of it:
        ALWAYS ask the user how much room the scanner and the lens's mount need.
        most_mirror_distance_mm (1.5 x focal length). Limits on each design:
        telecentric_limit_deg (1), the angle to the axis of the beam's middle at the image;
        scan_law "f-theta" (the spot moves in step with the mirror) or "f-tan-theta" (no
        distortion), and scan_error_limit_percent (3), how far the spot may be from it: the
        same in every image, so it can be corrected afterwards.

        Every design has the focal length asked for wherever a gap can give it, else within
        focal_tolerance_percent (1), and its notes say so. longest_mm (first glass to image)
        2.5 x focal length; least_room_behind_mm (last glass to image) a quarter of the focal
        length, at least 15; suppliers both ("Thorlabs", "Edmund Optics";
        give one for that supplier only); preferred_supplier: a design with another supplier's
        lens is listed only if better than the preferred one's best by more than
        preference_margin_percent (5) of the Strehl ratio; lens diameters: from the width of the
        light at the first lens to 52 mm; any_coating false: only parts sold with a coating made
        for all the wavelengths (true: any part, up to 50 minutes; other_coatings says what they
        gain and what light they lose); leave_out: part numbers not to use; designs: how many to return
        (10). as_built false skips the tolerance analysis of each design, which takes most of
        the time: a quick look, ranked on paper only.
        adjustments false skips looking for compensators in each design (a minute in all).
        beam_profile: "gaussian" (default; the beam's width is then that at 1/e^2) or "uniform" (evenly lit).
        build_errors: how far parts may be off in the simulated builds, plus or minus; ask the user if
        they build in machined mounts. {"lens_mm": 0.15, "lens_along_mm": 0.5, "tilt_arcmin": 10} is
        what counts if left out (Thorlabs tubes and cages; machined: 0.05, 0.1, 3), and "source_mm",
        "source_along_mm" for the scanner (1 and 1). "scanner_moves": how the user can move the
        scanner once built, which decides the ranking; ask them: "none", "xy" (default) or "xyz".

        Two more limits, each optional. free_space_mm: a length that stays empty for a dichroic, a
        cube or a mount (glass to glass, rims included), at free_space_at: "before" the first
        lens, "between" any two, "behind" the last, "gap 1" or "gap 2". Pulse stretching:
        largest_gdd_fs2, the most dispersion the glass may add, or pulse_fs with
        longest_pulse_fs (FWHM in front and behind), at pulse_wavelength_nm (the middle one). Ask
        for these rather than sort the designs yourself: the search finds the best WITH them.

        flat_field: false (default), for scanning in thick tissue: each scan angle is judged in its
        own focus, and field curvature and tilt are not blur. Ask the user; true if the sample is
        thin or flat. Each design's bow_at_sample_um says how curved its focal plane is: say so
        where it is over 10, even if they do not mind. largest_bow_um sets a limit.

        Then scan_lens_search_status(job_id) now and then, and scan_lens_search_result(job_id)
        once it is done. finish_scan_lens_search(job_id) ends it early with the best so far;
        cancel_scan_lens_search(job_id) stops it with no result. Each design is saved as a
        project_file: load_project(project_file) puts it on the bench as an ordinary design.
        Give save_folder to keep the files; without it they are in a temporary folder that is
        removed when this server ends, so save an opened design elsewhere with save_project.
        """
        request = ScanLensRequest(
            focal_length_mm=focal_length_mm,
            scanner=scanner,
            mirror_width_mm=mirror_width_mm,
            field_deg=field_deg,
            beam_diameter_mm=beam_diameter_mm,
            beam_profile=beam_profile,
            wavelengths_nm=tuple(wavelengths_nm or ScanLensRequest.wavelengths_nm),
            colours_together=colours_together,
            least_mirror_room_mm=least_mirror_room_mm,
            most_mirror_distance_mm=most_mirror_distance_mm,
            telecentric_limit_deg=telecentric_limit_deg,
            scan_law=scan_law,
            scan_error_limit_percent=scan_error_limit_percent,
            focal_tolerance_percent=focal_tolerance_percent,
            longest_mm=longest_mm,
            least_room_behind_mm=least_room_behind_mm,
            fewest_lenses=fewest_lenses,
            most_lenses=most_lenses,
            suppliers=tuple(suppliers or SUPPLIERS),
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
            build_limits=limits_given(build_errors, SCANNER_LIMITS),
            flat_field=flat_field,
            largest_bow_um=largest_bow_um,
        )
        return jobs.status(jobs.start(request, save_folder))

    def scan_lens_search_status(job_id: str) -> dict:
        """How a scan lens search stands: state (running, done, failed or cancelled),
        progress_percent, what it is doing, elapsed_s and, while running, estimated_remaining_s
        (a rough guess). A failed job's error says why, e.g. that no lens is wide enough."""
        return jobs.status(job_id)

    def scan_lens_search_result(job_id: str) -> dict:
        """What a finished scan lens search found.

        designs: best first, each with rank (the same rank is a tie: present those as equal, and
        let lens count, length or room decide), field (a sentence on how even, flat and
        telecentric it is: pass it on), name (the parts front to back), parts (vendor,
        part_number, reversed: turned round from the catalogue's orientation), gaps_mm between
        the lenses (vertex to vertex), mirror_distance_mm (middle of the scan mirror to the first
        vertex), and RayCrafter's own analyses, each scan angle in its own focus unless flat_field
        (strehl_on_flat_plane: all on one plane, the best for the worst of them), given
        at the axis, half and full scan, each the worst of the wavelengths: rms_spot_um, strehl,
        rms_wavefront_waves. scan: evenness (lowest Strehl
        ratio of the field / highest), edge_brightness (light at full scan / on the axis),
        curvature_mm (how far the focus at full scan is from that on the axis; compare with
        depth_of_focus_mm), telecentric_deg, f_theta_percent and f_tan_theta_percent (the
        largest departure of the spot from each law). Then focal_length_mm, airy_radius_um,
        lateral_colour_um, length_mm (first glass to image), room_behind_mm, transmission (null
        if unknown) and as_built: median_strehl, low_strehl (nine builds in ten reach it),
        share_good (builds at 0.8 or more), median_error and builds, from the tolerance analysis
        with the default tolerances, each build counted by its worst point of the field. The
        designs are ranked by as_built.median_strehl: one that is best on paper is often hard to
        build.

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

        by_lens_count: the best design with each number of lenses (strehl, as_built, length_mm,
        light_passed, gdd_fs2, searched, note), and lens_count_advice, whether another lens is
        worth it: pass it on.

        To compare with, set up the same way: single_achromat, the best single achromat;
        achromat_pair, the best pair of one achromat facing itself (Plossl); bought_lens, the
        catalogue's scan lens nearest in focal length that covers the wavelengths, and
        others_to_buy, the others within 25 %, each at its own focal length, the mirror moved
        from its maker's place only where that helps (its maker's tolerances and its transmission are not known).
        ALWAYS show these: one may be better than every design. made_for: a bought lens asked
        for a larger angle than its maker made it for, at that angle. comparison_notes says why
        one is missing. covered: sentences to pass on: the room for the scanner first, what was
        searched and left out, whether it was stopped, and how the first design compares with
        each lens to buy; with no design, why. notes of
        a design: e.g. lenses of different diameters. project_file: open it with load_project:
        the scan mirror is on the bench at the middle wavelength; bench_designs names its versions,
        that one first, then the one with fixed beams at every angle and wavelength, as judged;
        save_note says how long the files last. An error says so if the job is still running,
        failed or was cancelled.
        """
        return jobs.result(job_id)

    def finish_scan_lens_search(job_id: str) -> dict:
        """End a running scan lens search early, keeping the best designs so far; returns its
        status. The result follows within a minute (ask scan_lens_search_status until done):
        designs not yet judged as built have as_built null and are ranked behind the others,
        and covered says how far the search got."""
        return jobs.finish_early(job_id)

    def cancel_scan_lens_search(job_id: str) -> dict:
        """Stop a running scan lens search, with no result; returns its status."""
        return jobs.cancel(job_id)

    return [
        start_scan_lens_search,
        scan_lens_search_status,
        scan_lens_search_result,
        finish_scan_lens_search,
        cancel_scan_lens_search,
    ]
