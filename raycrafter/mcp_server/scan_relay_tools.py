"""The agent tools that search the catalogue for a scan lens and a tube lens together as a
background job (#593): start, follow, end early, fetch and cancel. ``raycrafter.mcp_server.server``
publishes them. They need no design: the search starts from the request alone, and each design it
finds is saved as a project file that ``load_project`` opens.
"""

from __future__ import annotations

from collections.abc import Callable

from raycrafter.control.scan_relay_jobs import ScanRelayJobs
from raycrafter.core.build_limits import SCANNER_LIMITS, limits_given
from raycrafter.core.relay_request import RelayRequest
from raycrafter.core.scan_lens_request import DEFAULT_SCANNER
from raycrafter.core.tube_lens_request import SUPPLIERS

SCAN_RELAY_TOOL_NAMES = [
    "start_scan_relay_search",
    "scan_relay_search_status",
    "scan_relay_search_result",
    "finish_scan_relay_search",
    "cancel_scan_relay_search",
]


def scan_relay_job_tools(jobs: ScanRelayJobs) -> list[Callable]:
    """The five tools, on one set of jobs."""

    def start_scan_relay_search(
        back_aperture_mm: float | None = None,
        objective_focal_mm: float | None = None,
        objective_na: float | None = None,
        objective_angle_deg: float | None = None,
        next_mirror: str | None = None,
        scanner: str | None = DEFAULT_SCANNER,
        mirror_width_mm: float | None = None,
        field_deg: float | None = None,
        beam_diameter_mm: float | None = None,
        magnification: float | None = None,
        wavelengths_nm: list[float] | None = None,
        colours_together: bool = False,
        scan_focal_mm: list[float] | None = None,
        tube_focal_mm: list[float] | None = None,
        least_mirror_room_mm: float = 18.0,
        most_mirror_distance_mm: float | None = None,
        free_space_mm: float | None = None,
        longest_mm: float | None = None,
        wander_limit_percent: float = 3.0,
        fewest_lenses: int = 4,
        most_lenses: int = 6,
        suppliers: list[str] | None = None,
        preferred_supplier: str | None = None,
        preference_margin_percent: float = 5.0,
        smallest_diameter_mm: float | None = None,
        largest_diameter_mm: float | None = None,
        any_coating: bool = False,
        leave_out: list[str] | None = None,
        largest_gdd_fs2: float | None = None,
        pulse_fs: float | None = None,
        longest_pulse_fs: float | None = None,
        pulse_wavelength_nm: float | None = None,
        designs: int = 5,
        as_built: bool = True,
        adjustments: bool = True,
        beam_profile: str = "gaussian",
        build_errors: dict | None = None,
        flat_field: bool = False,
        largest_bow_um: float | None = None,
        save_folder: str | None = None,
    ) -> dict:
        """Find a scan lens AND a tube lens together, of catalogue lenses (Thorlabs, Edmund
        Optics), for a laser scanning microscope: scan mirror, scan lens, tube lens, objective.
        Use this rather than two separate searches when both are to be built: only the light at
        the objective is judged, and one lens may undo the other's errors. Runs in the background,
        6 to 40 minutes, up to 70 with any_coating (as_built false saves a few); returns a
        job_id at once. It does not use or change the design on the bench.

        Needed: the objective, by back_aperture_mm or by objective_focal_mm and objective_na; or, to
        image the scanner onto the next scanning mirror (a resonant scanner onto a galvo),
        next_mirror (a part number of list_scanners, or "plain") with back_aperture_mm the beam's
        width on it (free_space_mm is then 18, the room for that mirror, to ask for too). Check
        with the user: scanner (a part number of list_scanners, for its largest scan angle; null:
        give field_deg, half the optical scan angle peak to peak, and, if known, mirror_width_mm, the
        width of its mirror as the beam sees it at 45 degrees); beam_diameter_mm at the scan
        mirror (4); magnification, the beam at the back aperture over that at the mirror (by
        default the beam fills the aperture): it fixes the ratio of the two focal lengths;
        wavelengths_nm (920, 980, 1040), one at a time, each in its own focus; the result says
        what two or all do in one focus too; colours_together true only if they are always
        used at the same time; objective_angle_deg, the largest angle the objective takes (half its
        field number over its maker's tube lens's focal length): a scan beyond it is refused.

        ALWAYS ask how much room the scanner needs (least_mirror_room_mm, 18, from the middle of
        the mirror to the first glass) and how much must stay free between the tube lens and the
        objective, e.g. for a dichroic (free_space_mm, 50).

        Optional: scan_focal_mm and tube_focal_mm, each [least, greatest] (40 to 60 mm for the
        scan lens, onto a next mirror 60 to 100 mm, less where the tube lens would be over 250 mm);
        longest_mm from the mirror to the back aperture; wander_limit_percent (3), how far the beam may move on the back
        aperture; fewest_lenses and most_lenses (4, 6) of the two together, 3 to 6; pulse
        stretching as in start_scan_lens_search (largest_gdd_fs2, or pulse_fs with
        longest_pulse_fs); suppliers, preferred_supplier, lens diameters, any_coating, leave_out,
        designs (5), as_built, adjustments and save_folder as there.
        beam_profile: "gaussian" (default; the beam's width is then that at 1/e^2) or "uniform" (evenly lit).
        build_errors: how far parts may be off in the simulated builds, plus or minus; ask the user if
        they build in machined mounts. {"lens_mm": 0.15, "lens_along_mm": 0.5, "tilt_arcmin": 10} is
        what counts if left out (Thorlabs tubes and cages; machined: 0.05, 0.1, 3), and "source_mm",
        "source_along_mm" for the scanner (1 and 1). "scanner_moves": how the user can move the
        scanner once built, which decides the ranking; ask them: "none", "xy" (default) or "xyz".

        flat_field: false (default), for scanning in thick tissue: each scan angle is judged in its
        own focus, and field curvature and tilt are not blur. Ask the user; true if the sample is
        thin or flat. Each design's bow_at_sample_um says how curved its focal plane is: say so
        where it is over 10, even if they do not mind. largest_bow_um sets a limit.

        Then scan_relay_search_status(job_id) now and then, and scan_relay_search_result(job_id)
        once it is done. finish_scan_relay_search(job_id) ends it early with the best so far;
        cancel_scan_relay_search(job_id) stops it with no result. Each design is saved as a
        project_file: load_project(project_file) puts it on the bench.
        """
        request = RelayRequest(
            back_aperture_mm=back_aperture_mm,
            objective_focal_mm=objective_focal_mm,
            objective_na=objective_na,
            objective_angle_deg=objective_angle_deg,
            next_mirror=next_mirror,
            scanner=scanner,
            mirror_width_mm=mirror_width_mm,
            field_deg=field_deg,
            beam_diameter_mm=beam_diameter_mm,
            beam_profile=beam_profile,
            magnification=magnification,
            wavelengths_nm=tuple(wavelengths_nm or RelayRequest.wavelengths_nm),
            colours_together=colours_together,
            scan_focal_mm=(scan_focal_mm[0], scan_focal_mm[-1]) if scan_focal_mm else None,
            tube_focal_mm=(tube_focal_mm[0], tube_focal_mm[-1]) if tube_focal_mm else None,
            least_mirror_room_mm=least_mirror_room_mm,
            most_mirror_distance_mm=most_mirror_distance_mm,
            free_space_mm=free_space_mm,
            longest_mm=longest_mm,
            wander_limit_percent=wander_limit_percent,
            fewest_lenses=fewest_lenses,
            most_lenses=most_lenses,
            suppliers=tuple(suppliers or SUPPLIERS),
            preferred_supplier=preferred_supplier,
            preference_margin_percent=preference_margin_percent,
            smallest_diameter_mm=smallest_diameter_mm,
            largest_diameter_mm=largest_diameter_mm,
            any_coating=any_coating,
            leave_out=tuple(leave_out or ()),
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

    def scan_relay_search_status(job_id: str) -> dict:
        """How a scan relay search stands: state (running, done, failed or cancelled),
        progress_percent, what it is doing, elapsed_s and, while running, estimated_remaining_s
        (a rough guess). A failed job's error says why."""
        return jobs.status(job_id)

    def scan_relay_search_result(job_id: str) -> dict:
        """What a finished scan relay search found.

        gain: ALWAYS pass this on: what searching for both lenses together gains AT MOST over a scan
        lens and a tube lens found apart by a quicker search (apart); it may be nothing.

        designs: best first, each with rank (the same rank is a tie), light (a sentence on the
        light at the back aperture: pass it on), scan_lens and tube_lens (their parts, front to
        back), parts (vendor, part_number, reversed), scan_lens_count, gaps_mm (vertex to vertex),
        mirror_distance_mm (scan mirror to first vertex), scan_to_tube_mm, objective_distance_mm
        (last vertex to the back aperture), strehl and rms_wavefront_waves on the axis, at half and
        at full scan, each the worst of the wavelengths, each in its own focus unless
        colours_together (strehl_in_one_focus: with one for all); relay: magnification,
        scan_focal_length_mm, tube_focal_length_mm, beam_mm and fills (at the back aperture),
        objective_angle_deg, wander_mm and wander_share (how far the beam moves there),
        edge_share, lateral_colour_airy, curvature_depths, f_theta_percent, relay_length_mm; then
        as_built (median_strehl is what they are ranked by; in_one_focus: the same for each
        wavelength alone, every two and all of them in one focus: tell the user of a pair that is
        much worse), transmission, gdd_fs2, free_behind_mm
        and adjustments, as scan_lens_search_result describes them. The focus stands for the
        distance between scan lens and tube lens.

        Where the beam keeps its width, the best relay whose second half is the first turned round is
        ranked with the designs, as one more if need be: is_symmetric is true, and different_lenses
        says how many different ones there are to buy, often fewer. symmetry: pass this on where it is
        not empty: what symmetry costs, or that the first design is symmetric.

        To compare with: apart; bought_lens and others_to_buy, pairs of a scan lens and a tube lens
        to buy, each at its own magnification (notes say how far the beam then fills the back
        aperture); plossls, the best two Plossl pairs of achromats, what one would build without a
        search; where the beam keeps its width, scan_lens_twice, a scan lens to buy and the same
        turned round behind it, and other_scan_lenses_twice. ALWAYS show these, with their notes:
        one may be better than every design. bought_twice: ALWAYS pass this on where it is not empty:
        whether two pre-built scan lenses do better, and if their figures are in doubt. by_lens_count and
        lens_count_advice: whether more lenses are worth it. covered: sentences to pass on, what is
        the user's to check first, then what was searched and what was not. project_file: open it
        with load_project: the scan mirror is on the bench, scanning as far as asked, at the middle
        wavelength (set_field_wavelengths shows another), and the last element is an ideal objective
        (bench_objective: its focal length and why that; field_mm, the scan at the sample). With
        next_mirror, that mirror stands there at rest, and an ideal lens of 50 mm behind it only makes
        an image of the parallel light that leaves it (delete it for the bench as built):
        "back aperture" and "objective" in the names of the results then mean that mirror.
        bench_designs names its versions, that one first; choose_design(the second) has fixed beams
        at every angle and wavelength, as judged. An error says so if the job is still running,
        failed or was cancelled.
        """
        return jobs.result(job_id)

    def finish_scan_relay_search(job_id: str) -> dict:
        """End a running scan relay search early, keeping the best designs so far; returns its
        status. The result follows within a minute or two (ask scan_relay_search_status until
        done); covered says how far the search got."""
        return jobs.finish_early(job_id)

    def cancel_scan_relay_search(job_id: str) -> dict:
        """Stop a running scan relay search, with no result; returns its status."""
        return jobs.cancel(job_id)

    return [
        start_scan_relay_search,
        scan_relay_search_status,
        scan_relay_search_result,
        finish_scan_relay_search,
        cancel_scan_relay_search,
    ]
