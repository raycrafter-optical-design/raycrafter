"""The agent tools that search the catalogue for a beam expander as a background job (#593):
start, follow, end early, fetch and cancel. ``raycrafter.mcp_server.server`` publishes them. They
need no design: the search starts from the request alone, and each design it finds is saved as a
project file that ``load_project`` opens.
"""

from __future__ import annotations

from collections.abc import Callable

from raycrafter.control.beam_expander_jobs import BeamExpanderJobs
from raycrafter.core.build_limits import BuildLimits, limits_given
from raycrafter.core.expander_request import ExpanderRequest
from raycrafter.core.tube_lens_request import SUPPLIERS

BEAM_EXPANDER_TOOL_NAMES = [
    "start_beam_expander_search",
    "beam_expander_search_status",
    "beam_expander_search_result",
    "finish_beam_expander_search",
    "cancel_beam_expander_search",
]


def beam_expander_job_tools(jobs: BeamExpanderJobs) -> list[Callable]:
    """The five tools, on one set of jobs."""

    def start_beam_expander_search(
        beam_in_mm: float,
        beam_out_mm: float | None = None,
        ratio: float | None = None,
        wavelengths_nm: list[float] | None = None,
        longest_mm: float | None = None,
        focus: str = "none",
        one_spacing: bool = True,
        ratio_tolerance_percent: float = 5.0,
        fewest_lenses: int = 2,
        most_lenses: int = 3,
        lens_width_factor: float = 1.5,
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
        save_folder: str | None = None,
    ) -> dict:
        """Find a beam expander or reducer made of 2 or 3 catalogue lenses (Thorlabs, Edmund
        Optics): parallel light in, parallel light out. Runs in the background, 1 to 4 minutes; returns
        a job_id at once. It does not use or change the design on the bench.

        Needed: beam_in_mm (at 1/e^2 for a Gaussian beam), and
        beam_out_mm or ratio (3 for 3x, under 1 for a reducer). Check with the user:
        wavelengths_nm (920, 980, 1040); one_spacing: true if all of them are used at one spacing
        of the lenses, false if it is set again for each; longest_mm, first glass to last (200, or
        20 x the wider beam).

        focus: "none" (default) no focus between the lenses: shorter, and a strong pulse can
        ionise the air at a focus; "allowed" both kinds; "only" one focus, as for a pinhole.
        Three lenses give the exact ratio; two within ratio_tolerance_percent (5), as near as the
        catalogue has, and the design's notes say so. lens_width_factor (1.5): every lens is
        clear over this many times the light on it. suppliers both; preferred_supplier: a design
        with another supplier's lens is listed only if better than the preferred one's best by
        more than preference_margin_percent (5) of the Strehl ratio; any_coating false: only
        parts sold with a coating made for all the wavelengths (true: any part;
        other_coatings says what they gain); leave_out: part numbers not to
        use; designs: how many to return (10). as_built false skips the simulated builds: a
        quick look, ranked on paper only.
        adjustments false skips looking for compensators in each design (a minute in all).
        beam_profile: "gaussian" (default; the beam's width is then that at 1/e^2) or "uniform" (evenly lit).
        build_errors: how far parts may be off in the simulated builds, plus or minus; ask the user if
        they build in machined mounts. {"lens_mm": 0.15, "lens_along_mm": 0.5, "tilt_arcmin": 10} is
        what counts if left out (Thorlabs tubes and cages; machined: 0.05, 0.1, 3), and "source_mm",
        "source_along_mm" for the beam (0.1 and 0.5).

        Two more limits, each optional. free_space_mm: a length that stays empty for a dichroic, a
        cube or a mount (glass to glass, rims included), at free_space_at: "between" any
        two lenses, "gap 1" or "gap 2". Pulse stretching:
        largest_gdd_fs2, the most dispersion the glass may add, or pulse_fs with
        longest_pulse_fs (FWHM in front and behind), at pulse_wavelength_nm (the middle one). Ask
        for these rather than sort the designs yourself: the search finds the best WITH them.

        Then beam_expander_search_status(job_id) now and then, and
        beam_expander_search_result(job_id) once it is done. finish_beam_expander_search(job_id)
        ends it early with the best so far; cancel_beam_expander_search(job_id) stops it with no
        result. Each design is saved as a project_file: load_project(project_file) puts it on the
        bench as an ordinary design. Give save_folder to keep the files; without it they are in a
        temporary folder that is removed when this server ends.
        """
        request = ExpanderRequest(
            beam_in_mm=beam_in_mm,
            beam_profile=beam_profile,
            beam_out_mm=beam_out_mm,
            ratio=ratio,
            wavelengths_nm=tuple(wavelengths_nm or (920.0, 980.0, 1040.0)),
            longest_mm=longest_mm,
            focus=focus,
            one_spacing=one_spacing,
            ratio_tolerance_percent=ratio_tolerance_percent,
            fewest_lenses=fewest_lenses,
            most_lenses=most_lenses,
            lens_width_factor=lens_width_factor,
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
            build_limits=limits_given(build_errors, BuildLimits()),
        )
        return jobs.status(jobs.start(request, save_folder))

    def beam_expander_search_status(job_id: str) -> dict:
        """How a beam expander search stands: state (running, done, failed or cancelled),
        progress_percent, what it is doing, elapsed_s and, while running, estimated_remaining_s
        (a rough guess). A failed job's error says why."""
        return jobs.status(job_id)

    def beam_expander_search_result(job_id: str) -> dict:
        """What a finished beam expander search found.

        designs: best first, each with rank (the same rank is a tie: present those as equal, and
        let length, light passed, pulse stretching or simple lenses decide), in_words (sentences
        to pass on), name (the parts front to back), parts (vendor, part_number, reversed: turned
        round from the catalogue's orientation), gaps_mm between the lenses (vertex to vertex),
        length_mm (first glass to last), transmission (of each wavelength; null if unknown) and
        as_built: median_strehl, low_strehl (nine builds in ten reach it), share_good (builds at
        0.8 or more), median_error and builds, the spacing set again in each build. The designs
        are ranked by as_built.median_strehl.

        expander: kind ("no focus" or "with a focus"), ratio, beam_out_mm; for each of
        wavelengths_nm: strehl and rms_wavefront_waves (of the parallel light that leaves, for an
        evenly lit beam), spacing_change_mm (how far gap number adjusted_gap is from the design's
        when set for that wavelength alone) and strehl_each_refocused; spacing_error_mm (an error
        of the spacing that alone costs a fifth of the Strehl ratio), decentre_error_mm (for each
        lens, the same; 1 means 1 or more), spacing_travel_mm (how far the spacing had to move in
        nine builds of ten: the mount must allow it), gaussian_through (share of a Gaussian beam
        inside the lenses), and inner_focus (null, or behind_lens, distance_mm, airy_radius_um
        and rms_radius_um: warn a user with a pulsed laser).

        Of every design too: gdd_fs2 (the glass's dispersion at gdd_wavelength_nm; null if unknown,
        gdd_note says why), pulse_behind_fs (if pulse_fs was given), and free_between_mm,
        the empty length of each gap from glass to glass.

        adjustments (of every design; null if not worked out): the compensators, what to adjust when it is
        built. advice: sentences to pass on. strehl_focus_only: the median as built with nothing
        set but the gap that makes the light parallel (focus_what, focus_travel_mm, focus_precision_mm).
        needed: what is worth adjusting too, the most useful first, each with what, kind ("gap"
        along the axis, "centring" of a lens across it), number, travel_mm (either way; a gap can be
        shortened by shorter_mm), precision_mm (how finely), strehl_before, strehl_with, gain and
        gain_error (scale_change_percent: of the ratio); empty: the focus is enough. tried: each adjustment by
        itself. fixed_gaps: gaps that can be plain spacers.

        by_lens_count: the best design with 1, 2 and 3 lenses (strehl, as_built, length_mm,
        light_passed, gdd_fs2, searched, note), and lens_count_advice, whether another lens is
        worth it: pass it on.

        To compare with: simple_pair, the best two simple lenses, set up the same way.
        comparison_notes says why it, or a beam expander to buy whole, is missing. covered:
        sentences to pass on, saying what was searched and left out, and whether it was stopped;
        with no design, why. project_file: open it with load_project; save_note says how long the
        files last. An error says so if the job is still running, failed or was cancelled.
        """
        return jobs.result(job_id)

    def finish_beam_expander_search(job_id: str) -> dict:
        """End a running beam expander search early, keeping the best designs so far; returns its
        status. The result follows within a minute (ask beam_expander_search_status until
        done), and covered says how far the search got."""
        return jobs.finish_early(job_id)

    def cancel_beam_expander_search(job_id: str) -> dict:
        """Stop a running beam expander search, with no result; returns its status."""
        return jobs.cancel(job_id)

    return [
        start_beam_expander_search,
        beam_expander_search_status,
        beam_expander_search_result,
        finish_beam_expander_search,
        cancel_beam_expander_search,
    ]
