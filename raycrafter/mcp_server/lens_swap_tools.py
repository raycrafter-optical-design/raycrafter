"""The agent tools that look for a better lens in the place of one, as a background job (#593):
start, follow, end early, fetch and cancel. ``raycrafter.mcp_server.server`` publishes them;
``DesignTools.apply_lens_swap`` puts one of the lenses found on the bench.
"""

from __future__ import annotations

from collections.abc import Callable

from raycrafter.control.lens_swap_jobs import LensSwapJobs
from raycrafter.control.lens_swap_tools import swap_request_for
from raycrafter.core.design_request import MAGNIFICATION_TOLERANCE_PERCENT, SMALLEST_GAP_MM
from raycrafter.core.lens_swap_request import (
    DESIGNS_LISTED,
    PREFERENCE_MARGIN_PERCENT,
    SWAP_BUILDS,
    complete_request,
)
from raycrafter.core.state import state_from_dict

LENS_SWAP_TOOL_NAMES = [
    "start_lens_swap_search",
    "lens_swap_search_status",
    "lens_swap_search_result",
    "finish_lens_swap_search",
    "cancel_lens_swap_search",
]


def lens_swap_job_tools(
    jobs: LensSwapJobs, design_now: Callable[[], tuple[dict, str]]
) -> list[Callable]:
    """The five tools, on one set of jobs. ``design_now`` gives the design (``state_to_dict`` data)
    and what it is of."""

    def start_lens_swap_search(
        element: int | str,
        task: str | None = None,
        gaps: list[int | str] | None = None,
        magnification: float | None = None,
        magnification_tolerance_percent: float = MAGNIFICATION_TOLERANCE_PERCENT,
        longest_mm: float | None = None,
        smallest_gap_mm: float = SMALLEST_GAP_MM,
        suppliers: list[str] | None = None,
        preferred_supplier: str | None = None,
        preference_margin_percent: float = PREFERENCE_MARGIN_PERCENT,
        same_kind: bool = False,
        focal_lengths_mm: list[float] | None = None,
        largest_diameter_mm: float | None = None,
        known_coatings_only: bool = True,
        allow_discontinued: bool = False,
        designs: int = DESIGNS_LISTED,
        free_space_mm: float | None = None,
        free_space_at: int | str = "between",
        largest_gdd_fs2: float | None = None,
        pulse_fs: float | None = None,
        longest_pulse_fs: float | None = None,
        pulse_wavelength_nm: float | None = None,
        builds: int = SWAP_BUILDS,
    ) -> dict:
        """Find the catalogue lenses that do best in the place of one lens (element: index or id) of
        the design, either way round, the gaps set again for each. Runs in the background, about
        half a minute to ten minutes; returns a job_id at once, and changes nothing. A good lens is
        usually among the first few tried, so ending it after a minute or two is of use.

        Only element is needed. task ("expand", "relay", "focus" or "collimate", as in
        start_gap_search) is read off the design where that is safe; an error asks for it
        otherwise. gaps: which may change, each by the element in front (-1: from the source
        plane); by default the two beside the lens and, for relay and focus, the one to the image
        plane. Every other gap keeps its length. magnification: by default the one the design has
        now, if it is in focus or collimated. longest_mm and smallest_gap_mm as in start_gap_search.

        Which lenses: suppliers, only these (full names, e.g. ["Thorlabs"]); or
        preferred_supplier, whose lens is put first unless another is better by more than
        preference_margin_percent. same_kind: only the present lens's kind (achromats for an
        achromat), which is faster. focal_lengths_mm: [shortest, longest], without sign; by default
        any where one gap changes and there is a magnification to reach, half to twice the
        present one where more gaps change, and within 10 % where there is no magnification to
        reach (a shorter lens would always win, with another design). largest_diameter_mm: of the
        glass. known_coatings_only: leave out parts whose coating range is not known (else marked).
        allow_discontinued: also try parts no longer sold, marked discontinued. designs: how many.

        Two more limits, each optional. free_space_mm: a length that stays empty for a dichroic, a
        cube or a mount (glass to glass, rims included), at free_space_at: "before" or "behind" the
        lens that is swapped, "between" any two lenses, "gap 1" (behind the design's first lens),
        "gap 2", ..., or an element id (the gap behind it). Too short a gap that is not to change
        is refused. Pulse stretching, of the whole design:
        largest_gdd_fs2, the most dispersion the glass may add, or pulse_fs with
        longest_pulse_fs (FWHM in front and behind), at pulse_wavelength_nm (the middle one). A
        datasheet objective's or an ideal lens's own pulse stretching is not known and not counted,
        though a real objective often adds more than all the other lenses: tell the user. Ask
        for these rather than sort the lenses yourself: the search finds the best WITH them. The
        present lens is listed all the same, last if it does not keep them (keeps_limits false).

        No lens is listed that loses light that gets through now. A lens in an assembly, a
        cylinder, a black box, an objective, a design whose light comes back through its lenses and,
        where the fields fill the stop, a lens that is the stop or stands in front of it are refused.

        Near the diffraction limit the best lenses are built many times with the design's own tolerances
        (builds of each; 0 for none) and put in order by the Strehl ratio of the middle build: the notes
        of the result say so. Otherwise every figure is for lenses made and mounted perfectly: tell the
        user, and run the tolerance analysis on the lens they choose.

        Then lens_swap_search_status(job_id) now and then, lens_swap_search_result(job_id) once it
        is done, and apply_lens_swap(element, found_design, task, design) to put one on the bench.
        finish_lens_swap_search(job_id) ends it early with the best so far;
        cancel_lens_swap_search(job_id) stops it, with no result. At most two run at once.
        """
        state_data, connected_to = design_now()
        state = state_from_dict(state_data)
        request = swap_request_for(
            state,
            element,
            task=task,
            gaps=gaps,
            magnification=magnification,
            magnification_tolerance_percent=magnification_tolerance_percent,
            longest_mm=longest_mm,
            smallest_gap_mm=smallest_gap_mm,
            suppliers=suppliers,
            preferred_supplier=preferred_supplier,
            preference_margin_percent=preference_margin_percent,
            same_kind=same_kind,
            focal_lengths_mm=focal_lengths_mm,
            largest_diameter_mm=largest_diameter_mm,
            known_coatings_only=known_coatings_only,
            allow_discontinued=allow_discontinued,
            designs=designs,
            free_space_mm=free_space_mm,
            free_space_at=free_space_at,
            largest_gdd_fs2=largest_gdd_fs2,
            pulse_fs=pulse_fs,
            longest_pulse_fs=longest_pulse_fs,
            pulse_wavelength_nm=pulse_wavelength_nm,
            builds=builds,
        )
        request = complete_request(state, request)  # what cannot be done is refused at once
        job_id = jobs.start(state_data, request)
        return {
            "connected_to": connected_to,
            "task": request.task,
            "magnification": request.magnification,
            "focal_lengths_mm": request.focal_lengths_mm,
            **jobs.status(job_id),
        }

    def lens_swap_search_status(job_id: str) -> dict:
        """How a lens swap search stands: state (running, done, failed or cancelled),
        progress_percent, what it is doing, best_so_far (name, part_number, supplier, quality with
        its unit, magnification, length_mm; null before the first), elapsed_s and, while running, estimated_remaining_s
        (a rough guess)."""
        return jobs.status(job_id)

    def lens_swap_search_result(job_id: str) -> dict:
        """The result of a finished lens swap search.

        designs, best first, each with name, in_words (what it gains over the present lens, and what
        it costs in length, light and pulse stretching: pass this on), rank (designs within 2 % of
        the best, or 0.02 of its Strehl ratio in builds, share the first, and so on: a tie), builds (each
        build's Strehl ratio, their middle, low, high and designed; null where none were made), part_number,
        supplier, kind, coating, turned_round, focal_length_mm, diameter_mm, transmission (the least
        over the wavelengths, of its glass and coatings; coating_unknown and absorption_unknown
        mark a guess), gdd_fs2 (how much the whole design stretches a short pulse, at the result's
        gdd_wavelength_nm; null if not known, gdd_note says why, or names an
        objective or ideal lens whose own is not counted: pass this on), pulse_behind_fs (if pulse_fs was
        given), free_before_mm, free_between_mm (between each two elements) and free_behind_mm (the
        empty lengths, rims included), keeps_limits, discontinued, same_shape (parts that trace
        alike), gaps (before_mm and after_mm) and check (quality: the RMS spot or angle over all fields, magnification,
        length_mm, targets, rays). The present lens is always among them (is_present_lens), with
        its gaps set again, so that what the gaps gain is not put down to a new lens; it is also
        tried turned round. better_than_present: how many have a better rank.
        as_good_not_listed: lenses beyond the list that share the first rank. before: the
        design as it is. The magnification is held at the one asked for wherever several gaps can give
        it; a design that uses the tolerance says so in its notes. wider_focal_lengths_mm: a range
        to search next, if the best lens is near an end of this one (null if not). notes:
        sentences to pass on, with what was left out and why. The design is
        not changed: apply_lens_swap does that. An error says so if the job is still running,
        failed or was cancelled."""
        return jobs.result(job_id)

    def finish_lens_swap_search(job_id: str) -> dict:
        """End a running lens swap search early, keeping the best lenses so far; returns its status.
        The result follows within seconds (ask lens_swap_search_status until done). The most
        promising lenses are tried first."""
        return jobs.finish_early(job_id)

    def cancel_lens_swap_search(job_id: str) -> dict:
        """Stop a running lens swap search, with no result; returns its status."""
        return jobs.cancel(job_id)

    return [
        start_lens_swap_search,
        lens_swap_search_status,
        lens_swap_search_result,
        finish_lens_swap_search,
        cancel_lens_swap_search,
    ]
