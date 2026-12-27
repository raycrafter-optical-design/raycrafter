"""The agent tools of the light collection search (#593, recipe A) as a background job: start,
follow, fetch, end early and cancel. ``raycrafter.mcp_server.server`` publishes them. They need no
design: each design found is saved as a project file that ``load_project`` opens.
"""

from __future__ import annotations

from collections.abc import Callable

from raycrafter.control.collection_search_jobs import CollectionSearchJobs
from raycrafter.core.collection_scene import check_scene, scene_from_plain

COLLECTION_SEARCH_TOOL_NAMES = [
    "start_collection_search",
    "collection_search_status",
    "collection_search_result",
    "finish_collection_search",
    "cancel_collection_search",
]


def collection_search_job_tools(jobs: CollectionSearchJobs) -> list[Callable]:
    """The five tools, on one set of jobs."""

    def start_collection_search(
        scene: dict, threads: int = 2, time_limit_s: float | None = None
    ) -> dict:
        """Find the catalogue lenses that put most of a light guide's light on a detector. Runs in
        the background: two lenses take two or three minutes (more with no cube between them and
        every supplier: then most pairs are only looked at, looked_up in the result), three about five,
        four about ten and five 15 to 30, and only a part of their combinations can be tried. Returns a job_id at
        once; it does not use or change the design on the bench.

        scene: {"source": {"diameter_mm": 3, "numerical_aperture": 0.59},
        "parts": [...in the order the light meets them...],
        "detector": {"part_number": "PMT5101/M"} or {"shape": "round" or "square", "size_mm": 5}}.
        A part is {"kind": "lens"} (a slot the search fills; optional focal_length_range_mm
        [8, 80], diameter_range_mm (default: what fits the cubes' cage), or part_number to keep a
        lens there, with turned true/false or left out to try both ways round) or
        {"kind": "cage_cube", "part": "C4W" or another cage cube or "any" (the search picks),
        "way": "reflected" or "straight"} (optional holds: "mirror", "dichroic_reflects" or
        "nothing"; gap_after_mm to a cube that follows at once). The first and the last part are
        lens slots; two to five slots, the most lenses to use. Optional: any_placing (false: the lenses stand where
        parts says; true: three and more are also tried in every other order among the cubes, which
        often finds much more light), clearance_mm (2: the least air between glass
        and the guide, a cube, the detector's housing or another lens), wavelengths_nm ([555]),
        longest_mm (guide to detector), suppliers (["Thorlabs"], ["Edmund Optics"]; default all),
        preferred_supplier with preference_margin_points (5): another supplier's lens only if the
        design is better by more.

        Not offered, unlike in the other searches: keeping a length free for a filter or a mount (only
        clearance_mm, and gap_after_mm behind a cube), and a limit on pulse stretching. Say so if the
        user asks for room.

        A scene that cannot be served is refused with the reason. Then
        collection_search_status(job_id) now and then, and collection_search_result(job_id) once
        it is done. finish_collection_search(job_id) ends it early with the best so far;
        cancel_collection_search(job_id) stops it with no result. threads: how many trace at once.
        """
        check_scene(scene_from_plain(scene))  # what cannot be served is refused at once
        return jobs.status(jobs.start(scene, threads, time_limit_s))

    def collection_search_status(job_id: str) -> dict:
        """How a light collection search stands: state (running, done, failed or cancelled),
        progress_percent (a guess), what it is doing with the best share so far, elapsed_s."""
        return jobs.status(job_id)

    def collection_search_result(job_id: str) -> dict:
        """The result of a finished light collection search.

        statement: what was searched and what was not; pass it on as it is. ceiling: the most
        any lenses could deliver (size x NA through the detector's housing). designs: about
        ten, best first, each with rank (designs with the same rank are a tie: present them as
        equal, and let room_for_error, length or lenses to buy decide), parts (vendor,
        part_number, reversed: turned round from the catalogue's orientation), cubes,
        parts_in_order (where each lens and cube stands), gaps_mm
        (gaps_explained), length_mm, delivered_in_mount (the share of all the guide's light on
        the detector, with glass and coating losses at each ray's own angle, counting only light
        inside every lens's stated clear aperture, as a mount may block the rest: give this one
        first; the order goes by it), delivered_in_mount_range (by what the coatings may lose at
        an angle), delivered_through_whole_glass (the same if light may use each lens out to its
        edge: what get_light_delivered gives on the opened design), checked_by_collection (the
        full calculation through the whole glass), room_for_error (room_for_error_explained), notes and project_file:
        load_project(project_file) puts it on the bench as an ordinary design. first_try: what
        a person would try first, for comparison. by_lens_count: the best
        design with each number of lenses from two up (position: its place in designs), and
        lens_count_advice: how many are worth it, a further lens having to add 3 points of light;
        pass it on. best_of_each_order (three lenses and more): the best share found for each
        order of the lenses and cubes. notes: what was assumed or left out.
        save_note: how long the project files last. An error says so if the job is still
        running, failed or was cancelled."""
        return jobs.result(job_id)

    def finish_collection_search(job_id: str) -> dict:
        """End a running light collection search early, keeping the best designs so far; returns
        its status. The result follows within about a minute, in which the gaps are tuned and
        the designs checked (ask collection_search_status until done), and its statement says what
        was not searched."""
        return jobs.finish_early(job_id)

    def cancel_collection_search(job_id: str) -> dict:
        """Stop a running light collection search, with no result; returns its status."""
        return jobs.cancel(job_id)

    return [
        start_collection_search,
        collection_search_status,
        collection_search_result,
        finish_collection_search,
        cancel_collection_search,
    ]
