"""The agent tools of the light collection search (#593, recipe A) as a background job: start,
follow, fetch, end early and cancel. ``raycrafter.mcp_server.server`` publishes them. They need no
design, but for the light of a tissue phantom behind an objective, which is the design's. Each design
found is saved as a project file that ``load_project`` opens.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict

from raycrafter.control.collection_search_jobs import CollectionSearchJobs
from raycrafter.core.collection_phantom import phantom_source
from raycrafter.core.collection_scene import PHANTOM, check_scene, scene_from_plain
from raycrafter.core.state import state_from_dict

COLLECTION_SEARCH_TOOL_NAMES = [
    "start_collection_search",
    "collection_search_status",
    "collection_search_result",
    "finish_collection_search",
    "cancel_collection_search",
]


def collection_search_job_tools(
    jobs: CollectionSearchJobs, design_now: Callable[[], tuple[dict, str]]
) -> list[Callable]:
    """The five tools, on one set of jobs. ``design_now`` gives the design's data and where it
    comes from, for a scene whose light is that of the design's phantom."""

    def with_design(scene: dict) -> dict:
        """The scene with the design's phantom and objective, if its light is theirs."""
        source = scene.get("source") if isinstance(scene, dict) else None
        if not isinstance(source, dict) or source.get("kind") != PHANTOM or "bench" in source:
            return scene
        unknown = sorted(set(source) - {"kind", "field_width_mm", "room_mm", "to_first_lens_mm"})
        if unknown:
            raise ValueError(
                f"A phantom's light has no {', '.join(unknown)}; it has field_width_mm, "
                "room_mm and to_first_lens_mm"
            )
        light = phantom_source(
            state_from_dict(design_now()[0]),
            source.get("field_width_mm"),
            source.get("room_mm") or 0.0,
            source.get("to_first_lens_mm"),
        )
        return {**scene, "source": {**asdict(light), "kind": PHANTOM}}

    def start_collection_search(
        scene: dict, threads: int = 2, time_limit_s: float | None = None
    ) -> dict:
        """Find the catalogue lenses that put most of a light guide's light on a detector. Runs in
        the background: two lenses take two or three minutes (more with no cube between them and
        every supplier: then most pairs are only looked at, looked_up in the result), three about five,
        four 5 to 15 and five 15 to 30, and only a part of their combinations can be tried. Returns a job_id at
        once; it does not change the design on the bench.

        The light may also be that of a tissue phantom, as the objective on the bench collects it:
        "source": {"kind": "phantom"}, for a two-photon microscope's detector. The design then needs
        set_tissue_phantom and an objective marked as back aperture (set_back_aperture; a datasheet
        objective need not be); what stands behind it is left out. Optional there: field_width_mm,
        the width of the scanned field (default: the emitter's), and to_first_lens_mm, exactly how far
        behind the objective's back aperture the first lens (the tube lens) stands: ask for it, 80 is
        usual, as a dichroic stands between (which is not modelled; say so). Or room_mm, the least
        kept free there, and the search chooses the distance. A datasheet objective
        ends at its back aperture, often inside the real housing: ask how far that reaches and add it to room_mm.
        Leave wavelengths_nm out: it is the phantom's. The share is of the light the objective collects; say so.

        scene: {"source": {"diameter_mm": 3, "numerical_aperture": 0.59},
        "parts": [...in the order the light meets them...],
        "detector": {"part_number": "PMT5101/M"} or {"shape": "round" or "square", "size_mm": 5}}.
        A part is {"kind": "lens"} (a slot the search fills; optional focal_length_range_mm
        [8, 80], diameter_range_mm (default: what fits the cubes' cage; behind an objective, in front of
        the first cube, focal lengths to 200 and lenses up to 2" wide), or part_number to keep a
        lens there, with turned true/false or left out to try both ways round) or
        {"kind": "cage_cube", "part": "C4W" or another cage cube or "any" (the search picks),
        "way": "reflected" or "straight"} (optional holds: "mirror", "dichroic_reflects" or
        "nothing"; gap_after_mm to a cube that follows at once). The first and the last part are
        lens slots; two to five slots (one only into a light guide, below), the most lenses to use.
        Optional: any_placing (false: the lenses stand where
        parts says; true: three and more are also tried in every other order among the cubes, which
        often finds much more light), clearance_mm (2: the least air between glass
        and the guide, a cube, the detector's housing or another lens), wavelengths_nm ([555]),
        longest_mm (guide to detector), suppliers (["Thorlabs"], ["Edmund Optics"]; default all),
        preferred_supplier with preference_margin_points (5): another supplier's lens only if the
        design is better by more.

        Into a light guide (a liquid one, say) in place of the detector, only behind a phantom's
        objective, with to_first_lens_mm and no cubes: "detector": {"shape": "round", "size_mm": 5,
        "numerical_aperture": 0.59} (its core's width, and its NA). parts: one lens, and the light scans
        over the guide's face; or two lenses and "images_back": true, a short 4f pair that images the
        objective's back aperture onto the guide, so that the light stays in place. A minute or two. Ask
        which, or try both and compare.

        A filter or a mount: free_space_mm keeps so much free of glass at one place, free_space_at:
        "before detector" (its housing, or the guide; the default), "before cubes" (the first cube) or
        "behind cubes" (the last). Not offered: a limit on pulse stretching, which does not matter for
        collected light.

        Each design is also built many times with random errors (each part off its place). Optional:
        build_errors {"objective_mm": 1, "lens_mm": 0.15, "lens_along_mm": 0.5, "tilt_arcmin": 10,
        "focal_percent": 1, "detector_mm": 0.5, "detector_along_mm": 0.5}: how far each may be off
        (objective_mm: the guide's end where the light comes from one, 0.5 if left out). detector_moves:
        how the user can move the detector once all is built: "none" (the default), "z" (along the
        axis), "xy" or "xyz"; equally good designs are put in order by what builds reach with that.

        A scene that cannot be served is refused with the reason. Then
        collection_search_status(job_id) now and then, and collection_search_result(job_id) once
        it is done. finish_collection_search(job_id) ends it early with the best so far;
        cancel_collection_search(job_id) stops it with no result. threads: how many trace at once.
        """
        scene = with_design(scene)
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
        equal, and let nine_builds_in_ten_reach, length or lenses to buy decide), parts (vendor,
        part_number, reversed: turned round from the catalogue's orientation), cubes,
        parts_in_order (where each lens and cube stands), gaps_mm
        (gaps_explained), length_mm, delivered_in_mount (the share of all the guide's light on
        the detector, with glass and coating losses at each ray's own angle, counting only light
        inside every lens's stated clear aperture, as a mount may block the rest: give this one
        first; the order goes by it), delivered_in_mount_range (by what the coatings may lose at
        an angle), delivered_through_whole_glass (the same if light may use each lens out to its
        edge: what get_light_delivered gives on the opened design, or get_scattered_collection behind a
        phantom), checked_by_collection (the
        full calculation through the whole glass), nine_builds_in_ten_reach (builds_explained): what the design delivers
        once built, from simulated builds; give it beside the design's own figure, notes and project_file:
        load_project(project_file) puts it on the bench as an ordinary design. first_try: what
        a person would try first, for comparison (one of designs, if the search lists the same
        lenses). Behind a phantom's objective each design also has
        delivered_from_field_centre and delivered_from_field_edge, for the light from the middle and the
        rim of the scanned field, and delivered_in_mount_error, the statistical error, as the light is
        counted on photons; into_first_lens is the share that gets into the first lens at all, and
        by_first_lens_size compares the best design with each size of first lens (first_lens_advice:
        which is worth it; pass it on). checked_error is that of the bench's own figure. by_lens_count: the best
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
