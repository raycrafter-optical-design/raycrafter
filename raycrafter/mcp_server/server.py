"""The MCP server: ``DesignTools`` published as tools over the Model Context Protocol.

Run ``raycrafter-mcp`` (or ``python -m raycrafter.mcp_server.server``) and an MCP client such
as the Claude desktop app can then start it over stdio and call the tools. If a RayCrafter
window is open, the tools act on its design (see ``raycrafter.control.link``); otherwise
they act on the server's own headless ``OpticalModel``. Nothing may be printed to standard
output, because that is the channel the protocol itself uses.
"""

from __future__ import annotations

import base64
import copy
import difflib
import functools
import inspect
import threading
from collections.abc import Callable
from typing import Any, cast

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.mcpserver.utilities.types import Image

from raycrafter.control.collection_search_jobs import CollectionSearchJobs
from raycrafter.control.gap_search_jobs import GapSearchJobs
from raycrafter.control.gap_search_tools import request_for
from raycrafter.control.link import LinkClient, LinkUnavailable
from raycrafter.control.tolerance_jobs import ToleranceJobs
from raycrafter.control.tool_names import OWN_WORKER_TOOL_NAMES, TOOL_NAMES
from raycrafter.control.tools import DesignTools
from raycrafter.core.collection_scene import check_scene, scene_from_plain
from raycrafter.core.design_request import (
    MAGNIFICATION_TOLERANCE_PERCENT,
    SMALLEST_GAP_MM,
    checked_request,
)
from raycrafter.core.model import OpticalModel
from raycrafter.core.seeing import DEFAULT_PICKERING
from raycrafter.core.state import state_from_dict, state_to_dict
from raycrafter.report import image_figures

SERVER_INSTRUCTIONS = (
    "RayCrafter designs optical systems from off-the-shelf lenses on an optical axis. Light "
    "enters from the left (small z) along the axis, passes the lenses in order of z, and "
    "reaches the image plane. Start with get_design, find lenses with search_lenses, edit "
    "with the lens and field tools, then read the result with get_summary and the other "
    "analyses. Distances are in mm and angles in degrees; element and field indices start at "
    "0, and an element's id (text) does not change when its index does. With fold mirrors "
    "the design stays straight: z is always the distance along the light, and "
    "get_position_in_space says where a point is in space. "
    "The window's Lock focus keeps the image plane in focus after every edit. A tool that "
    "places the image plane itself (set_image_z, autofocus, set_gap behind the last element, "
    "optimise_gap to focus, apply_optimised_gaps to relay or focus) switches it off, and the result's notes say so. "
    "Every result says in connected_to whether it came from the user's open RayCrafter "
    "window (which shows your changes live) or from a headless design with no window."
)


TOLERANCE_JOB_TOOL_NAMES = [
    "start_tolerance_analysis",
    "tolerance_status",
    "tolerance_result",
    "cancel_tolerance_analysis",
]
GAP_SEARCH_TOOL_NAMES = [
    "start_gap_search",
    "gap_search_status",
    "gap_search_result",
    "cancel_gap_search",
]
COLLECTION_SEARCH_TOOL_NAMES = [
    "start_collection_search",
    "collection_search_status",
    "collection_search_result",
    "open_collection_design",
    "finish_collection_search",
    "cancel_collection_search",
]


# What some clients add to a call that the tool did not ask for: Cursor sends a dummy argument
# of this name to a tool that takes none. The protocol's own data (``_meta``) travels beside
# the arguments, not among them, but a name with a leading underscore, which no tool of ours
# has, is taken as such data wherever a client puts it.
CLIENTS_OWN_ARGUMENTS = {"random_string"}


class StrictServer(MCPServer):
    """An MCP server that refuses an argument its tool does not have.

    The MCP library drops such an argument without a word, so an agent that misspelt one would
    take the default for what it asked for.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._argument_names: dict[str, list[str]] = {}

    def add_tool(self, fn: Callable[..., Any], name: str | None = None, **options: Any) -> None:
        """As ``MCPServer.add_tool``, keeping the names of the tool's arguments."""
        super().add_tool(fn, name=name, **options)
        self._argument_names[name or fn.__name__] = list(inspect.signature(fn).parameters)

    async def call_tool(self, name: str, arguments: dict[str, Any], context: Any = None) -> Any:
        """As ``MCPServer.call_tool``, which every call goes through, after checking the names
        of the arguments (``unknown_argument_problem``)."""
        valid_names = self._argument_names.get(name)
        if valid_names is not None:  # an unknown tool is left to the library to report
            problem = unknown_argument_problem(name, list(arguments), valid_names)
            if problem is not None:
                raise ToolError(problem)
        return await super().call_tool(name, arguments, context)


def unknown_argument_problem(
    tool_name: str, given_names: list[str], valid_names: list[str]
) -> str | None:
    """What is wrong with the names of a call's arguments: each one the tool does not have,
    the nearest that it has, and all that it has. None if nothing is wrong."""
    unknown = [
        given
        for given in given_names
        if given not in valid_names
        and not given.startswith("_")
        and given not in CLIENTS_OWN_ARGUMENTS
    ]
    if not unknown:
        return None
    named = []
    for given in unknown:
        nearest = difflib.get_close_matches(given, valid_names, n=1)
        named.append(f"{given!r}" + (f" (did you mean {nearest[0]!r}?)" if nearest else ""))
    takes = f"It takes: {', '.join(valid_names)}" if valid_names else "It takes no arguments"
    return (
        f"{tool_name} has no argument {', '.join(named)}. {takes}. Nothing was done: call it "
        "again with the right names"
    )


def _report_value_errors(tool: Callable) -> Callable:
    """Wrap a tool so a ValueError reaches the agent as an ordinary tool error with its message.

    Any other exception is a bug in RayCrafter and is left to the MCP library to report.
    """

    @functools.wraps(tool)
    def wrapper(*args, **kwargs):
        try:
            return tool(*args, **kwargs)
        except ValueError as error:
            raise ToolError(str(error)) from error

    return wrapper


def _headless_tool(tools: DesignTools, tool_name: str, model_lock: threading.RLock) -> Callable:
    """A tool on the server's own design, one at a time: the MCP library runs each call on a
    thread of its own, and two at once could see, or save, half of an edit (#519).

    A tool that may take minutes holds the lock only to copy the design, and runs on the copy.
    """
    method = getattr(tools, tool_name)

    @functools.wraps(method)
    def on_the_design(*args, **kwargs):
        with model_lock:
            return method(*args, **kwargs)

    @functools.wraps(method)
    def on_a_copy(*args, **kwargs):
        with model_lock:
            copied = DesignTools(OpticalModel(empty=True))
            copied.model.state = copy.deepcopy(tools.model.state)
        return getattr(copied, tool_name)(*args, **kwargs)

    return on_a_copy if tool_name in OWN_WORKER_TOOL_NAMES else on_the_design


def _through_window_if_open(
    tool_name: str, local_tool: Callable, link_client: LinkClient
) -> Callable:
    """Run a tool in the user's RayCrafter window when one is open, else on the local model.

    The choice is made on every call, and a result that is a dictionary says which was used
    (``connected_to``), so an agent notices if the window is closed part-way through.
    """
    signature = inspect.signature(local_tool)

    @functools.wraps(local_tool)
    def wrapper(*args, **kwargs):
        given_arguments = dict(signature.bind(*args, **kwargs).arguments)
        try:
            result = link_client.call(tool_name, given_arguments)
            connected_to = "window"
        except LinkUnavailable:
            result = local_tool(**given_arguments)
            connected_to = "headless"
        if isinstance(result, dict):
            result = {"connected_to": connected_to, **result}
        return result

    return wrapper


def _plot_tool(get_plot_png: Callable[[str], bytes]) -> Callable:
    """The get_plot tool: a function giving PNG bytes, wrapped as the Image MCP wants."""

    def get_plot(kind: str) -> Image:
        """A picture (PNG) of one analysis, as seen in the GUI.

        kind is one of: ray_diagram, spot_diagram, detector, through_focus, mtf, ray_fan,
        field_curvature, grid_distortion, distortion, footprint (the field of view on the image
        plane), footprint_diagram (the rim of every field's beam on the marked back aperture, else the stop,
        else the first lens; get_footprint_diagram takes any surface), rms_vs_field, back_aperture,
        pupil_walk, pupil_power, vignetting (against field angle), psf, wavefront_vs_field (Strehl and
        wavefront error), colour_spot, colour_mtf and focal_shift (all the design's wavelengths
        together), image_simulation (a chessboard as the design images it), star_field (a
        field of stars, each traced) and star_test (one star in and out of focus, from the PSF),
        focal_rays,
        teaching (the ray diagram with the teaching overlays), transmission and dispersion
        (against wavelength). MTF, ray fan, through-focus, transmission and dispersion show the
        selected field, and rms_vs_field sweeps it. The detector plot needs a detector, the
        distortion plots a field off the axis, and back_aperture and pupil_walk an element
        marked as the back aperture.
        """
        return Image(data=get_plot_png(kind), format="png")

    return get_plot


def _image_simulation_tool(get_result: Callable[..., dict | bytes]) -> Callable:
    """The get_image_simulation tool: as ``DesignTools``' method, its PNG wrapped as the Image
    MCP wants, followed by its numbers."""

    def get_image_simulation(
        picture_path: str | None = None,
        width: float | None = None,
        pixels: int = image_figures.PLOT_PIXELS,
    ):  # no return annotation: a picture and a dictionary have no one schema
        result = get_result(picture_path=picture_path, width=width, pixels=pixels)
        if isinstance(result, bytes):  # from an open window of 0.1.8 or older: the picture only
            return [Image(data=result, format="png")]
        picture = base64.b64decode(result.pop("png_base64"))
        return [Image(data=picture, format="png"), result]

    get_image_simulation.__doc__ = get_result.__doc__  # described once, on the method
    return get_image_simulation


def _eyepiece_view_tool(get_png: Callable[..., bytes]) -> Callable:
    """The get_eyepiece_view tool: as ``DesignTools``' method, its PNG bytes wrapped as the
    Image MCP wants."""

    def get_eyepiece_view(
        target: str = "albireo",
        pickering: int | None = DEFAULT_PICKERING,
        zoom: float | None = None,
    ) -> Image:
        return Image(data=get_png(target=target, pickering=pickering, zoom=zoom), format="png")

    get_eyepiece_view.__doc__ = get_png.__doc__  # described once, on the method
    return get_eyepiece_view


def _design_now(
    tools: DesignTools, link_client: LinkClient, model_lock: threading.RLock
) -> tuple[dict, str]:
    """A copy of the design as ``state_to_dict`` data, for a background job, and where it comes
    from: "window" or "headless"."""
    try:
        return cast(dict, link_client.call("get_state", {})), "window"
    except LinkUnavailable:
        with model_lock:
            return state_to_dict(tools.model.state), "headless"


def _tolerance_job_tools(
    tools: DesignTools,
    link_client: LinkClient,
    jobs: ToleranceJobs,
    model_lock: threading.RLock,
) -> list[Callable]:
    """The tools that run a long tolerance analysis as a background job (#256): start, follow,
    fetch and cancel it. They are the server's own, not ``DesignTools``'. Only the start needs
    the design, so the others never wait for ``model_lock``."""

    def start_tolerance_analysis(
        monte_carlo: bool = True,
        monte_carlo_builds: int | None = None,
        seed: int | None = None,
        compensator_gaps: list[int] | None = None,
        auto_pick_gap: bool | None = None,
        included_tolerances: list[str] | None = None,
        wavelengths_nm: list[float] | None = None,
        decentre_mm: float | None = None,
        tilt_deg: float | None = None,
        gap_mm: float | None = None,
        strehl_drop: float | None = None,
        element_tolerances: dict[str, dict] | None = None,
        include_builds: bool = False,
        source_decentre_mm: float | None = None,
        source_tilt_deg: float | None = None,
        source_gap_mm: float | None = None,
        mount: str | None = None,
        return_mirror_tilt_deg: float | None = None,
    ) -> dict:
        """Start run_tolerance_analysis (same arguments) in the background and return at
        once with a job_id: use this for any run longer than about 30 s, e.g. the default 500
        Monte Carlo builds, which may take longer than your client waits for a reply. The
        design is copied now, so editing it afterwards does not change the job. Then call
        tolerance_status(job_id) now and then (progress, elapsed and a rough remaining time),
        and tolerance_result(job_id) once it says done; cancel_tolerance_analysis(job_id)
        stops it. At most two jobs run at once; they end with the server.
        """
        state_data, connected_to = _design_now(tools, link_client, model_lock)
        scratch = DesignTools(OpticalModel(empty=True))
        scratch.model.state = state_from_dict(state_data)
        state = scratch.changed_design(
            dict(
                monte_carlo_builds=monte_carlo_builds,
                seed=seed,
                compensator_gaps=compensator_gaps,
                auto_pick_gap=auto_pick_gap,
                included_tolerances=included_tolerances,
                wavelengths_nm=wavelengths_nm,
                decentre_mm=decentre_mm,
                tilt_deg=tilt_deg,
                gap_mm=gap_mm,
                strehl_drop=strehl_drop,
                source_decentre_mm=source_decentre_mm,
                source_tilt_deg=source_tilt_deg,
                source_gap_mm=source_gap_mm,
                mount=mount,
                return_mirror_tilt_deg=return_mirror_tilt_deg,
            ),
            element_tolerances,
        )
        job_id = jobs.start(
            state_to_dict(state),
            monte_carlo,
            include_builds,
            design_before_changes=state_to_dict(scratch.model.state),
        )
        return {"connected_to": connected_to, **jobs.status(job_id)}

    def tolerance_status(job_id: str) -> dict:
        """How a background tolerance analysis stands: state (running, done, failed or
        cancelled), progress_percent, what it is doing, elapsed_s and, while running,
        estimated_remaining_s (a rough guess from the pace so far). Poll every 10 to 30 s."""
        return jobs.status(job_id)

    def tolerance_result(job_id: str) -> dict:
        """The result of a finished background tolerance analysis, exactly what
        run_tolerance_analysis returns. An error says so if the job is still running, failed
        or was cancelled."""
        return jobs.result(job_id)

    def cancel_tolerance_analysis(job_id: str) -> dict:
        """Stop a running background tolerance analysis; returns its status."""
        return jobs.cancel(job_id)

    return [start_tolerance_analysis, tolerance_status, tolerance_result, cancel_tolerance_analysis]


def _gap_search_job_tools(
    tools: DesignTools,
    link_client: LinkClient,
    jobs: GapSearchJobs,
    model_lock: threading.RLock,
) -> list[Callable]:
    """The tools that search for the best gaps as a background job (#593): start, follow, fetch and
    cancel it. ``DesignTools.apply_optimised_gaps`` sets what was found."""

    def start_gap_search(
        task: str,
        gaps: list[int | str],
        magnification: float | None = None,
        magnification_tolerance_percent: float = MAGNIFICATION_TOLERANCE_PERCENT,
        longest_mm: float | None = None,
        smallest_gap_mm: float = SMALLEST_GAP_MM,
    ) -> dict:
        """Find the best lengths of several air gaps at once, the lenses staying as they are.
        Runs in the background, seconds to minutes; returns a job_id at once, and changes
        nothing. All the fields of the design are used, each at its wavelength.

        task: "expand" (beams in, a collimated beam of another width out), "relay" (object points
        to an image on the image plane), "focus" (to the smallest spot on the image plane) or
        "collimate" (the light leaving the last lens). gaps: which may change, each by the
        element in front (index or id); -1 is the gap from the source plane; for relay and focus
        the last element's, to the image plane, may be one of them (else that plane stays where it is).
        Locked gaps and those inside an assembly are refused.

        Targets: magnification (expand: beam width out / in; relay: image / object size; no sign),
        within magnification_tolerance_percent; longest_mm, the longest total length, from the object
        plane or (beams) the first element, to the image plane (relay, focus) or the last element.
        smallest_gap_mm is the least air between two elements. The best is then the smallest RMS
        spot (relay, focus) or RMS angle, over all fields. No light that gets through now is
        lost at a rim, and none comes to a focus inside glass.

        Then gap_search_status(job_id) now and then, gap_search_result(job_id) once it is done, and
        apply_optimised_gaps(task, gaps, design) with the result's own to set them.
        cancel_gap_search(job_id) stops it, with no result. At most two run at once.
        """
        state_data, connected_to = _design_now(tools, link_client, model_lock)
        state = state_from_dict(state_data)
        request = request_for(
            state,
            task,
            gaps,
            magnification,
            magnification_tolerance_percent,
            longest_mm,
            smallest_gap_mm,
        )
        checked_request(state, request)  # what cannot be done is refused at once
        job_id = jobs.start(state_data, request)
        return {"connected_to": connected_to, **jobs.status(job_id)}

    def gap_search_status(job_id: str) -> dict:
        """How a gap search stands: state (running, done, failed or cancelled), progress_percent,
        what it is doing, elapsed_s and, while running, estimated_remaining_s (a rough guess)."""
        return jobs.status(job_id)

    def gap_search_result(job_id: str) -> dict:
        """The result of a finished gap search: gaps (before_mm and after_mm of each), before and
        after (quality, magnification, length_mm and targets, each with met and text), improved
        (false: nothing better was found) and notes to pass on: targets not met, gaps the request
        does not settle, starting points that ended at other designs. Where the targets cannot be
        met, it is the design with the best light of those nearest to them (within a tolerance, or
        a tenth of the miss), as far as the search has found. The design is not changed:
        apply_optimised_gaps does that, unless it was changed after the search began. An error
        says so if the job is still running, failed or was cancelled."""
        return jobs.result(job_id)

    def cancel_gap_search(job_id: str) -> dict:
        """Stop a running gap search, with no result; returns its status."""
        return jobs.cancel(job_id)

    return [start_gap_search, gap_search_status, gap_search_result, cancel_gap_search]


def _collection_search_job_tools(
    tools: DesignTools,
    link_client: LinkClient,
    jobs: CollectionSearchJobs,
    model_lock: threading.RLock,
) -> list[Callable]:
    """The tools of the light collection search (#593), a background job: start, follow, fetch,
    open one of its designs, end early, and cancel."""
    load_project = _through_window_if_open(
        "load_project", _headless_tool(tools, "load_project", model_lock), link_client
    )

    def start_collection_search(
        scene: dict, threads: int = 2, time_limit_s: float | None = None
    ) -> dict:
        """Find the catalogue lenses that put most of a light guide's light on a detector. Runs in
        the background: two lenses take two or three minutes, three some minutes more, and only a
        part of their combinations can be tried. Returns a job_id at once; it does not use or
        change the design on the bench.

        scene: {"source": {"diameter_mm": 3, "numerical_aperture": 0.59},
        "parts": [...in the order the light meets them...],
        "detector": {"part_number": "PMT5101/M"} or {"shape": "round" or "square", "size_mm": 5}}.
        A part is {"kind": "lens"} (a slot the search fills; optional focal_length_range_mm
        [8, 80], diameter_range_mm (default: what fits the cubes' cage), or part_number to keep a
        lens there, with turned true/false or left out to try both ways round) or
        {"kind": "cage_cube", "part": "C4W" or another cage cube or "any" (the search picks),
        "way": "reflected" or "straight"} (optional holds: "mirror", "dichroic_reflects" or
        "nothing"; gap_after_mm to a cube that follows at once). The first and the last part are
        lens slots; two or three slots. Optional: clearance_mm (2: the least air between glass
        and the guide, a cube, the detector's housing or another lens), wavelengths_nm ([555]),
        longest_mm (guide to detector), suppliers (["Thorlabs"], ["Edmund Optics"]; default all),
        preferred_supplier with preference_margin_points (5): another supplier's lens only if the
        design is better by more.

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
        """The result of a finished light collection search. ceiling: the most any lenses could
        deliver (size x NA through the detector's housing). statement: what was searched and what
        was not; pass it on as it is. designs: about ten, each with number, parts (vendor,
        part_number, reversed: turned round from the catalogue's orientation), cubes, gaps_mm,
        length_mm, delivered (the share of all the
        guide's light on the detector, with glass and coating losses at each ray's own angle),
        delivered_range (by what the coatings may lose at an angle), checked_by_collection (the
        full calculation of the same), room_for_error and tie_group: designs of one tie_group
        have overlapping ranges and count as equal, ordered by room for error. first_try: what
        a person would try first, for comparison. notes: what was guessed or left out.
        open_collection_design(job_id, number) opens one. An error says so if the job is still
        running, failed or was cancelled."""
        return jobs.result(job_id)

    def open_collection_design(job_id: str, number: int, discard_unsaved: bool = False) -> dict:
        """Replace the design with one that a light collection search found: number from 1 as
        in collection_search_result (0 is the person's first try). It is an ordinary design: the
        light guide, the lenses, the cage cubes and the detector. It opens from a temporary
        project file: save_project(file_path) keeps it. Refused if the current design has
        unsaved changes, unless discard_unsaved."""
        file_path = jobs.project_file(job_id, number)
        return load_project(file_path=file_path, discard_unsaved=discard_unsaved)

    def finish_collection_search(job_id: str) -> dict:
        """End a running light collection search early, keeping the best designs so far; returns
        its status. The result follows within about half a minute, in which the gaps are tuned and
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
        open_collection_design,
        finish_collection_search,
        cancel_collection_search,
    ]


def build_server(
    model: OpticalModel | None = None, link_client: LinkClient | None = None
) -> MCPServer:
    """An MCP server whose tools act on the open RayCrafter window, or else on ``model``.

    Parameters
    ----------
    model : OpticalModel, optional
        The headless design used when no window is open (the packaged default design if omitted).
    link_client : LinkClient, optional
        How to reach the window; the usual endpoint file if omitted.
    """
    tools = DesignTools(model if model is not None else OpticalModel())
    link_client = link_client if link_client is not None else LinkClient()
    model_lock = threading.RLock()  # held while a tool uses the headless design
    server = StrictServer("raycrafter", instructions=SERVER_INSTRUCTIONS)
    for tool_name in TOOL_NAMES:
        headless_tool = _headless_tool(tools, tool_name, model_lock)
        tool = _through_window_if_open(tool_name, headless_tool, link_client)
        if tool_name == "get_plot":
            tool = _plot_tool(tool)
        elif tool_name == "get_image_simulation":
            tool = _image_simulation_tool(tool)
        elif tool_name == "get_eyepiece_view":
            tool = _eyepiece_view_tool(tool)
        server.add_tool(_report_value_errors(tool), name=tool_name)
    jobs = ToleranceJobs()
    tools.report_source = jobs.report_snapshot  # with no window: the jobs' latest result (#295)
    for job_tool in _tolerance_job_tools(tools, link_client, jobs, model_lock):
        server.add_tool(_report_value_errors(job_tool), name=job_tool.__name__)
    server.tolerance_jobs = jobs  # type: ignore[attr-defined]  # so that a test can look
    searches = GapSearchJobs()
    for job_tool in _gap_search_job_tools(tools, link_client, searches, model_lock):
        server.add_tool(_report_value_errors(job_tool), name=job_tool.__name__)
    server.gap_search_jobs = searches  # type: ignore[attr-defined]
    collection_searches = CollectionSearchJobs()
    for job_tool in _collection_search_job_tools(
        tools, link_client, collection_searches, model_lock
    ):
        server.add_tool(_report_value_errors(job_tool), name=job_tool.__name__)
    server.collection_search_jobs = collection_searches  # type: ignore[attr-defined]
    return server


def main() -> None:
    """Entry point of ``raycrafter-mcp``: serve over stdio until the client disconnects."""
    server = build_server()
    try:
        server.run("stdio")
    finally:
        server.tolerance_jobs.close()  # type: ignore[attr-defined]  # no analysis left running
        server.gap_search_jobs.close()  # type: ignore[attr-defined]
        server.collection_search_jobs.close()  # type: ignore[attr-defined]


if __name__ == "__main__":
    main()
