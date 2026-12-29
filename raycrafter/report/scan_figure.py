"""The ray diagram of a bench that scans: a view for each section it scans in, one above the other.

A design with a scanner is drawn by what its scan does (``core.scan_view``): from above for a scan
in x, from the side for one in y, and both for a pair. Each view shows the ends and the middle of
the scan, each in its colour, with the angles named in those colours beside the title. z and the
height have one scale, the same in every view, so that a mirror at 45 degrees looks like one.
Everything on the bench is drawn as in the ordinary ray diagram (``ray_diagram_figures``).
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from raycrafter import palette
from raycrafter.core.analysis import FastTrace, RayPaths, trace_fast
from raycrafter.core.box_shells import box_shell
from raycrafter.core.cube_ways import reach_mm
from raycrafter.core.element_drawing import (
    aperture_blade_mm,
    aperture_radius_mm,
    mirror_outline_mm,
    obstruction_lines_mm,
)
from raycrafter.core.plot_geometry import axis_ranges, ray_polylines
from raycrafter.core.scan_view import ScanView, scan_views
from raycrafter.core.scanned_light import drawn_light
from raycrafter.core.scanners import scanning_mirrors
from raycrafter.core.section_view import drawn_paths, drawn_state
from raycrafter.core.state import (
    OpticalState,
    PlacedAperture,
    PlacedLens,
    PlacedMirror,
    PlacedObstruction,
)
from raycrafter.report.cube_ways_figure import Words, clear_cube_words
from raycrafter.report.figures import style_axes
from raycrafter.report.ray_diagram_figures import (
    FIGURE_WIDTH_IN,
    MARGIN_BOTTOM_IN,
    MARGIN_LEFT,
    MARGIN_RIGHT,
    draw_bench,
    draw_mirror_tags,
    fitted_z_range,
    optical_axis_lines,
)

TRACED_RAYS = 61  # across each beam, of which the edges and the middle are drawn
STOPPED_ALPHA = 0.35  # of the edge of a beam that is cut off on the way
TITLE_IN = 0.36  # above each view
BETWEEN_VIEWS_IN = 0.28  # more room above every view but the first, for the z ticks
VIEW_HEIGHTS_IN = (1.7, 4.0)  # the least and most a view takes
LABEL_ROOM_IN = 0.34  # above and below what is drawn, for the tags
TITLE_FONT_SIZE = 11.0
TITLE_GAP_PT, ANGLE_GAP_PT = 16.0, 10.0  # after the title, and between the angles beside it
ROOM_IN_FRONT = 0.035  # of the length, in front of a scanner that is near the start, for its tag


def draw_scan_diagram(state: OpticalState, collimated: bool = False) -> Figure:
    """The ray diagram of a design with a scanner (``scan_view.scan_views`` must not be empty).

    ``collimated``: the output is parallel, so the view stops behind the last lens
    (``ray_diagram_figures.fitted_z_range``).
    """
    views = scan_views(state)
    traces = [
        trace_fast(view.state, ray_count=TRACED_RAYS, fan_along=view.section) for view in views
    ]
    full_range = axis_ranges(drawn_state(state, views[0].section), close_z=True)[0]
    z_range = fitted_z_range(state, full_range, collimated)
    room_mm = ROOM_IN_FRONT * (z_range[1] - z_range[0])
    first_mirror_z = min(mirror.z for mirror in scanning_mirrors(state))
    if first_mirror_z - z_range[0] < 2.0 * room_mm:
        z_range = (z_range[0] - room_mm, z_range[1])
    half_mm = max(
        drawn_half_height_mm(view, trace, z_range[1]) for view, trace in zip(views, traces)
    )
    z_range, half_mm, view_in = one_scale(z_range, half_mm)

    last = len(views) - 1
    height_in = (view_in + TITLE_IN) * len(views) + BETWEEN_VIEWS_IN * last + MARGIN_BOTTOM_IN
    figure = Figure(figsize=(FIGURE_WIDTH_IN, height_in))
    for row, (view, trace) in enumerate(zip(views, traces)):
        top_in = height_in - TITLE_IN - row * (view_in + TITLE_IN + BETWEEN_VIEWS_IN)
        width = MARGIN_RIGHT - MARGIN_LEFT
        bottom = (top_in - view_in) / height_in
        axes = figure.add_axes((MARGIN_LEFT, bottom, width, view_in / height_in))
        style_axes(axes)
        axes.set_xlim(*z_range)
        axes.set_ylim(-half_mm, half_mm)
        axes.set_ylabel(f"{view.section} (mm)")
        if row == last:
            axes.set_xlabel("z (mm)")
        words = _draw_view(axes, view, trace)
        draw_mirror_tags(axes, state, view.section, turns_shown=last > 0)
        clear_cube_words(axes, words, optical_axis_lines(axes))
        _title(axes, view)
    return figure


def _draw_view(axes, view: ScanView, trace: FastTrace) -> list[Words]:
    """The bench and the light of one view: the rest position over the others, so that the light
    they share, in front of the scanner, has its colour."""
    order = sorted(range(len(view.angles_deg)), key=lambda place: -abs(view.angles_deg[place]))
    lit = [edges_and_middle(trace.paths[place]) for place in order]
    colours = [view.colours[place] for place in order]
    numbers = [view.field_indices[place] for place in order]
    state = replace(view.state, fields=[view.state.fields[place] for place in order])
    through = replace(trace, paths=[_only(paths, rays) for paths, rays, _ in lit])
    stopped = [_only(paths, rays) for paths, _, rays in lit]
    for paths, colour, number in zip(drawn_light(state, stopped, view.section), colours, numbers):
        for ray_z, ray_across in ray_polylines(paths, view.section):
            axes.plot(
                ray_z,
                ray_across,
                color=colour,
                linewidth=1.0,
                alpha=STOPPED_ALPHA,
                zorder=2.9,
                gid=f"field-{number}",
            )
    return draw_bench(axes, state, through, colours, numbers, view.section)


def edges_and_middle(paths: RayPaths) -> tuple[RayPaths, list[int], list[int]]:
    """A beam's paths, which of its rays to draw, and which to draw faint. The first are the two
    edges and the middle of the light that gets through; the others the edges of the beam as
    launched, where they are stopped on the way. A beam that is stopped whole is drawn as launched."""
    count = paths.z.shape[1]
    ends = [0, count // 2, count - 1]
    through = np.flatnonzero(np.isfinite(paths.z[-1]) & np.isfinite(paths.y[-1]))
    if not through.size:
        return paths, ends, []
    middle = min(through, key=lambda ray: abs(ray - count // 2))
    drawn = sorted({int(through[0]), int(middle), int(through[-1])})
    return paths, drawn, [ray for ray in (0, count - 1) if ray not in through]


def _only(paths: RayPaths, rays: list[int]) -> RayPaths:
    """The paths of some of a beam's rays."""
    return RayPaths(z=paths.z[:, rays], y=paths.y[:, rays], x=paths.x[:, rays])


def drawn_half_height_mm(view: ScanView, trace: FastTrace, end_z: float) -> float:
    """How far from the axis anything drawn in a view reaches (mm): elements, detector, light."""
    drawn = drawn_state(view.state, view.section)
    reach = [reach_mm(drawn)]
    for index, element in enumerate(drawn.elements):
        if isinstance(element, PlacedLens):
            shell = box_shell(element)
            reach.append(element.outside_semi_diameter_mm)
            reach.append(0.0 if shell is None else shell.radius_mm)
        elif isinstance(element, PlacedMirror):
            reach.append(float(np.nanmax(np.abs(mirror_outline_mm(element)[1]))))
        elif isinstance(element, PlacedAperture):
            open_mm = trace.aperture_open_diameters_mm.get(index, 0.0)
            reach.append(aperture_blade_mm(aperture_radius_mm(element, open_mm))[1])
        elif isinstance(element, PlacedObstruction):
            body = obstruction_lines_mm(drawn, element).body
            reach.append(0.0 if body is None else float(np.abs(body[1]).max()))
    if drawn.detector is not None:
        reach.append(drawn.detector.half_height_mm)
    for paths in drawn_paths(trace.paths, view.section):
        heights = np.abs(paths.y[np.isfinite(paths.y) & (paths.z <= end_z)])
        reach.append(float(heights.max()) if heights.size else 0.0)
    return max(reach)


def one_scale(
    z_range: tuple[float, float], half_mm: float
) -> tuple[tuple[float, float], float, float]:
    """The z range, the half height (mm) and the height of a view (inches) that give z and the
    height one scale, with ``half_mm`` in view and room for the tags: a flat bench gets more
    room in height, a tall one more length in z, half of it at each end."""
    width_in = FIGURE_WIDTH_IN * (MARGIN_RIGHT - MARGIN_LEFT)
    length = z_range[1] - z_range[0]
    least_in, most_in = VIEW_HEIGHTS_IN
    wanted_in = 2.0 * half_mm * width_in / length + 2.0 * LABEL_ROOM_IN
    view_in = min(max(wanted_in, least_in), most_in)
    if wanted_in > most_in:
        longer = 2.0 * half_mm * width_in / (most_in - 2.0 * LABEL_ROOM_IN)
        extra = 0.5 * (longer - length)
        z_range, length = (z_range[0] - extra, z_range[1] + extra), longer
    return z_range, 0.5 * view_in * length / width_in, view_in


def _title(axes, view: ScanView) -> None:
    """The view's title, and the angle of each scan position in its colour."""
    renderer = FigureCanvasAgg(axes.figure).get_renderer()  # to measure the text
    shown = dict.fromkeys(zip(view.angles_deg, view.colours))  # several beams share an angle
    words = [(view.title, palette.TEXT, "bold")]
    words += [(angle_text(angle), colour, "normal") for angle, colour in shown]
    along_pt = 0.0
    for text, colour, weight in words:
        label = axes.annotate(
            text,
            xy=(0.0, 1.0),
            xycoords="axes fraction",
            xytext=(along_pt, 6.0),
            textcoords="offset points",
            color=colour,
            fontsize=TITLE_FONT_SIZE,
            fontweight=weight,
            ha="left",
            va="bottom",
        )
        width_pt = label.get_window_extent(renderer).width * 72.0 / axes.figure.dpi
        along_pt += width_pt + (TITLE_GAP_PT if weight == "bold" else ANGLE_GAP_PT)


def angle_text(angle_deg: float) -> str:
    """A scan angle as the title names it: "\u221210\u00b0", "0\u00b0", "+10\u00b0"."""
    if abs(angle_deg) < 5e-4:
        return "0\u00b0"
    return f"{'+' if angle_deg > 0.0 else chr(0x2212)}{abs(angle_deg):.3g}\u00b0"
