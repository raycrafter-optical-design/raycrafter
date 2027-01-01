"""The side view of the report and the lesson pictures as a matplotlib figure: lenses,
apertures, fold mirrors and black boxes, every field's rays, the image plane, and the teaching
overlays (``draw_ray_diagram``). The same picture as the window's side view (``raycrafter.gui``),
from the same geometry (``raycrafter.core.plot_geometry``). Split from ``figures`` for its size.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap, to_rgba
from matplotlib.figure import Figure
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as MplPath

from raycrafter import palette
from raycrafter.core.analysis import FastTrace
from raycrafter.core.back_aperture import has_no_size
from raycrafter.core.box_shells import BoxShell, box_shell
from raycrafter.core.cage_cube_drawing import section_cut
from raycrafter.core.cube_ways import reach_mm
from raycrafter.core.detector_parts import housing_lines
from raycrafter.core.element_drawing import (
    ENGRAVING_ALPHA,
    OPENING_LINE_WIDTH_PX,
    STAMP_ALPHA,
    aperture_blade_mm,
    aperture_radius_mm,
    back_aperture_tag_text,
    element_stamp,
    engraved_trace,
    lens_outline,
    medium_regions,
    mirror_outline_mm,
    mirror_swing_outlines_mm,
    objective_shape,
    obstruction_lines_mm,
    principal_plane_half_height_mm,
    stamp_font_px,
)
from raycrafter.core.field_colours import field_colours
from raycrafter.core.fold_mirrors import hole_radius_mm
from raycrafter.core.image_surface import (
    image_aperture_marks,
    image_half_height_mm,
    image_profile,
    image_shape,
)
from raycrafter.core.mirror_tags import mirror_tags
from raycrafter.core.overlays import Annotations
from raycrafter.core.plot_geometry import (
    NO_SIZE_PLANE_HALF_HEIGHT_MM,
    axis_ranges,
    length_line_heights_mm,
    overlay_plane_labels,
    ray_polylines,
)
from raycrafter.core.scanned_light import drawn_light
from raycrafter.core.scattered_paths import ScatteredPaths
from raycrafter.core.section_view import Y_SECTION, drawn_paths, drawn_state
from raycrafter.core.state import (
    OpticalState,
    PlacedAperture,
    PlacedCubeSection,
    PlacedLens,
    PlacedMirror,
    PlacedObstruction,
)
from raycrafter.core.stop import stop_index
from raycrafter.core.stopped_rays import stopped_ends
from raycrafter.report import linking
from raycrafter.report.cube_ways_figure import Words, clear_cube_words, draw_cube_ways
from raycrafter.report.figures import new_axes
from raycrafter.report.tag_placement import place_tag


def draw_paraxial_lens(axes, lens: PlacedLens) -> None:
    """A paraxial lens: a thick vertical line with an arrowhead at each end.

    The arrowheads point outwards for a positive lens and inwards for a negative one, the
    usual symbols for a converging and a diverging thin lens.
    """
    half_height = lens.semi_aperture
    axes.plot([lens.z, lens.z], [-half_height, half_height], color=palette.LENS, lw=2.2, zorder=4)
    top_marker, bottom_marker = ("v", "^") if lens.is_negative else ("^", "v")
    for marker, height in ((top_marker, half_height), (bottom_marker, -half_height)):
        axes.plot(
            lens.z, height, marker=marker, markersize=8, color=palette.PARAXIAL_ARROW, zorder=5
        )


def draw_aperture(axes, aperture: PlacedAperture, open_diameter_mm: float) -> None:
    """An aperture: a thick blade from each edge of its opening outwards, paler while open.
    A back aperture with no size is a dashed line of fixed height, with its tag."""
    if has_no_size(aperture):
        reach = NO_SIZE_PLANE_HALF_HEIGHT_MM
        axes.plot(
            [aperture.z, aperture.z],
            [-reach, reach],
            color=palette.BACK_APERTURE,
            linewidth=1.8,
            linestyle="--",
            zorder=5.2,  # over the image plane, which may be just behind it
        )
        axes.text(
            aperture.z,
            reach + 1.0,
            back_aperture_tag_text(aperture),
            color="white",
            fontsize=9.0,
            ha="center",
            va="bottom",
            zorder=6,
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": palette.BACK_APERTURE,
                "edgecolor": "none",
            },
        )
        return
    colour = palette.APERTURE_OPEN if aperture.is_open else palette.APERTURE
    inner_mm, outer_mm = aperture_blade_mm(aperture_radius_mm(aperture, open_diameter_mm))
    for side in (1.0, -1.0):
        axes.plot(
            [aperture.z, aperture.z],
            [side * inner_mm, side * outer_mm],
            color=colour,
            linewidth=3,
            solid_capstyle="butt",
            zorder=4,
        )


def stamp_black_box(axes, lens: PlacedLens, colour: str) -> None:
    """A black box's name across its middle, faint, as big as fits the box as drawn, and under
    it the ray trace that shows which side focuses (the window's side view does the same, with
    ``element_drawing.stamp_font_px`` and ``engraved_trace``)."""
    stamp = element_stamp(lens)
    if stamp is None:
        return
    bounds = axes.get_position()
    width_pt = bounds.width * axes.figure.get_figwidth() * 72.0
    height_pt = bounds.height * axes.figure.get_figheight() * 72.0
    z_low, z_high = axes.get_xlim()
    y_low, y_high = axes.get_ylim()
    mm_per_pt = (abs(z_high - z_low) / width_pt, abs(y_high - y_low) / height_pt)
    size_pt = stamp_font_px(
        stamp.text,
        stamp.width_mm / mm_per_pt[0],
        stamp.height_mm / mm_per_pt[1],
        trace_below=stamp.focus_direction is not None,
    )
    if size_pt is not None:  # points here, as pixels there: only the scale differs
        axes.text(
            stamp.z_mm,
            stamp.y_mm,
            stamp.text,
            color=colour,
            alpha=STAMP_ALPHA,
            fontsize=size_pt,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=5,
        )
        # The trace is laid out in screen pixels, of which a printed point is 4/3
        mm_per_px = (0.75 * mm_per_pt[0], 0.75 * mm_per_pt[1])
        for z, y in engraved_trace(stamp, size_pt / 0.75, mm_per_px):
            axes.plot(
                z,
                y,
                color=colour,
                alpha=ENGRAVING_ALPHA,
                linewidth=0.8,
                zorder=5,
                scalex=False,
                scaley=False,
            )


def draw_box_shell(axes, shell: BoxShell, blades) -> None:
    """A black box's housing, shaded and inked as the window's side view draws it."""
    (clip,) = axes.fill(*shell.silhouette, facecolor="none", linewidth=0, zorder=2)
    light, plain, edge = palette.SHELL_TINTS[shell.tint]
    shade = LinearSegmentedColormap.from_list("shell", [edge, plain, light, edge])
    height = 2.0 * shell.radius_mm
    strips = 40
    for number in range(strips):  # thin strips, so that the report's figure stays vector
        strip = Rectangle(
            (shell.front_z - 1.0, -shell.radius_mm + number * height / strips),
            shell.back_z - shell.front_z + 2.0,
            height / strips,
            facecolor=shade((number + 0.5) / strips),
            linewidth=0,
            alpha=0.6,
            antialiased=False,  # or the joins between strips show
            zorder=2,
        )
        axes.add_patch(strip)
        strip.set_clip_path(clip)
    for band_z, band_y in shell.bands:
        axes.fill(band_z, band_y, color=palette.SHELL_BAND, alpha=0.6, linewidth=0, zorder=3)
    for line_z, line_y in shell.details:
        axes.plot(line_z, line_y, color=palette.TOOL_INK, linewidth=0.7, alpha=0.45, zorder=4)
    for line_z, line_y in blades:
        axes.plot(line_z, line_y, color=palette.TOOL_INK, linewidth=OPENING_LINE_WIDTH_PX, zorder=4)
    axes.plot(*shell.silhouette, color=palette.TOOL_INK, linewidth=1.1, zorder=4)


def mirror_colour(mirror: PlacedMirror) -> str:
    """The colour a mirror and its tag are drawn in."""
    return palette.ASSEMBLY if mirror.assembly_id is not None else palette.FOLD_MIRROR


FACE_ALPHA = 0.16  # of a mirror's face seen face on
MIRROR_SIZES_PT, MIRROR_LINES_PT = (10.0, 40.0), (1.5, 2.4)  # a small one has a thinner line


def draw_fold_mirror(axes, mirror: PlacedMirror, hole_mm: float = 0.0) -> None:
    """A fold mirror: its tilted face at true angle and size, washed in where it is seen face on;
    a scanning mirror's face also faint at the ends of its scan. Its tag: ``draw_mirror_tags``."""
    colour = mirror_colour(mirror)
    outline_z, outline_y = mirror_outline_mm(mirror, hole_mm)
    corners = axes.transData.transform(np.column_stack([outline_z, outline_y]).astype(float))
    size_pt = float(np.nanmax(np.ptp(corners, axis=0))) * 72.0 / axes.figure.dpi
    width_pt = float(np.interp(size_pt, MIRROR_SIZES_PT, MIRROR_LINES_PT))
    axes.plot(
        outline_z, outline_y, color=colour, linewidth=width_pt, zorder=4, solid_capstyle="butt"
    )
    is_closed = mirror.is_off_axis or not mirror.is_curved
    if is_closed and np.isfinite(outline_z).all():
        axes.fill(outline_z, outline_y, color=colour, alpha=FACE_ALPHA, linewidth=0, zorder=2)
    for swing_z, swing_y in mirror_swing_outlines_mm(mirror):  # a scanning mirror's swing
        axes.plot(
            swing_z,
            swing_y,
            color=colour,
            linewidth=0.6 * width_pt,
            alpha=palette.FAINT_MIRROR_ALPHA,
            zorder=4,
        )


def draw_mirror_tags(
    axes, state: OpticalState, section: str = Y_SECTION, turns_shown: bool = False
) -> None:
    """The tags of the mirrors (``mirror_tags``), each clear of the other tags, the light and the
    lenses (``tag_placement``). Everything else must be drawn already."""
    drawn = drawn_state(state, section)
    axis_lines = optical_axis_lines(axes)
    for tag in mirror_tags(state, section, turns_shown):
        parts = [drawn.elements[index] for index in tag.indices]
        mirrors = [each for each in parts if isinstance(each, PlacedMirror)]  # all of them
        heights = np.concatenate(
            [mirror_outline_mm(each, hole_radius_mm(drawn, each))[1] for each in mirrors]
        )
        with linking.tagged(axes, f"element-{tag.indices[0]}"):
            place_tag(
                axes,
                tag.text,
                float(np.mean([each.z for each in mirrors])),
                (float(np.nanmin(heights)), float(np.nanmax(heights))),
                mirror_colour(mirrors[0]),
                axis_lines,
            )


def draw_obstruction(axes, state: OpticalState, element: PlacedObstruction) -> None:
    """An obstruction (#374) of the side view: its vanes thin, its body thick over them."""
    colour = palette.ASSEMBLY if element.assembly_id is not None else palette.OBSTRUCTION
    lines = obstruction_lines_mm(state, element)
    if lines.vanes is not None:
        axes.plot(*lines.vanes, color=colour, linewidth=1.0, solid_capstyle="butt", zorder=4)
    if lines.body is not None:
        axes.plot(*lines.body, color=colour, linewidth=3.2, solid_capstyle="butt", zorder=4)


def draw_cube_cut(axes, section: PlacedCubeSection) -> None:
    """A cage cube cut through the middle (#450), as the side view draws it: engraved brass
    with an ink outline. Drawn on the cube's front section only (``section_cut``)."""
    cut = section_cut(section)
    if cut is None:
        return
    path = MplPath.make_compound_path(*(MplPath(ring, closed=True) for ring in cut.rings))
    footprint = cut.footprint()  # the cube's base, a light grey fill under the metal
    axes.fill(
        footprint[:, 0],
        footprint[:, 1],
        facecolor=palette.CUBE_FOOTPRINT,
        edgecolor=palette.CUBE_FOOTPRINT,
        alpha=palette.CUBE_FOOTPRINT_FILL_ALPHA,
        linewidth=0.8,
        zorder=2.5,
    )
    # The brass, stroked in its own colour so that no seam shows where the halves either side
    # of a mirror's plane meet; then the engraving over it. Both under the rays.
    axes.add_patch(
        PathPatch(
            path,
            facecolor=palette.TOOL_BRASS,
            edgecolor=palette.TOOL_BRASS,
            linewidth=0.6,
            zorder=2.6,
        )
    )
    # The engraving: wavy horizontal lines, clipped to the metal (as the window draws them).
    clip = PathPatch(path, facecolor="none", edgecolor="none")
    axes.add_patch(clip)
    all_points = np.vstack(cut.rings)
    low, high = all_points.min(axis=0), all_points.max(axis=0)
    along = np.linspace(low[0], high[0], 40 * max(2, int((high[0] - low[0]) / WAVE_LENGTH_MM)))
    wave = WAVE_HEIGHT_MM * np.sin(2.0 * np.pi * along / WAVE_LENGTH_MM)
    for line_y in np.arange(low[1], high[1] + WAVE_PITCH_MM, WAVE_PITCH_MM):
        (line,) = axes.plot(
            along, line_y + wave, color=palette.TOOL_HATCH, linewidth=0.4, alpha=0.6, zorder=2.65
        )
        line.set_clip_path(clip)
    for edge in cut.edges:
        axes.plot(edge[:, 0], edge[:, 1], color=palette.TOOL_INK, linewidth=0.8, zorder=2.7)


def draw_element(
    axes,
    element,
    open_diameter_mm: float,
    hole_mm: float = 0.0,
    stamps: bool = True,
) -> None:
    """One lens, aperture or mirror of the side view (an obstruction: ``draw_obstruction``).
    Without ``stamps`` no name is written across a black box."""
    if isinstance(element, PlacedAperture):
        draw_aperture(axes, element, open_diameter_mm)
        return
    if isinstance(element, PlacedMirror):
        draw_fold_mirror(axes, element, hole_mm)
        return
    colour = palette.ASSEMBLY if element.assembly_id is not None else palette.LENS
    if element.is_ideal_thin_lens:
        draw_paraxial_lens(axes, element)
        return
    shapes = lens_outline(element, point_count=80)
    shell = box_shell(element)
    if shell is not None:
        if shell.is_cut_open:  # its lenses are known, and drawn in it
            draw_box_shell(axes, shell, shapes.blades)
            for body_z, body_y in shapes.bodies:
                axes.fill(
                    body_z, body_y, color=palette.TOOL_BRASS, alpha=0.25, linewidth=0, zorder=3
                )
            for line_z, line_y in shapes.lines:
                axes.plot(line_z, line_y, color=palette.TOOL_INK, linewidth=1.0, zorder=4)
            return
        draw_box_shell(axes, shell, shapes.blades)  # its stop's blades
        if stamps:
            stamp_black_box(axes, element, palette.TOOL_INK)
        return
    for body_z, body_y in shapes.bodies:
        axes.fill(body_z, body_y, color=colour, alpha=0.27, linewidth=0, zorder=2)
    for line_z, line_y in shapes.lines:
        axes.plot(line_z, line_y, color=colour, linewidth=1.6, zorder=4)
    for line_z, line_y in shapes.blades:  # an objective's back aperture, a stop of its own
        axes.plot(line_z, line_y, color=colour, linewidth=OPENING_LINE_WIDTH_PX, zorder=4)
    for line_z, line_y in shapes.faint_lines:  # a tilted plate's far rims (#425)
        axes.plot(line_z, line_y, color=colour, linewidth=1.0, alpha=0.45, linestyle="--", zorder=4)
    if stamps:
        stamp_black_box(axes, element, colour)


FIT_ROOM_FRACTION = 0.08  # of the drawn length, past the image plane, in a fitted view
FIT_MIN_ROOM_MM = 4.0
MIN_FITTED_LENGTH_MM = 40.0


def fitted_z_range(
    state: OpticalState, z_range: tuple[float, float], collimated: bool = False
) -> tuple[float, float]:
    """The report's z range: the design's own, cut down to where something is drawn (the tissue
    phantom's box, the lenses, the image plane) with a little room, when that is shorter. Only a
    phantom's box may widen it, at the start. A collimated output (``collimated``) has no image
    to draw: with no detector the range ends just behind the last lens, not at an image plane
    that may be far away. Fold mirrors are not special: the report draws the design straight."""
    content_start = min([state.source_z] + [element.z for element in state.elements])
    if state.tissue_phantom is not None:
        content_start = min(content_start, state.source_z - state.tissue_phantom.box_mm[2])
    content_end = max(state.image_z, state.last_back_z())
    if collimated and state.detector is None:
        content_end = state.last_back_z()
    length = max(content_end - content_start, MIN_FITTED_LENGTH_MM)
    room = max(FIT_ROOM_FRACTION * length, FIT_MIN_ROOM_MM)
    start = max(z_range[0], content_start - room)
    if state.tissue_phantom is not None:
        start = min(start, content_start - room)
    return start, min(z_range[1], content_start + length + room)


def _lens_boxes(state: OpticalState) -> list[tuple[float, float, float]]:
    """Each element's (z start, z end, half height) in mm, a margin wide (an ideal lens has no
    thickness, but its arrows do), for keeping labels off the lenses."""
    boxes = []
    for element in state.elements:
        front_z, back_z = element.z, element.back_z
        if isinstance(element, PlacedLens):
            half_height = element.outside_semi_diameter_mm
            if element.is_objective:  # drawn from its front to its back aperture
                shape = objective_shape(element)
                front_z, back_z, half_height = shape.front_z, shape.back_z, shape.barrel_radius
        elif isinstance(element, PlacedAperture):
            half_height = aperture_radius_mm(element, 0.0) + 2.0
        else:
            continue
        boxes.append((front_z - LABEL_CLEARANCE_MM, back_z + LABEL_CLEARANCE_MM, half_height))
    return boxes


# The wavy engraving of a cube's cut metal (the window's, ``gui.lens_shapes``, scaled to mm).
WAVE_PITCH_MM = 1.0
WAVE_LENGTH_MM = 2.6
WAVE_HEIGHT_MM = 0.28
LABEL_CLEARANCE_MM = 1.5  # kept clear of the lenses, in z


def draw_phantom(axes, state: OpticalState, y_range: tuple[float, float]) -> None:
    """The tissue phantom's box behind the source plane, as a wash with its name.

    The name goes inside the box at the top if it fits there clear of the lenses; else above the
    box, centred on it or ending at its front; else it is left out (the Parts card and the
    phantom card say what it is). The axes' limits must be set first."""
    phantom = state.tissue_phantom
    if phantom is None:
        return
    top = state.source_z
    depth, half_width = phantom.box_mm[2], 0.5 * phantom.box_mm[1]
    half_width = min(half_width, y_range[1])
    axes.fill(
        [top - depth, top, top, top - depth],
        [-half_width, -half_width, half_width, half_width],
        facecolor=palette.TISSUE,
        alpha=0.35,
        edgecolor=palette.TISSUE,
        linewidth=1.0,
        zorder=1.2,
    )
    renderer = FigureCanvasAgg(axes.figure).get_renderer()  # to measure the text
    in_data = axes.transData.inverted()
    z_low, z_high = axes.get_xlim()
    lenses = _lens_boxes(state)
    # (x, y, horizontal alignment, vertical alignment)
    places = [
        (top - 0.5 * depth, half_width * 0.9, "center", "top"),
        (top - 0.5 * depth, half_width + 0.02 * y_range[1], "center", "bottom"),
        (top, half_width + 0.02 * y_range[1], "right", "bottom"),
    ]
    for place, (x, y, horizontal, vertical) in enumerate(places):
        label = axes.text(
            x, y, phantom.name, fontsize=8.0, ha=horizontal, va=vertical,
            color=palette.TISSUE, zorder=6,
        )  # fmt: skip
        (z_start, y_start), (z_end, y_end) = in_data.transform(
            label.get_window_extent(renderer).get_points()
        )
        clear_of_lenses = not any(
            start < z_end and z_start < end and y_start < height and y_end > -height
            for start, end, height in lenses
        )
        in_box = place > 0 or (z_start >= top - depth and z_end <= top)  # the first: in the box
        in_view = z_start >= z_low and z_end <= z_high and y_end <= y_range[1]
        if in_box and in_view and clear_of_lenses:
            return
        label.remove()


def draw_scattered_light(axes, paths: ScatteredPaths) -> None:
    """The phantom's scattered light as the window draws it (``gui.scattered_light``): a band
    holding ``paths.fraction`` of the photons still going at each place, and a few faint sample
    photons, under the fields' rays. Nothing for an unavailable result."""
    if paths.unavailable_reason or not paths.z_mm.size:
        return
    finite = np.isfinite(paths.radius_mm)
    z_mm, radius_mm = paths.z_mm[finite], paths.radius_mm[finite]
    colour = palette.SCATTERED_LIGHT
    axes.fill_between(
        z_mm,
        -radius_mm,
        radius_mm,
        facecolor=to_rgba(colour, palette.SCATTERED_ALPHA / 255),
        edgecolor="none",
        zorder=1.6,
    )
    edge = to_rgba(colour, palette.SCATTERED_EDGE_ALPHA / 255)
    for sign in (1.0, -1.0):
        axes.plot(z_mm, sign * radius_mm, color=edge, linewidth=1.0, zorder=1.6)
    sample = to_rgba(colour, palette.SCATTERED_SAMPLE_ALPHA / 255)
    for ray_z, ray_y in zip(paths.ray_z_mm.T, paths.ray_y_mm.T):
        axes.plot(ray_z, ray_y, color=sample, linewidth=1.0, zorder=1.7)


FIGURE_WIDTH_IN, FIGURE_HEIGHT_IN = 13.0, 4.4
MARGIN_LEFT, MARGIN_RIGHT = 0.05, 0.99  # of the width
MARGIN_BOTTOM_IN, MARGIN_TOP_IN = 0.62, 0.13
TRUE_SHAPE_AXES_HEIGHTS_IN = (2.6, 6.0)  # the least and most a diagram drawn to shape takes


def to_true_shape(
    z_range: tuple[float, float], y_range: tuple[float, float]
) -> tuple[tuple[float, float], tuple[float, float], float]:
    """Ranges and figure height (inches) that give z and y the same scale, so that a housing
    keeps its shape. A flat diagram gets more room in y; a tall one more length in z."""
    width_in = FIGURE_WIDTH_IN * (MARGIN_RIGHT - MARGIN_LEFT)
    length, height = z_range[1] - z_range[0], y_range[1] - y_range[0]
    low_in, high_in = TRUE_SHAPE_AXES_HEIGHTS_IN
    axes_in = min(max(height * width_in / length, low_in), high_in)
    length = max(length, height * width_in / axes_in)
    half = 0.5 * axes_in * length / width_in
    middle = 0.5 * (y_range[0] + y_range[1])
    return (
        (z_range[0], z_range[0] + length),
        (middle - half, middle + half),
        axes_in + MARGIN_BOTTOM_IN + MARGIN_TOP_IN,
    )


OPTICAL_AXIS_ID = "optical-axis"


def draw_ray_diagram(
    state: OpticalState,
    fast_trace: FastTrace,
    annotations: Annotations | None = None,
    ranges: tuple[tuple[float, float], tuple[float, float]] | None = None,
    scattered: ScatteredPaths | None = None,
    collimated: bool = False,
    section: str = Y_SECTION,
    size: tuple[float, float] | None = None,
    margins: dict[str, float] | None = None,
    stamps: bool = True,
) -> Figure:
    """The side view: lenses and apertures, every field's rays (in its colour) and the image
    plane. With ``annotations``, the teaching overlays on top, the fields' rays faded.
    ``ranges`` (z and y, mm) replaces the side view's own (``plot_geometry.axis_ranges``).
    ``scattered`` (a tissue phantom's light, ``core.scattered_paths``) is drawn under the rays.
    ``collimated``: the output is parallel, so the view stops behind the last lens (``fitted_z_range``).
    ``section``: the section drawn (``section_view``); the x-z one needs a trace with a fan along
    x. The teaching overlays are y-z only. A bench that scans: ``scan_figure``.
    ``size`` (inches) and ``margins`` (shares of it) replace the wide figure's (the comparison
    page); without ``stamps`` no black box has its name across it."""
    figure_height = FIGURE_HEIGHT_IN
    drawn = drawn_state(state, section)
    if ranges is None:
        z_range, y_range = axis_ranges(drawn, reach_y=reach_mm(drawn))
        z_range = fitted_z_range(drawn, z_range, collimated)
        if any(box_shell(lens) is not None for lens in state.lenses):
            z_range, y_range, figure_height = to_true_shape(z_range, y_range)
    else:
        z_range, y_range = ranges
    bottom_in, top_in = MARGIN_BOTTOM_IN, MARGIN_TOP_IN
    margins = margins or dict(
        left=MARGIN_LEFT,
        right=MARGIN_RIGHT,
        top=1.0 - top_in / figure_height,
        bottom=bottom_in / figure_height,
    )
    size = size or (FIGURE_WIDTH_IN, figure_height)
    figure, axes = new_axes(size, margins, "z (mm)", f"{section} (mm)")
    axes.set_xlim(*z_range)
    axes.set_ylim(*y_range)
    if scattered is not None:
        draw_scattered_light(axes, scattered)
    colours = field_colours(state)
    words = draw_bench(
        axes, state, fast_trace, colours, range(len(colours)), section, annotations, stamps
    )
    draw_mirror_tags(axes, state, section)
    clear_cube_words(axes, words, optical_axis_lines(axes))
    return figure


def draw_bench(
    axes,
    state: OpticalState,
    fast_trace: FastTrace,
    colours: Sequence[str],
    field_numbers: Iterable[int],
    section: str = Y_SECTION,
    annotations: Annotations | None = None,
    stamps: bool = True,
) -> list[Words]:
    """Everything of a side view but the mirrors' tags, on axes whose limits are set.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Where to draw.
    state : OpticalState
        The design, not turned for the section.
    fast_trace : FastTrace
        Its rays, with a fan along the section's axis.
    colours : sequence of str
        The colour of each field.
    field_numbers : iterable of int
        Each field's number in the design, which links its rays to the rest of a report.
    section : str
        The section drawn (``section_view``).
    annotations : Annotations, optional
        The teaching overlays (y-z section only).
    stamps : bool
        False to write no name across a black box.

    Returns
    -------
    list of Words
        A cube's shares, for ``clear_cube_words`` once the mirrors' tags are drawn.
    """
    field_paths = drawn_paths(drawn_light(state, fast_trace.paths, section), section)
    state = drawn_state(state, section)
    y_range = axes.get_ylim()
    draw_phantom(axes, state, y_range)
    axes.axhline(
        0, color=palette.AXIS_LINE, linewidth=0.9, linestyle="--", zorder=1, gid=OPTICAL_AXIS_ID
    )

    ray_alpha = 1.0 if annotations is None else palette.FADED_RAY_ALPHA
    for field_index, paths, field_colour in zip(field_numbers, field_paths, colours):
        for ray_z, ray_y in ray_polylines(paths):
            axes.plot(
                ray_z,
                ray_y,
                color=field_colour,
                linewidth=1.3,
                zorder=3,
                alpha=ray_alpha,
                gid=f"field-{field_index}",
            )
        axes.plot(  # a cross where a ray is stopped, as in the window
            *stopped_ends(paths.z, paths.y),
            linestyle="none",
            marker="x",
            markersize=4.0,
            color=field_colour,
            zorder=3,
            alpha=ray_alpha,
            gid=f"field-{field_index}",
        )
    cube_words = draw_cube_ways(axes, state, field_paths, ray_alpha, colours)
    if annotations is not None:
        draw_annotations(axes, state, annotations, y_range)
    for region in medium_regions(state):  # immersion media: a wash behind lenses and rays
        alpha = palette.MEDIUM_ALPHA / 255
        axes.fill(region.z, region.y, color=region.colour, alpha=alpha, linewidth=0, zorder=1.5)

    # Lenses: filled glass, with every surface outlined (``element_drawing.lens_outline``).
    for element_index, element in enumerate(state.elements):
        with linking.tagged(axes, f"element-{element_index}"):
            if isinstance(element, PlacedObstruction):
                draw_obstruction(axes, state, element)
                continue
            if isinstance(element, PlacedCubeSection):
                draw_cube_cut(axes, element)  # the whole cube's, on its front section (#450)
                continue
            draw_element(
                axes,
                element,
                fast_trace.aperture_open_diameters_mm.get(element_index, 0.0),
                hole_radius_mm(state, element) if isinstance(element, PlacedMirror) else 0.0,
                stamps,
            )

    stop = stop_index(state)
    if stop is not None:  # a tag above the aperture stop
        element = state.elements[stop]
        if isinstance(element, PlacedAperture):
            _inner, top_mm = aperture_blade_mm(
                aperture_radius_mm(element, fast_trace.aperture_open_diameters_mm[stop])
            )
        elif isinstance(element, PlacedMirror):  # a curved one (#373), whose own tag is on top
            top_mm = element.half_width_mm
        else:
            assert isinstance(element, PlacedLens)  # an obstruction is never the stop
            top_mm = element.outside_semi_diameter_mm
        below = isinstance(element, PlacedMirror)
        axes.text(
            0.5 * (element.z + element.back_z),
            max(-top_mm - 1.0, y_range[0] * 0.95)
            if below
            else min(top_mm + 1.0, y_range[1] * 0.95),
            "stop",
            color="white",
            fontsize=9.0,
            ha="center",
            va="top" if below else "bottom",
            zorder=6,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": palette.STOP, "edgecolor": "none"},
        )

    # Image plane: a green bar with a white-on-green caption over it.
    if image_shape(state).is_flat_in_side_view:
        axes.axvline(state.image_z, color=palette.IMAGE, linewidth=3, zorder=5)
    else:  # the surface, and a faint line at its vertex
        axes.axvline(state.image_z, color=palette.IMAGE, linewidth=1, linestyle=":", zorder=5)
        z, y = image_profile(state, image_half_height_mm(state))
        axes.plot(z, y, color=palette.IMAGE, linewidth=3, zorder=5)
    for bar_z, bar_y in zip(*(array.reshape(-1, 2) for array in image_aperture_marks(state))):
        axes.plot(bar_z, bar_y, color=palette.IMAGE, linewidth=5, solid_capstyle="butt", zorder=5)
    if state.detector is not None:  # a thicker bar as tall as its active area
        for housing_z, housing_y in housing_lines(state):  # a named one's, faintly
            axes.plot(housing_z, housing_y, color=palette.DETECTOR_HOUSING, linewidth=1.5, zorder=4)
        half_height = state.detector.half_height_mm
        axes.plot(
            *image_profile(state, half_height),
            color=palette.DETECTOR,
            linewidth=6,
            solid_capstyle="butt",
            zorder=5.5,
        )
    axes.text(
        state.image_z,
        y_range[1] * 0.95,
        "image",
        color="white",
        fontsize=9.5,
        ha="center",
        va="top",
        zorder=6,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": palette.IMAGE, "edgecolor": "none"},
    )
    return cube_words


def optical_axis_lines(axes) -> tuple:
    """The line of the optical axis, which a tag may cover."""
    return tuple(line for line in axes.lines if line.get_gid() == OPTICAL_AXIS_ID)


def draw_annotations(
    axes, state: OpticalState, annotations: Annotations, y_range: tuple[float, float]
) -> None:
    """The teaching overlays (``raycrafter.core.overlays``) on a side view's axes."""
    ray_colours = {"chief": palette.CHIEF_RAY, "marginal": palette.MARGINAL_RAY}
    for ray in annotations.rays:
        colour = ray_colours[ray.kind]
        axes.plot(ray.z, ray.y, color=colour, linewidth=2.0, zorder=7)
        for virtual_z, virtual_y in zip(ray.virtual_z, ray.virtual_y):
            axes.plot(virtual_z, virtual_y, color=colour, linewidth=1.3, linestyle="--", zorder=7)

    top = y_range[1]
    labels = overlay_plane_labels(annotations)
    for plane in annotations.planes:
        style = "--" if plane.virtual else "-"
        if plane.radius_mm is None:  # a principal plane: dotted across the lenses
            half = principal_plane_half_height_mm(state)
            axes.plot(
                [plane.z_mm] * 2, [-half, half], color=palette.CARDINAL, linestyle=":", lw=1.4
            )
            axes.text(
                plane.z_mm, half, plane.label, color=palette.CARDINAL, ha="center", va="bottom"
            )
            continue
        colour = palette.STOP if plane.kind == "stop" else palette.PUPIL
        for side in (1.0, -1.0):  # a short bar beyond each edge of the opening
            edge = side * plane.radius_mm
            axes.plot(
                [plane.z_mm] * 2,
                [edge, edge + side * 0.06 * top],
                color=colour,
                lw=3,
                linestyle=style,
                solid_capstyle="butt",
                zorder=8,
            )
        label = labels[plane.kind]
        if not label:
            continue  # named with another plane, or by the diagram's own "stop" tag
        # The entrance pupil is named above the axis, the exit pupil below it.
        side = -1.0 if plane.kind == "exit_pupil" else 1.0
        axes.text(
            plane.z_mm,
            side * min(plane.radius_mm + 0.08 * top, 0.9 * top),
            label,
            color=colour,
            ha="center",
            va="top" if side < 0 else "bottom",
            fontsize=8.5,
            zorder=8,
        )

    for point in annotations.points:
        axes.plot(point.z_mm, 0.0, marker="o", markersize=5, color=palette.CARDINAL, zorder=8)
        below = -0.06 * top if point.kind.startswith("focal") else -0.12 * top
        axes.text(point.z_mm, below, point.label, color=palette.CARDINAL, ha="center", va="top")

    heights = length_line_heights_mm(y_range, len(annotations.lengths))
    for length, height in zip(annotations.lengths, heights):
        axes.annotate(
            "",
            (length.end_z_mm, height),
            (length.start_z_mm, height),
            arrowprops={"arrowstyle": "<->", "color": palette.LENGTH, "lw": 1.0},
        )
        middle = 0.5 * (length.start_z_mm + length.end_z_mm)
        axes.text(
            middle,
            height,
            length.label,
            color=palette.LENGTH,
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
