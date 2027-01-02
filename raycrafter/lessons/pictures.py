"""The pictures of a lesson page, drawn from the designs its steps build (#93, #98, #99).

A lesson asks for a picture as ``![caption](step:N/KIND)``, or for several steps' pictures to
be compared as ``![caption](step:1,2/KIND)``. Compared pictures share their axis ranges, so
that sizes can be judged by eye; wide ones (the ray diagram, the rays through focus) are
stacked, the others stand side by side.

KIND is one of the report's plots (``figures.PLOT_KINDS``) or one made for lessons:

- ``spots``: each field angle's spot in its own panel, where the fields that differ only in
  wavelength are drawn together, with the Airy disk dashed;
- ``ray_fans``: each field angle's transverse ray errors in its own panel;
- ``image_plane``: the image plane face-on, with where each beam lands on it, and the
  detector if there is one.

Compared ``spots`` and ``ray_fans`` are one figure, a row for each step, and each column (field
angle) keeps one scale all the way down. It has no Qt code.
"""

from __future__ import annotations

import html
from dataclasses import replace

import numpy as np
from matplotlib.figure import Figure

from raycrafter import palette
from raycrafter.core import analysis
from raycrafter.core.field_colours import field_colours
from raycrafter.core.focal_rays import compute_focal_rays, focus_groups
from raycrafter.core.overlays import compute_annotations
from raycrafter.core.plot_geometry import detector_outline
from raycrafter.core.spots import airy_radius
from raycrafter.core.state import ObjectPoint, OpticalState
from raycrafter.report import figures, ray_diagram_figures
from raycrafter.report.comparison import share_axis_limits

SPOTS, RAY_FANS, IMAGE_PLANE = "spots", "ray_fans", "image_plane"
GRID_KINDS = (SPOTS, RAY_FANS)  # one figure, a row for each step and a column for each field
PICTURE_KINDS = (*figures.PLOT_KINDS, SPOTS, RAY_FANS, IMAGE_PLANE)
WIDE_KINDS = ("ray_diagram", "teaching", "focal_rays")  # compared one above the other

# Smaller than the report's figures, so that their text stays readable at a page's width.
DIAGRAM_SIZE = (9.0, 3.4)  # inches: the ray diagram and the rays through focus
PANEL_SIZE_INCHES = 2.7  # each panel of a grid
FACE_ON_SIZE = (4.6, 3.8)  # a plot that stands beside others
GRID_PX_PER_INCH = 105  # the widest a grid is shown
IMAGE_PLANE_SIZE = (4.2, 4.2)


def picture_html(
    designs: list[OpticalState], titles: list[str], kind: str, caption: str = ""
) -> str:
    """One picture of one or several designs, as an HTML figure with its caption.

    Parameters
    ----------
    designs : list of OpticalState
        The design, or the designs to compare.
    titles : list of str
        What each is called; shown only when they are compared.
    kind : str
        One of PICTURE_KINDS.
    caption : str
        Shown under the picture.

    Raises
    ------
    ValueError
        If ``kind`` is not one of PICTURE_KINDS.
    """
    if kind not in PICTURE_KINDS:
        raise ValueError(f"Unknown picture {kind!r}; choose one of: {', '.join(PICTURE_KINDS)}")
    comparing = len(designs) > 1
    if kind in GRID_KINDS:
        figure = _draw_grid(designs, titles if comparing else [""], kind)
        # A grid of few columns is not stretched across the page, which would enlarge its text.
        width_px = round(figure.get_size_inches()[0] * GRID_PX_PER_INCH)
        parts = [
            f'<div style="max-width: {width_px}px">{figures.figure_to_inline_svg(figure, crop=False)}</div>'
        ]
        layout = "table"
    else:
        drawn = _drawn_alike(designs, kind)
        parts = []
        for figure, title in zip(drawn, titles):
            label = f'<span class="of">{html.escape(title)}</span>' if comparing else ""
            parts.append(f"<div>{label}{figures.figure_to_inline_svg(figure, crop=False)}</div>")
        layout = "stacked" if kind in WIDE_KINDS else "face-on"
    caption_html = f"<figcaption>{html.escape(caption)}</figcaption>" if caption else ""
    many = " compared" if comparing else ""
    return (
        f'<figure class="picture {layout}{many}"><div class="plots">{"".join(parts)}</div>'
        f"{caption_html}</figure>"
    )


def step_diagram_html(state: OpticalState, overlays: tuple[str, ...] = ()) -> str:
    """A step's design as a ray diagram, with its teaching overlays if it has any."""
    figure = _ray_diagram(state, overlays)
    return (
        '<figure class="picture stacked"><div class="plots"><div>'
        f"{figures.figure_to_inline_svg(figure, crop=False)}</div></div></figure>"
    )


# --------------------------------------------------------------------- one figure per design


def _drawn_alike(designs: list[OpticalState], kind: str) -> list[Figure]:
    """Each design's figure of this kind, all with the same axis ranges."""
    if kind == "focal_rays":
        return _focal_ray_figures(designs)
    if kind == IMAGE_PLANE:
        half_width_mm = max(_image_plane_half_width_mm(state) for state in designs)
        return [_image_plane_figure(state, half_width_mm) for state in designs]
    if kind == "ray_diagram":
        drawn = [_ray_diagram(state) for state in designs]
    else:
        drawn = [figures.draw_named_plot(state, kind) for state in designs]
        for figure in drawn:
            if kind == "teaching":
                figure.set_size_inches(*DIAGRAM_SIZE)
            elif figure.get_size_inches()[0] > FACE_ON_SIZE[0]:
                figure.set_size_inches(*FACE_ON_SIZE)
                figure.subplots_adjust(left=0.15, bottom=0.15)
    share_axis_limits(drawn)
    return drawn


def _ray_diagram(state: OpticalState, overlays: tuple[str, ...] = ()) -> Figure:
    """The ray diagram cropped to the design, so that it fills the picture."""
    fast_trace = analysis.trace_fast(state)
    annotations = compute_annotations(state).only(overlays) if overlays else None
    ranges = diagram_ranges(state, fast_trace)
    figure = ray_diagram_figures.draw_ray_diagram(state, fast_trace, annotations, ranges)
    figure.set_size_inches(*DIAGRAM_SIZE)
    figure.subplots_adjust(left=0.07, right=0.98, top=0.97, bottom=0.15)
    return figure


def diagram_ranges(
    state: OpticalState, fast_trace: analysis.FastTrace
) -> tuple[tuple[float, float], tuple[float, float]]:
    """The z and y ranges (mm) of a lesson's ray diagram: from a little in front of the
    first element (or the source plane, if that is further forward) to a little behind the
    image plane, and just taller than what is there."""
    first_z = state.elements[0].z if state.elements else 0.0
    length_mm = state.image_z - first_z
    lead_mm = max(30.0, 0.25 * length_mm)
    # The source plane (a scanner or an object, say) is always in view.
    start_z = min(first_z - lead_mm, state.source_z - 10.0)
    z_range = (max(0.0, start_z), state.image_z + 0.06 * length_mm + 5.0)

    heights = [8.0]
    heights += [lens.outside_semi_diameter_mm for lens in state.lenses]
    if state.detector is not None:
        heights.append(state.detector.half_height_mm)
    for paths in fast_trace.paths:
        shown = paths.y[(paths.z >= z_range[0]) & np.isfinite(paths.y)]
        if shown.size:
            heights.append(float(np.abs(shown).max()))
    half_height = 1.2 * max(heights)
    return z_range, (-half_height, half_height)


def _focal_ray_figures(designs: list[OpticalState]) -> list[Figure]:
    """The rays through focus of each design's selected field over one common distance."""
    results = [compute_focal_rays(state) for state in designs]
    shown = [result for result in results if result.wavelengths]
    start = min((result.z_range_mm[0] for result in shown), default=0.0)
    end = max((result.z_range_mm[1] for result in shown), default=0.0)
    drawn = []
    for result in results:
        if result.wavelengths:  # the rays are straight, so they are carried to the new ends
            old_start, old_end = result.z_range_mm
            extended = []
            for rays in result.wavelengths:
                slope = (rays.end_y_um - rays.start_y_um) / (old_end - old_start)
                extended.append(
                    replace(
                        rays,
                        start_y_um=rays.start_y_um + slope * (start - old_start),
                        end_y_um=rays.end_y_um + slope * (end - old_end),
                    )
                )
            result = replace(result, z_range_mm=(start, end), wavelengths=extended)
        figure = figures.draw_focal_rays(result, "")
        figure.set_size_inches(*DIAGRAM_SIZE)
        figure.subplots_adjust(left=0.09, right=0.98, top=0.88, bottom=0.16)
        if result.wavelengths:  # above the plot, so that it hides no rays
            figure.axes[0].legend(
                loc="lower center",
                bbox_to_anchor=(0.5, 1.0),
                ncols=len(result.wavelengths),
                frameon=False,
                fontsize=9,
                labelcolor=palette.TEXT,
            )
        drawn.append(figure)
    share_axis_limits(drawn)
    return drawn


def _image_plane_half_width_mm(state: OpticalState) -> float:
    """Half the width of the square view of the image plane: room for the detector, if
    there is one, and for every beam."""
    fast_trace = analysis.trace_fast(state)
    reach = [1.0]
    reach += [float(np.nanmax(np.abs(point))) for point in fast_trace.chief_ray_image_points]
    if state.detector is not None:
        reach += [state.detector.half_width_mm, state.detector.half_height_mm]
    return 1.25 * max(reach)


def _image_plane_figure(state: OpticalState, half_width_mm: float) -> Figure:
    """The image plane face-on: the detector's outline, and each beam's light where it lands,
    ringed and labelled with the height of its centre."""
    fast_trace = analysis.trace_fast(state)
    figure, axes = figures.new_axes(
        IMAGE_PLANE_SIZE, dict(left=0.15, right=0.97, top=0.97, bottom=0.13), "x (mm)", "y (mm)"
    )
    axes.set_aspect("equal", adjustable="box")
    if state.detector is not None:
        outline_x, outline_y = detector_outline(state.detector)
        axes.fill(outline_x, outline_y, color=palette.DETECTOR, alpha=0.08, linewidth=0)
        axes.plot(outline_x, outline_y, color=palette.DETECTOR, linewidth=1.8, label="detector")
        axes.legend(frameon=False, fontsize=9, labelcolor=palette.TEXT, loc="upper left")
    colours = field_colours(state)
    for group in focus_groups(state):
        number = group[0]
        x, y = fast_trace.chief_ray_image_points[number]
        spot = fast_trace.spots[number]
        axes.scatter(
            spot.drawn_position_x, spot.drawn_position_y, s=5, color=colours[number], linewidths=0
        )
        axes.plot(
            x,
            y,
            marker="o",
            markersize=11,
            markerfacecolor="none",
            markeredgewidth=1.5,
            color=colours[number],
        )
        axes.annotate(
            f"{_field_name(state, number)}: {np.hypot(x, y):.2f} mm",
            (x, y),
            xytext=(10, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=palette.TEXT,
        )
    axes.set_xlim(-half_width_mm, half_width_mm)
    axes.set_ylim(-half_width_mm, half_width_mm)
    return figure


def _field_name(state: OpticalState, number: int) -> str:
    """A field's angle, e.g. "5°", or an object point's height."""
    light = state.fields[number]
    if isinstance(light, ObjectPoint):
        return f"{np.hypot(light.height_x_mm, light.height_y_mm):g} mm"
    return f"{light.angle_deg:g}°"


# --------------------------------------------------------- grids: designs by field angles


def _draw_grid(designs: list[OpticalState], row_titles: list[str], kind: str) -> Figure:
    """``spots`` or ``ray_fans``: a row for each design, a column for each field angle.

    With one design every panel has the same scale, which shows how the errors grow off the
    axis. With several, each column has its own, which shows how the designs differ.
    """
    groups = [focus_groups(state) for state in designs]
    columns = max(len(each) for each in groups)
    figure = Figure(
        figsize=(PANEL_SIZE_INCHES * columns + 0.7, PANEL_SIZE_INCHES * len(designs) + 0.3),
        layout="constrained",
    )
    grid = figure.subplots(len(designs), columns, squeeze=False)
    draw_panel = _spot_panel if kind == SPOTS else _ray_fan_panel
    reach = np.zeros((len(designs), columns))
    for row, (state, state_groups) in enumerate(zip(designs, groups)):
        fast_trace = analysis.trace_fast(state)
        for column in range(columns):
            axes = grid[row, column]
            if column >= len(state_groups):
                axes.set_axis_off()
                continue
            figures.style_axes(axes)
            reach[row, column] = draw_panel(axes, state, fast_trace, state_groups[column])
            if row == 0:
                name = _field_name(state, state_groups[column][0])
                axes.set_title(name, fontsize=11, color=palette.TEXT)
        label = "y (µm)" if kind == SPOTS else "ray error (µm)"
        title = f"{row_titles[row]}\n{label}" if row_titles[row] else label
        grid[row, 0].set_ylabel(title, fontsize=9, color=palette.TEXT)

    limits = (
        np.full(reach.shape, reach.max())
        if len(designs) == 1
        else np.tile(reach.max(axis=0), (len(designs), 1))
    )
    for (row, column), limit in np.ndenumerate(limits):
        limit = 1.15 * limit or 1.0
        grid[row, column].set_ylim(-limit, limit)
        if kind == SPOTS:
            grid[row, column].set_xlim(-limit, limit)
    return figure


def _spot_panel(axes, state: OpticalState, fast_trace: analysis.FastTrace, group: tuple) -> float:
    """One field angle's spot in every wavelength, about the centroid of the main one, with
    its RMS radius written under it. Returns how far (µm) from the middle it reaches."""
    main = state.selected_field_index if state.selected_field_index in group else group[0]
    centre = fast_trace.spots[main]
    centre_x, centre_y = np.mean(centre.drawn_position_x), np.mean(centre.drawn_position_y)
    colours = field_colours(state)
    reach_um = 0.0
    for number in sorted(group, key=lambda each: each == main):  # the main one on top
        spot = fast_trace.spots[number]
        x_um = (spot.drawn_position_x - centre_x) * 1000.0
        y_um = (spot.drawn_position_y - centre_y) * 1000.0
        axes.scatter(x_um, y_um, s=5, color=colours[number], linewidths=0)
        reach_um = max(reach_um, float(np.max(np.abs([x_um, y_um]), initial=0.0)))
    airy = airy_radius(centre)
    if airy is not None:
        angles = np.linspace(0.0, 2.0 * np.pi, 120)
        radius_um = airy * 1000.0
        axes.plot(
            radius_um * np.cos(angles),
            radius_um * np.sin(angles),
            color=palette.AIRY,
            linewidth=1.1,
            linestyle="--",
        )
        reach_um = max(reach_um, radius_um)
    axes.set_aspect("equal", adjustable="box")
    axes.set_xlabel(f"RMS {centre.rms_radius * 1000.0:.1f} µm", fontsize=9.5, color=palette.TEXT)
    return reach_um


def _ray_fan_panel(
    axes, state: OpticalState, fast_trace: analysis.FastTrace, group: tuple
) -> float:
    """One field angle's tangential and sagittal ray errors against the place in the beam,
    for the main wavelength. Returns the largest error (µm)."""
    main = state.selected_field_index if state.selected_field_index in group else group[0]
    fan = analysis.compute_ray_fan(replace(state, selected_field_index=main))
    tangential_um = fan.tangential_error * 1000.0
    sagittal_um = fan.sagittal_error * 1000.0
    axes.axhline(0, color=palette.FAINT, linewidth=1)
    axes.plot(fan.pupil, tangential_um, color=palette.TANGENTIAL, linewidth=1.8, label="y")
    axes.plot(
        fan.pupil if fan.sagittal_pupil is None else fan.sagittal_pupil,
        sagittal_um,
        color=palette.SAGITTAL,
        linewidth=1.8,
        linestyle="--",
        label="x",
    )
    axes.set_xlim(-1.02, 1.02)
    axes.set_xlabel("place in the beam", fontsize=9.5, color=palette.TEXT)
    axes.legend(frameon=False, fontsize=8, labelcolor=palette.TEXT, loc="upper right")
    return float(np.nanmax(np.abs([tangential_um, sagittal_um]), initial=0.0))
