"""The bench as an SVG drawing, to edit in a drawing program such as Affinity Designer.

It draws what the side view shows on the rail: the optical axis, media, a tissue phantom, every
field's rays, the elements and the planes. There is no text, background, grid,
axes or gap dimensions. It is drawn to scale, 1 SVG unit = 1 mm, with the path
straight past fold mirrors, from the side view's own geometry (``raycrafter.core.plot_geometry``).

Each thing is a named group, which a drawing program shows as a layer: one per field (holding
its rays), one per element (an assembly's elements inside one group) and one per plane. The
groups' names are layer names, not drawn text. Line widths follow the drawing's length, so that it looks like the
side view whatever the design's size.

It has no Qt code.
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import numpy as np

from raycrafter import palette
from raycrafter.core.analysis import FastTrace, trace_fast
from raycrafter.core.apertures import DEFAULT_OPEN_DIAMETER_MM
from raycrafter.core.back_aperture import has_no_size
from raycrafter.core.cage_cube_drawing import section_cut
from raycrafter.core.detector_parts import housing_lines
from raycrafter.core.element_drawing import (
    OPENING_LINE_WIDTH_PX,
    aperture_blade_mm,
    aperture_radius_mm,
    lens_outline,
    medium_regions,
    mirror_outline_mm,
    mirror_swing_outlines_mm,
    obstruction_lines_mm,
)
from raycrafter.core.evaluation_plane import evaluation_z
from raycrafter.core.field_colours import field_colours
from raycrafter.core.fold_mirrors import hole_radius_mm
from raycrafter.core.image_surface import (
    image_aperture_marks,
    image_half_height_mm,
    image_profile,
    image_shape,
)
from raycrafter.core.plot_geometry import (
    NO_SIZE_PLANE_HALF_HEIGHT_MM,
    field_position_text,
    ray_polylines,
    source_caption,
)
from raycrafter.core.scanned_light import drawn_light
from raycrafter.core.section_view import Y_SECTION
from raycrafter.core.state import (
    AXIS_START_Z,
    AnyElement,
    OpticalState,
    PlacedAperture,
    PlacedCubeSection,
    PlacedLens,
    PlacedMirror,
    PlacedObstruction,
)

SVG_SUFFIX = ".svg"

SVG_NAMESPACE = "http://www.w3.org/2000/svg"
# Both programs' own attribute for a layer's name, as an id cannot hold spaces or most symbols.
AFFINITY_NAMESPACE = "http://www.serif.com/"
INKSCAPE_NAMESPACE = "http://www.inkscape.org/namespaces/inkscape"

# Sizes below are in "screen pixels" of a side view this many pixels wide showing the drawing.
DRAWING_WIDTH_PX = 1300.0
MINIMUM_DRAWING_WIDTH_MM = 40.0
MARGIN_PX = 30.0  # round the drawing
MINIMUM_HALF_HEIGHT_MM = 10.0  # the planes reach at least this far either side of the axis
PLANE_ROOM = 1.15  # ... and this far beyond the tallest thing on the bench
GLASS_ALPHA = 0.27
THIN_LENS_ARROW_PX = 6.0  # half the size of an ideal lens's arrowheads


class _Drawing:
    """The SVG document being built. Coordinates are given as (z, y) in mm, y up.

    Parameters
    ----------
    unit : float
        The length (mm) of one "screen pixel", by which line widths are sized.
    """

    def __init__(self, unit: float) -> None:
        self.unit = unit
        self.root = ElementTree.Element("svg", {"xmlns": SVG_NAMESPACE})
        self.root.set("xmlns:serif", AFFINITY_NAMESPACE)
        self.root.set("xmlns:inkscape", INKSCAPE_NAMESPACE)
        self._ids: set[str] = set()
        self._points: list[tuple[float, float]] = []  # everything drawn, for the page's size

    def layer(self, name: str, parent: ElementTree.Element | None = None) -> ElementTree.Element:
        """A new group, shown as a layer called ``name``."""
        slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", name).strip("-.")
        if not slug or not slug[0].isalpha():
            slug = f"layer-{slug}"
        unique, number = slug, 2
        while unique in self._ids:
            unique, number = f"{slug}-{number}", number + 1
        self._ids.add(unique)
        attributes = {"id": unique, "serif:id": name, "inkscape:label": name}
        return ElementTree.SubElement(self.root if parent is None else parent, "g", attributes)

    def path(
        self,
        parent: ElementTree.Element,
        z: np.ndarray,
        y: np.ndarray,
        stroke: str = "none",
        width_px: float = 1.0,
        fill: str = "none",
        fill_alpha: float = 1.0,
        stroke_alpha: float = 1.0,
        dashed: bool = False,
    ) -> None:
        """A line through the points (z, y), or with ``fill`` a filled shape. A NaN point
        leaves a gap (a blocked ray stops there). Nothing is added with fewer than two points."""
        commands: list[str] = []
        pen_down = False
        for point_z, point_y in zip(np.ravel(z), np.ravel(y)):
            if not (math.isfinite(point_z) and math.isfinite(point_y)):
                pen_down = False
                continue
            commands.append(f"{'L' if pen_down else 'M'}{point_z:.4f} {0.0 - point_y:.4f}")
            self._points.append((float(point_z), float(point_y)))
            pen_down = True
        if sum(command.startswith("L") for command in commands) == 0:
            return

        attributes = {"d": " ".join(commands) + (" Z" if fill != "none" else ""), "fill": fill}
        if fill != "none" and fill_alpha < 1.0:
            attributes["fill-opacity"] = f"{fill_alpha:.3f}"
        if stroke != "none":
            attributes["stroke"] = stroke
            attributes["stroke-width"] = f"{width_px * self.unit:.4f}"
            attributes["stroke-linejoin"] = "round"
            if stroke_alpha < 1.0:
                attributes["stroke-opacity"] = f"{stroke_alpha:.3f}"
            if dashed:
                attributes["stroke-dasharray"] = f"{6 * self.unit:.4f} {4 * self.unit:.4f}"
        ElementTree.SubElement(parent, "path", attributes)

    def write(self, file_path: Path) -> None:
        """Size the page to what was drawn (in mm) and write the file."""
        margin = MARGIN_PX * self.unit
        z_values, y_values = zip(*self._points)
        left, top = min(z_values) - margin, -max(y_values) - margin
        width = max(z_values) - min(z_values) + 2 * margin
        height = max(y_values) - min(y_values) + 2 * margin
        self.root.set("width", f"{width:.3f}mm")
        self.root.set("height", f"{height:.3f}mm")
        self.root.set("viewBox", f"{left:.3f} {top:.3f} {width:.3f} {height:.3f}")
        ElementTree.indent(self.root)
        ElementTree.ElementTree(self.root).write(file_path, encoding="utf-8", xml_declaration=True)


def save_svg(state: OpticalState, file_path: str | Path) -> Path:
    """Write the bench as an SVG drawing and return the file's path.

    Parameters
    ----------
    state : OpticalState
        The bench.
    file_path : str or Path
        Where to write; ``SVG_SUFFIX`` is added if the name does not end in it.

    Raises
    ------
    OSError
        If the file cannot be written.
    """
    file_path = Path(file_path)
    if file_path.suffix.lower() != SVG_SUFFIX:
        file_path = file_path.with_name(file_path.name + SVG_SUFFIX)

    trace = trace_fast(state)
    z_start, z_end = _z_extent(state, trace)
    unit = max(z_end - z_start, MINIMUM_DRAWING_WIDTH_MM) / DRAWING_WIDTH_PX
    half_height = _half_height_mm(state, trace)
    drawing = _Drawing(unit)

    # Later layers lie on top of earlier ones.
    axis = drawing.layer("Optical axis")
    drawing.path(
        axis,
        np.array([z_start, z_end]),
        np.zeros(2),
        stroke=palette.AXIS_LINE,
        dashed=True,
    )
    _draw_media_and_phantom(drawing, state)
    _draw_rays(drawing, state, trace)
    _draw_elements(drawing, state, trace)
    _draw_planes(drawing, state, half_height)

    drawing.write(file_path)
    return file_path


def _z_extent(state: OpticalState, trace: FastTrace) -> tuple[float, float]:
    """The first and last z (mm) of anything on the bench, its rays included."""
    z_values = [state.source_z, state.image_z]
    z_values += [z for element in state.elements for z in (element.z, element.back_z)]
    for paths in trace.paths:
        finite = paths.z[np.isfinite(paths.z)]
        if finite.size:
            z_values += [float(finite.min()), float(finite.max())]
    return max(min(z_values), AXIS_START_Z), max(z_values)


def _half_height_mm(state: OpticalState, trace: FastTrace) -> float:
    """How far from the axis (mm) the lines of the planes reach."""
    heights = [MINIMUM_HALF_HEIGHT_MM]
    for index, element in enumerate(state.elements):
        if isinstance(element, PlacedLens):
            heights.append(element.outside_semi_diameter_mm)
        elif isinstance(element, PlacedMirror):
            heights.append(float(np.abs(mirror_outline_mm(element)[1]).max()))
        elif isinstance(element, PlacedObstruction):
            lines = obstruction_lines_mm(state, element)
            heights += [float(np.abs(line[1]).max()) for line in (lines.body, lines.vanes) if line]
        elif isinstance(element, PlacedCubeSection):
            cut = section_cut(element)
            heights += [float(np.abs(ring[:, 1]).max()) for ring in cut.rings] if cut else []
        elif not has_no_size(element):
            open_mm = trace.aperture_open_diameters_mm.get(index, DEFAULT_OPEN_DIAMETER_MM)
            heights.append(aperture_blade_mm(aperture_radius_mm(element, open_mm))[1])
    if state.detector is not None:
        heights.append(state.detector.half_height_mm)
        heights += [float(np.abs(y).max()) for _, y in housing_lines(state)]
    return PLANE_ROOM * max(heights)


def _draw_media_and_phantom(drawing: _Drawing, state: OpticalState) -> None:
    """The washes behind everything: media in the gaps, and a tissue phantom's box."""
    for region in medium_regions(state):
        drawing.path(
            drawing.layer(f"Medium: {region.medium}"),
            region.z,
            region.y,
            fill=region.colour,
            fill_alpha=palette.MEDIUM_ALPHA / 255,
        )
    phantom = state.tissue_phantom
    if phantom is not None:
        top, depth, half_width = state.source_z, phantom.box_mm[2], 0.5 * phantom.box_mm[1]
        layer = drawing.layer(f"Tissue phantom: {phantom.name}")
        drawing.path(
            layer,
            np.array([top - depth, top, top, top - depth]),
            np.array([-half_width, -half_width, half_width, half_width]),
            stroke=palette.TISSUE,
            fill=palette.TISSUE,
            fill_alpha=0.35,
        )


def _draw_rays(drawing: _Drawing, state: OpticalState, trace: FastTrace) -> None:
    """A group per field, holding its rays."""
    if not state.fields:
        return
    rays = drawing.layer("Fields")
    paths_drawn = drawn_light(state, trace.paths, Y_SECTION)
    fields = zip(state.fields, paths_drawn, field_colours(state))
    for number, (light, paths, colour) in enumerate(fields, start=1):
        name = f"Field {number}: {field_position_text(light)}, {light.wavelength_nm:g} nm"
        layer = drawing.layer(name, rays)
        for ray_z, ray_y in ray_polylines(paths):
            drawing.path(layer, ray_z, ray_y, stroke=colour, width_px=1.3)


def _draw_elements(drawing: _Drawing, state: OpticalState, trace: FastTrace) -> None:
    """A group per element, those of an assembly inside the assembly's group."""
    if not state.elements:
        return
    elements = drawing.layer("Elements")
    assembly_layers: dict[int, ElementTree.Element] = {}
    for index, element in enumerate(state.elements):
        parent = elements
        if element.assembly_id is not None:
            if element.assembly_id not in assembly_layers:
                name = state.assembly_names.get(element.assembly_id, "Assembly")
                assembly_layers[element.assembly_id] = drawing.layer(name, elements)
            parent = assembly_layers[element.assembly_id]
        layer = drawing.layer(element.name, parent)
        if isinstance(element, PlacedCubeSection):
            _draw_cube_cut(drawing, layer, element)
            continue
        if isinstance(element, PlacedObstruction):
            _draw_obstruction(drawing, layer, state, element)
            continue
        open_mm = trace.aperture_open_diameters_mm.get(index, DEFAULT_OPEN_DIAMETER_MM)
        hole_mm = hole_radius_mm(state, element) if isinstance(element, PlacedMirror) else 0.0
        _draw_element(drawing, layer, element, open_mm, hole_mm)


def _draw_obstruction(
    drawing: _Drawing, layer: ElementTree.Element, state: OpticalState, element: PlacedObstruction
) -> None:
    """An obstruction (#374): its vanes thin, its body thick over them."""
    colour = palette.ASSEMBLY if element.assembly_id is not None else palette.OBSTRUCTION
    lines = obstruction_lines_mm(state, element)
    if lines.vanes is not None:
        drawing.path(layer, *lines.vanes, stroke=colour, width_px=1.2)
    if lines.body is not None:
        drawing.path(layer, *lines.body, stroke=colour, width_px=4.0)


def _draw_cube_cut(
    drawing: _Drawing, layer: ElementTree.Element, section: PlacedCubeSection
) -> None:
    """A cage cube cut through the middle (#450): brass pieces with an ink outline, drawn on
    the cube's front section only (``section_cut``). Plain brass, without the side view's
    engraving, so that the file stays easy to edit."""
    cut = section_cut(section)
    if cut is None:
        return
    footprint = cut.footprint()  # the cube's base, a light fill under the metal
    drawing.path(
        layer,
        footprint[:, 0],
        footprint[:, 1],
        stroke=palette.CUBE_FOOTPRINT,
        width_px=0.8,
        fill=palette.CUBE_FOOTPRINT,
        fill_alpha=palette.CUBE_FOOTPRINT_FILL_ALPHA,
    )
    for ring in cut.rings:
        drawing.path(layer, ring[:, 0], ring[:, 1], fill=palette.TOOL_BRASS)
    for edge in cut.edges:
        drawing.path(layer, edge[:, 0], edge[:, 1], stroke=palette.TOOL_INK, width_px=0.8)


def _draw_element(
    drawing: _Drawing,
    layer: ElementTree.Element,
    element: AnyElement,
    open_diameter_mm: float,
    hole_mm: float = 0.0,
) -> None:
    """One lens, aperture or mirror."""
    assert not isinstance(element, PlacedObstruction)  # ``_draw_obstruction``
    if isinstance(element, PlacedMirror):
        colour = palette.ASSEMBLY if element.assembly_id is not None else palette.FOLD_MIRROR
        outline_z, outline_y = mirror_outline_mm(element, hole_mm)
        drawing.path(layer, outline_z, outline_y, stroke=colour, width_px=2.4)
        for swing_z, swing_y in mirror_swing_outlines_mm(element):  # a scanning mirror's swing
            drawing.path(
                layer,
                swing_z,
                swing_y,
                stroke=colour,
                width_px=1.4,
                stroke_alpha=palette.FAINT_MIRROR_ALPHA,
            )
        return

    if isinstance(element, PlacedAperture):
        if has_no_size(element):
            reach = NO_SIZE_PLANE_HALF_HEIGHT_MM
            drawing.path(
                layer,
                np.full(2, element.z),
                np.array([-reach, reach]),
                stroke=palette.BACK_APERTURE,
                width_px=1.8,
                dashed=True,
            )
            return
        colour = palette.APERTURE_OPEN if element.is_open else palette.APERTURE
        inner_mm, outer_mm = aperture_blade_mm(aperture_radius_mm(element, open_diameter_mm))
        for side in (1.0, -1.0):
            drawing.path(
                layer,
                np.full(2, element.z),
                np.array([side * inner_mm, side * outer_mm]),
                stroke=colour,
                width_px=3.0,
            )
        return

    assert isinstance(element, PlacedLens)
    colour = palette.ASSEMBLY if element.assembly_id is not None else palette.LENS
    if element.is_ideal_thin_lens:
        _draw_thin_lens(drawing, layer, element, colour)
        return
    shapes = lens_outline(element, point_count=80)
    for body_z, body_y in shapes.bodies:
        drawing.path(layer, body_z, body_y, fill=colour, fill_alpha=GLASS_ALPHA)
    for line_z, line_y in shapes.lines:
        drawing.path(layer, line_z, line_y, stroke=colour, width_px=1.8)
    for line_z, line_y in shapes.blades:  # an objective's back aperture, a stop of its own
        drawing.path(layer, line_z, line_y, stroke=colour, width_px=OPENING_LINE_WIDTH_PX)
    for line_z, line_y in shapes.faint_lines:  # a tilted plate's far rims (#425)
        drawing.path(
            layer, line_z, line_y, stroke=colour, width_px=1.0, stroke_alpha=0.45, dashed=True
        )


def _draw_thin_lens(
    drawing: _Drawing, layer: ElementTree.Element, lens: PlacedLens, colour: str
) -> None:
    """A line with an arrowhead at each end, outwards for a positive lens, else inwards. The
    arrowheads are shapes: drawing programs do not all keep SVG's line markers."""
    half_height = lens.semi_aperture
    drawing.path(
        layer,
        np.full(2, lens.z),
        np.array([-half_height, half_height]),
        stroke=colour,
        width_px=2.2,
    )
    size = THIN_LENS_ARROW_PX * drawing.unit
    for side in (1.0, -1.0):
        direction = -side if lens.is_negative else side
        tip = side * half_height + direction * size
        base = side * half_height - direction * size
        drawing.path(
            layer,
            np.array([lens.z - size, lens.z, lens.z + size]),
            np.array([base, tip, base]),
            fill=palette.PARAXIAL_ARROW,
        )


def _draw_planes(drawing: _Drawing, state: OpticalState, half_height: float) -> None:
    """The source plane, a separate evaluation plane, the image and the detector."""

    def plane(name: str, z_mm: float, colour: str) -> ElementTree.Element:
        layer = drawing.layer(name)
        drawing.path(
            layer,
            np.full(2, z_mm),
            np.array([-half_height, half_height]),
            stroke=colour,
            width_px=2.0,
            dashed=True,
        )
        return layer

    if (
        state.focusing_elements
    ):  # with none there is no gap to the source plane, and the window hides it
        plane(f"Plane: {source_caption(state)}", state.source_z, palette.SOURCE)
    separate_z = evaluation_z(state)
    if separate_z is not None:
        plane("Plane: evaluation", separate_z, palette.EVALUATION_PLANE)

    if image_shape(state).is_flat_in_side_view:
        image = plane("Plane: image", state.image_z, palette.IMAGE)
    else:  # a curved image: its surface
        image = drawing.layer("Plane: image")
        z, y = image_profile(state, image_half_height_mm(state))
        drawing.path(image, z, y, stroke=palette.IMAGE, width_px=3.0)
    for bar_z, bar_y in zip(*(array.reshape(-1, 2) for array in image_aperture_marks(state))):
        drawing.path(image, bar_z, bar_y, stroke=palette.IMAGE, width_px=5.0)

    if state.detector is not None:
        if housing := housing_lines(state):
            layer = drawing.layer("Detector housing")
            for housing_z, housing_y in housing:
                drawing.path(
                    layer, housing_z, housing_y, stroke=palette.DETECTOR_HOUSING, width_px=1.5
                )
        detector_z, detector_y = image_profile(state, state.detector.half_height_mm)
        drawing.path(
            drawing.layer("Detector"),
            detector_z,
            detector_y,
            stroke=palette.DETECTOR,
            width_px=6.0,
        )
