"""The footprint diagram (#238): where every field's rays cross one chosen surface.

This is Zemax's Footprint Diagram. For one surface of the design, picked by the user from
``footprint_surfaces`` (every element, each surface of a lens, and the image plane), it gives
each field's rays at their true positions on that surface, the surface's clear aperture, and
the numbers Zemax prints with the plot: ray x and y extremes, the largest radius, the aperture
diameter. Every ray that reaches the surface counts, including those the surface then cuts off
(``FieldFootprint.inside`` says which are within the clear aperture).

The trace is that of the back aperture (``field_sweep.trace_to_surface``): rays spread evenly
over each beam's area, and a ring round its rim, so that the extremes are the beam's edge. The
back aperture is this diagram on one surface, plus a scan of the selected field; the diagram
is for any surface, but has no scan.

As Zemax does, the plot draws only the rim rays of each field (its "Ray Density" rays round the
pupil's perimeter), so each field is an outline of its beam on the surface; ``rays_drawn`` with
``fill_beams=True`` adds the rays over the area. The numbers (extremes, largest radius, the
share inside) use every ray traced, drawn or not.

By default each field is traced at its own wavelength. ``wavelengths_nm`` traces every chosen
field at each wavelength given instead.

It has no Qt code.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Sequence

import numpy as np

from raycrafter.core.back_aperture import (
    back_aperture_index,
    clear_radius_mm,
    clear_rectangle_half_sides_mm,
    inside_opening,
)
from raycrafter.core.field_names import field_name
from raycrafter.core.field_sweep import (
    BACK_APERTURE_RAYS,
    PlaneFootprint,
    is_objective_to_sample,
    trace_to_surface,
)
from raycrafter.core.light_guide import point_place
from raycrafter.core.plot_geometry import detector_fraction_text, position_text
from raycrafter.core.state import (
    AnyField,
    ElementRef,
    OpticalState,
    PlacedCubeSection,
    PlacedLens,
    is_fold_mirror,
)
from raycrafter.core.stop import stop_index, stop_surface_number, stop_z_mm

IMAGE_PLANE = "image"  # what the ``element`` argument is, to look at the image plane
IMAGE_PLANE_LABEL = "Image plane"
NO_LIGHT_REASON = "No light reaches {}"
VIEW_MARGIN = 1.15  # of the farthest ray or the aperture, the plot reaches this far
# Rays over each field's pupil: three times the back aperture's, so the footprints read as
# filled areas (Rob, 261209)
FOOTPRINT_RAYS = 3 * BACK_APERTURE_RAYS
# For ``footprint_magnification``, as shares of the plot's half width: footprints this close are
# in one place; only footprints of a smaller radius than this are magnified; and they are drawn
# with a radius of no more than this, nor this share of the gap between places
SAME_PLACE_SHARE = 0.05
TINY_SHARE = 0.04
MAGNIFIED_SHARE_OF_VIEW = 0.12
MAGNIFIED_SHARE_OF_GAP = 0.35
MAGNIFICATIONS = (5, 10, 20, 50, 100, 200, 500, 1000)


@dataclass(frozen=True)
class FootprintSurface:
    """One surface the diagram can look at."""

    label: str  # for a list: "ACT508-200-A (back)", "Aperture Ø5 mm [stop]", "Image plane"
    element_index: int | None  # None: the image plane
    surface_number: int  # of the element, from its front (0)

    @property
    def is_image_plane(self) -> bool:
        """True for the image plane."""
        return self.element_index is None


@dataclass
class FieldFootprint:
    """One field's rays on the surface, at one wavelength; positions in mm from the axis."""

    field_index: int
    wavelength_nm: float
    x: np.ndarray  # every ray that reaches the surface: those over the pupil's area, then its rim
    # (``on_rim`` says which; the plot draws only the rim unless asked to fill the beams)
    y: np.ndarray
    inside: np.ndarray  # True for each ray within the clear aperture (all, if it has none)
    on_rim: np.ndarray  # True for each ray round the pupil's rim (False: over its area)
    chief_ray_point: tuple[float, float]  # NaN if the chief ray is lost earlier
    fraction_inside: float  # of the light launched (brightness-weighted, as the back aperture)
    plane: PlaneFootprint = field(repr=False)  # the back aperture's own record of these rays

    @property
    def ray_count(self) -> int:
        """How many rays reach the surface."""
        return int(self.x.size)

    @property
    def x_range_mm(self) -> tuple[float, float]:
        """The least and greatest x of its rays."""
        return _range(self.x)

    @property
    def y_range_mm(self) -> tuple[float, float]:
        """The least and greatest y of its rays."""
        return _range(self.y)


@dataclass
class FootprintDiagramResult:
    """The footprint diagram of one surface; with no light, ``unavailable_reason`` says why."""

    surface: FootprintSurface
    z_mm: float  # of the surface's vertex
    radius_mm: float | None  # its clear radius; None where it has none (an open aperture)
    footprints: list[FieldFootprint]  # one for each field (and wavelength) chosen
    unaimable_fields: list[int] = field(default_factory=list)  # that could not fill the stop
    unavailable_reason: str = ""
    # A rectangular lens's opening (#365), half its sides along x and y: the clear opening in
    # place of ``radius_mm`` (``back_aperture.clear_rectangle_half_sides_mm``).
    rectangle_half_sides_mm: tuple[float, float] | None = None

    @property
    def label(self) -> str:
        """The surface's name."""
        return self.surface.label

    @property
    def aperture_diameter_mm(self) -> float | None:
        """The clear aperture's diameter (mm); None where there is none."""
        return None if self.radius_mm is None else 2.0 * self.radius_mm

    @property
    def wavelengths_nm(self) -> list[float]:
        """The wavelengths traced, shortest first."""
        return sorted({each.wavelength_nm for each in self.footprints})

    @property
    def has_beam_without_rim(self) -> bool:
        """True if a beam reaches the surface with its whole rim cut off on the way (a Gaussian one
        that overfills an objective): a plot of the rims alone would leave it out, so all the beams
        are then drawn filled."""
        return any(not each.on_rim.any() for each in self.footprints)

    def _all(self, positions: str) -> np.ndarray:
        arrays = [getattr(each, positions) for each in self.footprints]
        return np.concatenate(arrays) if arrays else np.empty(0)

    @property
    def ray_x_range_mm(self) -> tuple[float, float]:
        """The least and greatest x of all the rays (Zemax's Ray X Min and Max); NaN if none."""
        return _range(self._all("x"))

    @property
    def ray_y_range_mm(self) -> tuple[float, float]:
        """The least and greatest y of all the rays (Zemax's Ray Y Min and Max); NaN if none."""
        return _range(self._all("y"))

    @property
    def max_radius_mm(self) -> float:
        """The greatest distance from the axis of any ray (Zemax's Max Radius); NaN if none."""
        x, y = self._all("x"), self._all("y")
        return float(np.hypot(x, y).max()) if x.size else float("nan")

    @property
    def fraction_inside(self) -> float:
        """The share of the light inside the clear aperture, the same for every field and
        wavelength; 1 where there is no aperture. NaN if no light reaches the surface."""
        if not self.footprints:
            return float("nan")
        return float(np.mean([each.fraction_inside for each in self.footprints]))


def rays_drawn(
    footprint: FieldFootprint, fill_beams: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The x, y and ``inside`` of the rays a plot draws for one field: those round the rim of
    its beam (Zemax's footprint), or with ``fill_beams`` every ray, over the area too."""
    shown = np.ones(footprint.x.size, dtype=bool) if fill_beams else footprint.on_rim
    return footprint.x[shown], footprint.y[shown], footprint.inside[shown]


def _range(values: np.ndarray) -> tuple[float, float]:
    if values.size == 0:
        return float("nan"), float("nan")
    return float(values.min()), float(values.max())


def _surface_label(lens: PlacedLens, surface_number: int) -> str:
    """What one surface of a lens is called in a list: its name, then front, back or number."""
    count = lens.surface_count
    if count == 1:
        return lens.name
    if surface_number == 0:
        position = "front"
    elif surface_number == count - 1:
        position = "back"
    else:
        position = f"surface {surface_number + 1}"
    return f"{lens.name} ({position})"


def footprint_surfaces(state: OpticalState) -> list[FootprintSurface]:
    """Every surface the footprint diagram can look at, from the source to the image plane.

    Each lens has one entry for each of its surfaces; each aperture one. A fold mirror has
    none: its face is tilted; nor has a cage cube's section: its openings are how the cube's
    bores are modelled, not surfaces of their own. The element marked as the back aperture or the stop says so in
    its label.
    """
    surfaces = []
    for index, element in enumerate(state.elements):
        if is_fold_mirror(element) or isinstance(element, PlacedCubeSection):
            continue
        count = max(element.surface_count, 1)  # an open aperture has no surface: a plane
        for number in range(count):
            label = (
                _surface_label(element, number) if isinstance(element, PlacedLens) else element.name
            )
            roles = []
            if element.is_back_aperture and number == 0:
                roles.append("back aperture")
            if element.is_stop and number == (stop_surface_number(element)):
                roles.append("stop")
            if roles:
                label += f" [{', '.join(roles)}]"
            surfaces.append(FootprintSurface(label, index, number))
    surfaces.append(FootprintSurface(IMAGE_PLANE_LABEL, None, 0))
    return surfaces


def default_surface(state: OpticalState) -> FootprintSurface:
    """The surface to look at when none is asked for: the one marked as the back aperture,
    else the stop, else the front of the first lens (where the stop is if none is chosen,
    as in ``vignetting``), else the image plane."""
    chosen = back_aperture_index(state)
    number = 0
    if chosen is None:
        chosen = stop_index(state)
        if chosen is not None:
            number = stop_surface_number(state.elements[chosen])
    if chosen is None:
        chosen = next(
            (
                index
                for index, element in enumerate(state.elements)
                if isinstance(element, PlacedLens)
            ),
            None,
        )
    if chosen is None:
        return FootprintSurface(IMAGE_PLANE_LABEL, None, 0)
    return next(
        each
        for each in footprint_surfaces(state)
        if each.element_index == chosen and each.surface_number == number
    )


def resolve_surface(
    state: OpticalState, element: ElementRef | None = None, surface: int | None = None
) -> FootprintSurface:
    """The surface asked for: an element by index, id or name (``IMAGE_PLANE`` for the image
    plane), and which of a lens's surfaces, counted from its front (default: the front, except
    that the stop's own surface is the default for the stop). With no element, the default.

    Raises
    ------
    ValueError
        If there is no such element or surface, the name fits more than one element, or it is
        a fold mirror (its face is tilted).
    """
    if element is None:
        if surface is not None:
            raise ValueError("Say which element the surface is of")
        return default_surface(state)
    candidates = footprint_surfaces(state)
    if isinstance(element, str) and element.strip().lower() in (IMAGE_PLANE, "image plane"):
        return candidates[-1]
    index = _element_index(state, element)
    if is_fold_mirror(state.elements[index]):
        raise ValueError("A fold mirror cannot be looked at: its face is tilted")
    of_element = [each for each in candidates if each.element_index == index]
    if surface is None:
        if state.elements[index].is_stop:
            surface = stop_surface_number(state.elements[index])
        else:
            surface = 0
    if not 0 <= surface < len(of_element):
        raise ValueError(
            f"{state.elements[index].name} has {len(of_element)} surface(s): "
            f"there is no surface {surface} (counted from 0, at the front)"
        )
    return of_element[surface]


def _element_index(state: OpticalState, element: ElementRef) -> int:
    """An element's place from its index, its id or its name (case ignored)."""
    if not isinstance(element, str):
        return state.element_index(element)
    for index, candidate in enumerate(state.elements):
        if candidate.element_id == element:
            return index
    matches = [
        index
        for index, candidate in enumerate(state.elements)
        if candidate.name.lower() == element.strip().lower()
    ]
    if len(matches) > 1:
        raise ValueError(f"More than one element is called {element!r}: give its index or id")
    if not matches:
        names = ", ".join(repr(candidate.name) for candidate in state.elements) or "none"
        raise ValueError(
            f"There is no element with id or name {element!r} (the elements are: {names}) "
            f"nor the {IMAGE_PLANE!r} plane. (An index is given as a number, not as text.)"
        )
    return matches[0]


def compute_footprint_diagram(
    state: OpticalState,
    element: ElementRef | None = None,
    surface: int | None = None,
    fields: Sequence[int] | None = None,
    wavelengths_nm: Sequence[float] | None = None,
) -> FootprintDiagramResult:
    """Every chosen field's rays on one surface, with the summary Zemax prints.

    Parameters
    ----------
    state : OpticalState
        The bench.
    element : int or str, optional
        The element to look at, by index, id or name, or ``IMAGE_PLANE`` ("image"). If left
        out: the marked back aperture, else the stop, else the front of the first lens, else the image plane.
    surface : int, optional
        Which surface of a lens, counted from 0 at its front; the front if left out (the
        stop's own surface for the stop).
    fields : sequence of int, optional
        The fields to show, by index; all of them if left out.
    wavelengths_nm : sequence of float, optional
        Trace every field at each of these instead of at its own wavelength.

    Raises
    ------
    ValueError
        If the element, surface or a field does not exist, or it is a fold mirror.
    """
    target = resolve_surface(state, element, surface)
    chosen = list(range(len(state.fields))) if fields is None else [int(each) for each in fields]
    for number in chosen:
        if not 0 <= number < len(state.fields):
            raise ValueError(f"There is no field {number}; the design has {len(state.fields)}")
    if wavelengths_nm is not None and len(wavelengths_nm) == 0:
        raise ValueError("Give at least one wavelength, or none to use each field's own")

    # One trace for all: each field at each wavelength, field by field.
    traced: list[tuple[int, AnyField]] = []
    for number in chosen:
        if wavelengths_nm is None:
            traced.append((number, state.fields[number]))
        else:
            traced += [
                (number, replace(state.fields[number], wavelength_nm=float(wavelength)))
                for wavelength in wavelengths_nm
            ]
    planes, unaimable = trace_to_surface(
        state,
        target.element_index,
        [light for _number, light in traced],
        target.surface_number,
        area_rays=FOOTPRINT_RAYS,
    )
    radius_mm = _radius_mm(state, target)
    rectangle_half_sides_mm = (
        None
        if target.element_index is None
        else clear_rectangle_half_sides_mm(state.elements[target.element_index])
    )
    footprints = [
        _field_footprint(number, light.wavelength_nm, plane, radius_mm, rectangle_half_sides_mm)
        for (number, light), plane in zip(traced, planes)
    ]
    footprints = [each for each in footprints if each.ray_count]
    result = FootprintDiagramResult(
        surface=target,
        z_mm=vertex_z_mm(state, target),
        radius_mm=radius_mm,
        rectangle_half_sides_mm=rectangle_half_sides_mm,
        footprints=footprints,
        unaimable_fields=sorted({traced[position][0] for position in unaimable}),
    )
    if not footprints:
        result.unavailable_reason = NO_LIGHT_REASON.format(target.label)
    return result


def _radius_mm(state: OpticalState, target: FootprintSurface) -> float | None:
    """The clear radius of the surface; None where it has none."""
    if target.element_index is None:
        return state.image_semi_aperture_mm
    return clear_radius_mm(state.elements[target.element_index], target.surface_number)


def vertex_z_mm(state: OpticalState, target: FootprintSurface) -> float:
    """Where along the axis the surface's vertex is; of an objective that sends the light to the
    sample its back aperture, where its footprint is taken."""
    if target.element_index is None:
        return state.image_z
    element = state.elements[target.element_index]
    if isinstance(element, PlacedLens) and target.surface_number:
        surfaces = element.surfaces_in_use()
        return element.z + sum(
            surface.thickness_after for surface in surfaces[: target.surface_number]
        )
    return stop_z_mm(element) if is_objective_to_sample(element) else element.z


def _field_footprint(
    field_index: int,
    wavelength_nm: float,
    plane: PlaneFootprint,
    radius_mm: float | None,
    rectangle_half_sides_mm: tuple[float, float] | None = None,
) -> FieldFootprint:
    """The record of one light's rays: those over the area and those round the rim."""
    rim_arrived = np.isfinite(plane.rim_x)
    x = np.concatenate([plane.x, plane.rim_x[rim_arrived]])
    y = np.concatenate([plane.y, plane.rim_y[rim_arrived]])
    inside = inside_opening(x, y, radius_mm, rectangle_half_sides_mm)
    return FieldFootprint(
        field_index=field_index,
        wavelength_nm=wavelength_nm,
        x=x,
        y=y,
        inside=inside,
        on_rim=np.concatenate(
            [np.zeros(plane.x.size, dtype=bool), np.ones(rim_arrived.sum(), dtype=bool)]
        ),
        chief_ray_point=plane.chief_ray_point,
        fraction_inside=plane.fraction_inside,
        plane=plane,
    )


def view_half_width_mm(result: FootprintDiagramResult) -> float:
    """How far (mm) a plot of the diagram reaches from the axis, in x and y: far enough for
    every ray and the clear aperture, with a margin."""
    opening = result.radius_mm or 0.0
    if result.rectangle_half_sides_mm is not None:  # out to its corners
        opening = float(np.hypot(*result.rectangle_half_sides_mm))
    reach = max(result.max_radius_mm if result.footprints else 0.0, opening)
    return VIEW_MARGIN * (reach or 1.0)


def wavelength_text(result: FootprintDiagramResult) -> str:
    """The wavelength or wavelengths traced, e.g. "850 nm" or "488, 640 nm"."""
    return ", ".join(f"{wavelength:g}" for wavelength in result.wavelengths_nm) + " nm"


def summary_lines(result: FootprintDiagramResult) -> list[str]:
    """What Zemax prints beside the plot, one line each (mm, four decimals as Zemax)."""
    if result.unavailable_reason:
        return [result.unavailable_reason]
    x_min, x_max = result.ray_x_range_mm
    y_min, y_max = result.ray_y_range_mm
    diameter = result.aperture_diameter_mm
    lines = [
        f"Ray X Min = {x_min:.4f} mm",
        f"Ray X Max = {x_max:.4f} mm",
        f"Ray Y Min = {y_min:.4f} mm",
        f"Ray Y Max = {y_max:.4f} mm",
        f"Max Radius = {result.max_radius_mm:.4f} mm",
        f"Wavelength = {wavelength_text(result)}",
    ]
    if diameter is None:
        lines.append("No clear aperture: every ray counts")
    else:
        if result.rectangle_half_sides_mm is not None:
            width, height = (2.0 * half for half in result.rectangle_half_sides_mm)
            lines.append(f"Aperture = {width:.4f} x {height:.4f} mm (x by y)")
        else:
            lines.append(f"Aperture Diameter = {diameter:.4f} mm")
        lines.append(f"Inside the aperture: {detector_fraction_text(result.fraction_inside)}")
    return lines


def headline_text(result: FootprintDiagramResult) -> str:
    """One line for a title: the surface and what matters most about it, e.g. "Back aperture:
    max radius 11.559 mm in a 20 mm aperture, 98% inside"."""
    if result.unavailable_reason:
        return result.unavailable_reason
    radius = f"max radius {result.max_radius_mm:.4g} mm"
    if result.aperture_diameter_mm is None:
        return f"{result.label}: {radius}, no clear aperture"
    size = f"{result.aperture_diameter_mm:.4g} mm"
    if result.rectangle_half_sides_mm is not None:
        width, height = (2.0 * half for half in result.rectangle_half_sides_mm)
        size = f"{width:.4g} x {height:.4g} mm"
    return (
        f"{result.label}: {radius} in a {size} aperture, "
        f"{detector_fraction_text(result.fraction_inside)} inside"
    )


def legend_label(state: OpticalState, footprint: FieldFootprint, with_wavelength: bool) -> str:
    """A field's entry in the legend: "Field 1: +5.0 deg", and its wavelength if the diagram
    has more than one. A light guide's points are named by their place ("Core rim: ...")."""
    light = state.fields[footprint.field_index]
    name = (
        point_place(light)  # its points' cones: beams are drawn only (#96), never traced here
        if state.light_guide is not None
        else field_name(footprint.field_index)
    )
    label = f"{name}: {position_text(state, light)}"
    return f"{label}, {footprint.wavelength_nm:g} nm" if with_wavelength else label


@dataclass(frozen=True)
class FootprintMagnification:
    """How to draw footprints that are dots far apart, as at an image: each enlarged ``factor``
    times about ``centres_mm`` (one for each footprint), so that its shape shows while it stays
    where it is on the surface."""

    factor: int
    centres_mm: list[tuple[float, float]]


def footprint_magnification(result: FootprintDiagramResult) -> FootprintMagnification | None:
    """The magnification that makes separate, tiny footprints readable; None if the plot needs
    none: the footprints are large enough to see, or they are all in one place.

    Footprints closer together than ``SAME_PLACE_SHARE`` of the view (one angle at several
    wavelengths) share a centre, so their colour shift is magnified with them.
    """
    if not result.footprints:
        return None
    half_width = view_half_width_mm(result)
    means = [np.array([each.x.mean(), each.y.mean()]) for each in result.footprints]
    places = _places(means, SAME_PLACE_SHARE * half_width)
    if len(places) < 2:
        return None
    centres = [np.mean([means[each] for each in place], axis=0) for place in places]
    radius = max(
        float(np.hypot(result.footprints[i].x - cx, result.footprints[i].y - cy).max())
        for place, (cx, cy) in zip(places, centres)
        for i in place
    )
    if radius >= TINY_SHARE * half_width:
        return None
    apart = min(
        float(np.hypot(*(centres[i] - centres[j]))) for i in range(len(centres)) for j in range(i)
    )
    largest = min(MAGNIFIED_SHARE_OF_GAP * apart, MAGNIFIED_SHARE_OF_VIEW * half_width)
    limit = largest / radius if radius > 0 else MAGNIFICATIONS[-1]
    factor = max((each for each in MAGNIFICATIONS if each <= limit), default=0)
    if not factor:
        return None
    of_footprint = {i: centre for place, centre in zip(places, centres) for i in place}
    return FootprintMagnification(
        factor, [(float(of_footprint[i][0]), float(of_footprint[i][1])) for i in range(len(means))]
    )


def _places(points: list[np.ndarray], apart_mm: float) -> list[list[int]]:
    """The points' numbers, grouped so that points within ``apart_mm`` of one of a group are
    in it."""
    places: list[list[int]] = []
    for number, point in enumerate(points):
        near = [
            place
            for place in places
            if any(np.hypot(*(point - points[other])) < apart_mm for other in place)
        ]
        merged = [number] + [other for place in near for other in place]
        places = [place for place in places if place not in near] + [merged]
    return places
