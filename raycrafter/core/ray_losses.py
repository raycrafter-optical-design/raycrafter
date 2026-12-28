"""What each traced ray loses in the glass it crosses and at its faces (#540).

``transmission`` gives one number for a field's central ray, with every face met head-on. Where
light is counted ray by ray (``collection``, ``scattered_collection``), each ray loses what it
does on its own way instead:

- **Reflection** at each face, at the ray's own angle of incidence (``face_reflection``).
  ``design_faces`` lists the glass faces of a design at a wavelength, each with what is known
  about its reflection. It asks ``transmission`` what the face is and what it reflects at
  normal incidence, so the two never disagree there. The angle comes from the ray's direction
  before and after the surface (``face_reflection.incidence_cosines``), so a tilted,
  decentred or aspheric face needs nothing more.
- **Absorption** in each piece of glass, and in a medium that fills a gap, along the ray's own
  path in it (``glass_runs``). The edge of a thick condenser is thin: through two of N-BK7 at
  350 nm a cone of NA 0.59 loses 6 %, where the central ray loses 8 %.

``design_losses`` gives both, and ``RayLosses`` goes with a bundle of rays through a trace,
surface by surface, and keeps for each ray the share that is left. Black boxes and polarising
parts are not followed: they stay as ``transmission`` has them for the central ray
(``TransmissionResult.boxes_and_polarisation``). A ray totally reflected inside the glass is
stopped by the trace.

A maker's broadband coating is known only at normal incidence, so each ray carries three
shares: the one assumed, and the least and most loss that is plausible
(``face_reflection.ASSUMED``, ``LEAST``, ``MOST``). They are the same unless the ray crossed such
a coating. It has no Qt code.
"""

from __future__ import annotations

from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from raycrafter.core.compiled_trace import trace_in_turn
from raycrafter.core.face_reflection import (
    ASSUMED,
    BROADBAND,
    FILM,
    FRESNEL,
    HELD,
    VARIANTS,
    Face,
    face_reflectance,
    incidence_cosines,
)
from raycrafter.core.glass_path import (
    AIR,
    GlassPiece,
    SurfaceCrossing,
    refractive_index,
    surface_crossings,
)
from raycrafter.core.lens_coating import (
    CalculatedCoating,
    CoatingSource,
    mgf2_index,
    quarter_wave_thickness_nm,
)
from raycrafter.core.state import OpticalState, PlacedLens
from raycrafter.core.transmission import (
    COATED,
    coating_source_of,
    gap_is_left_out,
    internal_transmission,
    normal_reflection,
)
from raycrafter.core.windows import DICHROIC_COATING
from raycrafter.lenscatalog import vendors
from raycrafter.lenscatalog.catalog import LensCatalog

# A maker's coating of this name is one layer of magnesium fluoride, a quarter wave thick at
# this wavelength (Edmund Optics' "MgF2: 400-700 nm"): its rise with angle is the layer's own
SINGLE_LAYER_NAME = "MgF2"
SINGLE_LAYER_DESIGN_NM = 550.0


def design_faces(
    state: OpticalState,
    wavelength_nm: float,
    catalog: LensCatalog | None = None,
    leave_out: Collection[int] = (),
) -> list[Face]:
    """The glass faces of a design's lenses, each with what is known about its reflection.

    Parameters
    ----------
    state : OpticalState
        The bench.
    wavelength_nm : float
        The wavelength of the rays that will cross them.
    catalog : LensCatalog, optional
        Where each lens's coating is looked up; the packaged catalogue if left out.
    leave_out : collection of int, optional
        Elements whose faces are not wanted (a microscope objective's, say).
    """
    catalog = vendors.load_catalog() if catalog is None else catalog
    return [
        face_of(crossing, coating_source_of(state, crossing, catalog), wavelength_nm)
        for crossing in surface_crossings(state)
        if crossing.element_index not in leave_out
    ]


def face_of(crossing: SurfaceCrossing, source: CoatingSource | None, wavelength_nm: float) -> Face:
    """One glass face, with what is known about its reflection at a wavelength.

    Parameters
    ----------
    crossing : SurfaceCrossing
        The face, in the direction of the light.
    source : CoatingSource or None
        What says how its lens is coated, a ``CatalogEntry`` for one; None if nothing does.
    wavelength_nm : float
        The wavelength of the rays that will cross it.
    """
    wavelength = np.array([float(wavelength_nm)])
    kind, _coating, reflectance = normal_reflection(crossing, source, wavelength, [])
    bare = Face(
        surface_number=crossing.surface_number,
        element_index=crossing.element_index,
        index_before=float(refractive_index(crossing.material_before, wavelength)[0]),
        index_after=float(refractive_index(crossing.material_after, wavelength)[0]),
        wavelength_nm=float(wavelength_nm),
        normal_reflectance=float(reflectance[0]),
        model=FRESNEL,
    )
    if kind != COATED:  # bare, cemented or against a medium
        return bare
    assert source is not None  # a coated face has something that says so
    if isinstance(source, CalculatedCoating):
        design_nm = source.spec.design_wavelength_nm
        if design_nm is None:  # a reflectance the user fixed
            return replace(bare, model=HELD)
        return _single_layer(bare, design_nm)
    if source is DICHROIC_COATING:  # made for the tilt it is used at
        return replace(bare, model=HELD)
    if source.coating.startswith(SINGLE_LAYER_NAME):
        return _single_layer(bare, SINGLE_LAYER_DESIGN_NM)
    return replace(bare, model=BROADBAND, band_nm=_band_nm(source, wavelength_nm))


def _single_layer(face: Face, design_wavelength_nm: float) -> Face:
    """The face with one layer of magnesium fluoride on it, a quarter wave thick at a
    wavelength."""
    return replace(
        face,
        model=FILM,
        film_index=float(mgf2_index(np.array([face.wavelength_nm]))[0]),
        film_thickness_nm=quarter_wave_thickness_nm(design_wavelength_nm),
    )


def _band_nm(source: Any, wavelength_nm: float) -> tuple[float, float]:
    """The band a coating's published reflectance at this wavelength is an average over (the
    first that holds it, as ``coating_reflectance`` takes it)."""
    for (shortest_nm, longest_nm), _reflectance in source.reflectance_bands:
        if shortest_nm <= wavelength_nm <= longest_nm:
            return float(shortest_nm), float(longest_nm)
    raise AssertionError(f"{source.coating} has no reflectance at {wavelength_nm:g} nm")


def normal_incidence_share(faces: Sequence[Face]) -> float:
    """What the faces pass of a ray that meets every one head-on: what ``transmission`` has
    for its surfaces."""
    return float(np.prod([1.0 - face.normal_reflectance for face in faces]))


@dataclass(frozen=True)
class GlassRun:
    """The glass or medium that the light crosses in front of one surface of a design.

    Attributes
    ----------
    surface_number : int
        The surface at its end (``OpticalState.surface_range``).
    element_index : int
        The element whose loss it counts as: the one whose glass it is, or the one behind a
        filled gap (``len(elements)`` for the gap in front of the image plane).
    absorption_per_mm : float
        The light left behind ``length`` mm of it is exp(-``absorption_per_mm`` x ``length``).
    """

    surface_number: int
    element_index: int
    absorption_per_mm: float


def glass_runs(
    state: OpticalState, wavelength_nm: float, leave_out: Collection[int] = ()
) -> list[GlassRun]:
    """The pieces of glass and the filled gaps of a design that absorb light at a wavelength.

    The glass of the elements ``leave_out`` and the media of the gaps that go with them
    (``transmission.gap_is_left_out``) are not listed.
    """
    runs = []

    def add(number: int, element_index: int, material: str) -> None:
        """List the material in front of a surface, if it absorbs."""
        if material == AIR:
            return
        one_mm = GlassPiece(element_index, "", material, 1.0)
        passed = float(internal_transmission(one_mm, np.array([float(wavelength_nm)]))[0])
        if passed < 1.0:
            runs.append(GlassRun(number, element_index, -float(np.log(passed))))

    for index, element in enumerate(state.elements):
        if not element.surface_count:  # an open aperture: the gap goes on behind it
            continue
        first_number = state.surface_range(index)[0]
        if not gap_is_left_out(state, index - 1, leave_out):
            add(first_number, index, state.medium_behind(index - 1))
        if not isinstance(element, PlacedLens) or element.is_paraxial or element.is_black_box:
            continue
        if index not in leave_out:
            for position, surface in enumerate(element.surfaces_in_use()[:-1]):
                add(first_number + position + 1, index, surface.material_after)
    count = len(state.elements)
    if count and not gap_is_left_out(state, count - 1, leave_out):
        image_number = state.surface_range(count - 1)[1] + 1
        add(image_number, count, state.medium_behind(count - 1))
    return runs


@dataclass(frozen=True)
class DesignLosses:
    """What takes light from the rays of a design at one wavelength: its glass faces and the
    glass between them."""

    faces: tuple[Face, ...] = ()
    runs: tuple[GlassRun, ...] = ()

    @property
    def has_unknown_coating(self) -> bool:
        """True if a face has a maker's broadband coating, whose loss at an angle is assumed."""
        return any(face.model == BROADBAND for face in self.faces)


def design_losses(
    state: OpticalState,
    wavelength_nm: float,
    catalog: LensCatalog | None = None,
    leave_out: Collection[int] = (),
) -> DesignLosses:
    """The faces (``design_faces``) and the glass (``glass_runs``) of a design that take light
    from its rays, without those of the elements ``leave_out``."""
    return DesignLosses(
        tuple(design_faces(state, wavelength_nm, catalog, leave_out)),
        tuple(glass_runs(state, wavelength_nm, leave_out)),
    )


class RayLosses:
    """The share of each ray's light that is left so far in a trace.

    Trace them with ``trace_in_turn``.

    Attributes
    ----------
    passed : numpy.ndarray
        Shape (``face_reflection.VARIANTS``, rays): the share left as assumed, and with the
        least and the most loss at coated faces. 1 at the start. A ray the trace has stopped
        keeps what it had.
    by_element : dict of int to numpy.ndarray
        For each element that has taken light so far, the share it left (the same shape): its
        faces, its glass and a medium in front of it.
    faces_passed : numpy.ndarray
        Shape (rays,): what reflection alone left, as assumed.
    """

    def __init__(self, losses: DesignLosses, ray_count: int) -> None:
        self._faces = {face.surface_number: face for face in losses.faces}
        self._runs = {run.surface_number: run for run in losses.runs}
        self.passed = np.ones((VARIANTS, ray_count))
        self.by_element: dict[int, np.ndarray] = {}
        self.faces_passed = np.ones(ray_count)
        self._launched_at: np.ndarray | None = None

    def trace_in_turn(
        self, surfaces: Sequence[Any], rays: Any, first: int = 0
    ) -> Iterator[tuple[int, Any]]:
        """Trace ``rays`` through a design's surfaces (Optiland's) from number ``first`` on. At
        each step they are what they are behind the surface given, with its number, and what the
        glass in front of it absorbs and what it reflects has been taken off."""
        steps = trace_in_turn(surfaces[first:], rays)
        for number in range(first, len(surfaces)):
            if number == 0:  # the object surface, which may be far in front of the source plane
                self._launched_at = np.array([rays.x, rays.y, rays.z], dtype=float)
            if number in self._faces or number in self._runs:
                before = np.array([rays.L, rays.M, rays.N], dtype=float)
                start = np.array([rays.x, rays.y, rays.z], dtype=float)
                if number == 1 and self._launched_at is not None:
                    start = self._launched_at
                next(steps)
                self._take_off(number, start, before, rays)
            else:
                next(steps)
            yield number, surfaces[number]

    def _take_off(self, number: int, start: np.ndarray, before: np.ndarray, rays: Any) -> None:
        """Take off what surface ``number`` and the glass in front of it take from the rays, now
        behind it, which came from ``start`` in the directions ``before``."""
        face, run = self._faces.get(number), self._runs.get(number)
        if run is not None:
            end = np.array([rays.x, rays.y, rays.z], dtype=float)
            with np.errstate(invalid="ignore"):
                # Signed, as the parts of one path in a medium may overlap (a step back)
                length_mm = np.sum((end - start) * before, axis=0)
                left = np.exp(-run.absorption_per_mm * length_mm)
            left = np.where(np.isfinite(left), left, 1.0)
            self._take(run.element_index, left)
        if face is not None:
            after = np.array([rays.L, rays.M, rays.N], dtype=float)
            with np.errstate(invalid="ignore"):
                cos_before, cos_after = incidence_cosines(
                    face.index_before, face.index_after, before, after
                )
                reflected = face_reflectance(face, cos_before, cos_after)
            # A ray with no direction left (stopped, or totally reflected) loses nothing more
            left = np.where(np.isfinite(reflected), 1.0 - reflected, 1.0)
            self.faces_passed = self.faces_passed * left[ASSUMED]
            self._take(face.element_index, left)

    def _take(self, element_index: int, left: np.ndarray) -> None:
        """Leave each ray this share of its light, on account of an element."""
        self.passed = self.passed * left
        earlier = self.by_element.get(element_index, np.ones((VARIANTS, 1)))
        self.by_element[element_index] = earlier * left
