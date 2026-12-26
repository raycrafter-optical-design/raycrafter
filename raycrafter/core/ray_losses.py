"""What each traced ray loses by reflection at the glass faces it crosses (#540).

``transmission`` gives one number for a field's central ray, with every face met head-on. Where
light is counted ray by ray (``collection``, ``scattered_collection``), each ray's loss at each
face is taken at its own angle of incidence instead (``face_reflection``):

- ``design_faces`` lists the glass faces of a design at a wavelength, each with what is known
  about its reflection. It asks ``transmission`` what the face is and what it reflects at
  normal incidence, so the two never disagree there.
- ``RayLosses`` goes with a bundle of rays through a trace, surface by surface, and keeps for
  each ray the share that the faces have passed so far. The angle of incidence comes from the
  ray's direction before and after the surface (``face_reflection.incidence_cosines``), so a
  tilted, decentred or aspheric face needs nothing more.

Only reflection is taken ray by ray. Absorption in the glass, black boxes and polarising parts
stay as ``transmission`` has them along the central ray (the paths of the rays through the
glass differ too little to matter: under 0.1 points for a thick condenser of crown glass in the
visible). A ray totally reflected inside the glass is stopped by the trace, as before.

A maker's broadband coating is known only at normal incidence, so each ray carries three
shares: the one assumed, and the least and most loss that is plausible
(``face_reflection.ASSUMED``, ``LEAST``, ``MOST``). They are the same unless the ray crossed such
a coating. It has no Qt code.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import Any

import numpy as np

from raycrafter.core.face_reflection import (
    BROADBAND,
    FILM,
    FRESNEL,
    HELD,
    VARIANTS,
    Face,
    face_reflectance,
    incidence_cosines,
)
from raycrafter.core.glass_path import refractive_index, surface_crossings
from raycrafter.core.lens_coating import CalculatedCoating, mgf2_index, quarter_wave_thickness_nm
from raycrafter.core.state import OpticalState
from raycrafter.core.transmission import COATED, coating_source_of, normal_reflection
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
    wavelength = np.array([float(wavelength_nm)])
    faces = []
    for crossing in surface_crossings(state):
        if crossing.element_index in leave_out:
            continue
        source = coating_source_of(state, crossing, catalog)
        kind, _coating, reflectance = normal_reflection(crossing, source, wavelength, [])
        known = dict(
            surface_number=crossing.surface_number,
            element_index=crossing.element_index,
            index_before=float(refractive_index(crossing.material_before, wavelength)[0]),
            index_after=float(refractive_index(crossing.material_after, wavelength)[0]),
            wavelength_nm=float(wavelength_nm),
            normal_reflectance=float(reflectance[0]),
        )
        if kind != COATED:  # bare, cemented or against a medium
            faces.append(Face(**known, model=FRESNEL))
            continue
        assert source is not None  # a coated face has something that says so
        if isinstance(source, CalculatedCoating):
            design_nm = source.spec.design_wavelength_nm
            if design_nm is None:  # a reflectance the user fixed
                faces.append(Face(**known, model=HELD))
            else:
                faces.append(_single_layer(known, design_nm))
        elif source is DICHROIC_COATING:  # made for the tilt it is used at
            faces.append(Face(**known, model=HELD))
        elif source.coating.startswith(SINGLE_LAYER_NAME):
            faces.append(_single_layer(known, SINGLE_LAYER_DESIGN_NM))
        else:
            faces.append(Face(**known, model=BROADBAND, band_nm=_band_nm(source, wavelength_nm)))
    return faces


def _single_layer(known: dict, design_wavelength_nm: float) -> Face:
    """A face with one layer of magnesium fluoride, a quarter wave thick at a wavelength."""
    return Face(
        **known,
        model=FILM,
        film_index=float(mgf2_index(np.array([known["wavelength_nm"]]))[0]),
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


def has_unknown_coating(faces: Sequence[Face]) -> bool:
    """True if any face has a maker's broadband coating, whose loss at an angle is assumed."""
    return any(face.model == BROADBAND for face in faces)


class RayLosses:
    """The share of each ray's light that the glass faces have passed so far in a trace.

    Use ``trace`` in place of a surface's own, for every surface the rays cross.

    Attributes
    ----------
    passed : numpy.ndarray
        Shape (``face_reflection.VARIANTS``, rays): the share passed as assumed, and with the
        least and the most loss. 1 until a face is crossed. A ray the trace has stopped keeps
        what it had.
    by_element : dict of int to numpy.ndarray
        For each element with a face crossed so far, the share its own faces passed (the same
        shape).
    """

    def __init__(self, faces: Sequence[Face], ray_count: int) -> None:
        self._faces = {face.surface_number: face for face in faces}
        self.passed = np.ones((VARIANTS, ray_count))
        self.by_element: dict[int, np.ndarray] = {}

    def trace(self, number: int, surface: Any, rays: Any) -> None:
        """Trace ``rays`` through the design's surface ``number`` (an Optiland surface), and
        take off what it reflects if it is one of the faces."""
        face = self._faces.get(number)
        if face is None:
            surface.trace(rays, record=False)
            return
        before = np.array([rays.L, rays.M, rays.N], dtype=float)
        surface.trace(rays, record=False)
        after = np.array([rays.L, rays.M, rays.N], dtype=float)
        with np.errstate(invalid="ignore"):
            cos_before, cos_after = incidence_cosines(
                face.index_before, face.index_after, before, after
            )
            reflected = face_reflectance(face, cos_before, cos_after)
        # A ray with no direction left (stopped, or totally reflected) loses nothing more here
        kept = np.where(np.isfinite(reflected), 1.0 - reflected, 1.0)
        self.passed = self.passed * kept
        earlier = self.by_element.get(face.element_index)
        self.by_element[face.element_index] = kept if earlier is None else earlier * kept
