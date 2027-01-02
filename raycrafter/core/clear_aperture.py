"""Light that passes a lens outside the clear aperture its vendor states (#145).

Thorlabs states a clear aperture (usually 90 % of the diameter) inside which it guarantees a
lens's quality. Light does not stop there: the glass goes on to the rim, and Thorlabs' own lens
files pass all of it, so RayCrafter traces it. But the lens may be worse there, and a mount or
its retaining ring may cover it, so the user is told how much of the light it is.

The stated size is looked up in the catalogue by vendor and part number (``stated_clear_mm``)
each time, never stored in a design: it changes no result, so a design needs no copy of it, old
designs are warned about too, and RayCrafter 0.1.7 can open a new one. A user's own part has no
catalogue number, so nothing is said of it; nor of a lens whose vendor states no aperture, or
that stops light at it anyway (Edmund Optics').

Nothing here changes a traced ray. ``lenses_lit_outside`` looks at rays already traced, on every
redraw; only if it finds any does ``light_outside`` trace more of them, to weigh the light. Only
light that reaches the image counts: what an iris or a rim stops anyway, in front of the lens or
behind it, is no worse for a mount in its way.

It has no Qt code.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from optiland.optic import Optic

from raycrafter.core.back_aperture import inside_opening
from raycrafter.core.beam_profile import ray_weights
from raycrafter.core.cylinders import is_quarter_turned
from raycrafter.core.detector import pupil_points
from raycrafter.core.image_surface import inside_image_aperture
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.polarisation_parts import part_of
from raycrafter.core.ray_launch import join_rays, launch_fields, trace_rays
from raycrafter.core.state import OpticalState, PlacedLens
from raycrafter.lenscatalog import vendors
from raycrafter.lenscatalog.catalog import CatalogEntry

# Of a field's light, below which nothing is said. Were a mount to block all of it, 99 % of the
# light would still get through, which the report's "Light through" calls well within
# (``report_header.LIGHT_THROUGH``).
LIGHT_SHARE_MIN = 0.01
RAYS_PER_FIELD = 600  # spread evenly over the pupil: the share is good to under 1 %
# Of its diameter, for a lens whose vendor states no clear aperture: what Thorlabs states of most
USUAL_CLEAR_SHARE = 0.9
SAME_SIZE_MM = 1e-6


@dataclass(frozen=True)
class LightOutside:
    """Light that passes one lens outside its stated clear aperture.

    ``fraction`` has, for each beam looked at (each field of the design, or each angle of a
    sweep), the share of the light launched, 0 to 1, that reaches the image after passing the
    lens there. ``clear_mm`` is the stated diameter alone, or a rectangular lens's width and height.
    """

    name: str
    element_index: int
    clear_mm: tuple[float, ...]
    fraction: np.ndarray
    shares_name: bool = False  # another element has the name too: ``text`` gives the number

    @property
    def worst(self) -> int:
        """The number of the beam with the largest share."""
        return int(np.argmax(self.fraction))

    def short_text(self) -> str:
        """``text`` in a few words, for the status bar, e.g. "12 % outside AC508-100-A's clear
        aperture". Short enough to follow another warning there; ``text`` says the rest."""
        share = 100.0 * self.fraction[self.worst]
        return f"{share:.0f} % outside {self.name}'s clear aperture"

    def text(self) -> str:
        """The warning for the worst beam, e.g. "12 % of the light is outside AC508-100-A's clear
        aperture (45.7 mm); a mount may block it"."""
        size = " x ".join(f"{side:.1f}" for side in self.clear_mm)
        which = f"element {self.element_index}, " if self.shares_name else ""
        return (
            f"{100.0 * self.fraction[self.worst]:.0f} % of the light is outside {self.name}'s "
            f"clear aperture ({which}{size} mm); a mount may block it"
        )


def clear_diameter_in_mount(part: CatalogEntry) -> tuple[float, bool]:
    """The clear aperture (mm) to count on for a round catalogue lens in a mount, and whether its
    vendor states it.

    That is the stated one, or what lets light through where that is no more. A lens whose file
    passes light through the whole glass, with nothing stated, gets ``USUAL_CLEAR_SHARE`` of its
    diameter. One value for all its faces, as the catalogue has; a complete design's surfaces
    each keep their own aperture where that is smaller.
    """
    if part.stated_clear_mm is not None:
        return part.stated_clear_mm[0], True
    if part.per_surface_apertures or (
        part.clear_diameter_mm < part.outer_diameter_mm - SAME_SIZE_MM
    ):
        return part.clear_diameter_mm, True
    return USUAL_CLEAR_SHARE * part.outer_diameter_mm, False


def stated_clear_mm(lens: PlacedLens) -> tuple[float, ...] | None:
    """The clear aperture (mm) stated for a lens on the bench, if light passes outside it: its
    diameter alone, or a rectangular lens's width and height. None if there is nothing to say."""
    if not lens.vendor or lens.is_paraxial or lens.is_black_box:
        return None
    if lens.cube is not None:
        return _stated_of_cube(lens)
    entry = vendors.load_catalog().get(lens.part_number, lens.vendor)
    if entry is None or entry.stated_clear_mm is None:
        return None
    stated_mm = entry.stated_clear_mm
    if len(stated_mm) != (1 if lens.rectangle_mm is None else 2):
        return None  # not the catalogue's shape
    passes_mm = lens.rectangle_mm or (2.0 * lens.semi_aperture,)
    return stated_mm if any(s < size for s, size in zip(stated_mm, passes_mm)) else None


def _stated_of_cube(lens: PlacedLens) -> tuple[float, ...] | None:
    """The clear aperture stated for a catalogue cube (#592), or for the mount it comes in."""
    part = part_of(lens)
    return None if part is None or part.cube is None else part.cube.clear_mm


def lenses_lit_outside(
    state: OpticalState, optic: Optic, ignored_rays: np.ndarray | None = None
) -> list[int]:
    """The lenses (element indices) that some ray of the latest trace of ``optic`` meets outside
    the stated clear aperture. Cheap: it is asked at every redraw. A ray counts wherever it was
    blocked, as few rays are traced and one may stand for others that are not. Those at the
    indices ``ignored_rays`` are left out."""
    ignored = np.empty(0, int) if ignored_rays is None else ignored_rays
    return [
        index
        for index, element in enumerate(state.elements)
        if isinstance(element, PlacedLens)
        and (stated_mm := stated_clear_mm(element)) is not None
        and np.delete(_outside(state, optic, index, stated_mm), ignored).any()
    ]


def light_outside(state: OpticalState) -> list[LightOutside]:
    """The light of each field of the design outside the stated clear apertures: the lenses where
    it is at least ``LIGHT_SHARE_MIN`` of some field's, the largest share first."""
    if not any(
        isinstance(element, PlacedLens) and stated_clear_mm(element) is not None
        for element in state.elements
    ):
        return []
    optic = build_optic(state)
    pupil_x, pupil_y = pupil_points(RAYS_PER_FIELD)
    launched = launch_fields(state, state.fields, optic, pupil_x, pupil_y)
    trace_rays(optic, join_rays(launched))
    weights = np.array([ray_weights(state, light, pupil_x, pupil_y) for light in state.fields])
    return light_outside_in_trace(state, optic, weights)


def light_outside_in_trace(
    state: OpticalState, optic: Optic, weights: np.ndarray
) -> list[LightOutside]:
    """As ``light_outside``, from the latest trace of ``optic``, whose rays are those of several
    beams one after another. ``weights`` (beams x rays) is the light each ray stands for."""
    total = weights.sum(axis=1, keepdims=True)
    share_of_beam = np.divide(weights, total, out=np.zeros_like(weights), where=total > 0.0)
    # What anything on the bench stops is lost already, and reported as such.
    image = optic.surfaces.surfaces[-1]
    x, y = np.asarray(image.x, dtype=float), np.asarray(image.y, dtype=float)
    arrives = (np.asarray(image.intensity, dtype=float) > 0.0) & np.isfinite(x) & np.isfinite(y)
    arrives &= inside_image_aperture(state, x, y)
    found = []
    for index, element in enumerate(state.elements):
        if not isinstance(element, PlacedLens) or (stated_mm := stated_clear_mm(element)) is None:
            continue
        outside = (arrives & _outside(state, optic, index, stated_mm)).reshape(weights.shape)
        fraction = (outside * share_of_beam).sum(axis=1)
        if fraction.max(initial=0.0) >= LIGHT_SHARE_MIN:
            shares_name = sum(each.name == element.name for each in state.elements) > 1
            found.append(LightOutside(element.name, index, stated_mm, fraction, shares_name))
    return sorted(found, key=lambda light: -light.fraction.max())


def _outside(
    state: OpticalState, optic: Optic, element_index: int, stated_mm: tuple[float, ...]
) -> np.ndarray:
    """Which rays of the latest trace meet a face of this lens outside its stated aperture."""
    lens = state.elements[element_index]
    assert isinstance(lens, PlacedLens)
    radius_mm, half_sides_mm = 0.5 * stated_mm[0], None
    if len(stated_mm) == 2:
        width_mm, height_mm = stated_mm
        if is_quarter_turned(lens):
            width_mm, height_mm = height_mm, width_mm
        half_sides_mm = 0.5 * width_mm, 0.5 * height_mm
    first, last = state.surface_range(element_index)
    outside = np.zeros(1, dtype=bool)
    for surface in optic.surfaces.surfaces[first : last + 1]:
        x, y = np.asarray(surface.x, dtype=float), np.asarray(surface.y, dtype=float)
        with np.errstate(invalid="ignore"):
            inside = inside_opening(x, y, radius_mm, half_sides_mm)
        outside = outside | (np.isfinite(x) & np.isfinite(y) & ~inside)
    return outside
