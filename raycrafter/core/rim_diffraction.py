"""Rims far from the pupil that cut a field's light, whose own diffraction the PSF, the Strehl
ratio and the MTF leave out (#581). It has no Qt code.

Those results cut the light sharply on the sphere they sum it from (the exit pupil's, see
``summed_sphere``), wherever along the path it was cut. That is right for the stop and for
anything imaged onto the pupil. A rim elsewhere casts a shadow on the pupil with a soft, fringed
edge, the softer the farther the rim is from the pupil. On evaluation's ``fold_periscope`` at
2 degrees, where the second doublet's rim cuts 29 % of the light 143 mm from the pupil, Zemax's
Physical Optics Propagation shows it: the tangential MTF is up to 0.03 from the sharp pupil's,
the Strehl ratio 0.014. Nothing here changes a number: ``diffracting_rims`` names the rims,
and ``rim_notes`` says in a sentence what the results leave out and about how much.

**The measure** is the rim's Fresnel number N = 1 / Lambda. Lambda is how far the rim's shadow
moves across the pupil, in pupil radii, when the field tilts by one wave per pupil radius. A rim
on the pupil has Lambda = 0: its shadow does not move, so its edge there is sharp. For a rim a
distance d from the pupil in a collimated beam of radius a, N = a^2 / (wavelength x d).

**From real rays.** Let y be the height of a ray of the field above its chief ray, and Y that of
the chief ray of the tilted field above this one's. Between two surfaces both are straight
lines, and n (u Y - U y) is the same all along the path (Lagrange's invariant; u, U their
slopes, n the index): one wavelength, for a tilt of one wave per pupil radius where y is the
ray at the pupil's edge. So Y / y, the shadow's shift in pupil radii, grows along a gap of
length L by wavelength x L / (n y1 y2), with y1 and y2 the ray's heights at the gap's ends
(of opposite signs past a focus), and does not change at a surface. It is 0 at the pupil. The
sum over the gaps from there to the rim is Lambda. It needs one ray near the chief ray in each
of x and y, traced with the field as it is launched: so a finite object, a fold, light sent
back and a scanner need nothing of their own. The larger Lambda of the two counts.

**Which rims.** One that cuts the field's light, or whose shadow comes within 1 / sqrt(N) pupil
radii of the light's edge (a rim that only touches the beam was 0.011 off in MTF on
``fold_twinkle_tube_lens``), with N below ``LARGEST_FRESNEL_NUMBER``. Where each rim's shadow
lies is read from the grid of ``grid_trace`` (its rays go on through every rim), with a cubic
along each spoke, which also carries it a little way beyond the pupil.

The size of the error is taken from a sweep of one round rim (#581: 156 combinations of cut,
rim size and aberration at each N; ``ERROR_BANDS``). Under ``FAR_LARGER_BELOW`` nothing was
swept, and with the pupil close to the image the PSF has been seen 0.17 of its peak off (#558).
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, replace

import numpy as np
from optiland.optic import Optic

from raycrafter.core.black_box import is_black_box
from raycrafter.core.grid_trace import Crossing, apertures_seen_through, grid_pupil
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.overlays import exit_pupil_distance_mm
from raycrafter.core.pupil_grid_map import GRID_RINGS, SPOKES, unit_nodes
from raycrafter.core.ray_launch import join_rays, launch_fields_reporting
from raycrafter.core.state import AnyField, OpticalState, PlacedLens
from raycrafter.core.summed_sphere import first_lens_cuts, first_lens_landing, summed_radius_mm

# A rim that cuts the light with more zones than this is at most about 0.005 off in the MTF (#581).
LARGEST_FRESNEL_NUMBER = 1000.0
# Fewer zones than this were not swept; the PSF has been seen 0.17 of its peak off (N about 3).
FAR_LARGER_BELOW = 30.0
# The MTF's and the Strehl ratio's largest error for a Fresnel number of at least the first
# value. The MTF's is the worst of the sweep at 50, 100, 200, 400 and 800 (0.033, 0.022, 0.013,
# 0.011, 0.005), rounded up. The Strehl ratio's is half of it: 0.015 where the MTF's was 0.025
# (N of 47 and 49), the only cases measured.
ERROR_BANDS = (
    (600.0, 0.005, 0.003),
    (300.0, 0.01, 0.005),
    (150.0, 0.015, 0.01),
    (75.0, 0.02, 0.01),
    (FAR_LARGER_BELOW, 0.03, 0.015),
)
# The pupil radius of the two rays that give the beam's width along the path: near the chief
# ray, so that no rim stops them, and far enough for the width to be well above rounding.
NEAR_CHIEF = 0.1
# How far beyond the pupil's edge (pupil radii) a rim's shadow is looked for: the cubic along
# a spoke is not trusted farther.
BEYOND_PUPIL = 0.35
STEPS_ALONG_SPOKE = 20  # samples of a spoke for each 0.25 pupil radii
_LEADING = 3  # the rays in front of each field's grid: the chief ray and the two near it

# Set within ``without_rim_notes``; a context variable, as ``light_cut_policy``'s.
_left_out: ContextVar[bool] = ContextVar("without_rim_notes", default=False)


@contextlib.contextmanager
def without_rim_notes() -> Iterator[None]:
    """Within this block, in this thread, ``rim_notes`` gives none and traces nothing: for the
    window while something is dragged, when nobody reads them."""
    token = _left_out.set(True)
    try:
        yield
    finally:
        _left_out.reset(token)


@dataclass(frozen=True)
class DiffractingRim:
    """A rim (or an obstruction's edge) far from the pupil that cuts a field's light, or comes
    close to its edge."""

    element_index: int
    name: str  # the element's (``label`` or its usual name)
    is_lens: bool  # a lens's rim; else the edge of an aperture, a mirror or an obstruction
    fresnel_number: float
    cuts_light: bool  # False: its shadow only comes close to the light's edge
    share_cut: float  # of the pupil's area, that this rim's shadow covers

    @property
    def mtf_error(self) -> float:
        """About the most the MTF can be off by; infinite under ``FAR_LARGER_BELOW``."""
        return _errors(self.fresnel_number)[0]

    @property
    def strehl_error(self) -> float:
        """About the most the Strehl ratio can be off by; infinite under ``FAR_LARGER_BELOW``."""
        return _errors(self.fresnel_number)[1]


def diffracting_rims(state: OpticalState, lights: Sequence[AnyField]) -> list[list[DiffractingRim]]:
    """For each light (a field of ``state``, or one like it), the rims whose own diffraction
    the PSF, the Strehl ratio and the MTF leave out (see the module docstring), the one with the
    fewest zones first: at most one for each element. One trace of 219 rays a light: about
    3 ms for a bench of a few lenses, 0.1 to 0.2 s where the light is aimed at a stop inside an
    objective of many surfaces.

    Empty for a light with nothing to judge by: no lens on the bench, or a chief ray that
    does not reach the image.
    """
    lights = list(lights)
    if not state.focusing_elements or not lights:
        return [[] for _ in lights]
    optic = build_optic(state)
    grid_x, grid_y = grid_pupil()
    pupil_x = np.concatenate([[0.0, NEAR_CHIEF, 0.0], grid_x])
    pupil_y = np.concatenate([[0.0, 0.0, NEAR_CHIEF], grid_y])
    bundles, _unaimable = launch_fields_reporting(state, lights, optic, pupil_x, pupil_y)
    with apertures_seen_through(optic) as crossings:
        optic.surfaces.trace(join_rays(bundles))
    # (surfaces, rays, 3): where each ray met each surface, in the system's coordinates.
    points = np.stack([np.asarray(getattr(optic.surfaces, axis), float) for axis in "xyz"], axis=-1)
    at_first_lens = first_lens_landing(state, optic)
    pupil_mm = exit_pupil_distance_mm(state)
    with_aperture = [
        number
        for number, surface in enumerate(optic.surfaces.surfaces)
        if surface.aperture is not None
    ]
    # No rim at all; or a surface traced twice, or not at all.
    if not crossings or len(crossings) != len(with_aperture):
        return [[] for _ in lights]
    per_light = pupil_x.size
    found = []
    for number, light in enumerate(lights):
        own = slice(number * per_light, (number + 1) * per_light)
        shadows = _shadows([_of_rays(crossing, own) for crossing in crossings])
        lit = np.logical_and.reduce([shadow.inside for shadow in shadows], axis=0)
        radius_mm = _summed_radius_mm(
            state, light, points[:, own], lit, at_first_lens, own.start, pupil_mm
        )
        zones = _fresnel_numbers(optic, points[:, own], light.wavelength_nm, radius_mm)
        rims: dict[int, DiffractingRim] = {}
        for place, (surface, shadow) in enumerate(zip(with_aperture, shadows)):
            rim = _judged(state, surface, shadow, shadows[:place], lit, zones[surface])
            if rim is not None:
                rims[rim.element_index] = _together(rims.get(rim.element_index, rim), rim)
        found.append(sorted(rims.values(), key=lambda rim: rim.fresnel_number))
    return found


def rim_notes(state: OpticalState, lights: Sequence[AnyField], quantity: str = "mtf") -> list[str]:
    """One sentence for a result of ``lights`` (one field at its wavelengths, or the angles of
    a sweep): which rims' own diffraction it leaves out and about how large the error can be.
    Empty where there is none, and within ``without_rim_notes``. ``quantity``: "mtf", "psf"
    (the PSF and its Strehl ratio) or "strehl" (the Strehl ratio of a sweep, where it holds for
    some of the angles)."""
    if _left_out.get():
        return []
    worst: dict[int, DiffractingRim] = {}
    for rims in diffracting_rims(state, lights):
        for rim in rims:
            worst[rim.element_index] = _together(worst.get(rim.element_index, rim), rim)
    if not worst:
        return []
    return [note_text(sorted(worst.values(), key=lambda rim: rim.fresnel_number), quantity)]


def _together(one: DiffractingRim, other: DiffractingRim) -> DiffractingRim:
    """Two findings for one element (its two faces, or two fields) as one: the fewest zones,
    and cutting the light if either does."""
    return replace(
        one,
        fresnel_number=min(one.fresnel_number, other.fresnel_number),
        cuts_light=one.cuts_light or other.cuts_light,
        share_cut=max(one.share_cut, other.share_cut),
    )


def note_text(rims: Sequence[DiffractingRim], quantity: str = "mtf") -> str:
    """The sentence of ``rim_notes`` for these rims, the one with the fewest zones first."""
    first = rims[0]
    names = _listed(
        [
            f"{'the rim' if rim.is_lens else 'the edge'} of {rim.name} (element {rim.element_index})"
            for rim in rims[:3]
        ]
    )
    if len(rims) > 3:
        names += f" and {len(rims) - 3} more"
    several = len(rims) > 1
    if any(rim.cuts_light for rim in rims):
        what = "cut the light" if several else "cuts the light"
    else:
        what = "come close to the light's edge" if several else "comes close to the light's edge"
    start = (
        f"At some of the angles {names}" if quantity == "strehl" else names[0].upper() + names[1:]
    )
    text = (
        f"{start} {what} far from the pupil (Fresnel number {_rounded(first.fresnel_number)}). "
        f"{'Their' if several else 'Its'} {LEFT_OUT}: "
    )
    mtf_error, strehl_error = _errors(first.fresnel_number)
    if not np.isfinite(mtf_error):
        _, mtf_error, strehl_error = ERROR_BANDS[-1]
        most = mtf_error if quantity == "mtf" else strehl_error
        return text + (
            f"the {_QUANTITY[quantity]} can be more than {most:g} off (the PSF was 0.17 of its "
            "peak off in a test)"
        )
    if quantity == "mtf":
        return text + f"the MTF can be about {mtf_error:g} off"
    return text + f"the Strehl ratio can be about {strehl_error:g} off"


LEFT_OUT = "own diffraction is left out"  # in every sentence of ``note_text``, and no other note


def is_rim_note(note: str) -> bool:
    """True for a sentence of ``rim_notes`` among a result's notes."""
    return LEFT_OUT in note


_QUANTITY = {"mtf": "MTF", "psf": "PSF and the Strehl ratio", "strehl": "Strehl ratio"}


def _errors(fresnel_number: float) -> tuple[float, float]:
    """About the most the MTF and the Strehl ratio can be off by for a rim of this Fresnel
    number (``ERROR_BANDS``); infinite under ``FAR_LARGER_BELOW``."""
    for at_least, mtf_error, strehl_error in ERROR_BANDS:
        if fresnel_number >= at_least:
            return mtf_error, strehl_error
    return float("inf"), float("inf")


def _rounded(fresnel_number: float) -> str:
    """A Fresnel number to two figures, as text."""
    if fresnel_number < 10.0:
        return f"{fresnel_number:.1f}"
    return f"{float(f'{fresnel_number:.2g}'):.0f}"


def _listed(names: list[str]) -> str:
    """ "A", "A and B" or "A, B and C"."""
    if len(names) < 3:
        return " and ".join(names)
    return ", ".join(names[:-1]) + " and " + names[-1]


@dataclass(frozen=True)
class _Shadow:
    """Where one rim lets the light of one field by, over the pupil and a little beyond:
    ``inside`` (spokes x radii, True where it does), at the radii ``_spoke_radii()``."""

    aperture: object
    inside: np.ndarray


def _of_rays(crossing: Crossing, rays: slice) -> Crossing:
    """``crossing`` for some of the trace's rays."""
    return Crossing(crossing.aperture, crossing.x[rays], crossing.y[rays])


def _spoke_radii() -> np.ndarray:
    """The pupil radii at which a spoke is sampled: from the middle to ``BEYOND_PUPIL`` past
    the edge, the edge itself among them."""
    steps = round(4 * STEPS_ALONG_SPOKE * (1.0 + BEYOND_PUPIL))
    return np.arange(steps + 1) / (4.0 * STEPS_ALONG_SPOKE)


def _shadows(crossings: list[Crossing]) -> list[_Shadow]:
    """Each rim's ``_Shadow``, from where one field's rays (the chief ray, the two near it, then
    the grid) crossed it. Along each spoke the crossing point is a cubic in the pupil radius,
    fitted to the chief ray and the spoke's rays. A spoke with a ray that met no surface
    (beyond a rim it can miss the next lens) is taken as let by: nothing is known there."""
    ring_radii = np.concatenate([[0.0], np.sqrt(unit_nodes(GRID_RINGS))])
    radii = _spoke_radii()
    # Least squares for the cubic's coefficients, and the cubic at the sampled radii.
    fit = np.linalg.pinv(np.vander(ring_radii, 4))
    sample = np.vander(radii, 4)
    shadows = []
    for crossing in crossings:
        inside = np.ones((SPOKES, radii.size), dtype=bool)
        along = []
        for values in (crossing.x, crossing.y):
            on_spokes = values[_LEADING:].reshape(SPOKES, GRID_RINGS)
            with_chief = np.column_stack([np.full(SPOKES, values[0]), on_spokes])
            along.append(with_chief @ fit.T @ sample.T)
        known = np.isfinite(along[0]).all(axis=1) & np.isfinite(along[1]).all(axis=1)
        if known.any():
            inside[known] = np.asarray(
                crossing.aperture.contains(along[0][known], along[1][known]), dtype=bool
            )
        shadows.append(_Shadow(crossing.aperture, inside))
    return shadows


def _summed_radius_mm(
    state: OpticalState,
    light: AnyField,
    points: np.ndarray,
    lit: np.ndarray,
    at_first_lens: list[tuple[np.ndarray, float]],
    first_ray: int,
    pupil_mm: float | None,
) -> float:
    """The radius (mm) of the sphere the PSF and the MTF sum this light from, as
    ``wavefront`` chooses it (``summed_sphere.summed_radius_mm``), from the grid rays that get
    through; NaN if it cannot be told (no chief ray, or no ray through)."""
    image, before = points[-1], points[-2]
    heading = image - before
    length = np.linalg.norm(heading, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        directions = heading / length[:, None]
    # A grid ray gets through if every rim lets by the sample of its spoke nearest to it.
    radii = _spoke_radii()
    nearest = np.abs(radii[None, :] - np.sqrt(unit_nodes(GRID_RINGS))[:, None]).argmin(axis=1)
    through = np.zeros(points.shape[1], dtype=bool)
    through[_LEADING:] = lit[:, nearest].ravel()
    through &= np.isfinite(image).all(axis=1) & np.isfinite(directions).all(axis=1)
    if not np.isfinite(directions[0]).all() or not through.any():
        return float("nan")
    chief_cosine = float(directions[0, 2])
    if pupil_mm is None or chief_cosine == 0.0:
        pupil_mm = float("inf")
    cut_at_pupil = first_lens_cuts(at_first_lens, first_ray + np.flatnonzero(through))
    return summed_radius_mm(
        state,
        light,
        (image[0], image[through], directions[through]),
        pupil_mm,
        chief_cosine,
        cut_at_pupil,
    )


def _fresnel_numbers(
    optic: Optic, points: np.ndarray, wavelength_nm: float, radius_mm: float
) -> np.ndarray:
    """The Fresnel number of a rim on each surface of ``optic`` for one field (see the module
    docstring), from where its chief ray and the two rays near it (``points``'s first three)
    met the surfaces; ``radius_mm`` is that of the sphere the light is summed from, about the
    chief ray's image point. Infinite on the pupil; NaN where it cannot be told."""
    count = points.shape[0]
    chief = points[:, 0]
    wavelength_um = wavelength_nm * 1e-3
    indices = np.array(
        [
            float(np.ravel(np.asarray(surface.material_post.n(wavelength_um), dtype=float))[0])
            for surface in optic.surfaces.surfaces[:-1]
        ]
    )
    lambdas = np.zeros(count)
    with np.errstate(invalid="ignore", divide="ignore"):
        steps = chief[1:] - chief[:-1]
        lengths = np.linalg.norm(steps, axis=1)
        headings = steps / lengths[:, None]
        for ray in (1, 2):
            # The ray's height above the chief ray at each end of each gap, across the chief
            # ray: along the ray's own line through the gap, to the plane across the chief ray
            # (a tilted surface, a fold mirror's, is met at another distance along it).
            ray_steps = points[1:, ray] - points[:-1, ray]
            along = np.einsum("ij,ij->i", ray_steps, headings)

            def across(offset: np.ndarray) -> np.ndarray:
                return (
                    offset - ray_steps * (np.einsum("ij,ij->i", offset, headings) / along)[:, None]
                )

            at_start = across(points[:-1, ray] - chief[:-1])
            at_end = across(points[1:, ray] - chief[1:])
            at_start, at_end = at_start / NEAR_CHIEF, at_end / NEAR_CHIEF
            # Y / y grows by this along each gap (over the wavelength).
            growth = lengths / (indices * np.einsum("ij,ij->i", at_start, at_end))
            growth[lengths == 0.0] = 0.0
            # What happens inside a black box is not known: nor is N for a rim beyond one.
            growth[[is_black_box(surface) for surface in optic.surfaces.surfaces[:-1]]] = np.nan
            # From the pupil back to the last surface in front of the image: the pupil is
            # ``radius_mm`` in front of the image along the chief ray, on the last gap's line.
            slope = (at_end[-1] - at_start[-1]) / lengths[-1]
            distance = radius_mm - lengths[-1]  # from the pupil on to that surface
            if np.isfinite(distance):
                at_pupil = at_start[-1] - distance * slope
                ratio = distance / (indices[-1] * float(at_pupil @ at_start[-1]))
                if distance == 0.0:
                    ratio = 0.0
            else:  # a pupil at infinity (telecentric): the limit
                ratio = -1.0 / (indices[-1] * float(slope @ at_start[-1]))
            ratios = np.full(count, np.nan)
            ratios[-2] = ratio
            for surface in range(count - 3, -1, -1):
                ratios[surface] = ratios[surface + 1] - growth[surface]
            lambdas = np.maximum(lambdas, np.abs(ratios) * wavelength_nm * 1e-6)
    with np.errstate(divide="ignore"):
        zones = 1.0 / lambdas
    zones[-1] = np.nan  # the image itself
    return zones


def _judged(
    state: OpticalState,
    surface: int,
    shadow: _Shadow,
    earlier: list[_Shadow],
    lit: np.ndarray,
    fresnel_number: float,
) -> DiffractingRim | None:
    """The rim on ``surface`` as a ``DiffractingRim`` if it cuts the field's light or comes
    within 1 / sqrt(N) pupil radii of its edge with N below ``LARGEST_FRESNEL_NUMBER``; else
    None. It cuts what the rims in front of it (``earlier``) let by and it does not. ``lit``:
    where every rim lets the light by."""
    if not fresnel_number < LARGEST_FRESNEL_NUMBER:  # also NaN
        return None
    radii = _spoke_radii()
    in_pupil = radii <= 1.0
    lit = lit & in_pupil
    if not lit.any():
        return None
    reaches = np.logical_and.reduce([np.ones_like(lit)] + [each.inside for each in earlier], axis=0)
    cut = ~shadow.inside & reaches & in_pupil
    cuts = bool(cut.any())
    if not cuts:
        # Its shadow just beyond the light's edge along a spoke: within reach of its fringes.
        reach = min(1.0 / np.sqrt(max(fresnel_number, 1e-9)), BEYOND_PUPIL)
        outermost = lit.shape[1] - 1 - np.argmax(lit[:, ::-1], axis=1)
        edge = np.where(lit.any(axis=1), radii[outermost], np.nan)
        beyond = (radii[None, :] > edge[:, None]) & (radii[None, :] <= edge[:, None] + reach)
        if not (beyond & ~shadow.inside).any():
            return None
    # The area of pupil each sample stands for: its radius times the step.
    area = np.where(in_pupil, radii, 0.0)[None, :] * np.ones((SPOKES, 1))
    element_index = _element_of(state, surface)
    if element_index is None:
        return None
    return DiffractingRim(
        element_index,
        state.elements[element_index].name,
        isinstance(state.elements[element_index], PlacedLens),
        float(fresnel_number),
        cuts,
        float(np.sum(area * cut) / np.sum(area)),
    )


def _element_of(state: OpticalState, surface: int) -> int | None:
    """The element surface number ``surface`` belongs to; None for the image's."""
    for index in range(len(state.elements)):
        first, last = state.surface_range(index)
        if first <= surface <= last:
            return index
    return None
