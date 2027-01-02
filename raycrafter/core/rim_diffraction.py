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
back and a scanner need nothing of their own. The heights and Lambda are 2 x 2 matrices, for
light that a cylindrical lens or a slanted surface narrows in one direction; the direction in
which the shadow moves most counts. The pupil is the sphere the light is summed from, so off
the axis, where the field's own pupil can lie elsewhere, N is that of the cut as it is made
(45 on ``fold_periscope`` at 2 degrees, whose own pupil is 2 mm further from the image: 48).
Nothing is known in front of a lens that stands exactly in a focus.

**Which rims.** One that cuts the field's light, or whose shadow comes within 1 / sqrt(N) pupil
radii of the light's edge (a rim that only touches the beam was 0.011 off in MTF on
``fold_twinkle_tube_lens``), with N below ``LARGEST_FRESNEL_NUMBER``. Where each rim's shadow
lies is read from the grid of ``grid_trace`` (its rays go on through every rim), with a cubic
along each spoke, which also carries it a little way beyond the pupil.

**How large the error is** (``ERROR_BANDS``): the most found in a sweep of one round rim at
each N, 210 combinations of its size (from half the beam's), its place and up to a wave of
defocus and of spherical aberration, carried to the rim and back by Fresnel's integral. The
largest are for a rim just the size of the beam and a whole wave; half the cases are below a
quarter of them. #581's own sweep gave 0.033, 0.022, 0.013, 0.011 and 0.005 in the MTF at 50,
100, 200, 400 and 800, and its designs, at 35 to 49, up to 0.025 in the MTF and 0.015 in the
Strehl ratio. Where less than a quarter of the light is left, that is smaller than the pupil N
is counted in, and the bands are read at a lower N. Under ``NOT_BOUNDED_BELOW`` the note gives
only what tests showed.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, replace

import numpy as np
from optiland.optic import Optic

from raycrafter.core.black_box import is_black_box
from raycrafter.core.compiled_trace import trace_through
from raycrafter.core.grid_trace import Crossing, apertures_seen_through, grid_pupil
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.overlays import exit_pupil_distance_mm
from raycrafter.core.pupil_grid_map import GRID_RINGS, SPOKES, unit_nodes
from raycrafter.core.ray_launch import join_rays, launch_fields_reporting
from raycrafter.core.state import AnyField, OpticalState
from raycrafter.core.summed_sphere import first_lens_cuts, first_lens_landing, summed_radius_mm

# A rim that cuts the light with more zones than this is at most about 0.003 off in the MTF (one
# just the size of the beam, 0.008).
LARGEST_FRESNEL_NUMBER = 1000.0
# With fewer zones than this no limit is given, only ``ERRORS_IN_TESTS``.
NOT_BOUNDED_BELOW = 30.0
# The largest error of the MTF and of the Strehl ratio for at least this many zones (module
# docstring), rounded up.
ERROR_BANDS = (
    (800.0, 0.01, 0.015),
    (400.0, 0.015, 0.02),
    (200.0, 0.02, 0.03),
    (100.0, 0.03, 0.05),
    (50.0, 0.05, 0.08),
    (40.0, 0.06, 0.09),
    (NOT_BOUNDED_BELOW, 0.07, 0.12),
)
# The least and the most found under ``NOT_BOUNDED_BELOW``: on ``send_light_back_tilted`` (17
# zones, #581), and in the sweep at 10.
ERRORS_IN_TESTS = {"mtf": "0.005 to 0.2", "psf": "0.01 to 0.6", "strehl": "0.01 to 0.6"}
# With less than this share of the light left the bands are read at a lower N, in proportion.
SMALL_SHARE_LEFT = 0.25
# The pupil radius of the two rays that give the beam's width along the path: near the chief
# ray, so that no rim stops them, and far enough for the width to be well above rounding.
NEAR_CHIEF = 0.1
# How far beyond the pupil's edge (pupil radii) a rim's shadow is looked for: the cubic along
# a spoke is not trusted farther.
BEYOND_PUPIL = 0.35
STEPS_ALONG_SPOKE = 20  # samples of a spoke for each 0.25 pupil radii
# A pupil at infinity (telecentric) is taken as this far from the image.
TELECENTRIC_MM = 1e9
# Rays this close (mm) to the chief ray are in a focus: less than rounding allows to divide by.
IN_FOCUS_MM = 1e-5
SAME_DIRECTION = 1e-9  # slopes no more different than this are of one straight line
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
    fresnel_number: float
    cuts_light: bool  # False: its shadow only comes close to the light's edge
    share_cut: float  # of the pupil's area, that this rim's shadow covers
    share_left: float  # of the pupil's area, that every rim lets by

    @property
    def mtf_error(self) -> float:
        """About the most the MTF can be off by; infinite where no limit is known."""
        return self._errors()[0]

    @property
    def strehl_error(self) -> float:
        """About the most the Strehl ratio can be off by; infinite where no limit is known."""
        return self._errors()[1]

    def _errors(self) -> tuple[float, float]:
        """The largest error of the MTF and of the Strehl ratio (``ERROR_BANDS``)."""
        zones = self.fresnel_number * min(1.0, self.share_left / SMALL_SHARE_LEFT)
        for at_least, mtf_error, strehl_error in ERROR_BANDS:
            if zones >= at_least:
                return mtf_error, strehl_error
        return float("inf"), float("inf")


def diffracting_rims(state: OpticalState, lights: Sequence[AnyField]) -> list[list[DiffractingRim]]:
    """For each light (a field of ``state``, or one like it), the rims whose own diffraction
    the PSF, the Strehl ratio and the MTF leave out (see the module docstring), the one with the
    fewest zones first: at most one for each element. One trace of 219 rays a light: about
    4 ms for a bench of a few lenses, 0.1 to 0.2 s where the light is aimed at a stop inside an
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
        trace_through(optic, join_rays(bundles))
    # (surfaces, rays, 3): where each ray met each surface, in the system's coordinates.
    points = np.stack([np.asarray(getattr(optic.surfaces, axis), float) for axis in "xyz"], axis=-1)
    for number, surface in enumerate(optic.surfaces.surfaces):
        # An objective in a wrong medium records its rays at its front, where they have narrowed.
        turned_at = getattr(surface.interaction_model, "turned_at", None)
        if turned_at is not None:
            system = surface.geometry.cs
            points[number] = turned_at.T + [float(system.x), float(system.y), float(system.z)]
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
        share_left=min(one.share_left, other.share_left),
    )


def note_text(rims: Sequence[DiffractingRim], quantity: str = "mtf") -> str:
    """The sentence of ``rim_notes`` for these rims, the one with the fewest zones first."""
    names = [f"{rim.name} (element {rim.element_index})" for rim in rims[:3]]
    if len(rims) > 3:
        names.append(f"{len(rims) - 3} more")
    several = len(rims) > 1
    if all(rim.cuts_light for rim in rims):
        what = "which cut the light" if several else "which cuts the light"
    elif any(rim.cuts_light for rim in rims):
        what = "which cut the light or nearly do"
    else:
        what = "which the light only just passes"
    errors = [rim.mtf_error if quantity == "mtf" else rim.strehl_error for rim in rims]
    if np.isfinite(errors).all():
        size = f"by up to about {max(errors):g}, usually less"
    else:
        size = f"by {ERRORS_IN_TESTS[quantity]} in tests"
    result, number = _RESULTS[quantity]
    return (
        f"{result} {LEFT_OUT}{'s' if several else ''} of {_listed(names)}, {what}: "
        f"{number} can be off, {size} (Fresnel number {_rounded(rims[0].fresnel_number)})"
    )


# What leaves the diffraction out, and what is off, for each ``quantity``.
_RESULTS = {
    "mtf": ("The MTF", "it"),
    "psf": ("The PSF", "its Strehl ratio"),
    "strehl": ("At some of the angles the Strehl ratio", "it"),
}
LEFT_OUT = "leaves out the diffraction at the edge"  # in every such sentence, and no other note


def is_rim_note(note: str) -> bool:
    """True for a sentence of ``rim_notes`` among a result's notes."""
    return LEFT_OUT in note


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
    fitted to the chief ray and the spoke's rays. A ray that misses a surface (one beyond a
    rim, or beside a steep lens) tells nothing from there on: the cubic then goes through those
    farther in (a parabola or a line through fewer than four). With the chief ray alone
    the spoke is taken as let by."""
    ring_radii = np.concatenate([[0.0], np.sqrt(unit_nodes(GRID_RINGS))])
    radii = _spoke_radii()
    shadows = []
    for crossing in crossings:
        inside = np.ones((SPOKES, radii.size), dtype=bool)
        along = []
        for values in (crossing.x, crossing.y):
            on_spokes = values[_LEADING:].reshape(SPOKES, GRID_RINGS)
            with_chief = np.column_stack([np.full(SPOKES, values[0]), on_spokes])
            along.append(with_chief)
        met = np.isfinite(along[0]) & np.isfinite(along[1])
        # How many rays of each spoke, from the middle out, met the surface.
        reached = np.where(met.all(axis=1), met.shape[1], np.argmin(met, axis=1))
        for count in np.unique(reached[reached > 1]):
            spokes = reached == count
            carry = _carried_along_a_spoke(int(count), ring_radii, radii)
            inside[spokes] = np.asarray(
                crossing.aperture.contains(*(each[spokes, :count] @ carry.T for each in along)),
                dtype=bool,
            )
        shadows.append(_Shadow(crossing.aperture, inside))
    return shadows


def _carried_along_a_spoke(count: int, ring_radii: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """What takes the values at the first ``count`` of ``ring_radii`` to those at ``radii``: the
    least squares cubic through them, or a curve of lower degree through fewer than four."""
    terms = min(count, 4)
    fit = np.linalg.pinv(np.vander(ring_radii[:count], terms))
    return np.vander(radii, terms) @ fit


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
    chief ray's image point. Infinite on the pupil, 0 in a focus; NaN where it cannot be told."""
    zones = np.full(points.shape[0], np.nan)
    if not np.isfinite(points[:, :_LEADING]).all() or np.isnan(radius_mm):
        return zones
    gaps = _gaps(optic, points, wavelength_nm)
    after = gaps[-1]  # the gap behind the surface in hand that has a length
    if after.length_mm == 0.0:
        return zones
    # The shadow's shift is known at one place (``far``) on each straight line of the light:
    # first at the pupil, where it is 0 and which is ``radius_mm`` in front of the image.
    to_far_mm = after.length_mm - min(radius_mm, TELECENTRIC_MM)
    far = after.at_start + to_far_mm * after.slope
    known = np.zeros((2, 2))
    shift = known - _growth(after.at_start, far, to_far_mm, after.index_per_mm)
    zones[-2] = _zones(shift)
    for surface in range(len(gaps) - 2, -1, -1):
        gap = gaps[surface]
        if gap.length_mm != 0.0:
            if gap.runs_on_in(after):
                to_far_mm += gap.length_mm
            else:  # the light bends here: a new line, with the shift known at its far end
                known = shift if np.isfinite(shift).all() else np.full((2, 2), np.nan)
                far, to_far_mm = gap.at_end, gap.length_mm
            shift = known - _growth(gap.at_start, far, to_far_mm, gap.index_per_mm)
            after = gap
        zones[surface] = _zones(shift)
    return zones


@dataclass(frozen=True)
class _Gap:
    """The light between two surfaces. ``at_start`` and ``at_end`` (2 x 2, mm): how far the two
    rays near the chief ray are from it at each end, across it, scaled to the pupil's edge; a
    column for each ray."""

    at_start: np.ndarray
    at_end: np.ndarray
    length_mm: float  # along the chief ray
    index_per_mm: float  # the medium's index over the wavelength; NaN inside a black box
    heading: np.ndarray  # the chief ray's direction

    @property
    def slope(self) -> np.ndarray:
        """How fast the two rays part from the chief ray along it."""
        return (self.at_end - self.at_start) / self.length_mm

    def runs_on_in(self, after: _Gap) -> bool:
        """True if the light goes on into the gap ``after`` in one straight line, as through an
        aperture. Such gaps are taken as one: where the rays come to a focus on the surface
        between them the shift is endless, and in front of it an ordinary number again."""
        return (
            self.index_per_mm == after.index_per_mm
            and np.abs(self.heading - after.heading).max() < SAME_DIRECTION
            and np.abs(self.slope - after.slope).max() < SAME_DIRECTION
        )


def _gaps(optic: Optic, points: np.ndarray, wavelength_nm: float) -> list[_Gap]:
    """The ``_Gap`` behind each surface but the image, from where the chief ray and the two rays
    near it (``points``'s first three) met the surfaces."""
    gaps = []
    for number, surface in enumerate(optic.surfaces.surfaces[:-1]):
        start, end = points[number, :_LEADING], points[number + 1, :_LEADING]
        step = end[0] - start[0]
        length_mm = float(np.linalg.norm(step))
        if length_mm == 0.0:
            gaps.append(_Gap(np.eye(2), np.eye(2), 0.0, np.nan, step))
            continue
        heading = step / length_mm
        ray_steps = end[1:] - start[1:]
        along = ray_steps @ heading
        # Two directions across the chief ray, the first of them square to the axis it is
        # farthest from.
        first = np.cross(heading, np.eye(3)[np.argmin(np.abs(heading))])
        first /= np.linalg.norm(first)
        axes = np.array([first, np.cross(heading, first)])

        def across(offsets: np.ndarray) -> np.ndarray:
            """``offsets`` of the two rays from the chief ray, carried along each ray's own line
            to the plane across the chief ray (a tilted surface is met elsewhere on it)."""
            carried = offsets - ray_steps * ((offsets @ heading) / along)[:, None]
            return axes @ carried.T / NEAR_CHIEF

        # What happens inside a black box is not known: nor is N for a rim beyond one.
        index = np.nan
        if not is_black_box(surface):
            index = float(np.ravel(surface.material_post.n(wavelength_nm * 1e-3))[0])
        gaps.append(
            _Gap(
                across(start[1:] - start[0]),
                across(end[1:] - end[0]),
                length_mm,
                index / (wavelength_nm * 1e-6),
                heading,
            )
        )
    return gaps


def _growth(
    at_start: np.ndarray, at_end: np.ndarray, length_mm: float, index_per_mm: float
) -> np.ndarray:
    """How much the shadow's shift (pupil radii, for a tilt of a wave per pupil radius) grows
    along a stretch of straight light: wavelength x L / (n y1 y2), with y1 and y2 as 2 x 2
    matrices so that light of two widths, or two foci, is right in every direction (a
    cylindrical lens). Endless if either end is in a focus."""
    start_area, end_area = _determinant(at_start), _determinant(at_end)
    for heights, area in ((at_start, start_area), (at_end, end_area)):
        if abs(area) <= IN_FOCUS_MM * np.abs(heights).max():
            return np.full((2, 2), np.inf)
    # inverse(at_start) @ transpose(inverse(at_end)), written out: it is needed for every gap.
    (xx, xy), (yx, yy) = at_start
    adjugate_start = np.array([[yy, -xy], [-yx, xx]])
    (xx, xy), (yx, yy) = at_end
    adjugate_end = np.array([[yy, -xy], [-yx, xx]])
    products = adjugate_start @ adjugate_end.T
    return length_mm / index_per_mm / (start_area * end_area) * products


def _determinant(matrix: np.ndarray) -> float:
    """The determinant of a 2 x 2 matrix."""
    return float(matrix[0, 0] * matrix[1, 1] - matrix[0, 1] * matrix[1, 0])


def _zones(shift: np.ndarray) -> float:
    """The Fresnel number of a rim whose shadow shifts by ``shift``: in the direction in which
    it moves most."""
    if np.isnan(shift).any():
        return float("nan")
    if np.isinf(shift).any():
        return 0.0
    largest = float(np.linalg.norm(shift, 2))
    return 1.0 / largest if largest > 0.0 else float("inf")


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
        float(fresnel_number),
        cuts,
        float(np.sum(area * cut) / np.sum(area)),
        float(np.sum(area * lit) / np.sum(area)),
    )


def _element_of(state: OpticalState, surface: int) -> int | None:
    """The element surface number ``surface`` belongs to; None for the image's."""
    for index in range(len(state.elements)):
        first, last = state.surface_range(index)
        if first <= surface <= last:
            return index
    return None
