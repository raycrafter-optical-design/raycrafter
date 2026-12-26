"""The diffraction MTF of a field, from RayCrafter's own rays (#174).

The MTF comes from the wavefronts RayCrafter traces itself (``wavefront.trace_wavefronts``),
so it follows the field's offset, a pivot in front of the first lens, fold mirrors, the scan
mirror, the beam profile and whatever the lens rims and apertures cut. Each wavelength's
optical transfer function (OTF) is the autocorrelation of its pupil in direction cosines
(l, m): at spatial frequency f the pupil is laid over itself, shifted by wavelength x f. The
cosines are those of the wavelets from the reference sphere to the image point, as the PSF's
(``PupilWave.mtf_cosines``): a pupil point at height h is at h / R, R being the sphere's radius
(exit pupil to image plane), so far from focus the frequencies follow h / R, as Zemax's Huygens
MTF does, not the rays' angles h / f' (#558). At focus the two agree. Where that
sphere does not give the light, both are summed from another one, or a plane
(``summed_sphere.summed_radius_mm``). On a curved image the cosines are along
the axes of the image surface's tangent plane at the chief ray's point (``PupilWave.tangent``,
#570), where a detector is: the frequencies along the tilt scale by cos(chief ray, normal) over
cos(chief ray, z) against the plane across the axis, those across it do not. The pupil's amplitude conserves energy
(``pupil_density``, #236): the beam's own profile over sqrt(J), J being how far the rays of its
even grid spread in (l, m). It is
even in (l, m) for a system with constant J, and it is not for an ideal lens at high NA. All
phases refer to one point of the image plane, so OTFs of several wavelengths add as complex
numbers, with their lateral colour (``polychromatic.compute_polychromatic_mtf``, which shares
the code here). Rays traced on the edge of the light take the pupil out to it
(``with_pupil_edge``): round the pupil's edge where no rim cuts it (#480), on the rim where one
does (#579). On the grid the pupil is resampled on, a cell that edge cuts counts for the share
of it inside (``PupilSamples.share``): counted whole or not at all by where its centre lay,
a straight side along the grid moved by up to half a cell, and a rectangular pupil's MTF was
0.004 off at 129 rays. The MTF is the size of the OTF; the diffraction limit is the same pupil
without any phase.

Where the rays do not sample the wavefront, as far from focus, the MTF is worked out frequency by
frequency (``_by_frequency``, ``shifted_pupil``, #440), at more and lower frequencies. Where the
aberrations are too large for that too, the geometric MTF is given in its place
(``geometric_mtf``, #551), times the same diffraction limit; it can also be asked for anywhere
(``compute_mtf(geometric=True)``). ``MtfResult.geometric`` says which it is.

By default the curves are given at ``MTF_FREQUENCIES`` even frequencies from 0 to the cutoff, and
between them where straight lines would leave the curve (``mtf_points``, #440). The geometric
MTF's, and those far from focus, stop where the curves have faded
(``geometric_mtf.frequencies``). A caller may give its own
(``frequencies``, e.g. those of another program's MTF): each is then worked out at that very
frequency, not interpolated (``_at_frequencies``, #578). Beyond the cutoff the MTF is 0.

This is not in ``analysis`` because it asks ``availability``, which uses ``analysis``, whether
there is an image. It has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cached_property, partial
from typing import NamedTuple

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import ConvexHull, QhullError, cKDTree

from raycrafter.core import geometric_mtf, mtf_points, obstructions, shifted_pupil
from raycrafter.core.availability import COLLIMATED_MTF_REASON
from raycrafter.core.cylinder_wavefront import (
    LARGEST_PHASE_CURVATURE_WAVES,
    MIN_FRESNEL_NUMBER,
    NOT_FOCUSED_REASON,
    QuadraticPart,
    is_product_resolved,
    largest_phase_curvature_waves,
    resolved_shift_count,
)
from raycrafter.core.light_guide import light_guide_reason
from raycrafter.core.pupil_density import grid_holes
from raycrafter.core.pupil_wave import FOCUS_SHRINK, LARGEST_PHASE_STEP_WAVES, PupilWave
from raycrafter.core.state import AnyField, OpticalState
from raycrafter.core.wavefront import (
    NO_IMAGE_REASON,
    trace_pupil_points,
    trace_rim_edges,
    trace_wavefronts,
)

MTF_PUPIL_SAMPLES = 129  # rays across the pupil
# Where an obstruction's shadow leaves the light a thin ring (#480), the interpolated pupil
# rounds the shadow's edge over a cell, which matters more the fewer samples the ring is wide:
# the grid is then traced again finer, for at least this many samples across the light
# (``light_width_samples``), and at most MOST_MTF_PUPIL_SAMPLES across the pupil. Against the
# annulus's exact MTF on a perfect lens (with the pupil's edge traced, ``with_pupil_edge``), at
# 129 samples: 0.0020 off at eps 0.5, 0.0034 at 0.66, 0.0046 at 0.75; so: 0.0019, 0.0021, 0.0022.
# Spider vanes a cell or more wide narrow the light too, and may call for it.
FEWEST_SAMPLES_ACROSS_LIGHT = 40
MOST_MTF_PUPIL_SAMPLES = 385  # 0.4 s for one wavelength, against 0.05 s at 129
# Rays traced on the edge of a pupil no rim cuts, for each sample across it (``with_pupil_edge``):
# some 0.8 of a grid step apart. A cut pupil's are found on the grid's lattice instead (#579).
EDGE_RAYS_PER_SAMPLE = 4
EDGE_RADIUS = 1.0 - 1e-9  # of the pupil: just inside, so that the stop's own rim lets them by
MTF_FREQUENCIES = 101  # from 0 to the highest cutoff; ``mtf_points`` may add some between
# With a cylindrical lens the pupil seen from the image may be far narrower one way than the
# other (near a telecentric section, ``cylinder_wavefront``): the resampled grid is then made finer
# along the narrow way, to at least this many samples across it (``_resampled_pupil``).
FEWEST_SAMPLES_ACROSS = 32
# The pupil is resampled this many times more finely than the step between frequencies.
PUPIL_OVERSAMPLING = 2
# A frequency below the default step is worked out on a finer grid, whose samples grow as the
# square of how far below it is. It is worked out in strips of rows of about this many samples,
# so the memory does not grow with it: in one piece it took gigabytes (#440). Neither a
# shorter strip nor a longer one is faster.
STRIP_SAMPLES = 500_000
# So that the time does not grow without end either, below 1 / FINEST_GRID of the default step
# (a grid of 10^8 samples, some 20 s with the phase) the pupil is shifted by a part of a step, on
# a grid PART_STEP_GRID times finer than the default: within 5e-6 of the strips' values. On the
# default grid itself a part of a step is up to 2e-4 off, so higher frequencies keep their own.
FINEST_GRID = 50
PART_STEP_GRID = 10
# Where across a cell the pupil's edge cuts its share inside is sampled (``_share_inside``).
SHARE_COLUMNS = 16
LIMITS_AGREE = 0.005  # the largest difference of two diffraction limits drawn as one
# What a geometric MTF says of itself (one short line, for the window too; #551).
GEOMETRIC_NOTE = "Geometric MTF: too high near the diffraction limit"


@dataclass
class MtfResult:
    """The MTF of one field, with the diffraction limit of the light that gets through.

    The limits are those of the same pupil with no aberrations, along the tangential (y) and
    sagittal (x) axes. With no MTF the arrays are empty and ``unavailable_reason`` says why:
    no light gets through, the output is collimated, the image plane is far from any focus,
    or the aberrations are too large for a diffraction MTF. ``geometric`` is True where the
    curves are the geometric MTF (``geometric_mtf``, #551), times the diffraction limit.
    """

    frequency: np.ndarray = field(default_factory=lambda: np.empty(0))  # cycles/mm
    tangential: np.ndarray = field(default_factory=lambda: np.empty(0))
    sagittal: np.ndarray = field(default_factory=lambda: np.empty(0))
    limit_tangential: np.ndarray = field(default_factory=lambda: np.empty(0))
    limit_sagittal: np.ndarray = field(default_factory=lambda: np.empty(0))
    unavailable_reason: str = ""
    wavelengths_nm: list[float] = field(default_factory=list)  # those included
    # What the curves leave out, where a cylindrical lens's wavefront is too steep (#400), and
    # what a geometric MTF is.
    notes: list[str] = field(default_factory=list)
    geometric: bool = False
    # True where the geometric MTF is given because the aberrations are too large for the
    # diffraction MTF, which was asked for.
    instead_of_diffraction: bool = False

    @property
    def limits_agree(self) -> bool:
        """True if the two diffraction limits differ by no more than ``LIMITS_AGREE``, so that
        one curve shows both."""
        if not self.limit_tangential.size:
            return True
        return bool(np.max(np.abs(self.limit_tangential - self.limit_sagittal)) <= LIMITS_AGREE)


def compute_mtf(
    state: OpticalState,
    field_index: int | None = None,
    geometric: bool = False,
    frequencies: Sequence[float] | None = None,
) -> MtfResult:
    """The MTF of one field (default: selected) at its own wavelength, on the current image
    plane, up to the cutoff frequency (see the module docstring). With ``geometric``, the
    geometric MTF (``geometric_mtf``); without, the diffraction MTF, or the geometric one where
    the aberrations are too large for it. ``frequencies`` (cycles/mm, increasing; see
    ``checked_frequencies``) gives the curves at those frequencies instead of the default ones.

    Raises
    ------
    IndexError
        If there is no such field.
    ValueError
        If ``frequencies`` are not increasing frequencies of 0 or more.
    """
    frequencies = checked_frequencies(frequencies)
    field_index = checked_field(state, field_index)
    reason = light_guide_reason(state, "mtf")
    if reason:
        return MtfResult(unavailable_reason=reason)
    (wave,) = trace_mtf_waves(state, [state.fields[field_index]])
    if not wave.unavailable_reason and wave.is_collimated and not wave.has_image:
        return MtfResult(unavailable_reason=COLLIMATED_MTF_REASON)
    return mtf_of_waves([wave], obstructions.has_obstructions(state), geometric, frequencies)


def checked_frequencies(frequencies: Sequence[float] | None) -> np.ndarray | None:
    """``frequencies`` (cycles/mm) as an array, or None for the default ones.

    Raises
    ------
    ValueError
        If they are not a non-empty list of finite frequencies of 0 or more, each larger than
        the one before.
    """
    if frequencies is None:
        return None
    values = np.asarray(frequencies, dtype=float)
    if values.ndim != 1 or not values.size:
        raise ValueError("Give the MTF's frequencies as a list of numbers (cycles/mm)")
    if not np.all(np.isfinite(values)) or values[0] < 0.0:
        raise ValueError("The MTF's frequencies must be finite and 0 or more (cycles/mm)")
    if np.any(np.diff(values) <= 0.0):
        raise ValueError("The MTF's frequencies must increase, each larger than the one before")
    return values


def trace_mtf_waves(state: OpticalState, lights: list[AnyField]) -> list[PupilWave]:
    """The waves of the MTF, of one field at one or more wavelengths: traced on a grid of
    ``MTF_PUPIL_SAMPLES`` across the pupil, and again on a finer one where an obstruction
    leaves the light fewer than ``FEWEST_SAMPLES_ACROSS_LIGHT`` samples wide; with rays on the
    edge of the light (``with_pupil_edge``; #480, #579)."""
    traced = trace_wavefronts(state, lights, MTF_PUPIL_SAMPLES, vane_shares=True)
    samples = _samples_for_thin_light(state, traced)
    if samples > MTF_PUPIL_SAMPLES:
        traced = trace_wavefronts(state, lights, samples, vane_shares=True)
    return with_pupil_edge(state, lights, traced, samples)


def _samples_for_thin_light(state: OpticalState, traced: list[PupilWave]) -> int:
    """The rays across the pupil the MTF's grid needs, given its waves traced on a grid of
    ``MTF_PUPIL_SAMPLES``: that, or more where an obstruction leaves the light fewer than
    ``FEWEST_SAMPLES_ACROSS_LIGHT`` samples wide."""
    if not obstructions.has_obstructions(state):
        return MTF_PUPIL_SAMPLES
    widths = [
        light_width_samples(wave.row, wave.column)
        for wave in traced
        if not wave.unavailable_reason and wave.row.size
    ]
    if not widths or min(widths) >= FEWEST_SAMPLES_ACROSS_LIGHT:
        return MTF_PUPIL_SAMPLES
    wanted = math.ceil(MTF_PUPIL_SAMPLES * FEWEST_SAMPLES_ACROSS_LIGHT / max(min(widths), 1.0))
    wanted += 1 - wanted % 2  # odd, so that a ray lies on the pupil's centre
    return min(wanted, MOST_MTF_PUPIL_SAMPLES)


def with_pupil_edge(
    state: OpticalState, lights: list[AnyField], waves: list[PupilWave], samples_across: int
) -> list[PupilWave]:
    """``waves`` (of ``lights``, traced ``samples_across`` rays across), each with the same field
    traced on the edge of its light (``PupilWave.edge``), so that the interpolated pupil reaches
    the edge: the grid's outer rays lie up to a cell inside it, and without them the pupil lost
    a strip of light round the rim, by how much depending on where the edge falls among the
    rays. The waves are changed and returned.

    - A pupil no rim or aperture cuts: ``EDGE_RAYS_PER_SAMPLE`` times ``samples_across`` rays
      round the pupil's edge, one trace for all. The MTF of an annulus went up and down by 0.005
      as the grid changed by a few rays without them, and a perfect lens's was 0.0028 off at 129
      rays (0.0010 with the edge; #480).
    - A pupil a rim or an aperture cuts: rays on the edge of the light where it stops, found
      on the grid's lattice as for the RMS (``wavefront.trace_rim_edges``; not an obstruction's
      edge, which is weighed into the cells). Without, the MTFs of 10 cut fields of the
      evaluation's designs were 0.0013 to 0.0058 from converged at 129 rays across, and
      cut_cone_object_point's lay 0.006 from Zemax's Huygens MTF (0.004 with them; #579).
      0.015 to 0.05 s more a field and wavelength (more for a lens of many surfaces)."""
    uncut = [
        number
        for number, wave in enumerate(waves)
        if not wave.unavailable_reason and not wave.rays_stopped and wave.chief is not None
    ]
    if uncut:
        count = EDGE_RAYS_PER_SAMPLE * samples_across
        angle = 2.0 * np.pi * np.arange(count) / count
        edges = trace_pupil_points(
            state,
            [lights[number] for number in uncut],
            EDGE_RADIUS * np.cos(angle),
            EDGE_RADIUS * np.sin(angle),
            chiefs=[waves[number].chief for number in uncut],
        )
        for number, edge in zip(uncut, edges):
            _give_edge(waves[number], edge)
    cut = [
        number
        for number, wave in enumerate(waves)
        if not wave.unavailable_reason and wave.rays_stopped and wave.chief is not None
    ]
    if cut:
        rims = trace_rim_edges(
            state, [lights[number] for number in cut], [waves[number] for number in cut]
        )
        for number, rim in zip(cut, rims):
            if rim is not None:
                _give_edge(waves[number], rim)
    return waves


def _give_edge(wave: PupilWave, edge: PupilWave) -> None:
    """Make ``edge`` the wave's ``PupilWave.edge`` if it has light and all its rays meet the
    sphere the grid is laid out on (``PupilWave.mtf_cosines``)."""
    if not edge.unavailable_reason and edge.phase_mm.size and not edge.misses_sphere:
        wave.edge = edge


def light_width_samples(row: np.ndarray, column: np.ndarray) -> float:
    """How many samples wide the light is, given the grid places of the rays that get through:
    twice its area over its perimeter. That is the radius of a disc, and the width R - r of an
    annulus, whose MTF the interpolation gets wrong as it narrows (#480). The perimeter is the
    count of sides between lit and unlit places, times pi / 4 (what a staircase round a
    circle has over its circumference)."""
    lit = np.zeros((int(row.max()) + 3, int(column.max()) + 3), dtype=bool)
    lit[row + 1, column + 1] = True  # a border of unlit places all round
    sides = np.sum(lit[1:, :] != lit[:-1, :]) + np.sum(lit[:, 1:] != lit[:, :-1])
    return float(8.0 * np.sum(lit) / (np.pi * sides))


def mtf_of_waves(
    traced: list[PupilWave],
    obstructed: bool = False,
    geometric: bool = False,
    frequencies: np.ndarray | None = None,
) -> MtfResult:
    """The MTF of the waves of one field, one for each wavelength, together: the size of the
    mean of their OTFs. A wave with no light is left out (the result lists those included);
    with none left the result says why not.

    ``obstructed`` says the design has an obstruction (#374): only then are the holes in the
    light kept out of the resampled pupil (``_resampled_pupil``). With ``geometric``, or where
    the aberrations are too large for a diffraction MTF, it is the geometric MTF
    (``geometric_mtf``, #551) times the diffraction limit. ``frequencies`` (cycles/mm, checked by
    ``checked_frequencies``) gives the curves at those, worked out at each; None, the default
    ones."""
    waves = [wave for wave in traced if not wave.unavailable_reason]
    if not waves:
        return MtfResult(unavailable_reason=traced[0].unavailable_reason)
    if geometric:
        if all(wave.is_collimated and not wave.has_image for wave in waves):
            return MtfResult(unavailable_reason=NO_IMAGE_REASON)
        return _geometric_result(waves, obstructed, frequencies)
    if not any(wave.focus_ratio < FOCUS_SHRINK for wave in waves):
        return MtfResult(unavailable_reason=NO_IMAGE_REASON)
    if any(wave.fresnel_number < MIN_FRESNEL_NUMBER for wave in waves):  # a cylinder's
        return MtfResult(unavailable_reason=NOT_FOCUSED_REASON)
    # A cylindrical lens: sampled frequency by frequency (#400).
    on_sphere = waves[0].has_cylinder
    steep = [f"{wave.wavelength_nm:g} nm" for wave in waves if not _is_sampled(wave, on_sphere)]
    if steep:
        surfaces = None
        # A ray that misses the sphere has no phase on it to lay over itself.
        if not on_sphere and not any(
            wave.misses_sphere or not _is_sampled(wave, True) for wave in waves
        ):
            try:
                surfaces = _pupil_surfaces(waves, obstructed, with_quadratic=True)
            except QhullError:  # the light left over fills no area
                return MtfResult(unavailable_reason="Too little light")
            by_frequency = _by_frequency(waves, surfaces, frequencies)
            if by_frequency is not None:
                return by_frequency
        result = _geometric_result(waves, obstructed, frequencies, surfaces)
        if not result.unavailable_reason:
            # In its place: right for so large aberrations, so the caveat is not needed.
            result.notes[0] = f"Too aberrated for a diffraction MTF ({', '.join(steep)}): geometric"
            result.instead_of_diffraction = True
        return result
    if frequencies is not None:
        return _diffraction_at(waves, frequencies, obstructed, on_sphere)

    frequency = np.linspace(0.0, _cutoff(waves), MTF_FREQUENCIES)
    try:
        pupils = [
            _resampled_pupil(surface, frequency[1])
            for surface in _pupil_surfaces(waves, obstructed)
        ]
    except QhullError:  # the light left over fills no area
        return MtfResult(unavailable_reason="Too little light")

    result = MtfResult(frequency=frequency, wavelengths_nm=[wave.wavelength_nm for wave in waves])
    curves = []
    # Tangential frequencies shift the pupil along m (the rows), sagittal along l.
    for name, axis in (("tangential", 0), ("sagittal", 1)):
        transfer, limit = np.mean([_transfer(pupil, axis) for pupil in pupils], axis=0)
        modulation = np.abs(transfer)
        if on_sphere:
            resolved = min(_resolved_frequencies(pupil, axis) for pupil in pupils)
            modulation[resolved:] = np.nan
            if resolved < MTF_FREQUENCIES:
                where = (
                    "not shown"  # only at 0, where it is 1 by definition
                    if resolved <= 1
                    else f"beyond {frequency[resolved - 1]:.3g} cycles/mm not shown"
                )
                result.notes.append(
                    f"{name.capitalize()} MTF {where}: the wavefront changes too fast across "
                    "the pupil (a line focus or astigmatism)"
                )
        setattr(result, name, modulation)
        setattr(result, f"limit_{name}", np.abs(limit))
        shown = int(np.count_nonzero(np.isfinite(modulation)))
        curves.append(_Curve(name, axis, transfer, np.abs(limit), shown))
    # The farther a ray lands from the middle, the faster its phase turns from one frequency to the
    # next. Past half a turn in a step the usual points do not even show how the curve runs between
    # them (two colours a turn apart: 1 at each point, 0 between), so they cannot judge it.
    # Nor can they see the corner where a narrow pupil's light ends between two of them.
    # The pupil's rows, m, are the image's y.
    corners = _corners(frequency, pupils)
    farthest_mm = [geometric_mtf.farthest_ray_mm(waves, 1 - curve.axis) for curve in curves]
    if any(
        mtf_points.parts_of_a_step(frequency[1], farthest) != 1
        or not mtf_points.is_well_drawn(
            frequency[: curve.shown], curve.transfer[: curve.shown], curve.limit[: curve.shown]
        )
        or (
            corner is not None and np.interp(corner, frequency, curve.limit) > mtf_points.WELL_DRAWN
        )
        for curve, farthest, corner in zip(curves, farthest_mm, corners)
    ):
        _add_points(result, curves, farthest_mm, corners, waves, pupils, obstructed)
    return result


class _Curve(NamedTuple):
    """One of the default curves at the usual frequencies, for ``_add_points``."""

    name: str
    axis: int  # of the pupil: 0 rows, tangential; 1 columns, sagittal
    transfer: np.ndarray  # the complex OTF
    limit: np.ndarray
    shown: int  # how many of the frequencies, from 0, have a value (not NaN)


class _KnownOtf(NamedTuple):
    """One curve's complex OTF, close enough together to say how it runs in between."""

    frequency: np.ndarray
    transfer: np.ndarray
    # Up to here the curve is followed; past it straight lines join the usual points.
    followed_to: float


def _add_points(
    result: MtfResult,
    curves: list[_Curve],
    farthest_mm: list[float],
    corners: list[float | None],
    waves: list[PupilWave],
    pupils: list[ResampledPupil],
    obstructed: bool,
) -> None:
    """Give the default curves points between the usual ones, where straight lines between those
    leave the curve (``mtf_points``, #440); none if they follow both. The usual points keep their
    values, and the diffraction limits their lines, but for a corner between two (``corners``: each
    curve's, ``_corners``). ``farthest_mm``: how far from the middle of the spot the farthest ray
    lands along each curve's axis."""
    usual = result.frequency
    parts_needed = [  # nothing for a curve that is not shown
        mtf_points.parts_of_a_step(usual[1], farthest) if curve.shown > 1 else 1
        for curve, farthest in zip(curves, farthest_mm)
    ]
    # Past the last value that can be seen the lines have nothing to leave.
    lasts = [
        min(mtf_points.last_seen(np.abs(curve.transfer[: curve.shown])) + 1, usual.size - 1)
        for curve in curves
    ]
    most_parts = max((parts for parts in parts_needed if parts is not None), default=1)
    places = mtf_points.places_up_to(usual, max(lasts), most_parts)
    places = np.union1d(places, [corner for corner in corners if corner is not None])

    far: list[shifted_pupil.FarFromFocus] = []
    if None in parts_needed:
        far = [
            shifted_pupil.FarFromFocus(partial(_smooth_pupil, surface, usual[1]))
            for surface in _pupil_surfaces(waves, obstructed, with_quadratic=True)
        ]
    known = []
    for curve, last, parts, farthest in zip(curves, lasts, parts_needed, farthest_mm):
        if parts is None:
            otf, left = _until_faded(far, curve.axis, farthest, usual[curve.shown - 1])
            places = np.union1d(places, mtf_points.places_between(otf.frequency))
            if left > geometric_mtf.FADED:
                result.notes.append(
                    f"{curve.name.capitalize()} MTF beyond {otf.followed_to:.3g} cycles/mm: it "
                    "swings faster than its points show (light spread far along that way)"
                )
        else:
            otf = _at_parts_of_a_step(usual, curve, last, parts, pupils)
        known.append(otf)

    drawn, limits, is_well_drawn = [], [], True
    for curve, otf, corner in zip(curves, known, corners):
        frequency, transfer = otf.frequency, otf.transfer
        limit_at, limit = usual, curve.limit
        if corner is not None:
            limit_at, limit = _with_zero_at(corner, limit_at, limit)
            if corner < frequency[-1]:
                frequency, transfer = _with_zero_at(corner, frequency, transfer)
        shown = usual[curve.shown - 1]
        kept = frequency <= shown
        limit_there = np.interp(frequency[kept], limit_at, limit)
        modulation = mtf_points.curve_between(frequency[kept], transfer[kept], limit_there, places)
        followed = places <= otf.followed_to
        beyond = usual > otf.followed_to
        straight_on = np.interp(
            places,
            np.append(otf.followed_to, usual[beyond]),
            np.append(modulation[followed][-1], np.abs(curve.transfer[beyond])),
        )
        drawn.append(np.where(followed, modulation, straight_on))
        limits.append(np.interp(places, limit_at, limit))
        for values, before in ((drawn[-1], np.abs(curve.transfer)), (limits[-1], curve.limit)):
            off = np.abs(values - np.interp(places, usual, before))[places <= shown]
            is_well_drawn &= bool(off.max() <= mtf_points.WELL_DRAWN)
    if is_well_drawn:
        return

    result.frequency = mtf_points.points_to_draw(usual, places, drawn + limits)
    chosen = np.isin(places, result.frequency)
    kept = np.isin(result.frequency, usual)
    for curve, modulation, limit in zip(curves, drawn, limits):
        modulation = np.where(places <= usual[curve.shown - 1], modulation, np.nan)
        for name, values in ((curve.name, modulation), (f"limit_{curve.name}", limit)):
            values = values[chosen]
            values[kept] = getattr(result, name)
            setattr(result, name, values)


def _with_zero_at(
    place: float, frequency: np.ndarray, values: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The frequencies and their values, with 0 at one more ``place`` among them."""
    index = int(np.searchsorted(frequency, place))
    return np.insert(frequency, index, place), np.insert(values, index, 0.0)


def _at_parts_of_a_step(
    usual: np.ndarray, curve: _Curve, last: int, parts: int, pupils: list[ResampledPupil]
) -> _KnownOtf:
    """A curve's OTF at so many ``parts`` of each usual step, up to the usual frequency number
    ``last``, and at the usual ones."""
    followed_to = float(min(usual[last], usual[curve.shown - 1]))
    if parts == 1:
        return _KnownOtf(usual, curve.transfer, followed_to)
    # A few steps further than it is followed, so that the spline does not end there.
    count = min(last + mtf_points.SPLINE_DEGREE, curve.shown - 1)
    numbers = np.arange(count * parts)
    numbers = numbers[numbers % parts > 0]
    between = [_between_steps(pupil, curve.axis, numbers, parts) for pupil in pupils]
    after = numbers // parts + 1
    return _KnownOtf(
        np.insert(usual, after, usual[1] * numbers / parts),
        np.insert(curve.transfer, after, np.mean(between, axis=0)),
        followed_to,
    )


def _corners(usual: np.ndarray, pupils: list[ResampledPupil]) -> list[float | None]:
    """Where the light of each of the two axes (rows, columns) ends (cycles/mm), if that is between
    two of the ``usual`` frequencies: a narrow opening's diffraction limit has a corner there."""
    corners: list[float | None] = []
    for axis in (0, 1):
        steps = max(pupil.width[axis] / pupil.finer[axis] for pupil in pupils) / PUPIL_OVERSAMPLING
        end = float(usual[1] * steps)
        between = end < usual[-1] and np.min(np.abs(usual - end)) > 1e-6 * end
        corners.append(end if between else None)
    return corners


def _until_faded(
    far: list[shifted_pupil.FarFromFocus], axis: int, farthest_mm: float, highest: float
) -> tuple[_KnownOtf, float]:
    """The waves' OTF along an axis from 0 on, for a curve that swings many times in a usual step
    (``mtf_points.swinging_frequencies``): up to where the MTF has faded for ``SWINGS_FADED``
    frequencies, ``highest``, or the last the pupil's grid resolves. And the largest MTF of the last
    of them: what may be left beyond (0 at ``highest``)."""
    frequency = mtf_points.swinging_frequencies(farthest_mm, highest)
    transfer = np.ones(frequency.size, complex)
    together = mtf_points.SWINGS_FADED
    count, left = 1, 1.0
    while count < frequency.size and left > mtf_points.WELL_DRAWN:
        block = slice(count, min(count + together, frequency.size))
        found = [each.transfers(frequency[block], axis) for each in far]
        transfer[block] = np.mean([each for each, _, _ in found], axis=0)
        count += min(resolved for _, _, resolved in found)
        left = float(np.max(np.abs(transfer[max(count - together, 0) : count])))
        if count < block.stop:
            break
    else:
        if frequency[count - 1] >= highest:
            left = 0.0
    return _KnownOtf(frequency[:count], transfer[:count], float(frequency[count - 1])), left


def _between_steps(pupil: ResampledPupil, axis: int, numbers: np.ndarray, parts: int) -> np.ndarray:
    """One wave's OTF along an axis at ``numbers`` of the ``parts`` the usual frequency step is cut
    in. A half step shifts the pupil by a whole number of cells. For a shift that ends between
    two cells, the pupil is laid over one worked out on the grid moved by that part of a cell, which
    serves every shift that ends so."""
    samples, grid = pupil.samples, pupil.grid
    moved: dict[float, PupilSamples] = {0.0: samples}
    transfer = np.zeros(numbers.size, complex)
    for index, number in enumerate(numbers):
        shift = float(number * PUPIL_OVERSAMPLING * pupil.finer[axis] / parts)
        if not shift < pupil.width[axis] - 1e-6:
            break  # clean off itself (``_transfer``)
        whole, part = int(shift), shift % 1.0  # exact: the parts are powers of 2
        if part not in moved:
            moved[part] = grid.moved(axis, part).rows(0, grid.along_m.size)
        by = (whole, 0) if axis == 0 else (0, whole)
        _, transfer[index] = _strip_products(
            moved[part],
            samples,
            by,
            samples.share.shape[0],
            axis,
            shift,
            pupil.sides[axis],
            with_limit=False,
        )
    return transfer / pupil.power


def _cutoff(waves: list[PupilWave]) -> float:
    """The highest cutoff frequency (cycles/mm) of the waves, along either axis."""
    return max(
        np.ptp(cosines) / wave.wavelength_mm for wave in waves for cosines in wave.mtf_cosines
    )


def _pupil_surfaces(
    waves: list[PupilWave], obstructed: bool, with_quadratic: bool = False
) -> list[_PupilSurface]:
    """Each wave's ``_PupilSurface``, all with their phases at the first one's chief point."""
    common_point = waves[0].chief_point_mm
    return [_PupilSurface(wave, common_point, obstructed, with_quadratic) for wave in waves]


def _diffraction_at(
    waves: list[PupilWave], frequency: np.ndarray, obstructed: bool, on_sphere: bool
) -> MtfResult:
    """The diffraction MTF of the waves (as ``mtf_of_waves``) at the given frequencies, each
    worked out there (``_at_frequencies``). On the reference sphere (a cylindrical lens) a
    curve is NaN from the first frequency whose product's phase the grid does not resolve."""
    try:
        transfers = _at_frequencies(waves, frequency, obstructed, on_sphere)
    except QhullError:  # the light left over fills no area
        return MtfResult(unavailable_reason="Too little light")
    result = MtfResult(frequency=frequency, wavelengths_nm=[wave.wavelength_nm for wave in waves])
    for name, axis in (("tangential", 0), ("sagittal", 1)):
        transfer, limit, resolved = transfers[axis]
        modulation = np.abs(transfer)
        if not resolved.all():
            first = int(np.flatnonzero(~resolved)[0])
            modulation[first:] = np.nan
            where = (  # worded as the default curves' notes
                "not shown"
                if first == 0 or (first == 1 and frequency[0] == 0.0)
                else f"beyond {frequency[first - 1]:.3g} cycles/mm not shown"
            )
            result.notes.append(
                f"{name.capitalize()} MTF {where}: the wavefront changes too fast across "
                "the pupil (a line focus or astigmatism)"
            )
        setattr(result, name, modulation)
        setattr(result, f"limit_{name}", np.abs(limit))
    return result


class _Transfers(NamedTuple):
    """One axis's OTF at given frequencies, averaged over the waves (``_at_frequencies``)."""

    transfer: np.ndarray  # complex; NaN where only the limit was asked for
    limit: np.ndarray  # complex: the same pupils with no phase
    resolved: np.ndarray  # True where the product's phase is resolved (always off the sphere)


def _at_frequencies(
    waves: list[PupilWave],
    frequency: np.ndarray,
    obstructed: bool,
    on_sphere: bool = False,
    limit_only: bool = False,
) -> dict[int, _Transfers]:
    """The OTF of the waves along each pupil axis (0: rows, tangential; 1: columns, sagittal) at
    each of the given frequencies, worked out at that very frequency rather than interpolated.

    The pupil is resampled with a grid step that makes the frequency a whole number of steps
    (``_frequency_grids``): the default grid where the frequency is one of the default ones
    (so these give the default curves), else a grid as fine or finer. A grid of many samples is
    worked out in strips (``_grid_transfers``), which changes the values by rounding alone. Past
    the cutoff the pupil is shifted clean off itself: 0. With ``limit_only`` the pupils' phases
    are not worked out, only the diffraction limit: several times faster."""
    count = frequency.size
    transfers = {
        axis: _Transfers(np.zeros(count, complex), np.zeros(count, complex), np.ones(count, bool))
        for axis in (0, 1)
    }
    default_step = np.linspace(0.0, _cutoff(waves), MTF_FREQUENCIES)[1]
    surfaces = _pupil_surfaces(waves, obstructed)
    for step, indices, multiples in _frequency_grids(frequency, default_step):
        of_waves = [
            _grid_transfers(surface, step, multiples, on_sphere, limit_only) for surface in surfaces
        ]
        for axis, found in transfers.items():
            found.transfer[indices] = np.mean([each[axis].transfer for each in of_waves], axis=0)
            found.limit[indices] = np.mean([each[axis].limit for each in of_waves], axis=0)
            found.resolved[indices] = np.all([each[axis].resolved for each in of_waves], axis=0)
    return transfers


def _frequency_grids(
    frequency: np.ndarray, default_step: float
) -> list[tuple[float, list[int], list[float]]]:
    """The frequencies grouped by the frequency step of the grid each is worked out on:
    ``(step, indices into frequency, frequency / step for each)``.

    - A whole number of default steps (to 1e-9, so the default frequencies themselves): on the
      default grid.
    - Below 1 / ``FINEST_GRID`` of the default step: together on a grid ``PART_STEP_GRID`` times
      finer than the default, of which they are a part of a step.
    - Any other: on its own grid, of step frequency / ceil(frequency / default step), no coarser
      than the default."""
    default_indices: list[int] = []
    default_multiples: list[float] = []
    part_indices: list[int] = []
    part_multiples: list[float] = []
    grids: list[tuple[float, list[int], list[float]]] = []
    for index, value in enumerate(frequency):
        ratio = value / default_step if default_step > 0.0 else 0.0
        nearest = round(ratio)
        if value == 0.0 or (nearest >= 1 and abs(ratio - nearest) <= 1e-9 * nearest):
            default_indices.append(index)
            default_multiples.append(nearest)
        elif ratio * FINEST_GRID < 1.0:
            part_indices.append(index)
            part_multiples.append(ratio * PART_STEP_GRID)
        else:
            multiple = math.ceil(ratio)
            grids.append((value / multiple, [index], [multiple]))
    if part_indices:
        grids.insert(0, (default_step / PART_STEP_GRID, part_indices, part_multiples))
    if default_indices:
        grids.insert(0, (default_step, default_indices, default_multiples))
    return grids


def _grid_transfers(
    surface: _PupilSurface,
    frequency_step: float,
    multiples: Sequence[float],
    on_sphere: bool,
    limit_only: bool = False,
) -> dict[int, _Transfers]:
    """One wave's OTF along each pupil axis (as ``_at_frequencies``) at ``multiples`` of the
    grid's frequency step: ``_transfer``'s sums, added up strip by strip (``STRIP_SAMPLES``), so
    that only a strip of the pupil is in memory at once.

    A strip along the rows reaches as many rows further as the pupil is shifted by. For a
    multiple that is not whole, the shifted pupil's cells fall between the grid's and are worked
    out at their own places (``_PupilGrid.moved``)."""
    grid = surface.grid(frequency_step)
    on_sphere = on_sphere and not limit_only
    start = np.nan if limit_only else 0.0
    totals = {
        axis: _Transfers(
            np.full(len(multiples), start, complex),
            np.zeros(len(multiples), complex),
            np.ones(len(multiples), bool),
        )
        for axis in (0, 1)
    }
    # Each frequency's shift along an axis, in samples, with the moved grid where it is not whole.
    shifts: dict[int, list[tuple[float, _PupilGrid | None]]] = {0: [], 1: []}
    for axis, along in shifts.items():
        for multiple in multiples:
            shift = multiple * PUPIL_OVERSAMPLING * grid.finer[axis]
            is_whole = float(multiple).is_integer()
            along.append((shift, None) if is_whole else (shift, grid.moved(axis, shift)))
    furthest = max((int(shift) for shift, moved in shifts[0] if moved is None), default=0)
    row_count, column_count = grid.along_m.size, grid.along_l.size
    light = 0.0
    strip_rows = max(1, STRIP_SAMPLES // column_count)
    for first in range(0, row_count, strip_rows):
        last = min(first + strip_rows, row_count)
        # One row more than the shift: the phase's step to the next strip is checked too.
        strip = grid.rows(first, last + furthest + 1, limit_only)
        own = slice(last - first)
        light += float(np.sum(strip.share[own] * strip.amplitude[own] ** 2))
        for axis, total in totals.items():
            for index, (shift, moved) in enumerate(shifts[axis]):
                if shift == 0 or shift >= (row_count, column_count)[axis]:
                    continue  # the light itself, put in below, or shifted off the grid: 0
                if moved is not None:
                    ahead, by = moved.rows(first, last + 1, limit_only), (0, 0)
                else:
                    ahead, by = strip, (int(shift), 0) if axis == 0 else (0, int(shift))
                if on_sphere and total.resolved[index]:
                    # The strip's own rows, and one more for the phase's steps.
                    total.resolved[index] = is_product_resolved(
                        np.subtract(
                            *_laid_over(ahead.phase_waves, strip.phase_waves, by, last - first + 1)
                        ),
                        np.logical_and(
                            *_laid_over(ahead.inside, strip.inside, by, last - first + 1)
                        ),
                        LARGEST_PHASE_STEP_WAVES,
                    )
                if not shift < grid.width[axis] - 1e-6:
                    continue  # clean off itself, though the end cells touch (``_transfer``)
                products = _strip_products(
                    ahead, strip, by, last - first, axis, shift, grid.sides[axis], first
                )
                total.limit[index] += products[0]
                total.transfer[index] += products[1]
    whole_light = np.complex128(light * surface.vane_shortfall)
    for axis, total in totals.items():
        unshifted = [shift == 0 for shift, _ in shifts[axis]]
        for values in (total.transfer, total.limit):
            values[unshifted] = whole_light
            values /= whole_light
    return totals


def _laid_over(
    ahead: np.ndarray, behind: np.ndarray, by: tuple[int, int], row_count: int
) -> tuple[np.ndarray, np.ndarray]:
    """The first ``row_count`` rows of ``behind`` (or as many as there are), and the cells of
    ``ahead`` that lie on them when it is ``by`` (rows, columns) further on (views)."""
    rows = max(min(row_count, ahead.shape[0] - by[0], behind.shape[0]), 0)
    columns = behind.shape[1] - by[1]
    return ahead[by[0] : by[0] + rows, by[1] : by[1] + columns], behind[:rows, :columns]


def _strip_products(
    ahead: PupilSamples,
    behind: PupilSamples,
    by: tuple[int, int],
    row_count: int,
    axis: int,
    shift: float,
    sides: tuple[np.ndarray, np.ndarray],
    first: int = 0,
    with_limit: bool = True,
) -> tuple[float, complex]:
    """The sums over a strip's ``row_count`` rows of ``ahead`` times ``behind``, ``by`` cells
    apart, each product for the light in both cells (``_share_in_both``): of the amplitudes (the
    diffraction limit; NaN without ``with_limit``) and of the phasors (NaN without them). ``first``
    is the grid's row of the strip's first. Most cells are whole in both, so all are summed as
    whole, and what is missing from the few the outline cuts is taken off."""
    amplitudes = _laid_over(ahead.amplitude, behind.amplitude, by, row_count)
    phasors = None
    if ahead.phasor is not None and behind.phasor is not None:
        phasors = _laid_over(ahead.phasor, behind.phasor, by, row_count)
    rows, columns = amplitudes[1].shape
    # The cells of ``behind`` where either pupil is cut, each once.
    row, column = behind.cut
    on = (row < rows) & (column < columns)
    row, column = row[on], column[on]
    other_row, other_column = ahead.cut[0] - by[0], ahead.cut[1] - by[1]
    on = (other_row >= 0) & (other_row < rows) & (other_column >= 0) & (other_column < columns)
    other_row, other_column = other_row[on], other_column[on]
    share = behind.share[other_row, other_column]
    only_ahead = (share == 0.0) | (share == 1.0)
    row = np.concatenate([row, other_row[only_ahead]])
    column = np.concatenate([column, other_column[only_ahead]])
    there, here = ahead.share[row + by[0], column + by[1]], behind.share[row, column]
    place, across = (row + first, column) if axis == 0 else (column, row + first)
    missing = 1.0 - _share_in_both(there, here, shift, *sides, place, across)
    limit = np.nan
    if with_limit:
        limit = np.einsum("ij,ij->", *amplitudes)
        limit -= np.sum(amplitudes[0][row, column] * amplitudes[1][row, column] * missing)
    if phasors is None:
        return float(limit), complex(np.nan)
    transfer = np.einsum("ij,ij->", phasors[0], np.conj(phasors[1]))
    transfer -= np.sum(phasors[0][row, column] * np.conj(phasors[1][row, column]) * missing)
    return float(limit), complex(transfer)


def _by_frequency(
    waves: list[PupilWave], surfaces: list[_PupilSurface], frequencies: np.ndarray | None = None
) -> MtfResult | None:
    """The diffraction MTF of waves too steep for the whole curve of ``mtf_of_waves``, frequency by
    frequency (``shifted_pupil``, #440): up to where the geometric MTF has faded, or at the
    ``frequencies`` given. None where a curve would stop before the geometric one does or has
    faded: that one is then the better one to show."""
    cutoff = _cutoff(waves)
    default_step = np.linspace(0.0, cutoff, MTF_FREQUENCIES)[1]
    try:
        far = [
            shifted_pupil.FarFromFocus(partial(_smooth_pupil, surface, default_step))
            for surface in surfaces
        ]
        highest = geometric_mtf.frequencies(waves, cutoff, MTF_FREQUENCIES)[-1]
        for pupil_axis, image_axis in ((0, 1), (1, 0)):
            reach = min(geometric_mtf.sampled_frequency(wave, image_axis) for wave in waves)
            if not all(each.resolves_up_to(min(reach, highest), pupil_axis) for each in far):
                return None
    except QhullError:  # the light left over fills no area
        return None
    if frequencies is None:
        frequency = shifted_pupil.worked_out(highest)
        shown = np.linspace(0.0, highest, shifted_pupil.DRAWN_FREQUENCIES)
        check_every = shifted_pupil.CHECK_EVERY
    else:
        frequency = shown = frequencies
        check_every = 1
    result = MtfResult(frequency=shown, wavelengths_nm=[wave.wavelength_nm for wave in waves])
    for name, axis in (("tangential", 0), ("sagittal", 1)):
        found = [each.transfers(frequency, axis, check_every) for each in far]
        transfer = np.mean([each for each, _, _ in found], axis=0)
        limit = np.mean([each for _, each, _ in found], axis=0)
        resolved = min(count for _, _, count in found)
        if frequencies is None:
            limit = np.interp(shown, frequency, limit)
            modulation = shifted_pupil.modulation_between(
                frequency[:resolved], transfer[:resolved], shown
            )
        else:
            modulation = np.abs(transfer)
            # Past the cutoff no light gets through: 0, whatever was resolved before it.
            modulation[resolved:] = np.where(frequency[resolved:] > cutoff, 0.0, np.nan)
        if np.isnan(modulation).any():
            last = frequency[resolved - 1] if resolved else 0.0  # at 0 it is 1 by definition
            where = f"beyond {last:.3g} cycles/mm " if last > 0.0 else ""
            result.notes.append(
                f"{name.capitalize()} MTF {where}not shown: the wavefront changes too fast "
                "across the pupil"
            )
        setattr(result, name, modulation)
        setattr(result, f"limit_{name}", limit)
    return result


def _smooth_pupil(
    surface: _PupilSurface, default_step: float, finer: int
) -> shifted_pupil.SmoothPupil:
    """The pupil on a grid ``finer`` times finer than the default one, its phase in three parts."""
    smooth_part = surface.smooth_part
    assert smooth_part is not None  # made ``with_quadratic``
    grid = surface.grid(default_step / finer)
    samples = grid.rows(0, grid.along_m.size)
    grid_l, grid_m = np.meshgrid(grid.along_l, grid.along_m)
    fitted_mm = surface.quadratic(grid_l, grid_m)
    fitted_mm += smooth_part.on_grid(grid.along_l, grid.along_m)
    rest_waves = samples.phase_waves - fitted_mm / surface.wavelength_mm
    return shifted_pupil.SmoothPupil(
        samples.amplitude,
        np.where(samples.inside, rest_waves, 0.0),
        samples.inside,
        grid.along_l,
        grid.along_m,
        surface.quadratic,
        smooth_part,
        surface.wavelength_mm,
        surface.light(samples),
        grid.sides,
    )


def _geometric_result(
    waves: list[PupilWave],
    obstructed: bool,
    frequencies: np.ndarray | None = None,
    surfaces: list[_PupilSurface] | None = None,
) -> MtfResult:
    """The geometric MTF of the waves (``geometric_mtf``, #551) times the diffraction limit of
    their pupils, as Zemax's "Multiply by diffraction limit" (see that module). By default the
    limit is worked out on its own frequencies, up to the cutoff, and read off at the geometric
    MTF's, which stop sooner for a large spot. With ``frequencies`` both are worked out at each
    of those (``_at_frequencies``), and beyond the cutoff the MTF is 0. ``surfaces``: the waves'
    pupils, if there are some already."""
    if frequencies is not None:
        return _geometric_at(waves, frequencies, obstructed)
    cutoff = _cutoff(waves)
    limit_frequency = np.linspace(0.0, cutoff, MTF_FREQUENCIES)
    try:
        pupils = [
            _resampled_pupil(surface, limit_frequency[1], limit_only=True)
            for surface in surfaces or _pupil_surfaces(waves, obstructed)
        ]
    except QhullError:  # the light left over fills no area
        return MtfResult(unavailable_reason="Too little light")
    frequency = geometric_mtf.frequencies(waves, cutoff, MTF_FREQUENCIES)
    result = MtfResult(
        frequency=frequency,
        wavelengths_nm=[wave.wavelength_nm for wave in waves],
        notes=[GEOMETRIC_NOTE],
        geometric=True,
    )
    # Tangential frequencies shift the pupil along m (its rows) and vary along y.
    for name, pupil_axis, image_axis in (("tangential", 0, 1), ("sagittal", 1, 0)):
        limit = np.abs(np.mean([_transfer(pupil, pupil_axis)[1] for pupil in pupils], axis=0))
        limit = np.interp(frequency, limit_frequency, limit)
        modulation = geometric_mtf.transfer(waves, frequency, image_axis) * limit
        if np.isnan(modulation).any():
            stop = frequency[np.isnan(modulation)][0]
            result.notes.append(
                f"{name.capitalize()} MTF from {stop:.3g} cycles/mm not shown: too few rays "
                "for so fine a pattern"
            )
        setattr(result, name, modulation)
        setattr(result, f"limit_{name}", limit)
    return result


def _geometric_at(waves: list[PupilWave], frequency: np.ndarray, obstructed: bool) -> MtfResult:
    """``_geometric_result`` at the given frequencies: the geometric transfer and the diffraction
    limit each worked out at them; 0 beyond the cutoff, where the limit is."""
    try:
        transfers = _at_frequencies(waves, frequency, obstructed, limit_only=True)
    except QhullError:  # the light left over fills no area
        return MtfResult(unavailable_reason="Too little light")
    result = MtfResult(
        frequency=frequency,
        wavelengths_nm=[wave.wavelength_nm for wave in waves],
        notes=[GEOMETRIC_NOTE],
        geometric=True,
    )
    beyond_cutoff = frequency > _cutoff(waves)
    # Tangential frequencies shift the pupil along m (its rows) and vary along y.
    for name, pupil_axis, image_axis in (("tangential", 0, 1), ("sagittal", 1, 0)):
        limit = np.abs(transfers[pupil_axis].limit)
        modulation = geometric_mtf.transfer(waves, frequency, image_axis) * limit
        modulation[beyond_cutoff] = 0.0  # no light gets through: sampled or not
        if np.isnan(modulation).any():
            stop = frequency[np.isnan(modulation)][0]
            result.notes.append(
                f"{name.capitalize()} MTF from {stop:.3g} cycles/mm not shown: too few rays "
                "for so fine a pattern"
            )
        setattr(result, name, modulation)
        setattr(result, f"limit_{name}", limit)
    return result


def _is_sampled(wave: PupilWave, on_sphere: bool) -> bool:
    """True if the rays sample a wave finely enough for its MTF: its wavefront changes by
    no more than ``pupil_wave.LARGEST_PHASE_STEP_WAVES`` from ray to ray
    (``PupilWave.is_resolved``) or, for a pupil laid out on the reference sphere (a
    cylindrical lens, ``cylinder_wavefront``), bends little enough between them for its phase
    to be interpolated: each frequency is then checked on its own
    (``_resolved_frequencies``)."""
    if not on_sphere:
        return wave.is_resolved
    residual = QuadraticPart(*wave.mtf_cosines, wave.summed_phase_mm).residual()
    curvature = largest_phase_curvature_waves(residual / wave.wavelength_mm, wave.row, wave.column)
    return curvature <= LARGEST_PHASE_CURVATURE_WAVES


def _resolved_frequencies(pupil: ResampledPupil, axis: int) -> int:
    """How many of the MTF's frequencies, from 0, lay the pupil on itself with the
    product's phase resolved by the resampled grid (``cylinder_wavefront``)."""
    shifts = np.arange(MTF_FREQUENCIES) * PUPIL_OVERSAMPLING * pupil.finer[axis]
    return resolved_shift_count(
        pupil.samples.phase_waves, pupil.samples.inside, shifts, axis, LARGEST_PHASE_STEP_WAVES
    )


def checked_field(state: OpticalState, field_index: int | None) -> int:
    """The field's number (the selected one for None); IndexError if there is no such field."""
    if field_index is None:
        return state.selected_field_index
    if not 0 <= field_index < len(state.fields):
        raise IndexError(f"There is no field {field_index}")
    return field_index


class PupilSamples(NamedTuple):
    """A pupil in the cells of some rows of an even grid of direction cosines, rows along m and
    columns along l (``_PupilGrid.rows``). Without the phase those that need it are None."""

    amplitude: np.ndarray  # 0 outside the pupil
    # The share of each cell inside the pupil's edge: 1 for a whole cell, less where the edge
    # cuts it, 0 outside. Holes and vanes are not in it.
    share: np.ndarray
    cut: tuple[np.ndarray, np.ndarray]  # rows and columns of the cells the edge cuts
    phasor: np.ndarray | None = None
    phase_waves: np.ndarray | None = None  # the phase the phasor has, in waves; 0 outside
    inside: np.ndarray | None = None  # True inside the pupil, and in the cells its edge cuts


class ResampledPupil(NamedTuple):
    """A wave's pupil on an even grid of direction cosines (``_resampled_pupil``)."""

    samples: PupilSamples  # over the whole grid
    # The light through it, summed over the grid, for the transfer at zero frequency: each cell's
    # amplitude^2 times its ``share``, or where spider vanes are weighed into the cells (#413)
    # the light through them.
    power: float
    # How many cells wide the outline is along the rows (m) and the columns (l): a shift of as
    # many or more leaves nothing over itself.
    width: tuple[float, float]
    # Where the outline's two sides lie along the rows (m) and along the columns (l), for the
    # cells opposite sides cut (``_transfer``): ``_outline_sides``, each in cells of its axis.
    sides: tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]
    # Samples per PUPIL_OVERSAMPLING along the rows (m) and the columns (l): 1, or more where
    # the grid is made finer across a narrow pupil (``FEWEST_SAMPLES_ACROSS``).
    finer: tuple[int, int]
    grid: _PupilGrid


class _Triangles(NamedTuple):
    """The triangles between the rays, with what the pupil's quantities are in each: a plane."""

    # Each one's corners from the lowest m to the highest, and how much l changes per m along the
    # sides from the lowest to the middle, the middle to the highest, the lowest to the highest.
    corner_l: np.ndarray  # triangles x 3
    corner_m: np.ndarray
    slope: np.ndarray
    # Quantities x triangles: at the lowest corner (NaN for a triangle too flat to give them), and
    # their change per l and per m.
    value: np.ndarray
    per_l: np.ndarray
    per_m: np.ndarray


class _PupilSurface:
    """A wave's pupil interpolated between its rays, with the wave's phase at ``common_point``;
    ``grid`` lays it out in cells (see ``_resampled_pupil``)."""

    def __init__(
        self,
        wave: PupilWave,
        common_point: tuple[float, float],
        obstructed: bool = False,
        with_quadratic: bool = False,
    ) -> None:
        self.wavelength_mm = wave.wavelength_mm
        self.has_cylinder = wave.has_cylinder
        # A plane wave's phase at another point of the image plane differs by
        # (offset) . direction.
        shift_x = common_point[0] - wave.chief_point_mm[0]
        shift_y = common_point[1] - wave.chief_point_mm[1]
        if wave.tangent is not None:  # the cosines are along the tangent plane's axes (#570)
            shift_x, shift_y = wave.tangent.offsets(shift_x, shift_y)
        # The rays whose cells an obstruction covers whole go in with no light (#395): across the
        # cells at a body's edge the pupil falls from each ray's open share to nothing, so its
        # integral is the open area, not a staircase of whole cells.
        shaded = wave.shaded if wave.shaded is not None else PupilWave(wave.wavelength_nm)
        edge, edge_amplitude, edge_row, edge_column = _edge_samples(wave)
        cosine_l, cosine_m = (
            np.concatenate(each)
            for each in zip(wave.mtf_cosines, shaded.mtf_cosines, edge.mtf_cosines, strict=True)
        )
        phase_mm = np.concatenate(
            [wave.summed_phase_mm, shaded.summed_phase_mm, edge.summed_phase_mm]
        )
        row = np.concatenate([wave.row, shaded.row, edge_row])
        column = np.concatenate([wave.column, shaded.column, edge_column])
        phase_mm = phase_mm + shift_x * cosine_l + shift_y * cosine_m
        # With a cylindrical lens, or far from focus (``with_quadratic``, #440), the phase's
        # quadratic part, many waves of defocus or astigmatism, is put back exactly; only the
        # rest is interpolated.
        self.quadratic = QuadraticPart(
            cosine_l, cosine_m, phase_mm, wave.has_cylinder or with_quadratic
        )
        amplitude = np.concatenate(
            [wave.cosine_amplitude, np.zeros(shaded.phase_mm.size), edge_amplitude]
        )
        self.points = np.column_stack([cosine_l, cosine_m])
        without_quadratic = phase_mm - self.quadratic(cosine_l, cosine_m)
        # Far from focus the rest bends too: its smooth part is not interpolated either.
        self.smooth_part = None
        if with_quadratic:
            self.smooth_part = shifted_pupil.SmoothPart(cosine_l, cosine_m, without_quadratic)
            without_quadratic = without_quadratic - self.smooth_part.at_rays
        self.interpolate = LinearNDInterpolator(
            self.points, np.column_stack([without_quadratic, amplitude, row, column])
        )
        # The interpolation spans the rays' convex hull, so it would fill a hole in the light (an
        # obstruction's shadow, #374): a place whose nearest ray of the grid is in one is outside.
        # Only with an obstruction: rays lost inside the pupil for another reason (total internal
        # reflection, a cut that is not convex) are filled in, as before #374.
        self.holes = grid_holes(row, column) if obstructed else np.zeros((1, 1), dtype=bool)
        # The rays' light over what their weighed amplitudes squared make of it: the vanes are
        # spread over the cells, so |phasor|^2 counts a cell they cover in part by the square
        # of its share left open, where its light is the share itself.
        self.vane_shortfall = 1.0
        if wave.open_share.size:
            light = wave.amplitude**2
            self.vane_shortfall = float(
                np.sum(light * wave.open_share) / np.sum(light * wave.open_share**2)
            )

    @cached_property
    def triangles(self) -> _Triangles:
        """The interpolation's triangles, for the grids that go through them one by one."""
        corners = self.interpolate.tri.simplices
        order = np.argsort(self.points[corners, 1], axis=1, kind="stable")
        corners = np.take_along_axis(corners, order, axis=1)
        corner_l, corner_m = self.points[corners, 0], self.points[corners, 1]
        values = np.moveaxis(self.interpolate.values[corners], 2, 0)  # quantity, triangle, corner
        with np.errstate(divide="ignore", invalid="ignore"):  # a side along l: never asked for
            slope = np.column_stack(
                [
                    (corner_l[:, to] - corner_l[:, start]) / (corner_m[:, to] - corner_m[:, start])
                    for start, to in ((0, 1), (1, 2), (0, 2))
                ]
            )
            l1, l2 = (corner_l[:, corner] - corner_l[:, 0] for corner in (1, 2))
            m1, m2 = (corner_m[:, corner] - corner_m[:, 0] for corner in (1, 2))
            area = l1 * m2 - l2 * m1
            v1, v2 = (values[..., corner] - values[..., 0] for corner in (1, 2))
            per_l, per_m = (v1 * m2 - v2 * m1) / area, (l1 * v2 - l2 * v1) / area
        flat = np.abs(area) <= 1e-9 * (
            np.ptp(corner_l, axis=1) ** 2 + np.ptp(corner_m, axis=1) ** 2
        )
        value = np.where(flat, np.nan, values[..., 0])
        return _Triangles(corner_l, corner_m, slope, value, per_l, per_m)

    def light(self, samples: PupilSamples) -> float:
        """The light through the pupil, given its samples over a whole grid: the transfer at zero
        frequency."""
        return float(np.sum(samples.share * samples.amplitude**2)) * self.vane_shortfall

    def grid(self, frequency_step: float) -> _PupilGrid:
        """The grid for a step in frequency, over the whole pupil."""
        spacing = self.wavelength_mm * frequency_step / PUPIL_OVERSAMPLING
        cosine_l, cosine_m = self.points.T
        finer_l, finer_m = (
            _finer(np.ptp(cosines), spacing) if self.has_cylinder else 1
            for cosines in (cosine_l, cosine_m)
        )
        along_l, along_m = (
            np.arange(cosines.min(), cosines.max() + 0.5 * spacing / finer, spacing / finer)
            for cosines, finer in ((cosine_l, finer_l), (cosine_m, finer_m))
        )
        return _PupilGrid(self, along_l, along_m, spacing, (finer_m, finer_l))


class _PupilGrid:
    """A wave's pupil in the cells of an even grid about the places ``along_l`` (its columns) and
    ``along_m`` (its rows), worked out some rows at a time (``rows``)."""

    def __init__(
        self,
        surface: _PupilSurface,
        along_l: np.ndarray,
        along_m: np.ndarray,
        spacing: float,
        finer: tuple[int, int],
    ) -> None:
        self.surface, self.along_l, self.along_m = surface, along_l, along_m
        self.spacing, self.finer = spacing, finer
        finer_m, finer_l = finer
        self.width_l, self.width_m = spacing / finer_l, spacing / finer_m
        points = surface.points
        # ``ResampledPupil.width`` and ``ResampledPupil.sides``.
        self.width = (
            np.ptp(points[:, 1]) * finer_m / spacing,
            np.ptp(points[:, 0]) * finer_l / spacing,
        )
        self.sides = (
            _outline_sides(points, along_l, along_m, self.width_l, self.width_m),
            _outline_sides(points[:, ::-1], along_m, along_l, self.width_m, self.width_l),
        )

    def moved(self, axis: int, cells: float) -> _PupilGrid:
        """This grid with every cell moved by ``cells`` of them along ``axis`` (0: m, 1: l)."""
        along_l, along_m = self.along_l, self.along_m
        if axis == 0:
            along_m = along_m + cells * self.width_m
        else:
            along_l = along_l + cells * self.width_l
        return _PupilGrid(self.surface, along_l, along_m, self.spacing, self.finer)

    def rows(self, first: int, last: int, limit_only: bool = False) -> PupilSamples:
        """The pupil in the rows from ``first`` up to ``last`` (or the grid's end), without its
        phase if ``limit_only``."""
        surface = self.surface
        last = min(last, self.along_m.size)
        # Two rows more each way: a cell outside is continued from the two next to it.
        above, below = min(first, 2), min(self.along_m.size - last, 2)
        along_m = self.along_m[first - above : last + below]
        share, cut = _share_of_cells(*self.sides[0], first - above, last + below)
        # Of the interpolated phase, amplitude, row and column, those needed.
        needed = [1] if limit_only else [0, 1]
        if surface.holes.any():
            needed += [2, 3]
        values = self._by_triangles(along_m, needed)
        # Whether a place on the outline itself is inside is the interpolator's to say, as are the
        # values in a triangle too flat for its plane.
        lost = np.nonzero(np.isnan(values[0]) & (share == 1.0))
        row, column = (np.concatenate(each) for each in zip(cut, lost))
        if surface.smooth_part is None or limit_only:
            exact = surface.interpolate(self.along_l[column], along_m[row])
            for each, quantity in zip(values, needed):
                each[row, column] = exact[:, quantity]
            _continue_outward(values, *cut)
        else:
            # Far from focus those few are continued from the cells next to them too: asked for
            # the first time, the interpolator takes 0.3 s to get ready, half the MTF's time.
            _continue_outward(values, row, column)
        own = slice(above, above + last - first)
        by_quantity = {quantity: each[own] for quantity, each in zip(needed, values)}
        share = share[own]
        inside = None
        if surface.holes.any() or not limit_only:
            inside = np.isfinite(by_quantity[1]) & (share > 0.0)
        if surface.holes.any():
            row, column = (
                np.clip(np.rint(np.nan_to_num(by_quantity[quantity])).astype(int), 0, most - 1)
                for quantity, most in zip((2, 3), surface.holes.shape)
            )
            inside &= ~surface.holes[row, column]
        # Continued past the edge, the amplitude may cross 0; NaN, outside, gives 0 too.
        amplitude = np.fmax(by_quantity[1], 0.0, out=by_quantity[1])
        if inside is not None:
            amplitude, share = np.where(inside, amplitude, 0.0), np.where(inside, share, 0.0)
        kept = (cut[0] >= above) & (cut[0] < above + last - first)
        row, column = cut[0][kept] - above, cut[1][kept]
        kept = (share[row, column] > 0.0) & (share[row, column] < 1.0)
        cut = (row[kept], column[kept])
        if limit_only:
            return PupilSamples(amplitude, share, cut)
        grid_l, grid_m = np.meshgrid(self.along_l, self.along_m[first:last])
        phase = by_quantity[0] + surface.quadratic(grid_l, grid_m)
        if surface.smooth_part is not None:
            phase += surface.smooth_part.on_grid(self.along_l, self.along_m[first:last])
        phase = np.where(inside, phase, 0.0)
        phasor = amplitude * np.exp(2j * np.pi * phase / surface.wavelength_mm)
        return PupilSamples(amplitude, share, cut, phasor, phase / surface.wavelength_mm, inside)

    def _by_triangles(self, along_m: np.ndarray, quantities: list[int]) -> list[np.ndarray]:
        """The interpolated ``quantities`` in the rows at ``along_m``, NaN outside the rays: in
        each row a triangle covers one run of cells, along which a quantity changes evenly. That is
        many times faster than finding each place's triangle."""
        triangles, columns = self.surface.triangles, self.along_l.size
        size = along_m.size * columns
        # Every pair of a triangle and a row it crosses.
        begin, end = (np.searchsorted(along_m, triangles.corner_m[:, corner]) for corner in (0, 2))
        crossed = np.flatnonzero(end > begin)
        count = end[crossed] - begin[crossed]
        triangle = np.repeat(crossed, count)
        row = np.arange(triangle.size) + np.repeat(begin[crossed] - np.cumsum(count) + count, count)
        height = along_m[row]

        def side(corner: int, slope: int) -> np.ndarray:
            """The first cell at or past the side from ``corner`` up. The two triangles of a side
            work it out alike to the last bit, so no cell between them is lost."""
            up = height - triangles.corner_m[triangle, corner]
            place = triangles.corner_l[triangle, corner] + up * triangles.slope[triangle, slope]
            return np.ceil((place - self.along_l[0]) / self.width_l)

        with np.errstate(invalid="ignore"):  # a side along l, which no row crosses
            short = np.where(height < triangles.corner_m[triangle, 1], side(0, 0), side(1, 1))
            sides = np.clip([short, side(0, 2)], 0, columns).astype(int) + row * columns
        begin, end = sides.min(axis=0), sides.max(axis=0)
        order = np.flatnonzero(end > begin)
        order = order[np.argsort(begin[order], kind="stable")]
        begin, end, triangle, row, height = (
            each[order] for each in (begin, end, triangle, row, height)
        )
        # The runs one after another, with a gap (perhaps of no cells) before each and at the end.
        reached = np.concatenate([[0], np.maximum.accumulate(end)])
        begin = np.minimum(np.maximum(begin, reached[:-1]), reached[1:])
        lengths = np.empty(2 * begin.size + 1, dtype=int)
        lengths[0::2] = np.concatenate([begin, [size]]) - reached
        lengths[1::2] = reached[1:] - begin
        found = []
        for quantity in quantities:
            per_l = triangles.per_l[quantity, triangle]
            at_start, per_cell = np.full(lengths.size, np.nan), np.zeros(lengths.size)
            at_start[1::2] = (
                triangles.value[quantity, triangle]
                + per_l * (self.along_l[0] - triangles.corner_l[triangle, 0])
                + triangles.per_m[quantity, triangle] * (height - triangles.corner_m[triangle, 0])
            )
            per_cell[1::2] = per_l * self.width_l
            values = np.repeat(per_cell, lengths).reshape(along_m.size, columns)
            values *= np.arange(columns)
            values += np.repeat(at_start, lengths).reshape(along_m.size, columns)
            found.append(values)
        return found


def _resampled_pupil(
    surface: _PupilSurface, frequency_step: float, limit_only: bool = False
) -> ResampledPupil:
    """The pupil on an even grid of direction cosines (rows along m, columns along l): a
    phasor of the wave's amplitude, and of its phase at the ``surface``'s point, inside the pupil,
    and 0 outside (with ``limit_only``, without the phase). A cell that spider vanes cover in part
    has the share they leave open (``PupilWave.open_share``, #413).

    A cell the pupil's edge cuts (the convex outline of the rays) has the whole amplitude, and
    apart from it the share of it inside (``PupilSamples.share``, ``_transfer``). Where its
    centre is outside the edge, its values are continued from inside (``_continue_outward``).

    The grid's spacing is wavelength x ``frequency_step`` / PUPIL_OVERSAMPLING, so a shift of
    PUPIL_OVERSAMPLING samples is one step in frequency at this wavelength. With a cylindrical
    lens it is a whole number of times finer along a way the pupil is narrow, so that it has at
    least ``FEWEST_SAMPLES_ACROSS`` samples across (``ResampledPupil.finer``): a shift along it is
    then that many times as many samples. The MTF along the wide way sums over the narrow one,
    which a few samples would get wrong (#400).

    Vanes weighed into the cells are spread over a cell or two, so the phasor's |phasor|^2
    summed falls short of the light through them; ``power`` is then that light (the whole
    cells' |amplitude|^2 times the share left open). Laid over itself shifted by more than a vane's
    width, the spread vanes overlap as the sharp ones do: a strip crossing another, its
    integral times the other's.
    """
    grid = surface.grid(frequency_step)
    pupil = grid.rows(0, grid.along_m.size, limit_only)
    return ResampledPupil(pupil, surface.light(pupil), grid.width, grid.sides, grid.finer, grid)


def _share_inside(
    points: np.ndarray, along_l: np.ndarray, along_m: np.ndarray, width_l: float, width_m: float
) -> np.ndarray:
    """The share of each cell of a grid (``width_l`` by ``width_m`` about each place of
    ``along_l`` and ``along_m``; rows along m) inside the convex outline of ``points``
    (n x 2: l, m). Exact along m, and sampled at ``SHARE_COLUMNS`` places across the cell in l."""
    sides = _outline_sides(points, along_l, along_m, width_l, width_m)
    return _share_of_cells(*sides, 0, along_m.size)[0]


def _share_of_cells(
    low: np.ndarray, high: np.ndarray, first: int, last: int
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """``_share_inside`` for the rows from ``first`` up to ``last``, given the outline's two sides
    in each column (``_outline_sides``); and the rows (from ``first``) and columns of the cells a
    side may cut. Only those are sampled: the others are whole or empty."""
    place = np.arange(first, last)[:, None]
    whole = (place - 0.5 >= low.max(axis=1)) & (place + 0.5 <= high.min(axis=1))
    empty = (place - 0.5 >= high.max(axis=1)) | (place + 0.5 <= low.min(axis=1))
    share = whole.astype(float)
    row, column = np.nonzero(~(whole | empty))
    middle = (row + first)[:, None]
    inside = np.minimum(high[column], middle + 0.5) - np.maximum(low[column], middle - 0.5)
    part = np.clip(inside, 0.0, None).mean(axis=1)
    part[part > 1.0 - 1e-9] = 1.0  # whole cells, exactly
    share[row, column] = part
    return share, (row[part > 0.0], column[part > 0.0])


def _outline_sides(
    points: np.ndarray,
    across: np.ndarray,
    along: np.ndarray,
    width_across: float,
    width_along: float,
) -> tuple[np.ndarray, np.ndarray]:
    """The two sides of the convex outline of ``points`` (n x 2: across, along) at SHARE_COLUMNS
    places across each cell of ``across`` (``width_across`` wide): the lowest and the highest place
    along the other axis there, in cells of ``along`` (``width_along``) from its first. Beyond the
    outline's ends the highest is minus infinity: nothing is inside."""
    corners = points[ConvexHull(points).vertices]  # anticlockwise
    corners = np.roll(corners, -int(np.argmin(corners[:, 0])), axis=0)
    rightmost = int(np.argmax(corners[:, 0]))
    lower = corners[: rightmost + 1]  # the outline's two sides, each from left to right
    upper = np.vstack([corners[rightmost:], corners[:1]])[::-1]
    places = (np.arange(SHARE_COLUMNS) + 0.5) / SHARE_COLUMNS - 0.5
    at = across[:, None] + places * width_across
    low, high = (
        (np.interp(at, side[:, 0], side[:, 1]) - along[0]) / width_along for side in (lower, upper)
    )
    high[(at < corners[0, 0]) | (at > corners[rightmost, 0])] = -np.inf
    return low, high


def _continue_outward(values: list[np.ndarray], rows: np.ndarray, columns: np.ndarray) -> None:
    """Give each of ``values`` (one quantity's rows x columns each, all NaN at the same places
    outside the rays) at those of the cells ``rows``, ``columns`` that are outside: continued in a
    straight line from the two places next to it in any of the eight directions (their mean, where
    several have two), or failing that the mean of the places beside it. A place with none beside
    it stays NaN."""
    outside = ~np.isfinite(values[0][rows, columns])
    rows, columns = rows[outside], columns[outside]
    steps = [(down, right) for down in (-1, 0, 1) for right in (-1, 0, 1) if down or right]

    def beside(each: np.ndarray, distance: int) -> np.ndarray:
        """The values ``distance`` cells away in the eight directions; NaN off the grid."""
        row, column = (
            place + distance * np.array(step)[:, None]
            for place, step in zip((rows, columns), zip(*steps))
        )
        on_grid = (row >= 0) & (row < each.shape[0]) & (column >= 0) & (column < each.shape[1])
        there = each[np.where(on_grid, row, 0), np.where(on_grid, column, 0)]
        return np.where(on_grid, there, np.nan)

    for each in values:
        flat = beside(each, 1)
        straight = 2.0 * flat - beside(each, 2)
        straight_count, flat_count = (np.isfinite(one).sum(axis=0) for one in (straight, flat))
        with np.errstate(invalid="ignore"):  # 0 / 0: nothing to continue from
            each[rows, columns] = np.where(
                straight_count > 0,
                np.nansum(straight, axis=0) / np.maximum(straight_count, 1),
                np.nansum(flat, axis=0) / flat_count,
            )


def _edge_samples(wave: PupilWave) -> tuple[PupilWave, np.ndarray, np.ndarray, np.ndarray]:
    """The rays on the pupil's edge (``PupilWave.edge``; none if not traced), each with the
    amplitude the MTF's pupil has there and the grid place of the nearest ray of the grid.
    The amplitude is the edge ray's own times what the nearest ray's is multiplied by
    (``PupilWave.cosine_amplitude``: how its rays spread in (l, m), and the share of its cell
    the vanes leave open), as neither can be worked out from rays round the edge alone."""
    edge = wave.edge
    if edge is None or not wave.cosine_l.size:
        empty = np.empty(0, dtype=int)
        return PupilWave(wave.wavelength_nm), np.empty(0), empty, empty
    grid = cKDTree(np.column_stack(wave.mtf_cosines))
    _, nearest = grid.query(np.column_stack(edge.mtf_cosines))
    factor = np.divide(
        wave.cosine_amplitude,
        wave.amplitude,
        out=np.zeros(wave.amplitude.size),
        where=wave.amplitude > 0.0,
    )
    return edge, edge.amplitude * factor[nearest], wave.row[nearest], wave.column[nearest]


def _finer(width: float, spacing: float) -> int:
    """How many times finer than ``spacing`` a grid must be to have ``FEWEST_SAMPLES_ACROSS``
    samples across ``width`` (1 if it has them already)."""
    return max(1, math.ceil(FEWEST_SAMPLES_ACROSS * spacing / width)) if width > 0.0 else 1


def _transfer(pupil: ResampledPupil, axis: int) -> tuple[np.ndarray, np.ndarray]:
    """The optical transfer function at each of MTF_FREQUENCIES: the pupil's autocorrelation
    along one axis, 1 at zero frequency; and that of the same pupil with no phase (the
    diffraction limit). Without the pupil's phase the first is NaN.

    Each product of two cells counts for the light in both (``_share_in_both``). The share is not
    in the amplitude, or a cell cut alike in both would count by the share squared."""
    samples, zero = pupil.samples, np.complex128(pupil.power)
    limit, transfer = np.zeros((2, MTF_FREQUENCIES), dtype=complex)
    for step in range(MTF_FREQUENCIES):
        shift = step * PUPIL_OVERSAMPLING * pupil.finer[axis]
        if shift == 0:
            limit[step] = transfer[step] = zero
        # Else shifted clean off itself, past the cutoff: 0. By the outline's width, not the
        # grid's: the cells at its two ends each count a share, but none of it is in both.
        elif shift < pupil.width[axis] - 1e-6:
            by = (shift, 0) if axis == 0 else (0, shift)
            limit[step], transfer[step] = _strip_products(
                samples, samples, by, samples.share.shape[0], axis, shift, pupil.sides[axis]
            )
    return transfer / zero, limit / zero


def _share_in_both(
    share_ahead: np.ndarray,
    share_behind: np.ndarray,
    shift: float,
    low: np.ndarray,
    high: np.ndarray,
    place: np.ndarray,
    across: np.ndarray,
) -> np.ndarray:
    """How much of each of some cells is inside both the pupil and the pupil shifted by ``shift``
    cells along an axis, given the shares of the cells laid over each other
    (``PupilSamples.share``), the outline's two sides (``ResampledPupil.sides``) and where the
    cells of ``share_behind`` are: at ``place`` along the shift and ``across`` it.

    Where the edge cuts at most one of the two cells, that is the smaller of their shares inside
    the edge. Where it cuts both, it is the part of the cell inside both the outline and the
    outline shifted: the smaller share where one side cuts both, but less where opposite sides
    do, as at the ends of the overlap and all along a narrow pupil turned to the shift."""
    both = np.minimum(share_ahead, share_behind)
    cut_ahead, cut_behind = ((share > 0.0) & (share < 1.0) for share in (share_ahead, share_behind))
    cut = np.flatnonzero(cut_ahead & cut_behind)
    place, across = place[cut][:, None], across[cut]
    bottom = np.maximum(low[across], place - 0.5)
    top = np.minimum(high[across] - shift, place + 0.5)
    both[cut] = np.minimum(both[cut], np.clip(top - bottom, 0.0, None).mean(axis=1))
    return both
