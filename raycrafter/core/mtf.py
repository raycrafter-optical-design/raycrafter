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
from functools import partial
from typing import NamedTuple

import numpy as np
from scipy.spatial import QhullError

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
from raycrafter.core.mtf_pupil import (
    PUPIL_OVERSAMPLING,
    PupilGrid,
    PupilSamples,
    PupilSurface,
    ResampledPupil,
    laid_over,
    resampled_pupil,
    smooth_pupil,
    strip_products,
)
from raycrafter.core.pupil_wave import FOCUS_SHRINK, LARGEST_PHASE_STEP_WAVES, PupilWave
from raycrafter.core.rim_diffraction import rim_notes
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
    result = mtf_of_waves([wave], obstructions.has_obstructions(state), geometric, frequencies)
    if result.frequency.size and not result.geometric:  # a rim's own diffraction (#581)
        result.notes += rim_notes(state, [state.fields[field_index]], "mtf")
    return result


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
    light kept out of the resampled pupil (``resampled_pupil``). With ``geometric``, or where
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
            resampled_pupil(surface, frequency[1]) for surface in _pupil_surfaces(waves, obstructed)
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
            shifted_pupil.FarFromFocus(partial(smooth_pupil, surface, usual[1]))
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
        _, transfer[index] = strip_products(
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
) -> list[PupilSurface]:
    """Each wave's ``PupilSurface``, all with their phases at the first one's chief point."""
    common_point = waves[0].chief_point_mm
    return [PupilSurface(wave, common_point, obstructed, with_quadratic) for wave in waves]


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
    surface: PupilSurface,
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
    out at their own places (``PupilGrid.moved``)."""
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
    shifts: dict[int, list[tuple[float, PupilGrid | None]]] = {0: [], 1: []}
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
                            *laid_over(ahead.phase_waves, strip.phase_waves, by, last - first + 1)
                        ),
                        np.logical_and(
                            *laid_over(ahead.inside, strip.inside, by, last - first + 1)
                        ),
                        LARGEST_PHASE_STEP_WAVES,
                    )
                if not shift < grid.width[axis] - 1e-6:
                    continue  # clean off itself, though the end cells touch (``_transfer``)
                products = strip_products(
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


def _by_frequency(
    waves: list[PupilWave], surfaces: list[PupilSurface], frequencies: np.ndarray | None = None
) -> MtfResult | None:
    """The diffraction MTF of waves too steep for the whole curve of ``mtf_of_waves``, frequency by
    frequency (``shifted_pupil``, #440): up to where the geometric MTF has faded, or at the
    ``frequencies`` given. None where a curve would stop before the geometric one does or has
    faded: that one is then the better one to show."""
    cutoff = _cutoff(waves)
    default_step = np.linspace(0.0, cutoff, MTF_FREQUENCIES)[1]
    try:
        far = [
            shifted_pupil.FarFromFocus(partial(smooth_pupil, surface, default_step))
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


def _geometric_result(
    waves: list[PupilWave],
    obstructed: bool,
    frequencies: np.ndarray | None = None,
    surfaces: list[PupilSurface] | None = None,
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
            resampled_pupil(surface, limit_frequency[1], limit_only=True)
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
            limit[step], transfer[step] = strip_products(
                samples, samples, by, samples.share.shape[0], axis, shift, pupil.sides[axis]
            )
    return transfer / zero, limit / zero
