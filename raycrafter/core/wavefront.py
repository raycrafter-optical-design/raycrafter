"""The wavefront, the point spread function (PSF, #49) and the Strehl ratio (#47) of a field.

All come from RayCrafter's own rays (``ray_launch``), so a beam's offset, a filled stop and
vignetting are honoured. A grid of rays across the pupil is traced, and for each ray the
optical path is carried to the reference sphere of the exit pupil, as Zemax does (#199, #219):
a sphere centred on P, where the chief ray meets the image plane, through the exit pupil's
point on the chief ray. Its radius R is the distance from the exit pupil to the image plane
over the chief ray's direction cosine along the axis (``overlays.exit_pupil_distance_mm``;
infinite if the pupil is at infinity, and then the sphere is a plane across the ray). So

    phase = path at the start + path through the system + (distance from Q to the sphere),

with Q the ray's point on the image plane. For R infinite that distance is (P - Q) . d, with d
the ray's direction, the phase of the plane wave along the ray at P. A ray s to the side of P
adds about s^2 / 2 R to it: a tenth of a wave for a 50 um spot with the pupil 40 mm away, and
the MTF of a field with such a spot differs by 0.1 without it (fold designs at 2 degrees).
Per ray, this is Zemax's OPD to 1e-7 waves. "Path at the start" brings
the rays onto one wavefront as they are launched: nothing for an object point, the distance
along the beam for a collimated beam, and the distance to the common point for a converging
or diverging one.

Every path is an optical one (#188): a length in a medium of index n counts n times, at the
start (the medium at the source plane) and behind the last surface (the medium at the
image). So a wave's direction cosines are kept as optical ones too, n' times the ray's: the
phase across the image plane then grows as (n' L) x, and the NA is n' sin(theta').

- The **wavefront error** is what is left of the phases after taking away their mean and
  tilt: a tilt only moves the image sideways. Where there is an image the tilt is a plane
  fitted in the rays' direction cosines, which is the same as moving the centre of the reference
  sphere: Zemax's RMS wavefront (centroid) operand agrees with it to 0.15 % on every focused
  design of the evaluation, where a plane in pupil coordinates is 1.5 to 8 % off (#243).
  Defocus stays, so it is that of the current image plane. Its RMS is given in waves, each ray
  counted by its amplitude (the square root of its brightness) in the mean, the tilt fit and the
  spread, as Zemax's RMS wavefront is (#244): 0.1050 for a Gaussian beam that Zemax gives 0.1042,
  where counting by brightness gave 0.1108 and not weighting 0.0980. The PSF and Strehl ratio
  count the light itself.
- The **PSF** is the intensity of the sum of those plane waves around P (the Debye integral
  over the pupil), each with the amplitude of the square root of its ray's brightness
  (``beam_profile``; all alike for uniform light) times sqrt(J / N), so that the sum conserves
  energy where the rays spread unevenly over direction cosine (``pupil_density``, #236; at high
  NA an ideal lens does, 2.7 times at NA 0.64). It is 1 at the centre for a perfect
  wavefront lit the same way, so its peak is the **Strehl ratio**;
  DIFFRACTION_LIMIT_STREHL (0.8) or more counts as diffraction limited. The MTF takes the same
  pupil (``mtf``).

The PSF, Strehl ratio, encircled energy and MTF are summed from that same sphere, but for an object
point whose exit pupil lies close to the focus: then from one through the last lens, with the
phases on it (``summed_radius_mm``, #558). The wavefront error keeps the exit pupil's, as Zemax's.

The PSF needs an image: for a collimated output there is none to give. An image plane far from
any focus (#218) still has a wavefront error and RMS, as Zemax gives them (a large defocus is a
large error): the reference sphere is defined wherever the plane is. The PSF and Strehl ratio are
given only where the grid of rays can follow the phase (below); a plane far from focus usually
has a wavefront too steep for that, and says so (``OUT_OF_FOCUS_PSF_REASON``).

A **collimated output** (as in ``collimation``) still has a wavefront error and a Strehl
ratio (#114): its wavefront is compared with a plane wave travelling along the chief ray (as
Zemax's reference at an exit pupil at infinity: not along the beam's mean direction, which
differs from it by the field's own aberration, #219), where it crosses the exit pupil, as
Zemax's is (#509; on the image plane where there is no exit pupil at a finite distance), with
tilt taken away. The place matters to an aberrated beam, whose wavefront changes as it goes: 3 to
7 % in the Zernike terms of an AC254-050-A objective 50 mm behind its stop. Each ray's
phase is its path to a plane across the chief ray (the mean of the
rays when the chief ray cannot be traced). With no image there is no reference sphere to move, and
Zemax takes the tilt out as a plane in the normalised pupil coordinates (px, py) of the rays,
not in positions on the plane: this reproduces its RMS wavefront on the Keplerian telescope to
0.2 %, where the positions were 1.1 % high (#219). The Strehl ratio is the one that a perfect
lens placed there would give, so it is computed as for an image, with that lens's direction
cosines -u / f and -v / f for the ray at (u, v) on the plane (see
``PupilWave.against_plane_wave``). Its focal length cancels out of both numbers.

With aberrations too large for the grid to follow, the rays are traced more finely, and if
that is still not enough no PSF or Strehl ratio is given (it is far below the limit).

With a cylindrical lens the reference is the same, but the pupil is laid out on the reference
sphere, not in the rays' own direction cosines, and a line focus counts as an image
(``cylinder_wavefront``, #400).
Optiland gives ideal (paraxial) lenses the wrong optical path off the axis, which
``ideal_lens_path`` puts right here.

It has no Qt code.
"""

from __future__ import annotations

import contextlib
from dataclasses import replace

import numpy as np
from optiland.optic import Optic

from raycrafter.core.aim_memory import (
    ChiefMemory,
)
from raycrafter.core.analysis import transmitted
from raycrafter.core.beam_profile import (
    gaussian_radii,
    has_gaussian_profile,
    light_fill_factor,
    ray_weights,
    share,
)
from raycrafter.core.collimation import rms_divergence_urad
from raycrafter.core.cylinder_wavefront import (
    MIN_FRESNEL_NUMBER,
    NOT_FOCUSED_REASON,
    fresnel_number,
    meets_sphere,
    narrowest_ratio,
)
from raycrafter.core.cylinders import has_cylinders
from raycrafter.core.field_sweep import why_no_sweep
from raycrafter.core.fields import swung_to_angle
from raycrafter.core.ideal_lens_path import path_correction
from raycrafter.core.image_surface import image_normal, image_shape
from raycrafter.core.media import image_index, medium_index
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.overlays import exit_pupil_distance_mm
from raycrafter.core.pupil_density import side_shares
from raycrafter.core.pupil_fit import (
    FIT_MARGIN,
    LOCATE_HALF_STEP,
    LightBox,
    edge_locator,
    find_light_box,
    get_through,
)
from raycrafter.core.pupil_quadrature import polar_nodes
from raycrafter.core.pupil_wave import ChiefRay, PupilWave
from raycrafter.core.ray_launch import (
    join_rays,
    launch_fields_reporting,
    trace_rays,
)
from raycrafter.core.rim_quadrature import LitTriangles, lit_triangles
from raycrafter.core.state import AnyField, BeamField, ObjectPoint, OpticalState
from raycrafter.core.stop import filled_stop
from raycrafter.core.tangent_plane import TangentPlane
from raycrafter.core.vane_shares import (
    has_obstruction_surfaces,
    lit_share,
    obstructions_recorded,
    open_shares,
)

DIFFRACTION_LIMIT_STREHL = 0.8
PSF_PUPIL_SAMPLES = 65  # rays across the pupil for the PSF
SWEEP_PUPIL_SAMPLES = 33  # ... and for the sweep over field angle ...
FINE_PUPIL_SAMPLES = 129  # ... or this many where the wavefront is too steep for those
PSF_PIXELS = 128  # along each side of the PSF picture
PSF_HALF_WIDTH_AIRY = 5.0  # the picture reaches at least this many Airy radii from its centre
PSF_SPOT_MARGIN = 2.5  # ... and this many RMS radii of the geometric spot
WAVEFRONT_POINTS = 11  # field angles from 0 to the largest
CANNOT_FILL_STOP = "The field cannot fill the stop"
NO_IMAGE_REASON = (
    "No diffraction image: the image plane is far from any focus, or the output is collimated"
)
COLLIMATED_PSF_REASON = (
    "No diffraction image: the output is collimated (see the Strehl ratio against field angle)"
)
OUT_OF_FOCUS_PSF_REASON = (
    "No diffraction image: the image plane is far from any focus, so the wavefront changes too "
    "fast across the pupil for a diffraction calculation. The RMS wavefront error is given; the "
    "spot diagram is the better guide"
)
OUT_OF_FOCUS_NOTE = (
    "The image plane is far from any focus: the wavefront error is mostly defocus. Where "
    "rays miss the reference sphere, it jumps as Zemax's does"
)
PLANE_WAVE_NOTE = (
    "The output is collimated: the wavefront is compared with a plane wave, and the Strehl "
    "ratio is that of a perfect lens focusing the output"
)
# The PSF's picture reaches a few Airy radii, where spider vanes' diffraction spikes are too
# faint to see (on the 200 mm f/5 Newtonian they stand out from about 10 Airy radii, #413).
VANES_PSF_NOTE = "Spider vanes' diffraction spikes lie beyond this picture: see the Star test tab"
# A beam with less vergence than this is launched as a plane wave: its common point is too far
# away to be found reliably, and it makes no difference to the wavefront.
PLANE_BEAM_VERGENCE_DIOPTRES = 1e-6
TOO_ABERRATED_PSF_REASON = (
    "The aberrations are too large for a diffraction calculation: far below the diffraction "
    "limit. The spot diagram is the better guide"
)


def pupil_grid(samples_across: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The points of a square grid that lie in the unit pupil: x, y, row and column."""
    line = np.linspace(-1.0, 1.0, samples_across)
    column, row = np.meshgrid(np.arange(samples_across), np.arange(samples_across))
    x, y = line[column], line[row]
    inside = x**2 + y**2 <= 1.0 + 1e-12
    return x[inside], y[inside], row[inside], column[inside]


def trace_wavefronts(
    state: OpticalState,
    lights: list[AnyField],
    samples_across: int,
    edge_rays: bool = False,
    quadrature: bool = False,
    vane_shares: bool = False,
    exact_light: bool = False,
) -> list[PupilWave]:
    """The pupil waves of several fields of one kind, traced together (see the module
    docstring). They need not be fields of the bench.

    A grid of ``samples_across`` rays across the whole pupil is traced first. Where a field
    has some of its rays blocked by a rim or an aperture, the part of the pupil whose light
    gets through is found (``pupil_fit.find_light_box``) and a grid of the same size is laid
    over that instead: nearly all its rays carry light, and the edge of the light is placed to
    within a few thousandths of the opening's radius, not to a grid step of the whole pupil.
    Each ray keeps the brightness of its place in the whole pupil (``beam_profile``). The chief
    ray (the centre of the whole pupil) is the reference even where a rim or an aperture
    blocks it, as in Zemax (#235: it traces the chief ray whatever stops it); only a chief ray
    that cannot be traced (it misses a surface) is replaced by the mean of the rays that get
    through.

    With ``edge_rays`` a field so cut also has its RMS and map statistics integrated with the
    edge of the light in its place (``rim_quadrature``, ``PupilWave.nodes``): a few more
    traces, about 0.15 s a field, for an RMS within 0.3 % at 65 rays across (up to 1.6 % off
    without, #261). Only where the wavefront can be taken as linear between rays
    (``is_smooth_between_rays``).
    Leave it off where only the grid is used or fields are many; the sweep over field angle and
    tolerancing use the cheaper ``cut_pupil_quadrature.with_cut_quadrature``.

    With ``quadrature`` a field whose pupil is not cut has its RMS wavefront integrated over
    the polar Gauss-Legendre points instead (``with_quadrature``): within 0.02 %, where the
    grid is 1 % short at 33 rays across (#271). It costs one more trace of a few hundred rays
    for all the fields together. Not for a collimated output, whose waves are compared with a
    plane wave first (``PupilWave.against_plane_wave``): call ``with_quadrature`` on those.

    With ``vane_shares`` the obstructions stop no ray of the grid: each ray is weighed instead
    by the share of its cell their bodies and spider vanes leave open (``vane_shares``, #413,
    #395), so that vanes narrower than a cell, and the cells a body's edge cuts, count as they
    should in the PSF, MTF and encircled energy. With ``exact_light`` too (the PSF, which shows
    it), ``fraction_through`` is counted over the disc (``vane_shares.lit_share``, #424), not
    the grid's staircase: some 10 to 25 ms more, which the MTF and encircled energy skip.
    """
    waves = [PupilWave(light.wavelength_nm) for light in lights]
    if not state.focusing_elements:
        return [replace(wave, unavailable_reason="No lens on the bench") for wave in waves]
    optic = build_optic(state)
    grid_x, grid_y, row, column = pupil_grid(samples_across)
    pupil_mm = _exit_pupil_to_image_mm(state)
    waves = _trace_lights(
        state,
        optic,
        lights,
        grid_x,
        grid_y,
        row,
        column,
        pupil_mm,
        vane_shares=vane_shares,
        whole_pupil=exact_light,
    )
    for number, (light, wave) in enumerate(zip(lights, waves)):
        if not wave.some_rays_cut or wave.unavailable_reason == CANNOT_FILL_STOP:
            continue
        box = find_light_box(state, optic, light)
        if box is None:
            continue
        fitted_x, fitted_y, fitted_row, fitted_column = _box_grid(box, samples_across)
        (fitted,) = _trace_lights(
            state,
            optic,
            [light],
            fitted_x,
            fitted_y,
            fitted_row,
            fitted_column,
            pupil_mm,
            vane_shares=vane_shares,
        )
        if fitted.unavailable_reason:
            continue
        fitted.light_box, fitted.samples_across = box, samples_across
        # The box is drawn in from the light's edge by FIT_MARGIN: that strip, in cells.
        beyond = 0.5 * (samples_across - 1) * FIT_MARGIN / (1.0 - FIT_MARGIN)
        fitted.side_share = side_shares(fitted.row, fitted.column, samples_across, beyond)
        # The light through, as the area of pupil each ray stands for times its brightness,
        # over that of the whole unit disc (pi times the mean brightness).
        cell_area = float(np.prod(2.0 * box.half_width / (samples_across - 1)))
        whole = np.pi * ray_weights(state, light, grid_x, grid_y).mean()
        fitted.fraction_through = min(1.0, float(np.sum(fitted.ray_light)) * cell_area / whole)
        if exact_light and not wave.rays_stopped:
            # Only obstructions weighed into the cells cut the whole pupil's grid, which then
            # counted the light through over the disc (``vane_shares.lit_share``); the fitted
            # grid's staircase at the pupil's rim put it up to 0.4 % off (#424).
            fitted.fraction_through = wave.fraction_through
        fitted.some_rays_cut, fitted.rays_stopped = True, wave.rays_stopped
        fitted.light_is_cut = wave.light_is_cut
        waves[number] = fitted
    _mark_collimated_off_axis(state, optic, lights, waves, pupil_mm)
    if edge_rays:
        waves = [with_edge_rays(state, light, wave) for light, wave in zip(lights, waves)]
    if quadrature:
        waves = with_quadrature(state, lights, waves)
    return waves


def _mark_collimated_off_axis(
    state: OpticalState,
    optic: Optic,
    lights: list[AnyField],
    waves: list[PupilWave],
    pupil_mm: float,
) -> None:
    """Sets ``axis_collimated`` on the waves that make no image and are not collimated by
    their own divergence, where the same light on the axis is. Whether the output is collimated
    is the design's, not each field's: an off-axis field's aberrations spread its rays by more
    than the limit, and against a sphere its wavefront error was that of a huge defocus (427
    waves against Zemax's 11 for a collimating off-axis parabola, #406). The RMS against field
    angle already decides on the axis (``wavefront_results``)."""
    doubtful = [
        number
        for number, wave in enumerate(waves)
        if not wave.unavailable_reason and not wave.has_image and not wave.is_collimated
    ]
    if not doubtful or has_cylinders(state) or why_no_sweep(state):
        return
    on_axis = [
        replace(
            swung_to_angle(state, lights[number], 0.0), wavelength_nm=lights[number].wavelength_nm
        )
        for number in doubtful
    ]
    grid_x, grid_y, row, column = pupil_grid(SWEEP_PUPIL_SAMPLES)
    traced = _trace_lights(state, optic, on_axis, grid_x, grid_y, row, column, pupil_mm)
    for number, axial in zip(doubtful, traced):
        if not axial.unavailable_reason and not axial.has_image and axial.is_collimated:
            waves[number].axis_collimated = True


def trace_pupil_points(
    state: OpticalState,
    lights: list[AnyField],
    pupil_x: np.ndarray,
    pupil_y: np.ndarray,
    chiefs: list[ChiefRay | None] | None = None,
) -> list[PupilWave]:
    """The pupil waves of fields traced through only the given points of the unit pupil
    (as ``trace_wavefronts``, but with no grid and no fitting to the light that gets
    through): for fans of rays across the pupil. Each ray's ``row`` and ``column`` are its
    number in ``pupil_x``. Given ``chiefs`` (``PupilWave.chief``, one for each field), the
    phases share those waves' reference."""
    waves = [PupilWave(light.wavelength_nm) for light in lights]
    if not state.focusing_elements:
        return [replace(wave, unavailable_reason="No lens on the bench") for wave in waves]
    numbers = np.arange(np.size(pupil_x))
    return _trace_lights(
        state,
        build_optic(state),
        lights,
        np.asarray(pupil_x, dtype=float),
        np.asarray(pupil_y, dtype=float),
        numbers,
        numbers,
        _exit_pupil_to_image_mm(state),
        chiefs=chiefs,
    )


def with_edge_rays(state: OpticalState, light: AnyField, wave: PupilWave) -> PupilWave:
    """``wave``, if its field is cut by a rim and its wavefront can be taken as linear between
    neighbouring rays (``is_smooth_between_rays``), with rays on the edge of the light and
    the triangles of the lit part (``rim_quadrature``): its RMS wavefront and map statistics
    (``PupilWave.nodes``) then integrate over the light with its edge in its place, within
    0.3 % at 65 rays across where the grid's staircase gave up to 1.6 % off (#261). About
    0.15 s a field. The wave is changed and returned; one with nothing cut is left alone."""
    if wave.light_box is None or wave.rim is not None or not wave.is_smooth_between_rays:
        return wave
    _add_rim(
        state,
        build_optic(state),
        light,
        wave,
        wave.light_box,
        wave.samples_across,
        _exit_pupil_to_image_mm(state),
    )
    return wave


def with_quadrature(
    state: OpticalState, lights: list[AnyField], waves: list[PupilWave]
) -> list[PupilWave]:
    """``waves`` (of ``lights``), each of an uncut pupil whose wavefront has no jumps from ray to ray
    (``PupilWave.has_no_jumps``), with the same field traced at the polar Gauss-Legendre points of
    ``pupil_quadrature`` (all together, in one trace) for its RMS wavefront (``PupilWave.nodes``).
    That is within 0.02 % of converged, where the grid is 1 % short at 33 rays across and 0.15 %
    at 129 (#271), and the points are fewer than a grid of 33 across. The phases share the
    waves' own reference, so nothing else changes. A wave with no light, a cut pupil, a wavefront
    that jumps from ray to ray, or a quadrature ray that does not arrive is left on its grid. The
    waves are changed and returned."""
    chosen = [
        number
        for number, wave in enumerate(waves)
        if not wave.unavailable_reason
        and not wave.some_rays_cut
        and wave.chief is not None
        and wave.quadrature is None
        and wave.has_no_jumps
    ]
    if not chosen:
        return waves
    x, y, share = polar_nodes()
    spokes = int(np.count_nonzero(np.isclose(np.hypot(x, y), np.hypot(x[0], y[0]))))
    number = np.arange(x.size)
    traced = _trace_lights(
        state,
        build_optic(state),
        [lights[each] for each in chosen],
        x,
        y,
        number,
        number,
        _exit_pupil_to_image_mm(state),
        chiefs=[waves[each].chief for each in chosen],
    )
    for each, quadrature in zip(chosen, traced):
        if quadrature.unavailable_reason or quadrature.phase_mm.size != x.size:
            continue
        waves[each].quadrature_share = share
        waves[each].quadrature_spokes = spokes
        waves[each].quadrature = (
            quadrature.against_plane_wave() if waves[each].tilt_in_pupil else quadrature
        )
    return waves


def _add_rim(
    state: OpticalState,
    optic: Optic,
    light: AnyField,
    wave: PupilWave,
    box: LightBox,
    samples_across: int,
    pupil_mm: float,
) -> None:
    """Give a wave traced on a grid over the light (``_box_grid``) the rays on the edge of the
    light and the triangles of the lit part (``rim_quadrature``)."""
    lit, lit_part, edge_x, edge_y = _lattice_edge(state, optic, light, wave, box, samples_across)
    if not len(lit_part.edge_fraction):
        return
    size = samples_across + 2
    number = np.arange(len(edge_x))
    (rim,) = _trace_lights(
        state, optic, [light], edge_x, edge_y, number, number, pupil_mm, chiefs=[wave.chief]
    )
    if rim.unavailable_reason:
        return
    # Number the rays as the triangles' corners do: the lattice's points, then the edge's.
    position = np.full(lit.size + len(edge_x), -1)
    position[(wave.row + 1) * size + wave.column + 1] = np.arange(wave.row.size)
    position[lit.size + rim.row] = wave.row.size + np.arange(rim.row.size)
    corners = position[lit_part.triangles]
    kept = (corners >= 0).all(axis=1)  # a ray that did not arrive leaves its triangles out
    wave.rim = rim
    wave.triangles, wave.triangle_areas = corners[kept], lit_part.areas[kept]


def _lattice_edge(
    state: OpticalState,
    optic: Optic,
    light: AnyField,
    wave: PupilWave,
    box: LightBox,
    samples_across: int,
    check_unlit: bool = False,
) -> tuple[np.ndarray, LitTriangles, np.ndarray, np.ndarray]:
    """The edge of the light of a wave traced on a grid over it (``_box_grid``), found on the
    sides of its lattice (``rim_quadrature``, ``pupil_fit.edge_locator``): which lattice points
    are lit, the lit part, and the pupil x and y of the last lit point found on each side that
    crosses the edge (NaN where ``check_unlit`` found the unlit end lit after all)."""
    # The lattice is the grid with one ring of points added round it: the box is drawn in a
    # little from the light, whose edge may lie just beyond the grid's outer rays.
    line_x, line_y = (
        np.pad(line, 1, mode="reflect", reflect_type="odd")
        for line in _box_lines(box, samples_across)
    )
    size = samples_across + 2
    lit = np.zeros((size, size), dtype=bool)
    lit[wave.row + 1, wave.column + 1] = True
    ring = np.ones((size, size), dtype=bool)
    ring[1:-1, 1:-1] = False
    ring_row, ring_column = np.nonzero(ring)
    chiefs = ChiefMemory()  # the field's chief ray, solved once for all these traces
    lit[ring] = get_through(state, optic, light, line_x[ring_column], line_y[ring_row], chiefs)
    locate = edge_locator(state, optic, light, line_x, line_y, chiefs, check_unlit)
    lit_part = lit_triangles(lit, locate)
    # The edge rays go to the last lit point the bisection found, in lattice rows and columns,
    # and then pupil x and y.
    fraction = lit_part.edge_fraction - LOCATE_HALF_STEP
    edge_at = lit_part.edge_from + fraction[:, None] * (lit_part.edge_to - lit_part.edge_from)
    steps = np.arange(size)
    edge_x = np.interp(edge_at[:, 1], steps, line_x)
    edge_y = np.interp(edge_at[:, 0], steps, line_y)
    return lit, lit_part, edge_x, edge_y


def trace_rim_edges(
    state: OpticalState, lights: list[AnyField], waves: list[PupilWave]
) -> list[PupilWave | None]:
    """For the MTF of a pupil a rim or an aperture cuts (#579): each wave's field (of ``lights``)
    traced on the edge of its light where a rim or an aperture stops it, as ``with_edge_rays``
    finds the edge (the lattice of its grid over the light, bisected on its sides,
    ``_lattice_edge``), with the phases measured from the wave's own chief ray. None where the
    wave was not laid over its light (no ``light_box``) or no edge is found.

    The edge is found with the obstructions seen through (``vane_shares.obstructions_recorded``):
    the MTF weighs the cells they cover into the grid (``trace_wavefronts(vane_shares=True)``,
    #395, #413), so the edge of a body or a vane (an SCT's secondary, at 0.2 to 0.3 of the
    pupil) is no rim and gets no ray. A side of the lattice whose unlit end is only covered by
    an obstruction is left out. The edge rays themselves are traced as the uncut pupil's are,
    an obstruction stopping them.

    Unlike ``with_edge_rays`` there is no test of ``is_smooth_between_rays``: only the place of
    the edge is used, not a wavefront taken as linear between the rays, and a perfect wavefront
    can fail that test (its RMS is next to nothing). About 900 edge rays and 8 traces a wave."""
    optic = build_optic(state)
    pupil_mm = _exit_pupil_to_image_mm(state)
    seen_through = has_obstruction_surfaces(optic)
    edges: list[PupilWave | None] = []
    for light, wave in zip(lights, waves):
        if wave.light_box is None or wave.chief is None or wave.unavailable_reason:
            edges.append(None)
            continue
        with obstructions_recorded(optic) if seen_through else contextlib.nullcontext([]):
            _lit, _part, edge_x, edge_y = _lattice_edge(
                state,
                optic,
                light,
                wave,
                wave.light_box,
                wave.samples_across,
                check_unlit=seen_through,
            )
        found = np.isfinite(edge_x) & np.isfinite(edge_y)
        if not found.any():
            edges.append(None)
            continue
        number = np.arange(int(found.sum()))
        (edge,) = _trace_lights(
            state,
            optic,
            [light],
            edge_x[found],
            edge_y[found],
            number,
            number,
            pupil_mm,
            chiefs=[wave.chief],
        )
        edges.append(None if edge.unavailable_reason else edge)
    return edges


def _box_grid(
    box: LightBox, samples_across: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A square grid over the box of the pupil that the light gets through, as ``pupil_grid``
    gives one over the whole pupil: x, y, row and column of the points in the unit disc."""
    line_x, line_y = _box_lines(box, samples_across)
    column, row = np.meshgrid(np.arange(samples_across), np.arange(samples_across))
    x, y = line_x[column], line_y[row]
    inside = x**2 + y**2 <= 1.0 + 1e-12
    return x[inside], y[inside], row[inside], column[inside]


def _box_lines(box: LightBox, samples_across: int) -> tuple[np.ndarray, np.ndarray]:
    """The pupil x of each column and the pupil y of each row of ``_box_grid``."""
    line_x, line_y = (
        np.linspace(
            box.centre[axis] - box.half_width[axis],
            box.centre[axis] + box.half_width[axis],
            samples_across,
        )
        for axis in (0, 1)
    )
    return line_x, line_y


def _trace_lights(
    state: OpticalState,
    optic: Optic,
    lights: list[AnyField],
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    row: np.ndarray,
    column: np.ndarray,
    pupil_mm: float = float("inf"),
    chiefs: list[ChiefRay | None] | None = None,
    vane_shares: bool = False,
    whole_pupil: bool = False,
) -> list[PupilWave]:
    """The pupil waves of fields, all traced with the same grid of pupil points (with their
    place ``row`` and ``column`` in it). ``pupil_mm`` is the distance from the exit pupil to
    the image plane (``_exit_pupil_to_image_mm``). Given ``chiefs`` (one for each field), the
    phases are measured from that wave's reference and not from the chief ray traced here.
    With ``vane_shares`` the obstructions are weighed, not traced (``trace_wavefronts``);
    ``whole_pupil`` says the grid is ``pupil_grid``'s, over the whole pupil, and asks for its
    light through counted over the disc (``vane_shares.lit_share``)."""
    waves = [PupilWave(light.wavelength_nm) for light in lights]
    # The chief ray (0, 0) goes first, then the grid.
    pupil_x, pupil_y = np.append(0.0, grid_x), np.append(0.0, grid_y)
    launched, unaimable = launch_fields_reporting(state, lights, optic, pupil_x, pupil_y)
    rays = join_rays(launched)
    # Read before the trace moves the rays on.
    start = np.column_stack([np.asarray(getattr(rays, name), dtype=float) for name in "xyz"])
    heading = np.column_stack([np.asarray(getattr(rays, name), dtype=float) for name in "LMN"])
    weigh_cells = vane_shares and has_obstruction_surfaces(optic)
    with obstructions_recorded(optic) if weigh_cells else contextlib.nullcontext([]) as crossings:
        trace_rays(optic, rays)
    arrived = transmitted(rays) & np.isfinite(np.asarray(rays.opd, dtype=float))
    end = np.column_stack([np.asarray(getattr(rays, name), dtype=float) for name in "xyz"])
    direction = np.column_stack([np.asarray(getattr(rays, name), dtype=float) for name in "LMN"])
    # Optiland's optical path, put right for ideal lenses (WORKAROUND: ideal_lens_path).
    groups = [slice(n * pupil_x.size, (n + 1) * pupil_x.size) for n in range(len(lights))]
    path = np.asarray(rays.opd, dtype=float) + path_correction(state, optic, lights, groups)
    # The rays are straight behind the last lens; a fold mirror there bends nothing.
    to_last_mm = state.last_back_z_ignoring_mirrors() - state.image_z
    source_medium = state.medium_at_source()
    with_cylinder = has_cylinders(state)

    for number, light in enumerate(lights):
        wave = waves[number]
        own = groups[number]
        chief = chiefs[number] if chiefs else None
        through = arrived[own][1:]
        open_share, shaded = None, np.zeros_like(through)
        if crossings:  # the grid's rays, after the chief ray
            open_share = open_shares(crossings, slice(own.start + 1, own.stop), row, column)
            shaded = through & (open_share == 0.0)
            through = through & (open_share > 0.0)  # a cell covered whole is a hole
            shaded &= _beside(through, shaded, row, column)  # the MTF needs only the edge
        wave.some_rays_cut = not bool(through.all())
        wave.rays_stopped = not bool(arrived[own][1:].all())
        brightness = ray_weights(state, light, pupil_x, pupil_y)[1:]
        wave.light_is_cut = bool((~through & (brightness > 0.0)).any())
        if number in unaimable:
            wave.unavailable_reason = CANNOT_FILL_STOP
            continue
        if through.sum() < 3:
            wave.unavailable_reason = "No light gets through"
            continue
        positions, directions = end[own], direction[own]
        # The chief ray is the reference even where an aperture blocks it: Optiland keeps tracing a
        # blocked ray, and Zemax takes its reference from the chief ray whatever stops it (#235:
        # twinkle_collection at +-10 deg, per-ray OPD 1400 waves off with the mean of the rays
        # that get through, 0.003 with the chief ray). Only a ray that misses a surface is lost.
        chief_traced = bool(
            np.isfinite(end[own][0]).all()
            and np.isfinite(direction[own][0]).all()
            and np.isfinite(path[own][0])
        )
        point = (
            chief.point
            if chief
            else (positions[0] if chief_traced else positions[1:][through].mean(axis=0))
        )
        # Lengths at the start and behind the last surface are in the media there (#188).
        index = image_index(state, light.wavelength_nm)
        at_start = medium_index(source_medium, light.wavelength_nm) * path_at_start(
            light, start[own], heading[own]
        )
        chief_cosine = (
            chief.cosine
            if chief
            else (directions[0, 2] if chief_traced else directions[1:, 2][through].mean())
        )
        radius_mm = pupil_mm / abs(chief_cosine)  # the reference sphere's
        to_sphere_mm = _to_reference_sphere_mm(point, positions, directions, radius_mm)
        phase = at_start + path[own] + index * to_sphere_mm
        reference = (
            chief.phase_mm if chief else (phase[0] if chief_traced else phase[1:][through].mean())
        )
        wave.chief_point_mm = (float(point[0]), float(point[1]))
        wave.tangent = _tangent_plane(state, point, chief_cosine)
        wave.phase_mm = (phase[1:] - reference)[through]
        landing = (point, positions[1:][through], directions[1:][through])
        # The sphere the PSF and MTF sum the light from: nearly always the same one.
        summed_mm = (
            chief.summed_radius_mm
            if chief
            else summed_radius_mm(state, light, landing, pupil_mm, chief_cosine)
        )
        wave_directions = _directions_from_sphere(point, positions, directions, summed_mm)
        summed_zero = chief.summed_phase_mm if chief else reference
        summed_phase = None
        if summed_mm != radius_mm:
            to_summed_mm = _to_reference_sphere_mm(point, positions, directions, summed_mm)
            summed_phase = at_start + path[own] + index * to_summed_mm
            if not chief:
                summed_zero = summed_phase[0] if chief_traced else summed_phase[1:][through].mean()
            wave.wavelet_phase_mm = (summed_phase[1:] - summed_zero)[through]
        wave.misses_sphere = np.isfinite(summed_mm) and not meets_sphere(*landing, summed_mm)
        # With a cylindrical lens the pupil is laid out on the reference sphere where every ray
        # meets it (#400); where the sphere is a plane (an exit pupil at infinity) or some miss
        # it, in the rays' own directions, all alike.
        laid_on_sphere = with_cylinder and meets_sphere(*landing, radius_mm)
        pupil_directions = (
            _directions_from_sphere(point, positions, directions, radius_mm)
            if laid_on_sphere
            else directions
        )
        wave.cosine_l = index * pupil_directions[1:, 0][through]
        wave.cosine_m = index * pupil_directions[1:, 1][through]
        wave.laid_on_sphere = laid_on_sphere
        wave.has_cylinder = with_cylinder
        wave.wavelet_l = index * wave_directions[1:, 0][through]
        wave.wavelet_m = index * wave_directions[1:, 1][through]
        wave.image_index = index
        wave.row, wave.column = row[through], column[through]
        wave.pupil_x, wave.pupil_y = grid_x[through], grid_y[through]
        wave.amplitude = np.sqrt(brightness[through])
        if has_gaussian_profile(state, light):  # the light's radius, measured as the NA is
            radii = gaussian_radii(state, light, wave.pupil_x, wave.pupil_y)
            wave.light_fill_factor = light_fill_factor(0.5 * float(np.ptp(radii, axis=1).max()))
        wave.fraction_through = share(through, brightness)
        if open_share is not None:
            wave.open_share = open_share[through]
            wave.fraction_through = float(np.sum(wave.ray_light) / np.sum(brightness))
            if whole_pupil and not wave.rays_stopped:
                # Counted over the disc, not the grid's staircase (#424).
                wave.fraction_through = lit_share(
                    crossings,
                    slice(own.start + 1, own.stop),
                    row,
                    column,
                    grid_x,
                    grid_y,
                    brightness,
                )
        if shaded.any():
            wave.shaded = PupilWave(
                light.wavelength_nm,
                phase_mm=(phase[1:] - reference)[shaded],
                cosine_l=index * pupil_directions[1:, 0][shaded],
                cosine_m=index * pupil_directions[1:, 1][shaded],
                wavelet_l=index * wave_directions[1:, 0][shaded],
                wavelet_m=index * wave_directions[1:, 1][shaded],
                wavelet_phase_mm=(
                    np.empty(0)
                    if summed_phase is None
                    else (summed_phase[1:] - summed_zero)[shaded]
                ),
                tangent=wave.tangent,
                image_index=index,
                row=row[shaded],
                column=column[shaded],
            )

        wave.divergence_urad = rms_divergence_urad(directions[1:][through], brightness[through])
        chief_direction = (
            chief.direction
            if chief
            else (directions[0] if chief_traced else directions[1:][through].mean(axis=0))
        )
        wave.plane_phase_mm, wave.across_mm, plane_zero_mm = _on_plane_across_chief_ray(
            at_start + path[own],
            positions,
            directions,
            _on_exit_pupil(point, chief_direction, pupil_mm),
            chief_direction,
            through,
            index,
            chief.plane_phase_mm if chief else None,
            chief_traced,
        )
        wave.chief = ChiefRay(
            point,
            chief_direction,
            chief_cosine,
            reference,
            plane_zero_mm,
            summed_mm,
            summed_zero,
        )

        on_image = positions[1:, :2][through]
        slopes = directions[1:, :2][through] / directions[1:, 2:][through]
        at_last = on_image + slopes * to_last_mm
        wave.image_mm = on_image
        wave.spot_rms_mm = _rms_spread(on_image)
        wave.focus_ratio = wave.spot_rms_mm / max(_rms_spread(at_last), 1e-12)
        if with_cylinder:  # a line focus is an image too (#400)
            wave.focus_ratio = min(wave.focus_ratio, narrowest_ratio(on_image, at_last))
            wave.fresnel_number = fresnel_number(
                wave, radius_mm if laid_on_sphere else float("inf"), at_last
            )
    return waves


def _tangent_plane(
    state: OpticalState, point: np.ndarray, chief_cosine: float
) -> TangentPlane | None:
    """The tangent plane of the image surface at ``point`` (P, the chief ray's), where the PSF
    and MTF are laid out (``PupilWave.tangent``, #570); None where it is the plane across the
    axis: a flat image, or P at the vertex of a bowl, or a point the surface does not reach."""
    if not np.isfinite(point[:2]).all():
        return None
    normal = image_normal(image_shape(state), point[0], point[1])
    if normal is None:
        return None
    return TangentPlane.at(normal, 1.0 if chief_cosine >= 0.0 else -1.0)


def _beside(lit: np.ndarray, rays: np.ndarray, row: np.ndarray, column: np.ndarray) -> np.ndarray:
    """For each grid ray, True if it is one of ``rays`` and a ray of ``lit`` is next to it
    (one of its eight neighbours in the grid)."""
    grid = np.zeros((int(row.max()) + 3, int(column.max()) + 3), dtype=bool)
    grid[row[lit] + 1, column[lit] + 1] = True
    near = np.zeros_like(grid)
    for step_row in (-1, 0, 1):
        for step_column in (-1, 0, 1):
            near |= np.roll(grid, (step_row, step_column), axis=(0, 1))
    return rays & near[row + 1, column + 1]


def _exit_pupil_to_image_mm(state: OpticalState) -> float:
    """The distance (mm, along the axis) from the exit pupil to the image plane: positive where
    the pupil is in front of it (real), negative where it is behind (virtual), infinite if
    there is none (telecentric) or it cannot be found."""
    distance = exit_pupil_distance_mm(state)
    return float("inf") if distance is None else distance


def summed_radius_mm(
    state: OpticalState,
    light: AnyField,
    rays: tuple[np.ndarray, np.ndarray, np.ndarray],
    pupil_mm: float,
    chief_cosine: float,
) -> float:
    """The radius (mm) of the sphere about P that the PSF and the MTF sum the light from: the
    exit pupil's, unless the light is an object point's cone and narrower at that pupil than where
    it leaves the last lens or curved mirror; then the one through the back of that.

    Fresnel's integral from any sphere gives the field at P if the rays give the light on that
    sphere, which near a focus they do not. The exit pupil is where the edge of a beam, or of a
    filled stop, is sharp, so the sum from it is right however near the focus it lies: the exact
    field agrees to 0.001 at 1.5 Fresnel zones, where a sum of plane waves puts the PSF up to 0.14
    of its peak off (0.6 mm beam, f = 100 mm, 15 mm out of focus). The cone of an object point has
    no edge there: it is given by its angle, and the pupil is only where the chief rays cross.
    Where the light is narrower there than at the last lens, the pupil is the nearer of the two to
    the focus. An AC254-050-A whose pupil is 1.4 mm from the focus had the Strehl ratio 0.011
    where 0.257 is exact 1 mm out of focus, at 2.3 Fresnel zones (#558), and 0.106 for 0.374 in
    focus at 7.8; from the lens it is right to 0.002. Plane waves are up to 0.015 off there: they
    put the cone's edge at infinity.

    A plane on which some ray misses its sphere is as good as on the pupil: the light there is
    no image, and the sum is given up (``PupilWave.misses_sphere``), as it is on either side,
    where the phases on so small a sphere are too steep for the rays. With a cylindrical lens
    plane waves are summed there, as the pupil is then laid out (``cylinder_wavefront``).

    Widths are compared, not distances to the image, so moving the image plane never changes the
    choice. Moving an element can: where the widths are equal both spheres are as far from
    the focus, D, and the defocus differs by at most twice the image's distance from focus
    over D (the Strehl ratio by 0.05 at 6 mm of 200, by nothing in focus).

    ``rays``: P, and the positions and directions of the rays that get through, where they meet
    the image. ``pupil_mm`` is the exit pupil's distance along the axis, and ``chief_cosine``
    the chief ray's direction cosine along it."""
    exit_radius_mm = pupil_mm / abs(chief_cosine)
    if has_cylinders(state) and not meets_sphere(*rays, exit_radius_mm):
        return float("inf")
    lens_mm = state.image_z - state.focusing_elements[-1].back_z
    if (
        not np.isfinite(pupil_mm)
        or lens_mm <= 0.0
        or not isinstance(light, ObjectPoint)
        or filled_stop(state) is not None
    ):
        return exit_radius_mm
    _, positions, directions = rays
    slopes = directions[:, :2] / directions[:, 2:]
    at_pupil, at_lens = (
        _rms_spread(positions[:, :2] - slopes * distance) for distance in (pupil_mm, lens_mm)
    )
    return exit_radius_mm if at_pupil >= at_lens else lens_mm / abs(chief_cosine)


def _to_reference_sphere_mm(
    point: np.ndarray, positions: np.ndarray, directions: np.ndarray, radius_mm: float
) -> np.ndarray:
    """How far (mm) each ray goes from where it meets the image plane to the reference sphere
    of the exit pupil, so that its phase is the optical path difference Zemax gives (#199).

    The sphere is centred on ``point``, the chief ray's image, and has ``radius_mm``: negative
    for a virtual exit pupil, behind the image (the sphere is then crossed after the plane). A
    ray ``s`` to the side of ``point`` meets a real pupil's sphere ``R - sqrt(R^2 - s^2)``
    further back than it would a plane across the ray through ``point``, about ``s^2 / 2 R``:
    a tenth of a wave for a 50 um spot with the pupil 40 mm away. The distance to that plane is
    the first term, so an infinite radius gives the plane waves.

    A ray whose line passes further than ``radius_mm`` from ``point`` never meets the sphere,
    which happens where the exit pupil is nearer the image plane than the light is wide (a pupil
    on the image plane, as for a relay that images its stop there, or a spot as big as the
    distance to the pupil). Zemax then adds nothing: the phase is the path to the image plane
    alone (#218; its OPD is that to 0.001 waves, ray by ray, on both of those designs, and
    equals this sphere's near crossing to 0.001 waves where the rays do meet it).
    """
    offset = point - positions
    along = np.sum(offset * directions, axis=1)
    if not np.isfinite(radius_mm):
        return along
    sideways_squared = np.sum(offset**2, axis=1) - along**2
    radius = abs(radius_mm)
    inside = sideways_squared < radius**2
    root = np.sqrt(np.where(inside, radius**2 - sideways_squared, 0.0))
    return np.where(inside, along + np.sign(radius_mm) * (radius - root), 0.0)


def _directions_from_sphere(
    point: np.ndarray, positions: np.ndarray, directions: np.ndarray, radius_mm: float
) -> np.ndarray:
    """The unit vector along which each ray's wavelet travels to ``point`` from where the ray
    crosses the reference sphere of ``_to_reference_sphere_mm`` (#198).

    The wavelet (Huygens) from a point of the sphere reaches the image around ``point`` as a
    plane wave along the line from that point to ``point``, whatever the direction the ray has
    there: the two differ by the ray's transverse aberration over the pupil distance, 1.6 mrad
    for a 60 um spot at 39 mm, 7 % of the beam's own half angle. The ray's own direction is
    kept for an infinite radius (a plane), a pupil on the image plane itself (radius 0), and for a
    ray that misses the sphere.
    """
    if not np.isfinite(radius_mm) or radius_mm == 0.0:
        return directions
    offset = point - positions
    along = np.sum(offset * directions, axis=1)
    sideways_squared = np.sum(offset**2, axis=1) - along**2
    radius = abs(radius_mm)
    inside = sideways_squared < radius**2
    root = np.sqrt(np.where(inside, radius**2 - sideways_squared, 0.0))
    crossing = positions + (along - np.sign(radius_mm) * root)[:, None] * directions
    toward = np.sign(radius_mm) * (point - crossing) / radius
    return np.where(inside[:, None], toward, directions)


def _on_exit_pupil(point: np.ndarray, direction: np.ndarray, pupil_mm: float) -> np.ndarray:
    """Where the chief ray, which meets the image plane at ``point``, crosses the plane of the
    exit pupil, ``pupil_mm`` in front of it (behind it if negative). ``point`` itself where
    there is no exit pupil at a finite distance."""
    if not np.isfinite(pupil_mm):
        return point
    return point - direction * (pupil_mm / direction[2])


def _on_plane_across_chief_ray(
    path_mm: np.ndarray,
    positions: np.ndarray,
    directions: np.ndarray,
    point: np.ndarray,
    chief_direction: np.ndarray,
    through: np.ndarray,
    index: float = 1.0,
    zero_mm: float | None = None,
    chief_traced: bool = False,
) -> tuple[np.ndarray, np.ndarray, float]:
    """The rays that get through, carried to the plane through ``point`` across the chief ray:
    their optical path there (less the chief ray's if ``chief_traced``, else their mean, or
    ``zero_mm`` if given: rays of one wave traced in two goes must share the zero), and where
    they cross it, (u, v) from ``point`` with u near x and v near y. The zero used is returned
    last. Zeroed at the chief ray, as the reference sphere's phases are, piston (Z1) is
    measured from it, as Zemax's is.

    The plane is across the chief ray and not the rays' mean direction, as Zemax's reference
    for a collimated output (#219): the two differ by the field's own aberration, which
    changed the RMS wavefront by up to 1 % on the Keplerian telescope.

    ``path_mm``, ``positions`` and ``directions`` are those of every ray where it ends, the
    chief ray first; ``through`` picks out the grid rays that arrive. ``chief_direction`` is
    that of the chief ray (the mean direction of the rays if it is blocked). ``index`` is that
    of the medium they are in.
    """
    normal = chief_direction / np.linalg.norm(chief_direction)
    to_plane_mm = (point - positions) @ normal / (directions @ normal)
    phase = path_mm + index * to_plane_mm
    from_point = positions + to_plane_mm[:, None] * directions - point
    u_axis = np.cross([0.0, 1.0, 0.0], normal)
    u_axis = u_axis / np.linalg.norm(u_axis)
    axes = np.column_stack([u_axis, np.cross(normal, u_axis)])
    if zero_mm is None:
        zero_mm = phase[0] if chief_traced else phase[1:][through].mean()
    phase = phase[1:][through]
    return phase - zero_mm, from_point[1:][through] @ axes, float(zero_mm)


def _rms_spread(points: np.ndarray) -> float:
    """The RMS distance of points (n x 2) from their middle."""
    return float(np.sqrt(np.mean(np.sum((points - points.mean(axis=0)) ** 2, axis=1))))


def path_at_start(light: AnyField, start: np.ndarray, heading: np.ndarray) -> np.ndarray:
    """Each ray's optical path (mm) where it is launched, which puts the rays of a field on
    one wavefront; only differences matter."""
    if not isinstance(light, BeamField):  # they leave one point
        return np.zeros(len(start))
    if abs(light.vergence_dioptres) < PLANE_BEAM_VERGENCE_DIOPTRES:
        return start @ heading[0]  # a plane wave across the first ray's direction
    # All the rays' lines pass through one point: the least-squares meeting of them.
    across = np.eye(3) - heading[:, :, None] * heading[:, None, :]
    centre = np.linalg.solve(across.sum(axis=0), np.einsum("nij,nj->i", across, start))
    # The distance along each ray from the point: negative where the point is still ahead (a
    # converging beam, or a diverging one whose virtual point is beyond the launch plane).
    return np.sum((start - centre) * heading, axis=1)


def output_is_collimated(
    state: OpticalState, light: AnyField, wave: PupilWave | None = None
) -> bool:
    """True if a field leaves the lenses collimated and makes no image on the image plane.

    A narrow cone brought to a focus diverges by less than the limit of ``collimation`` too,
    so the angle alone does not decide. ``wave`` is the field's traced wavefront, if the
    caller has it (``selected_wave``); else it is traced.
    """
    if wave is None:
        (wave,) = trace_wavefronts(state, [light], SWEEP_PUPIL_SAMPLES)
    return not wave.unavailable_reason and wave.is_collimated and not wave.has_image


def selected_wave(state: OpticalState) -> PupilWave:
    """The selected field's wavefront, traced as the PSF traces it: what both
    ``psf_unavailable_reason`` and ``output_is_collimated`` can be given, to trace it once."""
    (wave,) = trace_wavefronts(state, [state.selected_field], PSF_PUPIL_SAMPLES)
    return wave


def psf_unavailable_reason(state: OpticalState, wave: PupilWave | None = None) -> str:
    """Why the selected field has no PSF ("" if it has one): ``no_image_reason``, or with a
    cylindrical lens a section whose light the sum over the pupil cannot focus
    (``cylinder_wavefront.NOT_FOCUSED_REASON``). ``wave``: its ``selected_wave``, if the
    caller has it; else it is traced."""
    if wave is None:
        wave = selected_wave(state)
    return no_image_reason(wave) or (
        NOT_FOCUSED_REASON if wave.fresnel_number < MIN_FRESNEL_NUMBER else ""
    )


def no_image_reason(wave: PupilWave) -> str:
    """Why a pupil wave has no PSF to try ("" if it has): no light, or a collimated output. A
    plane far from any focus has one to try, which may be too steep for the rays (#218)."""
    if wave.unavailable_reason or wave.has_image:
        return wave.unavailable_reason
    return COLLIMATED_PSF_REASON if wave.is_collimated else ""
