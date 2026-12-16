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

The PSF needs an image: for a collimated output there is none to give. An image plane far from
any focus (#218) still has a wavefront error and RMS, as Zemax gives them (a large defocus is a
large error): the reference sphere is defined wherever the plane is. The PSF and Strehl ratio are
given only where the grid of rays can follow the phase (below); a plane far from focus usually
has a wavefront too steep for that, and says so (``OUT_OF_FOCUS_PSF_REASON``).

A **collimated output** (as in ``collimation``) still has a wavefront error and a Strehl
ratio (#114): its wavefront is compared with a plane wave travelling along the chief ray (as
Zemax's reference at an exit pupil at infinity: not along the beam's mean direction, which
differs from it by the field's own aberration, #219), where it crosses the image plane, with
tilt taken away. Each ray's phase is its path to a plane across the chief ray (the mean of the
rays when the chief ray cannot be traced). With no image there is no reference sphere to move, and
Zemax takes the tilt out as a plane in the normalised pupil coordinates (px, py) of the rays,
not in positions on the plane: this reproduces its RMS wavefront on the Keplerian telescope to
0.2 %, where the positions were 1.1 % high (#219). The Strehl ratio is the one that a perfect
lens placed there would give, so it is computed as for an image, with that lens's direction
cosines -u / f and -v / f for the ray at (u, v) on the plane (see
``PupilWave.against_plane_wave``). Its focal length cancels out of both numbers.

With aberrations too large for the grid to follow, the rays are traced more finely, and if
that is still not enough no PSF or Strehl ratio is given (it is far below the limit).
Optiland gives ideal (paraxial) lenses the wrong optical path off the axis, which
``ideal_lens_path`` puts right here.

It has no Qt code.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import NamedTuple

import numpy as np
from optiland.optic import Optic

from raycrafter.core import obstructions, scanners
from raycrafter.core.analysis import transmitted
from raycrafter.core.beam_profile import (
    airy_note,
    ray_weights,
    share,
)
from raycrafter.core.collimation import COLLIMATED_DIVERGENCE_URAD, rms_divergence_urad
from raycrafter.core.cylinders import cylinder_reason
from raycrafter.core.field_sweep import checked_max_angle, why_no_sweep
from raycrafter.core.fields import swung_to_angle
from raycrafter.core.ideal_lens_path import path_correction
from raycrafter.core.light_guide import light_guide_reason
from raycrafter.core.media import image_index, medium_index
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.overlays import exit_pupil_distance_mm
from raycrafter.core.pupil_density import (
    cosine_along_axis,
    cosine_amplitude_factor,
    cosine_jacobian,
    psf_weight_factor,
    pupil_cell_area,
)
from raycrafter.core.pupil_fit import (
    LOCATE_HALF_STEP,
    LightBox,
    edge_locator,
    find_light_box,
    get_through,
)
from raycrafter.core.pupil_quadrature import polar_nodes
from raycrafter.core.ray_launch import (
    ChiefMemory,
    join_rays,
    launch_fields_reporting,
    trace_rays,
)
from raycrafter.core.rim_quadrature import lit_triangles
from raycrafter.core.state import AnyField, BeamField, OpticalState
from raycrafter.core.vane_shares import has_vanes, open_shares, vanes_recorded

DIFFRACTION_LIMIT_STREHL = 0.8
PSF_PUPIL_SAMPLES = 65  # rays across the pupil for the PSF
SWEEP_PUPIL_SAMPLES = 33  # ... and for the sweep over field angle ...
FINE_PUPIL_SAMPLES = 129  # ... or this many where the wavefront is too steep for those
# The share of a lit triangle's area counted at its corners, the rest at its centre: the exact
# integral of the product of two linear functions (``PupilWave.nodes``).
CORNER_SHARE = 0.25
# ``PupilWave.is_smooth_between_rays``: the largest step between neighbouring rays, in RMSs.
EDGE_RAYS_LARGEST_STEP_RMS = 2.0
# ``PupilWave.has_no_jumps``, for the quadrature points, which do not interpolate between rays:
# a smooth wavefront of 33 rays across steps up to 2.7 RMSs at the edge of an asphere's pupil; one
# that jumps (twinkle_collection, 4f_scan_system: rays missing the reference sphere) 5 or more.
QUADRATURE_LARGEST_STEP_RMS = 4.0
PSF_PIXELS = 128  # along each side of the PSF picture
PSF_HALF_WIDTH_AIRY = 5.0  # the picture reaches at least this many Airy radii from its centre
PSF_SPOT_MARGIN = 2.5  # ... and this many RMS radii of the geometric spot
WAVEFRONT_POINTS = 11  # field angles from 0 to the largest
# There is an image only where the rays have narrowed to less than this much of what leaves
# the last element.
FOCUS_SHRINK = 0.5
# The most the phase may change between neighbouring rays (waves) for their sum to be right.
LARGEST_PHASE_STEP_WAVES = 0.5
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
# The Strehl search first looks this many Airy radii (and RMS spot radii) around where the
# wavefront's tilt puts the image, in steps of this fraction of an Airy radius.
PEAK_SEARCH_AIRY_RADII = 4.0
PEAK_SEARCH_SPOT_RADII = 2.0
PEAK_SEARCH_STEP_AIRY_RADII = 0.25
PEAK_SEARCH_MOST_PIXELS = 129
TOO_ABERRATED_PSF_REASON = (
    "The aberrations are too large for a diffraction calculation: far below the diffraction "
    "limit. The spot diagram is the better guide"
)
# The perfect lens of ``PupilWave.against_plane_wave``; any focal length gives the same numbers.
PERFECT_LENS_FOCAL_LENGTH_MM = 1000.0


@dataclass
class ChiefRay:
    """What a wave's phases are measured from, kept so that more rays can be traced to the
    same reference (``with_edge_rays``)."""

    point: np.ndarray  # P (x, y, z): the reference sphere's centre
    direction: np.ndarray  # of the chief ray (the mean of the rays if it cannot be traced)
    cosine: float  # along the axis
    phase_mm: float  # of the chief ray (the mean if it cannot be traced): zero of ``phase_mm``
    plane_phase_mm: float  # the same for the phases on the plane across it


class Nodes(NamedTuple):
    """The samples of a wave's integrals over the pupil: its rays, and where it has them the
    rays on the edge of the light (``PupilWave.nodes``)."""

    phase_mm: np.ndarray
    cosine_l: np.ndarray
    cosine_m: np.ndarray
    pupil_x: np.ndarray
    pupil_y: np.ndarray
    weight: np.ndarray  # what each counts for in the RMS: amplitude times area


@dataclass
class PupilWave:
    """The plane waves arriving from one field's pupil, at the point P on the image plane."""

    wavelength_nm: float
    chief_point_mm: tuple[float, float] = (float("nan"), float("nan"))  # P: x, y
    # One value for each ray that gets through:
    phase_mm: np.ndarray = field(default_factory=lambda: np.empty(0))  # optical path at P
    # Optical direction cosines: n' times the ray's, n' being the index at the image.
    cosine_l: np.ndarray = field(default_factory=lambda: np.empty(0))
    cosine_m: np.ndarray = field(default_factory=lambda: np.empty(0))
    # The same for the wavelet from the ray's point on the reference sphere, which sums to the
    # PSF (``_directions_from_sphere``); if empty, the ray's own are used.
    wavelet_l: np.ndarray = field(default_factory=lambda: np.empty(0))
    wavelet_m: np.ndarray = field(default_factory=lambda: np.empty(0))
    image_index: float = 1.0  # n', of the medium the image is in
    # True if the tilt is taken out as a plane in the pupil coordinates, not in the cosines: for a
    # collimated output (``against_plane_wave``), which has no image.
    tilt_in_pupil: bool = False
    # Its place in the grid across the pupil.
    row: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    column: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    # Its place in the entrance pupil, as a fraction of its radius (x, y).
    pupil_x: np.ndarray = field(default_factory=lambda: np.empty(0))
    pupil_y: np.ndarray = field(default_factory=lambda: np.empty(0))
    # Where it meets the image plane (x, y in mm; n x 2).
    image_mm: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))
    # Of its wave: the square root of the ray's brightness (``beam_profile.ray_weights``).
    amplitude: np.ndarray = field(default_factory=lambda: np.empty(0))
    # The share of its cell of the pupil that spider vanes leave open (``vane_shares``, #413),
    # where the grid was traced with the vanes weighed that way; empty: every cell is whole.
    open_share: np.ndarray = field(default_factory=lambda: np.empty(0))
    fraction_through: float = 0.0  # of the light launched
    # Where the light is cut by a rim (``rim_quadrature``): the extra rays traced on the edge of
    # the light, and the triangles the lit part is cut into (corners: numbers of rays, this
    # wave's and then ``rim``'s; areas in cells of the grid). They are for the integrals of
    # the wavefront (``nodes``: RMS, map); the PSF and MTF use the grid alone. Empty / None:
    # every ray stands for one cell.
    rim: PupilWave | None = None
    # For an uncut pupil, the same field traced at the points of ``pupil_quadrature`` and the
    # share of the pupil's area each stands for: ``nodes`` integrates over them instead of the
    # grid, for an RMS wavefront that does not depend on the grid's staircase (#271).
    quadrature: PupilWave | None = None
    quadrature_share: np.ndarray = field(default_factory=lambda: np.empty(0))
    # The box of the pupil the grid was laid over and the rays across it, where it was
    # (``with_edge_rays`` needs them).
    light_box: LightBox | None = None
    samples_across: int = 0
    triangles: np.ndarray = field(default_factory=lambda: np.empty((0, 3), dtype=int))
    triangle_areas: np.ndarray = field(default_factory=lambda: np.empty(0))
    chief: ChiefRay | None = None
    # True if the standard grid over the whole pupil had rays blocked: the rays are then those
    # of a grid over the light that gets through (``trace_wavefronts``).
    some_rays_cut: bool = False
    spot_rms_mm: float = float("nan")  # of the rays on the image plane (geometric)
    focus_ratio: float = float("nan")  # their spread there over that leaving the last element
    divergence_urad: float = float("nan")  # RMS angle of the rays to their mean direction
    # The same rays on a plane through P across the chief ray: the optical path to it, and where
    # each crosses it, (u, v) from P (n x 2).
    plane_phase_mm: np.ndarray = field(default_factory=lambda: np.empty(0))
    across_mm: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))
    unavailable_reason: str = ""

    @property
    def wavelength_mm(self) -> float:
        """The wavelength in mm."""
        return self.wavelength_nm * 1e-6

    @property
    def has_image(self) -> bool:
        """True if the rays have narrowed to an image on the image plane."""
        return self.focus_ratio < FOCUS_SHRINK

    @property
    def is_collimated(self) -> bool:
        """True if the rays leave the lenses collimated."""
        return self.divergence_urad < COLLIMATED_DIVERGENCE_URAD

    def against_plane_wave(self) -> PupilWave:
        """This wavefront compared with a plane wave: as a perfect lens on the plane would
        bring it to a focus (see the module docstring). Its ``intensity`` is then that in the
        lens's focal plane."""
        return replace(
            self,
            phase_mm=self.plane_phase_mm,
            cosine_l=-self.across_mm[:, 0] / PERFECT_LENS_FOCAL_LENGTH_MM,
            cosine_m=-self.across_mm[:, 1] / PERFECT_LENS_FOCAL_LENGTH_MM,
            wavelet_l=np.empty(0),
            wavelet_m=np.empty(0),
            image_index=1.0,  # the perfect lens focuses in air
            tilt_in_pupil=True,
            rim=None if self.rim is None else self.rim.against_plane_wave(),
            quadrature=None if self.quadrature is None else self.quadrature.against_plane_wave(),
        )

    @property
    def psf_cosines(self) -> tuple[np.ndarray, np.ndarray]:
        """The direction cosines (L, M) of the waves whose sum is the PSF (#198): those of the
        wavelets from the reference sphere if there are some, else the rays' own."""
        if self.wavelet_l.size:
            return self.wavelet_l, self.wavelet_m
        return self.cosine_l, self.cosine_m

    def _cosine_jacobian(self, wavelets: bool) -> np.ndarray:
        """J = |d(L, M) / d(px, py)| at each ray (``pupil_density``), of the rays' own cosines
        or of the wavelets' (``psf_cosines``)."""
        cosine_l, cosine_m = self.psf_cosines if wavelets else (self.cosine_l, self.cosine_m)
        return cosine_jacobian(
            self.row, self.column, self.pupil_x, self.pupil_y, cosine_l, cosine_m
        )

    def _times_open(self, values: np.ndarray) -> np.ndarray:
        """``values`` (one for each ray) times the share of the ray's cell that the vanes leave
        open (``open_share``), where there is one."""
        return values * self.open_share if self.open_share.size else values

    @property
    def ray_light(self) -> np.ndarray:
        """The light each ray stands for: its brightness (``amplitude`` squared) times the
        share of its cell that the vanes leave open."""
        return self._times_open(self.amplitude**2)

    @cached_property
    def _whole_cell_weights(self) -> np.ndarray:
        """``psf_ray_weights`` of whole cells, with no vane in them."""
        cosine_n = cosine_along_axis(self.image_index, self.cosine_l, self.cosine_m)
        return self.amplitude * psf_weight_factor(self._cosine_jacobian(False), cosine_n)

    @property
    def psf_ray_weights(self) -> np.ndarray:
        """The factor on each ray's wave in the PSF sum: its amplitude (sqrt of its brightness)
        times sqrt(J / N), which makes the sum conserve energy where the rays spread unevenly
        over direction cosine (``pupil_density``, #236), times the share of its cell that the
        vanes leave open (``open_share``, #413). J and N are those of the ray itself:
        its tube of light. (The wavelets' cosines differ by the transverse aberration over the
        pupil distance, which is already in the phases: their J gave a Strehl ratio 0.006 below
        Zemax's for the clipped fold relay, whose rays' J is even to 2 %.)"""
        return self._times_open(self._whole_cell_weights)

    @cached_property
    def cosine_amplitude(self) -> np.ndarray:
        """The amplitude of the pupil per unit area of the rays' own (L, M): the ray's
        amplitude times (J N)^-1/2 (``pupil_density``, #236), times the share of its cell
        that the vanes leave open, for the MTF."""
        cosine_n = cosine_along_axis(self.image_index, self.cosine_l, self.cosine_m)
        return self._times_open(
            self.amplitude * cosine_amplitude_factor(self._cosine_jacobian(False), cosine_n)
        )

    @cached_property
    def psf_total_over_peak_mm2(self) -> float:
        """The PSF summed over the whole image plane, in mm^2 (1 at the peak of a perfect
        wavefront), by Parseval: each ray's plane wave stands for the area of (L, M) its cell
        covers, J times the cell's own area (J of the wavelets' cosines, which are what the PSF
        sums), and the squares of its weight over that area add: lambda^2 sum(w^2 / (J cell))
        over the square of the sum of the weights. A cell the vanes cover in part (#413) adds
        its whole cell's w^2 times the share left open: the light through it, all of which
        reaches the plane somewhere (some far out, in the vanes' spikes)."""
        cell = pupil_cell_area(self.row, self.column, self.pupil_x, self.pupil_y)
        return float(
            self.wavelength_mm**2
            * np.sum(self._times_open(self._whole_cell_weights**2) / self._cosine_jacobian(True))
            / (cell * np.sum(self.psf_ray_weights) ** 2)
        )

    def without_tilt(self, values: np.ndarray) -> np.ndarray:
        """``values`` (one for each ray) less their least-squares plane (piston and tilt), each
        ray counted by its amplitude, as Zemax's RMS wavefront does (#244). The plane is in the
        rays' direction cosines where there is an image, and in their normalised pupil
        coordinates for a collimated output (``tilt_in_pupil``): as Zemax's RMS wavefront
        (centroid) does, see the module docstring."""
        if self.tilt_in_pupil:
            return _fit_plane(values, self.pupil_x, self.pupil_y, np.sqrt(self.amplitude))[1]
        return _fit_plane(values, self.cosine_l, self.cosine_m, np.sqrt(self.amplitude))[1]

    def psf_centre_mm(self) -> tuple[float, float]:
        """Where the tilt of the wavefront puts the image: the centroid of the PSF (offsets
        from P, mm). The plane is fitted in the wavelets' direction cosines (``psf_cosines``),
        each counted by its weight in the PSF sum (``psf_ray_weights``): it is where the light
        goes, not a convention for the error."""
        cosine_l, cosine_m = self.psf_cosines
        coefficients = _fit_plane(self.phase_mm, cosine_l, cosine_m, self.psf_ray_weights)[0]
        return -float(coefficients[1]), -float(coefficients[2])

    @property
    def error_waves(self) -> np.ndarray:
        """Each ray's wavefront error in waves, with the mean and tilt taken away."""
        return self.without_tilt(self.phase_mm) / self.wavelength_mm

    @property
    def nodes(self) -> Nodes:
        """The samples the wavefront is integrated over (RMS, map): the rays, each standing for a
        cell of the grid. Where a rim cuts the light (``triangles``) the wavefront is taken as
        piecewise linear over the triangles of the lit part, and integrated exactly: a triangle's
        area counts ``CORNER_SHARE`` (a quarter) at its corners, a third each, and the rest at
        its centre, at the mean of its corners' values. That is exact for the product of two
        linear functions, so for the RMS and the plane fitted out of it.

        Where the pupil is uncut and the wavefront smooth (``with_quadrature``) the samples are
        instead the rays traced at the polar Gauss-Legendre points, each standing for its share of
        the pupil's area."""
        if self.quadrature is not None:
            each = self.quadrature
            return Nodes(
                each.phase_mm,
                each.cosine_l,
                each.cosine_m,
                each.pupil_x,
                each.pupil_y,
                each.amplitude * self.quadrature_share,
            )
        weight = self._times_open(self.amplitude)
        if self.rim is None or not self.triangles.size:
            return Nodes(
                self.phase_mm, self.cosine_l, self.cosine_m, self.pupil_x, self.pupil_y, weight
            )
        edge = self.rim
        values = [
            np.concatenate([own, extra])
            for own, extra in (
                (self.phase_mm, edge.phase_mm),
                (self.cosine_l, edge.cosine_l),
                (self.cosine_m, edge.cosine_m),
                (self.pupil_x, edge.pupil_x),
                (self.pupil_y, edge.pupil_y),
                (weight, edge.amplitude),
            )
        ]
        *quantities, amplitude = values
        light = self.triangle_areas * amplitude[self.triangles].mean(axis=1)
        at_corners = np.bincount(
            self.triangles.ravel(), weights=np.repeat(light / 3.0, 3), minlength=amplitude.size
        )
        at_centres = [quantity[self.triangles].mean(axis=1) for quantity in quantities]
        weights = np.concatenate([CORNER_SHARE * at_corners, (1.0 - CORNER_SHARE) * light])
        phase, cosine_l, cosine_m, pupil_x, pupil_y = (
            np.concatenate([each, centre]) for each, centre in zip(quantities, at_centres)
        )
        return Nodes(phase, cosine_l, cosine_m, pupil_x, pupil_y, weights)

    def _error_at(self, nodes: Nodes, values: np.ndarray) -> np.ndarray:
        """``values`` at the ``nodes`` less their weighted least-squares plane (piston and tilt),
        in the coordinates ``without_tilt`` fits in. Each node counts by the square root of its
        weight, as ``without_tilt`` counts a ray by its amplitude."""
        first, second = (
            (nodes.pupil_x, nodes.pupil_y)
            if self.tilt_in_pupil
            else (nodes.cosine_l, nodes.cosine_m)
        )
        return _fit_plane(values, first, second, np.sqrt(nodes.weight))[1]

    @property
    def rms_waves(self) -> float:
        """The RMS wavefront error in waves, over the light that gets through (``nodes``), with
        piston and tilt taken away as ``without_tilt`` does; NaN with no light."""
        if not self.phase_mm.size:
            return float("nan")
        nodes = self.nodes
        error = self._error_at(nodes, nodes.phase_mm)
        return float(np.sqrt(np.average((error / self.wavelength_mm) ** 2, weights=nodes.weight)))

    def focus_parabola(self) -> tuple[float, float, float]:
        """The wavefront variance (waves^2) with the image plane moved by t mm along the axis:
        a + 2 b t + c t^2, returned as (a, b, c).

        Moving the plane by t carries P along the axis, which adds t N to the phase of a ray
        with optical direction cosine N (n' times the ray's); a sideways move of P adds only
        tilt, which is taken away. So with e the error now and f what is left of N without its
        mean and tilt, the error is e + t f, exactly: nothing is traced again. The variance is
        taken over the same ``nodes`` as ``rms_waves``, so a is its square, and each counts by
        its amplitude (#244). That is also the variance in Marechal's estimate of the Strehl
        ratio of an apodised pupil, whose PSF sums the amplitudes. NaNs for no light."""
        if not self.phase_mm.size:
            return (float("nan"),) * 3
        nodes = self.nodes
        cosine_n = np.sqrt(self.image_index**2 - nodes.cosine_l**2 - nodes.cosine_m**2)
        error = self._error_at(nodes, nodes.phase_mm) / self.wavelength_mm
        defocus = self._error_at(nodes, cosine_n) / self.wavelength_mm
        weight = nodes.weight / nodes.weight.sum()
        return (
            float(np.sum(weight * error**2)),
            float(np.sum(weight * error * defocus)),
            float(np.sum(weight * defocus**2)),
        )

    def best_focus_offset_mm(self) -> float:
        """How far behind the image plane (mm) the RMS wavefront error is smallest: the lowest
        point of ``focus_parabola``, over the same ``nodes`` as ``rms_waves`` (so, for an uncut
        pupil after ``with_quadrature``, the quadrature points, #275). NaN for parallel rays or
        no light."""
        _a, cross, curvature = self.focus_parabola()
        return -cross / curvature if curvature > 0.0 else float("nan")

    @property
    def numerical_aperture(self) -> float:
        """Half the widest spread of the optical direction cosines: n' sin(theta')."""
        if not self.phase_mm.size:
            return 0.0
        return 0.5 * float(max(np.ptp(self.cosine_l), np.ptp(self.cosine_m)))

    @property
    def airy_radius_mm(self) -> float:
        """0.61 wavelength (in vacuum) / NA; NaN for parallel rays."""
        na = self.numerical_aperture
        return 0.61 * self.wavelength_mm / na if na > 0.0 else float("nan")

    def largest_phase_step_waves(self) -> float:
        """The most the wavefront error changes between neighbouring rays of the grid."""
        grid = np.full((self.row.max() + 1, self.column.max() + 1), np.nan)
        grid[self.row, self.column] = self.error_waves
        steps = np.concatenate([np.abs(np.diff(grid, axis=axis)).ravel() for axis in (0, 1)])
        steps = steps[np.isfinite(steps)]
        return float(steps.max(initial=0.0))

    @property
    def is_smooth_between_rays(self) -> bool:
        """True if the wavefront can be taken as linear between neighbouring rays, for integrating
        it over a cut pupil (``nodes``): no step from one ray to the next of the grid is larger than
        ``EDGE_RAYS_LARGEST_STEP_RMS`` times the RMS. A wavefront that jumps from ray to ray
        (twinkle_collection, thousands of waves, however fine the grid) fails this."""
        return self.largest_phase_step_waves() <= EDGE_RAYS_LARGEST_STEP_RMS * self.rms_waves

    @property
    def has_no_jumps(self) -> bool:
        """True if the wavefront is smooth enough to be integrated over the quadrature points
        (``with_quadrature``): no step from one ray to the next of the grid is larger than
        ``QUADRATURE_LARGEST_STEP_RMS`` times the RMS. A wavefront that jumps from ray to ray
        would be sampled by so few points as noisily as by the grid, and keeps the grid."""
        return self.largest_phase_step_waves() <= QUADRATURE_LARGEST_STEP_RMS * self.rms_waves

    @property
    def is_resolved(self) -> bool:
        """True if the grid of rays is fine enough for the wavefront's slopes."""
        return self.largest_phase_step_waves() <= LARGEST_PHASE_STEP_WAVES

    def intensity(self, x_mm: np.ndarray, y_mm: np.ndarray) -> np.ndarray:
        """The PSF at every pair of offsets from P, shape (y, x): 1 where all the waves add
        in step."""
        wave_number = 2.0 * np.pi / self.wavelength_mm
        cosine_l, cosine_m = self.psf_cosines
        along_x = np.exp(1j * wave_number * np.outer(cosine_l, x_mm))  # rays x columns
        along_y = np.exp(1j * wave_number * np.outer(cosine_m, y_mm))  # rays x rows
        weights = self.psf_ray_weights
        waves = weights * np.exp(1j * wave_number * self.phase_mm) / weights.sum()
        amplitude = (along_y * waves[:, None]).T @ along_x
        return np.abs(amplitude) ** 2

    def strehl(self) -> tuple[float, tuple[float, float]]:
        """The PSF's peak near the middle of the image, and where it is (offsets from P, mm).

        The search starts where the tilt of the wavefront puts the image. It first covers an
        area wide enough to take in the secondary maxima of an aberrated image, then looks
        ever more closely around the brightest place found.
        """
        x, y = self.psf_centre_mm()
        airy_mm = self.airy_radius_mm
        half_width = max(
            PEAK_SEARCH_AIRY_RADII * airy_mm, PEAK_SEARCH_SPOT_RADII * self.spot_rms_mm
        )
        half_width = min(half_width, widest_without_aliasing_mm(self))
        pixels = PEAK_SEARCH_MOST_PIXELS
        if np.isfinite(half_width / airy_mm):
            wanted = 2 * int(np.ceil(half_width / (PEAK_SEARCH_STEP_AIRY_RADII * airy_mm))) + 1
            pixels = min(wanted, pixels)
        best = 0.0
        for _closer in range(4):
            offsets = np.linspace(-half_width, half_width, pixels)
            values = self.intensity(x + offsets, y + offsets)
            row, column = np.unravel_index(np.argmax(values), values.shape)
            x, y = x + offsets[column], y + offsets[row]
            best = float(values[row, column])
            half_width = offsets[1] - offsets[0]  # the next look: one step either side
            pixels = 11
        return best, (float(x), float(y))


def _fit_plane(
    values: np.ndarray, first: np.ndarray, second: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The least-squares plane a + b first + c second through ``values`` (each point counted
    by ``weights``): its coefficients (a, b, c) and what is left of the values."""
    basis = np.column_stack([np.ones_like(first), first, second])
    weighted = basis * weights[:, None]
    coefficients = np.linalg.lstsq(weighted, values * weights, rcond=None)[0]
    return coefficients, values - basis @ coefficients


@dataclass
class PsfResult:
    """The point spread function of one field on the image plane.

    ``intensity`` has one row for each of ``y_um`` and one column for each of ``x_um``,
    offsets from where the chief ray lands, and is 1 at the peak a perfect wavefront would
    give. With nothing to give it is empty and ``unavailable_reason`` says why.
    """

    field_index: int
    wavelength_nm: float
    x_um: np.ndarray = field(default_factory=lambda: np.empty(0))
    y_um: np.ndarray = field(default_factory=lambda: np.empty(0))
    intensity: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))
    strehl: float = float("nan")  # NaN where the aberrations are too large to compute it
    # The brightest pixel of ``intensity`` when it was asked for on a grid of a given pixel size
    # (``compute_psf``'s ``pixel_um``), as Zemax's Huygens PSF reads its Strehl ratio; else NaN.
    strehl_on_grid: float = float("nan")
    rms_wavefront_waves: float = float("nan")
    airy_radius_um: float = float("nan")
    airy_note: str = ""  # see ``beam_profile.airy_note``
    peak_um: tuple[float, float] = (float("nan"), float("nan"))
    fraction_through: float = float("nan")  # of the light launched
    notes: list[str] = field(default_factory=list)
    unavailable_reason: str = ""


@dataclass
class WavefrontVsFieldResult:
    """RMS wavefront error and Strehl ratio against field angle, for each wavelength.

    The arrays have one row per wavelength and one column per angle. With nothing to give
    they are empty and ``unavailable_reason`` says why. ``collimated`` is True where the
    output is collimated, so the wavefronts are compared with plane waves.
    """

    field_index: int
    angles_deg: np.ndarray
    wavelengths_nm: list[float]
    rms_waves: np.ndarray
    strehl: np.ndarray  # NaN where the aberrations are too large to compute it
    vignetted: np.ndarray  # True where some of the rays are cut off
    notes: list[str] = field(default_factory=list)
    unavailable_reason: str = ""
    collimated: bool = False
    angle_label: str = scanners.FIELD_ANGLE_LABEL  # the angle axis (``sweep_angle_label``)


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
    Leave it off where only the grid is used or fields are many (sweeps, tolerancing).

    With ``quadrature`` a field whose pupil is not cut has its RMS wavefront integrated over
    the polar Gauss-Legendre points instead (``with_quadrature``): within 0.02 %, where the
    grid is 1 % short at 33 rays across (#271). It costs one more trace of a few hundred rays
    for all the fields together. Not for a collimated output, whose waves are compared with a
    plane wave first (``PupilWave.against_plane_wave``): call ``with_quadrature`` on those.

    With ``vane_shares`` the obstructions' spider vanes stop no ray of the grid: each ray is
    weighed instead by the share of its cell they leave open (``vane_shares``, #413), so that
    vanes narrower than a cell count as they should in the PSF, MTF and encircled energy.
    """
    waves = [PupilWave(light.wavelength_nm) for light in lights]
    if not state.focusing_elements:
        return [replace(wave, unavailable_reason="No lens on the bench") for wave in waves]
    optic = build_optic(state)
    grid_x, grid_y, row, column = pupil_grid(samples_across)
    pupil_mm = _exit_pupil_to_image_mm(state)
    waves = _trace_lights(
        state, optic, lights, grid_x, grid_y, row, column, pupil_mm, vane_shares=vane_shares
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
        # The light through, as the area of pupil each ray stands for times its brightness,
        # over that of the whole unit disc (pi times the mean brightness).
        cell_area = float(np.prod(2.0 * box.half_width / (samples_across - 1)))
        whole = np.pi * ray_weights(state, light, grid_x, grid_y).mean()
        fitted.fraction_through = min(1.0, float(np.sum(fitted.ray_light)) * cell_area / whole)
        fitted.some_rays_cut = True
        waves[number] = fitted
    if edge_rays:
        waves = [with_edge_rays(state, light, wave) for light, wave in zip(lights, waves)]
    if quadrature:
        waves = with_quadrature(state, lights, waves)
    return waves


def trace_pupil_points(
    state: OpticalState, lights: list[AnyField], pupil_x: np.ndarray, pupil_y: np.ndarray
) -> list[PupilWave]:
    """The pupil waves of fields traced through only the given points of the unit pupil
    (as ``trace_wavefronts``, but with no grid and no fitting to the light that gets
    through): for fans of rays across the pupil. Each ray's ``row`` and ``column`` are its
    number in ``pupil_x``."""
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
    lit_part = lit_triangles(lit, edge_locator(state, optic, light, line_x, line_y, chiefs))
    if not len(lit_part.edge_fraction):
        return
    # The edge rays go to the last lit point the bisection found, in lattice rows and columns,
    # and then pupil x and y.
    fraction = lit_part.edge_fraction - LOCATE_HALF_STEP
    edge_at = lit_part.edge_from + fraction[:, None] * (lit_part.edge_to - lit_part.edge_from)
    steps = np.arange(size)
    edge_x = np.interp(edge_at[:, 1], steps, line_x)
    edge_y = np.interp(edge_at[:, 0], steps, line_y)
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
) -> list[PupilWave]:
    """The pupil waves of fields, all traced with the same grid of pupil points (with their
    place ``row`` and ``column`` in it). ``pupil_mm`` is the distance from the exit pupil to
    the image plane (``_exit_pupil_to_image_mm``). Given ``chiefs`` (one for each field), the
    phases are measured from that wave's reference and not from the chief ray traced here.
    With ``vane_shares`` the vanes are weighed, not traced (``trace_wavefronts``)."""
    waves = [PupilWave(light.wavelength_nm) for light in lights]
    # The chief ray (0, 0) goes first, then the grid.
    pupil_x, pupil_y = np.append(0.0, grid_x), np.append(0.0, grid_y)
    launched, unaimable = launch_fields_reporting(state, lights, optic, pupil_x, pupil_y)
    rays = join_rays(launched)
    # Read before the trace moves the rays on.
    start = np.column_stack([np.asarray(getattr(rays, name), dtype=float) for name in "xyz"])
    heading = np.column_stack([np.asarray(getattr(rays, name), dtype=float) for name in "LMN"])
    weigh_vanes = vane_shares and has_vanes(optic)
    with vanes_recorded(optic) if weigh_vanes else contextlib.nullcontext([]) as crossings:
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

    for number, light in enumerate(lights):
        wave = waves[number]
        own = groups[number]
        chief = chiefs[number] if chiefs else None
        through = arrived[own][1:]
        open_share = None
        if crossings:  # the grid's rays, after the chief ray
            open_share = open_shares(crossings, slice(own.start + 1, own.stop), row, column)
            through = through & (open_share > 0.0)  # a cell the vanes cover whole is a hole
        wave.some_rays_cut = not bool(through.all())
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
        at_start = medium_index(source_medium, light.wavelength_nm) * _path_at_start(
            light, start[own], heading[own]
        )
        chief_cosine = (
            chief.cosine
            if chief
            else (directions[0, 2] if chief_traced else directions[1:, 2][through].mean())
        )
        to_sphere_mm = _to_reference_sphere_mm(
            point, positions, directions, pupil_mm / abs(chief_cosine)
        )
        phase = at_start + path[own] + index * to_sphere_mm
        reference = (
            chief.phase_mm if chief else (phase[0] if chief_traced else phase[1:][through].mean())
        )
        wave.chief_point_mm = (float(point[0]), float(point[1]))
        wave.phase_mm = (phase[1:] - reference)[through]
        wave_directions = _directions_from_sphere(
            point, positions, directions, pupil_mm / abs(chief_cosine)
        )
        wave.cosine_l = index * directions[1:, 0][through]
        wave.cosine_m = index * directions[1:, 1][through]
        wave.wavelet_l = index * wave_directions[1:, 0][through]
        wave.wavelet_m = index * wave_directions[1:, 1][through]
        wave.image_index = index
        wave.row, wave.column = row[through], column[through]
        wave.pupil_x, wave.pupil_y = grid_x[through], grid_y[through]
        brightness = ray_weights(state, light, pupil_x, pupil_y)[1:]
        wave.amplitude = np.sqrt(brightness[through])
        wave.fraction_through = share(through, brightness)
        if open_share is not None:
            wave.open_share = open_share[through]
            wave.fraction_through = float(np.sum(wave.ray_light) / np.sum(brightness))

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
            point,
            chief_direction,
            through,
            index,
            chief.plane_phase_mm if chief else None,
        )
        wave.chief = ChiefRay(point, chief_direction, chief_cosine, reference, plane_zero_mm)

        on_image = positions[1:, :2][through]
        slopes = directions[1:, :2][through] / directions[1:, 2:][through]
        at_last = on_image + slopes * to_last_mm
        wave.image_mm = on_image
        wave.spot_rms_mm = _rms_spread(on_image)
        wave.focus_ratio = wave.spot_rms_mm / max(_rms_spread(at_last), 1e-12)
    return waves


def _exit_pupil_to_image_mm(state: OpticalState) -> float:
    """The distance (mm, along the axis) from the exit pupil to the image plane: positive where
    the pupil is in front of it (real), negative where it is behind (virtual), infinite if
    there is none (telecentric) or it cannot be found."""
    distance = exit_pupil_distance_mm(state)
    return float("inf") if distance is None else distance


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


def _on_plane_across_chief_ray(
    path_mm: np.ndarray,
    positions: np.ndarray,
    directions: np.ndarray,
    point: np.ndarray,
    chief_direction: np.ndarray,
    through: np.ndarray,
    index: float = 1.0,
    zero_mm: float | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """The rays that get through, carried to the plane through ``point`` across the chief ray:
    their optical path there (less its mean, or ``zero_mm`` if given: only differences matter,
    but rays of one wave traced in two goes must share the zero), and where they cross it,
    (u, v) from ``point`` with u near x and v near y. The zero used is returned last.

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
    phase = phase[1:][through]
    zero_mm = phase.mean() if zero_mm is None else zero_mm
    return phase - zero_mm, from_point[1:][through] @ axes, float(zero_mm)


def _rms_spread(points: np.ndarray) -> float:
    """The RMS distance of points (n x 2) from their middle."""
    return float(np.sqrt(np.mean(np.sum((points - points.mean(axis=0)) ** 2, axis=1))))


def _path_at_start(light: AnyField, start: np.ndarray, heading: np.ndarray) -> np.ndarray:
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


def output_is_collimated(state: OpticalState, light: AnyField) -> bool:
    """True if a field leaves the lenses collimated and makes no image on the image plane.

    A narrow cone brought to a focus diverges by less than the limit of ``collimation`` too,
    so the angle alone does not decide.
    """
    (wave,) = trace_wavefronts(state, [light], SWEEP_PUPIL_SAMPLES)
    return not wave.unavailable_reason and wave.is_collimated and not wave.has_image


def psf_unavailable_reason(state: OpticalState) -> str:
    """Why the selected field has no PSF ("" if it has one)."""
    (wave,) = trace_wavefronts(state, [state.selected_field], PSF_PUPIL_SAMPLES)
    return no_image_reason(wave)


def no_image_reason(wave: PupilWave) -> str:
    """Why a pupil wave has no PSF to try ("" if it has): no light, or a collimated output. A
    plane far from any focus has one to try, which may be too steep for the rays (#218)."""
    if wave.unavailable_reason or wave.has_image:
        return wave.unavailable_reason
    return COLLIMATED_PSF_REASON if wave.is_collimated else ""


def compute_psf(state: OpticalState, pixel_um: float | None = None) -> PsfResult:
    """The PSF, Strehl ratio and RMS wavefront error of the selected field.

    With ``pixel_um`` the picture is ``PSF_PIXELS`` pixels square of that size, the middle one
    where the chief ray lands (Zemax's Huygens PSF grid), and ``strehl_on_grid`` is its brightest
    pixel. ``strehl`` stays the peak of the PSF itself. A peak narrower than the pixels falls
    between them: 0.133 against 0.172 on 2 um pixels for the 1 mm field of evaluation's
    ``cut_cone_object_point`` (#198), where Zemax's Strehl ratio is the larger.
    """
    number = state.selected_field_index
    light = state.selected_field
    reason = light_guide_reason(state, "psf") or cylinder_reason(state, "psf")
    if reason:
        return PsfResult(number, light.wavelength_nm, unavailable_reason=reason)
    (wave,) = trace_wavefronts(state, [light], PSF_PUPIL_SAMPLES, vane_shares=True)
    reason = no_image_reason(wave)
    if reason:
        return PsfResult(number, light.wavelength_nm, unavailable_reason=reason)
    if not wave.is_resolved:
        (wave,) = trace_wavefronts(state, [light], FINE_PUPIL_SAMPLES, vane_shares=True)
    # For the RMS only; the PSF is of the grid.
    wave = with_edge_rays(state, light, wave)
    (wave,) = with_quadrature(state, [light], [wave])
    if not wave.is_resolved:  # the sum over so few rays would be noise, not a picture
        return PsfResult(
            number,
            light.wavelength_nm,
            rms_wavefront_waves=wave.rms_waves,
            airy_radius_um=wave.airy_radius_mm * 1000.0,
            airy_note=airy_note(state),
            fraction_through=wave.fraction_through,
            unavailable_reason=(
                TOO_ABERRATED_PSF_REASON if wave.has_image else OUT_OF_FOCUS_PSF_REASON
            ),
        )

    result = PsfResult(
        number,
        light.wavelength_nm,
        rms_wavefront_waves=wave.rms_waves,
        airy_radius_um=wave.airy_radius_mm * 1000.0,
        airy_note=airy_note(state),
        fraction_through=wave.fraction_through,
    )
    result.strehl, peak_mm = wave.strehl()
    result.peak_um = (peak_mm[0] * 1000.0, peak_mm[1] * 1000.0)
    half_width_mm = max(
        PSF_HALF_WIDTH_AIRY * wave.airy_radius_mm, PSF_SPOT_MARGIN * wave.spot_rms_mm
    )
    half_width_mm = min(half_width_mm, widest_without_aliasing_mm(wave))
    offsets = np.linspace(-half_width_mm, half_width_mm, PSF_PIXELS)
    x_mm, y_mm = peak_mm[0] + offsets, peak_mm[1] + offsets
    if pixel_um is not None:
        x_mm = y_mm = (np.arange(PSF_PIXELS) - PSF_PIXELS // 2) * pixel_um * 1e-3
    result.x_um, result.y_um = x_mm * 1000.0, y_mm * 1000.0
    result.intensity = wave.intensity(x_mm, y_mm)
    if pixel_um is not None:
        result.strehl_on_grid = float(result.intensity.max())
    if obstructions.has_spider_vanes(state):
        result.notes.append(VANES_PSF_NOTE)
    return result


def widest_without_aliasing_mm(wave: PupilWave) -> float:
    """How far from the middle (mm) the sum over the rays holds: further out, the phase
    between neighbouring rays changes too fast and the pattern repeats."""
    grid = np.full((2, wave.row.max() + 1, wave.column.max() + 1), np.nan)
    grid[0, wave.row, wave.column], grid[1, wave.row, wave.column] = wave.psf_cosines
    steps = np.concatenate([np.abs(np.diff(grid, axis=axis)).ravel() for axis in (1, 2)])
    steps = steps[np.isfinite(steps)]
    largest = float(steps.max(initial=0.0))
    if largest == 0.0:
        return float("inf")
    return 0.9 * LARGEST_PHASE_STEP_WAVES * wave.wavelength_mm / largest


def compute_wavefront_vs_field(
    state: OpticalState, max_angle_deg: float | None = None, points: int = WAVEFRONT_POINTS
) -> WavefrontVsFieldResult:
    """RMS wavefront error and Strehl ratio for field angles from 0 to the largest, at every
    wavelength of the design's fields.

    The selected field is swung through the angles (``fields.swung_to_angle``). The image
    plane stays where it is, so focus it first. With a collimated output there is nothing to
    focus: each wavefront is compared with a plane wave (see the module docstring).

    Parameters
    ----------
    state : OpticalState
        The bench.
    max_angle_deg : float, optional
        The largest angle in front of the first lens; the default is as for
        ``field_sweep.compute_footprint``.
    points : int
        Angles from 0 to the largest.

    Raises
    ------
    ValueError
        If the angle or the number of points is out of range.
    """
    max_angle = checked_max_angle(state, max_angle_deg, points)
    reason = (
        light_guide_reason(state, "wavefront_vs_field")
        or cylinder_reason(state, "wavefront_vs_field")
        or why_no_sweep(state)
        or ("" if state.focusing_elements else "No lens on the bench")
    )
    angles = np.empty(0) if reason else np.linspace(0.0, max_angle, points)
    wavelengths = [] if reason else sorted({light.wavelength_nm for light in state.fields})
    shape = (len(wavelengths), angles.size)
    result = WavefrontVsFieldResult(
        state.selected_field_index,
        angles,
        wavelengths,
        rms_waves=np.full(shape, np.nan),
        strehl=np.full(shape, np.nan),
        vignetted=np.zeros(shape, dtype=bool),
        unavailable_reason=reason,
        angle_label=scanners.sweep_angle_label(state),
    )
    if reason:
        return result
    swept = [
        replace(swung_to_angle(state, state.selected_field, angle), wavelength_nm=wavelength)
        for wavelength in wavelengths
        for angle in angles
    ]
    waves = trace_wavefronts(state, swept, SWEEP_PUPIL_SAMPLES)
    # Whether there is an image at all is judged on the axis; off it the field may curve far
    # from the plane, which is just what the curves are to show.
    on_axis = [waves[row * angles.size] for row in range(len(wavelengths))]
    lit = [wave for wave in on_axis if not wave.unavailable_reason]
    has_image = any(wave.has_image for wave in lit)
    collimated = not has_image and any(wave.is_collimated for wave in lit)
    if not lit:
        return replace(
            result,
            angles_deg=np.empty(0),
            wavelengths_nm=[],
            rms_waves=np.empty((0, 0)),
            strehl=np.empty((0, 0)),
            vignetted=np.empty((0, 0), dtype=bool),
            unavailable_reason=on_axis[0].unavailable_reason,
        )
    if not has_image and not collimated:  # far from focus: the RMS is that of this plane (#218)
        result.notes.append(OUT_OF_FOCUS_NOTE)
    if collimated:
        waves = [_against_plane_wave(wave) for wave in waves]
        result.collimated = True
        result.notes.append(PLANE_WAVE_NOTE)
    too_steep = [
        number
        for number, wave in enumerate(waves)
        if not wave.unavailable_reason and not wave.is_resolved
    ]
    if too_steep:
        finer = trace_wavefronts(state, [swept[n] for n in too_steep], FINE_PUPIL_SAMPLES)
        for number, wave in zip(too_steep, finer):
            waves[number] = _against_plane_wave(wave) if collimated else wave
    # The RMS wavefront of an uncut pupil is integrated over its own points, not the grid's.
    waves = with_quadrature(state, swept, waves)
    unresolved = False
    for number, wave in enumerate(waves):
        if wave.unavailable_reason:
            continue
        place = np.unravel_index(number, shape)
        result.rms_waves[place] = wave.rms_waves
        result.vignetted[place] = wave.some_rays_cut
        if wave.is_resolved:
            result.strehl[place] = wave.strehl()[0]
        else:
            unresolved = True
    if unresolved:
        result.notes.append(
            "No Strehl ratio where the aberrations are too large for the calculation (far "
            "below the diffraction limit)"
        )
    return result


def _against_plane_wave(wave: PupilWave) -> PupilWave:
    """``PupilWave.against_plane_wave`` for a wave with light; one with none is left alone."""
    return wave if wave.unavailable_reason else wave.against_plane_wave()
