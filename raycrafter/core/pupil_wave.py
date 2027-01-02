"""One field's wave at the image: the plane waves its rays stand for (``PupilWave``), and what is
summed over them: the wavefront error, the PSF and the Strehl ratio.

``wavefront`` traces the rays and fills these in; its docstring says what the phases, the
direction cosines and the reference sphere are, and why. It has no Qt code.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import cached_property, partial
from typing import NamedTuple

import numpy as np

from raycrafter.core.beam_profile import airy_scale
from raycrafter.core.collimation import COLLIMATED_DIVERGENCE_URAD
from raycrafter.core.pupil_density import (
    SMALLEST_JACOBIAN_FRACTION,
    cosine_along_axis,
    cosine_amplitude_factor,
    cosine_jacobian,
    psf_weight_factor,
    pupil_cell_area,
)
from raycrafter.core.pupil_fit import REACHES_RIM, LightBox
from raycrafter.core.pupil_quadrature import (
    fitted_jacobian,
    largest_step_between_stretches,
    polar_jacobian,
)
from raycrafter.core.tangent_plane import TangentPlane

# The share of a lit triangle's area counted at its corners, the rest at its centre: the exact
# integral of the product of two linear functions (``PupilWave.nodes``).
CORNER_SHARE = 0.25
# ``PupilWave.is_smooth_between_rays``: the largest step between neighbouring rays, in RMSs.
EDGE_RAYS_LARGEST_STEP_RMS = 2.0
# ``PupilWave.has_no_jumps``, for the quadrature points, which do not interpolate between rays:
# a smooth wavefront of 33 rays across steps up to 2.7 RMSs at the edge of an asphere's pupil; one
# that jumps (twinkle_collection, 4f_scan_system: rays missing the reference sphere) 5 or more.
QUADRATURE_LARGEST_STEP_RMS = 4.0
# Steps up to this many waves are never jumps: a perfect wavefront's RMS is rounding (1e-10
# waves), and its steps are rounding of the same size, which the ratio above would refuse.
LARGEST_SMOOTH_STEP_WAVES = 1e-6
# There is an image only where the rays have narrowed to less than this much of what leaves
# the last element.
FOCUS_SHRINK = 0.5
# The most the phase may change between neighbouring rays (waves) for their sum to be right.
LARGEST_PHASE_STEP_WAVES = 0.5
# The Strehl ratio is summed over the quadrature points (``PupilWave.strehl``) only where the
# wavefront changes by no more than this between neighbouring points: at half a wave a sum over
# points starts to alias (0.0021 off at 0.49, 0.01 to 0.1 off beyond 0.5 in the evaluation's
# designs), and the points are further apart than the grid's near the rim (#571).
LARGEST_QUADRATURE_STEP_WAVES = 0.4
# The Strehl search first looks this many Airy radii (and RMS spot radii) around where the
# wavefront's tilt puts the image, in steps of this fraction of an Airy radius.
PEAK_SEARCH_AIRY_RADII = 4.0
PEAK_SEARCH_SPOT_RADII = 2.0
PEAK_SEARCH_STEP_AIRY_RADII = 0.25
PEAK_SEARCH_MOST_PIXELS = 129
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
    # The radius (mm) of the sphere the waves are summed from (``summed_sphere.summed_radius_mm``)
    # and the phase of the chief ray on it.
    summed_radius_mm: float
    summed_phase_mm: float
    radius_mm: float = float("inf")  # of the reference sphere (negative: a virtual exit pupil)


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
    # The same for the wavelet from the ray's point on the sphere the light is summed from
    # (``summed_sphere.summed_radius_mm``), of the PSF and MTF; if empty, the ray's own are used.
    wavelet_l: np.ndarray = field(default_factory=lambda: np.empty(0))
    wavelet_m: np.ndarray = field(default_factory=lambda: np.empty(0))
    # The wavelets' optical path at P, where that sphere is not the exit pupil's, whose phases
    # are ``phase_mm`` (#558); if empty, it is and they are the same (``summed_phase_mm``).
    wavelet_phase_mm: np.ndarray = field(default_factory=lambda: np.empty(0))
    # True if some ray does not meet that sphere: the light cannot be summed from it.
    misses_sphere: bool = False
    image_index: float = 1.0  # n', of the medium the image is in
    # True if the tilt is taken out as a plane in the pupil coordinates, not in the cosines: for a
    # collimated output (``against_plane_wave``), which has no image.
    tilt_in_pupil: bool = False
    # True if ``cosine_l`` and ``cosine_m`` are the wavelets' and not the rays' own: with a
    # cylindrical lens, the pupil is laid out on the reference sphere (``cylinder_wavefront``).
    laid_on_sphere: bool = False
    # True for a design with a cylindrical lens (``cylinder_wavefront``): the MTF's own rules.
    has_cylinder: bool = False
    # With a cylindrical lens, the smaller of the two sections' Fresnel numbers seen from the image
    # (``cylinder_wavefront.fresnel_number``); infinite otherwise.
    fresnel_number: float = float("inf")
    # Its place in the grid across the pupil.
    row: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    column: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    # Its place in the entrance pupil, as a fraction of its radius (x, y).
    pupil_x: np.ndarray = field(default_factory=lambda: np.empty(0))
    pupil_y: np.ndarray = field(default_factory=lambda: np.empty(0))
    # The image surface's tangent plane at P, where the PSF and MTF are laid out (#570): the
    # ``psf_cosines``, ``mtf_cosines`` and the PSF's offsets from P (``intensity``) are along its
    # axes. None for a flat image: the plane across the axis, as the cosines (L, M) are.
    tangent: TangentPlane | None = None
    # Where it meets the image plane (x, y in mm; n x 2).
    image_mm: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))
    # Of its wave: the square root of the ray's brightness (``beam_profile.ray_weights``).
    amplitude: np.ndarray = field(default_factory=lambda: np.empty(0))
    # The share of its cell of the pupil that obstructions leave open (``vane_shares``, #413),
    # where the grid was traced with the vanes weighed that way; empty: every cell is whole.
    open_share: np.ndarray = field(default_factory=lambda: np.empty(0))
    # The share of its cell inside the light, for the rays on a side of ``light_box``, which lies
    # on the light's own edge (``pupil_density.side_shares``, #591): half a cell on a straight
    # side. Empty: whole cells. The MTF, whose pupil has its own edge, does not take it
    # (``cosine_amplitude``).
    side_share: np.ndarray = field(default_factory=lambda: np.empty(0))
    fraction_through: float = 0.0  # of the light launched
    # Of Gaussian light: the beam's 1/e^2 radius over the radius of the light that gets through
    # (``beam_profile.light_fill_factor``, #506); None for uniform light.
    light_fill_factor: float | None = None
    # Where the light is cut by a rim (``rim_quadrature``): the extra rays traced on the edge of
    # the light, and the triangles the lit part is cut into (corners: numbers of rays, this
    # wave's and then ``rim``'s; areas in cells of the grid). They are for the integrals of
    # the wavefront (``nodes``: RMS, map); the PSF and MTF use the grid alone. Empty / None:
    # every ray stands for one cell.
    rim: PupilWave | None = None
    # Where obstructions are weighed into the cells (``open_share``): the rays whose cells they
    # cover whole, next to a lit one (phase_mm, cosines, row and column only), so that the MTF's
    # resampled pupil falls to nothing across a cell at a body's edge, not at a step (#395).
    # None: no such ray.
    shaded: PupilWave | None = None
    # For the MTF: the same field traced on the edge of the light (``mtf.with_pupil_edge``), so
    # that the MTF's resampled pupil reaches the edge and does not stop at the grid's outer rays:
    # round the pupil's edge where no rim cuts it (#480), else where a rim stops the light
    # (``trace_rim_edges``, #579). None: not traced.
    edge: PupilWave | None = None
    # The same field traced at the points of ``pupil_quadrature`` (an uncut pupil) or of
    # ``cut_pupil_quadrature`` (a cut one) and the share of the pupil's area each stands for:
    # ``nodes`` integrates over them instead of the grid, for an RMS wavefront that does not depend
    # on the grid's staircase (#271).
    quadrature: PupilWave | None = None
    quadrature_share: np.ndarray = field(default_factory=lambda: np.empty(0))
    # The spokes to a ring of ``quadrature``, where its points are those of ``polar_nodes`` (the
    # Strehl ratio's sum needs their layout, ``quadrature_strehl_terms``); 0 where they are not.
    quadrature_spokes: int = 0
    # The points to each lit stretch of a spoke of ``quadrature``, where its points are those of
    # ``cut_pupil_quadrature.lit_nodes``; its ``row`` is then each point's number among them. Else 0.
    quadrature_per_stretch: int = 0
    # The box of the pupil the grid was laid over and the rays across it, where it was
    # (``with_edge_rays`` needs them).
    light_box: LightBox | None = None
    samples_across: int = 0
    triangles: np.ndarray = field(default_factory=lambda: np.empty((0, 3), dtype=int))
    triangle_areas: np.ndarray = field(default_factory=lambda: np.empty(0))
    chief: ChiefRay | None = None
    # True if the standard grid over the whole pupil had rays blocked (or cells covered whole by
    # obstructions weighed in, ``open_share``): the rays are then those of a grid over the light
    # that gets through (``trace_wavefronts``).
    some_rays_cut: bool = False
    # True if some of the light is cut on its way: the grid's rays blocked, but for those launched
    # beside a scanner's face with corners, which are no part of the beam (#507).
    light_is_cut: bool = False
    # True if a rim or an aperture stopped some of the standard grid's rays: not only cells
    # covered by obstructions weighed in, which stop none.
    rays_stopped: bool = False
    spot_rms_mm: float = float("nan")  # of the rays on the image plane (geometric)
    focus_ratio: float = float("nan")  # their spread there over that leaving the last element
    divergence_urad: float = float("nan")  # RMS angle of the rays to their mean direction
    # The same rays on a plane through P across the chief ray: the optical path to it, and where
    # each crosses it, (u, v) from P (n x 2).
    plane_phase_mm: np.ndarray = field(default_factory=lambda: np.empty(0))
    across_mm: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))
    unavailable_reason: str = ""
    # The design's axial light leaves collimated, though aberration makes this field's rays
    # diverge by more than the limit (``_mark_collimated_off_axis``).
    axis_collimated: bool = False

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
        """True if the rays leave the lenses collimated, or are an aberrated off-axis field of
        a design whose axial light does."""
        return self.axis_collimated or self.divergence_urad < COLLIMATED_DIVERGENCE_URAD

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
            wavelet_phase_mm=np.empty(0),
            misses_sphere=False,
            image_index=1.0,  # the perfect lens focuses in air
            tilt_in_pupil=True,
            tangent=None,  # a perfect lens focuses on the plane across its axis
            rim=None if self.rim is None else self.rim.against_plane_wave(),
            edge=None if self.edge is None else self.edge.against_plane_wave(),
            quadrature=None if self.quadrature is None else self.quadrature.against_plane_wave(),
        )

    def _on_tangent_plane(
        self, cosine_l: np.ndarray, cosine_m: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Direction cosines (L, M) along x and y as they are along the axes of the image
        surface's tangent plane (``tangent``); as they are for a flat image."""
        if self.tangent is None:
            return cosine_l, cosine_m
        return self.tangent.cosines(cosine_l, cosine_m, self.image_index)

    @property
    def summed_phase_mm(self) -> np.ndarray:
        """The phases (optical path at P, mm) of the waves whose sum is the PSF, and that the
        MTF lays over themselves: on the same sphere as their direction cosines
        (``psf_cosines``). The wavefront error keeps ``phase_mm``, on the exit pupil's sphere,
        as Zemax's."""
        return self.wavelet_phase_mm if self.wavelet_phase_mm.size else self.phase_mm

    @property
    def ray_cosines(self) -> tuple[np.ndarray, np.ndarray]:
        """The rays' own direction cosines (``cosine_l``, ``cosine_m``) along the axes of the
        tangent plane (``tangent``), where the PSF and MTF are laid out (#570)."""
        return self._on_tangent_plane(self.cosine_l, self.cosine_m)

    @property
    def psf_cosines(self) -> tuple[np.ndarray, np.ndarray]:
        """The direction cosines (L, M) of the waves whose sum is the PSF (#198): those of the
        wavelets from the reference sphere if there are some, else the rays' own. Along the axes
        of the image surface's tangent plane at P (``tangent``, #570); on a flat image, x and y."""
        if self.wavelet_l.size:
            return self._on_tangent_plane(self.wavelet_l, self.wavelet_m)
        return self.ray_cosines

    @property
    def mtf_cosines(self) -> tuple[np.ndarray, np.ndarray]:
        """The direction cosines (L, M) the MTF's pupil is laid out in: the PSF's
        (``psf_cosines``), so that the MTF is the transform of the PSF.

        The sphere is centred on P and its radius R is the distance from the exit pupil to the
        image plane along the chief ray, so a point of the pupil at height h from the chief ray
        is at cosine about h / R, and the MTF's frequencies scale as h / R, as Zemax's Huygens
        MTF does (#558). The rays' own cosines span h / f' instead (f' from the pupil to the
        focus): the same at focus, but 7 % apart on a plane 7 mm beyond an f = 100 mm focus. The
        pupil on the sphere is laid over itself exactly as Fresnel's integral from the sphere to
        the plane does (Zemax's Huygens MTF agrees to 0.01 at f/50, the exact field to 0.0005; its
        FFT MTF follows h / f'). Where the light is summed from another sphere
        (``summed_sphere.summed_radius_mm``), R is that one's.

        On a curved image a frequency along the image's tilt (``tangent``, #570) scales by
        k = cos(chief ray, normal) / cos(chief ray, z) against the plane across the axis, and one
        across it does not."""
        return self.psf_cosines

    def _jacobian_of(self, cosine_l: np.ndarray, cosine_m: np.ndarray) -> np.ndarray:
        """J = |d(L, M) / d(px, py)| at each ray (``pupil_density``) of the given cosines."""
        return cosine_jacobian(
            self.row, self.column, self.pupil_x, self.pupil_y, cosine_l, cosine_m
        )

    @cached_property
    def _psf_jacobian(self) -> np.ndarray:
        """J of the cosines the PSF sums (``psf_cosines``): the wavelets' where there are some."""
        return self._jacobian_of(*self.psf_cosines)

    def _times_open(self, values: np.ndarray) -> np.ndarray:
        """``values`` (one for each ray) times the share of the ray's cell that the vanes leave
        open (``open_share``), where there is one."""
        return values * self.open_share if self.open_share.size else values

    def _times_lit(self, values: np.ndarray) -> np.ndarray:
        """``values`` (one for each ray) times the share of the ray's cell that is lit: what
        the vanes leave open (``open_share``) or, on a side of the light, what is inside it
        (``side_share``). The smaller: at an obstruction's edge both tell of the same cut."""
        if not self.side_share.size:
            return self._times_open(values)
        if not self.open_share.size:
            return values * self.side_share
        return values * np.minimum(self.open_share, self.side_share)

    @property
    def ray_light(self) -> np.ndarray:
        """The light each ray stands for: its brightness (``amplitude`` squared) times the
        share of its cell that is lit."""
        return self._times_lit(self.amplitude**2)

    @cached_property
    def _whole_cell_weights(self) -> np.ndarray:
        """``psf_ray_weights`` of whole cells, with no vane in them."""
        cosine_n = cosine_along_axis(self.image_index, *self.psf_cosines)
        return self.amplitude * psf_weight_factor(self._psf_jacobian, cosine_n)

    @property
    def psf_ray_weights(self) -> np.ndarray:
        """The factor on each ray's wave in the PSF sum: its amplitude (sqrt of its brightness)
        times sqrt(J / N), which makes the sum conserve energy where the rays spread unevenly
        over direction cosine (``pupil_density``, #236), times the share of its cell that is lit
        (``open_share``, #413; ``side_share``, #591).

        J and N are those of the cosines the PSF sums (``psf_cosines``). For the wavelets from
        the reference sphere they are the sphere's own (#580): the light of a pupil cell crosses
        the sphere over an area R^2 J / N of it, so the irradiance there goes as N / J. The J of
        the rays' own directions, used before, differs from it by the transverse aberration over
        the pupil distance: it gave the light through each cell a factor J_rays / J_sphere. At
        0.977 to 1.043 that put an MTF 0.009 from the exact one (evaluation #266)."""
        return self._times_lit(self._whole_cell_weights)

    @cached_property
    def cosine_amplitude(self) -> np.ndarray:
        """The amplitude of the pupil per unit area of the MTF's (L, M) (``mtf_cosines``),
        times the share of its cell that the vanes leave open: the ray's amplitude times
        (J N)^-1/2 (``pupil_density``, #236), J and N those of the same cosines. The PSF
        sums them too: this is the ray's weight there (``psf_ray_weights``) over J, and the MTF is
        the transform of the PSF."""
        cosine_n = cosine_along_axis(self.image_index, *self.mtf_cosines)
        factor = cosine_amplitude_factor(self._psf_jacobian, cosine_n)
        return self._times_open(self.amplitude * factor)

    @cached_property
    def psf_total_over_peak_mm2(self) -> float:
        """The PSF summed over the whole image plane, in mm^2 (1 at the peak of a perfect
        wavefront), by Parseval: each ray's plane wave stands for the area of (L, M) its cell
        covers, J times the cell's own area (J of the cosines the PSF sums, ``psf_cosines``), and
        the squares of its weight over that area add: lambda^2 sum(w^2 / (J cell)) over the
        square of the sum of the weights. A cell the vanes cover in part (#413) adds
        its whole cell's w^2 times the share left open: the light through it, all of which
        reaches the plane somewhere (some far out, in the vanes' spikes)."""
        cell = pupil_cell_area(self.row, self.column, self.pupil_x, self.pupil_y)
        return float(
            self.wavelength_mm**2
            * np.sum(self._times_lit(self._whole_cell_weights**2) / self._psf_jacobian)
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
        weights = self.psf_ray_weights
        coefficients = _fit_plane(self.summed_phase_mm, cosine_l, cosine_m, weights)[0]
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

    def tilt_coordinates(self, nodes: Nodes) -> tuple[np.ndarray, np.ndarray]:
        """The two coordinates of the ``nodes`` that ``without_tilt`` fits its plane in."""
        if self.tilt_in_pupil:
            return nodes.pupil_x, nodes.pupil_y
        return nodes.cosine_l, nodes.cosine_m

    def error_at_nodes_waves(self, nodes: Nodes) -> np.ndarray:
        """The wavefront error in waves at the ``nodes``, whose weighted RMS is ``rms_waves``."""
        return self._error_at(nodes, nodes.phase_mm) / self.wavelength_mm

    def _error_at(self, nodes: Nodes, values: np.ndarray) -> np.ndarray:
        """``values`` at the ``nodes`` less their weighted least-squares plane (piston and tilt),
        in the coordinates ``without_tilt`` fits in. Each node counts by the square root of its
        weight, as ``without_tilt`` counts a ray by its amplitude."""
        first, second = self.tilt_coordinates(nodes)
        return _fit_plane(values, first, second, np.sqrt(nodes.weight))[1]

    @property
    def rms_waves(self) -> float:
        """The RMS wavefront error in waves, over the light that gets through (``nodes``), with
        piston and tilt taken away as ``without_tilt`` does; NaN with no light."""
        if not self.phase_mm.size:
            return float("nan")
        nodes = self.nodes
        error_waves = self.error_at_nodes_waves(nodes)
        return float(np.sqrt(np.average(error_waves**2, weights=nodes.weight)))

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

    def refocused(self, shift_mm: float) -> PupilWave:
        """This wave at a plane ``shift_mm`` further along the axis, without tracing it again: t N is
        added to each phase, as ``focus_parabola`` explains. Near enough for small
        moves; for large ones see ``reference_sphere.carried``. P is carried along the axis, not
        along the chief ray, so the image is off P by the tilt that leaves; ``strehl`` looks for
        its peak there."""

        def moved(wave: PupilWave) -> PupilWave:
            def along(cosine_l: np.ndarray, cosine_m: np.ndarray) -> np.ndarray:
                return np.sqrt(wave.image_index**2 - cosine_l**2 - cosine_m**2)

            wavelets = wave.wavelet_phase_mm
            if wavelets.size:
                wavelets = wavelets + shift_mm * along(wave.wavelet_l, wave.wavelet_m)
            return replace(
                wave,
                phase_mm=wave.phase_mm + shift_mm * along(wave.cosine_l, wave.cosine_m),
                wavelet_phase_mm=wavelets,
            )

        points = None if self.quadrature is None else moved(self.quadrature)
        return replace(moved(self), quadrature=points)

    def best_focus_offset_mm(self) -> float:
        """How far behind the image plane (mm) the RMS wavefront error is smallest: the lowest
        point of ``focus_parabola``, over the same ``nodes`` as ``rms_waves`` (so, for an uncut
        pupil after ``with_quadrature``, the quadrature points, #275). NaN for parallel rays or
        no light."""
        _a, cross, curvature = self.focus_parabola()
        return -cross / curvature if curvature > 0.0 else float("nan")

    @property
    def numerical_aperture(self) -> float:
        """Half the widest spread of the optical direction cosines: n' sin(theta').

        On a grid over the light's box (``light_box``), drawn in from its sides by
        ``pupil_fit.FIT_MARGIN``, and with the light's corners between the grid's rays, each
        spread is scaled by the box's width over the rays' spread across the pupil, as a spot's
        is (``spots._apertures_out_to``, #546). Where only obstructions cut the light (no rim
        stopped a ray, ``rays_stopped``), a side of the box beyond ``pupil_fit.REACHES_RIM`` of the
        pupil's radius is the rim's: vanes stopping its probes put it 0.5 % short (a Newtonian's
        spider along x and y), though the light reaches the rim beside them.

        The cosines are those along the axes of the plane the PSF is laid out in: on a curved
        image its tangent plane at P (``ray_cosines``, #574), where a round cone of half angle
        theta spreads n' sin(theta) across the tilt and n' sin(theta) cos(beta) along it, beta
        being the chief ray's angle to the surface's normal. The wider is the one across, as on
        the plane across the axis, so the NA changes only for a beam wider along the tilt."""
        if not self.phase_mm.size:
            return 0.0
        cosine_l, cosine_m = self.ray_cosines
        spreads = [float(np.ptp(cosine_l)), float(np.ptp(cosine_m))]
        if self.light_box is not None:
            low, high = self.light_box.low.copy(), self.light_box.high.copy()
            if not self.rays_stopped:
                low[low <= -REACHES_RIM], high[high >= REACHES_RIM] = -1.0, 1.0
            widths = high - low
            for axis, points in enumerate((self.pupil_x, self.pupil_y)):
                points_spread = float(np.ptp(points))
                if points_spread > 0.0:
                    spreads[axis] *= float(widths[axis]) / points_spread
        return 0.5 * max(spreads)

    @property
    def airy_radius_mm(self) -> float:
        """0.61 wavelength (in vacuum) / NA; NaN for parallel rays."""
        na = self.numerical_aperture
        return 0.61 * self.wavelength_mm / na if na > 0.0 else float("nan")

    @property
    def shown_airy_radius_mm(self) -> float:
        """The Airy radius to show: ``airy_radius_mm``, or with Gaussian light the equivalent one
        (``beam_profile.airy_scale``) of the light that gets through (``light_fill_factor``)."""
        return self.airy_radius_mm * airy_scale(self.light_fill_factor)

    def largest_phase_step_waves(self, error_waves: np.ndarray | None = None) -> float:
        """The most the wavefront error (``error_waves`` if not given) changes between
        neighbouring rays of the grid."""
        grid = np.full((self.row.max() + 1, self.column.max() + 1), np.nan)
        grid[self.row, self.column] = self.error_waves if error_waves is None else error_waves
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
        ``QUADRATURE_LARGEST_STEP_RMS`` times the RMS, nor than ``LARGEST_SMOOTH_STEP_WAVES``
        (a perfect wavefront). A wavefront that jumps from ray to ray would be sampled by so few
        points as noisily as by the grid, and keeps the grid."""
        largest_smooth_waves = max(
            QUADRATURE_LARGEST_STEP_RMS * self.rms_waves, LARGEST_SMOOTH_STEP_WAVES
        )
        return self.largest_phase_step_waves() <= largest_smooth_waves

    @property
    def is_resolved(self) -> bool:
        """True if the grid of rays is fine enough for the slopes of the phases the PSF and MTF
        sum (``summed_phase_mm``), and every ray has one."""
        if self.misses_sphere:
            return False
        error = None
        if self.wavelet_phase_mm.size:
            weight = np.sqrt(self.amplitude)
            left = _fit_plane(self.wavelet_phase_mm, self.wavelet_l, self.wavelet_m, weight)[1]
            error = left / self.wavelength_mm
        return self.largest_phase_step_waves(error) <= LARGEST_PHASE_STEP_WAVES

    def intensity(self, x_mm: np.ndarray, y_mm: np.ndarray) -> np.ndarray:
        """The PSF at every pair of offsets from P, shape (y, x): 1 where all the waves add
        in step."""
        wave_number = 2.0 * np.pi / self.wavelength_mm
        cosine_l, cosine_m = self.psf_cosines
        along_x = np.exp(1j * wave_number * np.outer(cosine_l, x_mm))  # rays x columns
        along_y = np.exp(1j * wave_number * np.outer(cosine_m, y_mm))  # rays x rows
        weights = self.psf_ray_weights
        waves = weights * np.exp(1j * wave_number * self.summed_phase_mm) / weights.sum()
        amplitude = (along_y * waves[:, None]).T @ along_x
        return np.abs(amplitude) ** 2

    @property
    def can_sum_strehl_over_quadrature(self) -> bool:
        """True if the Strehl ratio can be summed over the quadrature points, an uncut pupil's
        (#571) or a cut one's (evaluation #275): they are there, no obstruction is weighed into
        the cells, and the wavefront changes by at most ``LARGEST_QUADRATURE_STEP_WAVES`` between
        neighbouring points round the pupil or along a spoke (else the sum over so few points
        aliases)."""
        if not (
            self.quadrature is not None
            and (self.quadrature_spokes or self.quadrature_per_stretch)
            and not self.open_share.size
            and self.quadrature.phase_mm.size == self.quadrature_share.size
            and not self.quadrature.misses_sphere
        ):
            return False
        nodes = self.nodes
        error = self._error_at(nodes, self.quadrature.summed_phase_mm) / self.wavelength_mm
        if self.quadrature_per_stretch:
            largest = largest_step_between_stretches(
                error,
                nodes.pupil_x,
                nodes.pupil_y,
                self.quadrature.row,
                self.quadrature_per_stretch,
            )
            return largest <= LARGEST_QUADRATURE_STEP_WAVES
        errors = error.reshape(-1, self.quadrature_spokes)
        round_ring = np.abs(errors - np.roll(errors, -1, axis=1)).max()
        along_spoke = np.abs(np.diff(errors, axis=0)).max(initial=0.0)
        return bool(max(round_ring, along_spoke) <= LARGEST_QUADRATURE_STEP_WAVES)

    def quadrature_strehl_terms(self) -> tuple[np.ndarray, ...]:
        """What the PSF's sum over the quadrature points needs: the phases (mm), the direction
        cosines of the waves (as ``psf_cosines``) and the weights, which add up to 1. Each point
        counts as a ray of the grid does (``psf_ray_weights``): its amplitude times sqrt(J / N)
        (#236), J found from the points (``pupil_quadrature.polar_jacobian``, or
        ``fitted_jacobian`` on a cut pupil), and for its share of the pupil. J and N are of the
        cosines summed (``psf_cosines``: the wavelets', #580, on the image's tangent plane, #570),
        as the grid's are."""
        points = self.quadrature
        assert points is not None  # ``can_sum_strehl_over_quadrature``
        cosine_l, cosine_m = points.psf_cosines
        x, y = points.pupil_x, points.pupil_y
        if self.quadrature_spokes:
            jacobian = polar_jacobian(x, y, cosine_l, cosine_m, self.quadrature_spokes)
        else:
            jacobian = fitted_jacobian(x, y, cosine_l, cosine_m)
        jacobian = np.maximum(jacobian, SMALLEST_JACOBIAN_FRACTION * float(np.median(jacobian)))
        cosine_n = cosine_along_axis(points.image_index, cosine_l, cosine_m)
        weights = points.amplitude * psf_weight_factor(jacobian, cosine_n) * self.quadrature_share
        return points.summed_phase_mm, cosine_l, cosine_m, weights / weights.sum()

    def strehl(self, over_quadrature: bool = False) -> tuple[float, tuple[float, float]]:
        """The PSF's peak near the middle of the image, and where it is (offsets from P, mm).

        The search starts where the tilt of the wavefront puts the image. It first covers an
        area wide enough to take in the secondary maxima of an aberrated image, then looks
        ever more closely around the brightest place found.

        With ``over_quadrature`` (where ``can_sum_strehl_over_quadrature``) the closer looks sum
        over the quadrature points, not the grid (#571): the grid's sum is short of converged
        by 0.0044 of a Strehl ratio of 0.208 at 33 rays across (0.0005 at 129), its edge a
        staircase, where the quadrature is within 0.0001 of it from 432 rays. On a cut pupil the
        grid was 0.008 too high at 0.381 (evaluation #275). The first look, which only has to find
        the peak, keeps the grid.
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
        summed = self.intensity
        best = 0.0
        for closer in range(4):
            offsets = np.linspace(-half_width, half_width, pixels)
            values = summed(x + offsets, y + offsets)
            row, column = np.unravel_index(np.argmax(values), values.shape)
            x, y = x + offsets[column], y + offsets[row]
            best = float(values[row, column])
            half_width = offsets[1] - offsets[0]  # the next look: one step either side
            pixels = 11
            if closer == 0 and over_quadrature and self.can_sum_strehl_over_quadrature:
                summed = partial(self._quadrature_intensity, self.quadrature_strehl_terms())
                best = float(summed(np.array([x]), np.array([y]))[0, 0])
        return best, (float(x), float(y))

    def _quadrature_intensity(
        self, terms: tuple[np.ndarray, ...], x_mm: np.ndarray, y_mm: np.ndarray
    ) -> np.ndarray:
        """``intensity``, summed over the quadrature points (``quadrature_strehl_terms``)."""
        phase_mm, cosine_l, cosine_m, weights = terms
        wave_number = 2.0 * np.pi / self.wavelength_mm
        along_x = np.exp(1j * wave_number * np.outer(cosine_l, x_mm))
        along_y = np.exp(1j * wave_number * np.outer(cosine_m, y_mm))
        waves = weights * np.exp(1j * wave_number * phase_mm)
        return np.abs((along_y * waves[:, None]).T @ along_x) ** 2


def _fit_plane(
    values: np.ndarray, first: np.ndarray, second: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The least-squares plane a + b first + c second through ``values`` (each point counted
    by ``weights``): its coefficients (a, b, c) and what is left of the values."""
    basis = np.column_stack([np.ones_like(first), first, second])
    weighted = basis * weights[:, None]
    coefficients = np.linalg.lstsq(weighted, values * weights, rcond=None)[0]
    return coefficients, values - basis @ coefficients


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
