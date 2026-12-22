"""The ``Bench`` methods for the analyses of a design: its summary, spots and plots.

``Bench`` (``raycrafter.api``) inherits these, so a script calls them on a bench. They are
kept apart from ``raycrafter.api`` to keep that file a manageable size. The analyses run
here on a copy of the design (``Bench._state``), so they work the same on a headless bench
and on one connected to a RayCrafter window.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from matplotlib.figure import Figure

from raycrafter.core import analysis, availability, focus_curves
from raycrafter.core.beam_profile import airy_name, airy_note
from raycrafter.core.black_box_notes import black_box_warnings
from raycrafter.core.collimation import compute_collimation
from raycrafter.core.distortion import GRID_POINTS, DistortionResult, compute_distortion
from raycrafter.core.evaluation_plane import evaluated_state, evaluation_z
from raycrafter.core.focal_rays import FocalRaysResult, compute_focal_rays
from raycrafter.core.immersion import immersion_warnings
from raycrafter.core.mtf import MtfResult, compute_mtf
from raycrafter.core.overlays import Annotations, compute_annotations
from raycrafter.core.scanner_parts import scanner_warnings
from raycrafter.core.spot_pupil import SPOT_RINGS
from raycrafter.core.spots import SpotResult, airy_ring, single_airy_radius
from raycrafter.report import figures

if TYPE_CHECKING:
    from raycrafter.core.state import OpticalState


@dataclass(frozen=True)
class DesignSummary:
    """First-order properties and spot sizes of the design, as returned by ``Bench.summary``.

    A value is NaN when it cannot be computed because no light gets through, and the
    first-order values are None when there are no lenses.

    The first-order properties and the f-number are those of the whole design; with a
    cylindrical lens, those of its y-z section alone (``OpticalModel.compute_section_summaries``
    gives both sections, #365). The spot sizes and the chief ray are those of the evaluation
    plane while it is separate from the image plane (``evaluation_plane_z_mm``), as for the
    spots and every other image-plane analysis (#282); otherwise of the image plane.

    Attributes
    ----------
    effective_focal_length_mm, back_focal_length_mm : float or None
        Of the whole lens train; the back focal length is measured from the last vertex.
        Both are infinite for an afocal system, such as a beam expander, or one that is
        afocal but for a small error in its spacing.
    magnification : float or None
        Paraxial magnification from the object plane to the image plane, for a finite
        object; None for beams (an object at infinity).
    f_number : float or None
        Focal length over the width of the beam that gets through every lens, for the
        selected field; None for a finite object or an afocal system. Where nothing clips
        the beam, it is Zemax's image-space F/# (EFL over the entrance pupil, for an object
        at infinity), not the working F/# (1 / (2 n' sin theta')), which differs for a beam
        with vergence or a large aperture. A lens rim, aperture or fold mirror that clips the
        beam makes it larger (the clipped beam counts as the round beam of the same area),
        whereas Zemax takes the whole beam and ignores apertures unless Float By Stop Size is
        on. See the `clipped_negative_lens` page of the evaluation:
        https://raycrafter.org/evaluation/designs/from_raycrafter/clipped_negative_lens/HTML_summary/index.html
    transmitted_beam_diameter_mm : float or None
        How much of the selected field's beam gets through every lens; None as for the
        f-number.
    beam_is_clipped : bool or None
        True if a lens rim cuts the selected field's beam; None as for the f-number.
    image_z_mm : float
        Where the image plane is.
    rms_spot_radius_um : list of float
        RMS spot radius at the evaluation plane (the image plane unless
        ``evaluation_plane_z_mm`` is given), one per field.
    airy_radius_um : list of float or None
        Airy disc radius, one per field; with Gaussian light (#139) the *equivalent* Airy
        radius, ``airy_radius_name``: that of an evenly lit pupil whose spot is as wide (FWHM) as
        the Gaussian pupil's, ``beam_profile.equivalent_airy_ratio`` times the Airy radius
        (aberrations, obstructions and scan mirrors ignored). None for a field that is not focused
        (parallel light reaching the evaluation plane), and for every field of a design with a cylindrical lens, whose
        Airy ring is an ellipse (``airy_half_widths_um``).
    airy_half_widths_um : list of tuple of float, or None
        The half widths (x, y) of each field's first dark ring, which is an ellipse with a
        cylindrical lens (#477) and a circle (x = y = ``airy_radius_um``) otherwise; None as
        for ``airy_radius_um`` where a section is not focused.
    airy_radius_name : str
        "Airy radius", or "Equivalent Airy radius" with Gaussian light.
    chief_ray_image_mm : list of tuple of float
        Where each field's chief ray meets the evaluation plane (the image plane unless
        ``evaluation_plane_z_mm`` is given), (x, y): the real image height. NaN if the chief
        ray is blocked.
    warnings : list of str
        For each field with rays outside the beam a black box (a Whitebox part) was fitted to,
        a sentence saying so: those rays are not traced on, so they are missing from the spot,
        though the lens itself may pass them; and for each immersion objective whose front's
        gap holds another medium than its design's, a sentence saying so (#318).
    evaluation_plane_z_mm : float or None
        z of the evaluation plane while it is separate from the image plane (``image_z_mm``),
        where the spot sizes and the chief ray are taken; None while it is the image plane.
    """

    effective_focal_length_mm: float | None
    back_focal_length_mm: float | None
    magnification: float | None
    f_number: float | None
    transmitted_beam_diameter_mm: float | None
    beam_is_clipped: bool | None
    image_z_mm: float
    rms_spot_radius_um: list[float]
    airy_radius_um: list[float | None]
    chief_ray_image_mm: list[tuple[float, float]]
    warnings: list[str] = field(default_factory=list)
    evaluation_plane_z_mm: float | None = None
    airy_half_widths_um: list[tuple[float, float] | None] = field(default_factory=list)
    airy_radius_name: str = "Airy radius"  # "Equivalent Airy radius" with Gaussian light


# ----------------------------------------------------------------------------- the bench


class AnalysisMethods:
    """The analyses of a design, for ``Bench`` to inherit."""

    if TYPE_CHECKING:  # provided by Bench

        def _state(self, field_index: int | None = None) -> OpticalState: ...

        def _evaluated(self, field_index: int | None = None) -> OpticalState: ...

    def summary(self) -> DesignSummary:
        """First-order properties (focal lengths, f-number) and every field's spot size.

        The first-order properties are those of the whole design. The spot sizes and the chief
        ray follow the evaluation plane like every other image-plane analysis: they are those
        of the design cut off there while it is separate (``evaluation_plane_z_mm`` then says
        where), else of the image plane (#282).

        Example
        -------
        >>> bench = Bench()
        >>> _ = bench.autofocus()
        >>> summary = bench.summary()
        >>> round(summary.effective_focal_length_mm), round(summary.f_number)
        (200, 8)
        """
        state = self._state()
        fast_trace = analysis.trace_fast(state)
        first_order, f_number = availability.first_order(
            state, fast_trace.summary, compute_collimation(state)
        )
        # The spots and chief rays are those of the evaluation plane: the one trace above while
        # it is the image plane, else that of the design cut off at it.
        evaluated = evaluated_state(state)
        evaluated_trace = fast_trace if evaluated is state else analysis.trace_fast(evaluated)
        airy_radii_mm = [single_airy_radius(state, spot) for spot in evaluated_trace.spots]
        airy_rings = [airy_ring(state, spot) for spot in evaluated_trace.spots]

        def plain(value) -> float | None:  # NumPy scalars print badly; None stays None
            return None if value is None else float(value)

        return DesignSummary(
            effective_focal_length_mm=plain(first_order and first_order.effective_focal_length),
            back_focal_length_mm=plain(first_order and first_order.back_focal_length),
            magnification=plain(first_order and first_order.magnification),
            f_number=plain(f_number and f_number.f_number),
            transmitted_beam_diameter_mm=plain(f_number and f_number.transmitted_beam_diameter),
            beam_is_clipped=None if f_number is None else bool(f_number.beam_is_clipped),
            image_z_mm=float(state.image_z),
            rms_spot_radius_um=[float(spot.rms_radius) * 1000.0 for spot in evaluated_trace.spots],
            airy_radius_um=[plain(radius and radius * 1000.0) for radius in airy_radii_mm],
            chief_ray_image_mm=[
                (float(x), float(y)) for x, y in evaluated_trace.chief_ray_image_points
            ],
            warnings=black_box_warnings(evaluated)
            + immersion_warnings(state)
            + scanner_warnings(state),
            evaluation_plane_z_mm=evaluation_z(state),
            airy_half_widths_um=[
                None if ring is None else (ring.x_mm * 1000.0, ring.y_mm * 1000.0)
                for ring in airy_rings
            ],
            airy_radius_name=airy_name(airy_note(state)),
        )

    def spots(self, rings: int | None = None) -> list[SpotResult]:
        """The spot diagram of every field at the evaluation plane (the image plane unless
        it is separate), one ``SpotResult`` each.

        ``rings`` is the number of hexapolar rings drawn (default ``SPOT_RINGS``, 6: 127 rays;
        Zemax's usual 10 gives 331). It changes only the rays drawn (``x``, ``y``), not the
        RMS radius or the centroid.

        Positions are in mm: ``x`` and ``y`` (the rays drawn) relative to the spot's centroid,
        ``position_x`` and ``position_y`` absolute, of all the rays, the drawn ones marked by
        ``drawn``; the others (the measuring rays) give ``rms_radius`` (mm) and the centroid.
        Blocked rays are left out of the drawn rays. A measuring ray's ``weight`` can be
        negative (it takes a spider vane's shadow off), so use the measuring rays only in sums
        weighted by ``weight`` (centroids, moments), never plot or count them as light.

        Example
        -------
        >>> spot = Bench().spots()[0]
        >>> spot.x.shape == spot.y.shape
        True
        """
        return analysis.trace_fast(
            self._evaluated(), spot_rings=SPOT_RINGS if rings is None else rings
        ).spots

    def through_focus(self, field_index: int | None = None) -> focus_curves.ThroughFocusResult:
        """RMS spot radius against image plane position for one field (default: selected).

        ``offsets`` (mm from the current image plane, positive further from the lenses),
        ``rms_current`` (mm), ``best_offset`` (mm) and ``airy_radius`` (mm or None). Where
        the light comes to no focus (e.g. a collimated output) the arrays are empty and
        ``unavailable_reason`` says why.

        Example
        -------
        >>> result = Bench().through_focus()
        >>> result.offsets.shape == result.rms_current.shape
        True
        """
        state = self._evaluated(field_index)
        return focus_curves.compute_through_focus(state, analysis.trace_fast(state))

    def mtf(self, field_index: int | None = None) -> MtfResult:
        """MTF of one field (default: selected) at its own wavelength, at the evaluation plane
        (the image plane unless it is separate).

        ``frequency`` (cycles/mm), ``tangential``, ``sagittal``, and the diffraction limits of
        the light that gets through along each axis, ``limit_tangential`` and
        ``limit_sagittal``. The arrays are empty if there is no MTF (no light gets through, the
        output is collimated, ...), as ``unavailable_reason`` then says. With a cylindrical
        lens a curve may stop short (NaN beyond), where the wavefront changes too fast across
        the pupil for it, e.g. across a line focus; ``notes`` then say so.

        Example
        -------
        >>> bench = Bench()
        >>> _ = bench.autofocus()
        >>> mtf = bench.mtf()
        >>> round(float(mtf.tangential[0]), 6)  # 1 at zero frequency
        1.0
        """
        return compute_mtf(self._evaluated(field_index))

    def ray_fan(self, field_index: int | None = None) -> analysis.RayFanResult:
        """Transverse ray aberration of one field (default: selected).

        ``pupil`` (-1 to 1; the window of the pupil the field's vignetting factors choose, if
        it has them), ``sagittal_pupil`` likewise for the sagittal fan, ``tangential_error``
        and ``sagittal_error`` (mm from the chief ray; NaN where a ray is blocked).
        """
        return analysis.compute_ray_fan(self._evaluated(field_index))

    def field_curvature(self, field_index: int | None = None) -> focus_curves.FieldCurvatureResult:
        """Tangential and sagittal focus as one field's beam is swung from 0 to the design's most
        oblique field, as Zemax's plot.

        Found from rays very close to the chief ray (Coddington). ``angles`` (degrees),
        ``tangential_shift`` and ``sagittal_shift`` (mm along z from the image surface, positive
        behind it; NaN where the chief ray is blocked). It needs a field off
        the axis and light that comes to a focus; otherwise the arrays are empty and
        ``unavailable_reason`` says why.
        """
        return focus_curves.compute_field_curvature(self._evaluated(field_index))

    def distortion(
        self,
        field_index: int | None = None,
        reference: str = "chief_ray",
        grid_points: int = GRID_POINTS,
        mapping: str = "f-tan",
    ) -> DistortionResult:
        """Grid distortion, at one field's wavelength (default: selected).

        A square grid of object points (or, with beams, of field angles), its corners as far
        out as the farthest field, is compared with a scaled copy of itself on the image
        plane (see ``raycrafter.core.distortion``). The result has the ``magnification``
        (for beams the focal length; with a collimated output the angular magnification, or for
        object points the output slope per mm of height, and ``output_angles`` is true
        because the angles of the leaving rays are compared), the
        grid (``object_x``, ``image_x``, ``ideal_x`` and
        the same for y), ``grid_distortion_percent``, ``max_distortion_percent``, and the
        curve: ``heights`` with ``height_distortion_percent``, or for beams ``angles_deg``
        with ``f_tan_percent`` and ``f_theta_percent``. With no field off the axis the
        arrays are empty and ``unavailable_reason`` says why.

        Parameters
        ----------
        field_index : int, optional
            Whose wavelength (and NA, for centroids) to use.
        reference : str
            ``"chief_ray"`` or ``"centroid"``: how each image point is located.
        grid_points : int
            Points along each side of the grid.
        mapping : str
            For beams, the undistorted grid: ``"f-tan"`` or ``"f-theta"``.

        Raises
        ------
        ValueError
            If ``reference``, ``grid_points`` or ``mapping`` is not allowed.

        Example
        -------
        >>> bench = Bench()
        >>> bench.distortion().unavailable_reason  # the one beam is on the axis
        'Tilt a beam off the axis'
        """
        return compute_distortion(self._evaluated(field_index), reference, grid_points, mapping)

    def rays_through_focus(self, field_index: int | None = None) -> FocalRaysResult:
        """The rays near the image plane for one field (default: selected), at every
        wavelength of the design.

        The result has ``z_range_mm`` (from the image plane) and, for each wavelength,
        ``wavelength_nm``, ``start_y_um`` and ``end_y_um`` (each ray's height at the two ends
        of that range; the rays are straight) and ``best_focus_mm`` (from the image plane;
        NaN with no real focus). ``unavailable_reason`` says why there is nothing to show.

        Raises
        ------
        ValueError
            If there is no such field.

        Example
        -------
        >>> bench = Bench()
        >>> _ = bench.autofocus()
        >>> abs(round(bench.rays_through_focus().wavelengths[0].best_focus_mm, 1))
        0.1
        """
        return compute_focal_rays(self._evaluated(field_index))

    def teaching_overlays(self, field_index: int | None = None) -> Annotations:
        """The teaching overlays of one field (default: selected): chief and marginal rays,
        stop and pupils, cardinal points and focal lengths (see
        ``raycrafter.core.overlays``).

        ``planes`` holds the stop, the pupils (``z_mm``, ``radius_mm``, ``virtual``) and the
        principal planes; ``points`` the focal and nodal points; ``lengths`` the EFL, front
        and back focal distances and working distance; ``rays`` the real chief and marginal
        rays; ``notes`` what could not be shown. ``plot("teaching")`` draws them.

        Example
        -------
        >>> bench = Bench()
        >>> round(bench.teaching_overlays().point("focal_rear").z_mm, 1)  # F′ of the lens
        278.4
        """
        return compute_annotations(self._state(field_index))

    def plot(self, kind: str, field_index: int | None = None, fill_beams: bool = False) -> Figure:
        """Draw one analysis as a matplotlib ``Figure``, as the GUI and the report show it.

        Parameters
        ----------
        kind : str
            One of ``"ray_diagram"``, ``"spot_diagram"``, ``"detector"``, ``"through_focus"``,
            ``"mtf"``, ``"ray_fan"``, ``"field_curvature"``, ``"grid_distortion"``,
            ``"distortion"``, ``"footprint"`` (the field of view on the image plane),
            ``"footprint_diagram"`` (the rim of every field's beam on one surface),
            ``"rms_vs_field"``, ``"vignetting"``,
            ``"psf"``, ``"wavefront_vs_field"``, ``"back_aperture"``,
            ``"pupil_walk"``, ``"pupil_power"``, ``"focal_rays"``, ``"teaching"``, ``"transmission"``,
            ``"dispersion"``, ``"colour_spot"``, ``"colour_mtf"``, ``"focal_shift"``,
            ``"image_simulation"``, ``"star_field"``, ``"star_test"`` (``PLOT_KINDS``).
        field_index : int, optional
            The field for the single-field plots; the selected one if left out.
        fill_beams : bool
            For ``"footprint_diagram"``: also draw the rays over each beam's area. By default
            only the rays round the edge of each beam are drawn, as Zemax does.

        Example
        -------
        >>> figure = Bench().plot("mtf")
        >>> figure.savefig("mtf.png", dpi=150)  # doctest: +SKIP
        """
        return figures.draw_named_plot(self._state(field_index), kind, fill_beams)
