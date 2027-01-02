"""The ``Bench`` methods for the wavefront: the point spread function, the Strehl ratio
and wavefront error across the field, the Seidel coefficients and the Zernike terms.

``Bench`` (``raycrafter.api``) inherits them. They are kept apart from ``raycrafter.api`` to
keep that file a manageable size.

>>> from raycrafter import Bench
>>> bench = Bench()  # an ACT508-200-A achromat and three 25 mm beams
>>> _ = bench.autofocus()
>>> bench.psf().strehl > 0.8  # diffraction limited
True
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from raycrafter.core import scan_map
from raycrafter.core.light_sheet import LightSheetResult, compute_light_sheet
from raycrafter.core.scan_map import ScanMapResult, compute_scan_map
from raycrafter.core.seidel import SeidelResult, compute_seidel
from raycrafter.core.two_photon import (
    SCAN_POINTS,
    TwoPhotonScan,
    TwoPhotonSpot,
    compute_two_photon_scan,
    compute_two_photon_spot,
)
from raycrafter.core.wavefront import WAVEFRONT_POINTS
from raycrafter.core.wavefront_results import (
    PsfResult,
    WavefrontVsFieldResult,
    compute_psf,
    compute_wavefront_vs_field,
)
from raycrafter.core.zernike import ZernikeResult, compute_zernike

if TYPE_CHECKING:
    from raycrafter.core.state import OpticalState


class WavefrontMethods:
    """PSF, Strehl and wavefront error, for ``Bench`` to inherit; computed on a copy of the
    design."""

    if TYPE_CHECKING:  # provided by Bench

        def _state(self, field_index: int | None = None) -> OpticalState: ...

        def _evaluated(self, field_index: int | None = None) -> OpticalState: ...

    def psf(
        self,
        field_index: int | None = None,
        pixel_um: float | None = None,
        focal_length_mm: float | None = None,
    ) -> PsfResult:
        """The point spread function of one field (default: selected) on the image plane.

        The result has ``intensity`` (a row for each of ``y_um``, a column for each of
        ``x_um``, offsets from where the chief ray lands, along the tangent plane of a curved
        image; 1 is the peak of a perfect wavefront), ``strehl``, ``rms_wavefront_waves``
        (mean and tilt removed), ``airy_radius_um``, ``peak_um``, ``fraction_through`` and
        ``notes``. With no image
        to give, ``unavailable_reason`` says why (see ``raycrafter.core.wavefront``). An image
        plane far from any focus has its ``rms_wavefront_waves`` (the large defocus included, as
        in Zemax) but a PSF only where the rays can follow the wavefront (#218). Where they
        cannot (aberrations of many waves), ``strehl_bound`` is the most the Strehl ratio can
        be, estimated from the rays, and ``strehl`` is 0 if that is at most 0.01 (#551).

        With ``pixel_um`` the picture is on a grid of that pixel size with the chief ray's
        image in its middle pixel, as Zemax's Huygens PSF is, and ``strehl_on_grid`` is its
        brightest pixel (``strehl`` stays the PSF's own peak).

        Light that leaves the design parallel (a beam expander) has no image: its PSF is the far
        field, as an angle (#596). ``far_field`` (None for light with an image) then has
        ``x_urad``, ``y_urad``, ``peak_urad``, ``airy_radius_urad``, ``airy_half_widths_urad``
        (along x and y: an elliptical beam's differ), ``fwhm_x_urad`` and ``fwhm_y_urad`` (NaN
        where the Strehl ratio is under 0.1). ``strehl`` is that of the light as it is, any
        slight divergence included; ``far_field.strehl_refocused`` the best that taking out some
        divergence can give (``far_field.vergence_x_dioptres`` and ``vergence_y_dioptres``, the
        same without a cylindrical lens). The sizes in µm are empty unless
        ``focal_length_mm`` is given: they are then those in the focal plane of a perfect lens of
        that focal length behind the design.

        Raises
        ------
        ValueError
            If there is no such field, or ``focal_length_mm`` is given for light that has an
            image, or is not positive.
        """
        return compute_psf(self._evaluated(field_index), pixel_um, focal_length_mm)

    def two_photon_spot(self, field_index: int | None = None) -> TwoPhotonSpot:
        """The spot in which two-photon excitation happens, of one field (default: selected).

        For light of more than 700 nm brought to a focus. The result has ``width_um``, the full
        widths at half maximum (FWHM) of the squared intensity in x, y and z (z along the light),
        ``best_width_um`` (the same light with no aberrations), ``filled_width_um`` (the
        objective's ``stated_numerical_aperture`` evenly filled in this medium, with no
        aberrations, as makers quote; both NaN where no NA is stated), ``peak_share``,
        ``focus_offset_um`` (how far behind the image plane it is brightest),
        ``numerical_aperture``, ``included`` (what is and is not counted; an ideal lens is taken
        as an objective of its focal length), ``notes`` (what to put right for the sizes to be
        those in the sample, e.g. an objective's cover glass) and its pictures
        ``face_on`` and ``side_on`` over ``across_um`` and ``along_um``. With none,
        ``unavailable_reason`` says why. The method: ``raycrafter.core.two_photon``.

        Raises
        ------
        ValueError
            If there is no such field.
        """
        return compute_two_photon_spot(self._evaluated(field_index))

    def two_photon_scan(
        self,
        field_index: int | None = None,
        max_angle_deg: float | None = None,
        points: int = SCAN_POINTS,
    ) -> TwoPhotonScan:
        """The two-photon spot for angles from 0 to ``max_angle_deg`` (default: the design's
        largest), one field swung as for ``footprint``.

        The result has ``angles_deg``, ``width_um`` and ``best_width_um`` (FWHM: rows x, y and z),
        ``signal`` (from a large fluorescent object, for the same laser power, 1 at the first
        angle), ``peak_signal`` (from one smaller than the spot) and ``light_through``; NaN at an
        angle with no spot, for ``missing_reason``. With none at any, ``unavailable_reason``
        says why.

        Raises
        ------
        ValueError
            If there is no such field, or the angle or the number of points is not possible.
        """
        return compute_two_photon_scan(self._evaluated(field_index), max_angle_deg, points)

    def light_sheet(self, field_index: int | None = None) -> LightSheetResult:
        """The light sheet of one field (default: selected): its profile across the line focus
        of a cylindrical lens, along the light (``light_sheet.compute_light_sheet``).

        The result has ``across`` (the thin direction), ``z_mm`` (from the image plane) with
        ``fwhm_um`` and ``e2_width_um`` there, ``waist_z_mm``, ``waist_fwhm_um``,
        ``waist_e2_width_um``, ``length_mm`` (over which the FWHM stays within sqrt(2) of the
        waist's), and the profile on the image plane (``image_offset_um``, ``image_profile``).
        With none, ``unavailable_reason`` says why.

        Raises
        ------
        ValueError
            If there is no such field.
        """
        return compute_light_sheet(self._evaluated(field_index))

    def wavefront_vs_field(
        self,
        field_index: int | None = None,
        max_angle_deg: float | None = None,
        points: int = WAVEFRONT_POINTS,
    ) -> WavefrontVsFieldResult:
        """Strehl ratio and RMS wavefront error for angles from 0 to ``max_angle_deg``.

        One field (default: selected) is swung as for ``footprint``, at every wavelength of
        the design's fields. Focus first (``autofocus``). The result has ``angles_deg``,
        ``wavelengths_nm``, ``strehl`` and ``rms_waves`` (one row per wavelength),
        ``vignetted`` and ``notes``. A Strehl ratio of 0.8 or more is diffraction limited.
        With a collimated output (``collimated`` is True, and nothing to focus) each
        wavefront is compared with a plane wave. On a plane far from any focus the RMS is that
        of the plane, large defocus included. Where the rays cannot follow the wavefront,
        ``strehl_bound`` is the most the Strehl ratio can be, as for ``psf``, and ``strehl`` is 0
        where that is at most 0.01, else NaN (``notes`` say so).

        Parameters
        ----------
        field_index : int, optional
            The field that is swung.
        max_angle_deg : float, optional
            As for ``footprint``.
        points : int
            Angles from 0 to the largest.

        Raises
        ------
        ValueError
            As ``footprint``.

        Example
        -------
        >>> bench = Bench()
        >>> _ = bench.autofocus()
        >>> result = bench.wavefront_vs_field(max_angle_deg=5, points=3)
        >>> [bool(value > 0.8) for value in result.strehl[-1]]  # at 647 nm
        [True, False, False]
        """
        return compute_wavefront_vs_field(self._evaluated(field_index), max_angle_deg, points)

    def scan_map(
        self, field_index: int | None = None, points: int = scan_map.GRID_SIZES[0]
    ) -> ScanMapResult:
        """Strehl ratio and RMS wavefront error over the whole of a scan in two directions, for
        the beam of one field (default: selected), at its wavelength.

        ``strehl`` and ``rms_waves`` have a row for each of ``up_deg`` and a column for each of
        ``across_deg``: the scan angles of the scanners ``up_name`` and ``across_name``, from one
        end of each one's scan to the other. On an axis called x or y, + is the beam moving
        towards +x or +y as it leaves that mirror: the opposite of the angle as set, where that moves it the other way.
        The grid is even and its own, not the design's
        fields. ``strehl_bound``, ``collimated`` and ``notes`` are as for ``wavefront_vs_field``,
        ``lit`` is False where no light gets through and ``vignetted`` True where some is cut off.
        The image plane stays where it is, so ``autofocus()`` first.

        Without two scanners that move the beam in different directions ``unavailable_reason``
        says so and the arrays are empty.

        Parameters
        ----------
        field_index : int, optional
            The field whose beam is scanned.
        points : int
            Cells each way, an odd number: 5 takes about as long as three sweeps, 9 three times that.

        Raises
        ------
        ValueError
            If there is no such field, or ``points`` is even or out of range.

        Example
        -------
        >>> Bench().scan_map().unavailable_reason
        'Needs two scanners that move the beam in different directions'
        """
        return compute_scan_map(self._evaluated(field_index), points)

    def seidel(self, field_index: int | None = None) -> SeidelResult:
        """The Seidel (third-order) coefficients of every lens surface and their sums, for one
        field's pupil and wavelength (default: selected) and the design's largest field, with the
        stop where that field's beam crosses the axis (or the stop the fields fill).

        The result has ``surface_labels``, ``terms`` (one row per surface; columns S1 spherical,
        S2 coma, S3 astigmatism, S4 field curvature, S5 distortion, CL axial colour and CT
        lateral colour, in mm, Zemax's signs: ``seidel.TERM_NAMES``), ``sums``,
        ``wavefront_coefficients_waves`` (W040, W131, W222, W220, W311 of the sums, in waves at
        ``wavelength_nm``) and ``waves_by_surface`` (the same for each surface).
        ``to_dict()`` gives all of it as plain numbers. At a separate evaluation plane the
        rows are the surfaces in front of it.

        With no coefficients to give (a black box in front of the evaluation plane, a collimated
        output, no lens) ``unavailable_reason`` says why and ``terms`` is empty. An ideal lens
        has a row of zeros, but for colour in a medium (#232). A paraxial lens with aberrations
        (``add_aberrated_lens``) has its terms as the design's pupil and field read them;
        ``lens_notes`` says when that is not the set value (the beam does not fill the lens, or
        the largest field is not its full field), and ``field_notes`` what of a beam's offset is
        left out.

        Raises
        ------
        ValueError
            If there is no such field.

        Example
        -------
        >>> result = Bench().seidel()
        >>> result.surface_labels[0], result.terms.shape
        ('ACT508-200-A s1', (3, 7))
        """
        return compute_seidel(self._evaluated(field_index))

    def zernike(self, field_index: int | None = None) -> ZernikeResult:
        """The first 21 Zernike terms of one field's wavefront (default: selected), in waves.

        The terms are in Noll's order and RMS-normalised, as Zemax's "Zernike Standard
        Coefficients": ``coefficients_waves[j - 1]`` is term j, named in ``terms``. The
        wavefront is the Wavefront map's, tilt and defocus included. ``rms_waves`` is the RMS
        about the mean, ``residual_rms_waves`` what the 21 terms leave out; ``to_dict()`` gives
        all of it as plain numbers. A pupil that is not a whole disc (vignetting, an aperture
        cutting the beam, an obstruction), a cylindrical lens or a light guide gives no terms
        and ``unavailable_reason`` says why.

        Raises
        ------
        ValueError
            If there is no such field.

        Example
        -------
        >>> result = Bench().zernike(0)
        >>> result.terms[10].name, result.coefficients_waves.shape
        ('Spherical', (21,))
        """
        return compute_zernike(self._evaluated(field_index))
