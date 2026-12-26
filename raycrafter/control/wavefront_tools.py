"""The agent tools for the wavefront: the point spread function's numbers, and the Strehl
ratio and wavefront error across the field, the Seidel coefficients and the Zernike terms.

``DesignTools`` (``raycrafter.control.tools``) inherits them. They are kept apart from that
module to keep it a manageable size.
"""

from __future__ import annotations

import numpy as np

from raycrafter.control.analysis_tools import orientation_key
from raycrafter.core import wavefront
from raycrafter.core.beam_profile import airy_name
from raycrafter.core.far_field import FarField
from raycrafter.core.model import OpticalModel
from raycrafter.core.seidel import compute_seidel
from raycrafter.core.zernike import compute_zernike


def _number(value: float, digits: int = 4) -> float | None:
    """A number rounded for an agent to read; None where there is none."""
    return round(float(value), digits) if np.isfinite(value) else None


def _far_field_numbers(far: FarField | None) -> dict | None:
    """The angles of light that leaves the design parallel; None for light with an image."""
    if far is None:
        return None
    return {
        "airy_radius_urad": _number(far.airy_radius_urad),
        "airy_half_widths_urad": [_number(half) for half in far.airy_half_widths_urad],
        "fwhm_x_urad": _number(far.fwhm_x_urad),
        "fwhm_y_urad": _number(far.fwhm_y_urad),
        "peak_urad": [_number(value, 3) for value in far.peak_urad],
        "strehl_refocused": _number(far.strehl_refocused),
        "rms_refocused_waves": _number(far.rms_refocused_waves),
        "vergence_x_dioptres": _number(far.vergence_x_dioptres, 6),
        "vergence_y_dioptres": _number(far.vergence_y_dioptres, 6),
        "focal_length_mm": far.focal_length_mm,
    }


class WavefrontTools:
    """PSF, Strehl and wavefront error, for ``DesignTools`` to inherit."""

    model: OpticalModel

    def get_psf(self, focal_length_mm: float | None = None) -> dict:
        """The point spread function of the selected field on the image plane, in numbers.

        strehl is the peak over that of a perfect wavefront (0.8 or more is diffraction
        limited). Where the aberrations are too large to compute it, strehl_bound is the most it
        can be, estimated from the rays, and strehl is 0 if that is at most 0.01 ("about 0"),
        else null. rms_wavefront_waves
        the wavefront error with mean and tilt removed, and peak_um where the peak is from
        the chief ray. See get_plot("psf") for the picture. note says why there is none. notes
        name a part whose edge cuts the light far from the pupil: the PSF leaves out the
        diffraction there, and they say about how far off the Strehl ratio can be.

        Light that leaves the design parallel (a beam expander) has no image: far_field (else
        null) gives its PSF as an angle, in urad: the Airy angle (airy_half_widths_urad: along x
        and y, which differ with a cylindrical lens), the full widths at half maximum along x and
        y (null where the Strehl ratio is under 0.1), and the peak from the chief ray's
        direction. strehl is that of the light as it is; strehl_refocused the best that taking
        out some of its divergence can give (vergence_x_dioptres and vergence_y_dioptres, 1/m,
        + converging; the same without a cylindrical lens): a large difference says the spacing
        is off, not the lenses. Give
        focal_length_mm for the sizes in um behind a perfect lens of that focal length (only for
        such light); they are null otherwise.
        """
        result = self.model.compute_psf(focal_length_mm)
        return {
            "field_index": result.field_index,
            "wavelength_nm": result.wavelength_nm,
            "strehl": _number(result.strehl),
            "strehl_bound": _number(result.strehl_bound),
            "rms_wavefront_waves": _number(result.rms_wavefront_waves),
            "airy_radius_name": airy_name(result.airy_note),
            "airy_radius_um": _number(result.airy_radius_um),
            "peak_um": [_number(value, 3) for value in result.peak_um],
            "far_field": _far_field_numbers(result.far_field),
            "fraction_through": _number(result.fraction_through),
            **orientation_key(self.model.state),
            "notes": result.notes,
            "note": result.unavailable_reason,
        }

    def get_light_sheet(self) -> dict:
        """A light sheet's thickness: the profile across the line focus of a cylindrical lens,
        for the selected field, from diffraction.

        across is the thin direction ("y" or "x"). waist_fwhm_um and waist_e2_width_um are the
        sheet's full width at half maximum and at 1/e^2 where it is thinnest, waist_z_mm where
        that is (from the image plane, + further along the light). length_mm is the length over
        which the FWHM stays within sqrt(2) of the waist's (from length_start_mm to
        length_end_mm): two Rayleigh ranges for a Gaussian beam. image_fwhm_um is the FWHM on
        the image plane. It is the profile at the middle of the sheet (the fan through the
        pupil's centre). note says why there is none (no cylindrical lens, no line focus).
        """
        result = self.model.compute_light_sheet()
        image_fwhm_um = float("nan")
        if result.z_mm.size:
            image_fwhm_um = float(np.interp(0.0, result.z_mm, result.fwhm_um))
        return {
            "field_index": result.field_index,
            "wavelength_nm": result.wavelength_nm,
            "across": result.across if not result.unavailable_reason else None,
            "numerical_aperture": _number(result.numerical_aperture, 5),
            "waist_fwhm_um": _number(result.waist_fwhm_um),
            "waist_e2_width_um": _number(result.waist_e2_width_um),
            "waist_z_mm": _number(result.waist_z_mm),
            "length_mm": _number(result.length_mm),
            "length_start_mm": _number(result.length_start_mm),
            "length_end_mm": _number(result.length_end_mm),
            "image_fwhm_um": _number(image_fwhm_um),
            "note": result.unavailable_reason,
        }

    def get_seidel(self) -> dict:
        """The Seidel (third-order) aberration coefficients of each lens surface and their
        sums, for the selected field's pupil and wavelength and the design's largest field.
        The stop is where that field's beam crosses the axis, or the stop the fields fill;
        field_notes says what of a beam's offset, or of a mirror's tilt, is left out.

        Each surface (and the sums) gives S1 spherical, S2 coma, S3 astigmatism, S4 field
        curvature, S5 distortion, CL axial colour and CT lateral colour in mm (Zemax's
        signs), and W040, W131, W222, W220 and W311 in waves at wavelength_nm. With a
        separate evaluation plane the surfaces are those in front of it. A paraxial lens
        with aberrations (add_aberrated_lens) is included; lens_notes says when its set terms
        are read differently here (the beam does not fill the lens, or the largest field is not
        its full field). A plain paraxial lens or black box, a collimated output or no lens
        gives no surfaces and a note saying why.
        """
        return compute_seidel(self.model.evaluated_state()).to_dict()

    def get_zernike(self) -> dict:
        """The first 21 Zernike terms of the selected field's wavefront at the image plane.

        Noll's order, RMS-normalised (Zemax's "Zernike Standard Coefficients"): each term gives
        j, n, m, its name and its coefficient in waves, which is that term's own RMS. The
        wavefront is the wavefront map's (from the chief ray, tilt and defocus left in, so
        terms 1 to 4 depend on where the image plane is). rms_waves is the RMS about the mean,
        residual_rms_waves what the 21 terms leave out. Refused, with the reason, unless the
        pupil is a whole disc (vignetting, an aperture cutting the beam or an obstruction
        refuse it), and for a cylindrical lens or a light guide.
        """
        return compute_zernike(self.model.evaluated_state()).to_dict()

    def get_wavefront_vs_field(
        self,
        max_angle_deg: float | None = None,
        points: int = wavefront.WAVEFRONT_POINTS,
    ) -> dict:
        """Strehl ratio and RMS wavefront error (waves) against field angle, for each
        wavelength.

        The selected field is swung from 0 to max_angle_deg (as for get_footprint). A Strehl
        ratio of 0.8 or more is diffraction limited; strehl_bound is as in get_psf (null where
        the Strehl ratio is worked out). Focus first (autofocus). With a
        collimated output (collimated is true; nothing to focus) each wavefront is compared
        with a plane wave. notes name a part whose edge cuts the light far from the pupil at
        some of the angles: the Strehl ratio leaves out the diffraction there.
        """
        result = self.model.compute_wavefront_vs_field(max_angle_deg, points)
        return {
            "field_index": result.field_index,
            "angle_deg": [_number(angle) for angle in result.angles_deg],
            "curves": [
                {
                    "wavelength_nm": wavelength,
                    "strehl": [_number(value) for value in strehl],
                    "strehl_bound": [_number(value) for value in bound],
                    "rms_wavefront_waves": [_number(value) for value in rms],
                    "vignetted_angles_deg": [_number(a) for a in result.angles_deg[cut]],
                }
                for wavelength, strehl, bound, rms, cut in zip(
                    result.wavelengths_nm,
                    result.strehl,
                    result.strehl_bound,
                    result.rms_waves,
                    result.vignetted,
                )
            ],
            "collimated": result.collimated,
            "notes": result.notes,
            "note": result.unavailable_reason,
        }
