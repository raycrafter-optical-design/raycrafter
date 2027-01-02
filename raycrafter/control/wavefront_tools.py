"""The agent tools for the wavefront: the point spread function's numbers, and the Strehl
ratio and wavefront error across the field, the Seidel coefficients and the Zernike terms.

``DesignTools`` (``raycrafter.control.tools``) inherits them. They are kept apart from that
module to keep it a manageable size.
"""

from __future__ import annotations

import numpy as np

from raycrafter.control.analysis_tools import orientation_key
from raycrafter.core import scan_map, wavefront
from raycrafter.core.beam_profile import airy_name
from raycrafter.core.far_field import FarField
from raycrafter.core.model import OpticalModel
from raycrafter.core.seidel import compute_seidel
from raycrafter.core.two_photon import fill_text, missing_text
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


def _scan_axis(name: str, angles_deg: np.ndarray) -> dict:
    """One axis of a scan map: its scanner and the angles."""
    return {"name": name, "angles_deg": [_number(angle) for angle in angles_deg]}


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
        the chief ray. strehl_at_own_focus is the ratio at the field's own best focus, where the
        design is judged so (set_ignore_field_curvature), else null. See get_plot("psf") for the
        picture. note says why there is none. notes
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
            "strehl_at_own_focus": _number(result.strehl_refocused),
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

    def get_two_photon_spot(self, across_scan: bool = False) -> dict:
        """The size of the spot in which two-photon excitation happens, for the selected field:
        light of more than 700 nm brought to a focus.

        width_um is the full width at half maximum (FWHM) of the squared intensity in x, y and z
        (z along the light), best_width_um that of the same light with no aberrations, and
        filled_width_um that of the objective's stated_numerical_aperture evenly filled, in this
        medium, with no aberrations: what makers quote (null where no NA is stated). peak_share
        is the squared peak over the best's. focus_offset_um is how far behind the
        image plane (the evaluation plane, if in use; negative: in front) the spot is brightest.
        filled_share is how much of the stated NA the beam fills (a Gaussian out to its 1/e^2 width;
        null where none is stated),
        light_through the share of the beam, as wide as it is set, that is not clipped, and fill
        says both in words: whether the beam underfills the objective.
        included says what is and is not counted: an ideal lens, which is taken as an objective
        of its focal length, and the tissue add no aberrations. notes say what to put right for
        the sizes to be those in the sample, e.g. an objective's cover glass and water that are
        not on the bench. note says why there is no spot. See get_plot("two_photon") for the
        picture.

        With ``across_scan`` (a few seconds), scan has the same FWHM for angles_deg from 0 to
        the design's largest, signal (a large fluorescent object, for the same power, 1 at the
        first angle), peak_signal (an object smaller than the spot) and light_through, and a
        note that says why there is no spot at some or all angles (null there);
        get_plot("two_photon_scan") draws it.
        """
        spot = self.model.compute_two_photon_spot()
        answer = {
            "field_index": spot.field_index,
            "wavelength_nm": spot.wavelength_nm,
            "width_um": [_number(width) for width in spot.width_um],
            "best_width_um": [_number(width) for width in spot.best_width_um],
            "stated_numerical_aperture": _number(spot.stated_numerical_aperture),
            "filled_width_um": [_number(width) for width in spot.filled_width_um],
            "peak_share": _number(spot.peak_share),
            "focus_offset_um": _number(spot.focus_offset_um, 3),
            "numerical_aperture": _number(spot.numerical_aperture),
            "filled_share": _number(spot.filled_share),
            "light_through": _number(spot.light_through),
            "fill": fill_text(spot),
            "medium": spot.medium,
            "polarisation": spot.polarisation,
            "included": spot.included,
            "notes": spot.notes,
            "note": spot.unavailable_reason,
        }
        if across_scan:
            answer["scan"] = self._two_photon_scan()
        return answer

    def _two_photon_scan(self) -> dict:
        scan = self.model.compute_two_photon_scan()
        if scan.unavailable_reason:
            return {"note": scan.unavailable_reason}
        axes = ("x", "y", "z")
        return {
            "angles_deg": [_number(angle) for angle in scan.angles_deg],
            "width_um": {
                axis: [_number(width) for width in row] for axis, row in zip(axes, scan.width_um)
            },
            "best_width_um": {
                axis: [_number(width) for width in row]
                for axis, row in zip(axes, scan.best_width_um)
            },
            "signal": [_number(value) for value in scan.signal],
            "peak_signal": [_number(value) for value in scan.peak_signal],
            "light_through": [_number(value) for value in scan.light_through],
            "note": missing_text(scan),
        }

    def get_scan_map(self, points: int = scan_map.GRID_SIZES[0]) -> dict:
        """Strehl ratio and RMS wavefront error (waves) over the whole of a scan in two
        directions, for the selected field's beam and wavelength: how good the image is in the
        corners too, and whether it is lopsided.

        across and up are the two scanners (name, and angles_deg from one end of the scan to the
        other; for a scanner named x or y, + is the beam moving towards +x or +y as it leaves that
        mirror, which can be the opposite of a field's scan_angles_deg; so in every scan_line).
        strehl, strehl_bound, rms_wavefront_waves and light
        have a row for each angle of up,
        and in it a value for each angle of across; light is "all", "cut" (part of it cut off) or
        "none". 0.8 or more is diffraction limited; strehl_bound is as in get_psf. The grid is even,
        not the design's fields, points (odd; 5 or 9) cells each way; 9 takes a few seconds. Focus
        first (autofocus), unless each cell is judged at its own best focus, as with scanners by
        itself (set_ignore_field_curvature): notes then say how far those spread. collimated and
        notes are as in get_wavefront_vs_field. note says why there is no map: it needs two
        scanners that move the beam in different directions.
        get_plot("scan_map") draws it.
        """
        result = self.model.compute_scan_map(points)
        light = np.where(result.lit, np.where(result.vignetted, "cut", "all"), "none")
        return {
            "field_index": result.field_index,
            "wavelength_nm": result.wavelength_nm,
            "across": _scan_axis(result.across_name, result.across_deg),
            "up": _scan_axis(result.up_name, result.up_deg),
            "other_scanners": result.others,
            "strehl": [[_number(value) for value in row] for row in result.strehl],
            "strehl_bound": [[_number(value) for value in row] for row in result.strehl_bound],
            "rms_wavefront_waves": [[_number(value) for value in row] for row in result.rms_waves],
            "light": light.tolist(),
            "collimated": result.collimated,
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
        the Strehl ratio is worked out). Focus first (autofocus), unless each angle is judged at its
        own best focus, as with scanners by itself (set_ignore_field_curvature): notes then say how
        far those spread. With a
        collimated output (collimated is true; nothing to focus) each wavefront is compared
        with a plane wave. notes name a part whose edge cuts the light far from the pupil at
        some of the angles: the Strehl ratio leaves out the diffraction there. With scanners only
        the fast one is swung: scan_line says where the other stands (see get_scan_map).
        """
        result = self.model.compute_wavefront_vs_field(max_angle_deg, points)
        return {
            "field_index": result.field_index,
            "scan_line": result.scan_line,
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
