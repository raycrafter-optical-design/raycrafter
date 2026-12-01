"""The agent tools for the wavefront: the point spread function's numbers, and the Strehl
ratio and wavefront error across the field.

``DesignTools`` (``raycrafter.control.tools``) inherits them. They are kept apart from that
module to keep it a manageable size.
"""

from __future__ import annotations

import numpy as np

from raycrafter.control.analysis_tools import orientation_key
from raycrafter.core import wavefront
from raycrafter.core.model import OpticalModel


def _number(value: float, digits: int = 4) -> float | None:
    """A number rounded for an agent to read; None where there is none."""
    return round(float(value), digits) if np.isfinite(value) else None


class WavefrontTools:
    """PSF, Strehl and wavefront error, for ``DesignTools`` to inherit."""

    model: OpticalModel

    def get_psf(self) -> dict:
        """The point spread function of the selected field on the image plane, in numbers.

        strehl is the peak over that of a perfect wavefront (0.8 or more is diffraction
        limited; null where the aberrations are too large to compute it), rms_wavefront_waves
        the wavefront error with mean and tilt removed, and peak_um where the peak is from
        the chief ray. See get_plot("psf") for the picture. note says why there is none.
        """
        result = self.model.compute_psf()
        return {
            "field_index": result.field_index,
            "wavelength_nm": result.wavelength_nm,
            "strehl": _number(result.strehl),
            "rms_wavefront_waves": _number(result.rms_wavefront_waves),
            "airy_radius_um": _number(result.airy_radius_um),
            "peak_um": [_number(value, 3) for value in result.peak_um],
            "fraction_through": _number(result.fraction_through),
            **orientation_key(self.model.state),
            "notes": result.notes,
            "note": result.unavailable_reason,
        }

    def get_wavefront_vs_field(
        self,
        max_angle_deg: float | None = None,
        points: int = wavefront.WAVEFRONT_POINTS,
    ) -> dict:
        """Strehl ratio and RMS wavefront error (waves) against field angle, for each
        wavelength.

        The selected field is swung from 0 to max_angle_deg (as for get_footprint). A Strehl
        ratio of 0.8 or more is diffraction limited. Focus first (autofocus). With a
        collimated output (collimated is true; nothing to focus) each wavefront is compared
        with a plane wave.
        """
        result = self.model.compute_wavefront_vs_field(max_angle_deg, points)
        return {
            "field_index": result.field_index,
            "angle_deg": [_number(angle) for angle in result.angles_deg],
            "curves": [
                {
                    "wavelength_nm": wavelength,
                    "strehl": [_number(value) for value in strehl],
                    "rms_wavefront_waves": [_number(value) for value in rms],
                    "vignetted_angles_deg": [_number(a) for a in result.angles_deg[cut]],
                }
                for wavelength, strehl, rms, cut in zip(
                    result.wavelengths_nm, result.strehl, result.rms_waves, result.vignetted
                )
            ],
            "collimated": result.collimated,
            "notes": result.notes,
            "note": result.unavailable_reason,
        }
