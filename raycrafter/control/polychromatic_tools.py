"""The agent tools for light of several wavelengths together: the combined spot, the
polychromatic MTF and the focus shift against wavelength.

``DesignTools`` (``raycrafter.control.tools``) inherits them. They are kept apart from that
module to keep it a manageable size.
"""

from __future__ import annotations

import numpy as np

from raycrafter.control.analysis_tools import orientation_key
from raycrafter.core import polychromatic
from raycrafter.core.beam_profile import airy_name
from raycrafter.core.model import OpticalModel
from raycrafter.core.mtf_points import points_to_send

MTF_VALUES = 11  # frequencies reported, from 0 to the cutoff


def _number(value: float, digits: int = 4) -> float | None:
    """A number rounded for an agent to read; None where there is none."""
    return round(float(value), digits) if np.isfinite(value) else None


class PolychromaticTools:
    """Analyses at all wavelengths, for ``DesignTools`` to inherit."""

    model: OpticalModel

    def get_polychromatic_spot(self) -> dict:
        """The selected field's spot on the image plane at every wavelength of the design,
        together, each wavelength with the same power.

        rms_radius_um is that of all rays about their common centroid, lateral_colour_um the
        furthest apart two wavelengths' centroids are. See get_plot("colour_spot"). note says
        why there is nothing to give.
        """
        result = self.model.compute_polychromatic_spot()
        return {
            "field_index": result.field_index,
            "rms_radius_um": _number(result.rms_radius_um),
            "lateral_colour_um": _number(result.lateral_colour_um),
            "airy_radius_name": airy_name(result.airy_note),
            "airy_radius_um": _number(result.airy_radius_um),
            "wavelengths": [
                {
                    "wavelength_nm": each.wavelength_nm,
                    "rms_radius_um": _number(each.rms_radius_um),
                    "centroid_um": [_number(value, 3) for value in each.centroid_um],
                }
                for each in result.wavelengths
            ],
            **orientation_key(self.model.state),
            "notes": result.notes,
            "note": result.unavailable_reason,
        }

    def get_polychromatic_mtf(self, geometric: bool = False) -> dict:
        """The selected field's MTF for all the design's wavelengths together, each with the
        same power, at a few frequencies from 0 to the cutoff (for a large spot, to where the
        curves have faded), closer together where the curves bend, with the diffraction limit.

        geometric is as for get_mtf. See get_plot("colour_mtf"). note says why there is none.
        """
        result = self.model.compute_polychromatic_mtf(geometric=geometric)
        names = ("tangential", "sagittal", "limit_tangential", "limit_sagittal")
        picked = points_to_send(
            result.frequency, [getattr(result, name) for name in names], MTF_VALUES
        )
        curves = {
            name: [_number(value) for value in getattr(result, name)[picked]] for name in names
        }
        return {
            "field_index": result.field_index,
            "wavelengths_nm": result.wavelengths_nm,
            "frequency_cycles_per_mm": [_number(value) for value in result.frequency[picked]],
            **curves,
            "geometric": result.geometric,
            "notes": result.notes,
            "note": result.unavailable_reason,
        }

    def get_focal_shift(self, points: int = polychromatic.FOCAL_SHIFT_POINTS) -> dict:
        """Best focus of the selected field against wavelength, in mm from the image plane
        (positive beyond it), from the design's shortest wavelength to its longest.

        spread_mm is how far apart the design's own wavelengths focus. See
        get_plot("focal_shift"). note says why there is nothing to give.
        """
        result = self.model.compute_focal_shift(points=points)
        return {
            "field_index": result.field_index,
            "wavelength_nm": [_number(value, 2) for value in result.wavelengths_nm],
            "focus_from_image_plane_mm": [_number(value) for value in result.shift_mm],
            "design_wavelengths_nm": result.design_wavelengths_nm,
            "design_focus_mm": [_number(value) for value in result.design_shift_mm],
            "spread_mm": _number(result.spread_mm),
            "notes": result.notes,
            "note": result.unavailable_reason,
        }
