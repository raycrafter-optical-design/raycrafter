"""The agent tool for the light leaving the system: how well collimated it is.

``DesignTools`` (``raycrafter.control.tools``) inherits it. It is kept apart from that
module to keep it a manageable size.
"""

from __future__ import annotations

import numpy as np

from raycrafter.core.model import OpticalModel


class CollimationTools:
    """The collimation readouts, for ``DesignTools`` to inherit."""

    model: OpticalModel

    def get_collimation(self) -> dict:
        """The light leaving the last lens, for the selected field: for beam expanders,
        reducers and other designs with a collimated output, where spots say little.

        divergence_urad is the RMS angle of the rays to their mean direction, beside
        diffraction_angle_urad (1.22 wavelength / width of all the light); is_collimated means
        below 1000 urad. diameter_ratio is output over input beam diameter, and
        angular_magnification how far the output turns per turn of the input beam. null
        where a value does not apply. With a cylindrical lens the beam differs between the x-z
        and y-z sections: ``sections`` gives each one's output and input width, their ratio and
        its angular magnification, and the single diameter and magnification are null.

        Widths are of the light that gets through, in front as behind. A Gaussian beam's are its
        1/e^2 diameters, or go to the hard edge where it is cut closer in; width_is says which:
        "edge" (uniform light), "1/e^2", "1/e^2, partly cut" or "cut edge".
        """
        result = self.model.compute_collimation()
        numbers = {
            name: getattr(result, name)
            for name in (
                "divergence_urad",
                "diffraction_angle_urad",
                "output_diameter_mm",
                "input_diameter_mm",
                "diameter_ratio",
                "angular_magnification",
            )
        }
        return {
            "field_index": result.field_index,
            "is_collimated": bool(result.is_collimated),
            **{
                name: round(float(value), 4) if np.isfinite(value) else None
                for name, value in numbers.items()
            },
            "width_is": result.width_is or None,
            **_sections(result),
            "note": result.unavailable_reason,
        }


def _sections(result) -> dict:
    """A cylindrical design's beam in each section (#365); nothing for any other."""
    if result.x_section is None or result.y_section is None:
        return {}

    def rounded(value: float) -> float | None:
        return round(float(value), 4) if np.isfinite(value) else None

    return {
        "sections": {
            name: {
                "output_width_mm": rounded(section.output_width_mm),
                "input_width_mm": rounded(section.input_width_mm),
                "width_ratio": rounded(section.width_ratio),
                "angular_magnification": rounded(section.angular_magnification),
            }
            for name, section in (("x", result.x_section), ("y", result.y_section))
        }
    }
