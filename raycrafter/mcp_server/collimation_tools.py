"""The agent tool for the light leaving the system: how well collimated it is.

``DesignTools`` (``raycrafter.mcp_server.tools``) inherits it. It is kept apart from that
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
        diffraction_angle_urad (1.22 wavelength / output diameter); is_collimated means
        below 1000 urad. diameter_ratio is output over input beam diameter, and
        angular_magnification how far the output turns per turn of the input beam. null
        where a value does not apply.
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
            "note": result.unavailable_reason,
        }
