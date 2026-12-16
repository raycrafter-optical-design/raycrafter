"""The agent tools for cylindrical lenses turned about the axis (#365).

``DesignTools`` (``raycrafter.control.tools``) inherits these. They are kept apart from that
module to keep it a manageable size. A cylindrical lens is made with ``make_singlet_part``
(``cylinder=True``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from raycrafter.control.analysis_tools import json_number
from raycrafter.core.analysis import FNumberResult, SystemSummary
from raycrafter.core.cylinders import power_angle_deg
from raycrafter.core.model import OpticalModel
from raycrafter.core.state import PlacedLens


def cylinder_properties(lens: PlacedLens) -> dict:
    """A lens's shape about the axis, for ``get_design``: whether it is cylindrical, the
    direction of its power (degrees from +x towards +y; null if it is not), how far it is
    turned and its rectangle ([width, height] in mm, or null)."""
    return {
        "is_cylindrical": lens.is_cylindrical,
        "power_angle_deg": power_angle_deg(lens) if lens.is_cylindrical else None,
        "rotation_deg": lens.rotation_deg,
        "rectangle_mm": None if lens.rectangle_mm is None else list(lens.rectangle_mm),
    }


def _section(summary: SystemSummary, f_number: FNumberResult | None) -> dict:
    """One section's focal lengths (null where infinite), magnification (null for an object
    at infinity) and f-number (null where it has none)."""
    return {
        "effective_focal_length_mm": json_number(summary.effective_focal_length),
        "back_focal_length_mm": json_number(summary.back_focal_length),
        "magnification": None
        if summary.magnification is None
        else json_number(summary.magnification),
        "f_number": None if f_number is None else json_number(f_number.f_number),
    }


class CylinderTools:
    """Turning cylindrical lenses and their two sections, for ``DesignTools`` to inherit."""

    model: OpticalModel

    if TYPE_CHECKING:  # provided by DesignTools

        def get_design(self) -> dict: ...

        def _element_index(self, element: int | str) -> int: ...

    def set_lens_rotation(self, element: int | str, rotation_deg: float) -> dict:
        """Turn a cylindrical or rectangular lens about the optical axis by 0 or 90 degrees.

        ``rotation_deg`` is 0 or 90 (from +x towards +y; any other angle is refused). A
        cylinder made by ``make_singlet_part`` has its power in y when it is not turned: 0
        shows its curve in the side view (the y-z section), 90 puts its power along x.
        ``get_design`` gives each lens's ``power_angle_deg`` (90 along y, 0 along x). Refused
        for a round lens of revolution.
        """
        self.model.set_lens_rotation(self._element_index(element), float(rotation_deg))
        return self.get_design()

    def _section_summary(self) -> dict:
        """For ``get_summary`` of a design with a cylindrical lens: the first-order properties
        and f-numbers of its y-z section (the single numbers given) and of its x-z section."""
        sections = self.model.compute_section_summaries()
        if sections is None:
            return {}
        return {
            "sections": {
                "y": _section(sections.y, sections.y_f_number),
                "x": _section(sections.x, sections.x_f_number),
                "differ": sections.differ,
            }
        }
