"""The agent tool for the scan mirror on the source plane.

``DesignTools`` (``raycrafter.mcp_server.tools``) inherits it. It is kept apart from that
module to keep it a manageable size.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING

from raycrafter.core.model import OpticalModel


class MirrorTools:
    """Setting the scan mirror, for ``DesignTools`` to inherit."""

    model: OpticalModel

    if TYPE_CHECKING:  # provided by DesignTools

        def get_design(self) -> dict: ...

    def set_scan_mirror(
        self,
        enabled: bool | None = None,
        minor_diameter_mm: float | None = None,
        thickness_mm: float | None = None,
        max_scan_angle_deg: float | None = None,
        angle_count: int | None = None,
    ) -> dict:
        """Put a scan mirror on the source plane, take it away, or change it.

        The mirror is overfilled by the laser, so its outline sets each beam. While it is
        ``enabled`` the fields are its scan: ``angle_count`` angles from
        -``max_scan_angle_deg`` to +``max_scan_angle_deg``, each at every wavelength of the
        scan. A field's angle is twice the mirror's turn from rest, where it is at 45
        degrees to the laser, which arrives from below in the side view. Switching it on
        takes the minor diameter, angles and wavelengths from the fields unless given, and
        replaces them. Meanwhile ``set_field`` cannot set a diameter, angle or offset (a
        vergence applies to every beam), fields cannot be added or removed, and they cannot
        fill the stop. Switching it off leaves the beams as ordinary fields.

        The elliptical face is ``minor_diameter_mm`` across and the square root of 2 times
        that along its tilt, so a beam is round at rest. Along the scan it is the face's
        length times the cosine of 45 + angle / 2 degrees wide: narrower at positive angles.
        The mirror turns about an axis half its ``thickness_mm`` behind the face. The beam is
        taken as uniform. What is left out is kept. The MTF and ZMX export ignore the mirror.
        """
        self.model.set_scan_mirror(
            enabled,
            minor_diameter_mm=minor_diameter_mm,
            thickness_mm=thickness_mm,
            max_scan_angle_deg=max_scan_angle_deg,
            angle_count=angle_count,
        )
        return self.get_design()


def mirror_properties(model: OpticalModel) -> dict:
    """The scan mirror as ``get_design`` gives it."""
    return asdict(model.state.scan_mirror)
