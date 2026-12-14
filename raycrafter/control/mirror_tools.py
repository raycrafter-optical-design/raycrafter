"""The agent tools for the scan mirror on the source plane, the light guide and the beam
profile.

``DesignTools`` (``raycrafter.control.tools``) inherits it. It is kept apart from that
module to keep it a manageable size.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING

from raycrafter.core.model import OpticalModel


class MirrorTools:
    """Setting the scan mirror, light guide and beam profile, for ``DesignTools`` to inherit."""

    model: OpticalModel

    if TYPE_CHECKING:  # provided by DesignTools

        def get_design(self) -> dict: ...

    def set_beam_profile(
        self, profile: str | None = None, fill_factor: float | None = None
    ) -> dict:
        """Make the beams "uniform" (the default) or "gaussian", and set how much a Gaussian
        beam fills the edge that cuts it; leave out what is not to change.

        A Gaussian beam is cut off at its edge: the beam's width, the stop while the fields
        fill it, or a scan mirror at rest. ``fill_factor`` is its 1/e^2 diameter over the
        edge's diameter, from 0.1 to 10: 1 (the default) cuts it at its 1/e^2 radius, letting
        86.5% of the light through; above 1 overfills the edge (more even, more lost), below 1
        underfills it. It has no effect on uniform light.

        Each ray then counts by its brightness in spot sizes, best focus and the shares of
        light on the detector, back aperture and through the system, and the MTF, PSF, Strehl
        ratio and wavefront error take it as the brightness across the pupil. Object points
        stay uniform, unless they are a light guide's (``set_light_guide``: its cone is the
        edge). The Airy radius is that of an evenly lit pupil. Switching a scan mirror on
        chooses "gaussian".
        """
        if profile is not None:
            self.model.set_beam_profile(profile)
        if fill_factor is not None:
            self.model.set_gaussian_fill_factor(fill_factor)
        return self.get_design()

    def set_scan_mirror(
        self,
        enabled: bool | None = None,
        minor_diameter_mm: float | None = None,
        thickness_mm: float | None = None,
        max_scan_angle_deg: float | None = None,
        angle_count: int | None = None,
        underfilled: bool | None = None,
        laser_diameter_mm: float | None = None,
    ) -> dict:
        """Put a scan mirror on the source plane, take it away, or change it.

        The mirror is overfilled by the laser, so its outline sets each beam. While it is
        ``enabled`` the fields are its scan: ``angle_count`` angles from
        -``max_scan_angle_deg`` to +``max_scan_angle_deg``, each at every wavelength of the
        scan. These are optical angles: a field's angle is twice the mirror's (mechanical)
        turn from rest, where it is at 45
        degrees to the laser, which arrives from below in the side view. Switching it on
        takes the minor diameter, angles and wavelengths from the fields unless given, and
        replaces them. Meanwhile ``set_field`` cannot set a diameter, angle or offset (a
        vergence applies to every beam), fields cannot be added or removed, and they cannot
        fill the stop. Switching it off leaves the beams as ordinary fields.

        The elliptical face is ``minor_diameter_mm`` across and the square root of 2 times
        that along its tilt, so a beam is round at rest. Along the scan it is the face's
        length times the cosine of 45 + angle / 2 degrees wide: narrower at positive angles.
        The mirror turns about an axis half its ``thickness_mm`` behind the face. Switching it
        on makes the beam profile Gaussian (see ``set_beam_profile``). What is left out is
        kept. The ZMX export leaves the mirror out (and says so).

        With ``underfilled`` true the laser is narrower than the face: a beam
        ``laser_diameter_mm`` across, round across itself at every angle (the scan's beams
        have that diameter). The turned face clips it only where it is too small. The
        default, false, is the overfilled mirror above.
        """
        self.model.set_scan_mirror(
            enabled,
            minor_diameter_mm=minor_diameter_mm,
            thickness_mm=thickness_mm,
            max_scan_angle_deg=max_scan_angle_deg,
            angle_count=angle_count,
            underfilled=underfilled,
            laser_diameter_mm=laser_diameter_mm,
        )
        return self.get_design()

    def set_light_guide(
        self,
        enabled: bool = True,
        diameter_mm: float | None = None,
        numerical_aperture: float | None = None,
        rays: str | None = None,
    ) -> dict:
        """Put the end of a light guide (an optical fibre, a fibre bundle, a liquid light
        guide) on the source plane, change it, or take it away (``enabled`` false).

        Its core is a disc ``diameter_mm`` across, centred on the axis, and every point of it
        sends out a cone of NA ``numerical_aperture`` (n sin(theta) in the medium there):
        Gaussian across the cone by default, its edge at the fill factor times the 1/e^2
        radius, or uniform (``set_beam_profile``). While it is on, the fields are object points
        at the core's centre and on its rim above and below the axis, at every wavelength;
        their heights and NA cannot be set on their own, and points cannot be added or removed
        (``set_field_wavelengths`` adds wavelengths). Switching it on makes the fields object
        points (moving the source plane in front of the first lens if needed) and the profile
        Gaussian; switching it off puts back the fields it stood in for. The light
        delivered (``get_light_delivered``) then samples the core and the guide's cone. What is
        left out is kept (a new guide: 0.2 mm, NA 0.22, ``rays`` "points").

        ``rays`` is what is drawn, not the light delivered: "points" (a cone from each of three
        points of the core) or "directions" (three beams, each from across the whole core: one
        straight ahead, two at the cone's edge, up and down). Rays of one beam run parallel, so
        a lens focuses each beam to a point: in Koehler illumination they show where the field
        diaphragm is imaged, the other set of conjugate planes.
        """
        if enabled:
            self.model.set_light_guide(diameter_mm, numerical_aperture, rays)
        else:
            self.model.clear_light_guide()
        return self.get_design()


def light_guide_properties(model: OpticalModel) -> dict | None:
    """The light guide as ``get_design`` gives it (None for none): its core and NA, not the
    fields it keeps aside."""
    guide = model.state.light_guide
    if guide is None:
        return None
    return {
        "diameter_mm": guide.diameter_mm,
        "numerical_aperture": guide.numerical_aperture,
        "rays": str(guide.rays),
    }


def mirror_properties(model: OpticalModel) -> dict:
    """The scan mirror as ``get_design`` gives it."""
    return asdict(model.state.scan_mirror)
