"""The agent tools for the light guide and the beam profile.

``DesignTools`` (``raycrafter.control.tools``) inherits it. It is kept apart from that
module to keep it a manageable size.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from raycrafter.core.model import OpticalModel


class MirrorTools:
    """Setting the light guide and beam profile, for ``DesignTools`` to inherit."""

    model: OpticalModel

    if TYPE_CHECKING:  # provided by DesignTools

        def get_design(self) -> dict: ...

    def set_beam_profile(
        self, profile: str | None = None, fill_factor: float | None = None
    ) -> dict:
        """Make the beams "uniform" (the default) or "gaussian", and set how much a Gaussian
        beam fills the edge that cuts it; leave out what is not to change.

        A Gaussian beam is cut off at its edge: the beam's width, the stop while the fields
        fill it. ``fill_factor`` is its 1/e^2 diameter over the
        edge's diameter, from 0.1 to 10: 1 (the default) cuts it at its 1/e^2 radius, letting
        86.5% of the light through; above 1 overfills the edge (more even, more lost), below 1
        underfills it. It has no effect on uniform light, nor on a beam on a scanner (unless
        the fields fill the stop): that beam's diameter is its 1/e^2 diameter.

        Each ray then counts by its brightness in spot sizes, best focus and the shares of
        light on the detector, back aperture and through the system, and the MTF, PSF, Strehl
        ratio and wavefront error take it as the brightness across the pupil. Object points
        stay uniform, unless they are a light guide's (``set_light_guide``: its cone is the
        edge). The Airy radius shown is then the equivalent one (see get_summary).
        """
        self.model.set_profile_and_fill_factor(profile, fill_factor)  # both or neither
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
