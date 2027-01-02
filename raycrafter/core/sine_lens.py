"""An ideal lens that obeys Abbe's sine condition, as a microscope objective does (#593).

An ideal thin lens sends the ray that arrives parallel to the axis at height h towards its focus
at the angle whose TANGENT is h / f. A microscope objective is corrected so that the SINE is h / f.
For a slow lens the two are the same. For a fast one they are not, and it matters to the light's
errors: a ray that arrives with a slope error e lands f e beside the focus either way, but its
wavefront error grows with h as that times the change of the sine of its angle, so behind the thin
lens each step of the wavefront error is cos^3 of what it was in front. A beam 20 mm wide with a
Strehl ratio of 0.81 has 0.89 behind a thin lens of 15 mm, and 0.81 behind this one and behind a
slow thin lens.

**The map.** In optical direction cosines p = n (L, M), a ray that crosses the lens at P goes
through the point Y = f p of the focal plane, n' f behind, with p' = (Y - P) / f there: the sine
condition, for the axis and for tilted light alike. The path of such a map follows from it
(Malus: along any wavefront, what arrives at Y changes by p' . dY): Y^2 / (2 f) - Y . P / f, beside
that of the axis. So a plane wave, tilted or not, gives a perfect point, and the wavefront error of
any other is what it was in front of the lens. The rays leave from the sphere of radius n' f about
the focus, at the height at which they came.

A tilted beam lands at f sin(angle), a thin lens's at f tan(angle): 0.1 % apart at 2.5 degrees.
Paraxially it is the thin lens. It is right for light that arrives (nearly) parallel; no lens obeys
the sine condition for an object at every distance. A ray further from the axis than its angle
allows (a sine of 1) is stopped.

The datasheet objective (``raycrafter.core.objective``) obeys the same condition for light that comes
from the sample, and turned round it is this lens with an NA and a back aperture
(``objective_optiland.ObjectiveToSample``).

**Both ways** (``FourierLens``, #605): an ideal lens for light that meets it from either side and at any
vergence, as in a relay, or in front of a mirror that sends the light back. Heights are taken in its
front focal plane, n f in front of it, as those of a microscope objective are in its back aperture:
a ray that crosses it at X with cosines p crosses the back focal plane at ``Y = f p`` with
``p' = -X / f``. The path from plane to plane is then ``-X . Y / f`` beside the axis's, whichever way the
light goes. Two such lenses f1 + f2 apart make a relay with no errors for any light, which an ideal
thin lens (tangents) and the lens above (heights at the lens) do not. On the axis, for parallel light,
it is the lens above.

It has no Qt code.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from optiland.interactions.thin_lens_interaction_model import ThinLensInteractionModel


class SineThinLens(ThinLensInteractionModel):
    """Optiland's thin lens, with real rays that obey the sine condition (module docstring)."""

    def interact_real_rays(self, rays: Any) -> Any:
        """Bend each ray, and add its path beside that of the axis."""
        return self.send_to_focus(rays, np.asarray(self.material_post.n(rays.w), dtype=float))

    def send_to_focus(self, rays: Any, after: np.ndarray) -> Any:
        """The same into a medium of index ``after``."""
        focal_mm = float(np.ravel(np.asarray(self.f, dtype=float))[0])
        before = np.asarray(self.material_pre.n(rays.w), dtype=float)
        x, y = np.array(rays.x, dtype=float), np.array(rays.y, dtype=float)
        at_x = focal_mm * before * np.asarray(rays.L, dtype=float)  # in the focal plane
        at_y = focal_mm * before * np.asarray(rays.M, dtype=float)
        cos_x, cos_y = (at_x - x) / (after * focal_mm), (at_y - y) / (after * focal_mm)
        cos_z_squared = 1.0 - cos_x**2 - cos_y**2
        too_steep = ~(cos_z_squared > 0.0)
        cos_z = np.sqrt(np.where(too_steep, 1.0, cos_z_squared))
        rays.L = np.where(too_steep, 0.0, cos_x)
        rays.M = np.where(too_steep, 0.0, cos_y)
        rays.N = cos_z
        rays.i = np.where(too_steep, 0.0, rays.i)
        rays.z = np.asarray(rays.z, dtype=float) + after * focal_mm * (1.0 - cos_z)
        rays.opd = rays.opd + (
            (at_x**2 + at_y**2) / (2.0 * focal_mm) - (at_x * x + at_y * y) / focal_mm
        )
        return rays


class FourierLens(ThinLensInteractionModel):
    """An ideal lens that obeys the sine condition from both sides (module docstring)."""

    def interact_real_rays(self, rays: Any) -> Any:
        """Take each ray from the front focal plane to the back one, and back to the lens."""
        focal_mm = float(np.ravel(np.asarray(self.f, dtype=float))[0])
        before = np.asarray(self.material_pre.n(rays.w), dtype=float)
        after = np.asarray(self.material_post.n(rays.w), dtype=float)
        cos_x, cos_y, cos_z = (np.array(getattr(rays, name), dtype=float) for name in "LMN")
        from_front_mm = before * focal_mm / cos_z  # along the ray, from the front focal plane
        front_x = np.asarray(rays.x, dtype=float) - from_front_mm * cos_x
        front_y = np.asarray(rays.y, dtype=float) - from_front_mm * cos_y
        back_x, back_y = focal_mm * before * cos_x, focal_mm * before * cos_y
        out_x, out_y = -front_x / (after * focal_mm), -front_y / (after * focal_mm)
        cos_z_squared = 1.0 - out_x**2 - out_y**2
        too_steep = ~(cos_z_squared > 0.0)
        out_z = np.sqrt(np.where(too_steep, 1.0, cos_z_squared))
        to_back_mm = after * focal_mm / out_z  # along the ray, on to the back focal plane
        rays.x, rays.y = back_x - to_back_mm * out_x, back_y - to_back_mm * out_y
        rays.L, rays.M, rays.N = (
            np.where(too_steep, 0.0, out_x),
            np.where(too_steep, 0.0, out_y),
            out_z,
        )
        rays.i = np.where(too_steep, 0.0, rays.i)
        rays.opd = (
            rays.opd
            + before * (before * focal_mm - from_front_mm)
            + after * (after * focal_mm - to_back_mm)
            - (front_x * back_x + front_y * back_y) / focal_mm
        )
        return rays


def give_sine_condition(surface: Any, focal_length_mm: float, both_ways: bool = False) -> None:
    """Make the Optiland paraxial surface of an ideal lens (built by ``optic_builder``) obey the
    sine condition; ``both_ways``: a ``FourierLens``."""
    plain = surface.interaction_model
    model = FourierLens if both_ways else SineThinLens
    surface.interaction_model = model(
        surface, focal_length_mm, plain.is_reflective, plain.coating, plain.bsdf
    )
