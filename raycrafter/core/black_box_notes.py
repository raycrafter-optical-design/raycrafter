"""What a black box on the bench cannot answer for: rays outside the beam it was fitted to (#266).

A black box is known only for the rays its surrogate was fitted to (``black_box.Domain``: a
beam of a given radius on its input plane, up to a given angle). A ray outside that leaves the
box as NaN, and so is not counted as reaching the image (``field_launch.transmitted``); a box
turned round stops it and marks it (``BlackBoxInteraction.outside_fit``). That loss is not the
lens's doing, so it must never pass for vignetting: ``black_box_warnings`` says, for each field
that has such rays, how many of its rays they are.
"""

from __future__ import annotations

import numpy as np

from raycrafter.core.black_box_paraxial import is_black_box
from raycrafter.core.field_launch import (
    pupil_points,
)
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.plot_geometry import field_name
from raycrafter.core.ray_launch import (
    launch_rays,
    trace_rays,
)
from raycrafter.core.state import OpticalState

RINGS = 6  # of the hexapolar pattern each field is checked with (127 rays)


def black_box_warnings(state: OpticalState) -> list[str]:
    """A sentence for each field some of whose rays fall outside a black box's fit.

    Empty for a bench without a black box, or one it cannot build (the build's own error
    says why elsewhere).
    """
    boxes = [lens for lens in state.lenses if lens.is_black_box]
    if not boxes:
        return []
    try:
        optic = build_optic(state)
    except ValueError:
        return []
    box_surfaces = [
        index for index, surface in enumerate(optic.surfaces.surfaces) if is_black_box(surface)
    ]
    pupil_x, pupil_y = pupil_points("hexapolar", RINGS)
    warnings = []
    for number, light in enumerate(state.fields):
        trace_rays(optic, launch_rays(state, light, optic, pupil_x, pupil_y))
        for box, index in zip(boxes, box_surfaces, strict=True):
            arriving = np.isfinite(np.asarray(optic.surfaces.y[index - 1], dtype=float))
            arriving &= np.asarray(optic.surfaces.intensity[index - 1], dtype=float) > 0
            # The box records where rays arrive (``BlackBoxSurface``); one outside its fit
            # leaves it as NaN, so its direction there is NaN.
            lost = arriving & ~np.isfinite(np.asarray(optic.surfaces.L[index], dtype=float))
            # A box turned round stops them instead, and marks them (``outside_fit``)
            outside_fit = optic.surfaces.surfaces[index].interaction_model.outside_fit
            if outside_fit is not None and len(outside_fit) == len(lost):
                lost |= arriving & outside_fit
            if lost.any():
                share = 100.0 * lost.sum() / arriving.sum()
                warnings.append(
                    f"{field_name(number)}: {share:.0f} % of its rays fall outside the beam "
                    f"{box.name} was fitted to, and are not traced on"
                )
    return warnings
