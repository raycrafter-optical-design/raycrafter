"""How a point inside a tissue phantom looks from the first lens, and the lens from the point.

The unscattered rays of a phantom's emitter (``emitter_points``) start inside the tissue
(``ObjectPoint.in_tissue``) and are refracted at its top and at every window between it and the
first lens (a coverslip, a filter). These are flat layers (``layers_to_lens``), so what each does
to a ray follows from n sin(angle), which is the same in all of them. This module says:

- how far away the lens looks from the point, near the axis (``lens_from_tissue_mm``): where the
  rays of a point are aimed;
- where the point looks to be from the lens (``best_focus_z_mm``): the plane, in the medium the
  lens is in, where its rays, carried back, make the smallest RMS spot. A wide cone comes from less
  deep than a narrow one. It is the focus that autofocus finds: with this plane on the front focal
  point of an objective, the smallest spot is on the rear focal point of the tube lens.

It has no Qt code and does not use Optiland, except for the indices of glasses.
"""

from __future__ import annotations

import numpy as np

from raycrafter.core.media import medium_index
from raycrafter.core.state import ObjectPoint, OpticalState, PlacedLens

CONE_RINGS = 200  # rays from the axis to the edge of the cone, each for an equal area of it


def layers_to_lens(state: OpticalState, wavelength_nm: float) -> list[tuple[float, float]]:
    """(thickness in mm, index) of each flat layer from the source plane to the first lens that is
    not a window, the last being the medium that lens is in; empty with no such lens."""
    lens = state.first_lens_behind_windows()
    if lens is None:
        return []
    layers = []
    medium, position_mm = state.medium_at_source(), state.source_z
    for index, element in enumerate(state.elements):
        if state.is_in_front_of_source(element) and element is not lens:
            continue
        layers.append((element.z - position_mm, medium_index(medium, wavelength_nm)))
        if element is lens:
            break
        if isinstance(element, PlacedLens) and element.window is not None:
            layers += [
                (face.thickness_after, medium_index(face.material_after, wavelength_nm))
                for face in element.surfaces[:-1]
            ]
        medium, position_mm = state.medium_behind(index), element.back_z
    return layers


def lens_from_tissue_mm(state: OpticalState, point: ObjectPoint) -> float | None:
    """How far in front of a point in a tissue phantom the first lens looks to be, near the axis,
    from inside the tissue (mm); None if there is no lens, or the point is not in front of it."""
    layers = layers_to_lens(state, point.wavelength_nm)
    if point.in_tissue is None or not layers:
        return None
    reduced_mm = sum(thickness_mm / index for thickness_mm, index in layers)
    distance_mm = point.in_tissue.depth_mm + reduced_mm * point.in_tissue.index
    return distance_mm if distance_mm > 0.0 else None


def best_focus_z_mm(state: OpticalState, point: ObjectPoint, numerical_aperture: float) -> float:
    """The z (mm) in front of the first lens where an axial point in a tissue phantom, with a cone
    of this NA, looks to be (module docstring). The source plane's, with no lens to look from."""
    layers = layers_to_lens(state, point.wavelength_nm)
    lens, tissue = state.first_lens_behind_windows(), point.in_tissue
    if lens is None or tissue is None or not layers:
        return state.source_z
    share = np.sqrt((np.arange(CONE_RINGS) + 0.5) / CONE_RINGS)
    # The rays are even in the sine about the axis, else in the tangent (``field_launch``).
    edge_sine = numerical_aperture / tissue.index
    if tissue.cone_about_axis:
        invariant = numerical_aperture * share
    else:
        tangent = share * edge_sine / np.sqrt(1.0 - edge_sine**2)
        invariant = tissue.index * tangent / np.sqrt(1.0 + tangent**2)

    def slope_in(index: float) -> np.ndarray:
        sine = invariant / index
        with np.errstate(invalid="ignore", divide="ignore"):
            return sine / np.sqrt(1.0 - sine**2)

    heights = tissue.depth_mm * slope_in(tissue.index)
    for thickness_mm, index in layers:
        heights = heights + thickness_mm * slope_in(index)
    slopes = slope_in(layers[-1][1])
    through = np.isfinite(heights) & np.isfinite(slopes)
    if not through.any() or not np.any(slopes[through]):
        return state.source_z
    return float(lens.z - heights[through] @ slopes[through] / (slopes[through] @ slopes[through]))
