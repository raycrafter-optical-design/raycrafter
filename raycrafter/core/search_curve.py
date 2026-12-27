"""The Strehl ratio of a found design against the angle, for the figure beside it (#593).

A search measures its designs in the middle of the image, half way and at the edge; what lies
between is only worked out for a design that is looked at, as it takes seconds.
``strehl_by_angle`` does that, with the sweep behind the bench's own plot of the wavefront against
the field, so that the two agree, and ``finer`` puts it between what the report knew. No Qt.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from raycrafter.core.design_summary import compute_design_summary
from raycrafter.core.fields import swung_to_angle
from raycrafter.core.search_report import Curve, CurvePoint
from raycrafter.core.state import OpticalState
from raycrafter.core.wavefront_results import compute_wavefront_vs_field

ANGLES = 13  # from the axis to the largest angle: every fourth part of it is among them
ROWS_APART = 3  # of the table under the figure: five rows
SAME_SHARE = 1e-3  # of the largest angle: as near as this it is the same one


def strehl_by_angle(state: OpticalState, largest_deg: float) -> list[CurvePoint]:
    """The design at ``ANGLES`` angles, its worst wavelength; where in the image that is, for the
    rows of the table.

    Raises
    ------
    ValueError
        If the bench has no such curve, with the reason.
    """
    swept = compute_wavefront_vs_field(state, largest_deg, ANGLES)
    if swept.unavailable_reason:
        raise ValueError(swept.unavailable_reason)
    # Where it is too blurred to work out, the most it can be says as much (as in the search)
    strehl = np.where(np.isfinite(swept.strehl), swept.strehl, swept.strehl_bound)
    angles = [float(angle) for angle in swept.angles_deg]
    places = image_places_mm(state, angles[::ROWS_APART])
    points = []
    for number, angle in enumerate(angles):
        worst = float(np.min(strehl[:, number]))
        place = places[number // ROWS_APART] if number % ROWS_APART == 0 else None
        points.append(CurvePoint(angle, worst if math.isfinite(worst) else None, place_mm=place))
    return points


def image_places_mm(state: OpticalState, angles_deg: Sequence[float]) -> list[float | None]:
    """How far from the middle of the image the chief ray of each angle lands, at the middle
    wavelength."""
    wavelengths = sorted({light.wavelength_nm for light in state.fields})
    middle_nm = wavelengths[len(wavelengths) // 2]
    light = replace(state.selected_field, wavelength_nm=middle_nm)
    lights = [swung_to_angle(state, light, angle) for angle in angles_deg]
    summary = compute_design_summary(replace(state, fields=lights, selected_field_index=0))
    places = [math.hypot(*chief) for chief in summary.chief_ray_image_mm]
    return [place if math.isfinite(place) else None for place in places]


def finer(known: Curve, points: Sequence[CurvePoint]) -> Curve:
    """The curve with these points too. Where the report knew the design, its figure stays: it is
    the one in the list, which the analysis of a single field gave."""
    near = SAME_SHARE * max(abs(known.points[-1].at), 1e-9)

    def joined(point: CurvePoint) -> CurvePoint:
        for each in known.points:
            if abs(each.at - point.at) <= near:
                design = point.design if each.design is None else each.design
                return replace(
                    each, design=design, place_mm=point.place_mm if known.has_places else None
                )
        return point if known.has_places else replace(point, place_mm=None)

    return replace(known, points=tuple(map(joined, points)), can_be_finer=False)
