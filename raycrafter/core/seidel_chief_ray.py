"""The chief ray of the Seidel coefficients: the bench's own, not Optiland's (#388, #503).

Optiland works out the Seidel terms (``raycrafter.core.seidel``) for a chief ray through the centre
of its stop: a filled stop, else the front of the first lens. The bench launches a chief ray of its
own (``field_launch``), which often crosses the axis elsewhere. ``ChiefRayShift`` takes the terms
from the one to the other.

Any paraxial ray is a sum of the marginal and chief rays, so the bench's chief ray is
``field_scale * (chief + shift * marginal)`` with the same two numbers at every surface, and every
Seidel term is a polynomial in the chief ray. The terms therefore follow by the stop-shift formulas
(Welford, "Aberrations of Optical Systems", ch. 8): with Q = ``shift`` and no change of field,

- S2 + Q S1, S3 + 2 Q S2 + Q^2 S1, S5 + Q (3 S3 + S4) + 3 Q^2 S2 + Q^3 S1 and CT + Q CL;
- S1, S4 and CL do not change.

Where the bench's chief ray crosses the axis (``chief_ray_crossing``):

- a filled stop: at its centre, as Optiland's does, so nothing changes;
- a beam: where the design's largest field crosses it in front of the first lens, which its offset
  and angle at the source plane give together: offset / tan(angle) in front of that plane. A beam
  with no offset crosses in the source plane itself, and one with a pivot (#224) there, as its
  offset is set to do so. That field is then described exactly, as every round lens sees only its
  height and slope;
- an object point: at the centre of the first lens (or curved mirror), which it is aimed at. A point
  in a tissue phantom is aimed at the first lens behind any window; where its cone is about the
  axis (``PointInTissue.cone_about_axis``) its chief ray is parallel to the axis and crosses nowhere;
- a scanning mirror in front of the lenses: at the mirror.

A beam that converges or diverges in front of the lenses (#539) is described at the first lens, and
its chief ray keeps the field's angle there: ``chief + shift * marginal`` has the marginal ray's slope
added, which ``field_scale`` takes back out (so S4 changes with it). Where the beam passes a focus
before the lens, the marginal ray is below the axis at the crossing, the entrance pupil
(``pupil_below_axis``), and the terms odd in it change sign, as with Zemax's stop there.

An offset has no such place in two cases, and is left out, with a line in the result's notes: an
offset across the way the beam leans (its chief ray never meets the axis), and the offset of a beam
along the axis when every field is (a decentred beam is not a field angle; the terms are then for
the default angle about the source plane). A beam's vignetting factors do not count.

With the fast scanner behind a lens (#388) the light arrives at the scanner along the axis, so the
surfaces in front of it have no field terms, and behind it the chief ray leaves the scanner's
centre at the largest scan angle: a change of the field too.

It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from raycrafter.core import scanners
from raycrafter.core.emitter_view import lens_from_tissue_mm
from raycrafter.core.field_launch import beam_slope_x, beam_slope_y
from raycrafter.core.field_sweep import default_max_angle_deg
from raycrafter.core.fields import (
    chief_ray_angle_deg,
    largest_angle_field_index,
    swung_to_angle,
)
from raycrafter.core.media import medium_index
from raycrafter.core.state import BeamField, ObjectPoint, OpticalState
from raycrafter.core.stop import filled_stop

# The columns of the Seidel terms (S1 to S5, CL, CT) that are 0 on the axis: all but spherical
# aberration and axial colour.
FIELD_TERMS = [1, 2, 3, 4, 6]
# A beam narrower than this share of its widest where the chief ray is to cross is at a focus.
SMALLEST_BEAM_SHARE = 1e-6
# A chief ray this near (in beam radii) to where the notes would have it needs no note.
OFFSET_TOLERANCE = 0.01

ON_AXIS_OFFSET_NOTE = (
    "The beam's offset is left out: with every field along the axis it is not a field angle"
)
ACROSS_NOTE = "The part of the beam's offset across the way it leans is left out"
DIFFERENT_PIVOTS_NOTE = (
    "The fields cross the axis at different places: the terms are for the largest field"
)
PIVOT_AT_FOCUS_NOTE = (
    "The terms are for a stop at the first lens: the beams cross the axis where they focus"
)


def paraxial_ray(ray) -> tuple[np.ndarray, np.ndarray]:
    """A paraxial ray of Optiland's as plain arrays: its height at each surface and its slope
    behind it (the object is surface 0)."""
    heights, slopes = (np.asarray(each, dtype=float).ravel() for each in ray)
    return heights, slopes


def chief_ray_crossing(state: OpticalState) -> tuple[float | None, list[str]]:
    """Where the chief ray of the design's largest field crosses the axis in front of the lenses.

    Returns
    -------
    crossing_z_mm : float or None
        Its z on the bench (mm; the straight line is carried on behind the source plane or the
        first lens too; infinity where it is parallel to the axis), or None where Optiland's chief
        ray is the bench's: a filled stop.
    notes : list of str
        What of the fields it leaves out, a line each (module docstring).
    """
    if filled_stop(state) is not None:
        return None, []
    if isinstance(state.selected_field, ObjectPoint):
        return _crossing_of_point(state, state.selected_field), []
    if scanners.is_scanned(state, state.selected_field):
        return scanners.fast_mirror(state).z, []

    notes = []
    beams = [light for light in state.fields if isinstance(light, BeamField)]
    largest = state.fields[largest_angle_field_index(state)]
    assert isinstance(largest, BeamField)  # a bench's fields are all beams or all points
    if chief_ray_angle_deg(state, largest) == 0.0:
        if any(_offset_counts(beam, 0.0, 0.0) for beam in beams):
            notes.append(ON_AXIS_OFFSET_NOTE)
        centred = replace(largest, offset_mm=0.0, offset_x_mm=0.0)
        swung = swung_to_angle(state, centred, default_max_angle_deg(state))
        assert isinstance(swung, BeamField)
        largest = swung

    slope_x, slope_y = beam_slope_x(largest), beam_slope_y(largest)
    # How far in front of the source plane it crosses, by its offset along the way it leans.
    reach_mm = (largest.offset_x_mm * slope_x + largest.offset_mm * slope_y) / (
        slope_x**2 + slope_y**2
    )
    if _offset_counts(largest, reach_mm * slope_x, reach_mm * slope_y):
        notes.append(ACROSS_NOTE)
    if not notes and any(
        _offset_counts(beam, reach_mm * beam_slope_x(beam), reach_mm * beam_slope_y(beam))
        for beam in beams
    ):
        notes.append(DIFFERENT_PIVOTS_NOTE)
    return state.beam_reference_z() - reach_mm, notes


def _crossing_of_point(state: OpticalState, point: ObjectPoint) -> float:
    """``chief_ray_crossing`` for an object point."""
    tissue = point.in_tissue
    if tissue is None:
        return state.first_lens_z()
    if tissue.cone_about_axis:
        return math.inf
    distance_mm = lens_from_tissue_mm(state, point)
    if distance_mm is None:
        return state.first_lens_z()
    index_above = medium_index(state.medium_at_source(), point.wavelength_nm)
    return state.source_z + (distance_mm - tissue.depth_mm) * index_above / tissue.index


def _offset_counts(beam: BeamField, offset_x_mm: float, offset_mm: float) -> bool:
    """True if the beam's offset at the source plane is not the one given, by more than
    ``OFFSET_TOLERANCE`` of its radius."""
    difference_mm = math.hypot(beam.offset_x_mm - offset_x_mm, beam.offset_mm - offset_mm)
    return difference_mm > OFFSET_TOLERANCE * beam.diameter_mm / 2.0


@dataclass(frozen=True)
class ChiefRayShift:
    """From the terms with Optiland's chief ray to those with the bench's (module docstring).

    From ``first_surface`` on (its number in the Optiland system; the object is 0) the bench's
    chief ray (height, slope) is ``field_scale * (chief + shift * marginal)``; in front of it, it
    is the axis.
    """

    first_surface: int = 1
    field_scale: float = 1.0
    shift: float = 0.0
    # Whether the marginal ray is below the axis where the bench's chief ray crosses it, which is
    # the entrance pupil (a beam that passes a focus on the way to the first lens, #539); None
    # where the chief ray is Optiland's or starts at a scanner behind a lens.
    pupil_below_axis: bool | None = None

    @classmethod
    def of(cls, optic, state: OpticalState) -> tuple[ChiefRayShift | None, list[str]]:
        """The shift for the design (no change where Optiland's chief ray is the bench's) and the
        notes on what it leaves out. The shift is None with the fast scanner behind a lens and at
        a focus, where turning the beam does not move the image: there is no field."""
        marginal = paraxial_ray(optic.paraxial.marginal_ray())
        chief = paraxial_ray(optic.paraxial.chief_ray())
        if scanners.scanner_behind_lens(state):
            return cls._of_scanner_behind_lens(state, marginal, chief), []
        crossing_z_mm, notes = chief_ray_crossing(state)
        if crossing_z_mm is None:
            return cls(), notes
        if math.isinf(crossing_z_mm):  # an object point's, parallel to the axis
            return cls(shift=float(-chief[1][0] / marginal[1][0])), notes
        # Both rays where the bench's chief ray crosses the axis, in the space in front of surface 1.
        distance_mm = state.first_surface_z() - crossing_z_mm
        height, chief_height = (
            heights[1] - distance_mm * slopes[0] for heights, slopes in (marginal, chief)
        )
        if abs(height) < SMALLEST_BEAM_SHARE * np.abs(marginal[0][1:]).max():
            return cls(), [*notes, PIVOT_AT_FOCUS_NOTE]
        shift = -chief_height / height
        if not isinstance(state.selected_field, BeamField):
            # The marginal ray starts on the axis at the object, so the shifted chief ray still
            # comes from the object point: the field is already the point's height.
            return cls(shift=float(shift)), notes
        # A beam's chief ray keeps the field's angle, Optiland's chief ray's slope in front of
        # the lenses. Adding the marginal ray tilts it where that ray has a slope there (a
        # converging or diverging beam), so it is scaled back to that angle (#539).
        chief_slope = chief[1][0]
        shifted_slope = chief_slope + shift * marginal[1][0]
        field_scale = chief_slope / shifted_slope if shifted_slope != 0.0 else 1.0
        return cls(
            field_scale=float(field_scale), shift=float(shift), pupil_below_axis=bool(height < 0.0)
        ), notes

    @classmethod
    def _of_scanner_behind_lens(cls, state: OpticalState, marginal, chief) -> ChiefRayShift | None:
        """The chief ray has height 0 and slope tan(largest scan angle) as it leaves the scanner,
        which gives the two numbers."""
        mirror = scanners.fast_mirror(state)
        surface = state.surface_range(state.elements.index(mirror))[0]
        heights, slopes = marginal
        chief_heights, chief_slopes = chief
        height, slope = heights[surface], slopes[surface]
        if abs(height) < SMALLEST_BEAM_SHARE * np.abs(heights[1:]).max():
            return None
        shift = -chief_heights[surface] / height
        slope_now = chief_slopes[surface] + shift * slope
        scan_slope = math.tan(math.radians(default_max_angle_deg(state)))
        return cls(surface, float(scan_slope / slope_now), float(shift))

    def chief_ray(self, optic) -> tuple[np.ndarray, np.ndarray]:
        """The bench's chief ray, as ``paraxial_ray``."""
        marginal = paraxial_ray(optic.paraxial.marginal_ray())
        chief = paraxial_ray(optic.paraxial.chief_ray())
        heights, slopes = (
            self.field_scale * (of_chief + self.shift * of_marginal)
            for of_chief, of_marginal in zip(chief, marginal, strict=True)
        )
        if self.first_surface > 1:
            heights[: self.first_surface + 1] = 0.0
            slopes[: self.first_surface] = 0.0
        return heights, slopes

    def apply_to(self, terms: np.ndarray) -> None:
        """Change the terms (a row per surface from surface 1; S1 to S5, CL, CT) to those with
        the bench's chief ray, by the stop-shift formulas."""
        behind = slice(self.first_surface - 1, None)
        s1, s2, s3, s4, s5, axial, lateral = terms[behind].T.copy()
        scale, shift = self.field_scale, self.shift
        terms[behind] = np.column_stack(
            [
                s1,
                scale * (s2 + shift * s1),
                scale**2 * (s3 + 2.0 * shift * s2 + shift**2 * s1),
                scale**2 * s4,
                scale**3 * (s5 + shift * (3.0 * s3 + s4) + 3.0 * shift**2 * s2 + shift**3 * s1),
                axial,
                scale * (lateral + shift * axial),
            ]
        )
        terms[: self.first_surface - 1, FIELD_TERMS] = 0.0
