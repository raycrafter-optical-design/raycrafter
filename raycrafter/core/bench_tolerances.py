"""What a tolerance analysis of the design on the bench is judged by, where that is not an image (#611).

- **Light that is collected** (``availability.collects_light``: a tissue phantom or a light guide, and
  a detector): the share that lands on the detector, as in the searches for such paths.
  ``scene_of_bench`` says what the search would have been asked for: the bench's own light, detector
  and window.
- **Light that leaves parallel** (a beam expander, not a relay of scanned or tilted beams: judged on the
  axis only, it would look perfect): its Strehl ratio behind a perfect lens, on the
  axis, with the spacing set again in every build (``expander_measures``).

``report.bench_tolerance`` makes the pages. It has no Qt code.
"""

from __future__ import annotations

from dataclasses import replace

from raycrafter.core.availability import collects_light
from raycrafter.core.collection_bench_form import USUAL_FIELD_MM
from raycrafter.core.collection_build_errors import FIXED, GUIDE_ERRORS, BuildErrors
from raycrafter.core.collection_phantom import field_width_of, phantom_source
from raycrafter.core.collection_scene import CollectionScene, DetectorChoice, GuideSource, LensSlot
from raycrafter.core.evaluation_plane import evaluation_z
from raycrafter.core.expander_measures import _powered
from raycrafter.core.own_design_phantom import has_guide_path, has_phantom_path
from raycrafter.core.scanners import has_scanners
from raycrafter.core.state import AnyField, BeamField, Detector, DetectorShape, OpticalState
from raycrafter.core.tolerance_set import (
    INCLUDED_NAMES,
    SOURCE_KIND,
    ElementTolerances,
    ToleranceSet,
)
from raycrafter.core.wavefront import output_is_collimated

IMAGE, LIGHT, PARALLEL = "image", "light", "parallel"
# The kinds of tolerance, in the words of a report
EXPANDER_KINDS = {
    "decentre_mm": "lenses off centre",
    "tilt_deg": "tilt",
    "gap_mm": "distances along the axis",
    "focal_length_percent": "focal length",
    "centre_thickness_mm": "lens thickness",
    "wedge_deg": "wedge",
    "turn_deg": "a lens's turn about the axis",
    SOURCE_KIND: "the light's placing",
}
SPOT_MM = 0.05  # an emitter narrower than this is the laser's focus, not the field it scans


def judged_by(state: OpticalState) -> str:
    """What the design is there for: ``IMAGE``, ``LIGHT`` (on a detector) or ``PARALLEL`` light."""
    if collects_light(state):
        return LIGHT
    return PARALLEL if _leaves_parallel(state) else IMAGE


def _leaves_parallel(state: OpticalState) -> bool:
    beam = state.selected_field if state.fields else None
    if not isinstance(beam, BeamField) or evaluation_z(state) is not None or has_scanners(state):
        return False
    if any(
        not isinstance(light, BeamField) or light.angle_to_axis_deg != 0.0 for light in state.fields
    ):
        return False
    if len(_powered(state)) < 2:
        return False
    try:
        return output_is_collimated(state, on_axis(beam))
    except ValueError:
        return False


def on_axis(beam: BeamField) -> BeamField:
    """The beam along the axis, in the middle."""
    return replace(
        beam, angle_deg=0.0, angle_x_deg=0.0, offset_mm=0.0, offset_x_mm=0.0, pivot_z_mm=None
    )


def with_axis_light(state: OpticalState) -> OpticalState:
    """The design with one beam along the axis for each of its colours."""
    beam = state.selected_field
    assert isinstance(beam, BeamField)
    colours = sorted({light.wavelength_nm for light in state.fields})
    fields: list[AnyField] = [replace(on_axis(beam), wavelength_nm=colour) for colour in colours]
    return replace(state, fields=fields, selected_field_index=0)


def starting_errors(state: OpticalState) -> BuildErrors:
    """The limits that the dialog starts with: the design's own for its lenses and objective."""
    tolerances: ToleranceSet = state.tolerances
    start = GUIDE_ERRORS if state.tissue_phantom is None else BuildErrors()
    return replace(
        start,
        objective_mm=start.objective_mm
        if state.tissue_phantom is None
        else tolerances.objective_decentre_mm,
        lens_mm=tolerances.decentre_mm,
        lens_along_mm=tolerances.gap_mm,
        tilt_arcmin=round(60.0 * tolerances.tilt_deg, 6),
    )


def scene_of_bench(
    state: OpticalState, errors: BuildErrors, detector_moves: str = FIXED
) -> CollectionScene:
    """The bench's own light and detector, as a search for such a path would be asked for them.

    Raises
    ------
    ValueError
        If the bench has no such light, with the reason in words for the user.
    """
    detector = state.detector
    if detector is None:
        raise ValueError("There is no detector on the bench")
    source: GuideSource | object
    if state.tissue_phantom is not None:
        if not has_phantom_path(state):
            raise ValueError("There is no lens behind the tissue phantom")
        width_mm = field_width_of(state)
        source = phantom_source(state, USUAL_FIELD_MM if width_mm < SPOT_MM else width_mm)
        colours: tuple[float, ...] = (float(state.tissue_phantom.wavelength_nm),)
    else:
        guide = state.light_guide
        if guide is None or not has_guide_path(state):
            raise ValueError("The light guide has to stand in front of the first lens")
        source = GuideSource(float(guide.diameter_mm), float(guide.numerical_aperture))
        colours = tuple(sorted({float(light.wavelength_nm) for light in state.fields}))
    return CollectionScene(
        source=source,  # type: ignore[arg-type]
        parts=(LensSlot(),),
        detector=_choice(detector),
        wavelengths_nm=colours,
        build_errors=errors,
        detector_moves=detector_moves,
    )


def _choice(detector: Detector) -> DetectorChoice:
    is_guide = (
        detector.part_number is None
        and detector.housing is None
        and detector.shape == DetectorShape.ROUND
    )
    if (
        is_guide
        and detector.acceptance_na is not None
        and detector.acceptance_half_angle_deg is None
    ):
        return DetectorChoice(
            size_mm=detector.diameter_mm, numerical_aperture=detector.acceptance_na
        )
    return DetectorChoice(own=detector)


def left_out(state: OpticalState) -> list[str]:
    """What of the bench's tolerances the simulated builds do not use."""
    tolerances = state.tolerances
    said = []
    if any(each != ElementTolerances() for each in tolerances.element_tolerances.values()):
        said.append("The limits set for single lenses are not used here: every lens has the same")
    if set(tolerances.included_tolerances) != set(INCLUDED_NAMES):
        said.append("Every kind of error is simulated here, also those switched off for the design")
    return said


def left_out_of_expander(state: OpticalState) -> list[str]:
    """Where a beam expander's builds differ from the limits that its report states for all."""
    tolerances = state.tolerances
    said = []
    names = [
        element.name
        for element in state.elements
        if tolerances.element_tolerances.get(element.element_id, ElementTolerances())
        != ElementTolerances()
    ]
    if names:
        said.append(
            f"{', '.join(names)}: limits of its own, which the builds use in place of those stated"
        )
    off = [
        words
        for name, words in EXPANDER_KINDS.items()
        if name not in tolerances.included_tolerances
    ]
    if off:
        said.append(
            f"Switched off for this design, so not simulated whatever is stated: {', '.join(off)}"
        )
    return said
