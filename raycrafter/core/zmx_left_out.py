"""What a Zemax file cannot hold of a RayCrafter design (#173).

A ``.zmx`` file has one system-wide beam, a list of field angles and wavelengths, and surfaces.
It has no place for much of what a RayCrafter design holds. ``left_out_of_zmx`` lists, for one
design, the parts that it uses and that Save ZMX therefore leaves out, so that the user is told
before they lose it on loading the file again. Nothing is stored here: the list only informs.

It has no Qt code.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from raycrafter.core.fields import pivoted
from raycrafter.core.named_designs import NamedDesign
from raycrafter.core.state import (
    DEFAULT_RAYS_PER_FIELD,
    AnyElement,
    BeamField,
    ColourRule,
    MirrorShape,
    ObjectPoint,
    OpticalState,
    PlacedAperture,
    PlacedCubeSection,
    PlacedMirror,
    PolarisationKind,
    is_beam_splitter_cube,
    is_polarisation_plate,
    turns_light,
)
from raycrafter.core.tolerance_set import ToleranceSet
from raycrafter.core.zmx_cube import with_diagonals
from raycrafter.core.zmx_export import file_pivot_z_mm
from raycrafter.core.zmx_export_fields import loses_a_side
from raycrafter.core.zmx_fold_export import ascii_comment
from raycrafter.core.zmx_media import (
    glasses_written_as_index,
    has_coated_lens,
    has_coated_window,
    uses_named_medium,
)

# A difference smaller than this between two fields' widths, vergences or offsets is none.
_SAME = 1e-9
_SAME_PLACE_MM = 1e-6  # two places (a pivot, an offset worked out from one) this close are one


def left_out_of_zmx(state: OpticalState, named_designs: Sequence[NamedDesign] = ()) -> list[str]:
    """List the parts of the design that a ZMX file does not keep, in words for the user.

    Only what the design really uses is listed: a design that a ZMX file holds completely gives
    an empty list.

    Parameters
    ----------
    state : OpticalState
        The bench being saved.
    named_designs : sequence of NamedDesign, optional
        The other designs kept with the bench (``OpticalModel.named_designs``).

    Returns
    -------
    list of str
        One short phrase for each part left out, e.g. ``"the detector"``.
    """
    left_out: list[str] = []
    left_out += _fields_left_out(with_diagonals(state))  # a cube may fold the path, as a mirror
    left_out += _bench_settings_left_out(state)
    if state.assembly_names or any(element.assembly_id is not None for element in state.elements):
        left_out.append("which lenses form an assembly (they come back as separate lenses)")
    if state.instruments:  # (#398) their elements are written as plain elements
        left_out.append(
            "the instrument's recipe (its inputs: it comes back as plain elements)"
            if len(state.instruments) == 1
            else "the instruments' recipes (their inputs: they come back as plain elements)"
        )
    if state.return_passes:  # (#588) the way back is written as plain surfaces
        left_out.append(
            "the link between the two passes of the return pass (the lenses on the way back ARE "
            "in the file, as separate surfaces with no pickups: moving one no longer moves the "
            "other)"
        )
    if any(isinstance(element, PlacedCubeSection) for element in state.elements):
        # (#471) An opening's outline is a radius at each angle; Zemax takes such an aperture
        # only from a .uda file, which is not written.
        left_out.append(
            "the exact outline of the cage cubes' openings (each is written as the largest round "
            "aperture inside it)"
        )
    if any(
        isinstance(element, PlacedMirror) and element.shape == MirrorShape.POLYGON
        for element in state.elements
    ):
        # (#451) Zemax takes a polygon aperture only from a .uda file, which is not written.
        left_out.append(
            "the shape of scanner mirrors' plates (each is written as the rectangle that holds it)"
        )
    cubes = [element for element in state.elements if is_beam_splitter_cube(element)]
    if not all(map(turns_light, cubes)):  # (#592)
        left_out.append(
            "the diagonal of beam splitter cubes the light goes straight through (each is written "
            "as its block of glass, and comes back as a square plate)"
        )
    if cubes:
        left_out.append(
            "how beam splitter cubes share the light, and their polarisation"
            + (
                " (a diagonal that turns the light is written as a mirror, which turns all of it)"
                if any(map(turns_light, cubes))
                else ""
            )
        )
    if any(is_polarisation_plate(element) for element in state.elements):
        left_out.append(
            "what wave plates and polarisers do to the polarisation (each is written as its plate "
            "of glass, and comes back as a window)"
        )
    if state.source_polarisation.kind != PolarisationKind.UNPOLARISED:
        left_out.append("the polarisation of the light")
    if state.detector is not None:
        named = state.detector.part_number
        left_out.append("the detector" + (f" ({named}) and its housing" if named else ""))
    if any(element.is_back_aperture for element in state.elements):
        left_out.append("the back aperture mark")
    if state.evaluation_plane_separate:
        left_out.append("the evaluation plane (the file's analyses are at its image plane)")
    if state.light_guide is not None:
        left_out.append(
            "the light guide (its points are written as object fields, but RayCrafter launches "
            "each point's cone about the axis, object-space telecentric, which Zemax's object "
            "fields, aimed at the stop, do not reproduce)"
        )
    if uses_named_medium(state):
        left_out.append(
            "the exact dispersion of a medium or window material that Zemax does not hold under "
            "RayCrafter's name (it is a model glass fitted to RayCrafter's index at the design's "
            "wavelengths: Zemax's index agrees there, and is within about 1e-4 between them)"
        )
    left_out += glasses_written_as_index(state)
    if has_coated_window(state):
        left_out.append("the coatings of windows")
    if has_coated_lens(state):
        left_out.append("the coatings given to lenses")
    if state.tissue_phantom is not None:
        left_out.append(
            "the tissue phantom and its emitter (a sequential file has no scattering volume; the "
            "fields written are the unscattered rays, from the emitter's depth in the tissue)"
        )
        if any(
            isinstance(light, ObjectPoint)
            and light.in_tissue is not None
            and light.in_tissue.cone_about_axis
            for light in state.fields
        ):
            left_out.append(
                "how the unscattered rays are spread in their cone (evenly over the objective's "
                "back aperture; the cones themselves are written, with a telecentric object space)"
            )
    if any(getattr(element, "aberrations", None) is not None for element in state.elements):
        left_out.append(
            "the aberrations of paraxial lenses with aberrations (they are written as plain "
            "paraxial lenses)"
        )
    if any(getattr(element, "sine_condition", False) for element in state.elements):
        left_out.append(
            "the sine condition of ideal objectives (they are written as paraxial lenses, behind "
            "which errors of the light count for less)"
        )
    if named_designs:
        count = len(named_designs)
        left_out.append(f"the {count} named design{'s' if count != 1 else ''}")
    return left_out


def _bench_settings_left_out(state: OpticalState) -> list[str]:
    """What the design has set about its elements and its analyses that a ZMX file has no place
    for, or that Save ZMX does not write (#518)."""
    left_out: list[str] = []
    if any(_loses_label(element) for element in state.elements):
        left_out.append("the names given to elements (only mirrors keep theirs, in plain ASCII)")
    if any(isinstance(element, PlacedAperture) and element.is_open for element in state.elements):
        left_out.append(
            "the open apertures (they block no light, so the file has no surface there)"
        )
    # The importer locks the source gap for beams and leaves it free for a finite object.
    source_lock_lost = state.source_gap_locked is state.has_finite_object
    gaps_locked = state.image_gap_locked or any(
        element.locked_to_next for element in state.elements
    )
    if source_lock_lost or gaps_locked:
        left_out.append("which gaps are locked")
    if state.tolerances != ToleranceSet():
        left_out.append("the tolerances")
    if state.rays_per_field != DEFAULT_RAYS_PER_FIELD:
        left_out.append("the number of rays drawn for each field")
    return left_out


def _loses_label(element: AnyElement) -> bool:
    """True if the user has named an element and the file does not give the name back: only a
    mirror's is written, as its surface's comment (``zmx_fold_export.ascii_comment``)."""
    if isinstance(element, PlacedMirror):
        return ascii_comment(element.label) != element.label
    return bool(element.label)


def _fields_left_out(state: OpticalState) -> list[str]:
    """What of the fields a ZMX file loses: the beam is the selected field's, the rest is a list."""
    fields = state.fields
    left_out: list[str] = []
    if _has_beam_round_across_itself(state):
        left_out.append(
            "that a tilted beam is round across itself (in the file it is round in the source "
            "plane, so across itself it is narrower by the cosine of its angle to the axis)"
        )
    if _pivots_off_the_written_pupil(state):
        left_out.append(
            "where the beams pivot (as imported, in the paraxial entrance pupil of the file "
            "they came from; the file written aims them through its stop at the source plane "
            "instead)"
        )
    if loses_a_side(state):
        left_out.append(
            "which side of the axis each field is on (the design is the same on both sides, so "
            "only the size of each angle or height is written, once)"
        )
    beams = [field for field in fields if isinstance(field, BeamField)]
    # Beams that fill the stop get their offset from it, in the file as here (``core.stop``)
    if not state.fields_fill_stop and any(_has_own_offset(state, beam) for beam in beams):
        left_out.append(
            "the fields' offsets"
            if len(fields) > 1
            else "the beam's offset (in the file it is centred on the axis at the source plane)"
        )
    if len(fields) < 2 and not _uses_custom_colours(state):
        return left_out  # the rest of one field is held whole
    selected = state.selected_field
    if isinstance(selected, BeamField):
        if any(abs(beam.diameter_mm - selected.diameter_mm) > _SAME for beam in beams):
            left_out.append("the widths of the fields other than the selected one")
        if any(abs(beam.vergence_dioptres - selected.vergence_dioptres) > _SAME for beam in beams):
            left_out.append("the vergences of the fields other than the selected one")
    if _uses_custom_colours(state):
        left_out.append("the fields' colours")
    if len({field.wavelength_nm for field in fields}) > 1:
        left_out.append(
            "which wavelength each field has (they come back as the angles at the main "
            "wavelength, plus an on-axis field for each other wavelength)"
        )
    return left_out


def _pivots_off_the_written_pupil(state: OpticalState) -> bool:
    """True if a beam pivots (``BeamField.pivot_z_mm``, set by a ZMX import with ray aiming
    off) elsewhere than where the file's beams pivot (``zmx_export.file_pivot_z_mm``): a file
    read back gives them their pivot in its own pupil, which is then not theirs."""
    pivot_z = file_pivot_z_mm(state)
    if pivot_z is None:
        return False
    return any(
        isinstance(light, BeamField)
        and light.pivot_z_mm is not None
        and abs(light.pivot_z_mm - pivot_z) > _SAME_PLACE_MM
        for light in state.fields
    )


def _has_own_offset(state: OpticalState, beam: BeamField) -> bool:
    """True if a beam is offset other than by its pivot (``fields.pivoted``), which the file
    keeps where it keeps the pivot (``_pivots_off_the_written_pupil`` says when not); for a beam
    without one, other than by where the file's beams pivot."""
    if beam.pivot_z_mm is None:
        beam = replace(beam, pivot_z_mm=file_pivot_z_mm(state))
    expected = pivoted(state, beam)
    return (
        abs(beam.offset_mm - expected.offset_mm) > _SAME_PLACE_MM
        or abs(beam.offset_x_mm - expected.offset_x_mm) > _SAME_PLACE_MM
    )


def _has_beam_round_across_itself(state: OpticalState) -> bool:
    """True if a tilted beam is round across itself and that changes the rays: it does not
    while the fields fill the stop (``BeamField.round_across_beam``)."""
    if state.fields_fill_stop:
        return False
    return any(
        isinstance(light, BeamField) and light.round_across_beam and light.angle_to_axis_deg != 0.0
        for light in state.fields
    )


def _uses_custom_colours(state: OpticalState) -> bool:
    """True if the user has chosen the fields' own colours and some field has one."""
    return state.colour_rule == ColourRule.CUSTOM and any(
        field.colour is not None
        for field in state.fields
        if isinstance(field, BeamField | ObjectPoint)
    )


def left_out_message(left_out: Sequence[str]) -> str:
    """Say in one paragraph what was left out, and how to keep it (empty if nothing was)."""
    if not left_out:
        return ""
    listing = "\n".join(f"  - {item}" for item in left_out)
    return (
        "A ZMX file is for checking the design in Zemax, and cannot hold all of it. "
        "Not stored in it:\n"
        f"{listing}\n"
        "A RayCrafter project file (.raycrafter) keeps all of these."
    )
