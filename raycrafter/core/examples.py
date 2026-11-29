"""Example designs to start from, such as a beam expander or a basic microscope.

Each example is a function that returns a new ``OpticalState``: just parts on the bench, with
no teaching text (the lessons are ``raycrafter.lessons``). The GUI offers them under
Help > Examples and File > New from Example (``EXAMPLES``); scripts and agents can call them
directly. Where a design needs a collimated output, the gap is found by ``gap_optimisation``
and left locked.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

from raycrafter.core import apertures, assemblies, focusing, gap_optimisation, gaps, plossl
from raycrafter.core.back_aperture import set_back_aperture
from raycrafter.core.overlays import compute_annotations
from raycrafter.core.placement import make_lens, make_paraxial_lens
from raycrafter.core.state import (
    AnyField,
    BeamField,
    ColourRule,
    ObjectPoint,
    OpticalState,
    PlacedLens,
)
from raycrafter.lenscatalog import thorlabs

OBJECT_Z_MM = 20.0  # where an example's object sits, leaving room in front of it
FIRST_LENS_Z_MM = 60.0  # front of an example's first lens, leaving room to see the beams arrive
HENE_NM = 632.8
LASER_DIAMETER_MM = 2.5
PINHOLE_DIAMETER_MM = 0.025


def basic_microscope(
    objective_focal_length_mm: float = 10.0,
    tube_focal_length_mm: float = 200.0,
    lens_gap_mm: float = 100.0,
    numerical_aperture: float = 0.25,
    field_height_mm: float = 0.5,
) -> OpticalState:
    """An infinity-corrected microscope made of two paraxial lenses.

    The object (the sample) is one focal length in front of the objective, so each of its
    points leaves the objective as a collimated beam. The tube lens focuses those beams on
    the image plane, one focal length behind it. The gap between the two lenses does not
    change where the image is or how big it is: the magnification is
    -tube_focal_length / objective_focal_length (-20 by default).

    Parameters
    ----------
    objective_focal_length_mm, tube_focal_length_mm : float
        Focal lengths of the two lenses (both positive).
    lens_gap_mm : float
        Distance from the objective to the tube lens (the collimated space).
    numerical_aperture : float
        Object-space NA of every object point.
    field_height_mm : float
        Height of the second object point; the first is on the axis.

    Returns
    -------
    OpticalState
        The design, with two object points (on axis and at ``field_height_mm``) and the
        source plane, which is the object plane, unlocked from the objective.
    """
    objective_z = OBJECT_Z_MM + objective_focal_length_mm
    tube_z = objective_z + lens_gap_mm
    points: list[AnyField] = [
        ObjectPoint(height_y_mm=height_mm, numerical_aperture=numerical_aperture)
        for height_mm in (0.0, field_height_mm)
    ]
    return OpticalState(
        elements=[
            make_paraxial_lens(objective_focal_length_mm, z=objective_z),
            make_paraxial_lens(tube_focal_length_mm, z=tube_z),
        ],
        fields=points,
        image_z=tube_z + tube_focal_length_mm,
        source_z=OBJECT_Z_MM,
        source_gap_locked=False,
        colour_rule=ColourRule.ANGLE,  # tells the two points apart
    )


def galilean_beam_expander() -> OpticalState:
    """A 4x Galilean beam expander for a 2.5 mm HeNe beam.

    A plano-concave lens of -50 mm (LC1715) and a plano-convex lens of 200 mm (LA1708), both
    1 inch, with their curved faces outwards, which keeps spherical aberration small. The gap
    between them is the one that collimates the output, and is locked.
    """
    negative = _catalogue_lens("LC1715")  # as catalogued, its curved face is towards the laser
    positive = _catalogue_lens("LA1708", flipped=True)
    positive.z = negative.back_z + 150.0  # the thin-lens separation, refined below
    state = OpticalState(
        elements=[negative, positive],
        source_z=negative.z,  # the beam is defined at the first lens
        fields=[BeamField(diameter_mm=LASER_DIAMETER_MM, wavelength_nm=HENE_NM)],
        image_z=positive.back_z + 200.0,
        rays_per_field=7,
    )
    _collimate_and_lock(state, 0)
    return state


def galilean_telescope() -> OpticalState:
    """A 10x Galilean telescope looked through by an eye.

    A 2 inch achromat of 300 mm (ACT508-300-A) as the objective and a 1 inch plano-concave
    lens of -30 mm (LC2679) as the eyepiece, with the gap that collimates the output locked.
    The eye is an ideal lens of 17 mm, wide enough to catch both beams, with the image plane
    as its retina. Beams fill the objective on the axis (red) and at 2 degrees (blue); the
    1 inch eyepiece cuts off part of the tilted one, as a Galilean telescope's does.
    """
    eye_focal_length_mm = 17.0
    eye_relief_mm = 10.0  # from the eyepiece to the eye
    objective = _catalogue_lens("ACT508-300-A")
    eyepiece = _catalogue_lens("LC2679")  # curved face to the objective: less aberration
    eyepiece.z = objective.back_z + 260.0
    eye = make_paraxial_lens(eye_focal_length_mm, diameter_mm=40.0)
    eye.z = eyepiece.back_z + eye_relief_mm
    state = OpticalState(
        elements=[objective, eyepiece, eye],
        source_z=objective.z,  # so that both beams are centred on the objective
        fields=[
            BeamField(diameter_mm=50.0, angle_deg=0.0, colour="#d62728"),
            BeamField(diameter_mm=50.0, angle_deg=2.0, colour="#1c62d6"),
        ],
        image_z=eye.z + eye_focal_length_mm,
        rays_per_field=7,
        colour_rule=ColourRule.CUSTOM,
    )
    _collimate_and_lock(state, 0, measure_after_element_index=1)  # between eyepiece and eye
    gaps.set_gap_locked(state, 1, True)  # the eye stays at the eyepiece
    gaps.set_gap_locked(state, 2, True)  # and the retina in the eye
    return state


def keplerian_telescope() -> OpticalState:
    """A 10x Keplerian telescope looked through by an eye, to compare with the Galilean one.

    The same objective, eye and beams as ``galilean_telescope``, with a positive eyepiece: a
    1 inch achromat of 30 mm (AC254-030-A). The eye stands at the exit pupil, the image of
    the objective, and the image plane is its retina. The eyepiece cuts off part of the
    tilted beam.
    """
    eye_focal_length_mm = 17.0
    state = galilean_telescope()
    objective = state.elements[0]
    eyepiece = _catalogue_lens("AC254-030-A")  # curved face to the objective: less aberration
    eyepiece.z = objective.back_z + 320.0
    objective.locked_to_next = False
    state.elements = [objective, eyepiece]
    state.image_gap_locked = False
    state.image_z = eyepiece.back_z + 100.0
    _collimate_and_lock(state, 0)

    exit_pupil = compute_annotations(state).plane("exit_pupil")
    assert exit_pupil is not None  # a positive eyepiece images the objective behind itself
    eye = make_paraxial_lens(eye_focal_length_mm, diameter_mm=40.0)
    eye.z = exit_pupil.z_mm
    state.elements.append(eye)
    state.image_z = eye.z + eye_focal_length_mm
    gaps.set_gap_locked(state, 1, True)  # the eye stays at the exit pupil
    gaps.set_gap_locked(state, 2, True)  # and the retina in the eye
    return state


def scan_relay() -> OpticalState:
    """A 4f scanning relay: a scanner, a Plossl scan lens and a tube lens.

    The scan lens is two 100 mm achromats (AC254-100-A) as a Plossl pair, and the tube lens a
    2 inch 250 mm achromat (ACT508-250-A). A 4 mm beam, drawn at 0, 2.5 and 5 degrees, turns
    about the source plane (the scanner), in the pair's front focal plane. The gap between the
    scan and tube lenses collimates the output and is locked. An open aperture, marked as the
    back aperture, and the image plane are where the scanned beams cross again: where an
    objective's back aperture would go.
    """
    scanner_z_mm = 40.0
    scan_lens = _catalogue_lens("AC254-100-A")
    scan_lens.z = 100.0  # room in front of it for the pair and the scanner
    state = OpticalState(
        elements=[scan_lens],
        fields=[BeamField(diameter_mm=4.0, angle_deg=angle_deg) for angle_deg in (0.0, 2.5, 5.0)],
        image_z=scan_lens.back_z + 100.0,
        colour_rule=ColourRule.ANGLE,
        source_gap_locked=False,  # the scanner is placed below, once the pair is made
    )
    plossl.make_plossl(state, 0)

    # The scanner goes in the pair's front focal plane.
    shift_mm = scanner_z_mm + _front_focal_distance_mm(state) - state.elements[0].z
    for element in state.elements:
        element.z += shift_mm
    state.source_z = scanner_z_mm
    state.source_gap_locked = True

    tube_lens = _catalogue_lens("ACT508-250-A", flipped=True)  # curved face to the collimated side
    tube_lens.z = state.elements[-1].back_z + 280.0
    state.elements.append(tube_lens)
    state.image_z = tube_lens.back_z + 250.0
    _collimate_and_lock(state, 1)

    pupil_z = focusing.source_image_z(state)  # where the tube lens images the scanner
    assert pupil_z is not None  # a collimating relay always images the scanner
    state.elements.append(apertures.make_aperture(pupil_z))
    set_back_aperture(state, len(state.elements) - 1)
    state.image_z = pupil_z + gaps.MIN_IMAGE_GAP_MM
    return state


def spatial_filter_expander() -> OpticalState:
    """A 5x Keplerian beam expander with a pinhole at its focus, for a 2.5 mm HeNe beam.

    Plano-convex lenses of 30 mm (LA1805) and 150 mm (LA1433), their curved faces outwards,
    with a 25 um pinhole (an aperture) where the first lens focuses the beam. The gap between
    the lenses collimates the output and is locked.
    """
    first = _catalogue_lens("LA1805")
    second = _catalogue_lens("LA1433", flipped=True)
    second.z = first.back_z + 180.0
    state = OpticalState(
        elements=[first, second],
        source_z=first.z,
        fields=[BeamField(diameter_mm=LASER_DIAMETER_MM, wavelength_nm=HENE_NM)],
        image_z=second.back_z + 200.0,
        rays_per_field=7,
    )
    _collimate_and_lock(state, 0)

    # The pinhole goes where the first lens alone focuses the beam, inside the locked gap.
    focus_bench = replace(state, elements=[first])
    pinhole = apertures.make_aperture(focusing.focus_z(focus_bench), PINHOLE_DIAMETER_MM)
    pinhole.locked_to_next = True
    state.elements.insert(1, pinhole)
    return state


def _catalogue_lens(part_number: str, flipped: bool = False) -> PlacedLens:
    """A catalogue lens at FIRST_LENS_Z_MM, turned round if ``flipped``."""
    lens = make_lens(thorlabs.load_lenses()[part_number], FIRST_LENS_Z_MM)
    if flipped:
        bench = OpticalState(elements=[lens])
        assemblies.flip_lens(bench, 0)
    return lens


def _front_focal_distance_mm(state: OpticalState) -> float:
    """From the front focal point of the lenses to the first lens's front vertex (mm)."""
    ffd = compute_annotations(state).length("ffd")
    assert ffd is not None  # lenses with a focal length have a front focal point
    return ffd.end_z_mm - ffd.start_z_mm


def _collimate_and_lock(
    state: OpticalState, element_index: int, measure_after_element_index: int | None = None
) -> None:
    """Set the gap behind an element so that the light leaving the lenses is parallel, and
    lock it."""
    result = gap_optimisation.optimise_gap(
        state,
        element_index,
        gap_optimisation.COLLIMATE,
        consider_flips=False,
        measure_after_element_index=measure_after_element_index,
    )
    gap_optimisation.apply_optimisation(state, result, lock=True)


# The examples offered in the GUI, by the name shown in the menu.
EXAMPLES: dict[str, Callable[[], OpticalState]] = {
    "Galilean beam expander": galilean_beam_expander,
    "Galilean telescope": galilean_telescope,
    "Keplerian telescope": keplerian_telescope,
    "4f scan system": scan_relay,
    "Spatial filter beam expander": spatial_filter_expander,
    "Basic microscope": basic_microscope,
}
