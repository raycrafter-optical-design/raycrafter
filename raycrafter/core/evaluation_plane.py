"""The evaluation plane (EP, #245): the plane the image-plane analyses are worked out at.

By default it is the image plane and nothing changes. Once it is made separate
(``OpticalState.evaluation_plane_separate``) it can sit anywhere along the axis behind the first
lens, also behind the image plane, and the analyses that follow it (spot, through-focus, PSF,
MTF, ray fan, field curvature and the rest; agent_docs/bench.md) show what the light is doing
there. Behind the image plane the light is shown as it would go on with nothing there.

Those analyses are given the design cut off at the plane (``evaluated_state``), an
``EvaluatedState``:

- the elements wholly in front of the plane are kept; those behind it are left out, apertures
  included, as the light has not reached them yet. An element whose back is on the plane counts
  as in front of it;
- its image plane is the evaluation plane: flat, in the medium of the gap it is in, with no
  detector and no clear opening (those stay with the real image plane);
- a design with build errors (``perturbation.PerturbedState``, the tolerance analysis's builds)
  keeps its misalignments, for the lenses kept;
- it keeps a link to the whole design. Where the fields fill a stop behind the plane (an
  objective's back aperture, say), that stop still sets the pupil: the rays are aimed by the
  whole design and then traced through the cut-off one (``stop.aiming_design``,
  ``ray_launch.launch_fields``), so exactly the same light is traced as in the whole design, up
  to the plane.

z is along the unfolded axis, as everywhere else, so a plane between fold mirrors needs nothing
special. Where the light is collimated at the plane, the analyses treat it as a collimated
output, as they would at the image plane.

Editing rules (``set_evaluation_plane`` refuses with a ``ValueError``; nothing else does):

- the plane must be in a gap, not inside a lens (between its surfaces);
- it must be behind the first lens (in front of it there is nothing to evaluate);
- it keeps its z when anything else moves, as the source plane does. Where an edit leaves it
  inside a lens or in front of the first lens's back, it is used (and drawn) at the nearest
  place that is allowed (``allowed_evaluation_z``), and goes back to its
  own z once that is free again.

It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import fields

from raycrafter.core.perturbation import PerturbedEvaluatedState
from raycrafter.core.state import (
    ON_PLANE_TOLERANCE_MM,
    EvaluatedState,
    OpticalState,
    PlacedLens,
)


def evaluation_z(state: OpticalState) -> float | None:
    """z (mm) of the evaluation plane in use, or None while it is the image plane (not
    separate, never placed, or no lens on the bench). See ``allowed_evaluation_z`` for where it
    goes when an edit has left its own z where it may not be."""
    if (
        not state.evaluation_plane_separate
        or state.evaluation_z is None
        or not state.focusing_elements
    ):
        return None
    return allowed_evaluation_z(state, state.evaluation_z)


def allowed_evaluation_z(state: OpticalState, z_mm: float) -> float:
    """The nearest z (mm) to ``z_mm`` where the evaluation plane may be: not in front of the
    back of the first lens and not inside a lens (it goes to the nearer face). The bench must
    have a lens."""
    z_mm = max(z_mm, state.focusing_elements[0].back_z)
    lens = lens_around(state, z_mm)
    if lens is not None:
        z_mm = lens.z if z_mm - lens.z <= lens.back_z - z_mm else lens.back_z
    return z_mm


def lens_around(state: OpticalState, z_mm: float) -> PlacedLens | None:
    """The lens whose surfaces ``z_mm`` lies between, if any."""
    for lens in state.lenses:
        if lens.z + ON_PLANE_TOLERANCE_MM < z_mm < lens.back_z - ON_PLANE_TOLERANCE_MM:
            return lens
    return None


def check_evaluation_z(state: OpticalState, z_mm: float) -> None:
    """Say why the evaluation plane cannot be put at ``z_mm``, if it cannot.

    Raises
    ------
    ValueError
        With the reason: no lens on the bench, z not a number, in front of the back of the first
        lens or inside a lens.
    """
    if not state.focusing_elements:
        raise ValueError("Put a lens on the bench first: the evaluation plane goes behind one")
    if not math.isfinite(z_mm):
        raise ValueError(f"The evaluation plane needs a z in mm, not {z_mm}")
    lens = lens_around(state, z_mm)
    if lens is not None:
        raise ValueError(
            f"z = {z_mm:.2f} mm is inside {lens.name} (from {lens.z:.2f} to {lens.back_z:.2f} "
            "mm): the evaluation plane must be in a gap between elements"
        )
    first_back_z = state.focusing_elements[0].back_z
    if z_mm < first_back_z - ON_PLANE_TOLERANCE_MM:
        raise ValueError(
            f"The evaluation plane must be behind the first lens (z at least {first_back_z:.2f} "
            "mm): in front of it the light is as the fields describe it"
        )


def set_evaluation_plane(state: OpticalState, z_mm: float) -> None:
    """Put the evaluation plane at ``z_mm`` and make it separate from the image plane.

    Raises
    ------
    ValueError
        If it may not go there (``check_evaluation_z``). Nothing is changed then.
    """
    check_evaluation_z(state, z_mm)
    # A z on the plane's limits within the tolerance is put exactly on them.
    state.evaluation_z = allowed_evaluation_z(state, float(z_mm))
    state.evaluation_plane_separate = True


def separate_evaluation_plane(state: OpticalState) -> float:
    """Make the evaluation plane separate from the image plane, where it last was (or, the first
    time, half-way from the back of the first lens to the image plane, out of any lens).

    Returns
    -------
    float
        Its z in use (mm).

    Raises
    ------
    ValueError
        If there is no lens on the bench.
    """
    if not state.focusing_elements:
        raise ValueError("Put a lens on the bench first: the evaluation plane goes behind one")
    if state.evaluation_z is None:
        middle_z = 0.5 * (state.focusing_elements[0].back_z + state.image_z)
        state.evaluation_z = allowed_evaluation_z(state, middle_z)
    state.evaluation_plane_separate = True
    z_mm = evaluation_z(state)
    assert z_mm is not None  # separate, placed, with a lens
    return z_mm


def couple_evaluation_plane(state: OpticalState) -> None:
    """Make the evaluation plane the image plane again. Its own z is kept, so that separating it
    again puts it back."""
    state.evaluation_plane_separate = False


def evaluated_state(state: OpticalState) -> OpticalState:
    """The design the analyses that follow the evaluation plane are given: the state itself
    while the plane is the image plane, else the design cut off at the plane (``cut_off``).

    Already cut off, a state is returned as it is.
    """
    if isinstance(state, EvaluatedState):
        return state
    z_mm = evaluation_z(state)
    return state if z_mm is None else cut_off(state, z_mm)


def cut_off(whole: OpticalState, z_mm: float) -> EvaluatedState:
    """The design ``whole`` ends at a flat image plane at ``z_mm`` (see the module docstring).

    The elements are shared with ``whole``, not copied: the result is for analyses, which do not
    change it. A ``PerturbedState`` keeps the misalignments of the lenses that are kept.
    """
    values = {each.name: getattr(whole, each.name) for each in fields(OpticalState) if each.init}
    values.update(
        elements=[
            element for element in whole.elements if element.back_z <= z_mm + ON_PLANE_TOLERANCE_MM
        ],
        image_z=z_mm,
        image_tangential_radius_mm=math.inf,
        image_sagittal_radius_mm=math.inf,
        image_conic=0.0,
        image_aspheric_coefficients=(),
        image_semi_aperture_mm=None,
        image_gap_locked=False,
        detector=None,
        imported_from=None,
        evaluation_plane_separate=False,
        evaluation_z=None,
        return_passes=[],  # the light may be cut off on its way back
    )
    misalignments = getattr(whole, "misalignments", None)
    if misalignments is None:
        return EvaluatedState(**values, whole_design=whole)
    kept = {element.element_id for element in values["elements"]}
    return PerturbedEvaluatedState(
        **values,
        whole_design=whole,
        misalignments={id_: each for id_, each in misalignments.items() if id_ in kept},
    )


def evaluation_plane_text(state: OpticalState) -> str:
    """What the plots that follow the evaluation plane say while it is separate, e.g. "at the
    evaluation plane, z = 212.4 mm"; "" while it is the image plane."""
    if isinstance(state, EvaluatedState):
        z_mm: float | None = state.image_z
    else:
        z_mm = evaluation_z(state)
    return "" if z_mm is None else f"at the evaluation plane, z = {z_mm:.1f} mm"
