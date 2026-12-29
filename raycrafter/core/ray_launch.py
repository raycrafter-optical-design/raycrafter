"""The rays of each field (beam), generated here and handed to Optiland to trace.

Optiland can generate rays itself from an object, an entrance pupil and a list of field
angles, but all of those belong to the whole system. Our fields each have their own
diameter, angle, vergence, offset and wavelength, so instead we build the Optiland system
once and launch every field's rays ourselves. This is also fast: all the fields can be traced
together (see ``join_rays``). The MTF is the exception: it needs Optiland's own pupil model
(see ``optic_builder.build_optic_for_beam``).

``launch_rays`` and ``launch_fields`` are the way in. A field's rays are launched as it is
described (``field_launch``), or, when the fields fill the aperture stop
(``raycrafter.core.stop``), aimed at it (``stop_aiming``), starting from what an earlier
launch left (``aim_memory``).
"""

from __future__ import annotations

from typing import cast

import numpy as np
from optiland.optic import Optic
from optiland.rays import RealRays

from raycrafter.core import aiming, obstructions, scanners
from raycrafter.core.aim_memory import AimMemory, ChiefMemory
from raycrafter.core.compiled_trace import trace_through
from raycrafter.core.field_launch import launch_as_described, local_z
from raycrafter.core.optic_apertures import obstructions_seen_through
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.scanner_optiland import SCAN_ANGLES_ATTRIBUTE
from raycrafter.core.state import AnyField, EvaluatedState, OpticalState
from raycrafter.core.stop import aiming_design, filled_stop
from raycrafter.core.stop_aiming import Aim, light_key


def launch_rays(
    state: OpticalState,
    light: AnyField,
    optic: Optic,
    pupil_x: np.ndarray,
    pupil_y: np.ndarray,
    chiefs: ChiefMemory | None = None,
) -> RealRays:
    """Optiland rays for one field of either kind, as ``launch_fields`` launches them.

    ``chiefs`` keeps the field's chief ray between launches (see ``ChiefMemory``)."""
    return launch_fields_reporting(state, [light], optic, pupil_x, pupil_y, chiefs=chiefs)[0][0]


def launch_fields(
    state: OpticalState,
    lights: list[AnyField],
    optic: Optic,
    pupil_x: np.ndarray,
    pupil_y: np.ndarray,
    memory: AimMemory | None = None,
) -> list[RealRays]:
    """Optiland rays for several fields of one kind, each with the same pupil points.

    The fields fill the stop if the design says so (they are then aimed together, which is
    far faster than one at a time); otherwise each is launched as it is described
    (``launch_beam`` or ``launch_from_point``).

    Parameters
    ----------
    state : OpticalState
        The bench.
    lights : list of BeamField, or list of ObjectPoint
        The fields; they need not be those of the bench.
    optic : optiland.optic.Optic
        The system built from ``state``.
    pupil_x, pupil_y : numpy.ndarray
        Normalised pupil coordinates of the rays (see ``pupil_points``).
    memory : AimMemory, optional
        When aiming: start from the solution remembered for such a launch, and remember
        this one.

    Returns
    -------
    list of optiland.rays.RealRays
        One set for each field, in order.
    """
    return launch_fields_reporting(state, lights, optic, pupil_x, pupil_y, memory)[0]


def launch_fields_reporting(
    state: OpticalState,
    lights: list[AnyField],
    optic: Optic,
    pupil_x: np.ndarray,
    pupil_y: np.ndarray,
    memory: AimMemory | None = None,
    chiefs: ChiefMemory | None = None,
    draw_guide_beams: bool = False,
    drawn_in: slice | None = None,
    effort: aiming.AimingEffort = aiming.EXACT,
) -> tuple[list[RealRays], list[int]]:
    """As ``launch_fields``, also saying which fields could not fill the stop.

    ``draw_guide_beams`` is for drawing only: with a light guide set to ``GuideRays.DIRECTIONS``
    the points launch as its beams (``_launch_guide_beam``). Never set for an analysis.

    ``drawn_in`` picks the pupil points of rays that stand for a beam's width (a drawn fan,
    marginal rays): where a scanner's face with corners cuts a beam they are drawn in to its edge
    (``scanners.pupil_drawn_in_to_face``), so that none is launched beside it (#507).

    ``chiefs`` (not with ``memory``) keeps the fields' chief rays for the next launch of the
    same fields (see ``ChiefMemory``). ``effort`` is how hard a launch from ``memory`` tries for
    rays that could not be aimed the last time.

    Returns
    -------
    rays : list of optiland.rays.RealRays
        One set for each field, in order.
    unaimable : list of int
        The positions in ``lights`` of fields that were to fill the stop but cannot, and are
        launched as described.
    """
    aimed_by, aim_optic = _aiming(state, optic)
    stop = filled_stop(aimed_by)
    if stop is None:
        as_described = [
            launch_as_described(
                state,
                light,
                optic,
                *_drawn_in(state, light, pupil_x, pupil_y, drawn_in),
                draw_guide_beams,
            )
            for light in lights
        ]
        return as_described, []
    aim = Aim(aimed_by, lights, aim_optic, stop)

    def unaimable() -> list[int]:
        return [number for number, aimable in enumerate(aim.aimable) if not aimable]

    if memory is None:
        launched = aim.launch(pupil_x, pupil_y, chiefs)
    else:
        memory.launches += 1
        key = (stop.element_index, aim.beams, len(lights), pupil_x.size)
        last = memory.recall(key, pupil_x, pupil_y)
        from_last = None if last is None else aim.launch_again(last, effort)
        # With nothing to start from, or a start that led nowhere, aim afresh, from the maps
        # of the last fresh aiming of these fields if there was one.
        if from_last is None:
            keys = [light_key(stop, aim.beams, light) for light in lights]
            known = {
                number: memory.maps[key] for number, key in enumerate(keys) if key in memory.maps
            }
            # The chief rays found are kept in the memory, for the launches of single fields
            # on this same system that may follow (a cut spot's pupil probed, ``pupil_fit``).
            launched = aim.launch(pupil_x, pupil_y, ChiefMemory(memory), maps=known)
            memory.keep_maps({keys[number]: fitted for number, fitted in aim.maps.items()})
        else:
            launched = from_last
        if aim.solution is not None:
            memory.solutions[key] = aim.solution
    if aim_optic is not optic:
        _move_to_optic(launched, local_z(state, optic, 0.0) - local_z(aimed_by, aim_optic, 0.0))
    return launched, unaimable()


def _drawn_in(
    state: OpticalState,
    light: AnyField,
    pupil_x: np.ndarray,
    pupil_y: np.ndarray,
    which: slice | None,
) -> tuple[np.ndarray, np.ndarray]:
    """The pupil points, those of the rays ``which`` drawn in to the edge of a scanner's face
    (``launch_fields_reporting``)."""
    if which is None:
        return pupil_x, pupil_y
    moved_x, moved_y = scanners.pupil_drawn_in_to_face(state, light, pupil_x[which], pupil_y[which])
    pupil_x, pupil_y = np.array(pupil_x, dtype=float), np.array(pupil_y, dtype=float)
    pupil_x[which], pupil_y[which] = moved_x, moved_y
    return pupil_x, pupil_y


def _aiming(state: OpticalState, optic: Optic) -> tuple[OpticalState, Optic]:
    """The design that aims the fields (``stop.aiming_design``) and its Optiland system:
    ``state`` and ``optic`` themselves, unless ``state`` is cut off at its evaluation plane in
    front of the stop the fields fill (#245). The whole design's system is then built once and
    kept on the cut-off state."""
    aimed_by = aiming_design(state)
    if aimed_by is state:
        return state, optic
    assert isinstance(state, EvaluatedState)  # only a cut-off design is aimed by another
    if state.whole_optic is None:
        state.whole_optic = build_optic(aimed_by)
    return aimed_by, cast(Optic, state.whole_optic)


def _move_to_optic(bundles: list[RealRays], shift_mm: float) -> None:
    """Move launched rays along z by ``shift_mm``: from the local z of the system that aimed
    them to that of the system that traces them (the same plane of the bench). Nothing moves
    while both start at the same surface, as they do when the evaluation plane is behind the
    first lens."""
    if shift_mm == 0.0:
        return
    for rays in bundles:
        rays.z = rays.z + shift_mm


def unaimable_fields(state: OpticalState, optic: Optic) -> list[int]:
    """The numbers of the bench's fields that cannot fill the stop, and so are launched as
    described. Empty if the fields are not asked to fill it."""
    aimed_by, aim_optic = _aiming(state, optic)
    stop = filled_stop(aimed_by)
    if stop is None:
        return []
    aim = Aim(aimed_by, state.fields, aim_optic, stop)
    aim.find_chiefs()
    return [number for number, aimable in enumerate(aim.aimable) if not aimable]


def join_rays(bundles: list[RealRays]) -> RealRays:
    """One set of rays holding all those of ``bundles``, in order, so one trace does for all.

    A trace costs much the same for a few rays as for hundreds, so tracing the bundles
    together is far faster than one at a time. Each ray keeps its own wavelength.
    """
    names = ("x", "y", "z", "L", "M", "N", "i", "w")
    joined = {name: np.concatenate([getattr(rays, name) for rays in bundles]) for name in names}
    together = RealRays(
        x=joined["x"],
        y=joined["y"],
        z=joined["z"],
        L=joined["L"],
        M=joined["M"],
        N=joined["N"],
        intensity=joined["i"],
        wavelength=joined["w"],
    )
    _join_scan_angles(together, bundles)
    return together


def _join_scan_angles(together: RealRays, bundles: list[RealRays]) -> None:
    """Give the joined rays the scan angles of the bundles (0, at rest, where one has none)."""
    tagged = [getattr(rays, SCAN_ANGLES_ATTRIBUTE, None) or {} for rays in bundles]
    element_ids = sorted({key for angles in tagged for key in angles})
    if not element_ids:
        return
    joined = {
        element_id: np.concatenate(
            [
                angles.get(element_id, np.zeros(np.size(rays.x)))
                for angles, rays in zip(tagged, bundles, strict=True)
            ]
        )
        for element_id in element_ids
    }
    setattr(together, SCAN_ANGLES_ATTRIBUTE, joined)


def trace_rays(optic: Optic, rays: RealRays) -> RealRays:
    """Trace launched rays through the system to the image plane, and return them.

    Optiland keeps the per-surface positions of the most recent trace on its surfaces (read
    by ``analysis._ray_paths``), so read those before tracing anything else.
    """
    trace_through(optic, rays)
    return rays


def trace_reference_rays(optic: Optic, rays: RealRays) -> RealRays:
    """As ``trace_rays``, with the system's obstructions blocking nothing: for chief rays and
    the other rays that are references, not light (``optic_apertures.obstructions_seen_through``,
    #374)."""
    with obstructions_seen_through(optic):
        trace_through(optic, rays)
    return rays


def reference_copy(state: OpticalState, rays: RealRays, chosen: np.ndarray) -> RealRays | None:
    """A copy of the chosen rays (indices), with their scan angles, to trace as references
    (``trace_reference_rays``: chief rays, which an obstruction must not stop, #374) beside the
    trace of all of them; None if the design has no obstruction, as their own trace is then
    the same. Take it before ``rays`` are traced."""
    if not obstructions.has_obstructions(state):
        return None
    copied = RealRays(
        *(np.asarray(getattr(rays, name))[chosen] for name in "xyzLMN"),
        intensity=np.asarray(rays.i)[chosen],
        wavelength=np.asarray(rays.w)[chosen],
    )
    angles = getattr(rays, SCAN_ANGLES_ATTRIBUTE, None)
    if angles:
        setattr(
            copied, SCAN_ANGLES_ATTRIBUTE, {key: value[chosen] for key, value in angles.items()}
        )
    return copied
