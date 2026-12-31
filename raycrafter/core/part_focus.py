"""Focusing a bought part on the bench for the light that reaches it (#628): a beam expander's ring is
turned until the selected beam leaves parallel, also behind a lens that makes the beam converge.

How a part is focused is its kind's (``InstrumentKind.collimated_inputs``); this module measures the
light on the bench. It has no Qt code.
"""

from __future__ import annotations

import numpy as np

from raycrafter.core import instruments
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import launch_rays, trace_rays
from raycrafter.core.state import InstrumentInput, OpticalState

PUPIL_SHARE = 0.7  # the rays compared with the middle one: between the beam's middle and its edge
# Light this near parallel (1/mm: from 100 km away) is taken as parallel, not as rounding errors
LEAST_CONVERGENCE_PER_MM = 1e-8


def arriving_convergence_per_mm(state: OpticalState, element_index: int) -> float:
    """How strongly the selected beam converges where it meets an element: 1 / the distance (1/mm)
    to where it would focus; negative if it diverges, 0 if it is parallel.

    Raises
    ------
    ValueError
        If the beam does not get there.
    """
    optic = build_optic(state)
    x = PUPIL_SHARE * np.array([0.0, 1.0, -1.0, 0.0, 0.0])
    y = PUPIL_SHARE * np.array([0.0, 0.0, 0.0, 1.0, -1.0])
    trace_rays(optic, launch_rays(state, state.selected_field, optic, x, y))
    surface, _last = state.surface_range(element_index)
    traced = optic.surfaces

    def rows(names: str, number: int) -> np.ndarray:
        return np.column_stack(
            [np.asarray(getattr(traced, name)[number], dtype=float) for name in names]
        )

    # A ray's direction is recorded as it leaves a surface, so the one in front has what arrives here
    points, directions = rows("xyz", surface), rows("LMN", surface - 1)
    middle = directions[0]
    apart = points[1:] - points[0]
    across = apart - np.outer(apart @ middle, middle)
    turned = directions[1:] - middle
    convergence = -float(np.sum(across * turned) / np.sum(across**2))
    if not np.isfinite(convergence):
        raise ValueError("The selected beam does not reach it")
    return 0.0 if abs(convergence) < LEAST_CONVERGENCE_PER_MM else convergence


def collimated_inputs(
    state: OpticalState, element_index: int
) -> tuple[dict[str, InstrumentInput], str]:
    """The inputs of the part that an element belongs to, focused so that the selected beam leaves it
    parallel; and why that is not quite reached ("" if it is).

    Raises
    ------
    ValueError
        If the part has no focus, or the beam does not reach it.
    """
    instrument = instruments.instrument_of(state, element_index)
    kind = instruments.kind_of(instrument.kind)
    if kind.collimated_inputs is None:
        raise ValueError(f"A {kind.title.lower()} has no focus to set")
    first = instruments.assemblies.assembly_indices(state, element_index)[0]
    convergence = arriving_convergence_per_mm(state, first)
    return kind.collimated_inputs(
        instrument.inputs, state.selected_field.wavelength_nm, convergence
    )
