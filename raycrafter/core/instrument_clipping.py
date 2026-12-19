"""Which elements of an instrument clip the light the bench sends through it (#405, #408).

A scanner relay is sized from its inputs (the mirrors, then the lenses or OAPs for the whole
scan), but the beam it receives is the bench's: one wider than the first mirror, or a scan
whose edge the OAPs cannot hold, loses light inside the instrument with nothing to say so.
``clipping_results`` finds out by tracing: the rim of every field of the bench (at
``RIM_FRACTION`` of its pupil, ``RIM_RAY_COUNT`` rays around it, so every scan point of the
fields too), through the design as built, and for each element of the instrument the share of
those rays that is first lost there. Each element that loses any gives a warning, an
``InstrumentResult`` shown with the instrument's other results.

A kind is checked only if it names its elements (``InstrumentKind.element_roles``): an element
that is meant to block light (the shadow of a telescope's diagonal) is not a fault.

Rays lost in front of the instrument are not counted. A design that cannot be traced gives no
warning (its trouble is shown elsewhere). It has no Qt code.
"""

from __future__ import annotations

import numpy as np

from raycrafter.core.instrument_kinds import InstrumentKind, InstrumentResult
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import (
    join_rays,
    launch_fields_reporting,
    trace_rays,
)
from raycrafter.core.state import OpticalState

RIM_RAY_COUNT = 24  # around the rim of each field's pupil
# Just inside the rim: a beam exactly as wide as a mirror should pass it, not be called
# clipped because its edge ray lands on the mirror's edge, give or take rounding.
RIM_FRACTION = 0.999


def clipping_results(
    state: OpticalState, assembly_id: int, kind: InstrumentKind
) -> list[InstrumentResult]:
    """A warning for each element of the instrument that clips the rim of the bench's beams
    (module docstring), in the light's order; none if nothing clips or the kind names no
    elements.

    Each result's value is the share (0 to 1) of the rim rays reaching the instrument that are
    first lost at that element, its name "clipped_at_" and the element's role, e.g.
    "clipped_at_mirror_2".
    """
    if not kind.element_roles or not state.fields:
        return []
    indices = [
        index for index, element in enumerate(state.elements) if element.assembly_id == assembly_id
    ]
    if len(indices) != len(kind.element_roles):
        return []  # not as the kind builds it (a file edited by hand): nothing to name
    alive = _rays_alive(state)
    if alive is None:
        return []
    first_surface = state.surface_range(indices[0])[0]
    reaching = alive[first_surface - 1] if first_surface > 0 else alive[0]
    reaching_count = int(reaching.sum())
    if reaching_count == 0:
        return []
    warnings = []
    for role, index in zip(kind.element_roles, indices):
        first, last = state.surface_range(index)
        lost = 0
        for surface in range(first, last + 1):
            lost += int((alive[surface - 1] & ~alive[surface]).sum())
        if lost:
            share = lost / reaching_count
            warnings.append(
                InstrumentResult(
                    f"clipped_at_{role.replace(' ', '_')}",
                    f"clipped at {role}",
                    share,
                    display=f"{role} clips the beam",
                    warning=True,
                )
            )
    return warnings


def _rays_alive(state: OpticalState) -> np.ndarray | None:
    """Which rim rays of the bench's fields are still travelling at each surface (surfaces x
    rays); None if the design cannot be traced."""
    try:
        optic = build_optic(state)
        angles = np.linspace(0.0, 2.0 * np.pi, RIM_RAY_COUNT, endpoint=False)
        launched, _unaimable = launch_fields_reporting(
            state,
            state.fields,
            optic,
            RIM_FRACTION * np.cos(angles),
            RIM_FRACTION * np.sin(angles),
        )
        trace_rays(optic, join_rays(launched))
    except ValueError:
        return None  # e.g. no ray reaches the stop: the window says so elsewhere
    intensity = np.asarray(optic.surfaces.intensity, dtype=float)
    positions = np.asarray(optic.surfaces.x, dtype=float)
    return (intensity > 0.0) & np.isfinite(positions)
