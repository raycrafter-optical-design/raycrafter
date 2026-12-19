"""The fields a telescope sets up: on the axis and at the edge of what is seen (#459).

A telescope instrument (one whose kind has ``telescope_optics``) gives the bench two beam
positions each time it is placed or rebuilt (Rob, 2026-12-19): one on the axis and one at the
edge of the field, each at every wavelength the fields had. The fields the user had are
replaced, so changing the eyepiece moves the edge field with it.

**The edge.** Half the true field the user sees (``edge_field_deg``): the eyepiece's field stop
capped by the barrel's, or the barrel's alone with no eyepiece (the focal plane), and then
capped by the field the telescope lights fully (``TelescopeOptics.lit_field_mm``, the
Newtonian's and the SCT's), so that the edge beam is not vignetted by the telescope's design.
A telescope that lights no field (an SCT with a field of 0) gets the axis alone.

Object points, a scan mirror, scanners and a light guide make their own fields: then the
fields are left as they are. This module has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

from raycrafter.core import eyepieces
from raycrafter.core.instrument_kinds import InstrumentKind
from raycrafter.core.state import BeamField, InstrumentInput, OpticalState

SMALLEST_EDGE_DEG = 1e-6  # an edge closer to the axis than this is the axis


def edge_field_deg(kind: InstrumentKind, inputs: Mapping[str, InstrumentInput]) -> float:
    """The angle (degrees) of the edge of the field seen through a telescope, not beyond the
    field its design lights fully (module docstring).

    Parameters
    ----------
    kind : InstrumentKind
        A telescope kind (``telescope_optics`` set).
    inputs : mapping
        Its inputs, checked (``InstrumentKind.checked_inputs``).
    """
    assert kind.telescope_optics is not None
    scope = kind.telescope_optics(inputs)
    field_stop_mm = eyepieces.visible_field_stop_mm(inputs)
    if scope.lit_field_mm is not None:
        field_stop_mm = min(field_stop_mm, scope.lit_field_mm)
    return math.degrees(math.atan(0.5 * field_stop_mm / scope.focal_length_mm))


def set_telescope_fields(
    state: OpticalState, kind: InstrumentKind, inputs: Mapping[str, InstrumentInput]
) -> None:
    """Make the fields a beam on the axis and one at the telescope's edge
    (``edge_field_deg``), each at every wavelength of the fields now, in that order. Each takes
    the width and colour of the first field of its wavelength. The selected field becomes the
    one on the axis at the wavelength selected. Nothing changes for a kind that is no
    telescope, or a design whose fields something else makes (module docstring)."""
    if kind.telescope_optics is None or _fields_made_elsewhere(state):
        return
    angles_deg = [0.0]
    edge_deg = edge_field_deg(kind, inputs)
    if edge_deg > SMALLEST_EDGE_DEG:
        angles_deg.append(edge_deg)

    firsts: dict[float, BeamField] = {}  # the first field of each wavelength, in order
    for light in state.fields:
        assert isinstance(light, BeamField)  # not object points (``_fields_made_elsewhere``)
        firsts.setdefault(light.wavelength_nm, light)
    selected_wavelength_nm = state.selected_field.wavelength_nm

    state.fields = [
        BeamField(
            diameter_mm=first.diameter_mm,
            angle_deg=angle_deg,
            wavelength_nm=wavelength_nm,
            colour=first.colour,
            round_across_beam=first.round_across_beam,
        )
        for angle_deg in angles_deg
        for wavelength_nm, first in firsts.items()
    ]
    state.selected_field_index = list(firsts).index(selected_wavelength_nm)
    state.set_aside_fields = ()  # they belonged to the fields replaced


def _fields_made_elsewhere(state: OpticalState) -> bool:
    """True if the fields are object points or something else makes them: the scan mirror,
    a scanning mirror, a light guide."""
    return (
        state.has_finite_object
        or state.scan_mirror.enabled
        or state.light_guide is not None
        or any(light.scan_angles_deg for light in state.fields)
    )
