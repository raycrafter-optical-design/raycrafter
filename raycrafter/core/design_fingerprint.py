"""A fingerprint of a design: the same for two designs that send the light the same way (#593).

A result that was worked out for a design (the gaps ``gap_search`` found) may be used for it only
while the fingerprint is the same. Everything in the design's state counts unless it is named here
or in ``OpticalState.optics_alone``, so whatever is added to a design later counts from the
start. It has no Qt code.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import replace

from raycrafter.core.state import ColourRule, OpticalState, state_to_dict

DIGITS = 9  # numbers that agree to so many are the same: a lens moved away and back is where it was


def design_fingerprint(state: OpticalState) -> str:
    """The fingerprint of a design, as text.

    What does not count is what changes no optics (``OpticalState.optics_alone``: names, the
    detector, the tolerances and so on), and the colours of the fields, which gaps are locked, which
    elements form an assembly, and what elements are called inside the program. What a return
    pass does with a gap does count.
    """
    places = {element.element_id: index for index, element in enumerate(state.elements)}
    optics = state.optics_alone()
    guide = optics.light_guide
    optics = replace(
        optics,
        elements=[
            replace(element, element_id="", assembly_id=None, locked_to_next=False)
            for element in optics.elements
        ],
        fields=[replace(light, colour=None) for light in optics.fields],
        colour_rule=ColourRule.WAVELENGTH,
        next_assembly_id=1,
        image_gap_locked=False,
        source_gap_locked=False,
        light_guide=None if guide is None else replace(guide, light_before=None),
    )
    passes = [(places.get(each.mirror_id), each.element_count) for each in state.return_passes]
    text = json.dumps([_plain(state_to_dict(optics)), passes], sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _plain(value: object) -> object:
    """A value as JSON has it, its numbers rounded to DIGITS."""
    if isinstance(value, Mapping):
        return {str(key): _plain(each) for key, each in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, str):
        return [_plain(each) for each in value]
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{value + 0.0:.{DIGITS}g}"  # (-0 is 0)
    return value
