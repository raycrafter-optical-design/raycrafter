"""A fingerprint of a design: the same for two designs that send the light the same way (#593).

A result that was worked out for a design (the gaps ``gap_search`` found) may be used for it only
while the fingerprint is the same. Everything in the design's state counts unless it is named here
or in ``OpticalState.optics_alone``, so whatever is added to a design later counts from the
start. ``whole_fingerprint`` leaves nothing out. It has no Qt code.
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
    text = json.dumps([plain_values(state_to_dict(optics)), passes], sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def whole_fingerprint(state: OpticalState) -> str:
    """The fingerprint of everything in a design, as text.

    For a result that may rest on more than the path of the light: the coatings, the tissue phantom,
    the back aperture, which gaps are locked, names. Only what elements are called inside the program
    does not count, as they are given new ones each time a design is made or read.
    """
    return fingerprint_of_plain(state_to_dict(state))


def fingerprint_of_plain(plain: Mapping) -> str:
    """``whole_fingerprint`` of a design that is plain data already (``state_to_dict``)."""
    places = {
        element["element_id"]: f"element {index}" for index, element in enumerate(plain["elements"])
    }
    text = json.dumps(plain_values(_placed(plain, places)), sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _placed(value: object, places: Mapping[str, str]) -> object:
    """A value with each element's id replaced by its place."""
    if isinstance(value, Mapping):
        return {
            places.get(str(key), str(key)): _placed(each, places) for key, each in value.items()
        }
    if isinstance(value, Sequence) and not isinstance(value, str):
        return [_placed(each, places) for each in value]
    return places.get(value, value) if isinstance(value, str) else value


def plain_values(value: object) -> object:
    """A value as JSON has it, its numbers rounded to DIGITS."""
    if isinstance(value, Mapping):
        return {str(key): plain_values(each) for key, each in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, str):
        return [plain_values(each) for each in value]
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{value + 0.0:.{DIGITS}g}"  # (-0 is 0)
    return value
