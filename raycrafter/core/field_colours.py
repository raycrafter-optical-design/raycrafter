"""What colour each field is drawn in, by a rule for the whole design or by the user's choice.

The rule is ``OpticalState.colour_rule``:

- wavelength (the default): each field is the colour of its wavelength;
- angle: fields at different beam angles (or, for object points, positions) take different
  colours from ``palette.FIELD_COLOURS``, and equal ones share a colour; with scanners, the
  angle of the one that spreads the beams in the side view counts too (``_ruled_values``);
- offset: the same by beam offset; not for object points, which have none;
- custom ("My choice" in the window): each field's own ``colour``, or its wavelength's.

Under a rule, the colours follow the values as they change, and the fields' own colours are
not used. Colours are assigned in the order the values first appear in the list of fields, so
they stay put while a value is dragged past another.

While ``OpticalState.colour_rule_automatic`` is on (the default of a new design), the rule
follows the fields (``update_automatic_rule``, run after every edit of the fields, #284): by
angle (or position) when there are several of those and one wavelength, by wavelength
otherwise. Once the bench has several wavelengths and several angles at once, it colours by
wavelength and stops for good, as no one rule is then the right one (Rob: "If the user
starts to add wavelengths then it should switch to colour coding by wavelength. Once both
wavelength and angle are on the bench the software no longer switches automatically").
The user's choice of a rule or a colour switches it off too;
``set_colour_rule(state, "auto")`` switches it on again. A design that arrives with several
of both (a ZMX import, an example) keeps the rule it was made with (``start_automatic_rule``).
"""

from __future__ import annotations

from raycrafter import palette
from raycrafter.core import scanners
from raycrafter.core.state import BeamField, ColourRule, OpticalState

# What ``set_colour_rule`` is given to switch automatic colouring on (not a ``ColourRule``).
AUTOMATIC = "auto"

# Values that agree to this many decimal places count as equal, and so share a colour.
EQUAL_VALUE_DECIMALS = 6


def field_colours(state: OpticalState) -> list[str]:
    """The hex colour each field is drawn in, in the order of ``state.fields``."""
    if state.colour_rule == ColourRule.WAVELENGTH:
        return [palette.wavelength_colour(light.wavelength_nm) for light in state.fields]
    if state.colour_rule == ColourRule.CUSTOM:
        return [
            light.colour
            if light.colour is not None
            else palette.wavelength_colour(light.wavelength_nm)
            for light in state.fields
        ]
    return _coloured_apart(_ruled_values(state, state.colour_rule))


def scan_colours(state: OpticalState, number: int) -> list[str]:
    """The colour of each field by the "angle" rule, with the angle of the scanner ``number``
    (among ``scanners.scanning_mirrors``) counted: for a picture of that scanner's sweep."""
    return _coloured_apart(_ruled_values(state, ColourRule.ANGLE, number))


def _coloured_apart(values: list[tuple[float, ...]]) -> list[str]:
    """A colour for each value, equal ones sharing it, in the order they first appear."""
    distinct_values = list(dict.fromkeys(values))
    return [palette.field_colour(distinct_values.index(value)) for value in values]


def available_rules(state: OpticalState) -> list[ColourRule]:
    """The colour rules that suit the design's kind of field."""
    return [
        rule for rule in ColourRule if not (rule == ColourRule.OFFSET and state.has_finite_object)
    ]


def update_automatic_rule(state: OpticalState) -> None:
    """Let the colour rule follow the fields, if it is automatic (#284).

    One wavelength and several angles (several positions, for object points): colour by angle.
    Otherwise (several wavelengths and one angle, or one of each): by wavelength. With several
    of both, by wavelength, and automatic colouring is switched off for good: the wavelengths
    just added are told apart, whatever the order the values were set in. Call this after any
    edit of the fields: their number, their angles or positions, their wavelengths, the scan
    mirror's angles. Nothing happens while the rule is not automatic.
    """
    if not state.colour_rule_automatic:
        return
    several_wavelengths, several_angles = _several_wavelengths_and_angles(state)
    if several_wavelengths and several_angles:
        state.colour_rule_automatic = False
    wanted = (
        ColourRule.ANGLE if several_angles and not several_wavelengths else ColourRule.WAVELENGTH
    )
    if wanted != state.colour_rule:
        _use_rule(state, wanted)


def start_automatic_rule(state: OpticalState) -> None:
    """Apply the automatic rule to a design just made (a ZMX import, an example), if it is on.

    As ``update_automatic_rule``, except that a design with several wavelengths and several
    angles keeps the rule it was made with (an import colours those by angle), as nothing was
    added to it; automatic colouring is then off.
    """
    if state.colour_rule_automatic and all(_several_wavelengths_and_angles(state)):
        state.colour_rule_automatic = False
    update_automatic_rule(state)


def _several_wavelengths_and_angles(state: OpticalState) -> tuple[bool, bool]:
    """Whether the fields have several wavelengths, and several angles (or positions)."""
    wavelengths = {round(light.wavelength_nm, EQUAL_VALUE_DECIMALS) for light in state.fields}
    angles = set(_ruled_values(state, ColourRule.ANGLE))
    return len(wavelengths) > 1, len(angles) > 1


def set_colour_rule(state: OpticalState, rule: str) -> None:
    """Colour the fields by a rule, or switch to the user's own choice of colours.

    Switching to ``ColourRule.CUSTOM`` keeps the colours the fields are showing. Choosing
    any other rule discards the fields' own colours. Choosing a rule switches automatic
    colouring off (#284), but ``"auto"`` (``AUTOMATIC``) switches it on again and applies it
    now (``update_automatic_rule``): it switches itself off again, colouring by wavelength,
    if the bench has several wavelengths and several angles.

    Raises
    ------
    ValueError
        If there is no such rule, or it is "offset" and the fields are object points.
        Nothing is changed then.
    """
    if rule == AUTOMATIC:
        state.colour_rule_automatic = True
        update_automatic_rule(state)
        return
    if rule not in list(ColourRule):
        allowed = ", ".join(repr(str(known)) for known in [AUTOMATIC, *ColourRule])
        raise ValueError(f"The colour rule must be one of {allowed}, not {rule!r}")
    rule = ColourRule(rule)
    if rule not in available_rules(state):
        raise ValueError("Object points have no offset to be coloured by")
    state.colour_rule_automatic = False
    _use_rule(state, rule)


def _use_rule(state: OpticalState, rule: ColourRule) -> None:
    """Colour the fields by a rule, leaving ``colour_rule_automatic`` as it is."""
    if rule == ColourRule.CUSTOM:
        if state.colour_rule != ColourRule.CUSTOM:
            for light, colour in zip(state.fields, field_colours(state)):
                light.colour = colour
    else:
        for light in state.fields:
            light.colour = None
    state.colour_rule = rule


def set_field_colour(state: OpticalState, field_index: int, colour: str | None) -> None:
    """Give one field a colour of the user's choice, or that of its wavelength (None).

    This switches the design to ``ColourRule.CUSTOM``, in which the other fields keep the
    colours they are showing, and switches automatic colouring off. Nothing changes if a
    wavelength colour is asked for while the fields are already coloured by wavelength.

    Raises
    ------
    IndexError
        If there is no such field.
    ValueError
        If the colour is not written as ``#rrggbb``.
    """
    if not 0 <= field_index < len(state.fields):
        raise IndexError(f"There is no field {field_index}")
    if colour is not None and not palette.is_hex_colour(colour):
        raise ValueError(f"A colour must be written like '#ff8800', not {colour!r}")
    if colour is None and state.colour_rule == ColourRule.WAVELENGTH:
        return
    set_colour_rule(state, ColourRule.CUSTOM)
    state.fields[field_index].colour = colour


def _ruled_values(
    state: OpticalState, rule: ColourRule, scanner: int | None = None
) -> list[tuple[float, ...]]:
    """The value of each field that the "angle" or "offset" rule colours it by.

    With scanners on the bench, "angle" adds the angle of the one that spreads the beams in the
    side view (``scanners.drawn_number``), so that beams seen apart there differ in colour. That
    need not be the fast scanner: a close-coupled pair's fast mirror scans across the view. Other
    scanners' angles are left out: fields that differ only in them share a colour. ``scanner``
    counts another scanner's angle instead.
    """
    drawn = scanner
    if drawn is None and scanners.has_scanners(state):
        drawn = scanners.drawn_number(state)
    values = []
    for light in state.fields:
        value: tuple[float, ...]
        if not isinstance(light, BeamField):
            value = (light.height_x_mm, light.height_y_mm)  # "angle" means position here
        elif rule == ColourRule.OFFSET:
            value = (light.offset_mm, light.offset_x_mm)
        else:
            value = (light.angle_deg, light.angle_x_deg)
        if drawn is not None and rule == ColourRule.ANGLE and light.scan_angles_deg:
            value += (light.scan_angles_deg[drawn],)
        values.append(tuple(round(each, EQUAL_VALUE_DECIMALS) for each in value))
    return values


def wavelength_colours(state: OpticalState) -> dict[float, str]:
    """Each wavelength of the fields (nm) and its colour, as the first field at it has it: for
    a light guide, whose points are its wavelengths' colours (#330)."""
    colour_of: dict[float, str] = {}
    for light, colour in zip(state.fields, field_colours(state), strict=True):
        colour_of.setdefault(light.wavelength_nm, colour)
    return colour_of
