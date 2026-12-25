"""System settings of a ZMX file that Optiland's reader passes over or reads as another one.

Each changes every number of the design, and the file would load without a word:

- the lens unit (``UNIT``): RayCrafter's lengths are mm, and the reader takes the file's numbers
  as they stand, so a file in inches would be a design 25.4 times too small. It is refused.
- an aperture given as the paraxial working F/# (``FNUM <value> 1``), which is read as the image
  space F/#. The two are the same for an object at infinity, not for one at a finite distance.
- a telecentric object space (``FTYP``'s second number), whose chief rays Zemax launches parallel
  to the axis, not at the entrance pupil.

Text in: no Qt, no Optiland.
"""

from raycrafter.core.zmx_errors import ZmxImportError

_MILLIMETRES = "MM"
_UNIT_NAMES = {"IN": "inches", "CM": "centimetres", "METER": "metres", "M": "metres"}

# FNUM's second number for the paraxial working F/# (0 is the image space F/#).
_PARAXIAL_WORKING = "1"


def refuse_other_units(text: str) -> None:
    """Raise ZmxImportError if the file's lengths are not in mm (no ``UNIT`` line is mm)."""
    unit = (_system_words(text, "UNIT") + ["", ""])[1].upper()
    if unit in ("", _MILLIMETRES):
        return
    raise ZmxImportError(
        f"The file's lengths are in {_UNIT_NAMES.get(unit, repr(unit))}, and RayCrafter reads mm "
        "only. In Zemax, change the lens units to millimeters (Scale Lens converts the numbers) "
        "and save the file again."
    )


def system_notes(text: str) -> list[str]:
    """Warnings on the settings above that apply to an object at a finite distance."""
    if not _has_finite_object(text):
        return []
    notes = []
    f_number = _system_words(text, "FNUM")
    if f_number[2:3] == [_PARAXIAL_WORKING]:
        notes.append(
            f"The result may be wrong: the file sets its aperture as a paraxial working F/# "
            f"({f_number[1]}), and RayCrafter read it as the image space F/#, which is another "
            "cone of light for an object at a finite distance. Compare the numerical aperture "
            "with Zemax."
        )
    if _system_words(text, "FTYP")[2:3] == ["1"]:
        notes.append(
            "The result may be wrong: the file's object space is telecentric (chief rays parallel "
            "to the axis), and RayCrafter aimed the light at the stop or the entrance pupil "
            "instead."
        )
    return notes


def _system_words(text: str, keyword: str) -> list[str]:
    """The words of the first line with this keyword before the first surface, or none."""
    for line in text.splitlines():
        words = line.split()
        if words[:1] == ["SURF"]:
            break
        if words[:1] == [keyword]:
            return words
    return []


def _has_finite_object(text: str) -> bool:
    """Whether surface 0's thickness is a finite number."""
    in_object = False
    for line in text.splitlines():
        words = line.split()
        if words[:1] == ["SURF"]:
            if in_object:
                break
            in_object = words[1:2] == ["0"]
        elif in_object and words[:1] == ["DISZ"] and len(words) > 1:
            return not words[1].upper().lstrip("+-").startswith("INF")
    return False
