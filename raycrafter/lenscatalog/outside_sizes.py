"""The outside size of a catalogue lens's glass, where its vendor states it apart from the clear
aperture (#145).

Light stops at the clear aperture of the vendor's lens file; the lens is drawn, spaced, labelled
and exported to CAD at its outside size. The lens file has the outside one too (``MEMA``, the
packaged record's ``mechanical_diameter_mm``), and often so does the part's name ("25.4mm Dia. x
250mm FL"). Where they differ, the name counts: Edmund's laser-grade lenses are named 12.7 and 25.4 mm, and their
files have 13 and 25 mm.

Where neither states a size beyond the clear one, the lens keeps one size for both, and its
description says so.
"""

from __future__ import annotations

import re

SIZE_TOLERANCE_MM = 1e-3  # sizes closer than this are the same size

# "25.4mm Dia. x 250mm FL", "10.0mm Diameter x 40.0mm FL" and "LENS CYL 12.5 DIA X 25 FL" (Edmund),
# "Ø=7.22mm" (Thorlabs)
_NAMED_DIAMETER = re.compile(
    r"([\d.]+)\s*(?:mm\s+)?Dia|Ø\s*=?\s*([\d.]+)\s*mm", flags=re.IGNORECASE
)

# Lenses whose faces, curved on out to the outside diameter, would meet or end before it: their
# glass has some other shape there (a flat rim), which neither file nor name gives.
FACES_END_BEFORE_RIM = frozenset(
    "34622 "  # an Edmund round cylinder
    "354140 354140-A 354140-B 354140-C C140TMD "  # molded aspheres
    "354710 354710-A 354710-B 354710-C C710TMD "
    "C430TME-B C430TME-C".split()
)

NOT_STATED_NOTE = "outside size not stated apart from the clear one: drawn at the clear size"
FACES_END_NOTE = "shape of the glass beyond its clear aperture not stated: drawn at the clear size"


def named_diameter_mm(description: str) -> float | None:
    """The diameter (mm) a part's name states, or None.

    Example
    -------
    >>> named_diameter_mm("25.4mm Dia. x 250mm FL, Uncoated, UV Double-Convex Lens")
    25.4
    """
    found = _NAMED_DIAMETER.search(description)
    return None if found is None else float(found.group(1) or found.group(2))


def outside_diameter(
    part_number: str, description: str, file_diameter_mm: float | None, clear_diameter_mm: float
) -> tuple[float | None, str]:
    """A round lens's outside diameter (mm), if it is stated apart from its clear one.

    Parameters
    ----------
    part_number, description : str
        The part, and its name in the vendor's file.
    file_diameter_mm : float or None
        The glass's diameter in the lens file; None if it gives none.
    clear_diameter_mm : float
        The diameter light gets through.

    Returns
    -------
    diameter_mm : float or None
        None if no diameter larger than the clear one is stated.
    note : str
        Why it is None, for the lens's description; "" where it is not.
    """
    if part_number in FACES_END_BEFORE_RIM:
        return None, FACES_END_NOTE
    for diameter_mm in (named_diameter_mm(description), file_diameter_mm):
        if diameter_mm is not None and diameter_mm > clear_diameter_mm + SIZE_TOLERANCE_MM:
            return diameter_mm, ""
    return None, NOT_STATED_NOTE


def with_note(description: str, note: str) -> str:
    """A lens's description with a note on its sizes after it.

    Example
    -------
    >>> with_note("PCX cylinder", "drawn at the clear size")
    'PCX cylinder (drawn at the clear size)'
    """
    return f"{description} ({note})".strip() if note else description
