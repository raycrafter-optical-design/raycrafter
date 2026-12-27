"""The Cousa objective from its published lenses: **not in this version of RayCrafter**.

This lens, its correction collar and its example are left out until the licence of their source is
clear. The black box of the same objective, a fit to the maker's own file, is here as before
(``whitebox``, "Pacific Optica Cousa").

The rest of the code asks ``is_cousa`` whether a part is this lens, and here none is, so what
follows such a question never runs. The other names are only those that code needs in order to be
loaded; they hold nothing of the lens. ``agent_docs/releasing.md`` says how it comes back.

It has no Qt code.
"""

from __future__ import annotations

import math
from typing import Any

SHORT_NAME = "Cousa"
MAKER = "Pacific Optica"
CREDIT = ""

PRESCRIPTION: tuple[Any, ...] = ()
COLLAR_SURFACE = 0
COLLAR_RANGE_MM = (0.0, 0.0)
COVER_GLASS_RANGE_MM = (0.0, 0.0)
WATER_BEHIND_GLASS_MM = math.nan
DESIGN_WAVELENGTH_NM = math.nan
INPUT_STOP_RADIUS_MM = math.nan
INPUT_STOP_BEHIND_MM = math.nan
NUMERICAL_APERTURE = math.nan

NOT_HERE = "The Cousa from its published lenses is not in this version of RayCrafter"

# In a lens file, on an air surface behind the last glass: it is an opening of the housing, so a
# part of the lens (``core.prescription`` drops other such surfaces as dummies).
OPENING_COMMENT = "RayCrafter opening"


def is_cousa(part_number: str | None) -> bool:
    """True for the part number of this objective: never, in this version."""
    return False


def gap_for_cover_glass_mm(glass_mm: float) -> float:
    """The collar's gap (mm) for a thickness of cover glass (mm): not known in this version."""
    raise ValueError(NOT_HERE)


def cover_glass_for_gap_mm(gap_mm: float) -> float:
    """The thickness of cover glass (mm) for a collar's gap (mm): not known in this version."""
    raise ValueError(NOT_HERE)
