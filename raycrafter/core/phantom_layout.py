"""What lies between a tissue phantom and the objective, for the window's sketch of it.

The field panel's "Tissue phantom" tab (``raycrafter.gui.phantom_editor``) draws the tissue,
the coverslip if there is one, the gap above it and the objective's front. This module reads
them from the design, by the same rule the analyses use (``scattered_collection.tissue_top``):
a window on the source plane is the coverslip (``has_coverslip``); the objective is the first
element with a surface that is not a window.

It has no Qt code.
"""

from __future__ import annotations

from dataclasses import dataclass

from raycrafter.core.materials import material_label
from raycrafter.core.scattered_collection import has_coverslip
from raycrafter.core.state import OpticalState, PlacedLens
from raycrafter.core.windows import is_window


@dataclass(frozen=True)
class PhantomLayout:
    """The layers from the tissue's top up to the objective, in words and millimetres.

    Attributes
    ----------
    coverslip : str
        The coverslip's name, "" for none.
    coverslip_thickness_mm : float
        Its thickness (0 for none).
    coverslip_material : str
        Its glass, as the user is shown it ("" for none).
    above_medium : str
        The medium between the tissue (or the coverslip) and the objective, as a surface
        names it (``raycrafter.core.materials``).
    above : str
        That medium as the user is shown it, e.g. "Water".
    gap_mm : float
        From the tissue's top (or the coverslip's back) to the objective's front; 0 with no
        objective.
    objective : str
        The name of the objective's first element, "" for none.
    """

    coverslip: str
    coverslip_thickness_mm: float
    coverslip_material: str
    above_medium: str
    above: str
    gap_mm: float
    objective: str


def phantom_layout(state: OpticalState) -> PhantomLayout:
    """What lies above a phantom in this design (see the module's description)."""
    with_surfaces = [index for index, element in enumerate(state.elements) if element.surface_count]
    objective_index = next(
        (index for index in with_surfaces if not is_window(state.elements[index])), None
    )
    if has_coverslip(state):
        coverslip_index = with_surfaces[0]
        coverslip = state.elements[coverslip_index]
        spec = coverslip.window if isinstance(coverslip, PlacedLens) else None  # a window is one
        top_mm = coverslip.back_z
        name, thickness_mm = coverslip.name, coverslip.back_z - coverslip.z
        glass = material_label(spec.material) if spec is not None else ""
        above = state.medium_behind(coverslip_index)
    else:
        top_mm = state.source_z
        name, thickness_mm, glass = "", 0.0, ""
        above = state.medium_at_source()
    if objective_index is None:
        return PhantomLayout(name, thickness_mm, glass, above, material_label(above), 0.0, "")
    objective = state.elements[objective_index]
    return PhantomLayout(
        name,
        thickness_mm,
        glass,
        above,
        material_label(above),
        max(objective.z - top_mm, 0.0),
        objective.name,
    )
