"""What lies between a tissue phantom and the objective, for the window's sketch of it.

The field editor's "Tissue phantom" light (``raycrafter.gui.phantom_editor``) draws the tissue,
the coverslip if there is one, the gap above it and the objective's front. This module reads
them from the design, by the same rule the analyses use (``scattered_collection.tissue_top``):
a window on the source plane is the coverslip (``has_coverslip``), and the objective's front is
``objective_front_element``. Between them are the gaps and any other windows (a filter, say),
as ``_flat_layers`` walks them, but with their names for the drawing.

It has no Qt code.
"""

from __future__ import annotations

from dataclasses import dataclass

from raycrafter.core.materials import material_label
from raycrafter.core.scattered_collection import has_coverslip, objective_front_element
from raycrafter.core.state import AnyElement, OpticalState, PlacedLens
from raycrafter.core.windows import is_window


@dataclass(frozen=True)
class Layer:
    """A gap or a window between the tissue (or the coverslip) and the objective.

    Attributes
    ----------
    label : str
        What the user is shown: a medium ("Water") or a window's name and glass.
    medium : str
        A gap's medium as a surface names it, "" for a window.
    thickness_mm : float
        Along the axis.
    """

    label: str
    medium: str
    thickness_mm: float

    @property
    def is_window(self) -> bool:
        """True for a window's glass, False for a gap."""
        return self.medium == ""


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
        The medium of the gap in front of the objective, as a surface names it
        (``raycrafter.core.materials``).
    above : str
        That medium as the user is shown it, e.g. "Water".
    gap_mm : float
        That gap's length; 0 with no objective.
    objective : str
        The name of the objective's front element, "" for none.
    between : tuple of Layer
        Any other gaps and windows, between that gap and the coverslip (or the tissue), from
        the top down; usually none.
    """

    coverslip: str
    coverslip_thickness_mm: float
    coverslip_material: str
    above_medium: str
    above: str
    gap_mm: float
    objective: str
    between: tuple[Layer, ...] = ()


def _window_glass(element: AnyElement) -> str:
    """A window's glass as the user is shown it ("" if it is not a window)."""
    spec = element.window if isinstance(element, PlacedLens) else None
    return material_label(spec.material) if spec is not None else ""


def phantom_layout(state: OpticalState) -> PhantomLayout:
    """What lies above a phantom in this design (see the module's description)."""
    elements = state.elements
    with_surfaces = [index for index, element in enumerate(elements) if element.surface_count]
    front = objective_front_element(state) if with_surfaces else None
    if front is not None and is_window(elements[front]):
        front = None  # every element is a window: no objective (the analyses refuse it)
    if has_coverslip(state):
        coverslip_index = with_surfaces[0]
        coverslip = elements[coverslip_index]
        name, glass = coverslip.name, _window_glass(coverslip)
        thickness_mm = coverslip.back_z - coverslip.z
        first, position = coverslip_index + 1, coverslip.back_z
    else:
        name, thickness_mm, glass = "", 0.0, ""
        # the elements behind the source plane, as for ``OpticalState.medium_at_source``
        first = next(
            (i for i, element in enumerate(elements) if element.back_z > state.source_z + 1e-9),
            len(elements),
        )
        position = state.source_z
    medium = state.medium_behind(first - 1) if name else state.medium_at_source()
    end = len(elements) if front is None else front
    layers: list[Layer] = []
    for index in range(first, end):
        element = elements[index]
        if element.z > position + 1e-9:
            layers.append(Layer(material_label(medium), medium, element.z - position))
        if element.surface_count and is_window(element):
            label = f"{element.name} {_window_glass(element)}".strip()
            layers.append(Layer(label, "", element.back_z - element.z))
        position = max(position, element.back_z)
        medium = state.medium_behind(index)
    gap_mm = 0.0 if front is None else max(elements[front].z - position, 0.0)
    objective = "" if front is None else elements[front].name
    return PhantomLayout(
        name,
        thickness_mm,
        glass,
        medium,
        material_label(medium),
        gap_mm,
        objective,
        tuple(reversed(layers)),
    )
