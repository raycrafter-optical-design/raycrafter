"""The user's names for elements on the bench (#109), e.g. "Scan lens" or "Field iris".

An element's ``label`` is shown in place of its usual name (``name``: a lens's part number,
"Aperture Ø5 mm", "Fold mirror") wherever the bench is described: the side view's tags, the
focal points and the planes snapped to them, the bench viewer, the report and what agents are
told. A blank label gives the usual name back. Names change no optics. An assembly's name is
set with ``assemblies.rename_assembly``.
"""

from __future__ import annotations

from raycrafter.core.state import OpticalState


def set_label(state: OpticalState, element_index: int, label: str) -> None:
    """Give element ``element_index`` the user's name ``label`` (blank: its usual name).

    Spaces at either end are dropped. A cage cube is one part: naming any of its elements
    names the cube (``instruments.rename_single_part``).

    Raises
    ------
    ValueError
        If there is no such element.
    """
    if not 0 <= element_index < len(state.elements):
        raise ValueError(f"There is no element {element_index}")
    from raycrafter.core import instruments  # it imports modules that import this one

    if instruments.single_part_indices(state, element_index) is not None:
        instruments.rename_single_part(state, element_index, label)
        return
    state.elements[element_index].label = label.strip()
