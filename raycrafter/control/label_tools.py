"""The agent tools for naming elements and assemblies (#109).

``DesignTools`` (``raycrafter.control.tools``) inherits these. They are kept apart from that
module to keep it a manageable size.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from raycrafter.core.model import OpticalModel


class LabelTools:
    """Naming elements and assemblies, for ``DesignTools`` to inherit."""

    model: OpticalModel

    if TYPE_CHECKING:  # provided by DesignTools

        def get_design(self) -> dict: ...

        def _element_index(self, element: int | str) -> int: ...

    def set_label(self, element: int | str, label: str) -> dict:
        """Give an element a name of the user's, e.g. "Scan lens" or "Field iris".

        The name is shown in place of the element's usual one (a lens's part number,
        "Aperture", "Fold mirror") wherever the bench is described, including the names of
        focal points in ``get_key_planes``. An empty ``label`` gives the usual name back.
        Names change no optics. ``get_design`` gives each element's ``label`` and ``name``.
        Naming any element of a cage cube names the cube.
        """
        self.model.set_label(self._element_index(element), label)
        return self.get_design()

    def rename_assembly(self, element: int | str, name: str) -> dict:
        """Rename the assembly this element is in (e.g. a Plossl pair) to ``name``.

        An empty ``name`` gives it its usual one, "Assembly <id>".
        """
        self.model.rename_assembly(self._element_index(element), name)
        return self.get_design()
