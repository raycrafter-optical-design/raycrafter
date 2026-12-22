"""The ``Bench`` methods for naming elements and assemblies (#109).

``Bench`` (``raycrafter.api``) inherits these, so a script calls them on a bench. They are
kept apart from ``raycrafter.api`` to keep that file a manageable size.

>>> from raycrafter import Bench
>>> bench = Bench()
>>> bench.set_label(0, "Scan lens")
>>> bench.elements[0].label, bench.elements[0].part_number
('Scan lens', 'ACT508-200-A')
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from raycrafter.core.state import plain_reference


class LabelMethods:
    """Naming elements and assemblies, for ``Bench`` to inherit.

    Every method goes through ``Bench._call``, so it works the same on a headless bench and
    on one connected to a RayCrafter window.
    """

    if TYPE_CHECKING:  # provided by Bench

        def _call(self, tool_name: str, **arguments) -> dict: ...

    def set_label(self, element: int | str, label: str) -> None:
        """Give an element a name of your own, e.g. "Field iris"; "" gives its usual name back.

        The name replaces the usual one (a lens's part number, "Aperture", "Fold mirror")
        wherever the bench is described, as in the window and in ``key_planes``. It changes
        no optics. Naming any element of a cage cube names the cube.

        Raises
        ------
        ValueError
            If there is no such element.
        """
        self._call("set_label", element=plain_reference(element), label=str(label))

    def rename_assembly(self, element: int | str, name: str) -> None:
        """Rename the assembly ``element`` is in; "" gives its usual name, "Assembly <id>".

        Raises
        ------
        ValueError
            If the element is in no assembly.

        Example
        -------
        >>> from raycrafter import Bench
        >>> bench = Bench(empty=True)
        >>> _ = bench.add_lens("AC254-050-A")
        >>> bench.make_plossl(0)
        >>> bench.rename_assembly(1, "Eyepiece")
        >>> bench.elements[0].assembly_name
        'Eyepiece'
        """
        self._call("rename_assembly", element=plain_reference(element), name=str(name))
