"""The ``Bench`` method for the parts list (#594).

``Bench`` (``raycrafter.api``) inherits it, so a script calls it on a bench.

>>> from raycrafter import Bench
>>> row = Bench().parts_list().to_order[0]
>>> row.quantity, row.supplier, row.part_number
(1, 'Thorlabs', 'ACT508-200-A')
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from raycrafter.core.parts_list import PartsList, parts_list

if TYPE_CHECKING:
    from raycrafter.core.state import OpticalState
    from raycrafter.lenscatalog.catalog import LensCatalog


class PartsListMethods:
    """Listing what to buy for the design, for ``Bench`` to inherit."""

    if TYPE_CHECKING:  # provided by Bench
        _catalog: LensCatalog

        def _state(self, field_index: int | None = None) -> OpticalState: ...

    def parts_list(self) -> PartsList:
        """Everything to buy for the design (see ``raycrafter.core.parts_list``).

        ``to_order`` holds the parts with a supplier and part number, ``not_to_order`` what has
        none, with the reason. Element numbers are indices into ``elements``.
        """
        return parts_list(self._state(), self._catalog)
