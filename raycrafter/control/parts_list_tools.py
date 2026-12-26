"""The agent tool for the parts list (#594): what to buy for the design.

``DesignTools`` (``raycrafter.control.tools``) inherits it. The rules are those of
``raycrafter.core.parts_list``.
"""

from __future__ import annotations

from dataclasses import asdict

from raycrafter.core.model import OpticalModel
from raycrafter.core.parts_list import MOUNTS_NOTE, parts_list


class PartsListTools:
    """Reading the parts list, for ``DesignTools`` to inherit."""

    model: OpticalModel

    def get_parts_list(self) -> dict:
        """Everything to buy for the design, with links to the suppliers' pages.

        ``to_order`` has one row for equal parts: ``quantity``, ``supplier``, ``part_number``,
        ``catalogue_number`` (the number as the catalogue and ``add_lens`` have it, where
        ``part_number`` is as the supplier prints it), ``description``,
        ``elements`` (indices on the bench; empty for the detector),
        ``link`` (null where the supplier's page address does not follow from the number),
        ``discontinued`` and ``replacement`` (null: the catalogue names none; do not guess one).

        ``not_to_order`` has what has no part number (ideal lenses, windows, cubes and mirrors
        given by size, lenses matching no catalogue part, ...): ``quantity``, ``description``,
        ``elements``, ``focal_length_mm``, ``size``, ``glass`` and ``reason``. Tell the user
        about these too. A part the light meets twice is counted once. Mounts, posts and prices
        are not included, and apertures and obstructions are not listed.
        """
        parts = parts_list(self.model.state, self.model.catalog)
        return {
            "to_order": [asdict(row) for row in parts.to_order],
            "not_to_order": [asdict(row) for row in parts.not_to_order],
            "note": MOUNTS_NOTE,
        }
