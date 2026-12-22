"""The agent tool for the coating of a lens whose coating the catalogue does not know (#316).

``DesignTools`` (``raycrafter.control.tools``) inherits it. It is kept apart from that module to
keep it a manageable size. The rules are those of ``raycrafter.core.lens_coating``, and a refused
request raises its ``ValueError``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from raycrafter.core import lens_coating
from raycrafter.core.model import OpticalModel
from raycrafter.core.state import AnyElement
from raycrafter.lenscatalog.catalog import LensCatalog


def coating_properties(element: AnyElement, catalog: LensCatalog) -> dict:
    """A lens's coating, for ``get_design``: what it is called ("Unknown" if nothing says; null
    for a lens with none to state) and whether ``set_lens_coating`` can set it."""
    return {
        "coating": lens_coating.coating_text(element, catalog),
        "can_set_coating": lens_coating.coating_problem(element, catalog) is None,
    }


class LensCoatingTools:
    """Setting a lens's coating, for ``DesignTools`` to inherit."""

    model: OpticalModel

    if TYPE_CHECKING:  # provided by DesignTools

        def get_design(self) -> dict: ...

        def _element_index(self, element: int | str) -> int: ...

    def set_lens_coating(
        self,
        element: int | str,
        coating: str,
        design_wavelength_nm: float | None = None,
        reflectance_percent: float | None = None,
        whole_assembly: bool = False,
    ) -> dict:
        """Say how a lens is coated, where the catalogue does not: an imported lens, a user
        part, a singlet designed here, or a real-glass objective whose coating is not stated.

        ``coating`` is one of: "Unknown" (as at first: taken as uncoated, and said to be
        assumed); "Uncoated"; a coating of ``list_window_options``, e.g. "Thorlabs A", with the
        reflectance its vendor publishes; "MgF2", a single layer a quarter wave thick at
        ``design_wavelength_nm`` (550 by default), worked out for each face; or "Fixed
        reflectance", with ``reflectance_percent``, what each face reflects at every wavelength.
        It covers all the lens's faces against air: cemented faces have none, and a face in a
        medium is taken as bare. It changes the transmission and the light delivered, not the
        rays. With ``whole_assembly`` every lens of the element's assembly whose coating can be
        set gets it. Refused for a lens whose coating the catalogue gives, and for ideal lenses,
        black boxes, datasheet objectives and windows (``set_window``). ``get_design`` gives
        each lens's ``coating`` and ``can_set_coating``.
        """
        self.model.set_lens_coating(
            self._element_index(element),
            lens_coating.make_coating(coating, design_wavelength_nm, reflectance_percent),
            whole_assembly,
        )
        return self.get_design()
