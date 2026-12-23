"""The ``Bench`` method for the coating of a lens the catalogue does not know (#316).

``Bench`` (``raycrafter.api``) inherits it, so a script calls it on a bench. It is kept apart
from ``raycrafter.api`` to keep that file a manageable size.

>>> from raycrafter import Bench
>>> bench = Bench(empty=True)
>>> objective = bench.add_lens("OLYMPUS-LUMPLFLN40XW-JPH08292374-EX1")
>>> objective.coating, objective.can_set_coating
('Unknown', True)
>>> bench.set_lens_coating(0, "MgF2", design_wavelength_nm=520.0)
>>> bench.elements[0].coating
'MgF2, quarter wave at 520 nm'
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from raycrafter.core.state import plain_reference


class LensCoatingMethods:
    """Setting a lens's coating, for ``Bench`` to inherit.

    Every method goes through ``Bench._call``, so it works the same on a headless bench and
    on one connected to a RayCrafter window.
    """

    if TYPE_CHECKING:  # provided by Bench

        def _call(self, tool_name: str, **arguments) -> dict: ...

    def set_lens_coating(
        self,
        element: int | str,
        coating: str,
        design_wavelength_nm: float | None = None,
        reflectance_percent: float | None = None,
        whole_assembly: bool = False,
    ) -> None:
        """Say how a lens is coated, on all its faces against air, where the catalogue does not.

        It changes the transmission and the light delivered, not where the rays go. Cemented
        faces have no coating, and a face in a medium is taken as bare.

        Parameters
        ----------
        element : int or str
            The lens's index or id.
        coating : str
            "Unknown" (as at first: taken as uncoated), "Uncoated", a name from
            ``window_coatings`` (e.g. "Thorlabs A", with the reflectance its vendor publishes),
            "MgF2" (a single layer, worked out for each face) or "Fixed reflectance".
        design_wavelength_nm : float, optional
            Of "MgF2": where the layer is a quarter wave thick; 550 by default.
        reflectance_percent : float, optional
            Of "Fixed reflectance", which needs it: what each face reflects, at every wavelength.
        whole_assembly : bool
            True to give it to every lens of the element's assembly whose coating can be set.

        Raises
        ------
        ValueError
            If the coating is not one of these, or the lens's cannot be set
            (``ElementInfo.can_set_coating``). Nothing changes then.
        """
        numbers = {
            "design_wavelength_nm": design_wavelength_nm,
            "reflectance_percent": reflectance_percent,
        }
        self._call(
            "set_lens_coating",
            element=plain_reference(element),
            coating=str(coating),
            whole_assembly=bool(whole_assembly),
            **{name: float(value) for name, value in numbers.items() if value is not None},
        )
