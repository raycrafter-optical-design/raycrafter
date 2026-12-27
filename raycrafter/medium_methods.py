"""The ``Bench`` methods for immersion media: water, oil or another medium in a gap (#186).

``Bench`` (``raycrafter.api``) inherits these, so a script calls them on a bench. Any gap may
hold a medium instead of air: between two elements, from the source plane to the first
element (an object in a medium, as under a dipping objective) and from the last element to
the image plane (an image in a medium, as in a light-sheet chamber). A gap is named, as for
``set_gap``, by the element in front of it; the gap from the source plane has its own methods.
The rules and limits are those of ``raycrafter.core.media``.

A medium is named by a ``MaterialInfo.name`` from ``available_media`` ("air" for none), or is
custom: given by its refractive index and Abbe number at the d or e line, and non-absorbing.
``ElementInfo.medium_after`` says what is behind an element; ``source_medium`` and
``image_medium`` the two ends.

>>> from raycrafter import Bench
>>> bench = Bench()
>>> bench.set_gap_medium(0, "water").medium_after  # the image plane, behind the only lens
'WATER'
>>> bench.image_medium, bench.source_medium
('WATER', 'air')
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from raycrafter.core.materials import material_label
from raycrafter.core.state import OpticalState, plain_reference
from raycrafter.material_info import MaterialInfo

if TYPE_CHECKING:
    from raycrafter.api import ElementInfo


def _medium_arguments(
    medium: str | None, refractive_index: float | None, abbe_number: float | None, line: str | None
) -> dict:
    """The medium arguments that were given, in plain Python."""
    arguments: dict = {}
    if medium is not None:
        arguments["medium"] = str(medium)
    if refractive_index is not None:
        arguments["refractive_index"] = float(refractive_index)
    if abbe_number is not None:
        arguments["abbe_number"] = float(abbe_number)
    if line is not None:
        arguments["line"] = str(line)
    return arguments


class MediumMethods:
    """Filling gaps with media and reading them back, for ``Bench`` to inherit.

    Every method goes through ``Bench._call``, so it works the same on a headless bench and
    on one connected to a RayCrafter window.
    """

    if TYPE_CHECKING:  # provided by Bench

        def _call(self, tool_name: str, **arguments) -> dict: ...

        def _state(self, field_index: int | None = None) -> OpticalState: ...

        def element(self, element: int | str) -> ElementInfo: ...

    def set_gap_medium(
        self,
        element: int | str,
        medium: str | None = None,
        refractive_index: float | None = None,
        abbe_number: float | None = None,
        line: str | None = None,
    ) -> ElementInfo:
        """Fill the gap behind an element with a medium, "air" to empty it; return the snapshot.

        The gap runs from the element's back vertex to the next element, or, behind the last
        element, to the image plane (this puts the image in the medium). A lens face meets the
        medium directly, never air. An open aperture holds no medium apart, so filling a gap
        next to one fills both sides. Beam angles are angles in the medium, and an ideal lens
        focuses n times its focal length behind it in a medium of index n.

        Parameters
        ----------
        element : int or str
            The element in front of the gap.
        medium : str, optional
            A name or label from ``available_media`` (case does not matter), "air", or the
            name of any glass of the catalogues ("N-BK7"). Leave it out for a custom medium.
        refractive_index, abbe_number : float, optional
            A custom, non-absorbing medium: its index (above 1) and Abbe number (above 0), both
            at ``line``.
        line : str, optional
            "d" (587.6 nm, the default) or "e" (546.1 nm): where the two numbers are given.

        Raises
        ------
        ValueError
            If there is no such element, the medium is not offered or described, an aperture
            between two different media would be opened, or an object point's NA would no
            longer be less than the index of the medium it is in. Nothing changes then.

        Example
        -------
        >>> bench = Bench()
        >>> bench.set_gap_medium(0, refractive_index=1.45, abbe_number=50.0).medium_after
        'MODEL nd=1.45 Vd=50'
        >>> bench.set_gap_medium(0, "air").medium_after
        'air'
        """
        arguments = _medium_arguments(medium, refractive_index, abbe_number, line)
        self._call("set_gap_medium", element=plain_reference(element), **arguments)
        return self.element(element)

    def set_source_medium(
        self,
        medium: str | None = None,
        refractive_index: float | None = None,
        abbe_number: float | None = None,
        line: str | None = None,
    ) -> None:
        """Fill the gap from the source plane to the first element with a medium.

        The fields are then defined in that medium, as for an object under a dipping
        objective: an object point's NA is n sin(theta), which must be less than the
        medium's index n. The medium is given as for ``set_gap_medium``; "air" empties the
        gap. On an empty bench it stays in front of the first element then put there, and
        behind that is air.

        Raises
        ------
        ValueError
            As ``set_gap_medium``.

        Example
        -------
        >>> bench = Bench()
        >>> bench.set_source_medium("water")
        >>> bench.source_medium
        'WATER'
        """
        arguments = _medium_arguments(medium, refractive_index, abbe_number, line)
        self._call("set_source_medium", **arguments)

    @property
    def source_medium(self) -> str:
        """What fills the gap from the source plane to the first element ("air" if nothing)."""
        return self._state().source_medium

    @property
    def image_medium(self) -> str:
        """What the image plane is in: the medium behind the last element ("air" if nothing)."""
        return self._state().image_medium()

    def medium_label(self, medium: str) -> str:
        """What a medium's name is called for a person, e.g. "Water", or "Custom (nd 1.45,
        Vd 50)" for a custom one.

        Example
        -------
        >>> Bench(empty=True).medium_label("WATER")
        'Water'
        """
        return material_label(medium)

    def available_media(self) -> list[MaterialInfo]:
        """The media that can fill a gap, in the order offered, "air" first.

        Example
        -------
        >>> [medium.name for medium in Bench(empty=True).available_media()][:2]
        ['air', 'WATER']
        """
        result = self._call("list_media")
        return [MaterialInfo(**medium) for medium in result["media"]]
