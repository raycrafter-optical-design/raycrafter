"""The ``Bench`` methods for the return pass (#588): light a mirror sends straight back through
the elements in front of it.

``Bench`` (``raycrafter.api``) inherits these, so a script calls them on a bench. The rules are
those of ``raycrafter.core.return_pass``: the elements met on the way back follow the first pass
after every edit, and an edit of one of them acts on the part itself.

>>> from raycrafter import Bench
>>> bench = Bench(empty=True)
>>> lens = bench.add_lens("AC254-100-A")
>>> mirror = bench.add_mirror(incidence_deg=0.0)
>>> _ = bench.send_light_back(mirror.id)
>>> [(element.part_number, element.flipped) for element in bench.elements]
[('AC254-100-A', False), (None, False), ('AC254-100-A', True)]
>>> bench.elements[2].return_of == lens.id
True
>>> _ = bench.set_gap(0, 100.0)
>>> [round(element.gap_after_mm, 6) for element in bench.elements[:2]]
[100.0, 100.0]
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from raycrafter.control.return_pass_tools import return_pass_properties
from raycrafter.core.state import OpticalState, plain_reference


@dataclass(frozen=True)
class ReturnPassInfo:
    """A snapshot of a return pass.

    Attributes
    ----------
    mirror_index : int
        The mirror that sends the light back.
    first_pass_indices : list of int
        The elements met twice, as the light first meets them.
    return_indices : list of int
        The same elements on the way back, in the order the light meets them.
    """

    mirror_index: int
    first_pass_indices: list[int]
    return_indices: list[int]


class ReturnPassMethods:
    """Sending the light back and releasing the return pass, for ``Bench`` to inherit."""

    if TYPE_CHECKING:  # provided by Bench

        def _call(self, tool_name: str, **arguments: Any) -> Any: ...

        def _state(self) -> OpticalState: ...

    @property
    def return_passes(self) -> list[ReturnPassInfo]:
        """The design's return passes: none, or one (``send_light_back``)."""
        return [ReturnPassInfo(**each) for each in return_pass_properties(self._state())]

    def send_light_back(
        self, mirror: int | str, first_element: int | str | None = None
    ) -> ReturnPassInfo:
        """Send the light back from a flat mirror at incidence 0 through the elements in front
        of it.

        What stood behind the mirror, the image plane included, goes behind the return pass at
        the same distance.

        Parameters
        ----------
        mirror : int or str
            The mirror, by its index or id.
        first_element : int or str, optional
            The element the light goes back as far as, itself included; by default the first
            lens behind the last fold mirror in front of this one.

        Raises
        ------
        ValueError
            If the mirror is not a flat one at incidence 0, the design has a return pass already,
            or the light cannot be sent back through one of the elements (a scanning or curved
            mirror, a datasheet objective, a paraxial lens with aberrations, a cage cube or a live
            instrument).

        Example
        -------
        >>> from raycrafter import Bench
        >>> bench = Bench(empty=True)
        >>> for part in ("AC254-050-A", "AC254-100-A"):
        ...     _ = bench.add_lens(part)
        >>> mirror = bench.add_mirror(incidence_deg=0.0)
        >>> bench.send_light_back(mirror.id, first_element=1).return_indices
        [3]
        """
        first = None if first_element is None else plain_reference(first_element)
        self._call("send_light_back", mirror=plain_reference(mirror), first_element=first)
        return self.return_passes[0]

    def release_return_pass(self, mirror: int | str | None = None) -> None:
        """Make the elements of the way back ordinary ones, which no longer follow the first pass.

        Raises
        ------
        ValueError
            If the design has no return pass, or it is not that mirror's.

        Example
        -------
        >>> from raycrafter import Bench
        >>> bench = Bench(empty=True)
        >>> _ = bench.add_lens("AC254-100-A")
        >>> _ = bench.add_mirror(incidence_deg=0.0)
        >>> _ = bench.send_light_back(1)
        >>> bench.release_return_pass()
        >>> bench.return_passes, len(bench.elements)
        ([], 3)
        """
        reference = None if mirror is None else plain_reference(mirror)
        self._call("release_return_pass", mirror=reference)
