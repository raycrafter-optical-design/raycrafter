"""The agent tools for the return pass (#588): light a mirror sends straight back through the
elements in front of it.

``DesignTools`` (``raycrafter.control.tools``) inherits it. It is kept apart from that module
to keep it a manageable size. The rules are those of ``raycrafter.core.return_pass`` and
``return_pass_edits``; a refused request raises its ``ValueError``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from raycrafter.core import return_pass
from raycrafter.core.model import OpticalModel
from raycrafter.core.state import OpticalState


def return_pass_properties(state: OpticalState) -> list[dict]:
    """``get_design``'s ``return_passes``: the mirror, the elements met twice and what they are
    on the way back, each in the order the light meets them."""
    places = return_pass.layout(state)
    if places is None:
        return []
    return [
        {
            "mirror_index": places.mirror,
            "first_pass_indices": list(range(places.first, places.mirror)),
            "return_indices": list(range(places.mirror + 1, places.last + 1)),
        }
    ]


class ReturnPassTools:
    """Sending the light back and releasing the return pass, for ``DesignTools`` to inherit."""

    model: OpticalModel

    if TYPE_CHECKING:  # provided by DesignTools

        def get_design(self) -> dict: ...

        def _element_index(self, element: int | str) -> int: ...

    def send_light_back(self, mirror: int | str, first_element: int | str | None = None) -> dict:
        """Send the light back from a flat mirror through the lenses in front of it: a double
        pass, as in a system where a mirror returns the beam through the same relay.

        ``mirror`` must be at incidence 0 (``add_mirror`` with ``incidence_deg`` 0). To part the
        returning beam from the one going in, tilt it with ``set_mirror`` ``tilt_deg``. The light
        goes back as far as ``first_element``, itself included; left out, to the first lens
        behind the last fold mirror in front. The elements are then met again behind the mirror, in
        reverse order and turned round; what stood behind the mirror, the image plane included,
        goes behind them at the same distance.

        The way back follows the first pass: after every edit it is made again as its exact
        mirror image. So edit a lens once, on either pass: an edit of a return element
        (``return_of`` in ``get_design``) acts on the part itself, as seen on the way back
        (moved right there, it moves left on the first pass), and deleting one removes the part.
        What is behind keeps its distance from where the two passes part. Deleting the mirror
        removes the way back.

        Fold mirrors, tilted plates, ideal lenses, black boxes, apertures and a stop may be
        passed twice (the stop stays on the first pass). Refused: a second return pass, scanning and curved
        mirrors, datasheet objectives, paraxial lenses with aberrations, cage cubes and live
        instruments (``detach_instrument`` first). A tolerance analysis gives
        each part one set of errors, met on both passes. ``release_return_pass`` ends it.
        Returns get_design (``return_passes``).
        """
        first_index = None if first_element is None else self._element_index(first_element)
        self.model.send_light_back(self._element_index(mirror), first_index)
        return self.get_design()

    def release_return_pass(self, mirror: int | str | None = None) -> dict:
        """End the return pass (``send_light_back``): the elements of the way back stay where they
        are as ordinary elements, which no longer follow the first pass. ``mirror`` may be left
        out, as a design has at most one. Returns get_design.
        """
        self.model.release_return_pass(None if mirror is None else self._element_index(mirror))
        return self.get_design()
