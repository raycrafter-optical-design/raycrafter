"""The agent tools for immersion media: water, oil or another medium in a gap (#186, #189).

``DesignTools`` (``raycrafter.control.tools``) inherits these. They are kept apart from that
module to keep it a manageable size. The rules and limits are those of
``raycrafter.core.media``; a refused request raises its ``ValueError``.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from raycrafter.core import media
from raycrafter.core.gaps import SOURCE_GAP_INDEX
from raycrafter.core.materials import IMMERSION_MEDIA, material_label, resolve_material
from raycrafter.core.model import OpticalModel


def medium_properties(medium: str) -> dict:
    """A medium as the agent sees it: its ``name`` (what to pass back) and ``label``."""
    return {"name": medium, "label": material_label(medium)}


def _asked_medium(
    medium: str | None, refractive_index: float | None, abbe_number: float | None, line: str | None
) -> str:
    """The medium asked for, by name or by index and Abbe number."""
    asked = resolve_material(medium, refractive_index, abbe_number, line)
    if asked is None:
        raise ValueError(
            'Give a medium by name ("air" to empty the gap) or by refractive index and Abbe '
            "number; list_media gives the names"
        )
    return asked


def says_where_medium_ends(adding_tool: Callable[..., dict]) -> Callable[..., dict]:
    """Wrap a tool that puts elements on the bench: if a medium filled the whole bench (one
    set for the source while it was empty), its result's ``notes`` say where that medium now
    ends (``media.added_medium_note``)."""

    @functools.wraps(adding_tool)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> dict:
        medium = media.medium_filling_bench(self.model.state)
        result = adding_tool(self, *args, **kwargs)
        note = media.added_medium_note(medium, self.model.state)
        return result if note is None else {**result, "notes": [*result.get("notes", []), note]}

    return wrapper


class MediumTools:
    """Filling gaps with media and listing them, for ``DesignTools`` to inherit."""

    model: OpticalModel

    if TYPE_CHECKING:  # provided by DesignTools

        def get_design(self) -> dict: ...

        def _element_index(self, element: int | str) -> int: ...

    def set_gap_medium(
        self,
        element: int | str,
        medium: str | None = None,
        refractive_index: float | None = None,
        abbe_number: float | None = None,
        line: str | None = None,
    ) -> dict:
        """Fill the gap behind an element with an immersion medium; "air" empties it.

        The gap is the one that ``set_gap`` sets: from the element's back vertex to the next
        element, or, behind the last element, to the image plane (so this puts the image in
        a medium, as in a light-sheet chamber). For the gap from the source plane to the
        first element use ``set_source_medium``. ``medium`` is a name or label from
        ``list_media`` ("water", "Cargille Type LDF oil"), or any catalogue glass by its exact
        name ("N-BK7"). For a custom, non-absorbing medium
        leave ``medium`` out and give ``refractive_index`` (above 1) and ``abbe_number`` (above
        0) at ``line``, "d" (587.6 nm, the default) or "e" (546.1 nm).

        A lens face meets the medium directly, never air. An open aperture holds no medium
        apart, so filling a gap next to one fills both sides, and an aperture between two
        different media cannot be opened. It is refused (nothing changes) if an object point's
        NA would no longer be less than the index of the medium it is in. Beam angles are
        angles in the medium; an ideal lens focuses n times its focal length behind it in a
        medium of index n. ``get_design`` gives each element's ``medium_after``.
        """
        element_index = self._element_index(element)
        asked = _asked_medium(medium, refractive_index, abbe_number, line)
        self.model.set_gap_medium(element_index, asked)
        return self.get_design()

    def set_source_medium(
        self,
        medium: str | None = None,
        refractive_index: float | None = None,
        abbe_number: float | None = None,
        line: str | None = None,
    ) -> dict:
        """Fill the gap from the source plane to the first element with a medium; "air" empties it.

        The fields are then defined in that medium, as for an object under a dipping
        objective: an object point's NA is n sin(theta), which must be less than the index n,
        and a beam's angle is its angle in the medium. The medium is given as for
        ``set_gap_medium``, which see. With no elements the medium fills the whole bench; it
        then stays in front of the first element put there, and behind that is air.
        """
        asked = _asked_medium(medium, refractive_index, abbe_number, line)
        self.model.set_gap_medium(SOURCE_GAP_INDEX, asked)
        return self.get_design()

    def list_media(self) -> dict:
        """The media that can fill a gap, in the order offered.

        Each has ``name`` (what to pass to ``set_gap_medium``), ``label`` and ``note`` about
        its data (empty if none). "air" is the default and is what empties a gap. A gap can also
        hold any catalogue glass, by its name, or a custom medium: see ``set_gap_medium``.
        """
        return {
            "media": [
                {"name": medium.name, "label": medium.label, "note": medium.note}
                for medium in IMMERSION_MEDIA
            ]
        }
