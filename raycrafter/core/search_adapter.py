"""What the adapters of the lens searches share (#593): each joins one search to the search window.

A search has its own request, engine and result; the window knows only ``core.search_report``. An
adapter (``tube_lens_adapter``, ``collection_adapter``) has a form (``joined_form``) and one
function, ``run``, that turns the form's values into the search's request, runs it, and turns what it finds
into a report. ``run`` is called in a worker process (``raycrafter.control.lens_search_worker``),
as it takes minutes.

Here are the parts, lengths and makers in the window's words, and ``Teller``, which turns an
engine's own progress into the window's: which stage of how many, and how much of the time has gone. It has
no Qt code.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from raycrafter.core import beam_expander_parts, sealed_parts
from raycrafter.core.search_form import Values
from raycrafter.core.search_report import (
    Length,
    Measure,
    Part,
    ReportedDesign,
    SearchProgress,
)
from raycrafter.core.state import OpticalState
from raycrafter.lenscatalog import edmund_optics, thorlabs
from raycrafter.lenscatalog.catalog import (
    ACHROMATIC_TRIPLETS,
    ACHROMATS,
    AIR_SPACED_DOUBLETS,
    ASPHERES,
    COATING_NOT_STATED,
    SCAN_LENSES,
    SPHERICAL_LENSES,
    TUBE_LENSES,
    UNCOATED,
)
from raycrafter.lenscatalog.vendors import load_catalog

KINDS = {
    SPHERICAL_LENSES: "singlet",
    ACHROMATS: "achromat",
    AIR_SPACED_DOUBLETS: "air-spaced doublet",
    ACHROMATIC_TRIPLETS: "triplet",
    ASPHERES: "asphere",
    SCAN_LENSES: "scan lens",
    TUBE_LENSES: "tube lens",
}
COATINGS = {UNCOATED: "not coated", COATING_NOT_STATED: "coating not stated"}

News = Callable[[SearchProgress], None]
Stop = Callable[[], bool]


def suppliers_of(values: Values) -> tuple[str, ...]:
    """The makers that are ticked."""
    ticked = (("thorlabs", thorlabs.VENDOR_NAME), ("edmund", edmund_optics.VENDOR_NAME))
    return tuple(name for key, name in ticked if values[key])


def preferred_of(values: Values) -> str | None:
    """The maker that is preferred, where both are ticked."""
    preferred = values["preferred"]
    return preferred if preferred and len(suppliers_of(values)) > 1 else None


def part_of(part_number: str, turned: bool, gap_after_mm: float | None) -> Part:
    """A part as the window lists it; one that no catalogue has by its number or name alone."""
    if part_number in beam_expander_parts.PARTS:
        times = beam_expander_parts.nominal_magnification(part_number)
        coating = part_number[-1]
        return Part(
            part_number,
            beam_expander_parts.VENDOR,
            turned,
            f"beam expander, {times:g}\u00d7",
            COATINGS.get(coating, coating),
            gap_after_mm,
        )
    entry = load_catalog().get(part_number)
    if entry is None:
        return Part(part_number, "", turned, "", "", gap_after_mm)
    kind = KINDS.get(entry.category, entry.category.lower().removesuffix("es").removesuffix("s"))
    coating = COATINGS.get(entry.coating, entry.coating)
    if entry.coating_range_nm is not None and "nm" not in coating:
        shortest, longest = entry.coating_range_nm
        coating += f": {shortest:.0f}\u2013{longest:.0f} nm"
    return Part(
        part_number,
        entry.vendor,
        turned,
        f"{kind}, f = {entry.focal_length:.0f} mm",
        coating,
        gap_after_mm,
    )


def air_lengths(state: OpticalState, to_image: bool = True) -> tuple[Length, ...]:
    """The air between the lenses of a straight design, and behind the last (unless ``to_image`` is
    False), to be marked under its drawing; the last one with its unit. That inside a part in one
    housing is not."""
    parts = sealed_parts.parts(state)
    starts = [state.elements[part[0]].z for part in parts[1:]]
    starts += [state.image_z] if to_image else []
    ends = [state.elements[part[-1]].back_z for part in parts][: len(starts)]
    if not starts:
        return ()
    texts = [f"{start - end:.1f}" for end, start in zip(ends, starts, strict=True)]
    return tuple(
        Length(float(end), float(start), text)
        for end, start, text in zip(ends, starts, [*texts[:-1], f"{texts[-1]} mm"], strict=True)
    )


def in_plain_units(text: str) -> str:
    """A sentence of an engine as the window writes it."""
    return text.replace(" um", " \u00b5m").replace(" deg", "\u00b0")


def tie_groups(ranks: Sequence[int]) -> list[int]:
    """The ``tie_group`` of each design from the ranks a search gave them (1, 1, 1, 4, ...)."""
    order = sorted(set(ranks))
    return [order.index(rank) + 1 for rank in ranks]


@dataclass
class Teller:
    """Tells the window how far a search is.

    Attributes
    ----------
    stages : tuple of str
        What the search does, in order.
    shares : tuple of float
        About how much of the time each stage takes; they need not add up to 1.
    news : callable
        Where the progress goes.
    """

    stages: tuple[str, ...]
    shares: tuple[float, ...]
    news: News
    best: ReportedDesign | None = None
    measure: Measure | None = None

    def tell(self, stage: int, within: float, doing: str = "", can_finish: bool = False) -> None:
        """The search is at this stage, and ``within`` (0 to 1) of the way through it."""
        gone = sum(self.shares[:stage]) + min(max(within, 0.0), 1.0) * self.shares[stage]
        self.tell_gone(stage, gone, doing, can_finish)

    def tell_gone(self, stage: int, gone: float, doing: str = "", can_finish: bool = False) -> None:
        """As ``tell``, with how much of all the ``shares`` has gone."""
        self.news(
            SearchProgress(
                fraction=gone / sum(self.shares),
                stages=self.stages,
                stage=stage,
                doing=doing,
                best=self.best,
                measure=self.measure,
                can_finish=can_finish,
            )
        )
