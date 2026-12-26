"""Filtering and grouping catalogue lenses for the lens picker.

This is the logic behind the GUI's lens browser (the "Add catalogue lens" tool), kept free of Qt so it can be
tested on its own and reused by other front ends. ``LensFilter`` decides which lenses are shown;
``group_for_tree`` arranges them as category -> size (a diameter, or a rectangle's width and
height) -> lenses. ``search_catalog`` is
the simpler keyword-and-range search used by scripts and AI agents.

Example
-------
>>> from raycrafter.lenscatalog import thorlabs
>>> from raycrafter.lenscatalog.selection import LensFilter, group_for_tree
>>> lenses = thorlabs.load_lenses().values()
>>> shown = LensFilter(search_text="LA1").apply(lenses)
>>> tree = group_for_tree(shown)
>>> list(tree)
['Spherical lenses']
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from raycrafter.lenscatalog import whitebox
from raycrafter.lenscatalog.catalog import (
    CATEGORY_ORDER,
    DESIGN_CATEGORIES,
    UNCOATED,
    CatalogEntry,
)
from raycrafter.lenscatalog.outside_sizes import SIZE_TOLERANCE_MM

MM_PER_INCH = 25.4
# Diameters that are these fractions of an inch are labelled in inches too, e.g. 'Ø 25.4 mm (1")'.
INCH_DIAMETER_LABELS = {0.25: '1/4"', 0.5: '1/2"', 1.0: '1"', 1.5: '1.5"', 2.0: '2"', 3.0: '3"'}

# What the lens browser groups a lens under: its diameter (mm), or a rectangular lens's width
# and height (mm, ``CatalogEntry.rectangle_mm``).
SizeKey = float | tuple[float, float]


@dataclass
class LensFilter:
    """Which lenses the lens browser shows.

    Attributes
    ----------
    vendor : str or None
        Show only this vendor's lenses; None shows every vendor's.
    coating : str or None
        Show only lenses with this coating name; None shows every coating.
    focal_length_range_mm : (float, float) or None
        Show only lenses whose |focal length| lies within this range (inclusive, mm).
        None means no limit. The magnitude is used so that one range serves both positive
        and negative lenses; the sign is chosen with ``hide_positive`` and ``hide_negative``.
    diameter_range_mm : (float, float) or None
        Show only lenses whose diameter (``CatalogEntry.outer_diameter_mm``) lies within
        this range (inclusive, mm). None means no limit.
    hide_positive, hide_negative : bool
        Leave out converging or diverging lenses.
    search_text : str
        Show only lenses that match every word of this (see ``matches_search``).
    wavelengths_nm : tuple of float or None
        Show only lenses whose coating suits all these wavelengths (see
        ``CatalogEntry.suits_wavelengths``); None shows every coating.
    lenses_only : bool
        Leave out the mirrors, off-axis parabolas among them (#481): for choosing a lens to
        replace another.
    keep_black_boxes : bool
        Keep the black boxes that ``wavelengths_nm`` would leave out: the lens browser shows
        them all, with those that cannot be used faded (``is_usable``).
    """

    coating: str | None = None
    focal_length_range_mm: tuple[float, float] | None = None
    diameter_range_mm: tuple[float, float] | None = None
    hide_positive: bool = False
    hide_negative: bool = False
    search_text: str = ""
    wavelengths_nm: tuple[float, ...] | None = None
    vendor: str | None = None
    lenses_only: bool = False
    keep_black_boxes: bool = False

    def matches(
        self, entry: CatalogEntry, check_focal_length: bool = True, check_diameter: bool = True
    ) -> bool:
        """True if the lens should be shown.

        The browser sets each range slider's limits from the lenses that pass every other
        test, so either range test can be left out with ``check_focal_length=False`` or
        ``check_diameter=False``.
        """
        if self.vendor is not None and entry.vendor != self.vendor:
            return False
        if self.lenses_only and entry.is_mirror:
            return False
        if self.coating is not None and entry.coating != self.coating:
            return False
        kept_anyway = self.keep_black_boxes and entry.vendor == whitebox.VENDOR_NAME
        if (
            self.wavelengths_nm is not None
            and not kept_anyway
            and not entry.suits_wavelengths(self.wavelengths_nm)
        ):
            return False
        if entry.is_negative and self.hide_negative:
            return False
        if not entry.is_negative and self.hide_positive:
            return False
        if not matches_search(entry, self.search_text):
            return False
        if check_focal_length and not _within(abs(entry.focal_length), self.focal_length_range_mm):
            return False
        return not check_diameter or _within(entry.outer_diameter_mm, self.diameter_range_mm)

    def apply(self, entries: Iterable[CatalogEntry]) -> list[CatalogEntry]:
        """The entries that should be shown, in their original order."""
        return [entry for entry in entries if self.matches(entry)]


def is_usable(entry: CatalogEntry, wavelengths_nm: Iterable[float]) -> bool:
    """False for a black box that has no data at one of these wavelengths (nm), which the bench
    would refuse. Any other lens can be used at any wavelength, whatever its coating."""
    return entry.vendor != whitebox.VENDOR_NAME or entry.suits_wavelengths(wavelengths_nm)


def matches_search(entry: CatalogEntry, search_text: str) -> bool:
    """True if every word of the search is found in the lens (case does not matter).

    A word is found anywhere in the part number, or at the start of a word of the vendor's
    name, the short name or the description, so that "la" does not find every "plano" lens.

    Example
    -------
    >>> from raycrafter.lenscatalog import thorlabs
    >>> lens = thorlabs.load_lenses()["LA1509-A"]
    >>> matches_search(lens, "a1509 convex"), matches_search(lens, "onvex")
    (True, False)
    """
    words = search_text.lower().split()
    part_number = entry.part_number.lower()
    text = f"{entry.vendor} {entry.short_name} {entry.description}".lower()
    return all(
        word in part_number or re.search(rf"(?<![a-z0-9]){re.escape(word)}", text) for word in words
    )


def search_catalog(
    entries: Iterable[CatalogEntry],
    query: str = "",
    min_focal_length_mm: float | None = None,
    max_focal_length_mm: float | None = None,
    min_diameter_mm: float | None = None,
    category: str | None = None,
) -> list[CatalogEntry]:
    """The lenses that pass every given filter: those still sold, then the discontinued ones
    (unless asked for by part number), each shortest |focal length| first.

    This is the search offered to scripts and AI agents (the picker uses ``LensFilter``).

    Parameters
    ----------
    entries : iterable of CatalogEntry
        The lenses to search, e.g. ``thorlabs.load_lenses().values()``.
    query : str
        Text that must appear in the part number, family, coating, vendor or description
        (case does not matter).
    min_focal_length_mm, max_focal_length_mm : float, optional
        Limits on the *signed* focal length: a diverging lens has a negative one.
    min_diameter_mm : float, optional
        Smallest acceptable outside diameter, by which lenses are sold: 25.4 finds the 1 inch
        ones. The lens's one size where no outside one is known; a rectangular lens's height
        (``CatalogEntry.glass_diameter_mm``, #145). Less may be clear: ``clear_diameter_mm``.
    category : str, optional
        One of ``catalog.CATEGORY_ORDER``, e.g. ``"Achromats"`` (case does not matter).

    Returns
    -------
    list of CatalogEntry
        Discontinued parts last, but those whose part number starts with ``query`` are with the
        others; each group sorted by |focal length|, then part number.

    Example
    -------
    >>> from raycrafter.lenscatalog import thorlabs
    >>> found = search_catalog(
    ...     thorlabs.load_lenses().values(),
    ...     "AC254-100",
    ...     min_focal_length_mm=99,
    ...     max_focal_length_mm=101,
    ... )
    >>> sorted(entry.part_number for entry in found)
    ['AC254-100-A', 'AC254-100-AB', 'AC254-100-B', 'AC254-100-C', 'AC254-100-E', 'AC254-100-E3']
    """
    needle = query.lower()
    matches = []
    for entry in entries:
        text = (
            f"{entry.part_number} {entry.family} {entry.coating} {entry.vendor} {entry.description}"
        ).lower()
        if needle not in text:
            continue
        if min_focal_length_mm is not None and entry.focal_length < min_focal_length_mm:
            continue
        if max_focal_length_mm is not None and entry.focal_length > max_focal_length_mm:
            continue
        if (
            min_diameter_mm is not None
            and entry.glass_diameter_mm < min_diameter_mm - SIZE_TOLERANCE_MM
        ):
            continue
        if category is not None and entry.category.lower() != category.lower():
            continue
        matches.append(entry)

    # What can still be bought comes first, unless the search names the part: "AC508" would else
    # put the AC508-200 after every AC508 still sold, past the limit of a search by an agent.
    # Lenses before mirrors of the same focal length: most searches are for a lens.
    def is_offered_last(entry: CatalogEntry) -> bool:
        is_named = needle != "" and entry.part_number.lower().startswith(needle)
        return entry.discontinued and not is_named

    matches.sort(
        key=lambda entry: (
            is_offered_last(entry),
            abs(entry.focal_length),
            entry.is_mirror,
            entry.part_number,
        )
    )
    return matches


def _within(value: float, value_range: tuple[float, float] | None) -> bool:
    """True if ``value`` lies in the inclusive range; every value lies in a range of None."""
    return value_range is None or value_range[0] <= value <= value_range[1]


def available_coatings(entries: Iterable[CatalogEntry]) -> list[str]:
    """The distinct coating names of the given lenses: UNCOATED first, then alphabetical."""
    coatings = {entry.coating for entry in entries}
    return sorted(coatings, key=lambda coating: (coating != UNCOATED, coating))


def available_vendors(entries: Iterable[CatalogEntry]) -> list[str]:
    """The vendors of the given lenses, each once, in the order they first appear."""
    return list(dict.fromkeys(entry.vendor for entry in entries))


def focal_length_span_mm(entries: Iterable[CatalogEntry]) -> tuple[float, float] | None:
    """Smallest and largest |focal length| (mm) of the given lenses; None if there are none."""
    magnitudes = [abs(entry.focal_length) for entry in entries]
    if not magnitudes:
        return None
    return min(magnitudes), max(magnitudes)


def diameter_span_mm(entries: Iterable[CatalogEntry]) -> tuple[float, float] | None:
    """Smallest and largest diameter (mm) of the given lenses; None if there are none."""
    diameters = [entry.outer_diameter_mm for entry in entries]
    if not diameters:
        return None
    return min(diameters), max(diameters)


def tree_order(entry: CatalogEntry) -> tuple:
    """Sort key for the lens browser: positive lenses before negative, then shortest |f| first.

    The part number breaks ties, so lenses that differ only in coating sit together.
    """
    return (entry.is_negative, abs(entry.focal_length), entry.part_number)


def size_key(entry: CatalogEntry) -> SizeKey:
    """The size a lens is grouped under in the lens browser: its diameter (mm,
    ``outer_diameter_mm``), or a rectangular lens's width and height (mm)."""
    return entry.rectangle_mm if entry.rectangle_mm is not None else entry.outer_diameter_mm


def _size_order(key: SizeKey | None) -> tuple[float, ...]:
    """Sort key of a size group: by the larger dimension, then round before rectangular."""
    if key is None:
        return (0.0,)
    if isinstance(key, tuple):
        return (max(key), 1.0, *key)
    return (key, 0.0)


def group_for_tree(
    entries: Iterable[CatalogEntry],
    current_first: bool = False,
) -> dict[str, dict[SizeKey | None, list[CatalogEntry]]]:
    """Arrange lenses as category -> size (``size_key``) -> lenses, ready to show as a tree.

    Categories follow CATEGORY_ORDER (empty ones are left out), sizes increase (by the larger
    side of a rectangle), and the lenses of each size are ordered by ``tree_order``. A category
    of complete designs (``catalog.DESIGN_CATEGORIES``) is not divided by size: all its lenses
    are under the size None. With ``current_first`` (for suggestions, such as a replacement)
    the discontinued lenses of each size come after all the others.
    """

    def order(entry: CatalogEntry) -> tuple:
        return (current_first and entry.discontinued, *tree_order(entry))

    grouped: dict[str, dict[SizeKey | None, list[CatalogEntry]]] = {}
    for entry in entries:
        size = None if entry.category in DESIGN_CATEGORIES else size_key(entry)
        grouped.setdefault(entry.category, {}).setdefault(size, []).append(entry)

    ordered: dict[str, dict[SizeKey | None, list[CatalogEntry]]] = {}
    for category in sorted(grouped, key=CATEGORY_ORDER.index):
        ordered[category] = {
            size: sorted(grouped[category][size], key=order)
            # A design category has only the one key, None.
            for size in sorted(grouped[category], key=_size_order)
        }
    return ordered


def size_label(size: SizeKey) -> str:
    """Tree label for a size group, e.g. 'Ø 25.4 mm (1")', 'Ø 6 mm' or, for a rectangle (width
    by height), '22 x 20 mm'."""
    if isinstance(size, tuple):
        width_mm, height_mm = size
        return f"{width_mm:g} x {height_mm:g} mm"
    diameter_mm = size
    label = f"Ø {diameter_mm:g} mm"
    inches = round(diameter_mm / MM_PER_INCH, 3)
    if inches in INCH_DIAMETER_LABELS:
        label += f" ({INCH_DIAMETER_LABELS[inches]})"
    return label
