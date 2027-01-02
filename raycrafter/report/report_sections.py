"""The design report in parts (stage 2 of the report redesign): the cards, in the order the page
builds them, are sorted into named sections, each with a heading that folds it away, a line
reading off its main number, and a place in the bar of section names at the top.
"""

from __future__ import annotations

import html
import re

# The sections, in page order: id, name. A card belongs to the section that lists its key.
SECTIONS = (
    ("layout", "Layout"),
    ("rays", "Rays"),
    ("field", "Field of view"),
    ("wavefront", "Wavefront and aberrations"),
    ("image", "Image quality"),
    ("colour", "Colour"),
    ("pupils", "Pupils and detector"),
    ("glass", "Glass"),
    ("buy", "Parts list"),
)
# A design to collect light (``availability.collects_light``): where its light goes comes first (#611)
LIGHT_FIRST = (SECTIONS[0], ("pupils", "Light and detector"), *SECTIONS[1:6], *SECTIONS[7:])
# The order follows the way a design is read (#346): where the rays land, how that changes
# across the field, the wavefront, then the image it makes. Within a section the cards are
# in the order listed here.
CARDS_OF_SECTION = {
    "layout": ("rays", "parts", "beam_crossing", "view_3d"),
    "rays": ("spot", "ray_fan", "through_focus", "focal_rays"),
    "field": ("footprint", "grid_distortion", "field", "rms_vs_field", "vignetting", "distortion"),
    "wavefront": (
        "opd_fan",
        "wavefront_map",
        "zernike",
        "wavefront_vs_field",
        "scan_map",
        "seidel",
        "incident_angles",
    ),
    "image": (
        "psf",
        "two_photon",
        "two_photon_scan",
        "two_photon_images",
        "encircled_energy",
        "mtf",
    ),
    "colour": ("colour_spot", "colour_mtf", "focal_shift"),
    "pupils": (
        "footprint_diagram",
        "back_aperture",
        "pupil_walk",
        "pupil_power",
        "collection",
        "target",
        "phantom",
        "phantom-detector",
        "phantom-loss",
        "phantom-angle",
        "phantom-focus",
        "phantom-radius",
        "detector",
    ),
    "glass": ("transmission", "polarisation", "dispersion"),
    "buy": ("parts_list",),
}
OTHER = ("other", "More")  # a card nobody listed (a new analysis) is not lost
EVALUATION = ("evaluation", "At the evaluation plane")  # its own part, after the others

# The tolerance report's sections (stage 6): the same machinery, other names.
TOLERANCE_SECTIONS = (
    ("verdict", "Verdict"),
    ("errors", "Which errors matter"),
    ("builds", "Real builds"),
    ("method", "Method"),
)
TOLERANCE_CARDS_OF_SECTION = {
    "verdict": ("tol_verdict", "tol_design", "tol_yield", "tol_adjust"),
    "errors": ("tol_ranked", "tol_holder"),
    "builds": ("tol_light", "tol_focal", "tol_shim", "tol_other"),
    "method": ("tol_method",),
}
_CARD_KEY = re.compile(r'<section class="card [^"]*" data-card="([^"]+)"')


_CARD_WIDTH = re.compile(r'<section class="card span-(\d)')
_CARD_ID = re.compile(r'<section class="card [^"]*" data-card="[^"]+" id="([^"]+)"')


def card_ids(page_html: str) -> set[str]:
    """The ids of the cards in ``page_html`` ("card-spot", "card-ep-spot", ...): what a link
    to ``#card-<key>`` may point at."""
    return set(_CARD_ID.findall(page_html))


def card_key(card: str) -> str:
    """The key a card was made with (``report_cards.card_html`` writes it as ``data-card``)."""
    match = _CARD_KEY.match(card)
    return "" if match is None else match.group(1)


def group_cards(
    cards: list[str],
    sections: tuple[tuple[str, str], ...] = SECTIONS,
    cards_of_section: dict[str, tuple[str, ...]] = CARDS_OF_SECTION,
) -> dict[str, list[str]]:
    """The non-empty cards by section id, in page order, each section's cards in the order it
    lists them (a card it does not list, in More, in the order given)."""
    section_of_card = {key: name for name, keys in cards_of_section.items() for key in keys}
    place = {key: index for keys in cards_of_section.values() for index, key in enumerate(keys)}
    grouped: dict[str, list[str]] = {}
    for card in sorted((card for card in cards if card), key=lambda c: place.get(card_key(c), 0)):
        grouped.setdefault(section_of_card.get(card_key(card), OTHER[0]), []).append(card)
    order = [name for name, _title in (*sections, OTHER)]
    return {name: grouped[name] for name in order if name in grouped}


def part_html(part_id: str, title: str, reading: str, body: str) -> str:
    """One section: its heading (a button that folds it, with its reading beside it) and body."""
    reading_html = f'<span class="reading">{html.escape(reading)}</span>' if reading else ""
    return (
        f'<section class="part" id="sec-{part_id}" data-part="{part_id}">'
        f'<h2 class="part-head"><button type="button" class="part-toggle" aria-expanded="true">'
        f'<span class="part-name">{html.escape(title)}</span>{reading_html}</button></h2>'
        f'<div class="part-body">{body}</div></section>'
    )


# Wide, low plots that cannot be read at a third of the page: they never stand three to a row.
NEVER_THIRDS = ("phantom-loss", "phantom-angle", "phantom-focus", "phantom-radius")


def fill_rows(cards: list[str]) -> list[str]:
    """A section's cards with widths that fill the rows of the page (six columns): two to a row,
    the last three together where their number is odd, so that no card stands alone with an empty
    space beside it or is far wider than its plot needs. Of two in a row that were made of
    different widths the narrow one stays narrow. Full-width cards, and a card with no other to
    share its row, are left as they are, and so is the last where one of three would be unreadable
    at a third of the page (``NEVER_THIRDS``)."""
    widths = [int(match.group(1)) if (match := _CARD_WIDTH.match(card)) else 6 for card in cards]
    narrow = [index for index, width in enumerate(widths) if width < 6]
    while len(narrow) > 1:
        three = len(narrow) == 3 and not any(
            card_key(cards[index]) in NEVER_THIRDS for index in narrow
        )
        row, narrow = (narrow, []) if three else (narrow[:2], narrow[2:])
        if len(row) == 3:
            new_widths = [2, 2, 2]
        elif widths[row[0]] == widths[row[1]]:
            new_widths = [3, 3]
        else:
            new_widths = [2, 4] if widths[row[0]] < widths[row[1]] else [4, 2]
        for index, width in zip(row, new_widths, strict=True):
            widths[index] = width
    return [
        _CARD_WIDTH.sub(f'<section class="card span-{width}', card, count=1)
        for card, width in zip(cards, widths, strict=True)
    ]


def parts_html(
    cards: list[str],
    readings: dict[str, str],
    evaluation_body: str = "",
    sections: tuple[tuple[str, str], ...] = SECTIONS,
    cards_of_section: dict[str, tuple[str, ...]] = CARDS_OF_SECTION,
    full_rows: bool = False,
) -> tuple[str, list[tuple[str, str]]]:
    """The page's sections as HTML, and the (id, title) of each for the bar of names. The
    evaluation plane's cards (already a grid, ``evaluation_body``) come last.
    ``full_rows``: ``fill_rows`` sets the widths of the others."""
    titles = dict((*sections, OTHER))
    parts, names = [], []
    for part_id, section_cards in group_cards(cards, sections, cards_of_section).items():
        if full_rows:
            section_cards = fill_rows(section_cards)
        grid = f'<div class="grid">{"".join(section_cards)}</div>'
        parts.append(part_html(part_id, titles[part_id], readings.get(part_id, ""), grid))
        names.append((part_id, titles[part_id]))
    if evaluation_body:
        part_id, title = EVALUATION
        parts.append(part_html(part_id, title, readings.get(part_id, ""), evaluation_body))
        names.append((part_id, title))
    return "".join(parts), names


def nav_html(names: list[tuple[str, str]], legend: str = "") -> str:
    """The bar of section names that stays at the top of the window; it also holds the
    data and print buttons (``keys.js``, ``report.js``) and the row of fields
    under them or the grid of scan points between them (``legend``)."""
    links = "".join(
        f'<a href="#sec-{part_id}">{html.escape(title)}</a>' for part_id, title in names
    )
    return (
        f'<nav class="sections" aria-label="Sections"><div class="links">{links}</div>'
        '<div class="tools"><button type="button" id="download-data" title="Download every plotted curve as JSON">'
        'Data</button><button type="button" id="print-button" title="Print or save as PDF">'
        f"Print</button></div>{legend}</nav>"
    )
