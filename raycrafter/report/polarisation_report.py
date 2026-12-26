"""The report's card for the light's polarisation along the central ray (#592), and the rows of its
table, which the glass window shows too (``gui.polarisation_table``)."""

from __future__ import annotations

import html

from raycrafter.core.model import OpticalModel
from raycrafter.core.polarisation import (
    PolarisationResult,
    leaving_text,
    share_percent,
    share_words,
    step_name,
)
from raycrafter.report import figures

HEADINGS = (
    "Part",
    "What it does",
    "Polarisation behind it",
    "Light left",
    "Leaves the other way",
)
SHARE_COLUMN = 3  # of ``HEADINGS``
SOURCE_ROW = "The source"


def polarisation_rows(result: PolarisationResult) -> list[tuple[str, ...]]:
    """One row for the source and one per part, in the order of ``HEADINGS``."""
    rows: list[tuple[str, ...]] = [(SOURCE_ROW, "", result.source.text, share_percent(1.0), "")]
    for step in result.steps:
        left = share_words(step.share, step.share_range)
        rows.append((step_name(step), step.action, step.state.text, left, leaving_text(step)))
    return rows


def polarisation_card(model: OpticalModel) -> dict | None:
    """The card, as keyword arguments of ``report_cards.card_html``: a table per wavelength. None
    for a design with nothing polarised."""
    results = model.compute_polarisation()
    if not results:
        return None
    body = "".join(
        f"<h3>{result.wavelength_nm:g} nm</h3>{_table_html(polarisation_rows(result))}"
        for result in results
    )
    sentences = [each for result in results for each in result.warnings + result.notes]
    shares = ", ".join(
        f"{share_words(result.share, result.share_range)} at {result.wavelength_nm:g} nm"
        for result in results
    )
    return dict(
        key="polarisation",
        title="Polarisation along the central ray",
        subtitle_html=html.escape(
            f"Light left by wave plates, polarisers and beam splitter cubes: {shares}"
        ),
        body=body + figures.notes_html(list(dict.fromkeys(sentences))),
        width_class="span-6",
    )


def _table_html(rows: list[tuple[str, ...]]) -> str:
    head = "".join(f"<th>{html.escape(heading)}</th>" for heading in HEADINGS)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(cell)}</td>" for cell in row) + "</tr>" for row in rows
    )
    return f'<table class="data"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'
