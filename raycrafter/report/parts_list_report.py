"""The report's parts list (#594): what to buy for the design, with the suppliers' links.

The rules are those of ``raycrafter.core.parts_list``. The element numbers are those of the
report's Parts table, which counts from 1.
"""

from __future__ import annotations

import html

from raycrafter.core.model import OpticalModel
from raycrafter.core.parts_list import MOUNTS_NOTE, PartsList, element_texts, parts_list
from raycrafter.report.report_cards import card_html


def parts_list_card(model: OpticalModel) -> str:
    """The card with the parts list; "" for a design with nothing to list."""
    parts = parts_list(model.state, model.catalog)
    if parts.is_empty:
        return ""
    return card_html(
        "parts_list",
        "Parts to buy",
        html.escape(MOUNTS_NOTE),
        _body_html(parts),
        "span-6",
        with_help=False,
    )


def _body_html(parts: PartsList) -> str:
    body = ""
    if parts.to_order:
        rows = [
            [
                str(row.quantity),
                html.escape(row.supplier),
                _part_html(row.part_number, row.link),
                html.escape(row.description)
                + (" <b>Discontinued</b>" if row.discontinued else "")
                + (f" Now sold: {html.escape(row.replacement)}." if row.replacement else ""),
                element_texts(row.elements, first=1),
            ]
            for row in parts.to_order
        ]
        body += _table_html(("Qty", "Supplier", "Part", "Description", "Elements"), rows)
    if parts.not_to_order:
        rows = [
            [
                str(row.quantity),
                html.escape(row.description),
                "" if row.focal_length_mm is None else f"{row.focal_length_mm:.4g} mm",
                html.escape(row.size),
                html.escape(row.glass),
                html.escape(row.reason),
                element_texts(row.elements, first=1),
            ]
            for row in parts.not_to_order
        ]
        head = ("Qty", "Part", "Focal length", "Size", "Glass", "Why", "Elements")
        body += "<h3>Not to be ordered as they stand</h3>" + _table_html(head, rows)
    return body


def _part_html(part_number: str, link: str | None) -> str:
    text = html.escape(part_number)
    if link is None:
        return text
    return f'<a href="{html.escape(link, quote=True)}" target="_blank" rel="noopener">{text}</a>'


def _table_html(head: tuple[str, ...], rows: list[list[str]]) -> str:
    """A report table; ``rows`` hold HTML already escaped."""
    head_html = "".join(f"<th>{label}</th>" for label in head)
    rows_html = "".join(
        "<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows
    )
    return (
        f'<div class="table-scroll"><table class="data"><thead><tr>{head_html}</tr></thead>'
        f"<tbody>{rows_html}</tbody></table></div>"
    )
