"""The tolerance report's card "What to make adjustable" (#642): which adjustments are enough, what
builds reach with them, and how far and how finely each is set (``core.tolerance_adjustments``)."""

from __future__ import annotations

import html

from raycrafter.core.tolerance_adjustments import (
    GAP,
    TURN,
    WORTH_STREHL,
    Adjustment,
    AdjustmentPlan,
)
from raycrafter.report.report_cards import card_html


def adjustments_card(plan: AdjustmentPlan) -> str:
    """The card: a row for each adjustment, each together with those above it."""
    rows = [
        "<tr><td>Focus only</td><td></td><td></td>"
        f"<td>{plan.focus_only_nine_in_ten:.2f}</td><td>{plan.focus_only_median:.2f}</td></tr>"
    ]
    rows += [
        f"<tr><td><b>{html.escape(_what(each))}</b></td>"
        f"<td>±{_amount(each.travel, each.is_angle)}{' or more' if each.travel_is_limit else ''}</td>"
        f"<td>±{_amount(each.precision, each.is_angle)}</td>"
        f"<td><b>{each.nine_in_ten_strehl:.2f}</b></td><td>{each.median_strehl:.2f}</td></tr>"
        for each in plan.adjustments
    ]
    table = (
        '<div class="table-scroll"><table class="data"><thead><tr><th>Adjust, with all above it</th>'
        "<th>Travel</th><th>Set to within</th><th>9 builds in 10 reach</th><th>Typical build</th>"
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
    )
    if plan.adjustments:
        note = (
            "Set them for the best image over the <b>whole field</b>, not only its centre, and "
            "refocus. The Strehl ratios assume that this is done perfectly: a real alignment ends "
            "a little lower."
        )
    else:
        note = f"No adjustment beside the focus wins {WORTH_STREHL:g} of Strehl ratio."
    return card_html(
        "tol_adjust",
        "What to make adjustable",
        f"The fewest adjustments that win back most; {plan.builds} simulated builds, traced again "
        "after each",
        f"{table}<p>{note}</p>",
        "span-6",
    )


def _what(adjustment: Adjustment) -> str:
    if adjustment.kind == GAP:
        return f"Gap {adjustment.part}"
    words = "turn about the light" if adjustment.kind == TURN else adjustment.kind
    return f"{adjustment.part}: {words}"


def _amount(value: float, is_angle: bool) -> str:
    """An angle in arcminutes, a length in mm or, below 0.1 mm, in um."""
    if is_angle:
        return f"{value * 60.0:.2g}\u2032"
    return f"{value:.2g} mm" if value >= 0.1 else f"{value * 1000.0:.2g} \u00b5m"
