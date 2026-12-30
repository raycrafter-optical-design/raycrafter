"""The numbers a tolerance report page carries, for reading it again (#296).

The page holds, as JSON in a ``<script type="application/json">`` element that the browser
does not run, the analysis's numbers (``tolerance_advice.result_and_advice``) and the design
it ran on (``state_to_dict``, without the record of an imported file, which changes no
tolerance number). ``read_data`` reads them back, so that a saved report reopened in the
window can be read by ``get_open_tolerance_report``. No Qt.

The design has infinite radii (flat surfaces), so the JSON is Python's: ``Infinity`` and
``NaN`` are written as such.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace

from raycrafter.core.state import OpticalState, state_from_dict, state_to_dict
from raycrafter.core.tolerance_advice import result_and_advice
from raycrafter.core.tolerance_analyses import ToleranceResult

# A later, incompatible layout gets a new number: a page of another number is not read.
FORMAT = 1
_OPENING = '<script type="application/json" id="tolerance-data">'
_CLOSING = "</script>"


@dataclass(frozen=True)
class PageData:
    """What ``read_data`` finds: ``result`` as ``result_and_advice`` gave it, the ``design``
    as ``state_to_dict`` data and its name (``title``, empty if it was never saved)."""

    result: dict
    design: dict
    title: str


def data_script(result: ToleranceResult | dict, state: OpticalState, title: str) -> str:
    """The ``<script>`` element holding a report's numbers: an analysis, or those of a design with no image
    (``bench_tolerance``) as they are."""
    data = {
        "format": FORMAT,
        "title": title,
        "result": result if isinstance(result, dict) else result_and_advice(result),
        "design": state_to_dict(replace(state, imported_from=None)),
    }
    # "<" only occurs inside JSON strings: written as \u003c, no label can end the element
    # early ("</script>") or upset the browser's parser ("<!--").
    text = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    return f"{_OPENING}{text}{_CLOSING}"


def read_data(page: str) -> PageData | None:
    """The numbers a report page holds, or None if it holds none that can be read: a page of
    an earlier version of RayCrafter, or one damaged or edited since. Never raises."""
    start = page.find(_OPENING)
    end = page.find(_CLOSING, start + len(_OPENING))
    if start < 0 or end < 0:
        return None
    try:
        data = json.loads(page[start + len(_OPENING) : end])
        result = data["result"]
        monte_carlo = result.get("monte_carlo")
        if data["format"] != FORMAT or not isinstance(monte_carlo, dict | None):
            return None
        # Through the state and back: tuples, enums and integer keys as they are compared.
        design = state_to_dict(state_from_dict(data["design"]))
        return PageData(result, design, str(data["title"]))
    except Exception:  # anything at all may be wrong with a hand-edited page
        return None
