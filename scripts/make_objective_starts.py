"""Write ``raycrafter/core/objective_starts.json``: the refractor objectives' stored starting points.

Run it after changing an objective type, its glasses, or the merit of
``raycrafter.core.objective_design`` (#420):

    uv run python scripts/make_objective_starts.py

It solves each type at every half stop of focal ratio from its thin-lens start (a minute or so).
"""

from __future__ import annotations

import json

from raycrafter.core.objective_design import STARTS_FILE, make_stored_starts


def main() -> None:
    """Solve the starting points and write them."""
    STARTS_FILE.write_text(json.dumps(make_stored_starts(), indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {STARTS_FILE}")


if __name__ == "__main__":
    main()
