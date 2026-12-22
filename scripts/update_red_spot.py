"""Refresh the Great Red Spot's stored longitude (``core.jupiter.STORED_RED_SPOT``) from IMCCE.

Run at each release (``agent_docs/releasing.md``): ``uv run python scripts/update_red_spot.py``.
It rewrites the one line that holds the stored track; review and commit the change.
"""

import re
import sys
from pathlib import Path

from raycrafter.red_spot_fetch import fetch_red_spot_track

JUPITER_MODULE = Path(__file__).resolve().parent.parent / "raycrafter" / "core" / "jupiter.py"
STORED_LINE = re.compile(r"^STORED_RED_SPOT = RedSpotTrack\(.*\)$", re.MULTILINE)


def main() -> int:
    track = fetch_red_spot_track()
    if track is None:
        print("IMCCE's JGRS service could not be reached; nothing changed.")
        return 1
    line = (
        f"STORED_RED_SPOT = RedSpotTrack({track.longitude_deg}, "
        f"date({track.on.year}, {track.on.month}, {track.on.day}), "
        f'{track.drift_deg_per_day}, "{track.source}")'
    )
    text = JUPITER_MODULE.read_text(encoding="utf-8")
    if len(STORED_LINE.findall(text)) != 1:
        print(f"Expected one STORED_RED_SPOT line in {JUPITER_MODULE}; nothing changed.")
        return 1
    JUPITER_MODULE.write_text(STORED_LINE.sub(line, text), encoding="utf-8")
    print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
