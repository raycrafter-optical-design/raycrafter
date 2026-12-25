"""Where Jupiter's Great Red Spot is now, fetched from IMCCE (#417). Qt-free.

The spot drifts in longitude unevenly, so the eyepiece view (``core.jupiter``) draws it from a
``RedSpotTrack`` kept fresh: ``fetch_red_spot_track`` asks IMCCE's JGRS web service, which
follows the JUPOS project's measures of the spot (and extrapolates them a little ahead), for
its System II longitude today and ``DRIFT_SPAN_DAYS`` later, which give the drift. The window
calls it once, on a thread, when Jupiter is first shown; ``scripts/update_red_spot.py`` calls
it at each release to refresh ``core.jupiter.STORED_RED_SPOT``, used without a network.

The request names only the program ("RayCrafter"), as the service asks; nothing about the user.
"""

from __future__ import annotations

import http.client
import json
import urllib.error
import urllib.request
from datetime import UTC, date, datetime

from raycrafter.core.jupiter import RedSpotTrack

JGRS_URL = (
    "https://ssp.imcce.fr/webservices/vo-tools/jgrs/?q=ephemeris&-ep={day}T00:00:00"
    "&-nbd=2&-step={span}d&-mime=json&-from=RayCrafter"
)
DRIFT_SPAN_DAYS = 30
FETCH_TIMEOUT_S = 10.0


def fetch_red_spot_track(
    today: date | None = None, timeout_s: float = FETCH_TIMEOUT_S
) -> RedSpotTrack | None:
    """The Red Spot's longitude today and its drift, from IMCCE's JGRS; None when it cannot be
    reached or answers oddly. Never raises: no network is normal."""
    today = today or datetime.now(UTC).date()
    url = JGRS_URL.format(day=today.isoformat(), span=DRIFT_SPAN_DAYS)
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as response:  # noqa: S310
            records = json.load(response)["data"]
        first, later = (float(record["GRS long"]) for record in records[:2])
    except urllib.error.HTTPError as error:
        error.close()  # the error is also the server's reply
        return None
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
        return None
    drift = ((later - first + 180.0) % 360.0 - 180.0) / DRIFT_SPAN_DAYS
    return RedSpotTrack(
        longitude_deg=round(first % 360.0, 2),
        on=today,
        drift_deg_per_day=round(drift, 4),
        source=f"IMCCE JGRS, {today.isoformat()}",
    )
