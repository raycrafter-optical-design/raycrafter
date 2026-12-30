"""What a search judged by its image asked for, as far as its comparison page says it (#622).

``asked_image_scene`` makes an ``ImageScene`` of the values of the form, as ``collection_adapter.asked_scene``
does for paths onto a detector. It has no Qt code.
"""

from __future__ import annotations

from dataclasses import dataclass

from raycrafter.core.build_limits import (
    FROM_BEAM,
    FROM_OBJECT,
    FROM_OBJECTIVE,
    FROM_SCANNER,
    FROM_SOURCE,
    BuildLimits,
    limits_of,
)
from raycrafter.core.design_request import EXPAND
from raycrafter.core.search_form import Values
from raycrafter.core.search_forms import (
    BETTER_LENS,
    EXPANDER,
    MIRROR_RELAY,
    SCAN_AND_TUBE,
    SCAN_LENS,
    TUBE_LENS,
)
from raycrafter.core.source_forms import COLLIMATOR, IMAGING
from raycrafter.core.state import state_from_dict

SOURCES = {
    TUBE_LENS: FROM_OBJECTIVE,
    SCAN_LENS: FROM_SCANNER,
    SCAN_AND_TUBE: FROM_SCANNER,
    MIRROR_RELAY: FROM_SCANNER,
    EXPANDER: FROM_BEAM,
    COLLIMATOR: FROM_SOURCE,
    IMAGING: FROM_OBJECT,
}
RELAYS = (SCAN_AND_TUBE, MIRROR_RELAY)
F_TAN, F_THETA = "f-tan", "f-theta"


@dataclass(frozen=True)
class ImageScene:
    """A search judged by its image.

    Attributes
    ----------
    key : str
        Which search it is.
    asked : str
        What it was asked for, in one line.
    limits : str
        How far the parts may be off in its builds, in words; empty if it simulated none.
    source_name : str
        What the light comes from: "Beam", "Objective", "Scanner", "Source" or "Object".
    aperture_mm : float or None
        Of a relay, the diameter of the back aperture, or of the widest beam that the next mirror takes;
        None if that mirror is not named.
    asked_mm : float or None
        Of a relay, how wide the light is to be there.
    """

    key: str
    asked: str
    limits: str
    source_name: str
    aperture_mm: float | None = None
    asked_mm: float | None = None

    @property
    def is_parallel(self) -> bool:
        """The light leaves parallel, and no lens stands behind to judge it with."""
        return self.key == EXPANDER

    @property
    def leaves_parallel(self) -> bool:
        """The light of a source leaves parallel: an ideal lens behind judges it."""
        return self.key == COLLIMATOR

    @property
    def is_relay(self) -> bool:
        return self.key in RELAYS

    @property
    def ends_at_mirror(self) -> bool:
        """What there is to build ends at the next mirror: no image plane, nor the ideal lens that the bench
        may have behind it."""
        return self.key == MIRROR_RELAY

    @property
    def is_scanned(self) -> bool:
        return self.source_name == FROM_SCANNER

    @property
    def goes_onto(self) -> str:
        """Where a relay brings the light."""
        return "next mirror" if self.key == MIRROR_RELAY else "back aperture"

    @property
    def mapping(self) -> str:
        """What the place of the image should go by: a scanner turns evenly in angle. Behind a relay an ideal
        lens makes the image, by the tangent: an error of that rule is the relay's own."""
        return F_THETA if self.is_scanned and not self.is_relay else F_TAN


def asked_image_scene(
    key: str, values: Values, asked: str, bench: dict | None = None
) -> ImageScene | None:
    """The scene of a search (``key``: which), from the values it was started with and its line on what was
    asked for; None for a search that is not judged by an image.

    ``bench``: the design it was started with, for a better lens in a beam expander, whose builds have that
    design's own tolerances."""
    if key == BETTER_LENS and values.get("task") == EXPAND and bench is not None:
        tolerances = state_from_dict(bench).tolerances
        words = BuildLimits.of(tolerances, FROM_BEAM).words
        if any(not each.is_empty for each in tolerances.element_tolerances.values()):
            words += "; some parts have limits of their own"
        return ImageScene(EXPANDER, asked, words, FROM_BEAM)
    if key not in SOURCES:
        return None
    aperture_mm = asked_mm = None
    if key in RELAYS:
        from raycrafter.core.scan_relay_form import light_goes_onto_mm

        aperture_mm = asked_mm = float(light_goes_onto_mm(values))
    if key == MIRROR_RELAY:
        aperture_mm = _next_mirror_takes_mm(values)
    limits = limits_of(values, SOURCES[key])
    return ImageScene(key, asked, limits.words, SOURCES[key], aperture_mm, asked_mm)


def _next_mirror_takes_mm(values: Values) -> float | None:
    """The widest beam that stays on the next mirror as it stands at rest; None if it is not named."""
    from raycrafter.core.scan_lens_request import widest_beam_mm
    from raycrafter.core.scan_relay_form import PLAIN
    from raycrafter.lenscatalog.scanners import find_scanner

    name = values.get("next_mirror", PLAIN)
    return None if name == PLAIN else float(widest_beam_mm(find_scanner(name), 0.0))
