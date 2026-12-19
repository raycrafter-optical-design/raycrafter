"""What the eyepiece view shows (#417): its targets, how wide the view is, and the result.

``compute_eyepiece_view`` is what the window's "Eyepiece" tab and scripts call: the design's
pupil (``eyepiece_view.telescope_pupil``), the seeing (``seeing.Seeing``) and one frame of the
chosen target, at a zoom. The pupil and the seeing take a fraction of a second to make and
change only with the design or the grade, so an ``EyepieceViewCache`` keeps the last of each
between calls (an animation's frames, a change of target or zoom).

**Zoom.** 1 shows the whole field (the true field, just inside the picture's shorter side); 2,
4, ... that much less sky. ``AUTOMATIC`` (None) shows the target's closest pair at about a
fifth of the shorter side (``AUTO_SPAN``), but never less than ``AUTO_LEAST_AIRY`` lambda / D,
so that the diffraction pattern is seen whole, and never more than the field. The picture may
be wider than it is tall (``aspect``), to fill the window's pane.

It has no Qt code.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

from raycrafter.core.double_stars import DOUBLE_STARS, double_star
from raycrafter.core.eyepiece_view import (
    EyepieceSetup,
    TelescopePupil,
    eyepiece_view_reason,
    telescope_pupil,
)
from raycrafter.core.seeing import PICKERING_SEEING_ARCSEC, Seeing
from raycrafter.core.sky_picture import SkyPicture, render_stars
from raycrafter.core.state import OpticalState, state_to_dict

AUTOMATIC = None
ZOOMS = (1, 2, 4, 8, 16, 32, 64, 128)
AUTO_SPAN = 5.0  # the closest pair's separation is this many times less than the width
AUTO_LEAST_AIRY = 16.0  # an automatic view is at least this many lambda / D wide
FIELD_MARGIN = 1.04  # the whole field's width over the true field's
DEFAULT_PIXELS = 480
PICKERING_NAMES = {
    1: "very poor",
    2: "very poor",
    3: "poor",
    4: "poor",
    5: "moderate",
    6: "good",
    7: "good",
    8: "excellent",
    9: "excellent",
    10: "perfect",
}


def target_names() -> list[tuple[str, str]]:
    """The targets the view offers, in order: (key, name)."""
    return [(target.key, target.name) for target in DOUBLE_STARS]


def seeing_text(pickering: int | None) -> str:
    """The seeing in words, e.g. "Pickering 6 (good), 1.3″" or "no seeing"."""
    if pickering is None:
        return "no seeing"
    return (
        f"Pickering {pickering} ({PICKERING_NAMES[pickering]}), "
        f"{PICKERING_SEEING_ARCSEC[pickering]:g}″"
    )


@dataclass
class EyepieceViewResult:
    """One frame of the eyepiece view and what it shows; with no picture,
    ``unavailable_reason`` says why."""

    picture: SkyPicture | None = None
    setup: EyepieceSetup | None = None
    target: str = ""  # its name, e.g. "Albireo (β Cyg)"
    designation: str = ""
    seeing: str = ""  # ``seeing_text``
    zoom: float = 1.0  # the whole field's width over the picture's
    notes: list[str] = field(default_factory=list)
    unavailable_reason: str = ""

    def corner_lines(self) -> list[str]:
        """The lines in the picture's top left corner: what the eyepiece shows."""
        if self.setup is None:
            return []
        lines = self.setup.corner_lines()
        if self.zoom > 1.0:
            lines.append(f"picture enlarged ×{self.zoom:.3g}")
        return lines

    def summary(self) -> dict:
        """The numbers of the result, for agents and scripts (no picture)."""
        setup = self.setup
        return {
            "target": self.target,
            "designation": self.designation,
            "seeing": self.seeing,
            "magnification": None if setup is None else setup.magnification,
            "true_field_deg": None if setup is None else setup.true_field_deg,
            "apparent_field_deg": None if setup is None else setup.apparent_field_deg,
            "width_arcsec": None if self.picture is None else self.picture.width_arcsec,
            "height_arcsec": None if self.picture is None else self.picture.height_arcsec,
            "zoom": self.zoom,
            "notes": list(self.notes),
            "unavailable_reason": self.unavailable_reason,
        }


class EyepieceViewCache:
    """The last pupil (for a design) and seeing (for a grade and aperture) made, kept between
    calls of ``compute_eyepiece_view``. Safe to share with a worker thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pupil: tuple[str, TelescopePupil] | None = None
        self._seeing: tuple[tuple[int, float], Seeing] | None = None

    def pupil(self, state: OpticalState) -> TelescopePupil:
        """The design's pupil, traced only if the design differs from the last one's."""
        key = repr(state_to_dict(state))
        with self._lock:
            if self._pupil is not None and self._pupil[0] == key:
                return self._pupil[1]
        pupil = telescope_pupil(state)
        with self._lock:
            self._pupil = (key, pupil)
        return pupil

    def seeing(self, pickering: int, aperture_mm: float) -> Seeing:
        """The seeing of a grade over an aperture, made only if either differs from the
        last."""
        key = (pickering, round(aperture_mm, 6))
        with self._lock:
            if self._seeing is not None and self._seeing[0] == key:
                return self._seeing[1]
        made = Seeing(pickering, aperture_mm)
        with self._lock:
            self._seeing = (key, made)
        return made


def view_span_arcsec(pupil: TelescopePupil, closest_arcsec: float, zoom: float | None) -> float:
    """How much sky the picture's shorter side spans (see the module docstring)."""
    whole = FIELD_MARGIN * pupil.setup.true_field_deg * 3600.0
    if zoom is not None:
        return whole / zoom
    middle_nm = pupil.wavelengths_nm[len(pupil.wavelengths_nm) // 2]
    least = AUTO_LEAST_AIRY * pupil.diffraction_arcsec(middle_nm)
    return min(whole, max(least, AUTO_SPAN * closest_arcsec))


def compute_eyepiece_view(
    state: OpticalState,
    target_key: str,
    pickering: int | None,
    zoom: float | None = AUTOMATIC,
    pixels: int = DEFAULT_PIXELS,
    aspect: float = 1.0,
    frame: int = 0,
    cache: EyepieceViewCache | None = None,
) -> EyepieceViewResult:
    """One frame of the eyepiece view of a target (see the module docstring).

    Parameters
    ----------
    state : OpticalState
        The bench: it needs a telescope with an eyepiece.
    target_key : str
        A key of ``target_names``.
    pickering : int or None
        The seeing, 1 to 10 on the Pickering scale; None for none.
    zoom : float or None
        1 for the whole field, more to enlarge; None (``AUTOMATIC``) to fit the target.
    pixels : int
        Along the picture's shorter side.
    aspect : float
        Its width over its height.
    frame : int
        Of the seeing's animation (0 for a still picture).
    cache : EyepieceViewCache, optional
        Keeps the pupil and seeing for the next call.

    Raises
    ------
    ValueError
        If the target, the grade or the zoom is unknown.
    """
    target = double_star(target_key)
    if pickering is not None and pickering not in PICKERING_SEEING_ARCSEC:
        raise ValueError("The Pickering scale runs from 1 (worst) to 10 (perfect)")
    if zoom is not None and not zoom >= 1.0:
        raise ValueError("The zoom is 1 (the whole field) or more")
    if not 0.2 <= aspect <= 5.0:
        raise ValueError("The picture's width over its height must be 0.2 to 5")
    result = EyepieceViewResult(
        target=target.name, designation=target.designation, seeing=seeing_text(pickering)
    )
    reason = eyepiece_view_reason(state)
    if reason:
        result.unavailable_reason = reason
        return result
    cache = cache or EyepieceViewCache()
    pupil = cache.pupil(state)
    if pupil.unavailable_reason:
        result.unavailable_reason = pupil.unavailable_reason
        return result
    seeing = None if pickering is None else cache.seeing(pickering, pupil.entrance_pupil_mm)
    span_arcsec = view_span_arcsec(pupil, target.closest_arcsec, zoom)
    columns, rows = (
        (round(pixels * aspect), pixels)
        if aspect >= 1.0
        else (
            pixels,
            round(pixels / aspect),
        )
    )
    result.setup = pupil.setup
    result.picture = render_stars(
        pupil, target.sky_stars(), span_arcsec / pixels, columns, rows, seeing, frame
    )
    result.zoom = FIELD_MARGIN * pupil.setup.true_field_deg * 3600.0 / span_arcsec
    result.notes = [*pupil.notes, "north up, east left"]
    return result
